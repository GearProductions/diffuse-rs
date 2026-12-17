//! FLUX.2's transformer, written from the published model: its single-stream block, and Klein 4B's whole pass.
//!
//! The block, on tokens of `width` numbers (text and image together): a norm with the timestep's shift and
//! scale; a first layer making queries, keys and values (3 x width) and the two halves of an MLP (2 x 3 x width);
//! queries and keys normed, scaled and turned (RoPE); attention; `silu(first half) * second half`; a second layer
//! over the attention's result joined to that; `input + gate * result`. No layer has a bias.
//!
//! Here it is six kernels and four buffers written. The first layer is two products, so that the MLP's halves
//! are never written: the second product holds a pair of tiles and writes the gated pairs straight into the
//! second layer's input, beside the attention's result. The second layer ends with the gate and the sum.

use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Norm, QkRope, Side};
use diffuse_spirv::{Elem, Kernel};

/// A buffer a single-stream block reads or writes. Everything is bf16 but the turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    /// The block's input: tokens x width.
    Input,
    /// The timestep's modulation, one for all the blocks of a step: shift, scale, gate, `width` numbers each.
    Mods,
    /// The first layer's weights, as the file holds them: 9 x width outputs of `width`.
    First,
    /// The second layer's weights: `width` outputs of 4 x width.
    Second,
    /// The scales of the queries' and of the keys' norm: one for each number of a head.
    QueryScale,
    KeyScale,
    /// Each token's turns: for each pair of a head's numbers, its angle's cos then sin, in floats.
    Turns,
    /// Written: the input normed, shifted and scaled.
    Normed,
    /// Written: queries, keys and values, 3 x width a token.
    Qkv,
    /// Written: the second layer's input, 4 x width a token (the attention's result, then the gated pairs).
    Joined,
    /// Written: the block's result. Not the input's buffer: a block of results is read again where blocks overlap.
    Output,
}

/// One kernel of a block, and the buffers it binds in order.
#[derive(Clone, Debug)]
pub struct Part {
    pub name: &'static str,
    pub kernel: Kernel,
    pub groups: [u32; 3],
    pub buffers: Vec<Slot>,
    /// The operations of its products, two a multiply-add.
    pub flops: f64,
}

/// A single-stream block at a size.
#[derive(Clone, Copy, Debug)]
pub struct SingleBlock {
    /// Text and image tokens together. A multiple of 128 for now: the attention has no mask yet.
    pub tokens: u32,
    pub width: u32,
    pub heads: u32,
    /// The scores cannot pass what `exp` holds in a float (see `score_bound`): the softmax needs no largest score.
    pub bounded: bool,
}

impl SingleBlock {
    /// FLUX.2 Klein 4B's: 3072 wide, 24 heads of 128.
    pub fn klein(tokens: u32, bounded: bool) -> SingleBlock {
        SingleBlock { tokens, width: 3072, heads: 24, bounded }
    }

    /// The numbers of a head.
    pub fn dim(&self) -> u32 {
        self.width / self.heads
    }

    /// What no score of a block can pass: queries and keys are normed to a mean square of 1, then scaled.
    pub fn score_bound(&self, query_scales: &[f32], key_scales: &[f32]) -> f32 {
        let largest = |s: &[f32]| s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        (self.dim() as f32).sqrt() * largest(query_scales) * largest(key_scales)
    }

    /// The scores a bounded softmax may be given: `exp` of them, summed over the keys, must fit a float.
    pub const BOUNDED_UNDER: f32 = 70.0;

    /// A buffer's size in bytes.
    pub fn bytes(&self, slot: Slot) -> u64 {
        let (t, w, d) = (self.tokens as u64, self.width as u64, self.dim() as u64);
        match slot {
            Slot::Input | Slot::Normed | Slot::Output => t * w * 2,
            Slot::Mods => 3 * w * 2,
            Slot::First => 9 * w * w * 2,
            Slot::Second => w * 4 * w * 2,
            Slot::QueryScale | Slot::KeyScale => d * 2,
            Slot::Turns => t * d * 4,
            Slot::Qkv => t * 3 * w * 2,
            Slot::Joined => t * 4 * w * 2,
        }
    }

    /// The buffers the block writes: the memory it needs beside its input and its weights.
    pub const WRITTEN: [Slot; 4] = [Slot::Normed, Slot::Qkv, Slot::Joined, Slot::Output];

    /// The products' operations, two a multiply-add: the two layers and the attention's two products.
    pub fn flops(&self) -> f64 {
        let (t, w) = (self.tokens as f64, self.width as f64);
        2.0 * t * w * 13.0 * w + 4.0 * t * t * w
    }

    /// The block's kernels, in the order they run.
    pub fn parts(&self) -> Vec<Part> {
        let (tokens, width, heads, dim) = (self.tokens, self.width, self.heads, self.dim());
        assert!(tokens.is_multiple_of(128), "the tokens are taken 128 at a time: the attention has no mask yet");
        let (bf, qkv, joined) = (Elem::Bf16, 3 * width, 4 * width);
        // The tile that multiplies fastest, and the pair of half tiles that holds as many sums (`docs/BENCH.md`).
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));

        let norm = Norm { tokens, width, elem: bf, mods: bf, shift_at: 0, scale_at: width, eps: 1e-6 };
        let first = Gemm::new(tokens, qkv, width, bf, tile);
        let qk = QkRope { tokens, heads, dim, stride: qkv, q_at: 0, k_at: width, elem: bf, scales: bf, eps: 1e-6, halves: false, side: Side::Both };
        let attention = Attention {
            heads,
            tokens,
            dim,
            elem: bf,
            scale: 1.0 / (dim as f32).sqrt(),
            stride: qkv,
            q_at: 0,
            k_at: width,
            v_at: 2 * width,
            out_stride: joined,
            out_offset: 0,
            threads: 256,
            rows: 128,
            keys: 64,
            narrow: 32,
            bounded: self.bounded,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: false,
        };
        // The MLP's halves are 3 x width outputs each, a pair 3 x width rows apart in the weights.
        let pairs = Gemm { w_at: qkv, pair: qkv, out_stride: joined, out_at: width, ..Gemm::new(tokens, qkv, width, bf, half_tiles) }.cached();
        let second = Gemm { plus: Some(Plus::Gated(2 * width)), ..Gemm::new(tokens, width, joined, bf, tile) };

        let part = |name, kernel, groups, buffers: &[Slot], flops: f64| Part { name, kernel, groups, buffers: buffers.to_vec(), flops };
        let (t, w) = (tokens as f64, width as f64);
        vec![
            part("norm, shift and scale", norm.kernel(), norm.groups(), &[Slot::Input, Slot::Mods, Slot::Normed], 0.0),
            part(
                "first layer: queries, keys, values",
                first.kernel(),
                first.groups(),
                &[Slot::Normed, Slot::First, Slot::Qkv],
                2.0 * t * w * 3.0 * w,
            ),
            part("queries and keys, norm and RoPE", qk.kernel(), qk.groups(), &[Slot::Qkv, Slot::QueryScale, Slot::KeyScale, Slot::Turns], 0.0),
            part("attention", attention.kernel(), attention.groups(), &[Slot::Qkv, Slot::Qkv, Slot::Qkv, Slot::Joined], 4.0 * t * t * w),
            part("first layer: the MLP, gated", pairs.kernel(), pairs.groups(), &[Slot::Normed, Slot::First, Slot::Joined], 2.0 * t * w * 6.0 * w),
            part(
                "second layer, gate and sum",
                second.kernel(),
                second.groups(),
                &[Slot::Joined, Slot::Second, Slot::Output, Slot::Input, Slot::Mods],
                2.0 * t * w * 4.0 * w,
            ),
        ]
    }
}

/// FLUX.2 Klein 4B's whole transformer at a size: one pass from noisy latents, the prompt's states and a
/// timestep to the predicted velocity. 5 two-stream blocks (text and image each with their own weights, one
/// attention over both), 20 single-stream blocks over text and image together, 3072 wide, 24 heads.
#[derive(Clone, Copy, Debug)]
pub struct Klein {
    /// Text tokens and image tokens (a 1024 x 1024 image is 4096). Multiples of 128 for now.
    pub txt: u32,
    pub img: u32,
    pub bounded: bool,
}

impl Klein {
    pub const WIDTH: u32 = 3072;
    pub const HEADS: u32 = 24;
    pub const DIM: u32 = 128;
    /// Numbers of a latent token, and of a text token as the text encoder gives it (three hidden states of 2560).
    pub const LATENT: u32 = 128;
    pub const CONTEXT: u32 = 7680;
    pub const DOUBLE: u32 = 5;
    pub const SINGLE: u32 = 20;
    /// RoPE: four axes (time, row, column, text position) of 32 numbers each, and the base of their frequencies.
    pub const AXES: [u32; 4] = [32, 32, 32, 32];
    pub const THETA: f64 = 2000.0;
    /// Rows of the buffer the timestep's vector is given in: a product takes at least a tile of rows. The vector
    /// after its `silu` is row 0; the other rows are not read by anything that matters, and are best 0.
    pub const VEC_ROWS: u32 = 128;

    /// The plan. Given before a run: `latents` (img x 128), `context` (txt x 7680), `vec` and `turns` (a token's
    /// pairs of cos and sin, text tokens first); the result is `prediction` (img x 128). Weights are named as the
    /// model's files name them. All bf16 but the turns.
    pub fn plan(&self) -> Plan {
        let (w, dim, heads, txt, img) = (Self::WIDTH, Self::DIM, Self::HEADS, self.txt, self.img);
        let t = txt + img;
        assert!(txt.is_multiple_of(128) && img.is_multiple_of(128), "the tokens are taken 128 at a time: the attention has no mask yet");
        let bf = Elem::Bf16;
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        // The bytes of `rows` rows of `numbers` bf16: a buffer's size, or where a row starts in it.
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64 * if g.pair == 0 { 1.0 } else { 2.0 };

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(img, Self::LATENT), Kind::Input);
        let context = p.buffer("context", rows_of(txt, Self::CONTEXT), Kind::Input);
        let vec = p.buffer("vec", rows_of(Self::VEC_ROWS, w), Kind::Input);
        let turns = p.buffer("turns", t as u64 * dim as u64 * 4, Kind::Input);
        // Written on the way: the tokens (two buffers, a block reading one and writing the other), the normed
        // tokens, queries, keys and values, and the second layer's input, which the two-stream blocks use as the
        // attention's result (a token's 3072) followed by the MLP's hidden numbers (a token's 9216).
        let (a, b) = (p.buffer("tokens.a", rows_of(t, w), Kind::Scratch), p.buffer("tokens.b", rows_of(t, w), Kind::Scratch));
        let normed = p.buffer("normed", rows_of(t, w), Kind::Scratch);
        let qkv = p.buffer("qkv", rows_of(t, 3 * w), Kind::Scratch);
        let joined = p.buffer("joined", rows_of(t, 4 * w), Kind::Scratch);
        let prediction = p.buffer("prediction", rows_of(img, Self::LATENT), Kind::Output);
        let weight = |p: &mut Plan, name: &str, outs: u32, ins: u32| p.buffer(name, rows_of(outs, ins), Kind::Weight);

        // The timestep's modulations, each a layer over the vector: shifts, scales and gates for every block.
        let mut mods = [0usize; 4];
        let layers = [
            ("mods.img", "double_stream_modulation_img.lin.weight", 6 * w),
            ("mods.txt", "double_stream_modulation_txt.lin.weight", 6 * w),
            ("mods.single", "single_stream_modulation.lin.weight", 3 * w),
            ("mods.final", "final_layer.adaLN_modulation.1.weight", 2 * w),
        ];
        for (i, (name, file, n)) in layers.into_iter().enumerate() {
            mods[i] = p.buffer(name, rows_of(Self::VEC_ROWS, n), Kind::Scratch);
            let weights = weight(&mut p, file, n, w);
            let g = Gemm::new(Self::VEC_ROWS, n, w, bf, tile);
            p.call(name, g.kernel(), g.groups(), &[(vec, 0), (weights, 0), (mods[i], 0)], 0.0);
        }
        let [mods_img, mods_txt, mods_single, mods_final] = mods;

        // Text and image into tokens: the text's rows first.
        let g = Gemm::new(txt, w, Self::CONTEXT, bf, tile);
        let weights = weight(&mut p, "txt_in.weight", w, Self::CONTEXT);
        p.call("text in", g.kernel(), g.groups(), &[(context, 0), (weights, 0), (a, 0)], flops(&g));
        let g = Gemm::new(img, w, Self::LATENT, bf, tile);
        let weights = weight(&mut p, "img_in.weight", w, Self::LATENT);
        p.call("image in", g.kernel(), g.groups(), &[(latents, 0), (weights, 0), (a, rows_of(txt, w))], flops(&g));

        // Two-stream blocks: the tokens are read from `a` and end in `a`, through `b`. A stream's rows of a
        // buffer are bound from where they start.
        let streams = [("txt", 0u32, txt, mods_txt), ("img", txt, img, mods_img)];
        let attention = Attention {
            heads,
            tokens: t,
            dim,
            elem: bf,
            scale: 1.0 / (dim as f32).sqrt(),
            stride: 3 * w,
            q_at: 0,
            k_at: w,
            v_at: 2 * w,
            out_stride: w,
            out_offset: 0,
            threads: 256,
            rows: 128,
            keys: 64,
            narrow: 32,
            bounded: self.bounded,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: false,
        };
        for n in 0..Self::DOUBLE {
            for (s, first, rows, mods) in streams {
                let at = format!("double_blocks.{n}.{s}_attn");
                let norm = Norm { tokens: rows, width: w, elem: bf, mods: bf, shift_at: 0, scale_at: w, eps: 1e-6 };
                let binds = [(a, rows_of(first, w)), (mods, 0), (normed, rows_of(first, w))];
                p.call(format!("{n} {s}: norm, shift and scale"), norm.kernel(), norm.groups(), &binds, 0.0);
                let g = Gemm::new(rows, 3 * w, w, bf, tile);
                let weights = weight(&mut p, &format!("{at}.qkv.weight"), 3 * w, w);
                let binds = [(normed, rows_of(first, w)), (weights, 0), (qkv, rows_of(first, 3 * w))];
                p.call(format!("{n} {s}: queries, keys, values"), g.kernel(), g.groups(), &binds, flops(&g));
                let qk = QkRope {
                    tokens: rows,
                    heads,
                    dim,
                    stride: 3 * w,
                    q_at: 0,
                    k_at: w,
                    elem: bf,
                    scales: bf,
                    eps: 1e-6,
                    halves: false,
                    side: Side::Both,
                };
                let queries = p.buffer(&format!("{at}.norm.query_norm.scale"), dim as u64 * 2, Kind::Weight);
                let keys = p.buffer(&format!("{at}.norm.key_norm.scale"), dim as u64 * 2, Kind::Weight);
                let binds = [(qkv, rows_of(first, 3 * w)), (queries, 0), (keys, 0), (turns, first as u64 * dim as u64 * 4)];
                p.call(format!("{n} {s}: queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
            }
            let binds = [(qkv, 0), (qkv, 0), (qkv, 0), (joined, 0)];
            p.call(format!("{n}: attention"), attention.kernel(), attention.groups(), &binds, 4.0 * t as f64 * t as f64 * w as f64);
            for (s, first, rows, mods) in streams {
                // tokens + gate * proj(attention), into `b`.
                let g = Gemm { plus: Some(Plus::Gated(2 * w)), ..Gemm::new(rows, w, w, bf, tile) };
                let weights = weight(&mut p, &format!("double_blocks.{n}.{s}_attn.proj.weight"), w, w);
                let binds = [(joined, rows_of(first, w)), (weights, 0), (b, rows_of(first, w)), (a, rows_of(first, w)), (mods, 0)];
                p.call(format!("{n} {s}: attention's layer, gate and sum"), g.kernel(), g.groups(), &binds, flops(&g));
                // The MLP on that, normed with the second shift and scale; its result gated and summed, into `a`.
                let norm = Norm { tokens: rows, width: w, elem: bf, mods: bf, shift_at: 3 * w, scale_at: 4 * w, eps: 1e-6 };
                let binds = [(b, rows_of(first, w)), (mods, 0), (normed, rows_of(first, w))];
                p.call(format!("{n} {s}: second norm, shift and scale"), norm.kernel(), norm.groups(), &binds, 0.0);
                let hidden = rows_of(t, w) + rows_of(first, 3 * w);
                let g = Gemm { pair: 3 * w, ..Gemm::new(rows, 3 * w, w, bf, half_tiles) }.cached();
                let weights = weight(&mut p, &format!("double_blocks.{n}.{s}_mlp.0.weight"), 6 * w, w);
                let binds = [(normed, rows_of(first, w)), (weights, 0), (joined, hidden)];
                p.call(format!("{n} {s}: the MLP, gated"), g.kernel(), g.groups(), &binds, flops(&g));
                let g = Gemm { plus: Some(Plus::Gated(5 * w)), ..Gemm::new(rows, w, 3 * w, bf, tile) };
                let weights = weight(&mut p, &format!("double_blocks.{n}.{s}_mlp.2.weight"), w, 3 * w);
                let binds = [(joined, hidden), (weights, 0), (a, rows_of(first, w)), (b, rows_of(first, w)), (mods, 0)];
                p.call(format!("{n} {s}: second layer, gate and sum"), g.kernel(), g.groups(), &binds, flops(&g));
            }
        }

        // Single-stream blocks over text and image together, each reading one of the two buffers of tokens and
        // writing the other.
        let block = SingleBlock { tokens: t, width: w, heads, bounded: self.bounded };
        let parts = block.parts();
        let (mut from, mut to) = (a, b);
        for n in 0..Self::SINGLE {
            let names = single_block_weights(n);
            for part in &parts {
                let mut binds = Vec::with_capacity(part.buffers.len());
                for slot in &part.buffers {
                    let id = match slot {
                        Slot::Input => from,
                        Slot::Output => to,
                        Slot::Mods => mods_single,
                        Slot::Turns => turns,
                        Slot::Normed => normed,
                        Slot::Qkv => qkv,
                        Slot::Joined => joined,
                        Slot::First | Slot::Second | Slot::QueryScale | Slot::KeyScale => {
                            let name = &names.iter().find(|(s, _)| s == slot).expect("a block's weights are named").1;
                            p.buffer(name, block.bytes(*slot), Kind::Weight)
                        }
                    };
                    binds.push((id, 0));
                }
                p.call(format!("{n}: {}", part.name), part.kernel.clone(), part.groups, &binds, part.flops);
            }
            (from, to) = (to, from);
        }

        // The image's tokens, normed with the last shift and scale, to a latent's numbers.
        let norm = Norm { tokens: img, width: w, elem: bf, mods: bf, shift_at: 0, scale_at: w, eps: 1e-6 };
        let binds = [(from, rows_of(txt, w)), (mods_final, 0), (normed, rows_of(txt, w))];
        p.call("last norm, shift and scale", norm.kernel(), norm.groups(), &binds, 0.0);
        let g = Gemm::new(img, Self::LATENT, w, bf, tile);
        let weights = weight(&mut p, "final_layer.linear.weight", Self::LATENT, w);
        p.call("last layer", g.kernel(), g.groups(), &[(normed, rows_of(txt, w)), (weights, 0), (prediction, 0)], flops(&g));
        p
    }

    /// The plan's `vec` buffer for a timestep (1 at pure noise, 0 at the image), from the two layers of the
    /// model's `time_in` as their bf16 bytes: the timestep's sines and cosines, a layer, `silu`, a layer, and the
    /// `silu` every modulation starts with, rounded to bf16 where the reference implementation rounds.
    pub fn vec(timestep: f32, in_layer: &[u8], out_layer: &[u8]) -> Vec<u8> {
        const SINES: usize = 256;
        let w = Self::WIDTH as usize;
        assert!(in_layer.len() == w * SINES * 2 && out_layer.len() == w * w * 2, "time_in's layers are 3072 x 256 and 3072 x 3072 in bf16");
        let round = |x: f32| from_bf16(to_bf16(x));
        let weights = |bytes: &[u8]| -> Vec<f32> { bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect() };
        let layer = |x: &[f32], weights: &[f32]| -> Vec<f32> {
            weights.chunks_exact(x.len()).map(|row| round(row.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32)).collect()
        };
        let silu = |x: Vec<f32>| -> Vec<f32> { x.into_iter().map(|v| round(v / (1.0 + (-v).exp()))).collect() };
        let t = round(1000.0 * round(timestep));
        let angles: Vec<f32> = (0..SINES / 2).map(|i| t * (-(10000f32.ln()) * i as f32 / (SINES / 2) as f32).exp()).collect();
        let sines: Vec<f32> = angles.iter().map(|a| round(a.cos())).chain(angles.iter().map(|a| round(a.sin()))).collect();
        let vec = silu(layer(&silu(layer(&sines, &weights(in_layer))), &weights(out_layer)));
        let mut bytes = vec![0u8; Self::VEC_ROWS as usize * w * 2];
        for (to, v) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(&vec) {
            *to = to_bf16(*v).to_le_bytes();
        }
        bytes
    }

    /// The names of the learnt scales of each attention's queries and of its keys, an attention at a time: with
    /// their values, `SingleBlock::score_bound` says whether the plan may be `bounded`.
    pub fn attention_scales() -> Vec<(Vec<String>, Vec<String>)> {
        let double = (0..Self::DOUBLE).map(|n| {
            let of = |which: &str| ["txt", "img"].map(|s| format!("double_blocks.{n}.{s}_attn.norm.{which}_norm.scale")).to_vec();
            (of("query"), of("key"))
        });
        let single = (0..Self::SINGLE).map(|n| {
            let names = single_block_weights(n);
            (vec![names[2].1.clone()], vec![names[3].1.clone()])
        });
        double.chain(single).collect()
    }

    /// Each token's turns for RoPE, as the plan's `turns` buffer holds them: for each pair of a head's numbers,
    /// the cos then the sin of the token's place along that pair's axis times the pair's frequency. A token's
    /// place is four numbers: time, row, column, and its position in the text.
    pub fn turns(places: &[[f32; 4]]) -> Vec<f32> {
        let mut turns = Vec::with_capacity(places.len() * Self::DIM as usize);
        for place in places {
            for (axis, numbers) in Self::AXES.iter().enumerate() {
                for pair in 0..numbers / 2 {
                    let frequency = 1.0 / Self::THETA.powf(2.0 * pair as f64 / *numbers as f64);
                    let (sin, cos) = (place[axis] as f64 * frequency).sin_cos();
                    turns.extend([cos as f32, sin as f32]);
                }
            }
        }
        turns
    }
}

/// A number as the nearest bf16 (ties to even), and a bf16 as a number: bf16 is an f32's upper half.
pub fn to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return (bits >> 16) as u16 | 0x40;
    }
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

pub fn from_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The names of a single-stream block's weights in FLUX.2's files.
pub fn single_block_weights(block: u32) -> [(Slot, String); 4] {
    [
        (Slot::First, format!("single_blocks.{block}.linear1.weight")),
        (Slot::Second, format!("single_blocks.{block}.linear2.weight")),
        (Slot::QueryScale, format!("single_blocks.{block}.norm.query_norm.scale")),
        (Slot::KeyScale, format!("single_blocks.{block}.norm.key_norm.scale")),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn klein_s_block_is_six_kernels_over_four_written_buffers() {
        let block = SingleBlock::klein(4608, true);
        let parts = block.parts();
        assert_eq!(parts.len(), 6);
        for p in &parts {
            assert_eq!(p.kernel.buffers as usize, p.buffers.len(), "{}", p.name);
        }
        // 243 MB written at 4608 tokens, and the weights as large as the file's tensors.
        let written: u64 = SingleBlock::WRITTEN.iter().map(|s| block.bytes(*s)).sum();
        assert_eq!(written, 4608 * 3072 * 2 * (1 + 3 + 4 + 1));
        assert_eq!((block.bytes(Slot::First), block.bytes(Slot::Second)), (27648 * 3072 * 2, 3072 * 12288 * 2));
        assert_eq!(block.flops().round() as u64, 1_391_569_403_904);
        assert!(block.score_bound(&[1.5; 128], &[2.0; 128]) < SingleBlock::BOUNDED_UNDER);
    }

    #[test]
    fn klein_s_transformer_is_laid_out_whole() {
        let plan = Klein { txt: 512, img: 4096, bounded: true }.plan();
        // The 149 tensors of the model's file but the two of the timestep's embedding, which the CPU computes.
        let weights = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).count();
        assert_eq!(weights, 147);
        let (w, scales) = (3072u64, 2 * 128);
        let single = 20 * (27648 * w + w * 12288 + scales);
        let double = 5 * 2 * (9216 * w + w * w + scales + 18432 * w + w * 9216);
        let rest = (2 * 18432 + 9216 + 6144) * w + 128 * w + w * 128 + w * 7680;
        assert_eq!(plan.bytes(Kind::Weight), 2 * (single + double + rest));
        // 4 modulations, 2 embeddings, 5 blocks of 15 kernels, 20 of 6, the last norm and layer.
        assert_eq!(plan.calls.len(), 4 + 2 + 5 * 15 + 20 * 6 + 2);
        // The blocks share their kernels: 203 runs of 22.
        assert_eq!(plan.kernels.len(), 22);
        // What the pass writes beside its result: 10 token buffers' worth and the modulations.
        assert_eq!(plan.bytes(Kind::Scratch), 4608 * 3072 * 2 * 10 + 128 * 3072 * 2 * 17);
        assert_eq!(Klein::attention_scales().len(), 25);
        // bf16 as the `half` crate rounds it.
        for x in [0.0f32, -0.0, 1.0, 0.6, -601.5625, 1.0039062, 1.0117188, 3.4e38, f32::INFINITY, 1e-40, -7.123e-12] {
            assert_eq!(to_bf16(x), half::bf16::from_f32(x).to_bits(), "{x}");
            assert_eq!(from_bf16(to_bf16(x)), half::bf16::from_f32(x).to_f32(), "{x}");
        }
        // The timestep's vector fills the first of its buffer's rows: with the layers at 0, `silu(0)`.
        let vec = Klein::vec(0.5, &vec![0u8; 3072 * 256 * 2], &vec![0u8; 3072 * 3072 * 2]);
        assert!(vec.len() == 128 * 3072 * 2 && vec.iter().all(|b| *b == 0));
        // A token's turns: a place of 0 along an axis leaves that axis's pairs unturned.
        let turns = Klein::turns(&[[0.0, 2.0, 3.0, 0.0]]);
        assert_eq!(turns.len(), 128);
        assert_eq!((turns[0], turns[1], turns[32], turns[33]), (1.0, 0.0, 2.0f32.cos(), 2.0f32.sin()));
    }
}
