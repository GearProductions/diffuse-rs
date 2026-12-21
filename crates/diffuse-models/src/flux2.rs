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
use diffuse_spirv::gemm::{Gemm, PackF8, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Guided, Norm, QkRope, Side};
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
    /// In 8 bits (`SingleBlock::f8`): each layer's weights' scales, a float a row.
    FirstScales,
    SecondScales,
    /// Written, in 8 bits: a product's input packed to 8-bit floats (tokens x up to 4 x width), and a scale a token.
    Codes,
    CodeScales,
    /// Written, with `int8_scores`: the queries and keys as signed bytes, each at its number's place in `Qkv` (a byte
    /// a number), and a float a token's head for the queries and for the keys (`QkRope::codes`).
    QkCodes,
    QueryCodeScales,
    KeyCodeScales,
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
    /// Text and image tokens together: any number from 128 up. (A product's last block of rows, and an
    /// attention's last block of queries, are moved back to end at the last token; keys past it are seen by no
    /// query, and read: see `KEYS`.)
    pub tokens: u32,
    pub width: u32,
    pub heads: u32,
    /// The scores cannot pass what `exp` holds in a float (see `score_bound`): the softmax needs no largest score.
    pub bounded: bool,
    /// The two layers in 8 bits (`eight`): their weights packed with a scale a row as they load, their inputs packed
    /// with a scale a token by a kernel before each. Approximate: each product's results are a few percent from bf16's.
    pub f8: bool,
    /// With `f8`: 8-bit floats or integers.
    pub eight: Eight,
    /// The attention's scores from queries and keys in signed bytes, each token's head with a scale of its own,
    /// summed in integers (`Attention::int8`): from Ampere on.
    pub int8_scores: bool,
}

/// What a model's 8-bit products multiply (`SingleBlock::f8`), each number a code of 8 bits times its row's scale.
/// Measured on Klein's pass against the reference (docs/BENCH.md, 20 December): integers 3.9 times bf16's error,
/// floats 5.4 times; GeForce cards multiply integers twice as fast as 8-bit floats (whose float sums they halve).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eight {
    /// 8-bit floats (e4m3), float sums: NVIDIA's cards from Ada on.
    Floats,
    /// 8-bit integers, integer sums (`Gemm::int8`): from Ampere on, four times bf16's rate on GeForce cards.
    Ints,
}

impl Eight {
    pub fn int8(self) -> bool {
        self == Eight::Ints
    }

    /// The packing of `rows` rows of `k` numbers to these 8 bits: a row's largest magnitude to the largest code.
    pub fn pack(self, rows: u32, k: u32) -> PackF8 {
        let target = if self.int8() { PackF8::INT } else { PackF8::FULL };
        PackF8 { rows, k, target, int8: self.int8() }
    }
}

/// How a model's large products multiply: in bf16 with float sums, or in 8 bits (`SingleBlock::f8`, `Eight`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Products {
    Bf16,
    F8,
    I8,
}

impl Products {
    pub fn f8(self) -> bool {
        self != Products::Bf16
    }

    pub fn eight(self) -> Eight {
        if self == Products::I8 { Eight::Ints } else { Eight::Floats }
    }

    /// For a product whose inputs have a few channels far larger than the rest (a gated MLP's second layer): with one
    /// scale a token, integers lose most of their precision there (Z-Image's pass: 11 times bf16's error, 5.4 times
    /// with that layer in 8-bit floats; docs/BENCH.md, 20 December), so among integer products it is in 8-bit floats
    /// where the card has them (`f8`), else in bf16.
    pub fn outliers(self, f8: bool) -> Products {
        match self {
            Products::I8 if f8 => Products::F8,
            Products::I8 => Products::Bf16,
            other => other,
        }
    }

    /// In 8-bit integers the attentions' scores are too (`SingleBlock::int8_scores`): on Klein's pass against the
    /// reference they add under 1 % to the 8-bit products' error (docs/BENCH.md, 20 December).
    pub fn int8_scores(self) -> bool {
        self == Products::I8
    }
}

/// A model's large product `g` over `input` in a plan, its weights the tensors `parts` one after another in a buffer
/// named `name` (made the first time it is asked for); `rest` is what the product binds after its weights. In bf16;
/// or in 8 bits (`products`): the input packed with a scale a token into `packed` (codes, then a float a token) by a
/// kernel first, the weights inputs named `{name}.codes` and `{name}.scales` packed as they load
/// (`load::packed_f8`), the sums times both scales.
#[allow(clippy::too_many_arguments)]
pub fn product(
    p: &mut Plan,
    products: Products,
    packed: (usize, usize),
    label: String,
    g: Gemm,
    name: &str,
    parts: &[String],
    input: (usize, u64),
    rest: &[(usize, u64)],
    flops: f64,
) {
    if products.f8() {
        let pack = products.eight().pack(g.m, g.k);
        p.call(format!("{label}: its input in 8 bits"), pack.kernel(), pack.groups(), &[input, (packed.0, 0), (packed.1, 0)], 0.0);
    }
    product_of_packed(p, products, [(packed.0, 0), (packed.1, 0)], label, g, name, parts, input, rest, flops);
}

/// The same product where its input in 8 bits is what `packed` already holds (its codes and its tokens' scales, each from a
/// byte of a buffer): another product's of the same input just before.
#[allow(clippy::too_many_arguments)]
pub fn product_of_packed(
    p: &mut Plan,
    products: Products,
    packed: [(usize, u64); 2],
    label: String,
    g: Gemm,
    name: &str,
    parts: &[String],
    input: (usize, u64),
    rest: &[(usize, u64)],
    flops: f64,
) {
    // The weights' rows: both halves of a gated pair.
    let outs = if g.pair == 0 { g.n } else { 2 * g.n };
    if !products.f8() {
        let bytes = outs as u64 * g.k as u64 * 2;
        let weights =
            p.find(name).unwrap_or_else(|| if parts.len() == 1 { p.buffer(name, bytes, Kind::Weight) } else { p.weights(name, parts, bytes) });
        let binds: Vec<_> = [input, (weights, 0)].into_iter().chain(rest.iter().copied()).collect();
        p.call(label, g.kernel(), g.groups(), &binds, flops);
        return;
    }
    let (eight, [codes, code_scales]) = (products.eight(), packed);
    // (Weights in 8-bit floats are named so, to be packed as floats beside a model's integers: `load::packed_f8`.)
    let name = &if eight == Eight::Floats { format!("{name}.f8") } else { name.to_string() };
    let weights = p.find(&format!("{name}.codes")).unwrap_or_else(|| {
        let i = p.buffer(&format!("{name}.codes"), outs as u64 * g.k as u64, Kind::Input);
        p.buffers[i].parts = parts.to_vec();
        i
    });
    let scales = p.find(&format!("{name}.scales")).unwrap_or_else(|| p.buffer(&format!("{name}.scales"), outs as u64 * 4, Kind::Input));
    let g = Gemm { a: Elem::F8E4M3, w: Elem::F8E4M3, scales: true, row_scales: true, int8: eight.int8(), ..g };
    let binds: Vec<_> = [codes, (weights, 0)].into_iter().chain(rest.iter().copied()).chain([(scales, 0), code_scales]).collect();
    p.call(label, g.kernel(), g.groups(), &binds, flops);
}

impl SingleBlock {
    /// FLUX.2 Klein 4B's: 3072 wide, 24 heads of 128.
    pub fn klein(tokens: u32, bounded: bool) -> SingleBlock {
        SingleBlock { tokens, width: 3072, heads: 24, bounded, f8: false, eight: Eight::Floats, int8_scores: false }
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

    /// The shift a bounded softmax takes for scores bounded at `bound` (`Attention::shift`), if it can: none under
    /// 70; past it, `bound - 70`, which keeps the largest weight at `exp(70)` and the smallest, `exp(70 - 2 bound)`,
    /// a float's normal number (above `exp(-87.3)`) up to a bound of 78.
    pub fn shift(bound: f32) -> Option<f32> {
        if bound < Self::BOUNDED_UNDER {
            Some(0.0)
        } else if bound < 78.0 {
            Some(bound - Self::BOUNDED_UNDER)
        } else {
            None
        }
    }

    /// Keys an attention takes at a time, and the blocks of them its walk is a whole number of (`Attention::walk`).
    /// It reads whole blocks: the buffer of queries, keys and values goes on to the end of the last block walked
    /// (`key_slack` rows more, read and never used).
    pub const KEYS: u32 = 64;
    pub const WALK: u32 = 8;

    /// Rows past `tokens` that an attention over them reads.
    pub fn key_slack(tokens: u32) -> u32 {
        tokens.next_multiple_of(Self::KEYS * Self::WALK) - tokens
    }

    /// A buffer's size in bytes.
    pub fn bytes(&self, slot: Slot) -> u64 {
        let (t, w, d) = (self.tokens as u64, self.width as u64, self.dim() as u64);
        let number = if self.f8 { 1 } else { 2 };
        match slot {
            Slot::Input | Slot::Normed | Slot::Output => t * w * 2,
            Slot::Mods => 3 * w * 2,
            Slot::First => 9 * w * w * number,
            Slot::Second => w * 4 * w * number,
            Slot::FirstScales => 9 * w * 4,
            Slot::SecondScales => w * 4,
            Slot::Codes => t * 4 * w,
            Slot::CodeScales => t * 4,
            Slot::QueryScale | Slot::KeyScale => d * 2,
            Slot::Turns => t * d * 4,
            Slot::Qkv => (t + Self::key_slack(self.tokens) as u64) * 3 * w * 2,
            Slot::QkCodes => (t + Self::key_slack(self.tokens) as u64) * 3 * w,
            Slot::QueryCodeScales | Slot::KeyCodeScales => (t + Self::key_slack(self.tokens) as u64) * self.heads as u64 * 4,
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
        assert!(tokens >= 128, "a block of 128 tokens must fit");
        let (bf, qkv, joined) = (Elem::Bf16, 3 * width, 4 * width);
        // The tile that multiplies fastest, and the pair of half tiles that holds as many sums (`docs/BENCH.md`).
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));

        let norm = Norm { tokens, width, elem: bf, mods: bf, shift_at: 0, scale_at: width, eps: 1e-6 };
        let first = Gemm::new(tokens, qkv, width, bf, tile);
        let qk = QkRope {
            tokens,
            heads,
            dim,
            stride: qkv,
            q_at: 0,
            k_at: width,
            elem: bf,
            scales: bf,
            eps: 1e-6,
            halves: false,
            side: Side::Both,
            turned: dim,
            norm: true,
            position: false,
            codes: self.int8_scores,
        };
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
            keys: Self::KEYS,
            narrow: 32,
            bounded: self.bounded,
            shift: 0.0,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: false,
            parts: 1,
            walk: SingleBlock::WALK,
            kv_tokens: 0,
            kv_stride: 0,
            int8: self.int8_scores,
        };
        // The queries' and keys' kernel, and the attention, bind the bytes too.
        let qk_slots: Vec<Slot> = if self.int8_scores {
            vec![Slot::Qkv, Slot::QueryScale, Slot::KeyScale, Slot::Turns, Slot::QkCodes, Slot::QueryCodeScales, Slot::KeyCodeScales]
        } else {
            vec![Slot::Qkv, Slot::QueryScale, Slot::KeyScale, Slot::Turns]
        };
        let attention_slots: Vec<Slot> = if self.int8_scores {
            vec![Slot::QkCodes, Slot::QkCodes, Slot::Qkv, Slot::Joined, Slot::QueryCodeScales, Slot::KeyCodeScales]
        } else {
            vec![Slot::Qkv, Slot::Qkv, Slot::Qkv, Slot::Joined]
        };
        // The MLP's halves are 3 x width outputs each, a pair 3 x width rows apart in the weights.
        let pairs = Gemm { w_at: qkv, pair: qkv, out_stride: joined, out_at: width, ..Gemm::new(tokens, qkv, width, bf, half_tiles) }.cached();
        let second = Gemm { plus: Some(Plus::Gated(2 * width)), ..Gemm::new(tokens, width, joined, bf, tile) };

        let part = |name, kernel, groups, buffers: &[Slot], flops: f64| Part { name, kernel, groups, buffers: buffers.to_vec(), flops };
        let (t, w) = (tokens as f64, width as f64);
        if self.f8 {
            // The same block with its two layers in 8-bit floats: each layer's input packed first.
            let (kind, int8) = (self.eight, self.eight.int8());
            let eight = |g: Gemm| Gemm { a: Elem::F8E4M3, w: Elem::F8E4M3, scales: true, row_scales: true, int8, ..g };
            let (first, pairs, second) = (eight(first), eight(pairs), eight(second));
            let (pack_normed, pack_joined) = (kind.pack(tokens, width), kind.pack(tokens, joined));
            use Slot::*;
            return vec![
                part("norm, shift and scale", norm.kernel(), norm.groups(), &[Input, Mods, Normed], 0.0),
                part("first layer's input, in 8 bits", pack_normed.kernel(), pack_normed.groups(), &[Normed, Codes, CodeScales], 0.0),
                part(
                    "first layer: queries, keys, values",
                    first.kernel(),
                    first.groups(),
                    &[Codes, First, Qkv, FirstScales, CodeScales],
                    2.0 * t * w * 3.0 * w,
                ),
                part("queries and keys, norm and RoPE", qk.kernel(), qk.groups(), &qk_slots, 0.0),
                part("attention", attention.kernel(), attention.groups(), &attention_slots, 4.0 * t * t * w),
                part(
                    "first layer: the MLP, gated",
                    pairs.kernel(),
                    pairs.groups(),
                    &[Codes, First, Joined, FirstScales, CodeScales],
                    2.0 * t * w * 6.0 * w,
                ),
                part("second layer's input, in 8 bits", pack_joined.kernel(), pack_joined.groups(), &[Joined, Codes, CodeScales], 0.0),
                part(
                    "second layer, gate and sum",
                    second.kernel(),
                    second.groups(),
                    &[Codes, Second, Output, Input, Mods, SecondScales, CodeScales],
                    2.0 * t * w * 4.0 * w,
                ),
            ];
        }
        vec![
            part("norm, shift and scale", norm.kernel(), norm.groups(), &[Slot::Input, Slot::Mods, Slot::Normed], 0.0),
            part(
                "first layer: queries, keys, values",
                first.kernel(),
                first.groups(),
                &[Slot::Normed, Slot::First, Slot::Qkv],
                2.0 * t * w * 3.0 * w,
            ),
            part("queries and keys, norm and RoPE", qk.kernel(), qk.groups(), &qk_slots, 0.0),
            part("attention", attention.kernel(), attention.groups(), &attention_slots, 4.0 * t * t * w),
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
    /// Text tokens and image tokens (a 1024 x 1024 image is 4096): any numbers from 128 up.
    pub txt: u32,
    pub img: u32,
    /// Tokens of the reference pictures the image is made from: after the image's in the plan's `latents`, clean, read
    /// by every token and predicted for none.
    pub refs: u32,
    /// Passes run together on the same latents and timestep, each with its own prompt: 1, or 2 for a guided
    /// step (the prompt and the empty prompt).
    pub batch: u32,
    pub bounded: bool,
    /// For a sampling of so many steps: the plan ends with the step itself, and holds every step's timestep
    /// vector, so that a sampling is the plan run once a step with nothing read or written in between. With a
    /// batch of 2 the step is guided (the empty prompt's pass, then the prompt's); with 1 it is plain, as a
    /// model distilled to sample without guidance wants it. `None` for a bare pass.
    pub sampling: Option<u32>,
    /// The blocks' large products in 8-bit floats (`SingleBlock::f8`, and the two-stream blocks' likewise); their
    /// weights are then inputs named `{name}.codes` and `{name}.scales`, packed as they load (`load::packed_f8`).
    pub f8: bool,
    /// With `f8`: 8-bit floats or integers (`SingleBlock::eight`).
    pub eight: Eight,
    /// The attentions' scores from queries and keys in signed bytes (`SingleBlock::int8_scores`).
    pub int8_scores: bool,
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

    /// The plan. Given before a run: `latents` (img x 128, read by every pass of the batch), `context` (for each
    /// pass, txt x 7680), `vec` and `turns` (a token's pairs of cos and sin, text tokens first); the result is
    /// `prediction` (for each pass, img x 128). Weights are named as the model's files name them. All bf16 but
    /// the turns. In the buffers written on the way a pass's tokens follow each other, text first: the layers
    /// run over all the passes' rows at once, the attentions a pass at a time.
    pub fn plan(&self) -> Plan {
        let (w, dim, heads, txt, img) = (Self::WIDTH, Self::DIM, Self::HEADS, self.txt, self.img);
        // (The image's stream: its tokens, then the references'.)
        let shown = img + self.refs;
        let (t, batch) = (txt + shown, self.batch);
        let all = batch * t;
        assert!(batch >= 1 && txt >= 128 && img >= 128, "a block of 128 tokens must fit the text and the image");
        let bf = Elem::Bf16;
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        // The bytes of `rows` rows of `numbers` bf16: a buffer's size, or where a row starts in it.
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64 * if g.pair == 0 { 1.0 } else { 2.0 };

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(shown, Self::LATENT), Kind::Input);
        let context = p.buffer("context", rows_of(batch * txt, Self::CONTEXT), Kind::Input);
        let steps = self.sampling.unwrap_or(1);
        let vec = p.buffer("vec", rows_of(steps * Self::VEC_ROWS, w), Kind::Input);
        let turns = p.buffer("turns", t as u64 * dim as u64 * 4, Kind::Input);
        // Written on the way: the tokens (two buffers, a block reading one and writing the other), the normed
        // tokens, queries, keys and values, and the second layer's input, which the two-stream blocks use as the
        // attention's result (a token's 3072) followed by the MLP's hidden numbers (a token's 9216).
        let (a, b) = (p.buffer("tokens.a", rows_of(all, w), Kind::Scratch), p.buffer("tokens.b", rows_of(all, w), Kind::Scratch));
        let normed = p.buffer("normed", rows_of(all, w), Kind::Scratch);
        // (An attention reads whole blocks of keys: past the last pass's tokens, to the end of their block.)
        let qkv = p.buffer("qkv", rows_of(all + SingleBlock::key_slack(t), 3 * w), Kind::Scratch);
        p.zeros_from(qkv, rows_of(all, 3 * w));
        let joined = p.buffer("joined", rows_of(all, 4 * w), Kind::Scratch);
        // With bytes for scores: the queries' and keys' bytes at their numbers' places in `qkv` (a byte a number),
        // and their scales, a float a token's head.
        let int8_scores = self.int8_scores;
        let slack_rows = all + SingleBlock::key_slack(t);
        let bytes_at = |first: u32| first as u64 * 3 * w as u64;
        let scales_at = |first: u32| first as u64 * heads as u64 * 4;
        let (qk_codes, q_code_scales, k_code_scales) = if int8_scores {
            let codes = p.buffer("qk.codes", bytes_at(slack_rows), Kind::Scratch);
            let (q, k) =
                (p.buffer("qk.query_scales", scales_at(slack_rows), Kind::Scratch), p.buffer("qk.key_scales", scales_at(slack_rows), Kind::Scratch));
            p.zeros_from(codes, bytes_at(all));
            p.zeros_from(q, scales_at(all));
            p.zeros_from(k, scales_at(all));
            (codes, q, k)
        } else {
            (0, 0, 0)
        };
        let prediction = p.buffer("prediction", rows_of(batch * img, Self::LATENT), Kind::Output);
        let weight = |p: &mut Plan, name: &str, outs: u32, ins: u32| p.buffer(name, rows_of(outs, ins), Kind::Weight);
        // In 8 bits, a block's layer: its input packed with a scale a token into `codes`, its weights packed as they
        // load (`{name}.codes`, `{name}.scales`), its sums multiplied by both scales. Else the layer in bf16. `a`
        // is the input's binding, `rest` what the product binds after its weights.
        let (f8, eight) = (self.f8, self.eight);
        let (codes, code_scales) = if f8 {
            (p.buffer("f8.codes", all as u64 * 4 * w as u64, Kind::Scratch), p.buffer("f8.scales", all as u64 * 4, Kind::Scratch))
        } else {
            (0, 0)
        };
        let layer = |p: &mut Plan, label: String, g: Gemm, name: &str, outs: u32, a: (usize, u64), rest: &[(usize, u64)]| {
            if !f8 {
                let weights = p.buffer(name, rows_of(outs, g.k), Kind::Weight);
                let binds: Vec<_> = [a, (weights, 0)].into_iter().chain(rest.iter().copied()).collect();
                p.call(label, g.kernel(), g.groups(), &binds, flops(&g));
                return;
            }
            let wcodes = p.buffer(&format!("{name}.codes"), outs as u64 * g.k as u64, Kind::Input);
            p.buffers[wcodes].parts = vec![name.to_string()];
            let wscales = p.buffer(&format!("{name}.scales"), outs as u64 * 4, Kind::Input);
            let pack = eight.pack(g.m, g.k);
            p.call(format!("{label}: its input in 8 bits"), pack.kernel(), pack.groups(), &[a, (codes, 0), (code_scales, 0)], 0.0);
            let g = Gemm { a: Elem::F8E4M3, w: Elem::F8E4M3, scales: true, row_scales: true, int8: eight.int8(), ..g };
            let binds: Vec<_> = [(codes, 0), (wcodes, 0)].into_iter().chain(rest.iter().copied()).chain([(wscales, 0), (code_scales, 0)]).collect();
            p.call(label, g.kernel(), g.groups(), &binds, flops(&g));
        };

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
        let (text_in, image_in) = (Gemm::new(txt, w, Self::CONTEXT, bf, tile), Gemm::new(shown, w, Self::LATENT, bf, tile));
        let (text_weights, image_weights) = (weight(&mut p, "txt_in.weight", w, Self::CONTEXT), weight(&mut p, "img_in.weight", w, Self::LATENT));
        for s in 0..batch {
            let binds = [(context, rows_of(s * txt, Self::CONTEXT)), (text_weights, 0), (a, rows_of(s * t, w))];
            p.call(format!("text in, pass {s}"), text_in.kernel(), text_in.groups(), &binds, flops(&text_in));
            let binds = [(latents, 0), (image_weights, 0), (a, rows_of(s * t + txt, w))];
            p.call(format!("image in, pass {s}"), image_in.kernel(), image_in.groups(), &binds, flops(&image_in));
        }

        // Two-stream blocks: the tokens are read from `a` and end in `a`, through `b`. A stream's rows of a
        // buffer are bound from where they start.
        let streams = [("txt", 0u32, txt, mods_txt), ("img", txt, shown, mods_img)];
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
            keys: SingleBlock::KEYS,
            narrow: 32,
            bounded: self.bounded,
            shift: 0.0,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: false,
            parts: 1,
            walk: SingleBlock::WALK,
            kv_tokens: 0,
            kv_stride: 0,
            int8: int8_scores,
        };
        for n in 0..Self::DOUBLE {
            for (s, (name, first, rows, mods)) in (0..batch).flat_map(|s| streams.map(|stream| (s, stream))) {
                let (at, first) = (format!("double_blocks.{n}.{name}_attn"), s * t + first);
                let norm = Norm { tokens: rows, width: w, elem: bf, mods: bf, shift_at: 0, scale_at: w, eps: 1e-6 };
                let binds = [(a, rows_of(first, w)), (mods, 0), (normed, rows_of(first, w))];
                p.call(format!("{n} {name} {s}: norm, shift and scale"), norm.kernel(), norm.groups(), &binds, 0.0);
                let g = Gemm::new(rows, 3 * w, w, bf, tile);
                let (label, input) = (format!("{n} {name} {s}: queries, keys, values"), (normed, rows_of(first, w)));
                layer(&mut p, label, g, &format!("{at}.qkv.weight"), 3 * w, input, &[(qkv, rows_of(first, 3 * w))]);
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
                    turned: dim,
                    norm: true,
                    position: false,
                    codes: int8_scores,
                };
                let queries = p.buffer(&format!("{at}.norm.query_norm.scale"), dim as u64 * 2, Kind::Weight);
                let keys = p.buffer(&format!("{at}.norm.key_norm.scale"), dim as u64 * 2, Kind::Weight);
                // (A token's turns are its place's, whatever the pass.)
                let mut binds = vec![(qkv, rows_of(first, 3 * w)), (queries, 0), (keys, 0), (turns, (first - s * t) as u64 * dim as u64 * 4)];
                if int8_scores {
                    binds.extend([(qk_codes, bytes_at(first)), (q_code_scales, scales_at(first)), (k_code_scales, scales_at(first))]);
                }
                p.call(format!("{n} {name} {s}: queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
            }
            for s in 0..batch {
                let binds = if int8_scores {
                    let (codes, scales) = (bytes_at(s * t), scales_at(s * t));
                    vec![
                        (qk_codes, codes),
                        (qk_codes, codes),
                        (qkv, rows_of(s * t, 3 * w)),
                        (joined, rows_of(s * t, w)),
                        (q_code_scales, scales),
                        (k_code_scales, scales),
                    ]
                } else {
                    vec![(qkv, rows_of(s * t, 3 * w)), (qkv, rows_of(s * t, 3 * w)), (qkv, rows_of(s * t, 3 * w)), (joined, rows_of(s * t, w))]
                };
                p.call(format!("{n}: attention, pass {s}"), attention.kernel(), attention.groups(), &binds, 4.0 * t as f64 * t as f64 * w as f64);
            }
            for (s, (name, first, rows, mods)) in (0..batch).flat_map(|s| streams.map(|stream| (s, stream))) {
                let first = s * t + first;
                // tokens + gate * proj(attention), into `b`.
                let g = Gemm { plus: Some(Plus::Gated(2 * w)), ..Gemm::new(rows, w, w, bf, tile) };
                let (label, weights) =
                    (format!("{n} {name} {s}: attention's layer, gate and sum"), format!("double_blocks.{n}.{name}_attn.proj.weight"));
                let rest = [(b, rows_of(first, w)), (a, rows_of(first, w)), (mods, 0)];
                layer(&mut p, label, g, &weights, w, (joined, rows_of(first, w)), &rest);
                // The MLP on that, normed with the second shift and scale; its result gated and summed, into `a`.
                let norm = Norm { tokens: rows, width: w, elem: bf, mods: bf, shift_at: 3 * w, scale_at: 4 * w, eps: 1e-6 };
                let binds = [(b, rows_of(first, w)), (mods, 0), (normed, rows_of(first, w))];
                p.call(format!("{n} {name} {s}: second norm, shift and scale"), norm.kernel(), norm.groups(), &binds, 0.0);
                // (The MLP's hidden numbers follow all the passes' attention results in `joined`.)
                let hidden = rows_of(all, w) + rows_of(first, 3 * w);
                let g = Gemm { pair: 3 * w, ..Gemm::new(rows, 3 * w, w, bf, half_tiles) }.cached();
                let (label, weights) = (format!("{n} {name} {s}: the MLP, gated"), format!("double_blocks.{n}.{name}_mlp.0.weight"));
                layer(&mut p, label, g, &weights, 6 * w, (normed, rows_of(first, w)), &[(joined, hidden)]);
                let g = Gemm { plus: Some(Plus::Gated(5 * w)), ..Gemm::new(rows, w, 3 * w, bf, tile) };
                let (label, weights) = (format!("{n} {name} {s}: second layer, gate and sum"), format!("double_blocks.{n}.{name}_mlp.2.weight"));
                let rest = [(a, rows_of(first, w)), (b, rows_of(first, w)), (mods, 0)];
                layer(&mut p, label, g, &weights, w, (joined, hidden), &rest);
            }
        }

        // Single-stream blocks over text and image together, each reading one of the two buffers of tokens and
        // writing the other.
        let block = SingleBlock { tokens: all, width: w, heads, bounded: self.bounded, f8, eight, int8_scores };
        let (parts, by_pass) = (block.parts(), SingleBlock { tokens: t, ..block }.parts());
        let (mut from, mut to) = (a, b);
        for n in 0..Self::SINGLE {
            let names = single_block_weights(n);
            for (i, part) in parts.iter().enumerate() {
                // The queries' and keys' kernel and the attention work on one pass's tokens.
                let alone = part.buffers.contains(&Slot::Turns) || part.name == "attention";
                for s in 0..if alone { batch } else { 1 } {
                    let part = if alone { &by_pass[i] } else { part };
                    let mut binds = Vec::with_capacity(part.buffers.len());
                    for slot in &part.buffers {
                        let bind = match slot {
                            Slot::Input => (from, 0),
                            Slot::Output => (to, 0),
                            Slot::Mods => (mods_single, 0),
                            Slot::Turns => (turns, 0),
                            Slot::Normed => (normed, 0),
                            Slot::Qkv => (qkv, if alone { rows_of(s * t, 3 * w) } else { 0 }),
                            Slot::Joined => (joined, if alone { rows_of(s * t, 4 * w) } else { 0 }),
                            Slot::Codes => (codes, 0),
                            Slot::CodeScales => (code_scales, 0),
                            Slot::QkCodes => (qk_codes, if alone { bytes_at(s * t) } else { 0 }),
                            Slot::QueryCodeScales => (q_code_scales, if alone { scales_at(s * t) } else { 0 }),
                            Slot::KeyCodeScales => (k_code_scales, if alone { scales_at(s * t) } else { 0 }),
                            Slot::First | Slot::Second if f8 => {
                                let name = &names.iter().find(|(s, _)| s == slot).expect("a block's weights are named").1;
                                let i = p.buffer(&format!("{name}.codes"), block.bytes(*slot), Kind::Input);
                                p.buffers[i].parts = vec![name.clone()];
                                (i, 0)
                            }
                            Slot::FirstScales | Slot::SecondScales => {
                                let of = if *slot == Slot::FirstScales { Slot::First } else { Slot::Second };
                                let name = &names.iter().find(|(s, _)| *s == of).expect("a block's weights are named").1;
                                (p.buffer(&format!("{name}.scales"), block.bytes(*slot), Kind::Input), 0)
                            }
                            Slot::First | Slot::Second | Slot::QueryScale | Slot::KeyScale => {
                                let name = &names.iter().find(|(s, _)| s == slot).expect("a block's weights are named").1;
                                (p.buffer(name, block.bytes(*slot), Kind::Weight), 0)
                            }
                        };
                        binds.push(bind);
                    }
                    p.call(format!("{n}: {}", part.name), part.kernel.clone(), part.groups, &binds, part.flops);
                }
            }
            (from, to) = (to, from);
        }

        // The image's tokens, normed with the last shift and scale, to a latent's numbers.
        let norm = Norm { tokens: img, width: w, elem: bf, mods: bf, shift_at: 0, scale_at: w, eps: 1e-6 };
        let g = Gemm::new(img, Self::LATENT, w, bf, tile);
        let weights = weight(&mut p, "final_layer.linear.weight", Self::LATENT, w);
        for s in 0..batch {
            let rows = rows_of(s * t + txt, w);
            p.call(
                format!("last norm, shift and scale, pass {s}"),
                norm.kernel(),
                norm.groups(),
                &[(from, rows), (mods_final, 0), (normed, rows)],
                0.0,
            );
            let binds = [(normed, rows), (weights, 0), (prediction, rows_of(s * img, Self::LATENT))];
            p.call(format!("last layer, pass {s}"), g.kernel(), g.groups(), &binds, flops(&g));
        }

        // A sampling's step: the latents kept in floats (`state`: given as the noise, read back as the result)
        // move along the prediction (the guided one of two passes, or one pass's own) and are written as the
        // next pass's input. `steps` holds, for each step, `STEP_ROW` bytes that start with two floats: the step
        // in time and the guidance.
        if self.sampling.is_some() {
            assert!(batch <= 2, "a step has one pass, or two for guidance: the empty prompt's, then the prompt's");
            let state = p.buffer("state", img as u64 * Self::LATENT as u64 * 4, Kind::Input);
            let rows = p.buffer("steps", steps as u64 * Self::STEP_ROW, Kind::Input);
            let step = Guided { numbers: img * Self::LATENT, elem: bf, passes: batch };
            let name = if batch == 2 { "guided step" } else { "step" };
            p.call(name, step.kernel(), step.groups(), &[(prediction, 0), (state, 0), (latents, 0), (rows, 0)], 0.0);
        }
        p
    }

    /// Bytes of a step's row in the plan's `steps` buffer, and of a step's timestep vector in `vec`: what a
    /// step's run shifts those two buffers' bindings by (`Gpu::run_plan_shifted`).
    pub const STEP_ROW: u64 = 256;
    pub const VEC_STEP: u64 = Self::VEC_ROWS as u64 * Self::WIDTH as u64 * 2;

    /// The plan's `steps` buffer for a schedule and a guidance.
    pub fn steps(schedule: &[f64], guidance: f32) -> Vec<u8> {
        let mut rows = Vec::with_capacity(schedule.len() * Self::STEP_ROW as usize);
        for pair in schedule.windows(2) {
            rows.extend(((pair[1] - pair[0]) as f32).to_le_bytes());
            rows.extend(guidance.to_le_bytes());
            rows.resize(rows.len().next_multiple_of(Self::STEP_ROW as usize), 0);
        }
        rows
    }

    /// The timesteps of a sampling in `steps` steps, from 1 (noise) to 0 (the image): evenly spaced, then moved
    /// towards the noise by the image's size, as the model was trained to be sampled.
    pub fn schedule(steps: u32, image_tokens: u32) -> Vec<f64> {
        let (a1, b1, a2, b2) = (8.73809524e-05, 1.89833333, 0.00016927, 0.45666666);
        let n = image_tokens as f64;
        let mu = if image_tokens > 4300 {
            a2 * n + b2
        } else {
            let (m_200, m_10) = (a2 * n + b2, a1 * n + b1);
            let a = (m_200 - m_10) / 190.0;
            a * steps as f64 + m_200 - 200.0 * a
        };
        (0..=steps)
            .map(|i| {
                let t = 1.0 - i as f64 / steps as f64;
                if t <= 0.0 { 0.0 } else { mu.exp() / (mu.exp() + (1.0 / t - 1.0)) }
            })
            .collect()
    }

    /// The tokens' places for a prompt of `txt` tokens and an image of `rows` x `cols` latent tokens, text
    /// first: (time, row, column, position in the text).
    pub fn places(txt: u32, rows: u32, cols: u32) -> Vec<[f32; 4]> {
        let text = (0..txt).map(|l| [0.0, 0.0, 0.0, l as f32]);
        text.chain((0..rows).flat_map(|r| (0..cols).map(move |c| [0.0, r as f32, c as f32, 0.0]))).collect()
    }

    /// The places of reference pictures' tokens (each `(rows, columns)`), which follow the image's: each picture at a
    /// time of its own, 10 apart from the image's 0 (the makers' `encode_image_refs`).
    pub fn reference_places(pictures: &[(u32, u32)]) -> Vec<[f32; 4]> {
        let picture = |(i, &(rows, cols)): (usize, &(u32, u32))| {
            let time = 10.0 * (i + 1) as f32;
            (0..rows).flat_map(move |r| (0..cols).map(move |c| [time, r as f32, c as f32, 0.0]))
        };
        pictures.iter().enumerate().flat_map(picture).collect()
    }

    /// One step of a guided sampling, on the CPU: `latents += (to - from) * (without + guidance * (with - without))`,
    /// the two predictions as the plan's `prediction` holds them for a batch of 2 (the empty prompt's pass, then
    /// the prompt's), in bf16. A plan made for a `sampling` ends with a kernel that does this on the card; this is
    /// for a pass run alone.
    pub fn step(latents: &mut [f32], prediction: &[u8], guidance: f32, from: f64, to: f64) {
        let (without, with) = prediction.split_at(prediction.len() / 2);
        let by = (to - from) as f32;
        for ((x, u), c) in latents.iter_mut().zip(without.as_chunks::<2>().0).zip(with.as_chunks::<2>().0) {
            let (u, c) = (from_bf16(u16::from_le_bytes(*u)), from_bf16(u16::from_le_bytes(*c)));
            *x += by * (u + guidance * (c - u));
        }
    }

    /// The plan's `vec` buffer for a timestep, from the two layers of the model's `time_in` as their bf16 bytes.
    /// A sampling keeps a `TimeIn` instead, which reads the layers once.
    pub fn vec(timestep: f32, in_layer: &[u8], out_layer: &[u8]) -> Vec<u8> {
        TimeIn::new(in_layer, out_layer).vec(timestep)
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
        turns(places, Self::AXES, Self::THETA)
    }
}

/// Each token's turns for RoPE over four axes of so many numbers each, their frequencies falling from 1 to
/// `1 / theta`: for each pair of numbers, the cos then the sin of the token's place along the pair's axis times
/// the pair's frequency.
pub fn turns(places: &[[f32; 4]], axes: [u32; 4], theta: f64) -> Vec<f32> {
    let mut turns = Vec::with_capacity(places.len() * axes.iter().sum::<u32>() as usize);
    for place in places {
        for (axis, numbers) in axes.iter().enumerate() {
            for pair in 0..numbers / 2 {
                let frequency = 1.0 / theta.powf(2.0 * pair as f64 / *numbers as f64);
                let (sin, cos) = (place[axis] as f64 * frequency).sin_cos();
                turns.extend([cos as f32, sin as f32]);
            }
        }
    }
    turns
}

/// The model's `time_in`: the two layers that make a timestep the vector every modulation is computed from.
pub struct TimeIn {
    in_layer: Vec<f32>,
    out_layer: Vec<f32>,
}

impl TimeIn {
    const SINES: usize = 256;

    /// From `time_in.in_layer.weight` (3072 x 256) and `time_in.out_layer.weight` (3072 x 3072) as their bf16 bytes.
    pub fn new(in_layer: &[u8], out_layer: &[u8]) -> TimeIn {
        let w = Klein::WIDTH as usize;
        assert!(in_layer.len() == w * Self::SINES * 2 && out_layer.len() == w * w * 2, "time_in's layers are 3072 x 256 and 3072 x 3072 in bf16");
        let numbers = |bytes: &[u8]| -> Vec<f32> { bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect() };
        TimeIn { in_layer: numbers(in_layer), out_layer: numbers(out_layer) }
    }

    /// The plan's `vec` buffer for a timestep (1 at pure noise, 0 at the image): the timestep's sines and
    /// cosines, a layer, `silu`, a layer, and the `silu` every modulation starts with, rounded to bf16 where the
    /// reference implementation rounds. The vector is the buffer's first row; the others are 0.
    pub fn vec(&self, timestep: f32) -> Vec<u8> {
        let w = Klein::WIDTH as usize;
        let mut bytes = vec![0u8; Klein::VEC_ROWS as usize * w * 2];
        for (to, v) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(self.embedded(timestep)) {
            *to = to_bf16(Self::silu(v)).to_le_bytes();
        }
        bytes
    }

    /// `silu`, rounded to bf16 as the reference implementation's is.
    pub fn silu(v: f32) -> f32 {
        from_bf16(to_bf16(v / (1.0 + (-v).exp())))
    }

    /// The timestep's vector itself, before the `silu` every modulation starts with: 3072 numbers, each one a
    /// bf16 holds.
    pub fn embedded(&self, timestep: f32) -> Vec<f32> {
        let round = |x: f32| from_bf16(to_bf16(x));
        // A row times the input, summed in eight parts so that the sums run side by side.
        let layer = |x: &[f32], weights: &[f32]| -> Vec<f32> {
            weights
                .chunks_exact(x.len())
                .map(|row| {
                    let mut sums = [0f32; 8];
                    for (a, b) in row.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                        for i in 0..8 {
                            sums[i] += a[i] * b[i];
                        }
                    }
                    round(sums.iter().sum())
                })
                .collect()
        };
        let silu = |x: Vec<f32>| -> Vec<f32> { x.into_iter().map(|v| round(v / (1.0 + (-v).exp()))).collect() };
        let t = round(1000.0 * round(timestep));
        let half = Self::SINES / 2;
        let angles: Vec<f32> = (0..half).map(|i| t * (-(10000f32.ln()) * i as f32 / half as f32).exp()).collect();
        let sines: Vec<f32> = angles.iter().map(|a| round(a.cos())).chain(angles.iter().map(|a| round(a.sin()))).collect();
        layer(&silu(layer(&sines, &self.in_layer)), &self.out_layer)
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
    fn references_are_read_by_every_token_and_predicted_for_none() {
        let base =
            Klein { txt: 512, img: 4096, refs: 0, batch: 2, bounded: true, sampling: Some(4), f8: false, eight: Eight::Floats, int8_scores: false };
        let (alone, with) = (base.plan(), Klein { refs: 1000, ..base }.plan());
        let bytes = |plan: &Plan, name: &str| plan.buffers[plan.find(name).unwrap()].bytes;
        assert_eq!(alone.calls.len(), with.calls.len());
        assert_eq!((bytes(&with, "latents"), bytes(&with, "turns")), (5096 * 256, 5608 * 128 * 4));
        assert!(["prediction", "state", "vec", "steps"].iter().all(|name| bytes(&alone, name) == bytes(&with, name)));
        let places = Klein::reference_places(&[(2, 3), (1, 2)]);
        assert_eq!((places.len(), places[4], places[7]), (8, [10.0, 1.0, 1.0, 0.0], [20.0, 0.0, 1.0, 0.0]));
    }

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
    fn klein_in_8_bits_packs_the_blocks_large_layers_and_their_inputs() {
        let bf16 =
            Klein { txt: 512, img: 4096, refs: 0, batch: 1, bounded: true, sampling: None, f8: false, eight: Eight::Floats, int8_scores: false }
                .plan();
        let plan = Klein {
            f8: true,
            ..Klein { txt: 512, img: 4096, refs: 0, batch: 1, bounded: true, sampling: None, f8: false, eight: Eight::Floats, int8_scores: false }
        }
        .plan();
        // Each single-stream block's two layers, each two-stream block's four for each stream: packed as they load.
        let codes: Vec<_> = plan.buffers.iter().filter(|b| b.name.ends_with(".codes") && b.kind == Kind::Input).collect();
        assert_eq!(codes.len(), 20 * 2 + 5 * 2 * 4);
        assert!(codes.iter().all(|b| b.parts.len() == 1 && plan.find(&format!("{}.scales", b.parts[0])).is_some()));
        // Their weights a byte a number, and a float a row.
        let w = 3072u64;
        let rows = 20 * (9 * w + w) + 5 * 2 * (3 * w + w + 6 * w + w);
        let numbers = 20 * (9 * w * w + 4 * w * w) + 5 * 2 * (3 * w * w + w * w + 6 * w * w + 3 * w * w);
        assert_eq!(plan.bytes(Kind::Input) - bf16.bytes(Kind::Input), numbers + 4 * rows);
        assert_eq!(bf16.bytes(Kind::Weight) - plan.bytes(Kind::Weight), 2 * numbers);
        // A packing before each layer's input: 2 a single-stream block, 4 a stream of a two-stream block.
        assert_eq!(plan.calls.len(), bf16.calls.len() + 20 * 2 + 5 * 2 * 4);
        assert!(plan.kernels.iter().filter(|k| k.words.is_empty()).all(|k| k.ptx.is_some()));
    }

    #[test]
    fn klein_in_8_bit_integers_multiplies_integers_and_packs_its_inputs_to_them() {
        let base =
            Klein { txt: 512, img: 4096, refs: 0, batch: 1, bounded: true, sampling: None, f8: true, eight: Eight::Floats, int8_scores: false };
        let (floats, ints) = (base.plan(), Klein { eight: Eight::Ints, ..base }.plan());
        let ptx = |plan: &Plan, what: &str| plan.kernels.iter().filter(|k| k.ptx.as_ref().is_some_and(|p| p.text.contains(what))).count();
        // Every product of 8-bit floats becomes one of integers; every packing scales to 127 (0x42FE0000) and rounds
        // to integers.
        let (i8, f8) = ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32");
        assert!(ptx(&ints, i8) > 0 && ptx(&ints, f8) == 0);
        assert_eq!(ptx(&ints, i8), ptx(&floats, f8));
        assert!(ptx(&ints, "0f42FE0000, %f20") > 0 && ptx(&ints, "0f43E00000, %f20") == 0 && ptx(&ints, "e4m3x2") == 0);
        assert_eq!(ints.calls.len(), floats.calls.len());
    }

    #[test]
    fn klein_s_scores_in_bytes_read_its_queries_and_keys_as_bytes_with_their_scales() {
        let base = Klein { txt: 512, img: 4096, refs: 0, batch: 1, bounded: true, sampling: None, f8: true, eight: Eight::Ints, int8_scores: false };
        let (floats, bytes) = (base.plan(), Klein { int8_scores: true, ..base }.plan());
        assert_eq!(bytes.calls.len(), floats.calls.len());
        // Beside `qkv`, slack included: a byte a number, and a float a token's head for the queries and the keys.
        let rows = 4608 + SingleBlock::key_slack(4608) as u64;
        let size = |name: &str| bytes.find(name).map(|i| bytes.buffers[i].bytes);
        let scales = rows * 24 * 4;
        assert_eq!((size("qk.codes"), size("qk.query_scales"), size("qk.key_scales")), (Some(rows * 9216), Some(scales), Some(scales)));
        assert_eq!(bytes.bytes(Kind::Scratch) - floats.bytes(Kind::Scratch), rows * 9216 + 2 * scales);
        // Each of the 25 attentions reads them (six buffers), and each queries' and keys' kernel writes them (seven).
        let binds = |what: &str| {
            bytes
                .calls
                .iter()
                .filter(|c| c.label.ends_with(what) || c.label.contains(&format!("{what}, pass")))
                .map(|c| c.binds.len())
                .collect::<Vec<_>>()
        };
        assert_eq!(binds("attention"), vec![6; 25]);
        assert_eq!(binds("queries and keys, norm and RoPE"), vec![7; 30]);
    }

    #[test]
    fn klein_s_transformer_is_laid_out_whole() {
        let plan =
            Klein { txt: 512, img: 4096, refs: 0, batch: 1, bounded: true, sampling: None, f8: false, eight: Eight::Floats, int8_scores: false }
                .plan();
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
        // A guided step's pair of passes: the same weights, twice the rows written, 5 two-stream blocks of 30
        // runs, 20 single-stream blocks of 8.
        let pair =
            Klein { txt: 512, img: 4096, refs: 0, batch: 2, bounded: true, sampling: None, f8: false, eight: Eight::Floats, int8_scores: false }
                .plan();
        assert_eq!(pair.bytes(Kind::Weight), plan.bytes(Kind::Weight));
        assert_eq!(pair.calls.len(), 4 + 4 + 5 * 30 + 20 * 8 + 4);
        assert_eq!(pair.bytes(Kind::Scratch), 2 * 4608 * 3072 * 2 * 10 + 128 * 3072 * 2 * 17);
        // A sampling's plan: one more run a step, a timestep vector and a row of two floats for every step.
        let sampling =
            Klein { txt: 512, img: 4096, refs: 0, batch: 2, bounded: true, sampling: Some(50), f8: false, eight: Eight::Floats, int8_scores: false }
                .plan();
        assert_eq!(sampling.calls.len(), pair.calls.len() + 1);
        let bytes = |name: &str| sampling.buffers[sampling.find(name).unwrap()].bytes;
        assert_eq!((bytes("vec"), bytes("steps"), bytes("state")), (50 * Klein::VEC_STEP, 50 * 256, 4096 * 128 * 4));
        // A picture whose tokens are no multiple of a block (1280 x 720 is 80 x 45): the same runs, and the keys'
        // buffer goes on to the end of the last eight blocks of 64 keys (4112 tokens: 496 rows more).
        let odd =
            Klein { txt: 512, img: 3600, refs: 0, batch: 2, bounded: true, sampling: Some(4), f8: false, eight: Eight::Floats, int8_scores: false }
                .plan();
        assert_eq!(odd.calls.len(), sampling.calls.len());
        assert_eq!(odd.buffers[odd.find("qkv").unwrap()].bytes, (2 * 4112 + 496) * 9216 * 2);
        assert_eq!((SingleBlock::key_slack(4608), SingleBlock::key_slack(4112), SingleBlock::key_slack(129)), (0, 496, 383));
        // A distilled model's: one pass and a plain step, four times.
        let distilled =
            Klein { txt: 512, img: 4096, refs: 0, batch: 1, bounded: true, sampling: Some(4), f8: false, eight: Eight::Floats, int8_scores: false }
                .plan();
        assert_eq!((distilled.calls.len(), distilled.bytes(Kind::Scratch)), (plan.calls.len() + 1, plan.bytes(Kind::Scratch)));
        assert_eq!(distilled.calls.last().unwrap().label, "step");
        let rows = Klein::steps(&[1.0, 0.75, 0.0], 4.0);
        assert_eq!(
            (rows.len(), &rows[..8], &rows[256..260]),
            (512, &[(-0.25f32).to_le_bytes(), 4f32.to_le_bytes()].concat()[..], &(-0.75f32).to_le_bytes()[..])
        );
        // The schedule runs from noise to image; the places are the text's then the image's.
        let schedule = Klein::schedule(50, 4096);
        assert_eq!((schedule.len(), schedule[0], schedule[50]), (51, 1.0, 0.0));
        assert!(schedule.windows(2).all(|w| w[1] < w[0]));
        let places = Klein::places(2, 2, 3);
        assert_eq!((places.len(), places[1], places[2], places[7]), (8, [0.0, 0.0, 0.0, 1.0], [0.0; 4], [0.0, 1.0, 2.0, 0.0]));
        let mut latents = [1.0f32];
        Klein::step(&mut latents, &[to_bf16(2.0).to_le_bytes(), to_bf16(3.0).to_le_bytes()].concat(), 4.0, 1.0, 0.5);
        assert_eq!(latents[0], 1.0 - 0.5 * (2.0 + 4.0 * 1.0));
        // A token's turns: a place of 0 along an axis leaves that axis's pairs unturned.
        let turns = Klein::turns(&[[0.0, 2.0, 3.0, 0.0]]);
        assert_eq!(turns.len(), 128);
        assert_eq!((turns[0], turns[1], turns[32], turns[33]), (1.0, 0.0, 2.0f32.cos(), 2.0f32.sin()));
    }
}
