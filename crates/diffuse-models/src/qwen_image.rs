//! Qwen-Image's transformer (`QwenImageTransformer2DModel` in diffusers, as Qwen-Image-Edit-2509 and 2511 publish
//! it), written from that code and the weight files: 60 blocks over two streams, the image's and the text's, 3072
//! numbers a token, 24 heads of 128.
//!
//! A block, for each stream with its own weights: a layer norm without weights, modulated by the block's own
//! vectors of the timestep (`* (1 + scale) + shift`); queries, keys and values (with biases), queries and keys
//! normed (root mean square, a weight for each of a head's numbers) and turned (RoPE on pairs); one attention over
//! both streams; the attention's layer, gated, added to the stream; then a norm, modulated, a feed-forward (GELU,
//! tanh approximation, 4 x 3072, with biases), gated, added.
//!
//! The image stream holds the noisy latent's tokens, then the tokens of each picture being edited (encoded by the
//! autoencoder, clean). Their places (RoPE on three axes of 8, 28 and 28 pairs): the picture's index, its row and
//! column counted from its middle. The text's: from past the largest half side on, the same on every axis. In
//! Qwen-Image-Edit-2511 (`zero_cond_t`) the pictures' tokens are modulated at timestep 0, the noise's at the step's.
//!
//! Here the image's tokens come first and the text's after them, so that a prompt of any length is the end of the
//! sequence: the attention reads the keys up to the count of real tokens (`counts`), and one plan runs a prompt
//! and the negative prompt of another length.
//!
//! The blocks' modulation layers are a third of the weights (6.8 billion numbers) and see only the timestep: their
//! vectors for every noise level of a sampling are made once by a plan of their own (`Modulation`), and a pass
//! takes its step's (`mods`, 6.6 MB) as an input. The products of a pass are held in 8 bits (`gemm::pack_int8`, a
//! scale for each 128 numbers of a row) and widened just before each, as LTX-2.5's are.

use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling, Widen8};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Modulate, NormBy, QkRope, RmsNorm, Side};

use crate::flux2::to_bf16;

pub const WIDTH: u32 = 3072;
pub const HEADS: u32 = 24;
pub const DIM: u32 = 128;
pub const BLOCKS: u32 = 60;
/// Numbers of a latent token (16 channels in 2 x 2 patches) and of a text token (Qwen2.5-VL's last state).
pub const LATENT: u32 = 64;
pub const CONTEXT: u32 = 3584;
/// RoPE's pairs on each axis (the picture's index, rows, columns) and their base.
pub const AXES: [u32; 3] = [8, 28, 28];
pub const THETA: f32 = 10_000.0;
/// A block's vectors in `mods`: the image's six (shift, scale, gate of the attention, then of the feed-forward),
/// the image's six at timestep 0 (for the pictures' tokens in 2511), the text's six.
const BLOCK_MODS: u32 = 18 * WIDTH;

/// The transformer laid out for one size of picture and of prompt.
#[derive(Clone, Copy, Debug)]
pub struct QwenImage {
    /// The latent's tokens (rows and columns, a token 16 pixels a side) and those of the pictures being edited: one to
    /// `PICTURES`, the places after the last (0, 0).
    pub noise: (u32, u32),
    pub pictures: [(u32, u32); Self::PICTURES],
    /// Rows for the prompt's tokens: the longest prompt a pass may take (at least 128).
    pub text: u32,
    /// The products' weights in 8 bits, a scale for each `group` numbers of a row; 0 for bf16.
    pub group: u32,
    /// Qwen-Image-Edit-2511's `zero_cond_t`: the picture's tokens modulated at timestep 0.
    pub zero_picture: bool,
}

impl QwenImage {
    pub const GROUP: u32 = 128;
    /// The most pictures an edit reads: the makers say one to three.
    pub const PICTURES: usize = 3;

    pub fn noise_tokens(&self) -> u32 {
        self.noise.0 * self.noise.1
    }

    pub fn image_tokens(&self) -> u32 {
        self.noise_tokens() + self.pictures.iter().map(|(h, w)| h * w).sum::<u32>()
    }

    /// Rows of the joint sequence: the image's tokens, the prompt's, to a multiple of 128.
    pub fn rows(&self) -> u32 {
        (self.image_tokens() + self.text).next_multiple_of(128)
    }

    /// The plan's `counts`: the tokens attended to, for a prompt of `text` tokens.
    pub fn counts(&self, text: u32) -> Vec<u8> {
        assert!(text <= self.text, "a prompt of {text} tokens, the plan holds {}", self.text);
        let mut out = vec![0u8; 16];
        out[..4].copy_from_slice(&(self.image_tokens() + text).to_le_bytes());
        out
    }

    /// Each token's place on the three axes, as `QwenEmbedRope` with `scale_rope` makes them: the image's tokens
    /// (the noise's at index 0, the pictures' from 1 on; rows and columns from `-(h - h / 2)`), then the text's (each at
    /// the same place on every axis, from the largest half side on).
    pub fn places(&self) -> Vec<[i32; 3]> {
        let mut places = Vec::with_capacity((self.image_tokens() + self.text) as usize);
        for (index, (h, w)) in std::iter::once(self.noise).chain(self.pictures).enumerate() {
            let (h0, w0) = ((h - h / 2) as i32, (w - w / 2) as i32);
            for r in 0..h as i32 {
                for c in 0..w as i32 {
                    places.push([index as i32, r - h0, c - w0]);
                }
            }
        }
        let first = std::iter::once(self.noise).chain(self.pictures).map(|(h, w)| (h / 2).max(w / 2)).max().unwrap_or(0) as i32;
        places.extend((0..self.text as i32).map(|j| [first + j; 3]));
        places
    }

    /// The plan's `turns`: for each row of the joint sequence and each of a head's 64 pairs (the index's 8, the
    /// rows' 28, the columns' 28), the cosine and sine of its angle, `place / 10000^(2i / axis)` in floats as the
    /// reference makes them; the padding's rows turn by nothing.
    pub fn turns(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows() as usize * DIM as usize);
        // (`rope_params`: the frequencies in float32, `1 / theta^(arange(0, dim, 2) / dim)`.)
        let frequencies: Vec<Vec<f32>> =
            AXES.iter().map(|&pairs| (0..pairs).map(|i| 1.0 / THETA.powf((2 * i) as f32 / (2 * pairs) as f32)).collect()).collect();
        for place in self.places() {
            for (axis, f) in frequencies.iter().enumerate() {
                for &freq in f {
                    let angle = place[axis] as f32 * freq;
                    out.extend([angle.cos(), angle.sin()]);
                }
            }
        }
        out.resize(self.rows() as usize * DIM as usize, 0.0);
        for pair in out[(self.image_tokens() + self.text) as usize * DIM as usize..].chunks_mut(2) {
            pair[0] = 1.0;
        }
        out
    }

    /// The bytes of one pass's `mods`: from the vectors `Modulation` made (a level a row), the step's level for
    /// the image and the text, and (2511) the level of timestep 0 for the pictures' tokens; the output's two after
    /// every block's.
    pub fn mods(table: &[u8], level: usize, zero: usize) -> Vec<u8> {
        let row = Modulation::ROW as usize * 2;
        let (step, at_zero) = (&table[level * row..][..row], &table[zero * row..][..row]);
        let six = 6 * WIDTH as usize * 2;
        let mut out = Vec::with_capacity((BLOCKS * BLOCK_MODS + 2 * WIDTH) as usize * 2);
        for b in 0..BLOCKS as usize {
            // (`Modulation`'s row: each block's image six, then its text six.)
            let at = b * 2 * six;
            out.extend_from_slice(&step[at..at + six]);
            out.extend_from_slice(&at_zero[at..at + six]);
            out.extend_from_slice(&step[at + six..at + 2 * six]);
        }
        out.extend_from_slice(&step[BLOCKS as usize * 2 * six..]);
        out
    }

    /// The multiply-adds of a pass, doubled.
    pub fn flops(&self) -> f64 {
        let (i, t, w) = (self.image_tokens() as f64, self.text as f64, WIDTH as f64);
        let all = i + t;
        let block = all * (4.0 * w * w + 8.0 * w * w) * 2.0 + 4.0 * all * all * w;
        BLOCKS as f64 * block + 2.0 * (i * LATENT as f64 * w + t * CONTEXT as f64 * w)
    }

    /// The plan of a pass. Given once: `turns` (`QwenImage::turns`); before each pass, `latents` (the image's
    /// tokens x 64 bf16: the noise's, then the picture's, clean), `context` (`text` rows x 3584 bf16: the prompt's
    /// states, then anything), `counts` (`QwenImage::counts`) and `mods` (`QwenImage::mods`). A pass leaves
    /// `velocity`: the noise's tokens x 64 bf16.
    pub fn plan(&self) -> Plan {
        assert!(self.noise_tokens() >= 128 && self.text >= 128, "a block of 128 rows must fit the latent and the prompt");
        let (w, img, txt, rows, noise) = (WIDTH, self.image_tokens(), self.text, self.rows(), self.noise_tokens());
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let size = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64;

        let mut p = Plan::new();
        let latents = p.buffer("latents", size(img, LATENT), Kind::Input);
        let context = p.buffer("context", size(txt, CONTEXT), Kind::Input);
        let turns = p.buffer("turns", rows as u64 * DIM as u64 * 4, Kind::Input);
        let counts = p.buffer("counts", 16, Kind::Input);
        let mods = p.buffer("mods", size(1, BLOCKS * BLOCK_MODS + 2 * w), Kind::Input);
        let velocity = p.buffer("velocity", size(noise, LATENT), Kind::Output);

        let wide = (self.group != 0).then(|| p.buffer("wide", size(4 * w, w), Kind::Scratch));
        let group = self.group;
        // A product's weights: the file's tensors one after another, in 8 bits widened into `wide` just before the
        // product, or as they are.
        let product = |p: &mut Plan, label: &str, buffer: &str, parts: &[String], n: u32, k: u32| -> usize {
            if group == 0 {
                return p.weights(buffer, parts, size(n, k));
            }
            let codes = p.buffer(&format!("{buffer}.codes"), n as u64 * k as u64, Kind::Input);
            p.buffers[codes].parts = parts.to_vec();
            let scales = p.buffer(&format!("{buffer}.scales"), (n * k / group) as u64 * 4, Kind::Input);
            let widen = Widen8 { n, k, group };
            let wide = wide.expect("the 8-bit plan has its widening buffer");
            p.call(format!("{label}: widened"), widen.kernel(), widen.groups(), &[(codes, 0), (scales, 0), (wide, 0)], 0.0);
            wide
        };

        // The streams (the image's, the text's; each in `stream`, and in `between` after a block's attention: a
        // gated sum is not written over its own start, whose last block of rows a product computes twice), a
        // stream's normed input, the joint queries, keys and values and
        // the attention's results (the image's rows, then the text's), the feed-forward's hidden numbers.
        let stream = [p.buffer("stream.image", size(img, w), Kind::Scratch), p.buffer("stream.text", size(txt, w), Kind::Scratch)];
        let between = [p.buffer("between.image", size(img, w), Kind::Scratch), p.buffer("between.text", size(txt, w), Kind::Scratch)];
        let normed = p.buffer("normed", size(img.max(txt), w), Kind::Scratch);
        let qkv = p.buffer("qkv", size(rows, 3 * w), Kind::Scratch);
        let attended = p.buffer("attended", size(rows, w), Kind::Scratch);
        let hidden = p.buffer("hidden", size(img.max(txt), 4 * w), Kind::Scratch);

        // Into the streams: the latents' layer; the prompt's states normed (root mean square, weighted), then
        // their layer.
        let (wi, bi) = (p.buffer("img_in.weight", size(w, LATENT), Kind::Weight), p.buffer("img_in.bias", size(1, w), Kind::Weight));
        let g = Gemm { bias: true, ..Gemm::new(img, w, LATENT, bf, tile) };
        p.call("image in", g.kernel(), g.groups(), &[(latents, 0), (wi, 0), (stream[0], 0), (bi, 0)], flops(&g));
        let norm = RmsNorm { tokens: txt, width: CONTEXT, elem: bf, weights: bf, eps: 1e-6 };
        let wn = p.buffer("txt_norm.weight", size(1, CONTEXT), Kind::Weight);
        let states = p.buffer("context.normed", size(txt, CONTEXT), Kind::Scratch);
        p.call("text, normed", norm.kernel(), norm.groups(), &[(context, 0), (wn, 0), (states, 0)], 0.0);
        let (wt, bt) = (p.buffer("txt_in.weight", size(w, CONTEXT), Kind::Weight), p.buffer("txt_in.bias", size(1, w), Kind::Weight));
        let g = Gemm { bias: true, ..Gemm::new(txt, w, CONTEXT, bf, tile) };
        p.call("text in", g.kernel(), g.groups(), &[(states, 0), (wt, 0), (stream[1], 0), (bt, 0)], flops(&g));

        let attention = Attention {
            heads: HEADS,
            tokens: rows,
            dim: DIM,
            elem: bf,
            scale: 1.0 / (DIM as f32).sqrt(),
            stride: 3 * w,
            q_at: 0,
            k_at: w,
            v_at: 2 * w,
            out_stride: w,
            out_offset: 0,
            threads: 128,
            rows: 64,
            keys: 64,
            narrow: 64,
            bounded: false,
            shift: 0.0,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: true,
            parts: 1,
            walk: 1,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        };
        // (stream, its first row in the joint sequence, its rows, its modules' names, where its vectors are in a
        // block's, and the pictures' tokens' vectors.)
        let level = self.zero_picture.then(|| (p.buffer("levels", img as u64 * 4, Kind::Input), 6 * w));
        let streams = [
            (0usize, 0u32, img, ["to_q", "to_k", "to_v", "to_out.0", "norm_q", "norm_k"], "img", 0u32, level),
            (1, img, txt, ["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "norm_added_q", "norm_added_k"], "txt", 12 * w, None),
        ];
        for b in 0..BLOCKS {
            let block = |part: &str| format!("transformer_blocks.{b}.{part}");
            let weight = |p: &mut Plan, part: &str, bytes: u64| p.buffer(&block(part), bytes, Kind::Weight);
            let base = |at: u32| (b * BLOCK_MODS + at) as u64 * 2;
            for &(s, first, t, names, l, at, level) in &streams {
                let m = Modulate { tokens: t, width: w, elem: bf, norm: NormBy::Layer, eps: 1e-6, levels: level.map(|(_, apart)| apart) };
                let mut binds = vec![(stream[s], 0), (mods, base(at + w)), (mods, base(at)), (normed, 0)];
                binds.extend(level.map(|(levels, _)| (levels, 0)));
                p.call(format!("{b} {l}: norm"), m.kernel(), m.groups(), &binds, 0.0);
                let parts: Vec<String> = names[..3].iter().map(|x| block(&format!("attn.{x}.weight"))).collect();
                let weights = product(&mut p, &format!("{b} {l}"), &block(&format!("attn.{l}_qkv")), &parts, 3 * w, w);
                let biases: Vec<String> = names[..3].iter().map(|x| block(&format!("attn.{x}.bias"))).collect();
                let bias = p.weights(&block(&format!("attn.{l}_qkv.bias")), &biases, size(1, 3 * w));
                let g = Gemm { bias: true, ..Gemm::new(t, 3 * w, w, bf, tile) };
                let binds = [(normed, 0), (weights, 0), (qkv, size(first, 3 * w)), (bias, 0)];
                p.call(format!("{b} {l}: queries, keys, values"), g.kernel(), g.groups(), &binds, flops(&g));
                let qk = QkRope {
                    tokens: t,
                    heads: HEADS,
                    dim: DIM,
                    stride: 3 * w,
                    q_at: 0,
                    k_at: w,
                    elem: bf,
                    scales: bf,
                    eps: 1e-6,
                    halves: false,
                    side: Side::Both,
                    turned: DIM,
                    norm: true,
                    position: false,
                    codes: false,
                };
                let (qs, ks) = (
                    weight(&mut p, &format!("attn.{}.weight", names[4]), size(1, DIM)),
                    weight(&mut p, &format!("attn.{}.weight", names[5]), size(1, DIM)),
                );
                let binds = [(qkv, size(first, 3 * w)), (qs, 0), (ks, 0), (turns, first as u64 * DIM as u64 * 4)];
                p.call(format!("{b} {l}: queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
            }
            p.call(
                format!("{b}: attention"),
                attention.kernel(),
                attention.groups(),
                &[(qkv, 0), (qkv, 0), (qkv, 0), (attended, 0), (counts, 0)],
                4.0 * rows as f64 * rows as f64 * w as f64,
            );
            for &(s, first, t, names, l, at, level) in &streams {
                let out = names[3];
                let weights =
                    product(&mut p, &format!("{b} {l}"), &block(&format!("attn.{out}.weight")), &[block(&format!("attn.{out}.weight"))], w, w);
                let bias = weight(&mut p, &format!("attn.{out}.bias"), size(1, w));
                let g = Gemm { bias: true, plus: Some(Plus::Gated(2 * w)), levels: level.map(|(_, apart)| apart), ..Gemm::new(t, w, w, bf, tile) };
                let mut binds = vec![(attended, size(first, w)), (weights, 0), (between[s], 0), (stream[s], 0), (mods, base(at)), (bias, 0)];
                binds.extend(level.map(|(levels, _)| (levels, 0)));
                p.call(format!("{b} {l}: attention's layer, gated"), g.kernel(), g.groups(), &binds, flops(&g));

                let m = Modulate { tokens: t, width: w, elem: bf, norm: NormBy::Layer, eps: 1e-6, levels: level.map(|(_, apart)| apart) };
                let mut binds = vec![(between[s], 0), (mods, base(at + 4 * w)), (mods, base(at + 3 * w)), (normed, 0)];
                binds.extend(level.map(|(levels, _)| (levels, 0)));
                p.call(format!("{b} {l}: feed-forward, norm"), m.kernel(), m.groups(), &binds, 0.0);
                let mlp = |x: &str| block(&format!("{l}_mlp.net.{x}"));
                let weights = product(&mut p, &format!("{b} {l} ff"), &mlp("0.proj.weight"), &[mlp("0.proj.weight")], 4 * w, w);
                let bias = p.buffer(&mlp("0.proj.bias"), size(1, 4 * w), Kind::Weight);
                let g = Gemm { bias: true, gelu: true, tanh: true, ..Gemm::new(t, 4 * w, w, bf, tile) };
                p.call(format!("{b} {l}: feed-forward"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (hidden, 0), (bias, 0)], flops(&g));
                let weights = product(&mut p, &format!("{b} {l} ff"), &mlp("2.weight"), &[mlp("2.weight")], w, 4 * w);
                let bias = p.buffer(&mlp("2.bias"), size(1, w), Kind::Weight);
                let g =
                    Gemm { bias: true, plus: Some(Plus::Gated(5 * w)), levels: level.map(|(_, apart)| apart), ..Gemm::new(t, w, 4 * w, bf, tile) };
                let mut binds = vec![(hidden, 0), (weights, 0), (stream[s], 0), (between[s], 0), (mods, base(at)), (bias, 0)];
                binds.extend(level.map(|(levels, _)| (levels, 0)));
                p.call(format!("{b} {l}: feed-forward's layer, gated"), g.kernel(), g.groups(), &binds, flops(&g));
            }
        }

        // Out: the noise's tokens, a layer norm modulated by the output's scale then shift, the last layer.
        let out = (BLOCKS * BLOCK_MODS) as u64 * 2;
        let m = Modulate { tokens: noise, width: w, elem: bf, norm: NormBy::Layer, eps: 1e-6, levels: None };
        p.call("the last norm", m.kernel(), m.groups(), &[(stream[0], 0), (mods, out), (mods, out + w as u64 * 2), (normed, 0)], 0.0);
        let (wo, bo) = (p.buffer("proj_out.weight", size(LATENT, w), Kind::Weight), p.buffer("proj_out.bias", size(1, LATENT), Kind::Weight));
        // (64 outputs: tiles of 64 columns.)
        let g = Gemm { bias: true, ..Gemm::new(noise, LATENT, w, bf, Tiling::workgroup(128, 128, 64, 64)) };
        p.call("velocity", g.kernel(), g.groups(), &[(normed, 0), (wo, 0), (velocity, 0), (bo, 0)], flops(&g));
        p
    }
}

/// The modulation of every block for a sampling's noise levels: the timestep's sines, `linear_1`, SiLU,
/// `linear_2` (the timestep's vector), SiLU, then each block's `img_mod` and `txt_mod` and the output's
/// `norm_out.linear`, all in bf16 as the reference runs them. Its weights are on the card only while it runs.
#[derive(Clone, Copy, Debug)]
pub struct Modulation {
    /// Noise levels (at most 128): a sampling's steps, and timestep 0 for the pictures' tokens.
    pub levels: u32,
}

impl Modulation {
    /// The numbers of a level's row of `table`: each block's image six and text six, then the output's scale and
    /// shift.
    pub const ROW: u32 = BLOCKS * 12 * WIDTH + 2 * WIDTH;

    /// The plan's `time.input`: for each level, the sines of its timestep as the pipeline hands it over (the
    /// scheduler's `sigma * 1000` in bf16, over 1000 in bf16 again) times 1000, 256 numbers, cosines first, in
    /// bf16; rows to 128.
    pub fn time_input(sigmas: &[f32]) -> Vec<u8> {
        assert!(sigmas.len() <= 128, "at most 128 noise levels");
        let mut out = Vec::with_capacity(128 * 256 * 2);
        let exponent = -(10000f64.ln() as f32);
        let bf = |v: f32| crate::flux2::from_bf16(to_bf16(v));
        for &sigma in sigmas {
            let t = bf(bf(sigma * 1000.0) / 1000.0);
            let angles: Vec<f32> = (0..128).map(|i| 1000.0 * (t * (exponent * i as f32 / 128.0).exp())).collect();
            for a in &angles {
                out.extend(to_bf16(a.cos()).to_le_bytes());
            }
            for a in &angles {
                out.extend(to_bf16(a.sin()).to_le_bytes());
            }
        }
        out.resize(128 * 256 * 2, 0);
        out
    }

    /// Given `time.input`; leaves `table` (levels x `ROW` bf16).
    pub fn plan(&self) -> Plan {
        assert!(self.levels >= 1 && self.levels <= 128, "1 to 128 levels");
        let (w, bf) = (WIDTH, Elem::Bf16);
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let size = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64;
        let mut p = Plan::new();
        let input = p.buffer("time.input", size(128, 256), Kind::Input);
        let table = p.buffer("table", size(self.levels, Self::ROW), Kind::Output);
        let hidden = p.buffer("time.hidden", size(128, w), Kind::Scratch);
        let silu = p.buffer("time.silu", size(128, w), Kind::Scratch);
        let out = p.buffer("time.out", size(128, 6 * w), Kind::Scratch);
        let weight = |p: &mut Plan, name: &str, n: u32, k: u32| {
            (p.buffer(&format!("{name}.weight"), size(n, k), Kind::Weight), p.buffer(&format!("{name}.bias"), size(1, n), Kind::Weight))
        };
        let (w1, b1) = weight(&mut p, "time_text_embed.timestep_embedder.linear_1", w, 256);
        let g = Gemm { bias: true, silu: true, ..Gemm::new(128, w, 256, bf, tile) };
        p.call("timestep: first layer", g.kernel(), g.groups(), &[(input, 0), (w1, 0), (hidden, 0), (b1, 0)], flops(&g));
        let (w2, b2) = weight(&mut p, "time_text_embed.timestep_embedder.linear_2", w, w);
        let g = Gemm { bias: true, silu: true, ..Gemm::new(128, w, w, bf, tile) };
        p.call("timestep: its vector, SiLU", g.kernel(), g.groups(), &[(hidden, 0), (w2, 0), (silu, 0), (b2, 0)], flops(&g));
        // Each module's vectors into a scratch of 128 rows, then the levels' rows to their place in `table` (a
        // product's output takes whole blocks of rows; the table holds only the levels').
        let copy = |p: &mut Plan, label: String, n: u32, at: u32| {
            let c = diffuse_spirv::rows::CopyTo { tokens: self.levels, width: n, elem: bf, out_stride: Self::ROW, out_at: at };
            p.call(label, c.kernel(), c.groups(), &[(out, 0), (table, 0)], 0.0);
        };
        for b in 0..BLOCKS {
            for (i, stream) in ["img_mod", "txt_mod"].into_iter().enumerate() {
                let (wm, bm) = weight(&mut p, &format!("transformer_blocks.{b}.{stream}.1"), 6 * w, w);
                let g = Gemm { bias: true, ..Gemm::new(128, 6 * w, w, bf, tile) };
                p.call(format!("{b} {stream}"), g.kernel(), g.groups(), &[(silu, 0), (wm, 0), (out, 0), (bm, 0)], flops(&g));
                copy(&mut p, format!("{b} {stream}: to the table"), 6 * w, (2 * b + i as u32) * 6 * w);
            }
        }
        let (wn, bn) = weight(&mut p, "norm_out.linear", 2 * w, w);
        let g = Gemm { bias: true, ..Gemm::new(128, 2 * w, w, bf, tile) };
        p.call("the output's", g.kernel(), g.groups(), &[(silu, 0), (wn, 0), (out, 0), (bn, 0)], flops(&g));
        copy(&mut p, "the output's: to the table".into(), 2 * w, BLOCKS * 12 * w);
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn several_pictures_follow_each_other_each_at_its_index() {
        let m = QwenImage { noise: (4, 5), pictures: [(2, 3), (12, 2), (0, 0)], ..model() };
        let places = m.places();
        assert_eq!((m.image_tokens(), places.len()), (20 + 6 + 24, (50 + m.text) as usize));
        // The second picture's first token; the prompt's, from the largest half side on.
        assert_eq!((places[19], places[20], places[26], places[50]), ([0, 1, 1], [1, -1, -2], [2, -6, -1], [6; 3]));
        let one = QwenImage { pictures: [(2, 3), (0, 0), (0, 0)], ..m };
        assert_eq!(places[..26], one.places()[..26]);
    }

    #[test]
    fn blocks_the_card_cannot_hold_are_streamed_spread_through_the_model() {
        let plan = QwenImage { noise: (64, 64), pictures: [(64, 64), (0, 0), (0, 0)], text: 300, group: QwenImage::GROUP, zero_picture: true }.plan();
        let blocks = crate::stream::blocks(&plan, "transformer_blocks.");
        assert_eq!(blocks.len(), 60);
        let total = crate::parts::bytes(&plan);
        let block: u64 = blocks[0].iter().map(|&b| plan.buffers[b].bytes).sum();
        // Whole where it fits; at a card 6 blocks short, 8 blocks streamed (6, and 2 for the slots), spread out.
        assert!(crate::stream::choose(&plan, "transformer_blocks.", total).unwrap().is_empty());
        let chosen = crate::stream::choose(&plan, "transformer_blocks.", total - 6 * block).unwrap();
        assert_eq!(chosen.len(), 8);
        let numbers: Vec<usize> = chosen.iter().map(|c| blocks.iter().position(|b| b == c).unwrap()).collect();
        assert_eq!(numbers, [3, 11, 18, 26, 33, 41, 48, 56]);
        // Their calls come one block after another, as the slots need.
        diffuse_vk::block_calls(&plan, &chosen).unwrap();
        diffuse_vk::block_calls(&plan, &blocks).unwrap();
        // The modulation of every step, the blocks' modulation layers in bf16, streams the same way.
        let modulation = Modulation { levels: 41 }.plan();
        let layers = crate::stream::blocks(&modulation, "transformer_blocks.");
        assert_eq!(layers.len(), 60);
        diffuse_vk::block_calls(&modulation, &layers).unwrap();
        // A card that cannot hold the rest even with every block streamed is told so.
        assert!(crate::stream::choose(&plan, "transformer_blocks.", total - 60 * block).is_err());
    }

    fn model() -> QwenImage {
        QwenImage { noise: (8, 16), pictures: [(8, 16), (0, 0), (0, 0)], text: 130, group: QwenImage::GROUP, zero_picture: true }
    }

    #[test]
    fn places_count_from_the_middle_and_the_text_follows_the_largest_half_side() {
        let m = QwenImage { noise: (4, 5), pictures: [(2, 3), (0, 0), (0, 0)], ..model() };
        let places = m.places();
        assert_eq!(places[0], [0, -2, -3]);
        assert_eq!(places[19], [0, 1, 1]);
        assert_eq!(places[20], [1, -1, -2]);
        assert_eq!(places[26], [2; 3]);
        assert_eq!(places[27], [3; 3]);
        // The padding's rows turn by nothing.
        let turns = m.turns();
        assert_eq!(turns.len(), m.rows() as usize * 128);
        assert!(turns[(26 + 130) * 128..].chunks(2).all(|p| p == [1.0, 0.0]));
        // A token at the origin turns by nothing on the axes it is at 0.
        let middle = 2 * 5 + 3;
        assert_eq!(places[middle], [0, 0, 0]);
        assert!(turns[middle * 128..(middle + 1) * 128].chunks(2).all(|p| p == [1.0, 0.0]));
    }

    #[test]
    fn a_pass_s_mods_take_the_step_s_level_and_the_zero_level_for_the_picture() {
        let row = Modulation::ROW as usize * 2;
        let table: Vec<u8> = (0..3).flat_map(|level| vec![level as u8; row]).collect();
        let mods = QwenImage::mods(&table, 1, 2);
        let six = 6 * WIDTH as usize * 2;
        assert_eq!(mods.len(), (BLOCKS * BLOCK_MODS + 2 * WIDTH) as usize * 2);
        assert!(mods[..six].iter().all(|&b| b == 1) && mods[six..2 * six].iter().all(|&b| b == 2) && mods[2 * six..3 * six].iter().all(|&b| b == 1));
        assert!(mods[mods.len() - 2 * WIDTH as usize * 2..].iter().all(|&b| b == 1));
    }

    #[test]
    fn the_plans_read_every_weight_once() {
        let m = QwenImage { group: 0, ..model() };
        let plan = m.plan();
        let numbers: u64 = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.bytes / 2).sum();
        let w = WIDTH as u64;
        let block = 2 * (4 * w * w + 4 * w + 2 * DIM as u64 + 8 * w * w + 5 * w);
        let outer = w * LATENT as u64 + w + CONTEXT as u64 + w * CONTEXT as u64 + w + LATENT as u64 * w + LATENT as u64;
        assert_eq!(numbers, BLOCKS as u64 * block + outer);
        let modulation = Modulation { levels: 41 }.plan();
        let numbers: u64 = modulation.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.bytes / 2).sum();
        assert_eq!(numbers, 256 * w + w + w * w + w + BLOCKS as u64 * 2 * (6 * w * w + 6 * w) + 2 * w * w + 2 * w);
        // In 8 bits: four products a stream a block.
        let codes = QwenImage { group: QwenImage::GROUP, ..model() }.plan().buffers.iter().filter(|b| b.name.ends_with(".codes")).count();
        assert_eq!(codes, (BLOCKS * 2 * 4) as usize);
    }
}
