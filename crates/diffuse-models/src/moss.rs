//! MOSS-Image's transformer (OpenMOSS-Team/MOSS-Image-SFT and -Base; the makers' `pipeline_moss_image.py`), as a plan.
//!
//! One stream, 3072 wide, 24 heads of 128, 42 blocks over the image's tokens then the prompt's. A block: a norm by the
//! root mean square with learnt weights, times `1 + scale`, plus a shift; queries, keys and values, each head's queries
//! and keys normed and turned (RoPE on four axes, a head's halves paired); attention; a layer, gated and added to the
//! stream; the same again for a gated MLP whose two sides are softly capped (`Kb::situ`, 8192 wide). One layer makes
//! every block's shifts, scales and gates from the timestep.
//!
//! The prompt (the last states of Qwen3.5 9B) goes through a layer and two blocks of its own first, which the timestep
//! does not reach: run once a prompt, their result copied into the stream at every step (the makers' code computes it
//! again every step). So are all the steps' modulations, a row a step, which each step reads by an offset.
//!
//! A guided step's two passes run together, each over its own tokens. The makers' guidance leaves one block (22) out of
//! the pass without the prompt: a block starts and ends in the same buffer, so that block runs over the other pass's
//! rows alone.
//!
//! With 8-bit `products` (`flux2::Products`, as Klein's) the blocks' four large products multiply 8-bit numbers.

use crate::flux2::{self, Products, SingleBlock, from_bf16, to_bf16};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Copy, Guided, QkRope, RmsNorm, RmsScale, Side, Situ};

/// MOSS-Image's transformer at a size: from the latents, the prompts' states and the timesteps to the predicted
/// velocity of each pass, and with `sampling` the step.
#[derive(Clone, Copy, Debug)]
pub struct Moss {
    /// Each pass's prompt in tokens. Two for a guided step, the negative prompt's first; the second is not read with
    /// one pass.
    pub prompts: [u32; 2],
    /// Image tokens (16 x 16 pixels each): 128 at least.
    pub img: u32,
    pub batch: u32,
    /// The shift of each block's bounded softmax, for a block whose scores are (`bound`): its learnt scales say, and
    /// a few of the last blocks' are far too large.
    pub bounded: [Option<f32>; Self::LAYERS as usize],
    /// Steps whose modulations the plan holds, and whether it ends with the step.
    pub steps: u32,
    pub sampling: bool,
    /// The block left out of the pass without the prompt.
    pub skipped: Option<u32>,
    /// The file has each block's queries, keys and values as one tensor (ComfyUI's), not three (the makers').
    pub fused: bool,
    /// The blocks' large products in bf16 or in 8 bits. (The MLP's second layer too: what goes into it is capped at 100
    /// (`Kb::situ`), so that it has none of the outliers which other models' keep in floats, and in integers is nearer the
    /// reference than in 8-bit floats: 0.042 against 0.044 on a pass, docs/BENCH.md.)
    pub products: Products,
}

/// The rows a block runs over, and each pass's among them: its first row, its rows, where its count of tokens is in
/// `limits`.
struct Rows {
    first: u32,
    count: u32,
    passes: Vec<(u32, u32, u64)>,
}

/// The buffers a block reads and writes.
struct Buffers {
    normed: usize,
    qkv: usize,
    attended: usize,
    hidden: usize,
    mods: usize,
    limits: usize,
    turns: usize,
    /// In 8 bits: a product's input packed, and a scale a token.
    codes: usize,
    code_scales: usize,
    /// In integers: the queries' and keys' bytes at their numbers' places in `qkv`, and a scale a token's head each.
    qk_codes: usize,
    q_code_scales: usize,
    k_code_scales: usize,
}

const BF: Elem = Elem::Bf16;

fn rows_of(rows: u32, numbers: u32) -> u64 {
    rows as u64 * numbers as u64 * 2
}

impl Moss {
    pub const WIDTH: u32 = 3072;
    pub const HEADS: u32 = 24;
    pub const DIM: u32 = 128;
    pub const HIDDEN: u32 = 8192;
    /// Numbers of an image's token.
    pub const LATENT: u32 = 128;
    /// Numbers of a prompt's token: Qwen3.5 9B's last state.
    pub const CONTEXT: u32 = 4096;
    pub const LAYERS: u32 = 42;
    pub const TEXT_BLOCKS: u32 = 2;
    /// The block the makers' guidance leaves out of the pass without the prompt.
    pub const SKIPPED: u32 = 22;
    /// The timestep's cosines and sines.
    pub const SINES: u32 = 256;
    /// RoPE: reference pictures (none here), the text, rows, columns; the base of their frequencies.
    pub const AXES: [u32; 4] = [32; 4];
    pub const THETA: f64 = 10000.0;
    pub const EPS: f32 = 1e-6;
    /// The makers' sampling: steps, guidance, the shift of the noise levels towards the noise.
    pub const STEPS: u32 = 50;
    pub const GUIDANCE: f32 = 3.0;
    pub const SHIFT: f32 = 5.0;
    /// Bytes between two counts of the `limits` buffer.
    pub const LIMIT_ROW: u64 = 256;
    /// Bytes of a step's row in `steps`, `mods` and `mods.last`: what a step's bindings start further by.
    pub const STEP_ROW: u64 = flux2::Klein::STEP_ROW;
    pub const MODS_ROW: u64 = 6 * Self::WIDTH as u64 * 2;
    pub const LAST_ROW: u64 = 2 * Self::WIDTH as u64 * 2;

    /// Rows of a prompt in the prompts' own buffers: the longest prompt, and a block of 128 at least.
    pub fn txt(&self) -> u32 {
        (0..self.batch).map(|s| self.prompts[s as usize]).max().unwrap_or(0).next_multiple_of(32).max(128)
    }

    /// Rows of a pass in the stream: the image's, then its prompt's to a multiple of 32.
    pub fn tokens(&self, pass: u32) -> u32 {
        self.img + self.prompts[pass as usize].next_multiple_of(32)
    }

    /// Rows of the steps' buffers: whole blocks of 128.
    fn step_rows(&self) -> u32 {
        self.steps.next_multiple_of(128)
    }

    /// What no score of a block can pass, from its learnt scales of queries and keys: their heads are normed to a mean
    /// square of 1, scaled, then turned in pairs (a number and the one half a head after it), and a pair of a query
    /// times a pair of a key is at most their lengths' product.
    pub fn bound(query_scales: &[f32], key_scales: &[f32]) -> f32 {
        let half = Self::DIM as usize / 2;
        assert!(query_scales.len() == 2 * half && key_scales.len() == 2 * half, "a scale a number of a head");
        let pair = |s: &[f32], i: usize| s[i].abs().max(s[i + half].abs());
        (Self::DIM as f32).sqrt() * (0..half).map(|i| pair(query_scales, i) * pair(key_scales, i)).fold(0.0, f32::max)
    }

    /// The plan. Given before a run: `context` (for each pass `txt()` rows of 4096: the prompt's states, anything past
    /// them), `sines` (`sines()`), `turns` and `prompt.turns` (`turns()`), `limits` (`limits()`), `latents` (img x 128)
    /// and, for a sampling, `state` (the same in floats) and `steps`. The calls before the one labelled "image in,
    /// pass 0" run once a sampling (`prepared`); the rest is a step, which reads `mods` and `mods.last` at its row.
    /// The result is `prediction` (for each pass, img x 128).
    pub fn plan(&self) -> Plan {
        let (w, img, batch, txt) = (Self::WIDTH, self.img, self.batch, self.txt());
        assert!(batch == 1 || batch == 2, "one pass, or two for a guided step");
        assert!(img >= 128 && self.steps >= 1, "the image's tokens are a block of 128 at least, a sampling a step");
        assert!((0..batch).all(|s| self.prompts[s as usize] >= 1), "a prompt has tokens");
        let firsts = [0, self.tokens(0)];
        let all: u32 = (0..batch).map(|s| self.tokens(s)).sum();
        let tile = Tiling::workgroup(128, 128, 128, 64);

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(img, Self::LATENT), Kind::Input);
        let context = p.buffer("context", rows_of(batch * txt, Self::CONTEXT), Kind::Input);
        let sines = p.buffer("sines", rows_of(self.step_rows(), Self::SINES), Kind::Input);
        let turns = p.buffer("turns", all as u64 * Self::DIM as u64 * 4, Kind::Input);
        let prompt_turns = p.buffer("prompt.turns", (batch * txt) as u64 * Self::DIM as u64 * 4, Kind::Input);
        let limits = p.buffer("limits", 2 * batch as u64 * Self::LIMIT_ROW, Kind::Input);
        let (a, b) = (p.buffer("tokens.a", rows_of(all, w), Kind::Scratch), p.buffer("tokens.b", rows_of(all, w), Kind::Scratch));
        // (An attention reads whole blocks of keys: past a pass's last row, to the end of the last block it walks. The
        // prompts' run first and read rows nothing has written yet: all start as zeros.)
        let slack = (0..batch).map(|s| SingleBlock::key_slack(self.tokens(s))).max().unwrap_or(0).max(SingleBlock::key_slack(txt));
        let most = all.max(batch * txt);
        let held = most + slack;
        let qkv = p.buffer("qkv", rows_of(held, 3 * w), Kind::Scratch);
        p.zeros_from(qkv, 0);
        let (codes, code_scales) = if self.products.f8() {
            (p.buffer("f8.codes", all as u64 * Self::HIDDEN as u64, Kind::Scratch), p.buffer("f8.scales", all as u64 * 4, Kind::Scratch))
        } else {
            (0, 0)
        };
        let (qk_codes, q_code_scales, k_code_scales) = if self.products.int8_scores() {
            let heads = held as u64 * Self::HEADS as u64 * 4;
            let codes = p.buffer("qk.codes", held as u64 * 3 * w as u64, Kind::Scratch);
            let (q, k) = (p.buffer("qk.query_scales", heads, Kind::Scratch), p.buffer("qk.key_scales", heads, Kind::Scratch));
            for b in [codes, q, k] {
                p.zeros_from(b, 0);
            }
            (codes, q, k)
        } else {
            (0, 0, 0)
        };
        let bufs = Buffers {
            normed: p.buffer("normed", rows_of(most, w), Kind::Scratch),
            qkv,
            attended: p.buffer("attended", rows_of(most, w), Kind::Scratch),
            hidden: p.buffer("hidden", rows_of(most, Self::HIDDEN), Kind::Scratch),
            mods: p.buffer("mods", rows_of(self.step_rows(), 6 * w), Kind::Scratch),
            limits,
            turns,
            codes,
            code_scales,
            qk_codes,
            q_code_scales,
            k_code_scales,
        };
        let last = p.buffer("mods.last", rows_of(self.step_rows(), 2 * w), Kind::Scratch);
        let prediction = p.buffer("prediction", rows_of(batch * img, Self::LATENT), Kind::Output);

        // Once a sampling: every step's timestep through its two layers, then the shifts, scales and gates.
        let times = ["time.a", "time.b"].map(|name| p.buffer(name, rows_of(self.step_rows(), w), Kind::Scratch));
        let layers = [
            ("time_embedding.0", Self::SINES, w, sines, times[0]),
            ("time_embedding.2", w, w, times[0], times[1]),
            ("shared_block_modulation", w, 6 * w, times[1], bufs.mods),
            ("video_head_modulation", w, 2 * w, times[1], last),
        ];
        for (name, ins, outs, from, to) in layers {
            let g = Gemm { bias: true, silu: name == "time_embedding.0", ..Gemm::new(self.step_rows(), outs, ins, BF, tile) };
            layer(&mut p, name, g, from, &[(to, 0)]);
        }

        // Once a prompt: its states into the stream's width, then its own two blocks.
        let [prompt_a, prompt_b] = ["prompt.a", "prompt.b"].map(|name| p.buffer(name, rows_of(batch * txt, w), Kind::Scratch));
        let g = Gemm { bias: true, ..Gemm::new(batch * txt, w, Self::CONTEXT, BF, tile) };
        layer(&mut p, "text_embedder.proj", g, context, &[(prompt_a, 0)]);
        for n in 0..Self::TEXT_BLOCKS {
            self.text_block(&mut p, &bufs, n, (prompt_a, prompt_b), prompt_turns);
        }

        // A step: each pass's image into the stream's width, its prompt after it, the blocks over both passes.
        let g = Gemm { bias: true, ..Gemm::new(img, w, Self::LATENT, BF, tile) };
        for s in 0..batch {
            let at = rows_of(firsts[s as usize], w);
            let (weights, bias) = (p.weight("video_embedder.weight", rows_of(w, Self::LATENT)), p.weight("video_embedder.bias", rows_of(1, w)));
            p.call(format!("image in, pass {s}"), g.kernel(), g.groups(), &[(latents, 0), (weights, 0), (a, at), (bias, 0)], flops(&g));
        }
        for s in 0..batch {
            let copy = Copy { tokens: self.tokens(s) - img, width: w, elem: BF };
            let to = rows_of(firsts[s as usize] + img, w);
            p.call(format!("prompt {s} into the stream"), copy.kernel(), copy.groups(), &[(prompt_a, rows_of(s * txt, w)), (a, to)], 0.0);
        }
        let pass = |s: u32| (firsts[s as usize], self.tokens(s), s as u64 * Self::LIMIT_ROW);
        let both = Rows { first: 0, count: all, passes: (0..batch).map(pass).collect() };
        let with = (batch == 2).then(|| Rows { first: firsts[1], count: self.tokens(1), passes: vec![pass(1)] });
        for n in 0..Self::LAYERS {
            let rows = with.as_ref().filter(|_| self.skipped == Some(n)).unwrap_or(&both);
            self.block(&mut p, &bufs, n, rows, (a, b));
        }

        // The image's tokens normed, scaled and shifted, and the last layer.
        let norm = RmsScale { tokens: img, width: w, elem: BF, weights: BF, scale_at: w, shift_at: Some(0), eps: Self::EPS };
        let g = Gemm::new(img, Self::LATENT, w, BF, tile);
        let scales = p.weight("final_norm_video.weight", rows_of(1, w));
        let weights = p.weight("final_linear_video.weight", rows_of(Self::LATENT, w));
        for s in 0..batch {
            let at = rows_of(firsts[s as usize], w);
            let binds = [(a, at), (scales, 0), (last, 0), (bufs.normed, at)];
            p.call(format!("last norm, pass {s}"), norm.kernel(), norm.groups(), &binds, 0.0);
            let binds = [(bufs.normed, at), (weights, 0), (prediction, rows_of(s * img, Self::LATENT))];
            p.call(format!("last layer, pass {s}"), g.kernel(), g.groups(), &binds, flops(&g));
        }
        if self.sampling {
            let state = p.buffer("state", img as u64 * Self::LATENT as u64 * 4, Kind::Input);
            let rows = p.buffer("steps", self.steps as u64 * Self::STEP_ROW, Kind::Input);
            let step = Guided { numbers: img * Self::LATENT, elem: BF, passes: batch };
            let name = if batch == 2 { "guided step" } else { "step" };
            p.call(name, step.kernel(), step.groups(), &[(prediction, 0), (state, 0), (latents, 0), (rows, 0)], 0.0);
        }
        p
    }

    /// Calls of the plan that run once a sampling, before the steps.
    pub fn prepared(plan: &Plan) -> usize {
        plan.calls.iter().position(|c| c.label == "image in, pass 0").expect("the plan has its image's input")
    }

    fn attention(tokens: u32, bounded: Option<f32>, int8: bool) -> Attention {
        Attention {
            heads: Self::HEADS,
            tokens,
            dim: Self::DIM,
            elem: BF,
            scale: 1.0 / (Self::DIM as f32).sqrt(),
            stride: 3 * Self::WIDTH,
            q_at: 0,
            k_at: Self::WIDTH,
            v_at: 2 * Self::WIDTH,
            out_stride: Self::WIDTH,
            out_offset: 0,
            threads: 256,
            rows: 128,
            keys: SingleBlock::KEYS,
            narrow: 32,
            bounded: bounded.is_some(),
            shift: bounded.unwrap_or(0.0),
            reload: false,
            kv_group: 1,
            causal: false,
            limit: true,
            parts: 1,
            walk: SingleBlock::WALK,
            kv_tokens: 0,
            kv_stride: 0,
            int8,
        }
    }

    fn qk_rope(tokens: u32, codes: bool) -> QkRope {
        QkRope {
            tokens,
            heads: Self::HEADS,
            dim: Self::DIM,
            stride: 3 * Self::WIDTH,
            q_at: 0,
            k_at: Self::WIDTH,
            elem: BF,
            scales: BF,
            eps: Self::EPS,
            halves: true,
            side: Side::Both,
            turned: Self::DIM,
            norm: true,
            position: false,
            codes,
        }
    }

    /// One of the prompt's own blocks, over every pass's prompt: from `stream.0` through `stream.1` back.
    fn text_block(&self, p: &mut Plan, b: &Buffers, n: u32, (from, mid): (usize, usize), turns: usize) {
        let (w, txt, name) = (Self::WIDTH, self.txt(), format!("text_embedder.blocks.{n}"));
        let count = self.batch * txt;
        let of = |part: &str| format!("{name}.{part}");
        let biased = |outs: u32, ins: u32| Gemm { bias: true, ..Gemm::new(count, outs, ins, BF, Tiling::workgroup(128, 128, 128, 64)) };
        let added = |outs: u32, ins: u32| Gemm { plus: Some(Plus::Start), ..biased(outs, ins) };
        let norm = RmsNorm { tokens: count, width: w, elem: BF, weights: BF, eps: Self::EPS };
        let weights = p.weight(&of("norm1.weight"), rows_of(1, w));
        p.call(of("norm1"), norm.kernel(), norm.groups(), &[(from, 0), (weights, 0), (b.normed, 0)], 0.0);
        layer(p, &of("qkv"), biased(3 * w, w), b.normed, &[(b.qkv, 0)]);
        let qk = Self::qk_rope(count, false);
        let scales = ["q_norm.weight", "k_norm.weight"].map(|part| p.weight(&of(part), rows_of(1, Self::DIM)));
        let binds = [(b.qkv, 0), (scales[0], 0), (scales[1], 0), (turns, 0)];
        p.call(of("queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
        let attention = Self::attention(txt, None, false);
        for s in 0..self.batch {
            let (q, to) = (rows_of(s * txt, 3 * w), rows_of(s * txt, w));
            let binds = [(b.qkv, q), (b.qkv, q), (b.qkv, q), (b.attended, to), (b.limits, (self.batch + s) as u64 * Self::LIMIT_ROW)];
            let flops = 4.0 * txt as f64 * txt as f64 * w as f64;
            p.call(of(&format!("attention, pass {s}")), attention.kernel(), attention.groups(), &binds, flops);
        }
        layer(p, &of("proj"), added(w, w), b.attended, &[(mid, 0), (from, 0)]);
        let weights = p.weight(&of("norm2.weight"), rows_of(1, w));
        p.call(of("norm2"), norm.kernel(), norm.groups(), &[(mid, 0), (weights, 0), (b.normed, 0)], 0.0);
        let sides = ["prompt.up", "prompt.gate"].map(|side| p.buffer(side, rows_of(count, Self::HIDDEN), Kind::Scratch));
        for (part, to) in ["ffn_up", "ffn_gate"].into_iter().zip(sides) {
            layer(p, &of(part), biased(Self::HIDDEN, w), b.normed, &[(to, 0)]);
        }
        let situ = Situ { tokens: count, width: Self::HIDDEN, elem: BF };
        p.call(of("the capped gate"), situ.kernel(), situ.groups(), &[(sides[0], 0), (sides[1], 0), (b.hidden, 0)], 0.0);
        layer(p, &of("ffn_down"), added(w, Self::HIDDEN), b.hidden, &[(from, 0), (mid, 0)]);
    }

    /// One block over its rows: from `stream.0` through `stream.1` back to `stream.0`.
    fn block(&self, p: &mut Plan, b: &Buffers, n: u32, rows: &Rows, (from, mid): (usize, usize)) {
        let (w, dim, heads, hidden, name) = (Self::WIDTH, Self::DIM, Self::HEADS, Self::HIDDEN, format!("layers.{n}"));
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        let (first, count) = (rows.first, rows.count);
        let at = |numbers: u32| rows_of(first, numbers);
        let of = |part: &str| format!("{name}.{part}");
        // The modulation's rows: shift, scale and gate of the attention, then of the MLP.
        let opening = |p: &mut Plan, label: &str, norm: &str, mods_at: u32, x: usize| {
            let (scale_at, shift_at) = (mods_at + w, Some(mods_at));
            let k = RmsScale { tokens: count, width: w, elem: BF, weights: BF, scale_at, shift_at, eps: Self::EPS };
            let weights = p.weight(&of(norm), rows_of(1, w));
            p.call(format!("{name}: {label}"), k.kernel(), k.groups(), &[(x, at(w)), (weights, 0), (b.mods, 0), (b.normed, at(w))], 0.0);
        };
        let packed = (b.codes, b.code_scales);

        // Attention.
        opening(p, "norm, scale and shift", "norm1.weight", 0, from);
        let parts: Vec<String> =
            if self.fused { vec![of("proj.qkv.weight")] } else { ["q", "k", "v"].map(|q| of(&format!("proj.{q}.weight"))).to_vec() };
        let g = Gemm::new(count, 3 * w, w, BF, tile);
        let label = format!("{name}: queries, keys, values");
        flux2::product(p, self.products, packed, label, g, &of("proj.qkv.weight"), &parts, (b.normed, at(w)), &[(b.qkv, at(3 * w))], flops(&g));
        let int8 = self.products.int8_scores();
        let bytes_at = |row: u32| row as u64 * 3 * w as u64;
        let scales_at = |row: u32| row as u64 * heads as u64 * 4;
        let qk = Self::qk_rope(count, int8);
        let scales = ["q_norm.weight", "k_norm.weight"].map(|part| p.weight(&of(part), rows_of(1, dim)));
        let mut binds = vec![(b.qkv, at(3 * w)), (scales[0], 0), (scales[1], 0), (b.turns, first as u64 * dim as u64 * 4)];
        if int8 {
            binds.extend([(b.qk_codes, bytes_at(first)), (b.q_code_scales, scales_at(first)), (b.k_code_scales, scales_at(first))]);
        }
        p.call(format!("{name}: queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
        for &(start, tokens, limit) in &rows.passes {
            let attention = Self::attention(tokens, self.bounded[n as usize], int8);
            let (q, to) = ((b.qkv, rows_of(start, 3 * w)), (b.attended, rows_of(start, w)));
            let qk = if int8 { (b.qk_codes, bytes_at(start)) } else { q };
            let mut binds = vec![qk, qk, q, to, (b.limits, limit)];
            if int8 {
                binds.extend([(b.q_code_scales, scales_at(start)), (b.k_code_scales, scales_at(start))]);
            }
            let flops = 4.0 * tokens as f64 * tokens as f64 * w as f64;
            p.call(format!("{name}: attention from row {start}"), attention.kernel(), attention.groups(), &binds, flops);
        }
        let g = Gemm { plus: Some(Plus::Gated(2 * w)), ..Gemm::new(count, w, w, BF, tile) };
        let (label, weights) = (format!("{name}: attention's layer, gate and sum"), of("proj.o.weight"));
        let (own, rest) = (std::slice::from_ref(&weights), [(mid, at(w)), (from, at(w)), (b.mods, 0)]);
        flux2::product(p, self.products, packed, label, g, &weights, own, (b.attended, at(w)), &rest, flops(&g));

        // The MLP.
        opening(p, "second norm, scale and shift", "norm2.weight", 3 * w, mid);
        let g = Gemm { pair: hidden, situ: true, ..Gemm::new(count, hidden, w, BF, half_tiles) }.cached();
        let (label, weights) = (format!("{name}: the MLP, gated"), of("proj.ffn_up_gate.weight"));
        let own = std::slice::from_ref(&weights);
        flux2::product(p, self.products, packed, label, g, &weights, own, (b.normed, at(w)), &[(b.hidden, at(hidden))], flops(&g));
        let g = Gemm { plus: Some(Plus::Gated(5 * w)), ..Gemm::new(count, w, hidden, BF, tile) };
        let (label, weights) = (format!("{name}: second layer, gate and sum"), of("proj.ffn_down.weight"));
        let (own, rest) = (std::slice::from_ref(&weights), [(from, at(w)), (mid, at(w)), (b.mods, 0)]);
        flux2::product(p, self.products, packed, label, g, &weights, own, (b.hidden, at(hidden)), &rest, flops(&g));
    }

    /// The `limits` buffer: for each pass, the tokens its blocks' attention sees (its image and its prompt), then for
    /// each pass its prompt's.
    pub fn limits(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; 2 * self.batch as usize * Self::LIMIT_ROW as usize];
        for s in 0..self.batch {
            let own = self.prompts[s as usize];
            for (entry, count) in [(s, self.img + own), (self.batch + s, own)] {
                let at = entry as usize * Self::LIMIT_ROW as usize;
                bytes[at..at + 4].copy_from_slice(&count.to_le_bytes());
            }
        }
        bytes
    }

    /// The `turns` and `prompt.turns` buffers for an image of `rows` x `cols` tokens: the prompt's token `i` at
    /// (0, i, 0, 0), the image after the prompt on the text's axis, its rows and columns counted from its middle. The
    /// cosines and sines are rounded to bf16, as the model was trained with them.
    pub fn turns(&self, rows: u32, cols: u32) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(rows * cols, self.img, "the image's tokens");
        let turned = |places: &[[f32; 4]]| flux2::turns(places, Self::AXES, Self::THETA).into_iter().map(|v| from_bf16(to_bf16(v)));
        let middle = |sides: u32| (sides - 1) as f32 / 2.0;
        let prompt: Vec<[f32; 4]> = (0..self.txt()).map(|i| [0.0, i as f32, 0.0, 0.0]).collect();
        let (mut all, mut prompts) = (Vec::new(), Vec::new());
        for s in 0..self.batch {
            let after = self.prompts[s as usize] as f32;
            let image = (0..rows).flat_map(|r| (0..cols).map(move |c| [0.0, after, r as f32 - middle(rows), c as f32 - middle(cols)]));
            all.extend(turned(&image.collect::<Vec<_>>()));
            all.extend(turned(&prompt[..(self.tokens(s) - self.img) as usize]));
            prompts.extend(turned(&prompt));
        }
        (all, prompts)
    }

    /// The `context` buffer from each pass's states (its prompt's tokens' rows of 4096 bf16).
    pub fn context(&self, states: &[&[u8]]) -> Vec<u8> {
        let row = Self::CONTEXT as usize * 2;
        let mut bytes = vec![0u8; (self.batch * self.txt()) as usize * row];
        for (s, state) in states.iter().enumerate().take(self.batch as usize) {
            assert_eq!(state.len(), self.prompts[s] as usize * row, "pass {s}'s prompt is {} tokens", self.prompts[s]);
            let at = s * self.txt() as usize * row;
            bytes[at..at + state.len()].copy_from_slice(state);
        }
        bytes
    }

    /// The `sines` buffer: for each step's noise level, 128 cosines then 128 sines of `1000 sigma`, in bf16.
    pub fn sines(&self, sigmas: &[f32]) -> Vec<u8> {
        assert_eq!(sigmas.len(), self.steps as usize, "a noise level a step");
        let half = Self::SINES as usize / 2;
        let whole = rows_of(self.step_rows(), Self::SINES) as usize;
        let mut bytes = Vec::with_capacity(whole);
        for sigma in sigmas {
            let angle = |i: usize| (sigma * 1000.0) as f64 * 10000f64.powf(-(i as f64) / half as f64);
            for v in (0..half).map(|i| angle(i).cos()).chain((0..half).map(|i| angle(i).sin())) {
                bytes.extend(to_bf16(v as f32).to_le_bytes());
            }
        }
        bytes.resize(whole, 0);
        bytes
    }

    /// The noise levels of a sampling in `steps` steps, from 1 to 0, as the makers' scheduler makes them: evenly spaced,
    /// moved towards the noise by `shift`, then each to the nearest level the model was trained at (thousandths). Levels
    /// that fall together are one: past a few hundred steps there are fewer than asked for.
    pub fn schedule(steps: u32, shift: f32) -> Vec<f32> {
        const TRAINED: u32 = 1000;
        // From 1 to `lower` in `count` numbers. (As PyTorch's linspace rounds them: once, its second half counted
        // from the end.)
        let spaced = |count: u32, lower: f32, i: u32| {
            let step = if count > 1 { (lower - 1.0) / (count - 1) as f32 } else { 0.0 };
            if i < count / 2 || count == 1 { step.mul_add(i as f32, 1.0) } else { (-step).mul_add((count - 1 - i) as f32, lower) }
        };
        let level = |n: u32| spaced(TRAINED, 1.0 / TRAINED as f32, TRAINED - n);
        let mut sigmas: Vec<f32> = Vec::new();
        for i in 0..steps {
            let v = spaced(steps, shift / (TRAINED as f32 + shift - 1.0), i);
            let s = shift * v / (1.0 + (shift - 1.0) * v);
            let below = ((s * TRAINED as f32).floor() as u32).clamp(1, TRAINED - 1);
            let nearest = if (s - level(below)).abs() <= (level(below + 1) - s).abs() { level(below) } else { level(below + 1) };
            if sigmas.last() != Some(&nearest) {
                sigmas.push(nearest);
            }
        }
        sigmas.push(0.0);
        sigmas
    }

    /// The plan's `steps` buffer: for each step the step in time (`next - sigma`), then the guidance.
    pub fn steps(sigmas: &[f32], guidance: f32) -> Vec<u8> {
        let mut rows = Vec::with_capacity(sigmas.len() * Self::STEP_ROW as usize);
        for pair in sigmas.windows(2) {
            rows.extend((pair[1] - pair[0]).to_le_bytes());
            rows.extend(guidance.to_le_bytes());
            rows.resize(rows.len().next_multiple_of(Self::STEP_ROW as usize), 0);
        }
        rows
    }
}

/// A layer with a bias (`{name}.weight`, `{name}.bias`) from `from`: `rest` is what the product binds after its weights
/// and before its bias.
fn layer(p: &mut Plan, name: &str, g: Gemm, from: usize, rest: &[(usize, u64)]) {
    let (weights, bias) = (p.weight(&format!("{name}.weight"), rows_of(g.n, g.k)), p.weight(&format!("{name}.bias"), rows_of(1, g.n)));
    let binds: Vec<_> = [(from, 0), (weights, 0)].into_iter().chain(rest.iter().copied()).chain([(bias, 0)]).collect();
    p.call(name, g.kernel(), g.groups(), &binds, flops(&g));
}

fn flops(g: &Gemm) -> f64 {
    2.0 * g.m as f64 * g.n as f64 * g.k as f64 * if g.pair == 0 { 1.0 } else { 2.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moss(products: Products) -> Moss {
        Moss {
            prompts: [9, 140],
            img: 4096,
            batch: 2,
            bounded: [Some(0.0); 42],
            steps: 50,
            sampling: true,
            skipped: Some(Moss::SKIPPED),
            fused: true,
            products,
        }
    }

    #[test]
    fn the_transformer_is_laid_out_whole() {
        let m = moss(Products::Bf16);
        assert_eq!((m.txt(), m.tokens(0), m.tokens(1)), (160, 4128, 4256));
        let plan = m.plan();
        // Every tensor of ComfyUI's file but `rope.bands`, and all their numbers.
        let tensors = |plan: &Plan| plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.tensors().len()).sum::<usize>();
        assert_eq!(tensors(&plan), 378);
        let w = 3072u64;
        let block = 4 * w * w + 3 * 8192 * w + 2 * w + 2 * 128;
        let text = 4 * w * w + 4 * w + 3 * 8192 * w + 2 * 8192 + w + 2 * w + 2 * 128;
        let time = 256 * w + w + 9 * w * w + 9 * w;
        assert_eq!(plan.bytes(Kind::Weight), 2 * (42 * block + 2 * text + time + 2 * 128 * w + w + 4096 * w + w + w));
        // The makers' file: the same numbers, each block's queries, keys and values apart.
        let apart = Moss { fused: false, ..m }.plan();
        assert_eq!((apart.bytes(Kind::Weight), tensors(&apart)), (plan.bytes(Kind::Weight), 378 + 2 * 42));
        // The steps' four layers, the prompt's one and its two blocks of eleven calls come before the steps; a block is
        // nine calls, eight where only the prompt's pass runs it.
        assert_eq!(Moss::prepared(&plan), 4 + 1 + 2 * 11);
        assert_eq!(plan.calls.len() - Moss::prepared(&plan), 4 + 41 * 9 + 8 + 4 + 1);
        let skipping: Vec<_> = plan.calls.iter().filter(|c| c.label.starts_with("layers.22:")).collect();
        assert!(skipping.len() == 8 && skipping.iter().all(|c| c.binds[0].1 > 0), "block 22 runs over the prompt's pass alone");
        let limits = m.limits();
        let count = |entry: usize| u32::from_le_bytes(limits[entry * 256..entry * 256 + 4].try_into().unwrap());
        assert_eq!((count(0), count(1), count(2), count(3)), (4105, 4236, 9, 140));
        let (turns, prompts) = m.turns(64, 64);
        assert_eq!((turns.len(), prompts.len()), ((4128 + 4256) * 128, 2 * 160 * 128));
        // One pass: no guidance, every block over it.
        let one = Moss { batch: 1, prompts: [140, 0], ..m }.plan();
        assert_eq!(one.calls.last().unwrap().label, "step");
        assert_eq!(one.calls.iter().filter(|c| c.label.starts_with("layers.")).count(), 42 * 8);
    }

    #[test]
    fn in_8_bits_the_blocks_products_are_packed() {
        for products in [Products::I8, Products::F8] {
            let plan = moss(products).plan();
            let codes: u64 = plan.buffers.iter().filter(|b| b.kind == Kind::Input && b.name.ends_with(".codes")).map(|b| b.bytes).sum();
            assert_eq!(codes, 42 * 3072 * (4 * 3072 + 3 * 8192));
            assert_eq!(plan.calls.iter().filter(|c| c.label.ends_with("in 8 bits")).count(), 4 * 42);
            assert_eq!(plan.find("qk.codes").is_some(), products == Products::I8);
        }
    }

    #[test]
    fn a_blocks_scores_are_bounded_by_its_pairs_of_scales() {
        let (mut q, mut k) = ([1.0; 128], [1.0; 128]);
        assert_eq!(Moss::bound(&q, &k), 128f32.sqrt());
        // Large scales of the same pair meet; of others they do not.
        (q[3], k[4]) = (5.0, 5.0);
        assert_eq!(Moss::bound(&q, &k), 128f32.sqrt() * 5.0);
        k[67] = -4.0;
        assert_eq!(Moss::bound(&q, &k), 128f32.sqrt() * 20.0);
    }

    #[test]
    fn the_schedule_is_the_makers() {
        // Their scheduler's levels at 4 steps, which the distilled LoRAs were trained at. (0.91 is a float lower, as
        // PyTorch's linspace gives it.)
        assert_eq!(Moss::schedule(4, 5.0), [1.0, 0.90999997, 0.717, 0.024, 0.0]);
        assert_eq!(Moss::schedule(1, 5.0), [1.0, 0.0]);
        let s = Moss::schedule(50, 5.0);
        assert_eq!((s.len(), s[0], s[50]), (51, 1.0, 0.0));
        assert!(s.windows(2).all(|p| p[0] > p[1]));
        // (The levels as their linspace rounds them, bit for bit.)
        assert_eq!((s[13], s[15], s[30], s[39]), (0.93299997, 0.91899997, 0.76199996, 0.56799996));
        let rows = Moss::steps(&s, 3.0);
        assert_eq!((rows.len(), f32::from_le_bytes(rows[4..8].try_into().unwrap())), (50 * 256, 3.0));
    }
}
