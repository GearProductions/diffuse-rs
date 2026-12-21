//! Z-Image's transformer (Tongyi-MAI/Z-Image; diffusers' `transformer_z_image.py`), as a plan.
//!
//! One stream, 3840 wide, 30 heads of 128. Every block has the same shape: a norm by the root mean square with
//! learnt weights, times `1 + scale`; queries, keys and values (separate layers, no bias), each head's queries and
//! keys normed and turned (RoPE on three axes); attention; a layer; the result normed again, gated by `tanh` of
//! the timestep's gate and added to the stream; then the same for a gated MLP (`silu(w1 x) * w3 x`, 10240 wide).
//! The image's tokens go through 2 such blocks alone (the noise refiner), the prompt's through 2 without the
//! timestep (the context refiner), then both together through 30, the image first. The timestep's vector (256
//! numbers) makes every block's modulation through a layer of its own.
//!
//! The prompt's path does not depend on the timestep: it runs once a prompt, its result kept and copied into
//! the stream at every step (the reference computes it again every step).
//!
//! Prompts are padded to a multiple of 32 tokens with a learnt token, and the padding is attended to as the
//! prompt is. A guided step's two prompts may differ in length: the shorter's rows past its padding are masked
//! (each pass's attention sees only its own length, read from a buffer).
//!
//! With 8-bit `products` (`flux2::Products`, as Klein's) the blocks' four large products multiply 8-bit numbers: their
//! weights packed with a scale a row as they load (6.0 GB in place of 12.0), each input packed with a scale a token
//! by a kernel before the product; in integers the attentions' scores are made from bytes too.

use crate::flux2::{self, Products, SingleBlock, from_bf16, to_bf16};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Copy, Guided, Norm, NormGateAdd, QkRope, RmsNorm, RmsScale, Side};

/// Z-Image's transformer at a size: from the latents, the prompts' states and a timestep to the predicted velocity
/// of each pass.
#[derive(Clone, Copy, Debug)]
pub struct ZImage {
    /// Each pass's prompt: its own tokens, unpadded (the text encoder's states of the prompt's tokens). Two for a
    /// guided step, the empty prompt's first; the second is not read with one pass.
    pub prompts: [u32; 2],
    /// Image tokens (latent pixels in 2 x 2 patches): a multiple of 32.
    pub img: u32,
    pub batch: u32,
    pub bounded: bool,
    /// For a sampling of so many steps: the plan ends with the step, and holds every step's vector.
    pub sampling: Option<u32>,
    /// The blocks' large products in bf16, or in 8 bits: their weights are then inputs named `{name}.codes` and
    /// `{name}.scales`, packed as they load (`load::packed_f8`).
    pub products: Products,
    /// With 8-bit integer products: the attentions' scores from the queries' and keys' bytes too.
    pub int8_scores: bool,
    /// The MLP's second layer, whose inputs have outlying channels: as `products` but in floats or bf16 where they
    /// are integers (`Products::outliers`).
    pub second_layer: Products,
    /// Layers of the control beside it, if any (`alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1`: 15, its lite one 3): a
    /// stream of its own over the image's tokens, made from the plan's `control` (`inputs::control_tokens`: img x 3840).
    /// A block of it goes beside each block of the noise refiner, and beside every second of the 30 (every tenth, lite);
    /// what a block of it makes goes through a layer (`after_proj`) and is added to the image's tokens after the
    /// model's block. Its strength is merged into that layer's weights as they load.
    pub control: Option<u32>,
}

/// The control's stream: its input, two buffers laid out as the model's stream, and which of them holds it.
struct Control {
    layers: u32,
    given: usize,
    streams: [usize; 2],
    at: usize,
}

/// A block's place: the rows its norms and products run over, and each pass's attention.
struct Rows {
    first: u32,
    count: u32,
    /// For each pass: its first row, its tokens, and where its count of tokens seen is in `limits` (none: all).
    passes: Vec<(u32, u32, Option<u64>)>,
}

/// The buffers a block reads and writes.
struct Buffers {
    normed: usize,
    qkv: usize,
    attended: usize,
    projected: usize,
    hidden: usize,
    mods: usize,
    vec: usize,
    limits: usize,
    /// In 8 bits: a product's input packed (tokens x up to 10240 bytes) and a scale a token.
    codes: usize,
    code_scales: usize,
    /// In integers: the queries' and keys' bytes at their numbers' places in `qkv`, and a scale a token's head each.
    qk_codes: usize,
    q_code_scales: usize,
    k_code_scales: usize,
}

impl ZImage {
    pub const WIDTH: u32 = 3840;
    pub const HEADS: u32 = 30;
    pub const DIM: u32 = 128;
    pub const HIDDEN: u32 = 10240;
    /// Latent channels, and a token's numbers: a 2 x 2 patch of them.
    pub const CHANNELS: u32 = 16;
    pub const LATENT: u32 = 64;
    /// Numbers of a prompt's token: the text encoder's state after its layer 35.
    pub const CONTEXT: u32 = 2560;
    pub const LAYERS: u32 = 30;
    pub const REFINERS: u32 = 2;
    /// Numbers of the timestep's vector.
    pub const TIME: u32 = 256;
    /// RoPE: three axes (the prompt's position, then the image's row and column) and the base of their frequencies.
    pub const AXES: [u32; 4] = [32, 48, 48, 0];
    pub const THETA: f64 = 256.0;
    /// Prompts and images are padded to a multiple of this many tokens.
    pub const PAD: u32 = 32;
    pub const EPS: f32 = 1e-5;
    /// Rows of the buffer a step's vector is given in: row 0 is the vector, row 1 its `silu` (the last layer's
    /// modulation starts with one); the others are 0.
    pub const VEC_ROWS: u32 = 128;
    pub const STEP_ROW: u64 = flux2::Klein::STEP_ROW;
    pub const VEC_STEP: u64 = Self::VEC_ROWS as u64 * Self::TIME as u64 * 2;
    /// Bytes between two counts of the `limits` buffer: a binding may start there on any card.
    pub const LIMIT_ROW: u64 = 256;

    /// A pass's prompt as the model pads it.
    pub fn caption(&self, pass: u32) -> u32 {
        self.prompts[pass as usize].next_multiple_of(Self::PAD)
    }

    /// Rows of a pass's prompt in the plan's buffers: the longest padded prompt, and at least a block of 128.
    pub fn txt(&self) -> u32 {
        (0..self.batch).map(|s| self.caption(s)).max().unwrap_or(0).max(128)
    }

    /// The names of a block's weights, under its own name (`layers.3`).
    pub fn block_weights(block: &str) -> Vec<String> {
        let of = |name: &str| format!("{block}.{name}");
        [
            "attention.to_q.weight",
            "attention.to_k.weight",
            "attention.to_v.weight",
            "attention.to_out.0.weight",
            "attention.norm_q.weight",
            "attention.norm_k.weight",
            "attention_norm1.weight",
            "attention_norm2.weight",
            "ffn_norm1.weight",
            "ffn_norm2.weight",
            "feed_forward.w1.weight",
            "feed_forward.w2.weight",
            "feed_forward.w3.weight",
        ]
        .map(of)
        .to_vec()
    }

    /// Every block's name, and whether the timestep modulates it.
    pub fn blocks() -> Vec<(String, bool)> {
        let noise = (0..Self::REFINERS).map(|n| (format!("noise_refiner.{n}"), true));
        let context = (0..Self::REFINERS).map(|n| (format!("context_refiner.{n}"), false));
        noise.chain(context).chain((0..Self::LAYERS).map(|n| (format!("layers.{n}"), true))).collect()
    }

    /// Every block of the control: its name, and whether it begins the control's part of the refiner or of the layers.
    pub fn control_blocks(layers: u32) -> Vec<(String, bool)> {
        let refiner = (0..Self::REFINERS).map(|n| (format!("control_noise_refiner.{n}"), n == 0));
        refiner.chain((0..layers).map(|n| (format!("control_layers.{n}"), n == 0))).collect()
    }

    /// The plan. Given before a run: `latents` (img x 64, the patches of the latents, read by every pass),
    /// `context` (for each pass, `txt()` rows of 2560: the prompt's states, anything past them), `pads` (as
    /// `context`'s rows, but 3840 wide: the model's padding token on every row), `vec` (see `VEC_ROWS`), `turns`
    /// (for each pass, its image's then its prompt's rows: a token's 64 pairs of cos and sin, floats),
    /// `prompt.turns` (the prompts' rows alone) and `limits` (`limits()`). The result is `prediction` (for each
    /// pass, img x 64). The calls before the one labelled "image in, pass 0" are the prompts' path: run once a
    /// prompt (`prompt_calls`).
    pub fn plan(&self) -> Plan {
        let (w, img, batch, txt) = (Self::WIDTH, self.img, self.batch, self.txt());
        let (t, all) = (img + txt, batch * (img + txt));
        assert!(batch == 1 || batch == 2, "one pass, or two for a guided step");
        assert!(img >= 128 && img.is_multiple_of(Self::PAD), "the image's tokens: a block of 128, padded to 32");
        assert!((0..batch).all(|s| self.prompts[s as usize] >= 1), "a prompt has tokens");
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let narrow = Tiling::workgroup(128, 128, 64, 64);
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(img, Self::LATENT), Kind::Input);
        let context = p.buffer("context", rows_of(batch * txt, Self::CONTEXT), Kind::Input);
        let pads = p.buffer("pads", rows_of(batch * txt, w), Kind::Input);
        let steps = self.sampling.unwrap_or(1);
        let vec = p.buffer("vec", rows_of(steps * Self::VEC_ROWS, Self::TIME), Kind::Input);
        let turns = p.buffer("turns", all as u64 * Self::DIM as u64 * 4, Kind::Input);
        let prompt_turns = p.buffer("prompt.turns", (batch * txt) as u64 * Self::DIM as u64 * 4, Kind::Input);
        let limits = p.buffer("limits", 2 * batch as u64 * Self::LIMIT_ROW, Kind::Input);
        let (a, b) = (p.buffer("tokens.a", rows_of(all, w), Kind::Scratch), p.buffer("tokens.b", rows_of(all, w), Kind::Scratch));
        let (prompt_a, prompt_b) =
            (p.buffer("prompt.a", rows_of(batch * txt, w), Kind::Scratch), p.buffer("prompt.b", rows_of(batch * txt, w), Kind::Scratch));
        // (An attention reads whole blocks of keys: past a pass's last row, to the end of the last block it walks.
        // The prompts' attentions run first and read rows nothing has written yet: all start as zeros.)
        let slack = SingleBlock::key_slack(img).max(SingleBlock::key_slack(t)).max(SingleBlock::key_slack(txt));
        let qkv = p.buffer("qkv", rows_of(all + slack, 3 * w), Kind::Scratch);
        p.zeros_from(qkv, 0);
        let (codes, code_scales) = if self.products.f8() {
            (p.buffer("f8.codes", all as u64 * Self::HIDDEN as u64, Kind::Scratch), p.buffer("f8.scales", all as u64 * 4, Kind::Scratch))
        } else {
            (0, 0)
        };
        let (qk_codes, q_code_scales, k_code_scales) = if self.int8_scores {
            let heads = (all + slack) as u64 * Self::HEADS as u64 * 4;
            let codes = p.buffer("qk.codes", (all + slack) as u64 * 3 * w as u64, Kind::Scratch);
            let (q, k) = (p.buffer("qk.query_scales", heads, Kind::Scratch), p.buffer("qk.key_scales", heads, Kind::Scratch));
            for b in [codes, q, k] {
                p.zeros_from(b, 0);
            }
            (codes, q, k)
        } else {
            (0, 0, 0)
        };
        let bufs = Buffers {
            normed: p.buffer("normed", rows_of(all, w), Kind::Scratch),
            qkv,
            attended: p.buffer("attended", rows_of(all, w), Kind::Scratch),
            projected: p.buffer("projected", rows_of(all, w), Kind::Scratch),
            hidden: p.buffer("hidden", rows_of(all, Self::HIDDEN), Kind::Scratch),
            mods: p.buffer("mods", rows_of(Self::VEC_ROWS, 4 * w), Kind::Scratch),
            vec,
            limits,
            codes,
            code_scales,
            qk_codes,
            q_code_scales,
            k_code_scales,
        };
        let prediction = p.buffer("prediction", rows_of(batch * img, Self::LATENT), Kind::Output);
        let mut control = self.control.map(|layers| {
            assert!(layers >= 1 && Self::LAYERS.is_multiple_of(layers), "the control's blocks are spread evenly beside the model's");
            let given = p.buffer("control", rows_of(img, w), Kind::Input);
            let streams = ["control.a", "control.b"].map(|name| p.buffer(name, rows_of(all, w), Kind::Scratch));
            Control { layers, given, streams, at: 0 }
        });

        // The prompts' path: their states normed and into the stream's width, the padding token on the padded
        // rows, then the context refiner.
        let capnormed = p.buffer("prompt.normed", rows_of(batch * txt, Self::CONTEXT), Kind::Scratch);
        let norm = RmsNorm { tokens: batch * txt, width: Self::CONTEXT, elem: bf, weights: bf, eps: Self::EPS };
        let weights = weight(&mut p, "cap_embedder.0.weight", rows_of(1, Self::CONTEXT));
        p.call("prompt: norm", norm.kernel(), norm.groups(), &[(context, 0), (weights, 0), (capnormed, 0)], 0.0);
        let g = Gemm { bias: true, ..Gemm::new(batch * txt, w, Self::CONTEXT, bf, tile) };
        let (weights, bias) =
            (weight(&mut p, "cap_embedder.1.weight", rows_of(w, Self::CONTEXT)), weight(&mut p, "cap_embedder.1.bias", rows_of(1, w)));
        p.call("prompt in", g.kernel(), g.groups(), &[(capnormed, 0), (weights, 0), (prompt_a, 0), (bias, 0)], flops(&g));
        for s in 0..batch {
            let (first, own) = (s * txt, self.prompts[s as usize]);
            if own == txt {
                continue;
            }
            let copy = Copy { tokens: txt - own, width: w, elem: bf };
            let at = rows_of(first + own, w);
            p.call(format!("prompt {s}: padding"), copy.kernel(), copy.groups(), &[(pads, at), (prompt_a, at)], 0.0);
        }
        let prompt_rows =
            Rows { first: 0, count: batch * txt, passes: (0..batch).map(|s| (s * txt, txt, Some((batch + s) as u64 * Self::LIMIT_ROW))).collect() };
        for n in 0..Self::REFINERS {
            self.block(&mut p, &bufs, &format!("context_refiner.{n}"), false, &prompt_rows, (prompt_a, prompt_b), prompt_turns);
        }

        // A step: the image's patches into the stream's width, the noise refiner over each pass's image alone.
        let g = Gemm { bias: true, ..Gemm::new(img, w, Self::LATENT, bf, tile) };
        let (weights, bias) =
            (weight(&mut p, "all_x_embedder.2-1.weight", rows_of(w, Self::LATENT)), weight(&mut p, "all_x_embedder.2-1.bias", rows_of(1, w)));
        for s in 0..batch {
            p.call(
                format!("image in, pass {s}"),
                g.kernel(),
                g.groups(),
                &[(latents, 0), (weights, 0), (a, rows_of(s * t, w)), (bias, 0)],
                flops(&g),
            );
        }
        for n in 0..Self::REFINERS {
            if let Some(control) = &mut control {
                self.control(&mut p, &bufs, &format!("control_noise_refiner.{n}"), n == 0, control, a, turns);
            }
            for s in 0..batch {
                let rows = Rows { first: s * t, count: img, passes: vec![(s * t, img, None)] };
                self.block(&mut p, &bufs, &format!("noise_refiner.{n}"), true, &rows, (a, b), turns);
            }
            if let Some(control) = &control {
                self.controlled(&mut p, &format!("control_noise_refiner.{n}"), control, (a, b));
            }
        }
        // The prompt after the image, then the 30 blocks over both.
        let copy = Copy { tokens: txt, width: w, elem: bf };
        for s in 0..batch {
            p.call(
                format!("prompt {s} into the stream"),
                copy.kernel(),
                copy.groups(),
                &[(prompt_a, rows_of(s * txt, w)), (a, rows_of(s * t + img, w))],
                0.0,
            );
        }
        let rows = Rows { first: 0, count: all, passes: (0..batch).map(|s| (s * t, t, Some(s as u64 * Self::LIMIT_ROW))).collect() };
        for n in 0..Self::LAYERS {
            let mut beside = control.as_mut().filter(|c| n.is_multiple_of(Self::LAYERS / c.layers));
            let name = beside.as_ref().map(|c| format!("control_layers.{}", n / (Self::LAYERS / c.layers))).unwrap_or_default();
            if let Some(control) = &mut beside {
                self.control(&mut p, &bufs, &name, n == 0, control, a, turns);
            }
            self.block(&mut p, &bufs, &format!("layers.{n}"), true, &rows, (a, b), turns);
            if let Some(control) = beside {
                self.controlled(&mut p, &name, control, (a, b));
            }
        }

        // The last layer: the image's tokens normed (LayerNorm without weights) times `1 + scale`, the scale from
        // `silu` of the vector (row 1); the shift the norm also adds is read from zeros beside it.
        let last = p.buffer("mods.last", rows_of(Self::VEC_ROWS, 2 * w), Kind::Scratch);
        p.zeros_from(last, rows_of(1, 2 * w) + rows_of(1, w));
        let g = Gemm { bias: true, out_stride: 2 * w, ..Gemm::new(Self::VEC_ROWS, w, Self::TIME, bf, tile) };
        let (weights, bias) = (
            weight(&mut p, "all_final_layer.2-1.adaLN_modulation.1.weight", rows_of(w, Self::TIME)),
            weight(&mut p, "all_final_layer.2-1.adaLN_modulation.1.bias", rows_of(1, w)),
        );
        p.call("last modulation", g.kernel(), g.groups(), &[(vec, 0), (weights, 0), (last, 0), (bias, 0)], 0.0);
        let norm = Norm { tokens: img, width: w, elem: bf, mods: bf, shift_at: w, scale_at: 0, eps: 1e-6 };
        let g = Gemm { bias: true, ..Gemm::new(img, Self::LATENT, w, bf, narrow) };
        let (weights, bias) = (
            weight(&mut p, "all_final_layer.2-1.linear.weight", rows_of(Self::LATENT, w)),
            weight(&mut p, "all_final_layer.2-1.linear.bias", rows_of(1, Self::LATENT)),
        );
        for s in 0..batch {
            let at = rows_of(s * t, w);
            p.call(format!("last norm, pass {s}"), norm.kernel(), norm.groups(), &[(a, at), (last, rows_of(1, 2 * w)), (bufs.normed, at)], 0.0);
            let binds = [(bufs.normed, at), (weights, 0), (prediction, rows_of(s * img, Self::LATENT)), (bias, 0)];
            p.call(format!("last layer, pass {s}"), g.kernel(), g.groups(), &binds, flops(&g));
        }

        // A sampling's step: the empty prompt's pass then the prompt's, or one pass.
        if self.sampling.is_some() {
            let state = p.buffer("state", img as u64 * Self::LATENT as u64 * 4, Kind::Input);
            let rows = p.buffer("steps", steps as u64 * Self::STEP_ROW, Kind::Input);
            let step = Guided { numbers: img * Self::LATENT, elem: bf, passes: batch };
            let name = if batch == 2 { "guided step" } else { "step" };
            p.call(name, step.kernel(), step.groups(), &[(prediction, 0), (state, 0), (latents, 0), (rows, 0)], 0.0);
        }
        p
    }

    /// Calls of the plan that make the prompts' part of the stream: run once a prompt, before the steps.
    pub fn prompt_calls(plan: &Plan) -> usize {
        plan.calls.iter().position(|c| c.label == "image in, pass 0").expect("the plan has its image's input")
    }

    /// A block of the control, over each pass's image alone. The first of a part begins with a layer of the control's
    /// stream (what the plan was given, for the refiner's) added to the model's, `x`.
    #[allow(clippy::too_many_arguments)]
    fn control(&self, p: &mut Plan, b: &Buffers, name: &str, first: bool, control: &mut Control, x: usize, turns: usize) {
        let (w, img, t) = (Self::WIDTH, self.img, self.img + self.txt());
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        if first {
            let g = Gemm { bias: true, plus: Some(Plus::Start), ..Gemm::new(img, w, w, Elem::Bf16, Tiling::workgroup(128, 128, 128, 64)) };
            let weights = weight(p, &format!("{name}.before_proj.weight"), rows_of(w, w));
            let bias = weight(p, &format!("{name}.before_proj.bias"), rows_of(1, w));
            let refining = name.starts_with("control_noise_refiner");
            let to = if refining { control.at } else { 1 - control.at };
            for s in 0..self.batch {
                let at = rows_of(s * t, w);
                let from = if refining { (control.given, 0) } else { (control.streams[control.at], at) };
                let binds = [from, (weights, 0), (control.streams[to], at), (x, at), (bias, 0)];
                p.call(format!("{name}: in, pass {s}"), g.kernel(), g.groups(), &binds, flops(&g));
            }
            control.at = to;
        }
        let stream = (control.streams[control.at], control.streams[1 - control.at]);
        for s in 0..self.batch {
            let rows = Rows { first: s * t, count: img, passes: vec![(s * t, img, None)] };
            self.block(p, b, name, true, &rows, stream, turns);
        }
    }

    /// What a block of the control made added to each pass's image in `stream.0`, through its layer, by way of `stream.1`.
    fn controlled(&self, p: &mut Plan, name: &str, control: &Control, stream: (usize, usize)) {
        let (w, img, t) = (Self::WIDTH, self.img, self.img + self.txt());
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let g = Gemm { bias: true, plus: Some(Plus::Start), ..Gemm::new(img, w, w, Elem::Bf16, Tiling::workgroup(128, 128, 128, 64)) };
        let weights = weight(p, &format!("{name}.after_proj.weight"), rows_of(w, w));
        let bias = weight(p, &format!("{name}.after_proj.bias"), rows_of(1, w));
        let copy = Copy { tokens: img, width: w, elem: Elem::Bf16 };
        for s in 0..self.batch {
            let at = rows_of(s * t, w);
            let binds = [(control.streams[control.at], at), (weights, 0), (stream.1, at), (stream.0, at), (bias, 0)];
            p.call(format!("{name}: out, pass {s}"), g.kernel(), g.groups(), &binds, flops(&g));
            // (Not summed in place: a product's last tiles overlap where the tokens are not a multiple of its tile.)
            p.call(format!("{name}: added, pass {s}"), copy.kernel(), copy.groups(), &[(stream.1, at), (stream.0, at)], 0.0);
        }
    }

    /// One block over its rows: from `stream.0` through `stream.1` back to `stream.0`.
    #[allow(clippy::too_many_arguments)]
    fn block(&self, p: &mut Plan, b: &Buffers, name: &str, modulated: bool, rows: &Rows, stream: (usize, usize), turns: usize) {
        let (w, dim, heads, hidden) = (Self::WIDTH, Self::DIM, Self::HEADS, Self::HIDDEN);
        let bf = Elem::Bf16;
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let (first, count) = (rows.first, rows.count);
        let at = |numbers: u32| rows_of(first, numbers);
        let (from, mid) = stream;
        let of = |part: &str| format!("{name}.{part}");

        // The modulation: scale and gate of the attention, then of the MLP.
        if modulated {
            let g = Gemm { bias: true, ..Gemm::new(Self::VEC_ROWS, 4 * w, Self::TIME, bf, tile) };
            let (weights, bias) = (
                weight(p, &of("adaLN_modulation.0.weight"), rows_of(4 * w, Self::TIME)),
                weight(p, &of("adaLN_modulation.0.bias"), rows_of(1, 4 * w)),
            );
            p.call(format!("{name}: modulation"), g.kernel(), g.groups(), &[(b.vec, 0), (weights, 0), (b.mods, 0), (bias, 0)], 0.0);
        }
        let opening = |p: &mut Plan, label: &str, norm: &str, scale_at: u32, x: usize| {
            let weights = weight(p, &of(norm), rows_of(1, w));
            if modulated {
                let k = RmsScale { tokens: count, width: w, elem: bf, weights: bf, scale_at, shift_at: None, eps: Self::EPS };
                p.call(format!("{name}: {label}"), k.kernel(), k.groups(), &[(x, at(w)), (weights, 0), (b.mods, 0), (b.normed, at(w))], 0.0);
            } else {
                let k = RmsNorm { tokens: count, width: w, elem: bf, weights: bf, eps: Self::EPS };
                p.call(format!("{name}: {label}"), k.kernel(), k.groups(), &[(x, at(w)), (weights, 0), (b.normed, at(w))], 0.0);
            }
        };
        let closing = |p: &mut Plan, label: &str, norm: &str, gate_at: u32, start: usize, to: usize| {
            let weights = weight(p, &of(norm), rows_of(1, w));
            let k = NormGateAdd { tokens: count, width: w, elem: bf, weights: bf, gate_at: modulated.then_some(gate_at), eps: Self::EPS };
            let mut binds = vec![(start, at(w)), (b.projected, at(w)), (weights, 0)];
            if modulated {
                binds.push((b.mods, 0));
            }
            binds.push((to, at(w)));
            p.call(format!("{name}: {label}"), k.kernel(), k.groups(), &binds, 0.0);
        };

        // Attention.
        opening(p, "norm and scale", "attention_norm1.weight", 0, from);
        let parts = ["to_q", "to_k", "to_v"].map(|part| of(&format!("attention.{part}.weight")));
        let g = Gemm::new(count, 3 * w, w, bf, tile);
        let label = format!("{name}: queries, keys, values");
        self.product(p, b, label, g, &of("attention.qkv"), &parts, (b.normed, at(w)), &[(b.qkv, at(3 * w))], flops(&g));
        let int8 = self.int8_scores;
        let bytes_at = |row: u32| row as u64 * 3 * w as u64;
        let scales_at = |row: u32| row as u64 * heads as u64 * 4;
        let qk = QkRope {
            tokens: count,
            heads,
            dim,
            stride: 3 * w,
            q_at: 0,
            k_at: w,
            elem: bf,
            scales: bf,
            eps: Self::EPS,
            halves: false,
            side: Side::Both,
            turned: dim,
            norm: true,
            position: false,
            codes: int8,
        };
        let scales = [weight(p, &of("attention.norm_q.weight"), rows_of(1, dim)), weight(p, &of("attention.norm_k.weight"), rows_of(1, dim))];
        let mut binds = vec![(b.qkv, at(3 * w)), (scales[0], 0), (scales[1], 0), (turns, first as u64 * dim as u64 * 4)];
        if int8 {
            binds.extend([(b.qk_codes, bytes_at(first)), (b.q_code_scales, scales_at(first)), (b.k_code_scales, scales_at(first))]);
        }
        p.call(format!("{name}: queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
        for (s, &(start, tokens, limit)) in rows.passes.iter().enumerate() {
            let attention = Attention {
                heads,
                tokens,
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
                limit: limit.is_some(),
                parts: 1,
                walk: SingleBlock::WALK,
                kv_tokens: 0,
                kv_stride: 0,
                int8,
            };
            let q = rows_of(start, 3 * w);
            let mut binds = if int8 {
                vec![(b.qk_codes, bytes_at(start)), (b.qk_codes, bytes_at(start)), (b.qkv, q), (b.attended, rows_of(start, w))]
            } else {
                vec![(b.qkv, q), (b.qkv, q), (b.qkv, q), (b.attended, rows_of(start, w))]
            };
            if let Some(limit) = limit {
                binds.push((b.limits, limit));
            }
            if int8 {
                binds.extend([(b.q_code_scales, scales_at(start)), (b.k_code_scales, scales_at(start))]);
            }
            let flops = 4.0 * tokens as f64 * tokens as f64 * w as f64;
            p.call(format!("{name}: attention, pass {s}"), attention.kernel(), attention.groups(), &binds, flops);
        }
        let g = Gemm::new(count, w, w, bf, tile);
        let label = format!("{name}: attention's layer");
        let weights = of("attention.to_out.0.weight");
        self.product(p, b, label, g, &weights, std::slice::from_ref(&weights), (b.attended, at(w)), &[(b.projected, at(w))], flops(&g));
        closing(p, "norm, gate and sum", "attention_norm2.weight", w, from, mid);

        // The MLP.
        opening(p, "second norm and scale", "ffn_norm1.weight", 2 * w, mid);
        let parts = ["w1", "w3"].map(|part| of(&format!("feed_forward.{part}.weight")));
        let g = Gemm { pair: hidden, ..Gemm::new(count, hidden, w, bf, half_tiles) }.cached();
        let label = format!("{name}: the MLP, gated");
        self.product(p, b, label, g, &of("feed_forward.w13"), &parts, (b.normed, at(w)), &[(b.hidden, at(hidden))], 2.0 * flops(&g));
        let g = Gemm::new(count, w, hidden, bf, tile);
        let (label, weights) = (format!("{name}: second layer"), of("feed_forward.w2.weight"));
        let (input, rest) = ((b.hidden, at(hidden)), [(b.projected, at(w))]);
        flux2::product(p, self.second_layer, (b.codes, b.code_scales), label, g, &weights, std::slice::from_ref(&weights), input, &rest, flops(&g));
        closing(p, "second norm, gate and sum", "ffn_norm2.weight", 3 * w, mid, from);
    }

    /// A block's large product (`flux2::product`), in bf16 or in 8 bits as the model's `products` say.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        p: &mut Plan,
        b: &Buffers,
        label: String,
        g: Gemm,
        name: &str,
        parts: &[String],
        input: (usize, u64),
        rest: &[(usize, u64)],
        flops: f64,
    ) {
        flux2::product(p, self.products, (b.codes, b.code_scales), label, g, name, parts, input, rest, flops);
    }

    /// The `limits` buffer: for each pass, the tokens its attention over image and prompt sees (the image and its
    /// padded prompt), then for each pass the tokens its prompt's attention sees.
    pub fn limits(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; 2 * self.batch as usize * Self::LIMIT_ROW as usize];
        for s in 0..self.batch {
            let caption = self.caption(s);
            for (entry, count) in [(s, self.img + caption), (self.batch + s, caption)] {
                let at = entry as usize * Self::LIMIT_ROW as usize;
                bytes[at..at + 4].copy_from_slice(&count.to_le_bytes());
            }
        }
        bytes
    }

    /// The `turns` and `prompt.turns` buffers for an image of `rows` x `cols` tokens: a pass's image at the
    /// places (its padded prompt's length + 1, row, column), its prompt's tokens at (1 + position, 0, 0).
    pub fn turns(&self, rows: u32, cols: u32) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(rows * cols, self.img, "the image's tokens");
        let txt = self.txt();
        let (mut all, mut prompts) = (Vec::new(), Vec::new());
        for s in 0..self.batch {
            let caption = self.caption(s) as f32;
            let image = (0..rows).flat_map(|r| (0..cols).map(move |c| [caption + 1.0, r as f32, c as f32, 0.0]));
            let prompt: Vec<[f32; 4]> = (0..txt).map(|i| [1.0 + i as f32, 0.0, 0.0, 0.0]).collect();
            all.extend(flux2::turns(&image.chain(prompt.iter().copied()).collect::<Vec<_>>(), Self::AXES, Self::THETA));
            prompts.extend(flux2::turns(&prompt, Self::AXES, Self::THETA));
        }
        (all, prompts)
    }

    /// The `pads` buffer: the padding token (`cap_pad_token`, its bf16 bytes) on every row.
    pub fn pads(&self, token: &[u8]) -> Vec<u8> {
        assert_eq!(token.len(), Self::WIDTH as usize * 2, "the padding token is a row of the stream");
        token.repeat((self.batch * self.txt()) as usize)
    }

    /// The `context` buffer from each pass's prompt states (the text encoder's rows of 2560 bf16, the prompt's
    /// own tokens only).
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

    /// Latents (16 channels of `height` x `width`, channel by channel) as the model's tokens: 2 x 2 patches, a
    /// patch's numbers its pixels row by row, each pixel's 16 channels.
    pub fn pack(latents: &[f32], height: u32, width: u32) -> Vec<f32> {
        let (h, w, c) = (height as usize, width as usize, Self::CHANNELS as usize);
        assert_eq!(latents.len(), c * h * w);
        let mut tokens = vec![0f32; latents.len()];
        for (i, v) in latents.iter().enumerate() {
            let (ch, y, x) = (i / (h * w), i / w % h, i % w);
            let token = (y / 2) * (w / 2) + x / 2;
            tokens[token * 4 * c + ((y % 2) * 2 + x % 2) * c + ch] = *v;
        }
        tokens
    }

    /// The model's tokens back to latents, channel by channel.
    pub fn unpack(tokens: &[f32], height: u32, width: u32) -> Vec<f32> {
        let (h, w, c) = (height as usize, width as usize, Self::CHANNELS as usize);
        (0..c * h * w)
            .map(|i| {
                let (ch, y, x) = (i / (h * w), i / w % h, i % w);
                tokens[((y / 2) * (w / 2) + x / 2) * 4 * c + ((y % 2) * 2 + x % 2) * c + ch]
            })
            .collect()
    }

    /// The noise levels of a sampling in `steps` steps, from 1 to 0: `steps` evenly spaced from 1 to `1 / steps`,
    /// moved towards the noise by `shift` (6 for Z-Image), then 0.
    pub fn schedule(steps: u32, shift: f64) -> Vec<f64> {
        let mut sigmas: Vec<f64> = (0..steps)
            .map(|i| {
                let s = 1.0 + (1.0 / steps as f64 - 1.0) * i as f64 / (steps - 1).max(1) as f64;
                shift * s / (1.0 + (shift - 1.0) * s)
            })
            .collect();
        sigmas.push(0.0);
        sigmas
    }

    /// The plan's `steps` buffer for noise levels and a guidance `g`: the reference's step is
    /// `x += (next - sigma) * -(with + g * (with - without))`, which the step kernel's
    /// `x += by * (without + guidance * (with - without))` is with `by = sigma - next` and `guidance = 1 + g`.
    pub fn steps(sigmas: &[f64], guidance: f32) -> Vec<u8> {
        let mut rows = Vec::with_capacity(sigmas.len() * Self::STEP_ROW as usize);
        for pair in sigmas.windows(2) {
            rows.extend(((pair[0] as f32) - (pair[1] as f32)).to_le_bytes());
            rows.extend((1.0 + guidance).to_le_bytes());
            rows.resize(rows.len().next_multiple_of(Self::STEP_ROW as usize), 0);
        }
        rows
    }
}

fn flops(g: &Gemm) -> f64 {
    2.0 * g.m as f64 * g.n as f64 * g.k as f64
}

/// The weight buffer of that name, made the first time it is asked for.
fn weight(p: &mut Plan, name: &str, bytes: u64) -> usize {
    p.find(name).unwrap_or_else(|| p.buffer(name, bytes, Kind::Weight))
}

/// The timestep's vector, on the CPU: sines of the time, a layer, `silu`, a layer (both with a bias), in bf16 as
/// the reference computes it.
pub struct TimeEmbed {
    first: (Vec<f32>, Vec<f32>),
    second: (Vec<f32>, Vec<f32>),
}

impl TimeEmbed {
    const SINES: usize = 256;
    const MIDDLE: usize = 1024;

    /// From `t_embedder.mlp.0` (1024 x 256 and its bias) and `t_embedder.mlp.2` (256 x 1024 and its bias), bf16.
    pub fn new(first: [&[u8]; 2], second: [&[u8]; 2]) -> TimeEmbed {
        let numbers = |bytes: &[u8]| -> Vec<f32> { bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect() };
        let (m, s, o) = (Self::MIDDLE, Self::SINES, ZImage::TIME as usize);
        assert!(first[0].len() == m * s * 2 && first[1].len() == m * 2, "t_embedder.mlp.0 is 1024 x 256 with its bias");
        assert!(second[0].len() == o * m * 2 && second[1].len() == o * 2, "t_embedder.mlp.2 is 256 x 1024 with its bias");
        TimeEmbed { first: (numbers(first[0]), numbers(first[1])), second: (numbers(second[0]), numbers(second[1])) }
    }

    /// The vector for noise level `sigma`: the model is given `(1000 - 1000 sigma) / 1000` (0 at pure noise),
    /// times 1000, in floats as the pipeline computes it.
    pub fn embedded(&self, sigma: f32) -> Vec<f32> {
        let round = |x: f32| from_bf16(to_bf16(x));
        let timestep = sigma * 1000.0;
        let t = (1000.0 - timestep) / 1000.0 * 1000.0;
        let half = Self::SINES / 2;
        let angles: Vec<f32> = (0..half).map(|i| t * (-(10000f32.ln()) * i as f32 / half as f32).exp()).collect();
        let sines: Vec<f32> = angles.iter().map(|a| round(a.cos())).chain(angles.iter().map(|a| round(a.sin()))).collect();
        let layer = |x: &[f32], (weights, bias): &(Vec<f32>, Vec<f32>)| -> Vec<f32> {
            weights
                .chunks_exact(x.len())
                .zip(bias)
                .map(|(row, b)| {
                    let mut sums = [0f32; 8];
                    for (a, v) in row.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                        for i in 0..8 {
                            sums[i] += a[i] * v[i];
                        }
                    }
                    round(sums.iter().sum::<f32>() + b)
                })
                .collect()
        };
        let middle: Vec<f32> = layer(&sines, &self.first).into_iter().map(|v| round(v / (1.0 + (-v).exp()))).collect();
        layer(&middle, &self.second)
    }

    /// The plan's `vec` rows for a noise level: the vector, then its `silu`.
    pub fn vec(&self, sigma: f32) -> Vec<u8> {
        let o = ZImage::TIME as usize;
        let mut bytes = vec![0u8; ZImage::VEC_ROWS as usize * o * 2];
        for (i, v) in self.embedded(sigma).into_iter().enumerate() {
            bytes[2 * i..2 * i + 2].copy_from_slice(&to_bf16(v).to_le_bytes());
            let silu = from_bf16(to_bf16(v / (1.0 + (-v).exp())));
            bytes[2 * (o + i)..2 * (o + i) + 2].copy_from_slice(&to_bf16(silu).to_le_bytes());
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_control_goes_beside_every_second_block_and_the_refiner() {
        let z = ZImage {
            prompts: [2, 60],
            img: 4096,
            batch: 2,
            bounded: true,
            sampling: Some(20),
            products: Products::Bf16,
            int8_scores: false,
            second_layer: Products::Bf16,
            control: None,
        };
        let (alone, with, lite) = (z.plan(), ZImage { control: Some(15), ..z }.plan(), ZImage { control: Some(3), ..z }.plan());
        let named = |plan: &Plan, end: &str| plan.calls.iter().filter(|c| c.label.ends_with(end)).count();
        // (Each of the control's blocks a pass; the model's calls are as they were.)
        assert_eq!((named(&alone, "added, pass 1"), named(&with, "added, pass 1"), named(&lite, "added, pass 1")), (0, 17, 5));
        assert_eq!(ZImage::prompt_calls(&alone), ZImage::prompt_calls(&with));
        let place = |plan: &Plan, label: &str| plan.calls.iter().position(|c| c.label.starts_with(label)).unwrap();
        assert!(place(&with, "control_layers.1:") > place(&with, "layers.1:") && place(&with, "control_layers.1:") < place(&with, "layers.2:"));
        assert!(place(&with, "control_layers.1: out") > place(&with, "layers.2: second norm, gate"));
        assert!(place(&lite, "control_layers.2: out") > place(&lite, "layers.20: second norm, gate"));
        // The published file's 6.7 GB, less the layer the machine runs.
        let weights = with.bytes(Kind::Weight) - alone.bytes(Kind::Weight);
        assert!((6_500_000_000..6_800_000_000).contains(&weights), "{weights} bytes");
    }

    #[test]
    fn z_image_s_transformer_is_laid_out_whole() {
        let z = ZImage {
            control: None,
            prompts: [9, 40],
            img: 4096,
            batch: 2,
            bounded: false,
            sampling: Some(50),
            products: Products::Bf16,
            int8_scores: false,
            second_layer: Products::Bf16,
        };
        assert_eq!((z.caption(0), z.caption(1), z.txt()), (32, 64, 128));
        let plan = z.plan();
        // The weights: every tensor of the published file but the timestep's layers (read on the CPU), the
        // padding tokens (given as `pads`) and the norms' fused names.
        let tensors: usize = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.tensors().len()).sum();
        assert_eq!(tensors, 32 * 15 + 2 * 13 + 3 + 2 + 2 + 2);
        let numbers = |w: u64| -> u64 {
            let block = 4 * w * w + 3 * w * 10240 + 4 * w + 2 * 128;
            34 * block + 32 * (4 * w * 256 + 4 * w) + 2560 + 2560 * w + w + 64 * w + w + 256 * w + w + w * 64 + 64
        };
        assert_eq!(plan.bytes(Kind::Weight), 2 * numbers(3840));
        // Published: 6 154 908 736 numbers, with the timestep's layers and the two padding tokens.
        assert_eq!(numbers(3840) + (1024 * 256 + 1024 + 256 * 1024 + 256) + 2 * 3840, 12_309_817_472 / 2);
        let prompts = ZImage::prompt_calls(&plan);
        assert_eq!(&plan.calls[prompts].label, "image in, pass 0");
        assert_eq!(plan.calls.last().unwrap().label, "guided step");
        let limits = z.limits();
        let count = |entry: usize| u32::from_le_bytes(limits[entry * 256..entry * 256 + 4].try_into().unwrap());
        assert_eq!((count(0), count(1), count(2), count(3)), (4128, 4160, 32, 64));

        // In 8 bits: the blocks' four products' weights are inputs of a byte a number (and a float a row), the rest
        // of the weights as in bf16; the attentions' scores from bytes in integers.
        for products in [Products::I8, Products::F8] {
            let eight = ZImage { products, int8_scores: products.int8_scores(), second_layer: products.outliers(true), ..z }.plan();
            // The second layers in 8-bit floats, among integers or with the rest.
            let floats = eight.buffers.iter().filter(|b| b.name.ends_with(".f8.codes")).count();
            assert_eq!(floats, if products == Products::I8 { 34 } else { 34 * 4 });
            let codes: u64 = eight.buffers.iter().filter(|b| b.kind == Kind::Input && b.name.ends_with(".codes")).map(|b| b.bytes).sum();
            let rows: u64 = eight.buffers.iter().filter(|b| b.kind == Kind::Input && b.name.ends_with(".scales")).map(|b| b.bytes / 4).sum();
            let w = 3840u64;
            assert_eq!((codes, rows), (34 * (4 * w * w + 3 * w * 10240), 34 * (5 * w + 2 * 10240)));
            assert_eq!(eight.bytes(Kind::Weight), plan.bytes(Kind::Weight) - 2 * codes);
            // Four inputs packed a block's run: the 30 layers, the 2 context refiners, the 2 noise refiners once a pass.
            assert_eq!(eight.calls.iter().filter(|c| c.label.ends_with("in 8 bits")).count(), 4 * (30 + 2 + 2 * 2));
            assert_eq!(eight.find("qk.codes").is_some(), products == Products::I8);
        }
    }

    #[test]
    fn latents_pack_into_patches_and_back() {
        let latents: Vec<f32> = (0..16 * 4 * 6).map(|i| i as f32).collect();
        let tokens = ZImage::pack(&latents, 4, 6);
        // Token 1 is the patch at rows 0-1, columns 2-3; its first number is channel 0 at (0, 2).
        assert_eq!((tokens[64], tokens[64 + 16], tokens[64 + 32]), (2.0, 3.0, 8.0));
        assert_eq!(ZImage::unpack(&tokens, 4, 6), latents);
    }

    #[test]
    fn the_schedule_and_steps_run_from_noise_to_the_image() {
        let s = ZImage::schedule(4, 6.0);
        assert_eq!((s.len(), s[0], s[4]), (5, 1.0, 0.0));
        // The last level before the end: 1/4 moved by 6.
        assert!((s[3] - 1.5 / 2.25).abs() < 1e-12);
        let rows = ZImage::steps(&s, 5.0);
        assert_eq!((rows.len(), f32::from_le_bytes(rows[4..8].try_into().unwrap())), (4 * 256, 6.0));
    }
}
