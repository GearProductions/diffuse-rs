//! Krea 2's transformer (krea-ai/krea-2, `mmdit.py`; Raw and Turbo are the same layout), as a plan, and what its
//! sampling computes on the CPU.
//!
//! One stream, 6144 wide, 28 blocks: a norm by the root mean square with learnt weights, times `1 + scale` plus a
//! shift; queries (48 heads of 128), keys and values (12 heads, each shared by 4 heads of queries) and a gate a
//! number, all from the same input, no bias; queries and keys normed by head and turned (RoPE, neighbours paired:
//! 16 pairs of the index, 24 of the row, 24 of the column); attention over every token; the result times `sigmoid` of
//! the gates, a layer, times the timestep's gate, added to the stream; then the same modulation, a gated MLP
//! (`silu(gate) * up`, 16384 wide) and its gate. The six vectors of a block are the timestep's (the same for every
//! block) plus learnt ones of its own: no layer a block.
//!
//! The stream holds the prompt's tokens and the picture's. A prompt token is 12 states of Qwen3-VL-4B (2560 numbers
//! each): two blocks of attention among a token's own 12 states, the 12 added up into one with learnt weights, two
//! blocks over the prompt's tokens, then two layers to the stream's width. None of it depends on the timestep: it
//! runs once a prompt (the reference runs it again every step). A picture token is a 2 x 2 patch of the
//! autoencoder's 16 channels. The reference lays the prompt first; here the picture comes first, so that its rows
//! start the stream: every token sees every other and the prompt's are not turned, so the order changes nothing.
//!
//! The weights of the norms are folded into the modulation's factors on the CPU, with the timestep's vectors, for every
//! step of a sampling at once (`mods`).
//!
//! A guided sampling runs the plan twice a step, on the empty prompt and on the prompt: `prompt`, `counts` and
//! `prediction` hold one part for each, and a pass is bound to its own.

use crate::flux2::{self, Products, SingleBlock, from_bf16, to_bf16};
use anyhow::{Context, Result, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Copy, Guided, QkRope, RmsModulate, RmsNorm, SetAttention, SetSum, Side, SigmoidGate};
use diffuse_weights::{Dtype, WeightFile};

/// Krea 2's transformer for a prompt (or two) and a picture's size.
#[derive(Clone, Copy, Debug)]
pub struct Krea2 {
    /// The prompt's tokens the plan holds: the longest of the passes'.
    pub prompt: u32,
    /// The picture's tokens: its rows times its columns, 16 pixels a side each.
    pub img: u32,
    /// Passes a step: 1, or 2 for a guided sampling (the empty prompt's, then the prompt's).
    pub passes: u32,
    /// Each block's shift of the attention's bounded softmax (`Attention::shift`), where its scores are bounded. A
    /// block whose scores are not has channels far larger than the rest: its softmax keeps a running largest score, and
    /// its keys are counted from one token's (`QkRope::kernel_less_origin`).
    pub bounded: [Option<f32>; Krea2::LAYERS as usize],
    /// The steps of the sampling: `mods` holds every step's.
    pub steps: u32,
    /// The blocks' large products in bf16, or in 8 bits (`flux2::product`), and the MLP's second layer
    /// (`Products::outliers`).
    pub products: Products,
    pub second_layer: Products,
}

/// The buffers a block reads and writes.
struct Buffers {
    normed: usize,
    qkvg: usize,
    attended: usize,
    hidden: usize,
    mods: usize,
    norms: usize,
    turns: usize,
    /// A block's keys are counted from one token's (`QkRope::kernel_less_origin`): that token's, floats.
    origin: usize,
    counts: usize,
    codes: usize,
    code_scales: usize,
    /// With 8-bit integer products, the queries and keys in bytes and their scales (`QkRope::codes`).
    qk_codes: usize,
    qk_scales: [usize; 2],
}

impl Krea2 {
    pub const WIDTH: u32 = 6144;
    pub const HEADS: u32 = 48;
    /// Heads of queries that share one head of keys and values.
    pub const SHARED: u32 = 4;
    pub const DIM: u32 = 128;
    pub const HIDDEN: u32 = 16384;
    pub const LAYERS: u32 = 28;
    /// A block's queries, keys, values and gates, one after another in a row.
    const Q: u32 = Self::HEADS * Self::DIM;
    const KV: u32 = Self::Q / Self::SHARED;
    pub const QKVG: u32 = Self::Q + 2 * Self::KV + Self::WIDTH;
    /// A picture token's numbers: each of 16 channels' 2 x 2 pixels in turn.
    pub const LATENT: u32 = 64;
    /// A prompt token's: 12 states of 2560.
    pub const STATES: u32 = 12;
    pub const CONTEXT: u32 = 2560;
    pub const FUSION_HEADS: u32 = 20;
    pub const FUSION_HIDDEN: u32 = 6912;
    /// Numbers of the timestep's sines and cosines.
    pub const TIME: usize = 256;
    /// RoPE: the base of the frequencies, and the pairs of a head that turn with the index, the row and the column.
    pub const THETA: f64 = 1000.0;
    pub const AXES: [u32; 3] = [16, 24, 24];
    pub const EPS: f32 = 1e-5;
    /// The longest prompt the model was made to read.
    pub const MAX_PROMPT: u32 = 512;
    /// A step's vectors in `mods`, bf16: each block's six (factor, shift and gate of the attention, then of the MLP),
    /// then the last norm's factor and shift.
    pub const MODS: u32 = (6 * Self::LAYERS + 2) * Self::WIDTH;
    pub const MODS_STEP: u64 = Self::MODS as u64 * 2;
    pub const STEP_ROW: u64 = flux2::Klein::STEP_ROW;
    /// Bytes of a pass's part of `counts`: the prompt's tokens, and 256 bytes on, the stream's.
    pub const COUNTS: u64 = 512;
    /// The label of the first call of a pass: the calls before it are the prompt's part.
    pub const PASS_START: &str = "image in";

    /// Rows of the prompt's part: the prompt, and at least a block of 128.
    pub fn txt(&self) -> u32 {
        self.prompt.max(128)
    }

    /// The stream's rows: the picture's, then the prompt's.
    pub fn all(&self) -> u32 {
        self.img + self.prompt
    }

    /// Bytes of a pass's part of `prompt` and of `prediction`.
    pub fn prompt_part(&self) -> u64 {
        self.txt() as u64 * Self::WIDTH as u64 * 2
    }

    pub fn prediction_part(&self) -> u64 {
        self.img as u64 * Self::LATENT as u64 * 2
    }

    /// The learnt weights of the norms that do not change with the timestep, as `norms` holds them one after
    /// another: each tensor (its numbers one is added to) and its width.
    fn norm_weights() -> Vec<(String, u32)> {
        let mut all = Vec::new();
        for n in 0..Self::LAYERS {
            all.extend(["qnorm", "knorm"].map(|part| (format!("blocks.{n}.attn.qknorm.{part}.scale"), Self::DIM)));
        }
        for block in Self::fusion_blocks() {
            all.extend(["qnorm", "knorm"].map(|part| (format!("{block}.attn.qknorm.{part}.scale"), Self::DIM)));
            all.extend(["prenorm", "postnorm"].map(|part| (format!("{block}.{part}.scale"), Self::CONTEXT)));
        }
        all.push(("txtmlp.0.scale".to_string(), Self::CONTEXT));
        all
    }

    fn fusion_blocks() -> [String; 4] {
        [("layerwise", 0), ("layerwise", 1), ("refiner", 0), ("refiner", 1)].map(|(kind, n)| format!("txtfusion.{kind}_blocks.{n}"))
    }

    /// Where a norm's weights start in `norms`, in bytes.
    fn norm_at(name: &str) -> u64 {
        let weights = Self::norm_weights();
        let at = weights.iter().position(|(n, _)| n == name).expect("one of the model's norms");
        weights[..at].iter().map(|(_, width)| *width as u64 * 4).sum()
    }

    /// The plan. Given before a run: `latents` (img x 64 bf16, the picture's patches), `states` (`txt()` x 12 rows of
    /// 2560 bf16: `Krea2::states`), `counts` (`counts()`), `norms`, `projector` and `mods` (`Learnt`), `turns`
    /// (`turns()`). The result is `prediction` (img x 64 a pass): the velocity, the picture's change per unit of time
    /// towards the noise. The calls before the one labelled `PASS_START` are the prompt's part, run once a prompt;
    /// the last call is the sampling's step, over every pass's prediction.
    pub fn plan(&self) -> Plan {
        let (w, c, img, txt, all) = (Self::WIDTH, Self::CONTEXT, self.img, self.txt(), self.all());
        assert!(img >= 128, "the picture's tokens: a block of 128 at least");
        assert!(self.prompt >= 1 && self.prompt <= Self::MAX_PROMPT, "a prompt has 1 to {} tokens", Self::MAX_PROMPT);
        assert!(self.passes == 1 || self.passes == 2, "a step has one pass, or two for guidance");
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(img, Self::LATENT), Kind::Input);
        let states = p.buffer("states", rows_of(txt * Self::STATES, c), Kind::Input);
        let counts = p.buffer("counts", self.passes as u64 * Self::COUNTS, Kind::Input);
        let norms = p.buffer("norms", Self::norm_weights().iter().map(|(_, width)| *width as u64 * 4).sum(), Kind::Input);
        let projector = p.buffer("projector", Self::STATES as u64 * 4, Kind::Input);
        let mods = p.buffer("mods", self.steps as u64 * Self::MODS_STEP, Kind::Input);
        let turns = p.buffer("turns", all as u64 * Self::DIM as u64 * 4, Kind::Input);
        let (a, b) = (p.buffer("tokens.a", rows_of(all, w), Kind::Scratch), p.buffer("tokens.b", rows_of(all, w), Kind::Scratch));
        // (An attention reads whole blocks of keys, past the last row to the end of the last block it walks: they
        // must hold numbers, and start as zeros.)
        let qkvg = p.buffer("qkvg", rows_of(all + SingleBlock::key_slack(all), Self::QKVG), Kind::Scratch);
        p.zeros_from(qkvg, 0);
        let (codes, code_scales) = if self.products.f8() {
            (p.buffer("f8.codes", all as u64 * Self::HIDDEN as u64, Kind::Scratch), p.buffer("f8.scales", all as u64 * 4, Kind::Scratch))
        } else {
            (0, 0)
        };
        let (qk_codes, qk_scales) = if self.products.int8_scores() {
            let rows = (all + SingleBlock::key_slack(all)) as u64;
            let codes = p.buffer("qk.codes", rows * Self::QKVG as u64, Kind::Scratch);
            let scales = [("queries", Self::HEADS), ("keys", Self::HEADS / Self::SHARED)]
                .map(|(name, heads)| p.buffer(&format!("qk.scales.{name}"), rows * heads as u64 * 4, Kind::Scratch));
            for buffer in [codes, scales[0], scales[1]] {
                p.zeros_from(buffer, 0);
            }
            (codes, scales)
        } else {
            (0, [0; 2])
        };
        let bufs = Buffers {
            normed: p.buffer("normed", rows_of(all, w), Kind::Scratch),
            qkvg,
            attended: p.buffer("attended", rows_of(all, w), Kind::Scratch),
            hidden: p.buffer("hidden", rows_of(all, Self::HIDDEN), Kind::Scratch),
            mods,
            norms,
            turns,
            origin: p.buffer("origin", Self::KV as u64 * 4, Kind::Scratch),
            counts,
            codes,
            code_scales,
            qk_codes,
            qk_scales,
        };
        let prompt = p.buffer("prompt", self.passes as u64 * self.prompt_part(), Kind::Scratch);
        let prediction = p.buffer("prediction", self.passes as u64 * self.prediction_part(), Kind::Output);

        self.prompt_part_calls(&mut p, &bufs, states, projector, prompt);

        // A pass: the picture's patches into the stream's width, the prompt after them, the 28 blocks.
        let g = Gemm { bias: true, ..Gemm::new(img, w, Self::LATENT, bf, tile) };
        let (weights, bias) = (p.buffer("first.weight", rows_of(w, Self::LATENT), Kind::Weight), p.buffer("first.bias", rows_of(1, w), Kind::Weight));
        p.call(Self::PASS_START, g.kernel(), g.groups(), &[(latents, 0), (weights, 0), (a, 0), (bias, 0)], flops(&g));
        let copy = Copy { tokens: self.prompt, width: w, elem: bf };
        p.call("prompt into the stream", copy.kernel(), copy.groups(), &[(prompt, 0), (a, rows_of(img, w))], 0.0);
        for n in 0..Self::LAYERS {
            self.block(&mut p, &bufs, n, (a, b));
        }

        // The last layer, on the picture's tokens.
        let last = Self::LAYERS as u64 * rows_of(6, w);
        let norm = RmsModulate { tokens: img, width: w, elem: bf, eps: Self::EPS };
        let binds = [(a, 0), (mods, last), (mods, last + rows_of(1, w)), (bufs.normed, 0)];
        p.call("last norm", norm.kernel(), norm.groups(), &binds, 0.0);
        let g = Gemm { bias: true, ..Gemm::new(img, Self::LATENT, w, bf, Tiling::workgroup(128, 128, 64, 64)) };
        let weights = p.buffer("last.linear.weight", rows_of(Self::LATENT, w), Kind::Weight);
        let bias = p.buffer("last.linear.bias", rows_of(1, Self::LATENT), Kind::Weight);
        p.call("last layer", g.kernel(), g.groups(), &[(bufs.normed, 0), (weights, 0), (prediction, 0), (bias, 0)], flops(&g));

        // The step: the state moved along the velocity (guided, over both passes'), and the next step's patches.
        let state = p.buffer("state", img as u64 * Self::LATENT as u64 * 4, Kind::Input);
        let rows = p.buffer("steps", self.steps as u64 * Self::STEP_ROW, Kind::Input);
        let step = Guided { numbers: img * Self::LATENT, elem: bf, passes: self.passes };
        p.call("step", step.kernel(), step.groups(), &[(prediction, 0), (state, 0), (latents, 0), (rows, 0)], 0.0);
        p
    }

    /// Calls of the plan that make the prompt's part of the stream: run once a prompt, before the steps.
    pub fn prompt_calls(plan: &Plan) -> usize {
        plan.calls.iter().position(|c| c.label == Self::PASS_START).expect("the plan has its picture's input")
    }

    /// The prompt's part: `states` to `prompt`. (Its buffers are named `fusion...`: `stream::choose` takes the
    /// transformer's blocks by `blocks.` and must not see these.)
    fn prompt_part_calls(&self, p: &mut Plan, b: &Buffers, states: usize, projector: usize, prompt: usize) {
        let (w, c, txt, hidden, heads, dim) = (Self::WIDTH, Self::CONTEXT, self.txt(), Self::FUSION_HIDDEN, Self::FUSION_HEADS, Self::DIM);
        let bf = Elem::Bf16;
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        let size = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let most = txt * Self::STATES;
        let slack = SingleBlock::key_slack(txt);
        let between = [p.buffer("fusion.a", size(most, c), Kind::Scratch), p.buffer("fusion.b", size(most, c), Kind::Scratch)];
        let normed = p.buffer("fusion.normed", size(most, c), Kind::Scratch);
        let qkvg = p.buffer("fusion.qkvg", size(most.max(txt + slack), 4 * c), Kind::Scratch);
        p.zeros_from(qkvg, 0);
        let attended = p.buffer("fusion.attended", size(most, c), Kind::Scratch);
        let activated = p.buffer("fusion.hidden", size(most, hidden), Kind::Scratch);

        let mut from = states;
        for (n, block) in Self::fusion_blocks().iter().enumerate() {
            let (layerwise, name) = (n < 2, format!("fusion.{n}"));
            let rows = if layerwise { most } else { txt };
            if n == 2 {
                let sum = SetSum { sets: txt, set: Self::STATES, width: c, elem: bf };
                let to = if from == between[0] { between[1] } else { between[0] };
                p.call("prompt: 12 states into one", sum.kernel(), sum.groups(), &[(from, 0), (projector, 0), (to, 0)], 0.0);
                from = to;
            }
            let norm = RmsNorm { tokens: rows, width: c, elem: bf, weights: Elem::F32, eps: Self::EPS };
            let at = |part: &str| Self::norm_at(&format!("{block}.{part}.scale"));
            p.call(format!("{name}: norm"), norm.kernel(), norm.groups(), &[(from, 0), (b.norms, at("prenorm")), (normed, 0)], 0.0);
            let parts = ["wq", "wk", "wv", "gate"].map(|part| format!("{block}.attn.{part}.weight"));
            let weights = p.weights(&format!("{name}.qkvg"), &parts, size(4 * c, c));
            let g = Gemm::new(rows, 4 * c, c, bf, tile);
            let label = format!("{name}: queries, keys, values, gates");
            p.call(label, g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (qkvg, 0)], flops(&g));
            // (No turns: nothing of a head is turned, and the kernel only norms it.)
            let qk = QkRope { heads, stride: 4 * c, k_at: c, turned: 0, side: Side::Both, ..Self::rope(rows) };
            let binds = [(qkvg, 0), (b.norms, at("attn.qknorm.qnorm")), (b.norms, at("attn.qknorm.knorm")), (b.turns, 0)];
            p.call(format!("{name}: queries and keys, norm"), qk.kernel(), qk.groups(), &binds, 0.0);
            if layerwise {
                let k = SetAttention { rows, set: Self::STATES, heads, dim, stride: 4 * c, q_at: 0, k_at: c, v_at: 2 * c, elem: bf };
                p.call(format!("{name}: attention"), k.kernel(), k.groups(), &[(qkvg, 0), (attended, 0)], 0.0);
            } else {
                let k = Attention {
                    heads,
                    tokens: txt,
                    stride: 4 * c,
                    k_at: c,
                    v_at: 2 * c,
                    out_stride: c,
                    kv_group: 1,
                    limit: true,
                    bounded: false,
                    shift: 0.0,
                    ..self.attention()
                };
                let binds = [(qkvg, 0), (qkvg, 0), (qkvg, 0), (attended, 0), (b.counts, 0)];
                p.call(format!("{name}: attention"), k.kernel(), k.groups(), &binds, 0.0);
            }
            let gate = SigmoidGate { tokens: rows, width: c, stride: 4 * c, gate_at: 3 * c, elem: bf };
            p.call(format!("{name}: gated"), gate.kernel(), gate.groups(), &[(attended, 0), (qkvg, 0), (attended, 0)], 0.0);
            let mid = if from == between[0] { between[1] } else { between[0] };
            let weights = p.weights(&format!("{name}.out"), &[format!("{block}.attn.wo.weight")], size(c, c));
            let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(rows, c, c, bf, tile) };
            let binds = [(attended, 0), (weights, 0), (mid, 0), (from, 0)];
            p.call(format!("{name}: attention's layer and sum"), g.kernel(), g.groups(), &binds, flops(&g));

            p.call(format!("{name}: second norm"), norm.kernel(), norm.groups(), &[(mid, 0), (b.norms, at("postnorm")), (normed, 0)], 0.0);
            let parts = ["gate", "up"].map(|part| format!("{block}.mlp.{part}.weight"));
            let weights = p.weights(&format!("{name}.gate_up"), &parts, size(2 * hidden, c));
            let g = Gemm { pair: hidden, ..Gemm::new(rows, hidden, c, bf, half_tiles) }.cached();
            let binds = [(normed, 0), (weights, 0), (activated, 0)];
            p.call(format!("{name}: the MLP, gated"), g.kernel(), g.groups(), &binds, 2.0 * flops(&g));
            let to = if mid == between[0] { between[1] } else { between[0] };
            let weights = p.weights(&format!("{name}.down"), &[format!("{block}.mlp.down.weight")], size(c, hidden));
            let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(rows, c, hidden, bf, tile) };
            let binds = [(activated, 0), (weights, 0), (to, 0), (mid, 0)];
            p.call(format!("{name}: second layer and sum"), g.kernel(), g.groups(), &binds, flops(&g));
            from = to;
        }

        // Into the stream's width: a norm, two layers with GELU between.
        let norm = RmsNorm { tokens: txt, width: c, elem: bf, weights: Elem::F32, eps: Self::EPS };
        p.call("prompt: last norm", norm.kernel(), norm.groups(), &[(from, 0), (b.norms, Self::norm_at("txtmlp.0.scale")), (normed, 0)], 0.0);
        let middle = p.buffer("fusion.middle", size(txt, w), Kind::Scratch);
        for (name, ins, x, to, gelu) in [("txtmlp.1", c, normed, middle, true), ("txtmlp.3", w, middle, prompt, false)] {
            let weights = p.buffer(&format!("{name}.weight"), size(w, ins), Kind::Weight);
            let bias = p.buffer(&format!("{name}.bias"), size(1, w), Kind::Weight);
            let g = Gemm { bias: true, gelu, tanh: gelu, ..Gemm::new(txt, w, ins, bf, tile) };
            p.call(format!("prompt: {name}"), g.kernel(), g.groups(), &[(x, 0), (weights, 0), (to, 0), (bias, 0)], flops(&g));
        }
    }

    /// The norm and the turns of a block's queries (`Side::Queries`) and keys.
    fn rope(tokens: u32) -> QkRope {
        QkRope {
            tokens,
            heads: Self::HEADS,
            dim: Self::DIM,
            stride: Self::QKVG,
            q_at: 0,
            k_at: Self::Q,
            elem: Elem::Bf16,
            scales: Elem::F32,
            eps: Self::EPS,
            halves: false,
            side: Side::Queries,
            turned: Self::DIM,
            norm: true,
            position: false,
            codes: false,
        }
    }

    /// One block over the whole stream: from `stream.0` through `stream.1` back to `stream.0`.
    fn block(&self, p: &mut Plan, b: &Buffers, n: u32, stream: (usize, usize)) {
        let (w, all, hidden) = (Self::WIDTH, self.all(), Self::HIDDEN);
        let bf = Elem::Bf16;
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        let (from, mid) = stream;
        let of = |part: &str| format!("blocks.{n}.{part}");
        // The place in `mods` of one of the block's six vectors.
        let mods = |i: u32| (6 * n + i) as u64 * w as u64 * 2;
        let packed = (b.codes, b.code_scales);

        let norm = RmsModulate { tokens: all, width: w, elem: bf, eps: Self::EPS };
        p.call(of("norm"), norm.kernel(), norm.groups(), &[(from, 0), (b.mods, mods(0)), (b.mods, mods(1)), (b.normed, 0)], 0.0);
        let parts = ["wq", "wk", "wv", "gate"].map(|part| of(&format!("attn.{part}.weight")));
        let g = Gemm::new(all, Self::QKVG, w, bf, tile);
        let label = of("queries, keys, values, gates");
        flux2::product(p, self.products, packed, label, g, &of("attn.qkvg"), &parts, (b.normed, 0), &[(b.qkvg, 0)], flops(&g));
        let scales = ["qnorm", "knorm"].map(|part| Self::norm_at(&of(&format!("attn.qknorm.{part}.scale"))));
        let binds = [(b.qkvg, 0), (b.norms, scales[0]), (b.norms, scales[1]), (b.turns, 0)];
        let bytes = self.products.int8_scores();
        let as_bytes = if bytes { vec![(b.qk_codes, 0), (b.qk_scales[0], 0), (b.qk_scales[1], 0)] } else { Vec::new() };
        let (floats, binds) = (binds, [&binds[..], &as_bytes].concat());
        let queries = QkRope { codes: bytes, ..Self::rope(all) };
        p.call(of("queries, norm and RoPE"), queries.kernel(), queries.groups(), &binds, 0.0);
        let keys = QkRope { heads: Self::HEADS / Self::SHARED, side: Side::Keys, ..queries };
        if self.bounded[n as usize].is_some() {
            p.call(of("keys, norm and RoPE"), keys.kernel(), keys.groups(), &binds, 0.0);
        } else {
            // (Counted from the picture's last token's. One number of block 0's is within half a percent of 600 for every
            // token: rounded to bf16 as it is, it alone moves the velocity by a quarter of its size.)
            let floats = [&floats[..], &[(b.origin, 0)]].concat();
            let made = QkRope { codes: false, ..keys };
            p.call(of("keys, the origin"), made.origin_kernel(self.img - 1), made.origin_groups(), &floats, 0.0);
            let binds = [&binds[..], &[(b.origin, 0)]].concat();
            p.call(of("keys, norm and RoPE"), keys.kernel_less_origin(), keys.groups(), &binds, 0.0);
        }
        let shift = self.bounded[n as usize];
        let attention = Attention { bounded: shift.is_some(), shift: shift.unwrap_or(0.0), int8: bytes, ..self.attention() };
        let qk = if bytes { b.qk_codes } else { b.qkvg };
        let mut binds = vec![(qk, 0), (qk, 0), (b.qkvg, 0), (b.attended, 0)];
        if attention.limit {
            binds.push((b.counts, Self::COUNTS / 2));
        }
        if bytes {
            binds.extend(b.qk_scales.map(|scales| (scales, 0)));
        }
        p.call(of("attention"), attention.kernel(), attention.groups(), &binds, 4.0 * all as f64 * all as f64 * w as f64);
        let gate = SigmoidGate { tokens: all, width: w, stride: Self::QKVG, gate_at: Self::Q + 2 * Self::KV, elem: bf };
        p.call(of("attention, its gates"), gate.kernel(), gate.groups(), &[(b.attended, 0), (b.qkvg, 0), (b.attended, 0)], 0.0);
        let g = Gemm { plus: Some(Plus::Gated(0)), ..Gemm::new(all, w, w, bf, tile) };
        let (label, weights) = (of("attention's layer, gate and sum"), of("attn.wo.weight"));
        let rest = [(mid, 0), (from, 0), (b.mods, mods(2))];
        flux2::product(p, self.products, packed, label, g, &weights, std::slice::from_ref(&weights), (b.attended, 0), &rest, flops(&g));

        p.call(of("second norm"), norm.kernel(), norm.groups(), &[(mid, 0), (b.mods, mods(3)), (b.mods, mods(4)), (b.normed, 0)], 0.0);
        let parts = ["gate", "up"].map(|part| of(&format!("mlp.{part}.weight")));
        let g = Gemm { pair: hidden, ..Gemm::new(all, hidden, w, bf, half_tiles) }.cached();
        let label = of("the MLP, gated");
        flux2::product(p, self.products, packed, label, g, &of("mlp.gate_up"), &parts, (b.normed, 0), &[(b.hidden, 0)], 2.0 * flops(&g));
        let g = Gemm { plus: Some(Plus::Gated(0)), ..Gemm::new(all, w, hidden, bf, tile) };
        let (label, weights) = (of("second layer, gate and sum"), of("mlp.down.weight"));
        let rest = [(from, 0), (mid, 0), (b.mods, mods(5))];
        flux2::product(p, self.second_layer, packed, label, g, &weights, std::slice::from_ref(&weights), (b.hidden, 0), &rest, flops(&g));
    }

    /// The blocks' attention over the stream, its softmax the one for scores without a bound and its scores in bf16.
    /// With two passes, a pass's keys end at its own prompt's (`counts`).
    pub fn attention(&self) -> Attention {
        Attention {
            heads: Self::HEADS,
            tokens: self.all(),
            dim: Self::DIM,
            elem: Elem::Bf16,
            scale: 1.0 / (Self::DIM as f32).sqrt(),
            stride: Self::QKVG,
            q_at: 0,
            k_at: Self::Q,
            v_at: Self::Q + Self::KV,
            out_stride: Self::WIDTH,
            out_offset: 0,
            threads: 256,
            rows: 128,
            keys: SingleBlock::KEYS,
            narrow: 32,
            bounded: false,
            shift: 0.0,
            reload: false,
            kv_group: Self::SHARED,
            causal: false,
            limit: self.passes > 1,
            parts: 1,
            walk: SingleBlock::WALK,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        }
    }

    /// The `counts` buffer: for each pass, its prompt's tokens and its stream's.
    pub fn counts(&self, prompts: &[u32]) -> Vec<u8> {
        assert_eq!(prompts.len(), self.passes as usize, "a prompt a pass");
        let mut bytes = vec![0u8; self.passes as usize * Self::COUNTS as usize];
        for (part, prompt) in bytes.chunks_mut(Self::COUNTS as usize).zip(prompts) {
            part[..4].copy_from_slice(&prompt.to_le_bytes());
            part[Self::COUNTS as usize / 2..][..4].copy_from_slice(&(self.img + prompt).to_le_bytes());
        }
        bytes
    }

    /// The `turns` buffer for a picture of `rows` x `cols` tokens: for each row of the stream, the cos then the sin of
    /// each of a head's 64 pairs. The picture's token at (row, column) is at (0, row, column), the prompt's are not
    /// turned.
    pub fn turns(&self, rows: u32, cols: u32) -> Vec<f32> {
        assert_eq!(rows * cols, self.img, "the picture's tokens");
        let mut turns = Vec::with_capacity((self.all() * Self::DIM) as usize);
        for token in 0..self.all() {
            let place = if token < self.img { [0, token / cols, token % cols] } else { [0; 3] };
            for (place, pairs) in place.into_iter().zip(Self::AXES) {
                for pair in 0..pairs {
                    let (sin, cos) = (place as f64 / Self::THETA.powf(pair as f64 / pairs as f64)).sin_cos();
                    turns.extend([cos as f32, sin as f32]);
                }
            }
        }
        turns
    }

    /// The `states` buffer from the text encoder's 12 states of a prompt (each `tokens` rows of 2560 bf16): a token's
    /// 12 one after another, zeros past the prompt.
    pub fn states(&self, states: &[Vec<u8>]) -> Vec<u8> {
        assert_eq!(states.len(), Self::STATES as usize, "12 states");
        let row = Self::CONTEXT as usize * 2;
        let mut bytes = Vec::with_capacity(self.txt() as usize * states.len() * row);
        for token in 0..states[0].len() / row {
            for state in states {
                bytes.extend_from_slice(&state[token * row..][..row]);
            }
        }
        bytes.resize(self.txt() as usize * states.len() * row, 0);
        bytes
    }

    /// The noise levels of a sampling, from 1 to 0: evenly spaced, then moved towards the noise by `mu`
    /// (`exp(mu) / (exp(mu) + 1 / t - 1)`).
    pub fn schedule(steps: u32, mu: f64) -> Vec<f32> {
        let shift = mu.exp();
        (0..=steps)
            .map(|i| {
                let t = (steps - i) as f64 / steps as f64;
                if i == steps { 0.0 } else { (shift / (shift + 1.0 / t - 1.0)) as f32 }
            })
            .collect()
    }

    /// Raw's `mu` for a picture of so many tokens: on the line through 0.5 at 256 x 256 and 1.15 at 1280 x 1280.
    pub fn mu(img: u32) -> f64 {
        let (small, large) = (16.0f64.powi(2), 80.0f64.powi(2));
        0.5 + (img as f64 - small) * (TURBO_MU - 0.5) / (large - small)
    }

    /// The `steps` buffer: for each step, how far it moves the state along the velocity, and how far the guided
    /// velocity is from the empty prompt's towards the prompt's (`1 + guidance`: the makers count from the prompt's).
    pub fn steps(times: &[f32], guidance: f32) -> Vec<u8> {
        let mut rows = Vec::with_capacity(times.len() * Self::STEP_ROW as usize);
        for pair in times.windows(2) {
            rows.extend((pair[1] - pair[0]).to_le_bytes());
            rows.extend((1.0 + guidance).to_le_bytes());
            rows.resize(rows.len().next_multiple_of(Self::STEP_ROW as usize), 0);
        }
        rows
    }
}

/// The makers' samplings: Turbo's 8 steps without guidance, at a `mu` of its own whatever the size; Raw's 52 steps,
/// guidance 3.5.
pub const TURBO_STEPS: u32 = 8;
pub const TURBO_MU: f64 = 1.15;
pub const RAW_STEPS: u32 = 52;
pub const RAW_GUIDANCE: f32 = 3.5;

fn flops(g: &Gemm) -> f64 {
    2.0 * g.m as f64 * g.n as f64 * g.k as f64
}

/// What the plan reads of the model's file through the CPU: the timestep's layers and the learnt numbers that go with
/// them.
pub struct Learnt<'a> {
    files: &'a [WeightFile],
}

impl<'a> Learnt<'a> {
    pub fn new(files: &'a [WeightFile]) -> Learnt<'a> {
        Learnt { files }
    }

    /// A tensor's bytes, and whether they are f32 (or bf16).
    fn tensor(&self, name: &str) -> Result<(&'a [u8], bool)> {
        let file = self.files.iter().find(|f| f.get(name).is_some()).with_context(|| format!("no file of the transformer has {name}"))?;
        let dtype = &file.get(name).expect("found in this file").dtype;
        ensure!(matches!(dtype, Dtype::F32 | Dtype::BF16), "{name} is {}, not f32 or bf16", dtype.name());
        Ok((file.bytes(name)?, *dtype == Dtype::F32))
    }

    /// A tensor's numbers, which must be `count`.
    fn numbers(&self, name: &str, count: usize) -> Result<Vec<f32>> {
        let (bytes, floats) = self.tensor(name)?;
        let held = bytes.len() / if floats { 4 } else { 2 };
        ensure!(held == count, "{name} holds {held} numbers, the model expects {count}");
        let mut numbers = vec![0f32; count];
        widen(bytes, floats, &mut numbers);
        Ok(numbers)
    }

    /// The largest score each block's attention can give.
    pub fn score_bounds(&self) -> Result<[f32; Krea2::LAYERS as usize]> {
        let mut bounds = [0f32; Krea2::LAYERS as usize];
        for (n, bound) in bounds.iter_mut().enumerate() {
            let scales = |part: &str| -> Result<Vec<f32>> {
                Ok(self.numbers(&format!("blocks.{n}.attn.qknorm.{part}.scale"), Krea2::DIM as usize)?.iter().map(|v| v + 1.0).collect())
            };
            *bound = SingleBlock::klein(128, false).score_bound(&scales("qnorm")?, &scales("knorm")?);
        }
        Ok(bounds)
    }

    /// The `norms` buffer.
    pub fn norms(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for (name, width) in Krea2::norm_weights() {
            bytes.extend(self.numbers(&name, width as usize)?.iter().flat_map(|v| (v + 1.0).to_le_bytes()));
        }
        Ok(bytes)
    }

    /// The `projector` buffer.
    pub fn projector(&self) -> Result<Vec<u8>> {
        Ok(self.numbers("txtfusion.projector.weight", Krea2::STATES as usize)?.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    /// The `mods` buffer for a sampling's times (1 is noise): the timestep's vectors through its layers, in floats,
    /// each block's own added, the norms' weights in the factors. All the times at once, so that the layers (0.9 GB
    /// in floats) are read once.
    pub fn mods(&self, times: &[f32], threads: usize) -> Result<Vec<u8>> {
        let w = Krea2::WIDTH as usize;
        let gelu = |xs: &[Vec<f32>]| -> Vec<Vec<f32>> { xs.iter().map(|x| x.iter().map(|v| gelu_tanh(*v)).collect()).collect() };
        let waves: Vec<Vec<f32>> = times.iter().map(|t| waves(*t)).collect();
        let hidden = self.layer("tmlp.0", &waves, w, threads)?;
        let t = self.layer("tmlp.2", &gelu(&hidden), w, threads)?;
        let shared = self.layer("tproj.1", &gelu(&t), 6 * w, threads)?;
        let mut blocks = Vec::new();
        for n in 0..Krea2::LAYERS {
            let norms = [self.numbers(&format!("blocks.{n}.prenorm.scale"), w)?, self.numbers(&format!("blocks.{n}.postnorm.scale"), w)?];
            blocks.push((self.numbers(&format!("blocks.{n}.mod.lin"), 6 * w)?, norms));
        }
        let (last, last_norm) = (self.numbers("last.modulation.lin", 2 * w)?, self.numbers("last.norm.scale", w)?);
        let mut bytes = Vec::with_capacity(times.len() * Krea2::MODS_STEP as usize);
        let mut put = |v: f32| bytes.extend(to_bf16(v).to_le_bytes());
        for (t, shared) in t.iter().zip(&shared) {
            for (own, norms) in &blocks {
                for (i, (v, o)) in shared.iter().zip(own).enumerate() {
                    // (Of each three vectors the first is the scale: times the norm's weight, a whole factor.)
                    put(if (i / w).is_multiple_of(3) { (1.0 + v + o) * (1.0 + norms[i / w / 3][i % w]) } else { v + o });
                }
            }
            for i in 0..w {
                put((1.0 + t[i] + last[i]) * (1.0 + last_norm[i]));
            }
            for i in 0..w {
                put(t[i] + last[w + i]);
            }
        }
        Ok(bytes)
    }

    /// A layer with its bias on several rows at once.
    fn layer(&self, name: &str, xs: &[Vec<f32>], outs: usize, threads: usize) -> Result<Vec<Vec<f32>>> {
        let ((weights, floats), bias) = (self.tensor(&format!("{name}.weight"))?, self.numbers(&format!("{name}.bias"), outs)?);
        let ins = xs.first().map_or(0, Vec::len);
        let row = ins * if floats { 4 } else { 2 };
        ensure!(row > 0 && weights.len() == outs * row, "{name} is not {outs} x {ins}");
        let share = outs.div_ceil(threads.max(1));
        // Each thread's rows: their results on every x, one output after another.
        let parts: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let started: Vec<_> = weights
                .chunks(share * row)
                .zip(bias.chunks(share))
                .map(|(weights, bias)| {
                    scope.spawn(move || {
                        let mut numbers = vec![0f32; ins];
                        let mut out = Vec::with_capacity(bias.len() * xs.len());
                        for (bytes, bias) in weights.chunks_exact(row).zip(bias) {
                            widen(bytes, floats, &mut numbers);
                            out.extend(xs.iter().map(|x| dot(&numbers, x) + bias));
                        }
                        out
                    })
                })
                .collect();
            started.into_iter().map(|t| t.join().expect("a layer's rows")).collect()
        });
        Ok((0..xs.len()).map(|x| parts.iter().flat_map(|part| part.iter().skip(x).step_by(xs.len()).copied()).collect()).collect())
    }
}

/// The numbers of some bytes of f32, or of bf16.
fn widen(bytes: &[u8], floats: bool, to: &mut [f32]) {
    if floats {
        for (to, b) in to.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *to = f32::from_le_bytes(*b);
        }
    } else {
        for (to, b) in to.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *to = from_bf16(u16::from_le_bytes(*b));
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 16];
    for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum()
}

/// GELU by its tanh approximation.
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (std::f32::consts::FRAC_2_PI.sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// A time's 128 cosines, then its 128 sines, of `1000 t` times frequencies from 1 down towards 1/10000.
fn waves(t: f32) -> Vec<f32> {
    let half = Krea2::TIME / 2;
    let angle = |i: usize| t as f64 * 1000.0 * (-(10000f64.ln()) * i as f64 / half as f64).exp();
    (0..half).map(|i| angle(i).cos() as f32).chain((0..half).map(|i| angle(i).sin() as f32)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turbo() -> Krea2 {
        let mut bounded = [Some(0.0); Krea2::LAYERS as usize];
        bounded[0] = None;
        Krea2 { prompt: 60, img: 4096, passes: 1, bounded, steps: 8, products: Products::Bf16, second_layer: Products::Bf16 }
    }

    #[test]
    fn the_plan_reads_the_published_files_tensors() {
        let plan = turbo().plan();
        let read: std::collections::BTreeSet<&str> = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).flat_map(|b| b.tensors()).collect();
        // The file's 430: what the plan reads itself, the norms and the projector, and what `mods` is made from (a
        // block's vectors and two norms, the last's two, the timestep's three layers).
        let through_the_cpu = Krea2::norm_weights().len() + 1 + 3 * 28 + 2 + 6;
        assert_eq!(read.len() + through_the_cpu, 430);
        let block = 2 * 6144u64 * (15360 + 6144 + 3 * 16384);
        let fusion = 2 * 2560u64 * (5 * 2560 + 3 * 6912);
        let ends = 2 * (6144 * 65 + 64 * 6145 + 6144 * 2561 + 6144 * 6145);
        assert_eq!(plan.bytes(Kind::Weight), 28 * block + 4 * fusion + ends);
        assert_eq!(plan.calls.len() - Krea2::prompt_calls(&plan), 2 + 28 * 10 + 1 + 3);
        // The blocks a card streams are the transformer's, not the prompt's.
        let blocks = crate::stream::blocks(&plan, "blocks.");
        assert_eq!((blocks.len(), blocks[0].len()), (28, 4));
        // A block's kernels are the same for every block.
        assert!(plan.kernels.len() < 40, "{} kernels", plan.kernels.len());
    }

    #[test]
    fn a_guided_plan_holds_both_passes() {
        let model = Krea2 { passes: 2, steps: 52, ..turbo() };
        let plan = model.plan();
        let bytes = |name: &str| plan.buffers[plan.find(name).unwrap()].bytes;
        assert_eq!((bytes("prediction"), bytes("prompt")), (2 * 4096 * 128, 2 * 128 * 6144 * 2));
        for at in [model.prompt_part(), model.prediction_part(), Krea2::MODS_STEP, Krea2::COUNTS / 2] {
            assert!(at.is_multiple_of(256), "a binding starts at {at}");
        }
        let counts = model.counts(&[7, 60]);
        let count = |at: usize| u32::from_le_bytes(counts[at..at + 4].try_into().unwrap());
        assert_eq!([count(0), count(256), count(512), count(768)], [7, 4103, 60, 4156]);
        let whole = Krea2 { products: Products::I8, second_layer: Products::F8, ..model }.plan();
        assert_eq!(whole.buffers.iter().filter(|b| b.name.ends_with(".codes") && b.kind == Kind::Input).count(), 28 * 4);
    }

    #[test]
    fn the_noise_levels_are_the_makers() {
        // exp(1.15) / (exp(1.15) + 1 / t - 1) at t = 7/8 and 1/8.
        let turbo = Krea2::schedule(8, TURBO_MU);
        assert_eq!((turbo.len(), turbo[0], turbo[8]), (9, 1.0, 0.0));
        assert!((turbo[1] - 0.956_727).abs() < 1e-4 && (turbo[7] - 0.310_88).abs() < 1e-3, "{turbo:?}");
        assert!((Krea2::mu(256) - 0.5).abs() < 1e-12 && (Krea2::mu(6400) - 1.15).abs() < 1e-12);
        let steps = Krea2::steps(&[1.0, 0.75, 0.0], 3.5);
        let number = |at: usize| f32::from_le_bytes(steps[at..at + 4].try_into().unwrap());
        assert_eq!((steps.len(), number(0), number(4), number(256)), (512, -0.25, 4.5, -0.75));
    }

    #[test]
    fn the_pictures_tokens_are_turned_by_row_and_column() {
        let model = Krea2 { img: 128, ..turbo() };
        let turns = model.turns(8, 16);
        assert_eq!(turns.len(), 188 * 128);
        // Token (1, 2): the index's 16 pairs at 0, the rows' first pair at 1, the columns' at 2.
        let token = &turns[18 * 128..][..128];
        assert_eq!((token[0], token[1], token[31]), (1.0, 0.0, 0.0));
        assert_eq!((token[32], token[33]), (1f64.cos() as f32, 1f64.sin() as f32));
        assert_eq!((token[80], token[81]), (2f64.cos() as f32, 2f64.sin() as f32));
        assert!(turns[128 * 128..].as_chunks::<2>().0.iter().all(|t| *t == [1.0, 0.0]));
    }

    #[test]
    fn a_tokens_states_follow_each_other() {
        let state = |n: usize| -> Vec<u8> { (0..2 * 2560).flat_map(|i| to_bf16((n * 2 + i / 2560) as f32).to_le_bytes()).collect() };
        let states = Krea2 { prompt: 2, ..turbo() }.states(&(0..12).map(state).collect::<Vec<_>>());
        let first = |row: usize| from_bf16(u16::from_le_bytes([states[row * 5120], states[row * 5120 + 1]]));
        assert_eq!(states.len(), 128 * 12 * 5120);
        assert_eq!([0, 1, 11, 12, 23, 24].map(first), [0.0, 2.0, 22.0, 1.0, 23.0, 0.0]);
        assert!((gelu_tanh(1.0) - 0.841_192).abs() < 1e-5 && gelu_tanh(0.0) == 0.0);
        let w = waves(0.5);
        assert_eq!((w.len(), w[0], w[128]), (256, 500f64.cos() as f32, 500f64.sin() as f32));
    }
}
