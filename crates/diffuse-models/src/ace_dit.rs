//! ACE Music V1 Flash's DiT and its two text encoders (ACE-Music/ACE-Music-V1-Flash, `dit/`; the makers' code is
//! `acemusic/backend/pytorch/dit*.py` over transformers' Qwen3.5 layers).
//!
//! All three are towers of 24 Qwen3.5 layers: three in four mix the tokens with a Gated DeltaNet (a recurrence,
//! `diffuse_spirv::delta`), the fourth with attention (8 heads of 256 queries, keys and values shared by 4 heads,
//! a quarter of each head turned by position, the result gated by `sigmoid` of a second set of queries); each layer
//! then a gated MLP. A Qwen3.5 norm multiplies by `1 + w`, kept here as floats.
//!
//! The text encoders (1024 wide, causal) read the caption with its metadata and the lyrics. The DiT (2048 wide)
//! reads, in one sequence: the caption's states, the lyrics', a learnt "no vocal reference" token, the time's
//! token and a window of audio frames (up to 768, 25 a second), each frame's row made of its state, the silence
//! the training began from, a mark every fifth frame and the language model's music token. The DiT is
//! bidirectional: attention sees every token, and every other DeltaNet layer runs from the last token to the first.
//! Its last six layers read the refiner: each audio row's query also attends to 16 learnt rows. It predicts the
//! velocity of a flow from noise (t = 1) to the frames' latents (t = 0), which the audio decoder turns into sound.
//!
//! The input's three products (the frame's state through `target_proj` then `proj_in`; `proj_out` then
//! `flow_head`) are each folded into one at load. What does not change during a window (the silence, the marks, the
//! music tokens, the texts) is computed once a window (`AceDit::PREP` calls); a pass is the rest.
//!
//! "ACE Music" (https://acemusic.ai): the weights are under the ACE Music v1 Flash Community License Agreement.

use crate::flux2::{from_bf16, to_bf16};
use anyhow::{Context, Result, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::delta::{Carry, DeltaPrep, DeltaScan};
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Copy, GatedNorm, QkRope, Refine, RmsNorm, Side, SigmoidGate};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, WeightFile};

const BF: Elem = Elem::Bf16;

/// A tower of Qwen3.5 layers as ACE uses it.
#[derive(Clone, Copy, Debug)]
pub struct Tower {
    pub width: u32,
    /// The MLP's hidden numbers.
    pub inter: u32,
    pub layers: u32,
    /// The DiT's: attention sees every token and every other DeltaNet layer runs backwards. The text encoders'
    /// see the tokens before.
    pub bidirectional: bool,
    /// Layers from this one on read the refiner.
    pub refiner_from: Option<u32>,
    /// Attention's heads of queries, and of keys and values.
    pub heads: u32,
    pub kv_heads: u32,
    /// A DeltaNet's heads of values; its queries and keys have `LINEAR_HEADS`.
    pub values: u32,
}

impl Tower {
    /// The heads of Qwen3.5's 0.8B and 2B, which ACE Music's towers are.
    const SMALL: Tower = Tower {
        width: 0,
        inter: 0,
        layers: 0,
        bidirectional: false,
        refiner_from: None,
        heads: Tower::HEADS,
        kv_heads: Tower::KV_HEADS,
        values: Tower::LINEAR_HEADS,
    };
    pub const DIT: Tower = Tower { width: 2048, inter: 6144, layers: 24, bidirectional: true, refiner_from: Some(18), ..Tower::SMALL };
    pub const TEXT: Tower = Tower { width: 1024, inter: 3584, layers: 24, ..Tower::SMALL };
    /// A DeltaNet's heads and their numbers (queries, keys and values alike).
    pub const LINEAR_HEADS: u32 = 16;
    pub const LINEAR_DIM: u32 = 128;
    /// Attention's heads of queries, of keys and values, and their numbers; the numbers of a head turned.
    pub const HEADS: u32 = 8;
    pub const KV_HEADS: u32 = 2;
    pub const DIM: u32 = 256;
    pub const TURNED: u32 = 64;
    /// The base of RoPE's frequencies.
    pub const THETA: f64 = 1e7;
    /// A DeltaNet's first product: queries, keys, values, `z` (the gate of its norm), then `b` and `a` (a number a
    /// head each).
    pub const PROJ: u32 = 4 * 2048 + 2 * 16;
    pub const Z_AT: u32 = 3 * 2048;
    pub const B_AT: u32 = 4 * 2048;
    pub const A_AT: u32 = 4 * 2048 + 16;
    /// Attention's first product: the queries, their gates, the keys, the values.
    pub const QKV: u32 = 2 * 2048 + 2 * 512;
    /// Learnt rows the refiner reads.
    pub const REFINER_ROWS: u32 = 16;

    /// Numbers a token of what either kind of mixer makes, before its last layer.
    pub fn inner(&self) -> u32 {
        assert_eq!(self.values * Self::LINEAR_DIM, self.heads * Self::DIM, "both mixers are as wide");
        self.values * Self::LINEAR_DIM
    }

    /// The width of attention's first product (`QKV`), and of a DeltaNet's (`PROJ`): where its `z`, `b` and `a` are.
    pub fn qkv(&self) -> u32 {
        2 * self.inner() + 2 * self.kv_heads * Self::DIM
    }
    pub fn proj(&self) -> u32 {
        self.a_at() + self.values
    }
    pub fn z_at(&self) -> u32 {
        2 * Self::LINEAR_HEADS * Self::LINEAR_DIM + self.inner()
    }
    pub fn b_at(&self) -> u32 {
        self.z_at() + self.inner()
    }
    pub fn a_at(&self) -> u32 {
        self.b_at() + self.values
    }

    /// Whether a layer is attention (every fourth) rather than a DeltaNet.
    pub fn attention(layer: u32) -> bool {
        layer % 4 == 3
    }

    /// Whether a DeltaNet layer runs from the last token to the first.
    pub fn reversed(&self, layer: u32) -> bool {
        self.bidirectional && layer % 2 == 1 && !Self::attention(layer)
    }

    /// The rotations of tokens `0..tokens`: a cosine and a sine for each of a head's 32 turned pairs.
    pub fn turns(tokens: u32) -> Vec<f32> {
        let pairs = Self::TURNED / 2;
        let mut turns = Vec::with_capacity((tokens * Self::TURNED) as usize);
        for n in 0..tokens {
            for pair in 0..pairs {
                let frequency = 1.0 / Self::THETA.powf(pair as f64 / pairs as f64);
                let (sin, cos) = (n as f64 * frequency).sin_cos();
                turns.extend([cos as f32, sin as f32]);
            }
        }
        turns
    }
}

/// A weight buffer made from the file's tensors at load.
#[derive(Clone, Debug)]
pub(crate) enum Derived {
    /// A Qwen3.5 norm's weights `w` as the floats `1 + w`.
    Norm(String),
    /// A DeltaNet's convolution (`[channels][1][4]`), or a norm's weights, as floats.
    Taps(String),
    /// A DeltaNet's decays (the layer's name): `-exp(A_log)` of each head, then `dt_bias`, floats.
    Decays(String),
    /// Attention's first product (the layer's name): `q_proj`'s queries apart from their gates (the file has each
    /// head's 256 queries then its 256 gates), the gates, `k_proj`, `v_proj`.
    Attention(String),
    /// `proj_in` after `target_proj`, folded: the frame's 128 numbers to 2048.
    InValue,
    /// `proj_in`'s bias with `target_proj`'s folded in.
    InBias,
    /// `proj_in`'s other inputs: the silence, the mask and the mark.
    InRest,
    /// `flow_head` after `proj_out`, folded: 2048 to the velocity's 128.
    Out,
    /// Their biases, folded (floats).
    OutBias,
    /// A weight packed to 4 bits (`gemv::pack_int4`, rows of `k` numbers): its codes, then its scales. Its rows are
    /// these tensors' one after another, or (with `attention`, the layer's name) attention's first product's.
    Packed { tensors: Vec<String>, attention: Option<String>, k: u32 },
}

pub(crate) struct Build {
    pub(crate) p: Plan,
    pub(crate) derived: Vec<(usize, Derived)>,
}

impl Build {
    pub(crate) fn new() -> Build {
        Build { p: Plan::new(), derived: Vec::new() }
    }

    pub(crate) fn derived(&mut self, name: &str, bytes: u64, how: Derived) -> usize {
        let i = self.p.buffer(&format!("derived:{name}"), bytes, Kind::Input);
        if !self.derived.iter().any(|(b, _)| *b == i) {
            self.derived.push((i, how));
        }
        i
    }

    pub(crate) fn weight(&mut self, name: &str, bytes: u64) -> usize {
        self.p.buffer(name, bytes, Kind::Weight)
    }

    pub(crate) fn norm(&mut self, name: &str, width: u32) -> usize {
        self.derived(name, width as u64 * 4, Derived::Norm(name.to_string()))
    }
}

pub(crate) fn size(rows: u32, numbers: u32) -> u64 {
    rows as u64 * numbers as u64 * 2
}

pub(crate) fn flops(g: &Gemm) -> f64 {
    2.0 * g.m as f64 * g.n as f64 * g.k as f64 * if g.pair == 0 { 1.0 } else { 2.0 }
}

pub(crate) const TILE: Tiling = Tiling { scope: diffuse_spirv::Scope::Workgroup, threads: 128, rows: 128, cols: 128, depth: 64, tm: 1, tn: 1 };
pub(crate) const HALF_TILE: Tiling = Tiling { scope: diffuse_spirv::Scope::Workgroup, threads: 128, rows: 128, cols: 64, depth: 64, tm: 1, tn: 1 };

/// The calls of a tower's layers over `tokens` tokens (buffers of `rows` rows), from `from` to the stream buffer
/// returned. `prefix` names the weights (`...transformer.layers.N`); `first` is the first audio row (the
/// refiner's).
pub(crate) fn tower(b: &mut Build, t: Tower, prefix: &str, tokens: u32, rows: u32, from: usize, turns: usize, first: u32) -> usize {
    let (w, heads, dim) = (t.width, t.values, Tower::LINEAR_DIM);
    let (inner, qkv_width, proj_width) = (t.inner(), t.qkv(), t.proj());
    let stream = [b.p.buffer("stream.a", size(rows, w), Kind::Scratch), b.p.buffer("stream.b", size(rows, w), Kind::Scratch)];
    let middle = b.p.buffer("middle", size(rows, w), Kind::Scratch);
    let normed = b.p.buffer("normed", size(rows, w), Kind::Scratch);
    let gated = b.p.buffer("gated", size(rows, inner), Kind::Scratch);
    let hidden = b.p.buffer("hidden", size(rows, t.inter), Kind::Scratch);
    let refined = b.p.buffer("refined", size(rows, w), Kind::Scratch);
    let norm = RmsNorm { tokens, width: w, elem: BF, weights: Elem::F32, eps: 1e-6 };
    let mut from = from;
    for n in 0..t.layers {
        let layer = format!("{prefix}.layers.{n}");
        let to = if from == stream[0] { stream[1] } else { stream[0] };
        let refiner = t.refiner_from.is_some_and(|r| n >= r);
        let weights = b.norm(&format!("{layer}.input_layernorm.weight"), w);
        b.p.call(format!("{n}: norm"), norm.kernel(), norm.groups(), &[(from, 0), (weights, 0), (normed, 0)], 0.0);
        let start = if Tower::attention(n) {
            let qkv = b.p.buffer("qkv", size(rows, qkv_width), Kind::Scratch);
            // (The keys and values past the last token, which the attention reads and does not use, stay zeros.)
            b.p.zeros_from(qkv, 0);
            let attended = b.p.buffer("attended", size(rows, inner), Kind::Scratch);
            let weights = b.derived(&format!("{layer}.self_attn.qkv"), size(qkv_width, w), Derived::Attention(layer.clone()));
            let g = Gemm::new(tokens, qkv_width, w, BF, TILE);
            b.p.call(format!("{n}: queries, gates, keys, values"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (qkv, 0)], flops(&g));
            let scales =
                [b.norm(&format!("{layer}.self_attn.q_norm.weight"), Tower::DIM), b.norm(&format!("{layer}.self_attn.k_norm.weight"), Tower::DIM)];
            let rope = QkRope {
                tokens,
                heads: t.heads,
                dim: Tower::DIM,
                stride: qkv_width,
                q_at: 0,
                k_at: 2 * inner,
                elem: BF,
                scales: Elem::F32,
                eps: 1e-6,
                halves: true,
                side: Side::Queries,
                turned: Tower::TURNED,
                norm: true,
                position: false,
                codes: false,
            };
            let binds = [(qkv, 0), (scales[0], 0), (scales[1], 0), (turns, 0)];
            b.p.call(format!("{n}: queries, norm and RoPE"), rope.kernel(), rope.groups(), &binds, 0.0);
            let keys = QkRope { heads: t.kv_heads, side: Side::Keys, ..rope };
            b.p.call(format!("{n}: keys, norm and RoPE"), keys.kernel(), keys.groups(), &binds, 0.0);
            // (A head of 256 in two parts of 128; blocks of 64 queries, for workgroups enough at 900 tokens.)
            let parts = 2;
            let attention = Attention {
                heads: t.heads,
                tokens,
                dim: Tower::DIM / parts,
                elem: BF,
                scale: 1.0 / (Tower::DIM as f32).sqrt(),
                stride: qkv_width,
                q_at: 0,
                k_at: 2 * inner,
                v_at: 2 * inner + t.kv_heads * Tower::DIM,
                out_stride: inner,
                out_offset: 0,
                threads: 256,
                rows: 64,
                keys: 64,
                narrow: 32,
                bounded: false,
                shift: 0.0,
                reload: true,
                kv_group: t.heads / t.kv_heads,
                causal: !t.bidirectional,
                limit: false,
                parts,
                walk: 1,
                kv_tokens: 0,
                kv_stride: 0,
                int8: false,
            };
            let reach = if t.bidirectional { tokens as f64 } else { tokens as f64 / 2.0 };
            let attention_flops = 4.0 * tokens as f64 * reach * inner as f64;
            b.p.call(
                format!("{n}: attention"),
                attention.kernel(),
                attention.groups(),
                &[(qkv, 0), (qkv, 0), (qkv, 0), (attended, 0)],
                attention_flops,
            );
            let gate = SigmoidGate { tokens, width: inner, stride: qkv_width, gate_at: inner, elem: BF };
            b.p.call(format!("{n}: gate"), gate.kernel(), gate.groups(), &[(attended, 0), (qkv, 0), (gated, 0)], 0.0);
            let start = if refiner {
                let r = Refine { tokens, first, heads: t.heads, dim: Tower::DIM, q_stride: qkv_width, q_at: 0, keys: Tower::REFINER_ROWS, elem: BF };
                let binds = refiner_binds(b, &layer, w, qkv, from, refined);
                b.p.call(format!("{n}: refiner"), r.kernel(), r.groups(), &binds, 0.0);
                refined
            } else {
                from
            };
            let weights = b.weight(&format!("{layer}.self_attn.o_proj.weight"), size(w, inner));
            let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(tokens, w, inner, BF, TILE) };
            b.p.call(
                format!("{n}: attention's layer and sum"),
                g.kernel(),
                g.groups(),
                &[(gated, 0), (weights, 0), (middle, 0), (start, 0)],
                flops(&g),
            );
            start
        } else {
            let lin = format!("{layer}.linear_attn");
            let proj = b.p.buffer("proj", size(rows, proj_width), Kind::Scratch);
            let scan_in = b.p.buffer("scan.in", rows as u64 * heads as u64 * 3 * dim as u64 * 4, Kind::Scratch);
            let gates = b.p.buffer("scan.gates", rows as u64 * heads as u64 * 2 * 4, Kind::Scratch);
            let scan_out = b.p.buffer("scan.out", rows as u64 * inner as u64 * 4, Kind::Scratch);
            let parts = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"].map(|part| format!("{lin}.{part}.weight"));
            let weights = b.p.weights(&format!("{lin}.proj"), &parts, size(proj_width, w));
            let g = Gemm::new(tokens, proj_width, w, BF, TILE);
            b.p.call(format!("{n}: queries, keys, values, gates"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (proj, 0)], flops(&g));
            let reverse = t.reversed(n);
            // (f16 for the scan's input: it is read by every subgroup of a head, and the reference holds it in bf16.)
            let input = Elem::F16;
            let prep = DeltaPrep {
                tokens,
                heads,
                share: heads / Tower::LINEAR_HEADS,
                dim,
                stride: proj_width,
                b_at: t.b_at(),
                a_at: t.a_at(),
                elem: BF,
                reverse,
                raw: refiner,
                input,
                carry: Carry::None,
            };
            let taps = b.derived(
                &format!("{lin}.conv1d.weight"),
                (2 * Tower::LINEAR_HEADS * dim + inner) as u64 * 4 * 4,
                Derived::Taps(format!("{lin}.conv1d.weight")),
            );
            let decays = b.derived(&format!("{lin}.decays"), 2 * heads as u64 * 4, Derived::Decays(lin.clone()));
            let raw = b.p.buffer("raw", size(rows, inner), Kind::Scratch);
            let mut binds = vec![(proj, 0), (taps, 0), (decays, 0), (scan_in, 0), (gates, 0)];
            if refiner {
                binds.push((raw, 0));
            }
            b.p.call(format!("{n}: convolution, norms, gates"), prep.kernel(), prep.groups(), &binds, 0.0);
            let scan = DeltaScan { tokens, heads, dim, columns: 4, ahead: 4, reverse, input, carry: Carry::None };
            // (Each token: two passes over the state, of two operations a number.)
            let scan_flops = 4.0 * tokens as f64 * heads as f64 * dim as f64 * dim as f64;
            b.p.call(format!("{n}: the recurrence"), scan.kernel(), scan.groups(), &[(scan_in, 0), (gates, 0), (scan_out, 0)], scan_flops);
            // (Some files hold these weights in floats, some in bf16.)
            let norm_weights = b.derived(&format!("{lin}.norm.weight"), dim as u64 * 4, Derived::Taps(format!("{lin}.norm.weight")));
            let gn = GatedNorm { tokens, heads, dim, z_stride: proj_width, z_at: t.z_at(), elem: BF, weights: Elem::F32, eps: 1e-6 };
            b.p.call(format!("{n}: gated norm"), gn.kernel(), gn.groups(), &[(scan_out, 0), (proj, 0), (norm_weights, 0), (gated, 0)], 0.0);
            let start = if refiner {
                let r = Refine { tokens, first, heads, dim, q_stride: inner, q_at: 0, keys: Tower::REFINER_ROWS, elem: BF };
                let binds = refiner_binds(b, &layer, w, raw, from, refined);
                b.p.call(format!("{n}: refiner"), r.kernel(), r.groups(), &binds, 0.0);
                refined
            } else {
                from
            };
            let weights = b.weight(&format!("{lin}.out_proj.weight"), size(w, inner));
            let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(tokens, w, inner, BF, TILE) };
            b.p.call(
                format!("{n}: the DeltaNet's layer and sum"),
                g.kernel(),
                g.groups(),
                &[(gated, 0), (weights, 0), (middle, 0), (start, 0)],
                flops(&g),
            );
            start
        };
        let _ = start;
        let weights = b.norm(&format!("{layer}.post_attention_layernorm.weight"), w);
        b.p.call(format!("{n}: second norm"), norm.kernel(), norm.groups(), &[(middle, 0), (weights, 0), (normed, 0)], 0.0);
        let parts = ["gate_proj", "up_proj"].map(|part| format!("{layer}.mlp.{part}.weight"));
        let weights = b.p.weights(&format!("{layer}.mlp.gate_up"), &parts, size(2 * t.inter, w));
        let g = Gemm { pair: t.inter, ..Gemm::new(tokens, t.inter, w, BF, HALF_TILE) }.cached();
        b.p.call(format!("{n}: the MLP, gated"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (hidden, 0)], flops(&g));
        let weights = b.weight(&format!("{layer}.mlp.down_proj.weight"), size(w, t.inter));
        let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(tokens, w, t.inter, BF, TILE) };
        b.p.call(format!("{n}: second layer and sum"), g.kernel(), g.groups(), &[(hidden, 0), (weights, 0), (to, 0), (middle, 0)], flops(&g));
        from = to;
    }
    from
}

/// The refiner's buffers: the queries, the learnt keys and values, the scale, the stream, where it goes.
fn refiner_binds(b: &mut Build, layer: &str, w: u32, queries: usize, from: usize, to: usize) -> [(usize, u64); 6] {
    let rows = Tower::REFINER_ROWS;
    let keys = b.weight(&format!("{layer}.refiner_key"), size(rows, w));
    let values = b.weight(&format!("{layer}.refiner_value"), size(rows, w));
    let scale = b.weight(&format!("{layer}.refiner_scale"), 4);
    [(queries, 0), (keys, 0), (values, 0), (scale, 0), (from, 0), (to, 0)]
}

/// Which text encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoder {
    /// The caption with its metadata.
    Prompt,
    Lyric,
}

impl Encoder {
    /// Where its weights are in the file.
    pub fn prefix(self) -> &'static str {
        match self {
            Encoder::Prompt => "prompt_encoder",
            Encoder::Lyric => "lyrics_encoder",
        }
    }
    /// The most tokens it reads (more are cut, as the makers' tokenizer call cuts them).
    pub fn limit(self) -> usize {
        match self {
            Encoder::Prompt => 512,
            Encoder::Lyric => 2048,
        }
    }
}

/// Rows a text of `tokens` tokens is held in: whole blocks of 128.
pub fn text_rows(tokens: u32) -> u32 {
    tokens.next_multiple_of(128).max(128)
}

/// A tower that encodes a text of `rows` tokens (a multiple of 128): given `embeddings` (bf16) and `turns`
/// (`Tower::turns`), it writes `states`, its last norm (bf16). `layers` is what its layers' names begin with, `norm`
/// its last norm's weights.
pub(crate) fn text_encoder(t: Tower, layers: &str, norm: &str, rows: u32) -> Build {
    let mut b = Build::new();
    let embeddings = b.p.buffer("embeddings", size(rows, t.width), Kind::Input);
    let turns = b.p.buffer("turns", rows as u64 * Tower::TURNED as u64 * 4, Kind::Input);
    let last = tower(&mut b, t, layers, rows, rows, embeddings, turns, rows);
    let states = b.p.buffer("states", size(rows, t.width), Kind::Output);
    let weights = b.norm(norm, t.width);
    let norm = RmsNorm { tokens: rows, width: t.width, elem: BF, weights: Elem::F32, eps: 1e-6 };
    b.p.call("last norm", norm.kernel(), norm.groups(), &[(last, 0), (weights, 0), (states, 0)], 0.0);
    b
}

/// A text encoder over a text's tokens (held in `text_rows`; the rows past the text are zeros, and no token
/// before them sees them).
#[derive(Clone, Copy, Debug)]
pub struct AceText {
    pub encoder: Encoder,
    pub tokens: u32,
}

impl AceText {
    /// The plan. Given: `embeddings` (the tokens' rows of the encoder's table, bf16), `turns`
    /// (`Tower::turns`). The result is `states` (bf16, 1024 a token), the tower's last norm.
    pub fn plan(&self) -> Plan {
        self.build().p
    }

    fn build(&self) -> Build {
        let prefix = self.encoder.prefix();
        text_encoder(Tower::TEXT, &format!("{prefix}.transformer"), &format!("{prefix}.norm.weight"), text_rows(self.tokens))
    }

    /// The `embeddings` buffer for a text's ids, from the file's table.
    pub fn embeddings(&self, file: &WeightFile, ids: &[u32]) -> Result<Vec<u8>> {
        let mut bytes = rows_of(file, &format!("{}.embed_tokens.weight", self.encoder.prefix()), ids)?;
        bytes.resize(size(text_rows(self.tokens), Tower::TEXT.width) as usize, 0);
        Ok(bytes)
    }
}

/// The rows `ids` of a bf16 table of the file, one after another.
pub fn rows_of(file: &WeightFile, name: &str, ids: &[u32]) -> Result<Vec<u8>> {
    let tensor = file.get(name).with_context(|| format!("{}: no tensor named {name}", file.path().display()))?;
    ensure!(tensor.dtype == Dtype::BF16 && tensor.shape.len() == 2, "{name} is not a table of bf16");
    let row = tensor.shape[1] as usize * 2;
    let table = file.bytes(name)?;
    let mut bytes = Vec::with_capacity(ids.len() * row);
    for id in ids {
        ensure!((*id as u64) < tensor.shape[0], "{name} has no row {id}");
        bytes.extend_from_slice(&table[*id as usize * row..][..row]);
    }
    Ok(bytes)
}

/// The DiT over a window: the caption's `prompt` tokens, the lyrics' `lyric`, `frames` audio frames.
#[derive(Clone, Copy, Debug)]
pub struct AceDit {
    pub prompt: u32,
    pub lyric: u32,
    pub frames: u32,
}

impl AceDit {
    pub const WIDTH: u32 = 2048;
    pub const LATENT: u32 = 128;
    /// The music tokens' embedding, and its table's rows.
    pub const MUSIC: u32 = 512;
    /// The calls made once a window; the rest are a pass.
    pub const PREP: usize = 8;

    /// Rows before the time's token: the caption's, the lyrics', the vocal reference's one.
    pub fn prefix(&self) -> u32 {
        self.prompt + self.lyric + 1
    }
    /// The first audio row.
    pub fn first(&self) -> u32 {
        self.prefix() + 1
    }
    pub fn tokens(&self) -> u32 {
        self.first() + self.frames
    }

    /// The plan. Given once a window: `prompt` and `lyric` (the encoders' states, in `text_rows`), `turns`
    /// (`Tower::turns` of `tokens()`), `silence` (the frames' rows of the silence, bf16), `music` (the frames'
    /// music tokens' rows of their table), `tail` (a frame's 6144 numbers: 2048 the silence's product writes, then
    /// the mask's row and the frame's mark's). Given each pass: `time` (the time's token, 2048 numbers) and
    /// `value` (the frames' state, bf16). The result is `velocity` (floats, 128 a frame).
    pub fn plan(&self) -> Plan {
        self.build().p
    }

    fn build(&self) -> Build {
        let t = Tower::DIT;
        let (w, f, tokens) = (Self::WIDTH, self.frames, self.tokens());
        assert!(f >= 128, "a window of {f} frames: 128 at least");
        let rows = tokens.next_multiple_of(128);
        let mut b = Build::new();
        let texts = [(self.prompt, "prompt", "model.prompt_proj"), (self.lyric, "lyric", "model.lyric_proj")];
        let text_inputs: Vec<usize> =
            texts.iter().map(|(n, name, _)| b.p.buffer(name, size(text_rows(*n), Tower::TEXT.width), Kind::Input)).collect();
        let turns = b.p.buffer("turns", rows as u64 * Tower::TURNED as u64 * 4, Kind::Input);
        let time = b.p.buffer("time", size(1, w), Kind::Input);
        let silence = b.p.buffer("silence", size(f, Self::LATENT), Kind::Input);
        let music = b.p.buffer("music", size(f, Self::MUSIC), Kind::Input);
        let tail = b.p.buffer("tail", size(f, 3 * w), Kind::Input);
        let value = b.p.buffer("value", size(f, Self::LATENT), Kind::Input);
        let packed = b.p.buffer("packed", size(rows, w), Kind::Scratch);
        let music_h = b.p.buffer("music.h", size(f, w), Kind::Scratch);
        let fixed = b.p.buffer("static", size(f, w), Kind::Scratch);
        let row = |r: u32| size(r, w);

        // Once a window: the texts' rows and the vocal reference's, then what of the frames' rows does not change.
        let mut at = 0;
        for ((n, name, proj), input) in texts.iter().zip(&text_inputs) {
            let h = b.p.buffer(&format!("{name}.h"), size(text_rows(*n), w), Kind::Scratch);
            let weights = b.weight(&format!("{proj}.weight"), size(w, Tower::TEXT.width));
            let bias = b.weight(&format!("{proj}.bias"), size(1, w));
            let g = Gemm { bias: true, ..Gemm::new(text_rows(*n), w, Tower::TEXT.width, BF, TILE) };
            b.p.call(format!("the {name}'s rows"), g.kernel(), g.groups(), &[(*input, 0), (weights, 0), (h, 0), (bias, 0)], flops(&g));
            let copy = Copy { tokens: *n, width: w, elem: BF };
            b.p.call(format!("the {name}'s rows placed"), copy.kernel(), copy.groups(), &[(h, 0), (packed, row(at))], 0.0);
            at += n;
        }
        let null = b.weight("model.vocal_ref_encoder.null_token", size(1, w));
        let copy = Copy { tokens: 1, width: w, elem: BF };
        b.p.call("the vocal reference's row", copy.kernel(), copy.groups(), &[(null, 0), (packed, row(at))], 0.0);
        let (weights, bias) = (b.weight("model.src_proj.weight", size(w, Self::LATENT)), b.weight("model.src_proj.bias", size(1, w)));
        let g = Gemm { bias: true, out_stride: 3 * w, ..Gemm::new(f, w, Self::LATENT, BF, TILE) };
        b.p.call("the silence's rows", g.kernel(), g.groups(), &[(silence, 0), (weights, 0), (tail, 0), (bias, 0)], flops(&g));
        let weights = b.weight("model.embeddings.ace_music_token_proj.weight", size(w, Self::MUSIC));
        let g = Gemm::new(f, w, Self::MUSIC, BF, TILE);
        b.p.call("the music tokens' rows", g.kernel(), g.groups(), &[(music, 0), (weights, 0), (music_h, 0)], flops(&g));
        let weights = b.derived("in.rest", size(w, 3 * w), Derived::InRest);
        let bias = b.derived("in.bias", size(1, w), Derived::InBias);
        let g = Gemm { bias: true, plus: Some(Plus::Start), ..Gemm::new(f, w, 3 * w, BF, TILE) };
        b.p.call("the frames' fixed rows", g.kernel(), g.groups(), &[(tail, 0), (weights, 0), (fixed, 0), (music_h, 0), (bias, 0)], flops(&g));
        assert_eq!(b.p.calls.len(), Self::PREP, "the calls made once a window");

        // A pass: the time's row, the frames' rows, the tower, the velocity.
        b.p.call("the time's row", copy.kernel(), copy.groups(), &[(time, 0), (packed, row(self.prefix()))], 0.0);
        let weights = b.derived("in.value", size(w, Self::LATENT), Derived::InValue);
        let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(f, w, Self::LATENT, BF, TILE) };
        b.p.call("the frames' rows", g.kernel(), g.groups(), &[(value, 0), (weights, 0), (packed, row(self.first())), (fixed, 0)], flops(&g));
        let last = tower(&mut b, t, "model.transformer", tokens, rows, packed, turns, self.first());
        let normed = b.p.buffer("normed", size(rows, w), Kind::Scratch);
        let weights = b.norm("model.final_norm.weight", w);
        let norm = RmsNorm { tokens: f, width: w, elem: BF, weights: Elem::F32, eps: 1e-6 };
        b.p.call("last norm", norm.kernel(), norm.groups(), &[(last, row(self.first())), (weights, 0), (normed, 0)], 0.0);
        let velocity = b.p.buffer("velocity", f as u64 * Self::LATENT as u64 * 4, Kind::Output);
        let weights = b.derived("out", size(Self::LATENT, w), Derived::Out);
        let bias = b.derived("out.bias", Self::LATENT as u64 * 4, Derived::OutBias);
        let g = Gemm { bias: true, out: Elem::F32, ..Gemm::new(f, Self::LATENT, w, BF, TILE) };
        b.p.call("the velocity", g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (velocity, 0), (bias, 0)], flops(&g));
        b
    }
}

/// Fills a plan's derived weights (`AceText` or `AceDit`, the same file) from the model's files, `threads` folding the
/// products.
pub(crate) fn fill_derived(gpu: &Gpu, loaded: &Loaded, derived: &[(usize, Derived)], files: &[WeightFile], threads: usize) -> Result<()> {
    each_derived(&loaded.plan, derived, files, threads, &mut |name, bytes| gpu.fill(loaded, name, &bytes))
}

/// Each of a plan's derived weights made from the model's files and handed to `give` with its buffer's name.
pub(crate) fn each_derived(
    plan: &Plan,
    derived: &[(usize, Derived)],
    files: &[WeightFile],
    threads: usize,
    give: &mut dyn FnMut(&str, Vec<u8>) -> Result<()>,
) -> Result<()> {
    let holder = |name: &str| -> Result<&WeightFile> {
        files.iter().find(|f| f.get(name).is_some()).with_context(|| match files {
            [file] => format!("{}: no tensor named {name}", file.path().display()),
            _ => format!("none of the model's {} files has a tensor named {name}", files.len()),
        })
    };
    let numbers = |name: &str| -> Result<(Vec<f32>, Vec<u64>)> {
        let file = holder(name)?;
        let tensor = file.get(name).expect("this file holds it");
        let bytes = file.bytes(name)?;
        let v = match &tensor.dtype {
            Dtype::BF16 => bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect(),
            Dtype::F32 => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            other => anyhow::bail!("{name} is {}, not bf16 or f32", other.name()),
        };
        Ok((v, tensor.shape.clone()))
    };
    let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    // Attention's first product: `q_proj`'s queries apart from their gates, the gates, `k_proj`, `v_proj`.
    let attention = |layer: &str| -> Result<Vec<f32>> {
        let mut out = Vec::new();
        let (q, shape) = numbers(&format!("{layer}.self_attn.q_proj.weight"))?;
        let ins = shape[1] as usize;
        let d = Tower::DIM as usize;
        for half in 0..2 {
            for h in 0..shape[0] as usize / (2 * d) {
                out.extend_from_slice(&q[(h * 2 * d + half * d) * ins..][..d * ins]);
            }
        }
        out.extend(numbers(&format!("{layer}.self_attn.k_proj.weight"))?.0);
        out.extend(numbers(&format!("{layer}.self_attn.v_proj.weight"))?.0);
        Ok(out)
    };
    let halves = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| to_bf16(*x).to_le_bytes()).collect() };
    let w = AceDit::WIDTH as usize;
    for (buffer, how) in derived {
        let space = &plan.buffers[*buffer];
        let bytes = match how {
            Derived::Norm(name) => floats(&numbers(name)?.0.iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
            Derived::Taps(name) => floats(&numbers(name)?.0),
            Derived::Decays(lin) => {
                let (a, _) = numbers(&format!("{lin}.A_log"))?;
                let (dt, _) = numbers(&format!("{lin}.dt_bias"))?;
                floats(&a.iter().map(|v| -v.exp()).chain(dt).collect::<Vec<_>>())
            }
            Derived::Attention(layer) => halves(&attention(layer)?),
            Derived::Packed { tensors, attention: layer, k } => {
                // The rows straight from the file's bf16 numbers, in the product's order.
                let k = *k as usize;
                let rows_of = |name: &str| -> Result<Vec<&[u8]>> {
                    let file = holder(name)?;
                    let tensor = file.get(name).expect("this file holds it");
                    ensure!(matches!(tensor.dtype, Dtype::BF16), "{name} is {}, not bf16", tensor.dtype.name());
                    ensure!(tensor.shape.last() == Some(&(k as u64)), "{name} is not of rows of {k} numbers");
                    Ok(file.bytes(name)?.chunks(2 * k).collect())
                };
                let rows: Vec<&[u8]> = match layer {
                    Some(layer) => {
                        // `q_proj`'s queries apart from their gates, the gates, `k_proj`, `v_proj`.
                        let q = rows_of(&format!("{layer}.self_attn.q_proj.weight"))?;
                        let d = Tower::DIM as usize;
                        let mut rows = Vec::new();
                        for half in 0..2 {
                            for h in 0..q.len() / (2 * d) {
                                rows.extend_from_slice(&q[h * 2 * d + half * d..][..d]);
                            }
                        }
                        rows.extend(rows_of(&format!("{layer}.self_attn.k_proj.weight"))?);
                        rows.extend(rows_of(&format!("{layer}.self_attn.v_proj.weight"))?);
                        rows
                    }
                    None => {
                        let mut rows = Vec::new();
                        for t in tensors {
                            rows.extend(rows_of(t)?);
                        }
                        rows
                    }
                };
                let (codes, scales) = diffuse_spirv::gemv::pack_int4_bf16(&rows, k, threads);
                let mut bytes = codes;
                bytes.extend(scales.iter().flat_map(|v| v.to_le_bytes()));
                bytes
            }
            Derived::InRest | Derived::InValue | Derived::InBias => {
                let (proj, _) = numbers("model.proj_in.weight")?;
                let ins = 4 * w;
                match how {
                    Derived::InRest => halves(&(0..w).flat_map(|o| proj[o * ins + w..(o + 1) * ins].iter().copied()).collect::<Vec<_>>()),
                    Derived::InValue => {
                        let (target, _) = numbers("model.target_proj.weight")?;
                        let latent = AceDit::LATENT as usize;
                        // `proj_in`'s first 2048 inputs after `target_proj`: output o, input i.
                        halves(&fold(w, latent, threads, |o, i| (0..w).map(|j| proj[o * ins + j] as f64 * target[j * latent + i] as f64).sum()))
                    }
                    _ => {
                        let (bias, _) = numbers("model.proj_in.bias")?;
                        let (target_bias, _) = numbers("model.target_proj.bias")?;
                        halves(&fold(w, 1, threads, |o, _| {
                            bias[o] as f64 + (0..w).map(|j| proj[o * ins + j] as f64 * target_bias[j] as f64).sum::<f64>()
                        }))
                    }
                }
            }
            Derived::Out | Derived::OutBias => {
                let (head, _) = numbers("model.flow_head.weight")?;
                let (out, _) = numbers("model.proj_out.weight")?;
                let latent = AceDit::LATENT as usize;
                if matches!(how, Derived::Out) {
                    // `proj_out` (a transposed 1 x 1 convolution: `[in][out]`) then `flow_head`: output o, input i.
                    halves(&fold(latent, w, threads, |o, i| (0..w).map(|j| head[o * w + j] as f64 * out[i * w + j] as f64).sum()))
                } else {
                    let (out_bias, _) = numbers("model.proj_out.bias")?;
                    let (head_bias, _) = numbers("model.flow_head.bias")?;
                    floats(&fold(latent, 1, threads, |o, _| {
                        head_bias[o] as f64 + (0..w).map(|j| head[o * w + j] as f64 * out_bias[j] as f64).sum::<f64>()
                    }))
                }
            }
        };
        ensure!(bytes.len() as u64 == space.bytes, "{} made {} bytes, the plan holds {}", space.name, bytes.len(), space.bytes);
        give(&space.name, bytes)?;
    }
    Ok(())
}

/// A `rows` x `cols` matrix of floats, each number from `f(row, column)` in doubles, the rows shared by `threads`.
fn fold(rows: usize, cols: usize, threads: usize, f: impl Fn(usize, usize) -> f64 + Sync) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    let per = rows.div_ceil(threads.max(1));
    std::thread::scope(|s| {
        for (part, chunk) in out.chunks_mut(per * cols).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (k, v) in chunk.iter_mut().enumerate() {
                    let (r, c) = (part * per + k / cols, k % cols);
                    *v = f(r, c) as f32;
                }
            });
        }
    });
    out
}

/// A plan on the card with its weights: the file's (read straight to the card) and the derived ones.
pub(crate) fn load(gpu: &Gpu, plan: Plan, derived: &[(usize, Derived)], file: &WeightFile, threads: usize) -> Result<Loaded> {
    let loaded = gpu.load(plan)?;
    let filled =
        crate::load::weights(gpu, &loaded, file, threads).and_then(|_| fill_derived(gpu, &loaded, derived, std::slice::from_ref(file), threads));
    if let Err(e) = filled {
        gpu.unload(loaded);
        return Err(e);
    }
    Ok(loaded)
}

impl AceText {
    /// The encoder on the card.
    pub fn load(&self, gpu: &Gpu, file: &WeightFile, threads: usize) -> Result<Loaded> {
        let b = self.build();
        load(gpu, b.p, &b.derived, file, threads)
    }
}

impl AceDit {
    /// The DiT on the card.
    pub fn load(&self, gpu: &Gpu, file: &WeightFile, threads: usize) -> Result<Loaded> {
        let b = self.build();
        load(gpu, b.p, &b.derived, file, threads)
    }

    /// The time's token for a time `t` (0 to 1): `t_embed`'s sinusoids of 256 frequencies, then its two layers
    /// (SiLU between), in floats on the CPU from the file's weights. bf16 bytes.
    pub fn time(file: &WeightFile, t: f32) -> Result<Vec<u8>> {
        let read =
            |name: &str| -> Result<Vec<f32>> { Ok(file.bytes(name)?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()) };
        let half = 128;
        let mut x: Vec<f64> = Vec::with_capacity(2 * half);
        let args: Vec<f64> = (0..half).map(|i| t as f64 * (-(10000f64.ln()) * i as f64 / half as f64).exp()).collect();
        x.extend(args.iter().map(|a| a.cos()));
        x.extend(args.iter().map(|a| a.sin()));
        let layer = |x: &[f64], weight: &[f32], bias: &[f32]| -> Vec<f64> {
            let ins = x.len();
            (0..bias.len()).map(|o| bias[o] as f64 + (0..ins).map(|i| weight[o * ins + i] as f64 * x[i]).sum::<f64>()).collect()
        };
        let h = layer(&x, &read("model.t_embed.mlp.0.weight")?, &read("model.t_embed.mlp.0.bias")?);
        let h: Vec<f64> = h.iter().map(|v| v / (1.0 + (-v).exp())).collect();
        let out = layer(&h, &read("model.t_embed.mlp.2.weight")?, &read("model.t_embed.mlp.2.bias")?);
        Ok(out.iter().flat_map(|v| to_bf16(*v as f32).to_le_bytes()).collect())
    }

    /// The `tail` buffer: for each frame, 2048 zeros (the silence's product's place), the mask's row for a frame
    /// that is generated, the frame's mark (every fifth frame `frame / 5 + 1`, the others 0) of the time table.
    pub fn tail(&self, file: &WeightFile, first_frame: u32) -> Result<Vec<u8>> {
        let w = Self::WIDTH as usize;
        let mask = rows_of(file, "model.embeddings.mask_embed.weight", &[1])?;
        let table = file.get("model.embeddings.time_embed.weight").context("no time_embed")?;
        let last = table.shape[0] as u32 - 1;
        let marks: Vec<u32> = (first_frame..first_frame + self.frames).map(|p| if p % 5 == 0 { (p / 5 + 1).min(last) } else { 0 }).collect();
        let marks = rows_of(file, "model.embeddings.time_embed.weight", &marks)?;
        let mut out = Vec::with_capacity(self.frames as usize * 3 * w * 2);
        for f in 0..self.frames as usize {
            out.extend(std::iter::repeat_n(0u8, w * 2));
            out.extend_from_slice(&mask);
            out.extend_from_slice(&marks[f * w * 2..][..w * 2]);
        }
        Ok(out)
    }

    /// The `silence` buffer: the frames' rows of the silence the training began from, bf16.
    pub fn silence(&self, file: &WeightFile) -> Result<Vec<u8>> {
        let tensor = file.get("silence_latents").context("no silence_latents")?;
        ensure!(tensor.dtype == Dtype::F32, "silence_latents is not f32");
        let rows = tensor.shape[1] as usize;
        let numbers = file.bytes("silence_latents")?;
        let latent = Self::LATENT as usize;
        Ok((0..self.frames as usize)
            .flat_map(|f| {
                numbers[(f % rows) * latent * 4..][..latent * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| to_bf16(f32::from_le_bytes(*b)))
                    .collect::<Vec<_>>()
            })
            .flat_map(|v| v.to_le_bytes())
            .collect())
    }
}

/// The times of the makers' default sampler (`flow_sample`'s "midpoint", shift 1): `steps` intervals from t = 1
/// to t = 0 as `torch.linspace(1, 0, steps + 1)` gives them in floats.
pub fn midpoint_times(steps: u32) -> Vec<f32> {
    let n = steps + 1;
    let step = -1.0f32 / steps as f32;
    // (PyTorch's linspace counts the first half from the start and the second from the end.)
    (0..n).map(|i| if i < n / 2 { 1.0 + i as f32 * step } else { 0.0 - (n - 1 - i) as f32 * step }).collect()
}

/// The times at which the sampler's passes run, in order: each interval's start, then its middle.
pub fn midpoint_passes(steps: u32) -> Vec<f32> {
    midpoint_times(steps).windows(2).flat_map(|t| [t[0], ((t[0] as f64 + t[1] as f64) / 2.0) as f32]).collect()
}

/// A window sampled as the makers' `generate` samples a first window (none of its frames given): the midpoint
/// sampler, `steps` intervals of two passes, from `noise` (frames x 128 floats) at t = 1 to the frames' latents at
/// t = 0. The state is a pair (the latents and the noise as estimated so far, floats on the CPU), the pass's input
/// `(1 - t) x0 + t eps` in bf16. `loaded` has run its window's calls (`AceDit::PREP`); `times` are the time's
/// tokens of `midpoint_passes(steps)` in order (`AceDit::time`).
pub fn sample(gpu: &Gpu, loaded: &Loaded, noise: &[f32], steps: u32, times: &[Vec<u8>]) -> Result<Vec<f32>> {
    sample_held(gpu, loaded, noise, steps, times, &[])
}

/// The same for a window that continues another: its first rows held to `held` (the latents the window before
/// made there, frames x 128): each pass reads them at its time, `(1 - t) held + t noise`, whatever the sampler's
/// state holds (the makers' `generate` with a reference).
pub fn sample_held(gpu: &Gpu, loaded: &Loaded, noise: &[f32], steps: u32, times: &[Vec<u8>], held: &[f32]) -> Result<Vec<f32>> {
    let pass = AceDit::PREP..loaded.plan.calls.len();
    let predict = |x0: &[f32], eps: &[f32], t: f32, k: usize| -> Result<Vec<f32>> {
        let value: Vec<u8> = x0
            .iter()
            .zip(eps)
            .enumerate()
            .flat_map(|(i, (a, b))| {
                let v = if i < held.len() { (1.0 - t) * held[i] + t * noise[i] } else { (1.0 - t) * a + t * b };
                to_bf16(v).to_le_bytes()
            })
            .collect();
        gpu.fill(loaded, "value", &value)?;
        gpu.fill(loaded, "time", &times[k])?;
        gpu.run_plan(loaded, pass.clone(), 1)?;
        Ok(gpu.read(loaded, "velocity")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    };
    ensure!(times.len() == 2 * steps as usize, "a time's token for each of the {} passes", 2 * steps);
    let grid = midpoint_times(steps);
    let (mut x0, mut eps) = (vec![0f32; noise.len()], noise.to_vec());
    for (i, t) in grid.windows(2).enumerate() {
        let (start, end) = (t[0], t[1]);
        let state: Vec<f32> = x0.iter().zip(&eps).map(|(a, b)| (1.0 - start) * a + start * b).collect();
        let first = predict(&x0, &eps, start, 2 * i)?;
        let half_x0: Vec<f32> = state.iter().zip(&first).map(|(s, v)| s - start * v).collect();
        let half_eps: Vec<f32> = state.iter().zip(&first).map(|(s, v)| s + (1.0 - start) * v).collect();
        let middle = predict(&half_x0, &half_eps, ((start as f64 + end as f64) / 2.0) as f32, 2 * i + 1)?;
        for ((x, e), (s, v)) in x0.iter_mut().zip(eps.iter_mut()).zip(state.iter().zip(&middle)) {
            *x = s - start * v;
            *e = s + (1.0 - start) * v;
        }
    }
    Ok(x0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dit_and_its_encoders_are_laid_out() {
        let dit = AceDit { prompt: 75, lyric: 53, frames: 768 };
        assert_eq!((dit.prefix(), dit.first(), dit.tokens()), (129, 130, 898));
        let plan = dit.plan();
        // Once a window 8 calls; a pass 2, then 18 DeltaNet layers of 9 (6 with the refiner, 10), 6 attention
        // layers of 10 (2 with the refiner, 11), and the last norm and product.
        assert_eq!(plan.calls.len(), 8 + 2 + 18 * 9 + 4 + 6 * 10 + 2 + 2);
        let weights = plan.bytes(Kind::Weight) + plan.buffers.iter().filter(|b| b.name.starts_with("derived:")).map(|b| b.bytes).sum::<u64>();
        assert!((2_750_000_000..2_820_000_000).contains(&weights), "{weights}");
        let text = AceText { encoder: Encoder::Lyric, tokens: 53 }.plan();
        assert_eq!(text.calls.len(), 18 * 9 + 6 * 10 + 1);
        assert_eq!(Tower::turns(2)[64..66], [1f32.cos(), 1f32.sin()]);
        assert!((0..24).filter(|&n| Tower::DIT.reversed(n)).eq([1, 5, 9, 13, 17, 21]));
        let times = midpoint_times(16);
        assert_eq!((times.len(), times[0], times[8], times[16]), (17, 1.0, 0.5, 0.0));
        assert_eq!(midpoint_passes(16)[..3], [1.0, 0.96875, 0.9375]);
    }
}

/// The makers' starting noise for `frames` rows of 128 (`seeded_noise` in their `dit_noise.py`, which matches MLX's
/// `random.normal`): Threefry2x32 with 20 rounds over a counter split in two halves, the 32 bits read as a float
/// in [-1, 1) and taken through the inverse error function. The same seed gives the same song as their code.
pub fn seeded_noise(frames: u32, seed: u64) -> Vec<f32> {
    let half = frames as usize * 128 / 2;
    let (hi, lo) = ((seed >> 32) as u32, seed as u32);
    let keys = [hi, lo, hi ^ lo ^ 0x1BD1_1BDA];
    const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let mut bits = vec![0u32; 2 * half];
    for i in 0..half {
        let (mut left, mut right) = ((i as u32).wrapping_add(hi), ((half + i) as u32).wrapping_add(lo));
        for block in 0..5usize {
            for shift in ROTATIONS[block % 2] {
                left = left.wrapping_add(right);
                right = left ^ right.rotate_left(shift);
            }
            left = left.wrapping_add(keys[(block + 1) % 3]);
            right = right.wrapping_add(keys[(block + 2) % 3].wrapping_add(block as u32 + 1));
        }
        bits[i] = left;
        bits[half + i] = right;
    }
    // The float steps as numpy takes them, in single precision; the inverse error function in double.
    let upper = f32::from_bits(1.0f32.to_bits() - 1);
    let root2 = std::f64::consts::SQRT_2 as f32;
    bits.iter()
        .map(|&b| {
            let u = ((b as f32) * 2f32.powi(-32)).min(upper);
            let u = u * 2.0 - upper;
            (erfinv(u as f64) as f32) * root2
        })
        .collect()
}

/// The error function's complement, `1 - erf(x)` for `x >= 0`, to about 1e-15: its series below 3, its continued
/// fraction beyond.
fn erfc(x: f64) -> f64 {
    let two_by_root_pi = std::f64::consts::FRAC_2_SQRT_PI;
    if x < 3.0 {
        let (mut term, mut sum, x2) = (x, x, x * x);
        for n in 1..200 {
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        1.0 - two_by_root_pi * sum
    } else {
        // erfc(x) = exp(-x²)/√π · 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...)))), by Lentz's method.
        let tiny = 1e-300;
        let mut f = x;
        let (mut c, mut d) = (x, 0.0);
        for n in 1..300 {
            let a = n as f64 / 2.0;
            d = x + a * d;
            d = if d == 0.0 { tiny } else { 1.0 / d };
            c = x + a / c;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (-x * x).exp() / std::f64::consts::PI.sqrt() / f
    }
}

/// The inverse of the error function on (-1, 1): Giles' approximation, then Newton's steps on `erfc`.
fn erfinv(y: f64) -> f64 {
    let (sign, y) = (y.signum(), y.abs());
    if y == 0.0 {
        return 0.0;
    }
    let w = -((1.0 - y) * (1.0 + y)).ln();
    let mut x = if w < 5.0 {
        let w = w - 2.5;
        let mut p = 2.810_226_36e-08;
        for c in [
            3.432_739_39e-07,
            -3.523_387_7e-06,
            -4.391_506_54e-06,
            0.000_218_580_87,
            -0.001_253_725_03,
            -0.004_177_681_64,
            0.246_640_727,
            1.501_409_41,
        ] {
            p = c + p * w;
        }
        p * y
    } else {
        let w = w.sqrt() - 3.0;
        let mut p = -0.000_200_214_257;
        for c in
            [0.000_100_950_558, 0.001_349_343_22, -0.003_673_428_44, 0.005_739_507_73, -0.007_622_461_3, 0.009_438_870_47, 1.001_674_06, 2.832_976_82]
        {
            p = c + p * w;
        }
        p * y
    };
    for _ in 0..3 {
        // erf(x) - y, as (1 - y) - erfc(x) so that it keeps its digits near 1.
        let off = (1.0 - y) - erfc(x);
        x -= off / (std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp());
    }
    sign * x
}

/// What a song is asked to be, as the DiT is told it (`Condition` in the makers' `lm/conditions.py`).
#[derive(Clone, Debug, Default)]
pub struct Condition {
    pub caption: String,
    pub lyrics: String,
    pub seconds: f32,
    pub bpm: Option<String>,
    pub time_signature: Option<String>,
    pub key: Option<String>,
    /// The lyrics' language as a code ("en"). When the plan names none the makers guess it from the lyrics with
    /// a language identifier (py3langid); here it is guessed from their script (`script_language`).
    pub language: Option<String>,
}

/// The language of words told by their script, among the languages the DiT was trained on: the script most of
/// their letters (outside [section] tags) are in (Japanese where any kana is, Ukrainian for Cyrillic with its own letters); English for the
/// Latin script, whose languages a script does not tell apart.
pub fn script_language(words: &str) -> &'static str {
    let mut counts = [0usize; 10];
    let mut kana = false;
    let mut ukrainian = false;
    let mut tag = false;
    for c in words.chars() {
        // A [section] tag is not the lyrics' words.
        match c {
            '[' => tag = true,
            ']' => tag = false,
            _ => {}
        }
        if tag {
            continue;
        }
        let k = c as u32;
        let script = match k {
            0x1100..=0x11FF | 0x3130..=0x318F | 0xAC00..=0xD7AF => 1,
            0x3040..=0x30FF => {
                kana = true;
                2
            }
            0x4E00..=0x9FFF | 0x3400..=0x4DBF => 3,
            0x0E00..=0x0E7F => 4,
            0x0900..=0x097F => 5,
            0x0600..=0x06FF => 6,
            0x0590..=0x05FF => 7,
            0x0370..=0x03FF => 8,
            0x0400..=0x04FF => {
                ukrainian |= "іїєґІЇЄҐ".contains(c);
                9
            }
            _ if c.is_alphabetic() => 0,
            _ => continue,
        };
        counts[script] += 1;
    }
    let most = (0..counts.len()).max_by_key(|i| (counts[*i], usize::MAX - i)).unwrap_or(0);
    match most {
        _ if counts[most] == 0 => "en",
        1 => "ko",
        2 | 3 if kana => "ja",
        3 => "zh",
        4 => "th",
        5 => "hi",
        6 => "ar",
        7 => "he",
        8 => "el",
        9 if ukrainian => "uk",
        9 => "ru",
        _ => "en",
    }
}

/// A metadata field as the makers write it: "N/A" for none.
fn meta(value: &Option<String>) -> String {
    match value.as_deref().map(str::trim) {
        None | Some("" | "-1" | "None" | "none" | "null" | "N/A") => "N/A".into(),
        Some(text) => text.into(),
    }
}

impl Condition {
    /// The prompt's and the lyrics' texts (`format_condition`).
    pub fn texts(&self) -> (String, String) {
        let mut signature = meta(&self.time_signature);
        if signature != "N/A" {
            signature = signature.replace("time signature", "").trim().to_string();
            if signature.is_empty() {
                signature = "N/A".into();
            }
        }
        let metas = format!(
            "- bpm: {}\n- timesignature: {signature}\n- keyscale: {}\n- duration: {} seconds\n",
            meta(&self.bpm),
            meta(&self.key),
            self.seconds.ceil() as u32
        );
        let prompt = format!(
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{}\n\n# Metas\n{metas}<|endoftext|>\n",
            self.caption
        );
        // Lyrics with no words outside their [section] tags are an instrumental, "zxx".
        let mut words = String::new();
        let mut inside = false;
        for c in self.lyrics.chars() {
            match c {
                '[' => inside = true,
                ']' if inside => inside = false,
                _ if !inside => words.push(c),
                _ => {}
            }
        }
        let planned = self.language.as_deref().map(|l| l.split(',').next().unwrap_or("").trim()).unwrap_or("");
        let language = if words.trim().is_empty() {
            "zxx"
        } else if !planned.is_empty() && !["unknown", "und", "zxx", "None", "none", "null", "N/A"].contains(&planned) {
            planned
        } else {
            script_language(&words)
        };
        let lyric = format!("# Languages\n{language}\n\n# Lyric\n{}<|endoftext|>\n", self.lyrics);
        (prompt, lyric)
    }
}
