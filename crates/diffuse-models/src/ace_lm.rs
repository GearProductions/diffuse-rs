//! ACE Music V1 Flash's language model (ACE-Music/ACE-Music-V1-Flash, `lm/`; the makers' code is
//! `acemusic/backend/pytorch/lm_transformers.py` over transformers' Qwen3.5, and `acemusic/lm/` for its stages).
//!
//! Qwen3.5 2B as a looped model: of its 24 layers (three in four a Gated DeltaNet, the fourth attention, each then a
//! gated MLP; 2048 wide), layers 8 to 15 are visited twice ("Flash loop", depth 2), 32 visits a token. Before each
//! visit of the repeated layers a learnt boundary (`decode::Inject`) restarts the stream: the first visit from a
//! table's row at the token's place plus a learnt projection of the stream (the "write"), the second from the stream
//! the first left plus the same write. Each visit keeps its own memory: the DeltaNets' convolution and state, the
//! attention's keys and values. The output head is the token table itself (tied). Its vocabulary: text, then 33
//! control tokens (`<|endoftext|>` first), then 32768 music tokens, one a frame of the DiT (25 a second).
//!
//! A stage (the plan, or the music tokens) is one prompt and the tokens written after it. The plan of a stage
//! (`AceLm`) holds two passes over the same weights and memories: the prompt's, all its tokens at once as products
//! of matrices, which leaves the memories and the first token's logits; then a step, one token through the 32
//! visits as products of a weight and one row (`gemv`), which reads the token and its place from a small buffer
//! and leaves the next logits. The CPU samples each token between steps.
//!
//! "ACE Music" (https://acemusic.ai): the weights are under the ACE Music v1 Flash Community License Agreement.

use crate::ace_dit::{Build, Derived, HALF_TILE, TILE, Tower, flops, size};
use crate::flux2::{from_bf16, to_bf16};
use anyhow::{Context, Result, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::decode::{AttendMerge, AttendOne, Embed, Inject, Place};
use diffuse_spirv::delta::{Carry, DeltaPrep, DeltaScan};
use diffuse_spirv::gemm::{Gemm, Plus};
use diffuse_spirv::gemv::{Gemv, Unpack4};
use diffuse_spirv::plan::{Kind, Plan, Space};
use diffuse_spirv::rows::{GatedNorm, QkRope, RmsNorm, Side, SigmoidGate};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::WeightFile;

const BF: Elem = Elem::Bf16;
const PREFIX: &str = "model.language_model";

/// The tokens of the vocabulary that matter to the stages.
pub mod ids {
    /// The first id past the text: `<|endoftext|>`, also the end of a sequence.
    pub const END_OF_TEXT: u32 = 248044;
    pub const IM_START: u32 = 248045;
    pub const IM_END: u32 = 248046;
    pub const THINK: u32 = 248068;
    pub const THINK_END: u32 = 248069;
    /// `<|00000|>` to `<|32767|>`: a music token's code is its id less `MUSIC`.
    pub const MUSIC: u32 = 248077;
    pub const MUSIC_CODES: u32 = 32768;
    pub const VOCAB: u32 = 280845;
}

/// The model's sizes.
pub const WIDTH: u32 = 2048;
pub const INTER: u32 = 6144;
pub const LAYERS: u32 = 24;
/// The places a sequence may reach (the makers' context, and the loop table's rows).
pub const CONTEXT: u32 = 24576;
/// The loop's repeated layers, and how many times they are visited.
pub const CORE: std::ops::Range<u32> = 8..16;
pub const DEPTH: u32 = 2;
/// Keys a workgroup of the one-token attention reads.
const CHUNK: u32 = 64;

/// The physical layer of each visit: 0 to 7, 8 to 15 `DEPTH` times, 16 to 23.
pub fn visits() -> Vec<u32> {
    let mut v: Vec<u32> = (0..CORE.start).collect();
    for _ in 0..DEPTH {
        v.extend(CORE);
    }
    v.extend(CORE.end..LAYERS);
    v
}

/// The rows the output head scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    /// The vocabulary before the music tokens (the plan's stage, which may not write them).
    Text,
    /// From `<|endoftext|>` on: the control tokens and the music tokens (the music stage, which may write only those).
    Music,
}

impl Head {
    pub fn first(self) -> u32 {
        match self {
            Head::Text => 0,
            Head::Music => ids::END_OF_TEXT,
        }
    }
    pub fn rows(self) -> u32 {
        match self {
            Head::Text => ids::MUSIC,
            Head::Music => ids::VOCAB - self.first(),
        }
    }
}

/// One stage on the card: a prompt of `prompt` tokens and up to `limit` tokens after it.
#[derive(Clone, Copy, Debug)]
pub struct AceLm {
    pub prompt: u32,
    pub limit: u32,
    pub head: Head,
    /// The layers' products' weights: 16 (bf16, as the file has them) or 4 (packed as ACE Music's runtime packs
    /// them by default, `gemv::pack_int4`; the head and the loop's projection stay bf16).
    pub bits: u32,
}

/// A product's weight: bf16, or packed to 4 bits (its scales after its codes, from this byte).
#[derive(Clone, Copy)]
struct Lin {
    buffer: usize,
    scales_at: Option<u64>,
}

/// The scratch a prompt's 4-bit weight is unpacked into: the largest, the MLP's two halves.
const UNPACKED: u64 = 2 * INTER as u64 * WIDTH as u64 * 2;

/// A product's weight of `rows` rows of `k` numbers: these tensors one after another (named `name` together),
/// or attention's first product (`attention`, the layer's name).
fn linear(b: &mut Build, bits: u32, name: &str, tensors: &[String], attention: Option<&str>, rows: u32, k: u32) -> Lin {
    // (A single tensor goes by its own name.)
    let name = if name.is_empty() { tensors[0].as_str() } else { name };
    if bits == 4 {
        let codes = rows as u64 * k as u64 / 2;
        let bytes = codes + rows as u64 * k as u64 / 64 * 4;
        let how = Derived::Packed { tensors: tensors.to_vec(), attention: attention.map(str::to_string), k };
        Lin { buffer: b.derived(&format!("{name}.q4"), bytes, how), scales_at: Some(codes) }
    } else {
        let buffer = match attention {
            Some(layer) => b.derived(name, size(rows, k), Derived::Attention(layer.to_string())),
            None if tensors.len() == 1 => b.weight(&tensors[0], size(rows, k)),
            None => b.p.weights(name, tensors, size(rows, k)),
        };
        Lin { buffer, scales_at: None }
    }
}

/// Which pass a layer's calls are for.
#[derive(Clone, Copy)]
enum Pass {
    /// The prompt's `tokens`, in buffers of `rows` rows.
    Prompt {
        tokens: u32,
        rows: u32,
    },
    Step,
}

impl AceLm {
    /// The prompt's buffers' rows.
    pub fn rows(&self) -> u32 {
        self.prompt.next_multiple_of(128).max(128)
    }

    /// The places the stage's buffers cover: every row of the prompt's buffers, and every token written.
    pub fn places(&self) -> u32 {
        self.rows().max(self.prompt + self.limit)
    }

    /// The plan, and the number of its calls that are the prompt's pass (the rest are a step). Given: `ids` (the
    /// prompt's, unsigned integers, `rows()` of them), `step` (a token's id and its place), `turns`
    /// (`Tower::turns(places())`), `loop.table` (`loop_table(places())`), and the loop's weights (`fill_loop`). The
    /// result is `logits` (floats: `head`'s rows), after the prompt the first token's, after a step the next one's.
    pub fn plan(&self) -> (Plan, usize) {
        let (plan, _, prompt_calls) = self.build();
        (plan, prompt_calls)
    }

    fn build(&self) -> (Plan, Vec<(usize, Derived)>, usize) {
        ensure_fits(self);
        assert!(self.bits == 16 || self.bits == 4, "the layers' weights are of 16 or 4 bits, not {}", self.bits);
        let (rows, places) = (self.rows(), self.places());
        let mut b = Build::new();
        let ids = b.p.buffer("ids", rows as u64 * 4, Kind::Input);
        let step = b.p.buffer("step", 8, Kind::Input);
        let turns = b.p.buffer("turns", places as u64 * Tower::TURNED as u64 * 4, Kind::Input);
        let table = b.p.buffer("loop.table", size(places, WIDTH), Kind::Input);
        let projection = b.p.buffer("loop.projection", size(WIDTH, WIDTH), Kind::Input);
        let consts = b.p.buffer("loop.consts", 2 * WIDTH as u64 * 4, Kind::Input);
        let embed = b.weight(&format!("{PREFIX}.embed_tokens.weight"), size(ids::VOCAB, WIDTH));
        let logits = b.p.buffer("logits", self.head.rows() as u64 * 4, Kind::Output);
        let final_norm = b.norm(&format!("{PREFIX}.norm.weight"), WIDTH);
        let head = Gemv { w_at: self.head.first() * WIDTH, ..Gemv::new(self.head.rows(), WIDTH, Elem::F32) };
        let loop_ = Loop { table, projection, consts, step };

        // The prompt.
        let stream = [b.p.buffer("stream.a", size(rows, WIDTH), Kind::Scratch), b.p.buffer("stream.b", size(rows, WIDTH), Kind::Scratch)];
        let e = Embed { tokens: rows, width: WIDTH, elem: BF, step: false };
        b.p.call("the prompt's rows", e.kernel(), e.groups(), &[(embed, 0), (ids, 0), (stream[0], 0)], 0.0);
        let pass = Pass::Prompt { tokens: self.prompt, rows };
        let mut from = stream[0];
        for (visit, physical) in visits().into_iter().enumerate() {
            let to = if from == stream[0] { stream[1] } else { stream[0] };
            boundary(&mut b, pass, visit as u32, from, &loop_);
            layer(&mut b, pass, visit as u32, physical, from, to, turns, step, places, self.bits);
            from = to;
        }
        let x1 = b.p.buffer("x1", size(1, WIDTH), Kind::Scratch);
        let norm = RmsNorm { tokens: 1, width: WIDTH, elem: BF, weights: Elem::F32, eps: 1e-6 };
        b.p.call("last norm", norm.kernel(), norm.groups(), &[(from, size(self.prompt - 1, WIDTH)), (final_norm, 0), (x1, 0)], 0.0);
        b.p.call("the head", head.kernel(), head.groups(), &[(embed, 0), (x1, 0), (logits, 0)], 2.0 * head.bytes() / 2.0);
        let prompt_calls = b.p.calls.len();

        // A step.
        let h = b.p.buffer("h", size(1, WIDTH), Kind::Scratch);
        let e = Embed { tokens: 1, width: WIDTH, elem: BF, step: true };
        b.p.call("the token's row", e.kernel(), e.groups(), &[(embed, 0), (step, 0), (h, 0)], 0.0);
        for (visit, physical) in visits().into_iter().enumerate() {
            boundary(&mut b, Pass::Step, visit as u32, h, &loop_);
            layer(&mut b, Pass::Step, visit as u32, physical, h, h, turns, step, places, self.bits);
        }
        b.p.call("last norm", norm.kernel(), norm.groups(), &[(h, 0), (final_norm, 0), (x1, 0)], 0.0);
        b.p.call("the head", head.kernel(), head.groups(), &[(embed, 0), (x1, 0), (logits, 0)], 2.0 * head.bytes() / 2.0);
        (b.p, b.derived, prompt_calls)
    }
}

fn ensure_fits(lm: &AceLm) {
    assert!(lm.prompt >= 1 && lm.places() <= CONTEXT, "a stage of {} tokens and {} more: 1 to {CONTEXT} places", lm.prompt, lm.limit);
}

/// The loop's buffers.
struct Loop {
    table: usize,
    projection: usize,
    consts: usize,
    step: usize,
}

/// The boundary before a visit, if the visit is the first of the repeated layers' (it makes the write) or a later
/// one's (it reads it). The stream is replaced in place.
fn boundary(b: &mut Build, pass: Pass, visit: u32, stream: usize, l: &Loop) {
    let first_core = CORE.start;
    let span = CORE.end - CORE.start;
    if visit < first_core || visit >= first_core + DEPTH * span || !(visit - first_core).is_multiple_of(span) {
        return;
    }
    let first = visit == first_core;
    let (tokens, rows) = match pass {
        Pass::Prompt { rows, .. } => (rows, rows),
        Pass::Step => (1, 1),
    };
    let write = b.p.buffer(if rows == 1 { "loop.write1" } else { "loop.write" }, size(rows, WIDTH), Kind::Scratch);
    if first {
        match pass {
            Pass::Prompt { .. } => {
                let g = Gemm::new(rows, WIDTH, WIDTH, BF, TILE);
                b.p.call(format!("{visit}: the loop's write"), g.kernel(), g.groups(), &[(stream, 0), (l.projection, 0), (write, 0)], flops(&g));
            }
            Pass::Step => {
                let g = Gemv::new(WIDTH, WIDTH, BF);
                b.p.call(format!("{visit}: the loop's write"), g.kernel(), g.groups(), &[(l.projection, 0), (stream, 0), (write, 0)], g.bytes());
            }
        }
    }
    let position = matches!(pass, Pass::Step);
    let inject = Inject { tokens, width: WIDTH, elem: BF, first, position, eps: 1e-6 };
    let mut binds = vec![(stream, 0), (write, 0), (l.consts, 0)];
    if first {
        binds.push((l.table, 0));
        if position {
            binds.push((l.step, 0));
        }
    }
    b.p.call(format!("{visit}: the loop's boundary"), inject.kernel(), inject.groups(), &binds, 0.0);
}

/// One visit of a layer: its mixer (a DeltaNet or attention) and its MLP, from the stream `from` to `to` (for a
/// step both are the token's row, added to in place).
#[allow(clippy::too_many_arguments)]
fn layer(b: &mut Build, pass: Pass, visit: u32, physical: u32, from: usize, to: usize, turns: usize, step: usize, places: u32, bits: u32) {
    let (heads, dim) = (Tower::LINEAR_HEADS, Tower::LINEAR_DIM);
    let inner = heads * dim;
    let name = format!("{PREFIX}.layers.{physical}");
    let n = format!("{visit} ({physical})");
    let (tokens, rows) = match pass {
        Pass::Prompt { tokens, rows } => (tokens, rows),
        Pass::Step => (1, 1),
    };
    let one = matches!(pass, Pass::Step);
    let buf = |b: &mut Build, label: &str, bytes: u64| b.p.buffer(&format!("{label}{}", if one { "1" } else { "" }), bytes, Kind::Scratch);
    let normed = buf(b, "normed", size(rows, WIDTH));
    let gated = buf(b, "gated", size(rows, inner));
    let hidden = buf(b, "hidden", size(rows, INTER));
    let middle = if one { from } else { buf(b, "middle", size(rows, WIDTH)) };
    let norm = RmsNorm { tokens: rows, width: WIDTH, elem: BF, weights: Elem::F32, eps: 1e-6 };
    // The token's norms are made by the products that read them (`Gemv::norm`), each workgroup its own.
    let first_norm = b.norm(&format!("{name}.input_layernorm.weight"), WIDTH);
    if !one {
        b.p.call(format!("{n}: norm"), norm.kernel(), norm.groups(), &[(from, 0), (first_norm, 0), (normed, 0)], 0.0);
    }
    // A 4-bit weight as bf16 rows for a prompt's product (in the scratch), or a bf16 weight as it is.
    let unpacked = |b: &mut Build, label: &str, w: Lin, n: u32, k: u32| -> usize {
        match w.scales_at {
            None => w.buffer,
            Some(at) => {
                let scratch = b.p.buffer("unpacked", UNPACKED, Kind::Scratch);
                let u = Unpack4 { n, k };
                b.p.call(format!("{label}: unpacked"), u.kernel(), u.groups(), &[(w.buffer, 0), (w.buffer, at), (scratch, 0)], 0.0);
                scratch
            }
        }
    };
    // A product of the layer's: of the prompt's rows, or of the token's (`plus`: added to the stream in place;
    // `normed`: the token's row is the stream, normed by those weights first).
    #[allow(clippy::too_many_arguments)]
    let product = |b: &mut Build, label: String, w: Lin, n_out: u32, k: u32, x: usize, out: usize, plus: Option<usize>, normed_by: Option<usize>| {
        if one {
            let shape = if w.scales_at.is_some() { Gemv { rows: 2, ..Gemv::int4(n_out, k, BF) } } else { Gemv::new(n_out, k, BF) };
            // A 4-bit product's workgroups are many and each reads little weight: the norm is a call of its own.
            let normed_by = match normed_by {
                Some(weights) if w.scales_at.is_some() => {
                    let norm = RmsNorm { tokens: 1, width: WIDTH, elem: BF, weights: Elem::F32, eps: 1e-6 };
                    b.p.call(format!("{n}: norm"), norm.kernel(), norm.groups(), &[(from, 0), (weights, 0), (x, 0)], 0.0);
                    None
                }
                other => other,
            };
            let g = Gemv { plus: plus.is_some(), norm: normed_by.map(|_| 1e-6), ..shape };
            let mut binds = vec![(w.buffer, 0), (if normed_by.is_some() { from } else { x }, 0), (out, 0)];
            binds.extend(normed_by.map(|w| (w, 0)));
            binds.extend(w.scales_at.map(|at| (w.buffer, at)));
            b.p.call(label, g.kernel(), g.groups(), &binds, g.bytes());
        } else {
            let weight = unpacked(b, &label, w, n_out, k);
            let mut g = Gemm::new(rows, n_out, k, BF, TILE);
            let mut binds = vec![(x, 0), (weight, 0), (out, 0)];
            if let Some(start) = plus {
                g.plus = Some(Plus::Start);
                binds.push((start, 0));
            }
            b.p.call(label, g.kernel(), g.groups(), &binds, flops(&g));
        }
    };
    if Tower::attention(physical) {
        let qkv = buf(b, "qkv", size(rows, Tower::QKV));
        let attended = buf(b, "attended", size(rows, inner));
        let weights = linear(b, bits, &format!("{name}.self_attn.qkv"), &[], Some(&name), Tower::QKV, WIDTH);
        product(b, format!("{n}: queries, gates, keys, values"), weights, Tower::QKV, WIDTH, normed, qkv, None, Some(first_norm));
        let scales = [b.norm(&format!("{name}.self_attn.q_norm.weight"), Tower::DIM), b.norm(&format!("{name}.self_attn.k_norm.weight"), Tower::DIM)];
        let rope = QkRope {
            tokens: rows,
            heads: Tower::HEADS,
            dim: Tower::DIM,
            stride: Tower::QKV,
            q_at: 0,
            k_at: 2 * inner,
            elem: BF,
            scales: Elem::F32,
            eps: 1e-6,
            halves: true,
            side: Side::Queries,
            turned: Tower::TURNED,
            norm: true,
            position: one,
            codes: false,
        };
        let mut binds = vec![(qkv, 0), (scales[0], 0), (scales[1], 0), (turns, 0)];
        if one {
            binds.push((step, 0));
        }
        b.p.call(format!("{n}: queries, norm and RoPE"), rope.kernel(), rope.groups(), &binds, 0.0);
        let keys = QkRope { heads: Tower::KV_HEADS, side: Side::Keys, ..rope };
        b.p.call(format!("{n}: keys, norm and RoPE"), keys.kernel(), keys.groups(), &binds, 0.0);
        let kv_row = 2 * Tower::KV_HEADS * Tower::DIM;
        let cache = b.p.buffer(&format!("kv.{visit}"), size(places, kv_row), Kind::Scratch);
        let place = Place { tokens, width: kv_row, src_stride: Tower::QKV, src_at: 2 * inner, elem: BF, position: one };
        let mut binds = vec![(qkv, 0), (cache, 0)];
        if one {
            binds.push((step, 0));
        }
        b.p.call(format!("{n}: keys and values kept"), place.kernel(), place.groups(), &binds, 0.0);
        let scale = 1.0 / (Tower::DIM as f32).sqrt();
        if one {
            let chunks = places.div_ceil(CHUNK);
            let pieces = b.p.buffer("pieces", chunks as u64 * Tower::HEADS as u64 * (Tower::DIM as u64 + 2) * 4, Kind::Scratch);
            let a = AttendOne {
                heads: Tower::HEADS,
                kv_heads: Tower::KV_HEADS,
                dim: Tower::DIM,
                q_at: 0,
                row: kv_row,
                k_at: 0,
                v_at: Tower::KV_HEADS * Tower::DIM,
                chunk: CHUNK,
                chunks,
                scale,
            };
            b.p.call(format!("{n}: attention"), a.kernel(), a.groups(), &[(qkv, 0), (cache, 0), (step, 0), (pieces, 0)], 0.0);
            let m = AttendMerge { heads: Tower::HEADS, dim: Tower::DIM, chunk: CHUNK, elem: BF };
            b.p.call(format!("{n}: attention's pieces"), m.kernel(), m.groups(), &[(pieces, 0), (step, 0), (attended, 0)], 0.0);
        } else {
            let parts = 2;
            let attention = Attention {
                heads: Tower::HEADS,
                tokens: rows,
                dim: Tower::DIM / parts,
                elem: BF,
                scale,
                stride: Tower::QKV,
                q_at: 0,
                k_at: 2 * inner,
                v_at: 2 * inner + Tower::KV_HEADS * Tower::DIM,
                out_stride: inner,
                out_offset: 0,
                threads: 256,
                rows: 64,
                keys: 64,
                narrow: 32,
                bounded: false,
                shift: 0.0,
                reload: true,
                kv_group: Tower::HEADS / Tower::KV_HEADS,
                causal: true,
                limit: false,
                parts,
                walk: 1,
                kv_tokens: 0,
                kv_stride: 0,
                int8: false,
            };
            let attention_flops = 2.0 * rows as f64 * rows as f64 * inner as f64;
            b.p.call(
                format!("{n}: attention"),
                attention.kernel(),
                attention.groups(),
                &[(qkv, 0), (qkv, 0), (qkv, 0), (attended, 0)],
                attention_flops,
            );
        }
        let gate = SigmoidGate { tokens: rows, width: inner, stride: Tower::QKV, gate_at: inner, elem: BF };
        b.p.call(format!("{n}: gate"), gate.kernel(), gate.groups(), &[(attended, 0), (qkv, 0), (gated, 0)], 0.0);
        let weights = linear(b, bits, "", &[format!("{name}.self_attn.o_proj.weight")], None, WIDTH, inner);
        product(b, format!("{n}: attention's layer and sum"), weights, WIDTH, inner, gated, middle, Some(from), None);
    } else {
        let lin = format!("{name}.linear_attn");
        let proj = buf(b, "proj", size(rows, Tower::PROJ));
        let scan_in = buf(b, "scan.in", rows as u64 * heads as u64 * 3 * dim as u64 * 2);
        let gates = buf(b, "scan.gates", rows as u64 * heads as u64 * 2 * 4);
        let scan_out = buf(b, "scan.out", rows as u64 * inner as u64 * 4);
        if !one {
            // (The rows past the prompt's last token, which the scan does not write and the norm after it reads.)
            b.p.zeros_from(scan_out, tokens as u64 * inner as u64 * 4);
        }
        let parts = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"].map(|part| format!("{lin}.{part}.weight"));
        let weights = linear(b, bits, &format!("{lin}.proj"), &parts, None, Tower::PROJ, WIDTH);
        product(b, format!("{n}: queries, keys, values, gates"), weights, Tower::PROJ, WIDTH, normed, proj, None, Some(first_norm));
        let carry = if one { Carry::Step } else { Carry::Keep };
        let input = Elem::F16;
        let prep = DeltaPrep {
            share: 1,
            tokens,
            heads,
            dim,
            stride: Tower::PROJ,
            b_at: Tower::B_AT,
            a_at: Tower::A_AT,
            elem: BF,
            reverse: false,
            raw: false,
            input,
            carry,
        };
        let taps = b.derived(&format!("{lin}.conv1d.weight"), 3 * inner as u64 * 4 * 4, Derived::Taps(format!("{lin}.conv1d.weight")));
        let decays = b.derived(&format!("{lin}.decays"), 2 * heads as u64 * 4, Derived::Decays(lin.clone()));
        let conv = b.p.buffer(&format!("conv.{visit}"), size(3, 3 * inner), Kind::Scratch);
        let state = b.p.buffer(&format!("state.{visit}"), heads as u64 * dim as u64 * dim as u64 * 4, Kind::Scratch);
        b.p.call(
            format!("{n}: convolution, norms, gates"),
            prep.kernel(),
            prep.groups(),
            &[(proj, 0), (taps, 0), (decays, 0), (scan_in, 0), (gates, 0), (conv, 0)],
            0.0,
        );
        let scan = DeltaScan { tokens, heads, dim, columns: 4, ahead: if one { 1 } else { 4 }, reverse: false, input, carry };
        let scan_flops = 4.0 * tokens as f64 * heads as f64 * dim as f64 * dim as f64;
        b.p.call(format!("{n}: the recurrence"), scan.kernel(), scan.groups(), &[(scan_in, 0), (gates, 0), (scan_out, 0), (state, 0)], scan_flops);
        let norm_weights = b.weight(&format!("{lin}.norm.weight"), size(1, dim));
        let gn = GatedNorm { tokens: rows, heads, dim, z_stride: Tower::PROJ, z_at: Tower::Z_AT, elem: BF, weights: BF, eps: 1e-6 };
        b.p.call(format!("{n}: gated norm"), gn.kernel(), gn.groups(), &[(scan_out, 0), (proj, 0), (norm_weights, 0), (gated, 0)], 0.0);
        let weights = linear(b, bits, &format!("{lin}.out_proj"), &[format!("{lin}.out_proj.weight")], None, WIDTH, inner);
        product(b, format!("{n}: the DeltaNet's layer and sum"), weights, WIDTH, inner, gated, middle, Some(from), None);
    }
    let second_norm = b.norm(&format!("{name}.post_attention_layernorm.weight"), WIDTH);
    if !one {
        b.p.call(format!("{n}: second norm"), norm.kernel(), norm.groups(), &[(middle, 0), (second_norm, 0), (normed, 0)], 0.0);
    }
    let parts = ["gate_proj", "up_proj"].map(|part| format!("{name}.mlp.{part}.weight"));
    let w = linear(b, bits, &format!("{name}.mlp.gate_up"), &parts, None, 2 * INTER, WIDTH);
    if one {
        let packed = w.scales_at.is_some();
        let shape = if packed { Gemv { rows: 1, ..Gemv::int4(INTER, WIDTH, BF) } } else { Gemv { rows: 2, ..Gemv::new(INTER, WIDTH, BF) } };
        if packed {
            b.p.call(format!("{n}: second norm"), norm.kernel(), norm.groups(), &[(middle, 0), (second_norm, 0), (normed, 0)], 0.0);
        }
        let g = Gemv { pair: Some(INTER), norm: (!packed).then_some(1e-6), ..shape };
        let mut binds = vec![(w.buffer, 0), (if packed { normed } else { middle }, 0), (hidden, 0)];
        if !packed {
            binds.push((second_norm, 0));
        }
        binds.extend(w.scales_at.map(|at| (w.buffer, at)));
        b.p.call(format!("{n}: the MLP, gated"), g.kernel(), g.groups(), &binds, g.bytes());
    } else {
        let weights = unpacked(b, &format!("{n}: the MLP"), w, 2 * INTER, WIDTH);
        let g = Gemm { pair: INTER, ..Gemm::new(rows, INTER, WIDTH, BF, HALF_TILE) }.cached();
        b.p.call(format!("{n}: the MLP, gated"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (hidden, 0)], flops(&g));
    }
    let w = linear(b, bits, "", &[format!("{name}.mlp.down_proj.weight")], None, WIDTH, INTER);
    if one {
        let shape = if w.scales_at.is_some() { Gemv { rows: 2, ..Gemv::int4(WIDTH, INTER, BF) } } else { Gemv::new(WIDTH, INTER, BF) };
        let g = Gemv { plus: true, ..shape };
        let mut binds = vec![(w.buffer, 0), (hidden, 0), (to, 0)];
        binds.extend(w.scales_at.map(|at| (w.buffer, at)));
        b.p.call(format!("{n}: second layer and sum"), g.kernel(), g.groups(), &binds, g.bytes());
    } else {
        let weights = unpacked(b, &format!("{n}: second layer"), w, WIDTH, INTER);
        let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(rows, WIDTH, INTER, BF, TILE) };
        b.p.call(format!("{n}: second layer and sum"), g.kernel(), g.groups(), &[(hidden, 0), (weights, 0), (to, 0), (middle, 0)], flops(&g));
    }
}

/// Which buffers a new stage's plan takes over from the last: the weights, made or read once.
pub fn kept(space: &Space) -> bool {
    space.kind == Kind::Weight || space.name.starts_with("derived:") || space.name == "loop.projection" || space.name == "loop.consts"
}

impl AceLm {
    /// The stage on the card, its weights read from `file` and the loop's from `loop_file`.
    pub fn load(&self, gpu: &Gpu, file: &WeightFile, loop_file: &WeightFile, threads: usize) -> Result<Loaded> {
        let (plan, derived, _) = self.build();
        let loaded = crate::ace_dit::load(gpu, plan, &derived, file, threads)?;
        if let Err(e) = fill_loop(gpu, &loaded, loop_file) {
            gpu.unload(loaded);
            return Err(e);
        }
        Ok(loaded)
    }

    /// The stage in place of the last one's (`old`), the weights kept.
    pub fn replan(&self, gpu: &Gpu, old: Loaded) -> Result<Loaded> {
        let (plan, _) = self.plan();
        gpu.replan(old, plan, kept)
    }

    /// The buffers a stage is given before its prompt runs: the prompt's ids, the places' rotations and the loop's
    /// table.
    pub fn start(&self, gpu: &Gpu, loaded: &Loaded, prompt: &[u32]) -> Result<()> {
        ensure!(prompt.len() == self.prompt as usize, "a prompt of {} tokens for a stage of {}", prompt.len(), self.prompt);
        let mut ids: Vec<u8> = prompt.iter().flat_map(|i| i.to_le_bytes()).collect();
        ids.resize(self.rows() as usize * 4, 0);
        gpu.fill(loaded, "ids", &ids)?;
        let turns: Vec<u8> = Tower::turns(self.places()).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(loaded, "turns", &turns)?;
        let table: Vec<u8> = loop_table(self.places()).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(loaded, "loop.table", &table)
    }
}

/// The loop's projection and constants on the card, from its file (`lm/loop/weights.safetensors`): the decay
/// `exp(-softplus(dt_bias) exp(log_a))` and the scale `softplus(dt_bias)`, each rounded to bf16 as the makers' code
/// keeps them.
pub fn fill_loop(gpu: &Gpu, loaded: &Loaded, file: &WeightFile) -> Result<()> {
    let read = |name: &str| -> Result<Vec<f32>> {
        Ok(file
            .bytes(name)
            .with_context(|| format!("the loop's {name}"))?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| from_bf16(u16::from_le_bytes(*b)))
            .collect())
    };
    let projection = file.bytes("projection.weight").context("the loop's projection")?;
    gpu.fill(loaded, "loop.projection", projection)?;
    let (log_a, dt_bias) = (read("log_a")?, read("dt_bias")?);
    ensure!(log_a.len() == WIDTH as usize && dt_bias.len() == WIDTH as usize, "the loop's constants are not {WIDTH} wide");
    let round = |v: f32| from_bf16(to_bf16(v));
    let mut consts = Vec::with_capacity(2 * WIDTH as usize);
    for (a, d) in log_a.iter().zip(&dt_bias) {
        let step = if *d > 20.0 { *d } else { d.exp().ln_1p() };
        consts.push(round((-step * a.exp()).exp()));
    }
    for d in &dt_bias {
        let step = if *d > 20.0 { *d } else { d.exp().ln_1p() };
        consts.push(round(step));
    }
    gpu.fill(loaded, "loop.consts", &consts.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
}

/// The loop's table of starting states, its first `rows` rows (bf16 bits): the release ships none and the makers'
/// portable runtime makes it as `torch.randn(24576, 2048, generator=manual_seed(42)) / sqrt(2048)` on the CPU.
/// That is PyTorch's CPU generator (a Mersenne Twister) drawing 24 bits a uniform number, then its Box-Muller
/// transform over each 16 numbers (the first 8 as radii, the next 8 as angles).
pub fn loop_table(rows: u32) -> Vec<u16> {
    let count = rows as usize * WIDTH as usize;
    let mut mt = Mt19937::new(42);
    let mut values: Vec<f32> = (0..count).map(|_| ((mt.next() & 0xFF_FFFF) as f64 / (1u64 << 24) as f64) as f32).collect();
    for block in values.as_chunks_mut::<16>().0 {
        for j in 0..8 {
            let (u1, u2) = (1.0 - block[j], block[j + 8]);
            let radius = (-2.0 * (u1 as f64).ln()).sqrt() as f32;
            let theta = 2.0 * std::f64::consts::PI * u2 as f64;
            block[j] = (radius as f64 * theta.cos()) as f32;
            block[j + 8] = (radius as f64 * theta.sin()) as f32;
        }
    }
    let by = (WIDTH as f64).sqrt() as f32;
    values.iter().map(|v| to_bf16(v / by)).collect()
}

/// The Mersenne Twister (MT19937), as C++'s `std::mt19937` and PyTorch's CPU generator.
struct Mt19937 {
    state: [u32; 624],
    at: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Mt19937 {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            state[i] = 1_812_433_253u32.wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { state, at: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.at >= 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7FFF_FFFF);
                let mut v = self.state[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_B0DF;
                }
                self.state[i] = v;
            }
            self.at = 0;
        }
        let mut y = self.state[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^ (y >> 18)
    }
}

/// The user's part of the prompt as the makers write it (`prepare_user_prompt`): the caption, then the lyrics
/// with each line trimmed (lyrics with no words outside their `[section]` tags read `[Instrumental]`), cut at 4096
/// characters.
pub fn user_prompt(caption: &str, lyrics: &str) -> String {
    let caption = caption.trim_start_matches('\u{feff}').trim();
    let lyrics = lyrics.trim_start_matches('\u{feff}').replace("\r\n", "\n").replace('\r', "\n");
    // (As Python's `splitlines`: a last line break ends the last line and starts no other.)
    let lyrics: Vec<&str> = lyrics.lines().map(str::trim).collect();
    let lyrics = lyrics.join("\n");
    let lyrics = if instrumental(&lyrics) { "[Instrumental]".to_string() } else { lyrics };
    format!("# Caption\n{caption}\n\n# Lyric\n{lyrics}\n").chars().take(4096).collect()
}

/// Whether lyrics hold no words: every line empty or only `[...]` tags.
fn instrumental(lyrics: &str) -> bool {
    let marks: &[char] = &[
        '\u{feff}', '\u{200b}', '\u{200c}', '\u{200d}', '\u{200e}', '\u{200f}', '\u{061c}', '\u{202a}', '\u{202b}', '\u{202c}', '\u{202d}',
        '\u{202e}', '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}',
    ];
    lyrics.lines().all(|line| {
        let line = line.trim().trim_matches(marks).trim();
        let mut rest = line;
        while let Some(after) = rest.strip_prefix('[') {
            match after.find(']') {
                Some(end) if end > 0 => rest = after[end + 1..].trim_start(),
                _ => return false,
            }
        }
        rest.is_empty()
    })
}

/// A stage's prompt (`build_chat_prompt`): the system's instruction, the user's part with whether a score is
/// written (`use_abc`), and the assistant's turn opened.
pub fn chat(user: &str, abc: bool) -> String {
    format!(
        "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {abc}<|im_end|>\n<|im_start|>assistant\n"
    )
}

/// How a stage draws its tokens (the makers' `SAMPLING_DEFAULTS`).
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// A token's logit is divided by `penalty` (multiplied when negative) once for each time it is among the
    /// stage's last `window` tokens.
    pub penalty: f32,
    pub window: usize,
}

impl Sampling {
    pub const PLAN: Sampling = Sampling { temperature: 1.0, top_k: 30, top_p: 0.9, penalty: 1.0, window: 0 };
    pub const MUSIC: Sampling = Sampling { temperature: 1.0, top_k: 100, top_p: 0.95, penalty: 1.2, window: 50 };
}

/// A small seeded generator (SplitMix64). The makers draw from PyTorch's generators, which are not reproduced: a
/// seed gives the same song here every time, not the makers' song.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as f64 / 2f64.powi(64)
    }
}

/// One token from a stage's logits as the makers' runtimes draw it: forbidden tokens out, the window's penalty,
/// the temperature, then the `top_k` likeliest (ties to the lowest id), then of those the fewest whose mass before
/// each is under `top_p` (the first always kept), and a draw among them. `logits` are the head's rows, the first
/// at id `first`; `history` is the stage's tokens so far (ids).
pub fn pick(logits: &[f32], first: u32, allowed: impl Fn(u32) -> bool, history: &[u32], s: Sampling, rng: &mut Rng) -> u32 {
    // The recent tokens' penalised scores (a run of one id counted together).
    let mut penalised: Vec<(f32, u32)> = Vec::new();
    if s.window > 0 && s.penalty != 1.0 {
        let mut recent: Vec<u32> = history[history.len().saturating_sub(s.window)..].to_vec();
        recent.sort_unstable();
        for run in recent.chunk_by(|a, b| a == b) {
            if let Some(i) = run[0].checked_sub(first).filter(|i| (*i as usize) < logits.len() && allowed(run[0])) {
                let v = logits[i as usize];
                let f = s.penalty.powi(run.len() as i32);
                penalised.push((if v < 0.0 { v * f } else { v / f }, i));
            }
        }
    }
    // The k likeliest, ties to the lowest id: the softmax keeps the scores' order, so they are the k highest
    // scores, and only their probabilities are needed (top-p weighs the mass of the k kept). One pass keeps the k
    // best of the tokens not penalised, a number compared with the worst kept for most; the penalised join them.
    let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let k = if s.top_k > 0 { s.top_k } else { usize::MAX };
    let mut kept: Vec<(f32, u32)> = Vec::with_capacity(k.min(logits.len()) + 1);
    for (i, v) in logits.iter().enumerate() {
        let i = i as u32;
        if k == usize::MAX {
            // No top-k: all of them, sorted once below.
            if allowed(first + i) && !penalised.iter().any(|p| p.1 == i) {
                kept.push((*v, i));
            }
            continue;
        }
        if kept.len() == k && v.total_cmp(&kept[k - 1].0).is_le() {
            continue;
        }
        if !allowed(first + i) || penalised.iter().any(|p| p.1 == i) {
            continue;
        }
        let at = kept.partition_point(|e| order(e, &(*v, i)).is_lt());
        kept.insert(at, (*v, i));
        kept.truncate(k);
    }
    if k == usize::MAX {
        kept.extend(penalised);
        kept.sort_by(order);
    } else {
        for p in penalised {
            let at = kept.partition_point(|e| order(e, &p).is_lt());
            kept.insert(at, p);
            kept.truncate(k);
        }
    }
    if kept.is_empty() {
        // Nothing allowed: the likeliest of all.
        kept = logits.iter().enumerate().map(|(i, v)| (*v, i as u32)).collect();
        kept.sort_by(order);
        kept.truncate(k);
    }
    let t = s.temperature.max(1e-5) as f64;
    let top = kept[0].0 as f64;
    let probs: Vec<(f64, u32)> = kept.iter().map(|(v, i)| (((*v as f64 - top) / t).exp(), *i)).collect();
    let mass: f64 = probs.iter().map(|p| p.0).sum();
    let mut before = 0.0;
    let mut n = 0;
    for p in &probs {
        if n > 0 && before / mass >= s.top_p as f64 {
            break;
        }
        before += p.0;
        n += 1;
    }
    let mut draw = rng.unit() * before;
    for p in &probs[..n] {
        if draw < p.0 {
            return first + p.1;
        }
        draw -= p.0;
    }
    first + probs[n - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_twister_is_the_standard_one() {
        // The 10000th number of a default-seeded std::mt19937 (seed 5489), which the C++ standard gives.
        let mut mt = Mt19937::new(5489);
        let mut last = 0;
        for _ in 0..10000 {
            last = mt.next();
        }
        assert_eq!(last, 4_123_659_995);
    }

    #[test]
    fn a_stage_is_laid_out() {
        assert_eq!(visits().len(), 32);
        let lm = AceLm { prompt: 288, limit: 256, head: Head::Music, bits: 16 };
        assert_eq!((lm.rows(), lm.places()), (384, 544));
        let (plan, prompt_calls) = lm.plan();
        // 24 DeltaNet visits of 9 calls, 8 attention visits of 11, the boundary (3 calls), the rows, the norm and
        // the head; for a step, whose products make their norms (two calls fewer) and whose attention has one call
        // more, the same.
        assert_eq!(prompt_calls, 1 + 24 * 9 + 8 * 11 + 3 + 2);
        assert_eq!(plan.calls.len() - prompt_calls, 1 + 24 * 7 + 8 * 10 + 3 + 2);
        // With 4-bit weights each of a prompt's four products a visit first unpacks its weight; a step's norms are
        // calls of their own again.
        let (packed, packed_prompt) = AceLm { bits: 4, ..lm }.plan();
        assert_eq!(packed_prompt, prompt_calls + 32 * 4);
        assert_eq!(packed.calls.len() - packed_prompt, plan.calls.len() - prompt_calls + 32 * 2);
        assert_eq!(Head::Music.rows(), 32801);
        assert_eq!(ids::MUSIC + ids::MUSIC_CODES, ids::VOCAB);
    }

    #[test]
    fn prompts_are_written_as_the_makers_write_them() {
        assert_eq!(user_prompt(" A song ", "[verse]\r\n la \n"), "# Caption\nA song\n\n# Lyric\n[verse]\nla\n");
        assert_eq!(user_prompt("x", "[intro]\n\n[00:12][outro] "), "# Caption\nx\n\n# Lyric\n[Instrumental]\n");
        assert!(chat("u", false).ends_with("u\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n"));
    }

    /// The draw as it was written first: every score penalised, then sorted.
    fn pick_by_sorting(logits: &[f32], first: u32, allowed: impl Fn(u32) -> bool, history: &[u32], s: Sampling, rng: &mut Rng) -> u32 {
        let mut scores: Vec<f32> = logits.iter().enumerate().map(|(i, v)| if allowed(first + i as u32) { *v } else { f32::NEG_INFINITY }).collect();
        if s.window > 0 && s.penalty != 1.0 {
            let mut recent: Vec<u32> = history[history.len().saturating_sub(s.window)..].to_vec();
            recent.sort_unstable();
            for run in recent.chunk_by(|a, b| a == b) {
                if let Some(v) = run[0].checked_sub(first).and_then(|i| scores.get_mut(i as usize)) {
                    let f = s.penalty.powi(run.len() as i32);
                    *v = if *v < 0.0 { *v * f } else { *v / f };
                }
            }
        }
        // The k likeliest, ties to the lowest id: the softmax keeps the scores' order, so they are the k highest
        // scores, and only their probabilities are needed (top-p weighs the mass of the k kept).
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        let mut kept: Vec<(f32, u32)> = scores.iter().enumerate().filter(|(_, v)| **v > f32::NEG_INFINITY).map(|(i, v)| (*v, i as u32)).collect();
        if kept.is_empty() {
            kept = scores.iter().enumerate().map(|(i, v)| (*v, i as u32)).collect();
        }
        let k = if s.top_k > 0 { s.top_k.min(kept.len()) } else { kept.len() };
        if k < kept.len() {
            kept.select_nth_unstable_by(k - 1, order);
            kept.truncate(k);
        }
        kept.sort_by(order);
        let t = s.temperature.max(1e-5) as f64;
        let top = kept[0].0 as f64;
        let probs: Vec<(f64, u32)> = kept.iter().map(|(v, i)| (((*v as f64 - top) / t).exp(), *i)).collect();
        let mass: f64 = probs.iter().map(|p| p.0).sum();
        let mut before = 0.0;
        let mut n = 0;
        for p in &probs {
            if n > 0 && before / mass >= s.top_p as f64 {
                break;
            }
            before += p.0;
            n += 1;
        }
        let mut draw = rng.unit() * before;
        for p in &probs[..n] {
            if draw < p.0 {
                return first + p.1;
            }
            draw -= p.0;
        }
        first + probs[n - 1].1
    }

    #[test]
    fn one_pass_draws_as_sorting_draws() {
        let mut numbers = Rng::new(3);
        for case in 0..300 {
            // Scores with ties, a few disallowed, a history with repeats.
            let n = 50 + case % 200;
            let logits: Vec<f32> = (0..n).map(|_| ((numbers.unit() * 40.0) as i32 as f32 - 20.0) / 4.0).collect();
            let history: Vec<u32> = (0..case % 70).map(|_| 7 + (numbers.unit() * 60.0) as u32).collect();
            let s = Sampling {
                temperature: 0.5 + case as f32 / 300.0,
                top_k: [0, 1, 5, 30, 100][case % 5],
                top_p: 0.9,
                penalty: [1.0, 1.2, 0.8][case % 3],
                window: 50,
            };
            let allowed = |id: u32| id % 11 != 3;
            let seed = (numbers.unit() * 1e15) as u64;
            let (mut a, mut b) = (Rng::new(seed), Rng::new(seed));
            for _ in 0..5 {
                assert_eq!(pick(&logits, 7, allowed, &history, s, &mut a), pick_by_sorting(&logits, 7, allowed, &history, s, &mut b), "case {case}");
            }
        }
    }

    #[test]
    fn a_draw_keeps_the_likeliest() {
        let logits = [0.0, 5.0, 4.9, -3.0, 5.0];
        let mut rng = Rng::new(1);
        let s = Sampling { temperature: 1.0, top_k: 2, top_p: 1.0, penalty: 1.0, window: 0 };
        for _ in 0..100 {
            let id = pick(&logits, 10, |_| true, &[], s, &mut rng);
            assert!(id == 11 || id == 14, "{id}");
        }
        // The penalty takes a repeated token below its rival.
        let s = Sampling { temperature: 1.0, top_k: 1, top_p: 1.0, penalty: 2.0, window: 4 };
        assert_eq!(pick(&logits, 10, |_| true, &[11], s, &mut rng), 14);
        assert_eq!(pick(&logits, 10, |id| id != 14, &[11, 11], s, &mut rng), 12);
    }
}
