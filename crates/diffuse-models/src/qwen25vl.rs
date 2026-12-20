//! Qwen2.5-VL-7B as Qwen-Image-Edit's text encoder, written from the published model (`transformers`'
//! `modeling_qwen2_5_vl.py` and the weight files): a prompt with its pictures in, the language model's last states
//! out (after its last norm: `hidden_states[-1]`).
//!
//! The vision tower, on a picture cut into patches of 14 x 14 pixels (each given twice in time, the model's two
//! frames of a still picture: here one patch of summed weights): a layer to 1280 numbers, 32 blocks (a norm by the
//! root mean square, attention of 16 heads of 80 with a 2-D RoPE of the patch's row and column, a layer and its
//! sum; a second norm, a gated MLP of 3420 with biases and its sum), then the merger: a norm, each 2 x 2 patches'
//! numbers side by side (5120), a layer, GELU, a layer to the language model's 3584. Blocks 7, 15, 23 and 31 attend
//! over the whole picture; the others within windows of 8 x 8 patches, the patches laid out window after window
//! (`Vision::order`). A head of 80 is held as one of 128 (`HELD`): its two halves at 0 and 64, zeros between, so
//! the turns pair numbers 64 apart as the model's pair them 40 apart, and the attention sums the same products.
//! The MLP's 3420 are held as 3456 (zeros past them).
//!
//! The language model: 28 layers of 3584 numbers (a norm; queries of 28 heads of 128, keys and values of 4 heads,
//! with biases; RoPE on three axes; causal attention; a layer and its sum; a second norm; a gated MLP of 18944 and
//! its sum), then the last norm. A token's 64 pairs turn by its place in time (pairs 0 to 15), its row (16 to 39)
//! and its column (40 to 63): a word's three are its index, a picture's patch's are the picture's start in time
//! and its row and column after it (`positions`).

use crate::flux2::{from_bf16, to_bf16};
use anyhow::{Context, Result, bail, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Gated, QkRope, RmsNorm, Side};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, WeightFile};
use std::time::{Duration, Instant};

const BF: Elem = Elem::Bf16;

/// The language model.
pub const WIDTH: u32 = 3584;
pub const HEADS: u32 = 28;
pub const KV_HEADS: u32 = 4;
pub const DIM: u32 = 128;
pub const HIDDEN: u32 = 18944;
pub const LAYERS: u32 = 28;
pub const THETA: f64 = 1_000_000.0;
/// Pairs of a head turned by place in time, by row and by column (`mrope_section`).
pub const SECTIONS: [u32; 3] = [16, 24, 24];
/// Ids of the picture's tokens and of the marks around them.
pub const IMAGE_PAD: u32 = 151655;
pub const VISION_START: u32 = 151652;
pub const VISION_END: u32 = 151653;

/// The vision tower.
pub const V_WIDTH: u32 = 1280;
pub const V_HEADS: u32 = 16;
pub const V_DIM: u32 = 80;
/// A head as held: its 40 pairs at 0..40 and 64..104.
pub const HELD: u32 = 128;
pub const V_HIDDEN: u32 = 3420;
pub const V_HIDDEN_HELD: u32 = 3456;
pub const V_BLOCKS: u32 = 32;
/// Blocks that attend over the whole picture.
pub const FULL: [u32; 4] = [7, 15, 23, 31];
pub const PATCH: u32 = 14;
/// Numbers of a patch (3 colours of 14 x 14) and as held (zeros past them, to a multiple of the tiles' depth).
pub const PATCH_NUMBERS: u32 = 588;
pub const PATCH_HELD: u32 = 640;
/// Merged patches a side of a window (112 pixels).
pub const WINDOW: u32 = 4;
/// The pictures' statistics the patches are normalised by (CLIP's).
pub const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_74];
pub const STD: [f32; 3] = [0.268_629_55, 0.261_302_6, 0.275_777_1];

fn size(rows: u32, numbers: u32) -> u64 {
    rows as u64 * numbers as u64 * 2
}

fn flops(g: &Gemm) -> f64 {
    2.0 * g.m as f64 * g.n as f64 * g.k as f64 * if g.pair == 0 { 1.0 } else { 2.0 }
}

/// The language model at a prompt's length.
#[derive(Clone, Copy, Debug)]
pub struct Language {
    /// Tokens, padding included: a multiple of 128.
    pub tokens: u32,
}

impl Language {
    /// The plan. Given before a run: `embeddings` (tokens x 3584, bf16), `turns` (a token's 64 pairs of cos and sin,
    /// floats: `turns`) and `prompt` (one unsigned integer: how many tokens are not padding). The result is
    /// `states` (tokens x 3584, bf16).
    pub fn plan(&self) -> Plan {
        let (w, t) = (WIDTH, self.tokens);
        assert!(t.is_multiple_of(128), "the tokens are taken 128 at a time");
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        let (q, kv) = (HEADS * DIM, KV_HEADS * DIM);
        let qkv = q + 2 * kv;
        let mut p = Plan::new();
        let embeddings = p.buffer("embeddings", size(t, w), Kind::Input);
        let turns = p.buffer("turns", t as u64 * DIM as u64 * 4, Kind::Input);
        let prompt = p.buffer("prompt", 4, Kind::Input);
        let stream = [p.buffer("tokens.a", size(t, w), Kind::Scratch), p.buffer("tokens.b", size(t, w), Kind::Scratch)];
        let middle = p.buffer("tokens.middle", size(t, w), Kind::Scratch);
        let normed = p.buffer("normed", size(t, w), Kind::Scratch);
        let qkv_buffer = p.buffer("qkv", size(t, qkv), Kind::Scratch);
        let attended = p.buffer("attended", size(t, q), Kind::Scratch);
        let hidden = p.buffer("hidden", size(t, HIDDEN), Kind::Scratch);
        let states = p.buffer("states", size(t, w), Kind::Output);

        let attention = Attention {
            heads: HEADS,
            tokens: t,
            dim: DIM,
            elem: BF,
            scale: 1.0 / (DIM as f32).sqrt(),
            stride: qkv,
            q_at: 0,
            k_at: q,
            v_at: q + kv,
            out_stride: q,
            out_offset: 0,
            threads: 256,
            rows: 128,
            keys: 64,
            narrow: 32,
            bounded: false,
            shift: 0.0,
            reload: false,
            kv_group: HEADS / KV_HEADS,
            causal: true,
            limit: true,
            parts: 1,
            walk: 1,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        };
        let rope = QkRope {
            tokens: t,
            heads: HEADS,
            dim: DIM,
            stride: qkv,
            q_at: 0,
            k_at: q,
            elem: BF,
            scales: BF,
            eps: 1e-6,
            halves: true,
            side: Side::Queries,
            turned: DIM,
            norm: false,
            position: false,
            codes: false,
        };
        let norm = RmsNorm { tokens: t, width: w, elem: BF, weights: BF, eps: 1e-6 };
        let mut from = embeddings;
        for n in 0..LAYERS {
            let layer = format!("model.layers.{n}");
            let weight = |p: &mut Plan, name: &str, bytes: u64| p.buffer(&format!("{layer}.{name}"), bytes, Kind::Weight);
            let to = if from == stream[0] { stream[1] } else { stream[0] };
            let weights = weight(&mut p, "input_layernorm.weight", size(1, w));
            p.call(format!("{n}: norm"), norm.kernel(), norm.groups(), &[(from, 0), (weights, 0), (normed, 0)], 0.0);
            let parts = |what: &str| ["q_proj", "k_proj", "v_proj"].map(|part| format!("{layer}.self_attn.{part}.{what}"));
            let weights = p.weights(&format!("{layer}.self_attn.qkv"), &parts("weight"), size(qkv, w));
            let bias = p.weights(&format!("{layer}.self_attn.qkv.bias"), &parts("bias"), size(1, qkv));
            let g = Gemm { bias: true, ..Gemm::new(t, qkv, w, BF, tile) };
            p.call(
                format!("{n}: queries, keys, values"),
                g.kernel(),
                g.groups(),
                &[(normed, 0), (weights, 0), (qkv_buffer, 0), (bias, 0)],
                flops(&g),
            );
            // (No norm: the scales' buffers are bound and not read.)
            let binds = [(qkv_buffer, 0), (turns, 0), (turns, 0), (turns, 0)];
            p.call(format!("{n}: queries' RoPE"), rope.kernel(), rope.groups(), &binds, 0.0);
            let keys = QkRope { heads: KV_HEADS, side: Side::Keys, ..rope };
            p.call(format!("{n}: keys' RoPE"), keys.kernel(), keys.groups(), &binds, 0.0);
            let binds = [(qkv_buffer, 0), (qkv_buffer, 0), (qkv_buffer, 0), (attended, 0), (prompt, 0)];
            p.call(format!("{n}: attention"), attention.kernel(), attention.groups(), &binds, 2.0 * t as f64 * t as f64 * q as f64);
            let weights = weight(&mut p, "self_attn.o_proj.weight", size(w, q));
            let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(t, w, q, BF, tile) };
            p.call(
                format!("{n}: attention's layer and sum"),
                g.kernel(),
                g.groups(),
                &[(attended, 0), (weights, 0), (middle, 0), (from, 0)],
                flops(&g),
            );
            let weights = weight(&mut p, "post_attention_layernorm.weight", size(1, w));
            p.call(format!("{n}: second norm"), norm.kernel(), norm.groups(), &[(middle, 0), (weights, 0), (normed, 0)], 0.0);
            let parts = ["gate_proj", "up_proj"].map(|part| format!("{layer}.mlp.{part}.weight"));
            let weights = p.weights(&format!("{layer}.mlp.gate_up"), &parts, size(2 * HIDDEN, w));
            let g = Gemm { pair: HIDDEN, ..Gemm::new(t, HIDDEN, w, BF, half_tiles) }.cached();
            p.call(format!("{n}: the MLP, gated"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (hidden, 0)], flops(&g));
            let weights = weight(&mut p, "mlp.down_proj.weight", size(w, HIDDEN));
            let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(t, w, HIDDEN, BF, tile) };
            p.call(format!("{n}: second layer and sum"), g.kernel(), g.groups(), &[(hidden, 0), (weights, 0), (to, 0), (middle, 0)], flops(&g));
            from = to;
        }
        let weights = p.buffer("model.norm.weight", size(1, w), Kind::Weight);
        p.call("last norm", norm.kernel(), norm.groups(), &[(from, 0), (weights, 0), (states, 0)], 0.0);
        p
    }
}

/// The places of a prompt's tokens on the three axes (time, row, column): a word's are its index; a picture's
/// tokens (`IMAGE_PAD`, `rows` x `cols` merged patches each, in `pictures` order) start where the words before them
/// end, at their row and column, and the words after them go on from that start plus the picture's longer side.
pub fn positions(ids: &[u32], pictures: &[(u32, u32)]) -> Result<Vec<[u32; 3]>> {
    let mut places = Vec::with_capacity(ids.len());
    let (mut next, mut i, mut pictures) = (0u32, 0usize, pictures.iter());
    while i < ids.len() {
        if ids[i] == IMAGE_PAD {
            let &(rows, cols) = pictures.next().context("more pictures' tokens than pictures")?;
            ensure!(
                ids[i..].len() >= (rows * cols) as usize && ids[i..i + (rows * cols) as usize].iter().all(|id| *id == IMAGE_PAD),
                "a picture of {rows} x {cols} has as many tokens"
            );
            for y in 0..rows {
                for x in 0..cols {
                    places.push([next, next + y, next + x]);
                }
            }
            next += rows.max(cols);
            i += (rows * cols) as usize;
        } else {
            places.push([next; 3]);
            next += 1;
            i += 1;
        }
    }
    Ok(places)
}

/// The language model's `turns` for tokens at `places`, `tokens` rows (the padding's not turned): each pair's angle
/// is the place on its axis times the pair's frequency; the cos and sin rounded to bf16 as the model computes them.
pub fn turns(places: &[[u32; 3]], tokens: u32) -> Vec<f32> {
    let pairs = DIM / 2;
    let axis = |pair: u32| {
        if pair < SECTIONS[0] {
            0
        } else if pair < SECTIONS[0] + SECTIONS[1] {
            1
        } else {
            2
        }
    };
    let mut turns = Vec::with_capacity((tokens * DIM) as usize);
    for n in 0..tokens as usize {
        for pair in 0..pairs {
            let Some(place) = places.get(n) else {
                turns.extend([1.0, 0.0]);
                continue;
            };
            // (The frequency in floats, the angle in floats: `inv_freq @ position_ids` in float32.)
            let frequency = (1.0 / THETA.powf(2.0 * pair as f64 / DIM as f64)) as f32;
            let angle = place[axis(pair)] as f32 * frequency;
            turns.extend([from_bf16(to_bf16(angle.cos())), from_bf16(to_bf16(angle.sin()))]);
        }
    }
    turns
}

/// The vision tower for a picture of `rows` x `cols` patches (both even: merged 2 x 2).
#[derive(Clone, Copy, Debug)]
pub struct Vision {
    pub rows: u32,
    pub cols: u32,
}

impl Vision {
    pub fn patches(&self) -> u32 {
        self.rows * self.cols
    }

    /// Merged patches a side.
    pub fn merged(&self) -> (u32, u32) {
        (self.rows / 2, self.cols / 2)
    }

    /// The windows, in the order the tower lays them out: for each, its merged patches (their index in the
    /// picture's row-major order), row by row.
    pub fn windows(&self) -> Vec<Vec<u32>> {
        let (mh, mw) = self.merged();
        let mut windows = Vec::new();
        for wy in 0..mh.div_ceil(WINDOW) {
            for wx in 0..mw.div_ceil(WINDOW) {
                let mut window = Vec::new();
                for y in wy * WINDOW..((wy + 1) * WINDOW).min(mh) {
                    for x in wx * WINDOW..((wx + 1) * WINDOW).min(mw) {
                        window.push(y * mw + x);
                    }
                }
                windows.push(window);
            }
        }
        windows
    }

    /// The merged patches in the tower's order (`get_vision_window_index`).
    pub fn order(&self) -> Vec<u32> {
        self.windows().concat()
    }

    /// The plan. Given before a run: `patches` (`patches()` x `PATCH_HELD`, bf16, in the tower's order: `given`) and
    /// `turns` (a patch's 64 pairs of cos and sin, floats: `turns`). The result is `merged` (a merged patch's 3584
    /// numbers, bf16, in the tower's order: `in_order` puts them back).
    pub fn plan(&self) -> Plan {
        let (w, t) = (V_WIDTH, self.patches());
        let merged = t / 4;
        assert!(merged >= 128, "the merger takes 128 merged patches at a time: 512 patches at least");
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let (q, qkv) = (V_HEADS * HELD, 3 * V_HEADS * HELD);
        // (The windows' attention reads a whole block of 64 queries from each window's start: past the last.)
        let slack = 64;
        let mut p = Plan::new();
        let patches = p.buffer("patches", size(t, PATCH_HELD), Kind::Input);
        let turns = p.buffer("turns", t as u64 * HELD as u64 * 4, Kind::Input);
        let x = p.buffer("x", size(t, w), Kind::Scratch);
        let middle = p.buffer("middle", size(t, w), Kind::Scratch);
        let normed = p.buffer("normed", size(t, w), Kind::Scratch);
        let qkv_buffer = p.buffer("qkv", size(t + slack, qkv), Kind::Scratch);
        p.zeros_from(qkv_buffer, size(t, qkv));
        let attended = p.buffer("attended", size(t + slack, q), Kind::Scratch);
        let both = p.buffer("gate+up", size(t, 2 * V_HIDDEN_HELD), Kind::Scratch);
        let hidden = p.buffer("hidden", size(t, V_HIDDEN_HELD), Kind::Scratch);
        let merger = p.buffer("merger", size(merged, 4 * w), Kind::Scratch);
        let out = p.buffer("merged", size(merged, WIDTH), Kind::Output);

        let weights = p.buffer("visual.patch_embed.held", size(w, PATCH_HELD), Kind::Weight);
        let g = Gemm::new(t, w, PATCH_HELD, BF, tile);
        p.call("patches", g.kernel(), g.groups(), &[(patches, 0), (weights, 0), (x, 0)], flops(&g));
        let norm = RmsNorm { tokens: t, width: w, elem: BF, weights: BF, eps: 1e-6 };
        let rope = QkRope {
            tokens: t,
            heads: V_HEADS,
            dim: HELD,
            stride: qkv,
            q_at: 0,
            k_at: q,
            elem: BF,
            scales: BF,
            eps: 1e-6,
            halves: true,
            side: Side::Both,
            turned: HELD,
            norm: false,
            position: false,
            codes: false,
        };
        let full = Attention {
            heads: V_HEADS,
            tokens: t,
            dim: HELD,
            elem: BF,
            scale: (V_DIM as f32).powf(-0.5),
            stride: qkv,
            q_at: 0,
            k_at: q,
            v_at: 2 * q,
            out_stride: q,
            out_offset: 0,
            threads: 256,
            rows: 64,
            keys: 64,
            narrow: 32,
            bounded: false,
            shift: 0.0,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: false,
            parts: 1,
            walk: 1,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        };
        let windows = self.windows();
        for n in 0..V_BLOCKS {
            let block = format!("visual.blocks.{n}");
            let weight = |p: &mut Plan, name: &str, bytes: u64| p.buffer(&format!("{block}.{name}"), bytes, Kind::Weight);
            let weights = weight(&mut p, "norm1.weight", size(1, w));
            p.call(format!("{n}: norm"), norm.kernel(), norm.groups(), &[(x, 0), (weights, 0), (normed, 0)], 0.0);
            let (weights, bias) = (weight(&mut p, "attn.qkv.held", size(qkv, w)), weight(&mut p, "attn.qkv.bias.held", size(1, qkv)));
            let g = Gemm { bias: true, ..Gemm::new(t, qkv, w, BF, tile) };
            p.call(
                format!("{n}: queries, keys, values"),
                g.kernel(),
                g.groups(),
                &[(normed, 0), (weights, 0), (qkv_buffer, 0), (bias, 0)],
                flops(&g),
            );
            p.call(format!("{n}: RoPE"), rope.kernel(), rope.groups(), &[(qkv_buffer, 0), (turns, 0), (turns, 0), (turns, 0)], 0.0);
            if FULL.contains(&n) {
                let binds = [(qkv_buffer, 0), (qkv_buffer, 0), (qkv_buffer, 0), (attended, 0)];
                p.call(format!("{n}: attention"), full.kernel(), full.groups(), &binds, 4.0 * t as f64 * t as f64 * q as f64);
            } else {
                // Each window's queries see its own keys alone. A window's call reads and writes a block of 64
                // queries from its start, the ones past its end belonging to the next window, which writes them
                // after (the calls run one after another).
                let mut start = 0u32;
                for window in &windows {
                    let len = 4 * window.len() as u32;
                    let a = Attention { tokens: 64, kv_tokens: len, ..full };
                    let (rows, out) = (size(start, qkv), size(start, q));
                    let binds = [(qkv_buffer, rows), (qkv_buffer, rows), (qkv_buffer, rows), (attended, out)];
                    p.call(format!("{n}: a window's attention"), a.kernel(), a.groups(), &binds, 4.0 * 64.0 * len as f64 * q as f64);
                    start += len;
                }
            }
            let (weights, bias) = (weight(&mut p, "attn.proj.held", size(w, q)), weight(&mut p, "attn.proj.bias", size(1, w)));
            let g = Gemm { bias: true, plus: Some(Plus::Start), ..Gemm::new(t, w, q, BF, tile) };
            p.call(
                format!("{n}: attention's layer and sum"),
                g.kernel(),
                g.groups(),
                &[(attended, 0), (weights, 0), (middle, 0), (x, 0), (bias, 0)],
                flops(&g),
            );
            let weights = weight(&mut p, "norm2.weight", size(1, w));
            p.call(format!("{n}: second norm"), norm.kernel(), norm.groups(), &[(middle, 0), (weights, 0), (normed, 0)], 0.0);
            let (weights, bias) =
                (weight(&mut p, "mlp.gate_up.held", size(2 * V_HIDDEN_HELD, w)), weight(&mut p, "mlp.gate_up.bias.held", size(1, 2 * V_HIDDEN_HELD)));
            let g = Gemm { bias: true, ..Gemm::new(t, 2 * V_HIDDEN_HELD, w, BF, tile) };
            p.call(format!("{n}: the MLP's two layers"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (both, 0), (bias, 0)], flops(&g));
            let gated = Gated { tokens: t, width: V_HIDDEN_HELD, stride: 2 * V_HIDDEN_HELD, a_at: 0, out_stride: V_HIDDEN_HELD, out_at: 0, elem: BF };
            p.call(format!("{n}: the MLP's gate"), gated.kernel(), gated.groups(), &[(both, 0), (hidden, 0)], 0.0);
            let (weights, bias) = (weight(&mut p, "mlp.down_proj.held", size(w, V_HIDDEN_HELD)), weight(&mut p, "mlp.down_proj.bias", size(1, w)));
            let g = Gemm { bias: true, plus: Some(Plus::Start), ..Gemm::new(t, w, V_HIDDEN_HELD, BF, tile) };
            p.call(
                format!("{n}: second layer and sum"),
                g.kernel(),
                g.groups(),
                &[(hidden, 0), (weights, 0), (x, 0), (middle, 0), (bias, 0)],
                flops(&g),
            );
        }
        // The merger: a norm, then each merged patch's four patches (one after another in the tower's order) as one
        // row of 5120.
        let weights = p.buffer("visual.merger.ln_q.weight", size(1, w), Kind::Weight);
        p.call("merger: norm", norm.kernel(), norm.groups(), &[(x, 0), (weights, 0), (normed, 0)], 0.0);
        let (weights, bias) = (
            p.buffer("visual.merger.mlp.0.weight", size(4 * w, 4 * w), Kind::Weight),
            p.buffer("visual.merger.mlp.0.bias", size(1, 4 * w), Kind::Weight),
        );
        let g = Gemm { bias: true, gelu: true, ..Gemm::new(merged, 4 * w, 4 * w, BF, tile) };
        p.call("merger: layer and GELU", g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (merger, 0), (bias, 0)], flops(&g));
        let (weights, bias) = (
            p.buffer("visual.merger.mlp.2.weight", size(WIDTH, 4 * w), Kind::Weight),
            p.buffer("visual.merger.mlp.2.bias", size(1, WIDTH), Kind::Weight),
        );
        let g = Gemm { bias: true, ..Gemm::new(merged, WIDTH, 4 * w, BF, tile) };
        p.call("merger: layer", g.kernel(), g.groups(), &[(merger, 0), (weights, 0), (out, 0), (bias, 0)], flops(&g));
        p
    }

    /// The plan's `patches` from a picture (three planes of `14 * rows` x `14 * cols` floats, already normalised):
    /// each patch's colours, rows and columns (the processor's order, one of its two frames), in the tower's order.
    pub fn given(&self, planes: &[f32]) -> Vec<u8> {
        let (h, w) = ((self.rows * PATCH) as usize, (self.cols * PATCH) as usize);
        assert_eq!(planes.len(), 3 * h * w, "three planes of the picture");
        let (_, mw) = self.merged();
        let mut bytes = Vec::with_capacity(size(self.patches(), PATCH_HELD) as usize);
        for m in self.order() {
            let (my, mx) = (m / mw, m % mw);
            for (py, px) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (top, left) = (((2 * my + py) * PATCH) as usize, ((2 * mx + px) * PATCH) as usize);
                for c in 0..3 {
                    for y in 0..PATCH as usize {
                        for x in 0..PATCH as usize {
                            bytes.extend(to_bf16(planes[(c * h + top + y) * w + left + x]).to_le_bytes());
                        }
                    }
                }
                bytes.resize(bytes.len() + 2 * (PATCH_HELD - PATCH_NUMBERS) as usize, 0);
            }
        }
        bytes
    }

    /// The plan's `turns`: a patch's row turns its first 20 pairs and its column the next 20 (by the frequencies
    /// of a head of 40, base 10 000), the held head's other 24 pairs not at all.
    pub fn turns(&self) -> Vec<f32> {
        let (_, mw) = self.merged();
        let mut turns = Vec::with_capacity((self.patches() * HELD) as usize);
        for m in self.order() {
            let (my, mx) = (m / mw, m % mw);
            for (py, px) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (row, col) = ((2 * my + py) as f32, (2 * mx + px) as f32);
                for pair in 0..HELD / 2 {
                    let angle = match pair {
                        0..20 => row * (1.0 / 10000f64.powf(2.0 * pair as f64 / 40.0)) as f32,
                        20..40 => col * (1.0 / 10000f64.powf(2.0 * (pair - 20) as f64 / 40.0)) as f32,
                        _ => 0.0,
                    };
                    turns.extend([angle.cos(), angle.sin()]);
                }
            }
        }
        turns
    }

    /// The merged patches' rows of the plan's `merged`, put back in the picture's order (row after row).
    pub fn in_order(&self, merged: &[u8]) -> Vec<u8> {
        let row = WIDTH as usize * 2;
        let mut out = vec![0u8; merged.len()];
        for (at, m) in self.order().into_iter().enumerate() {
            out[m as usize * row..][..row].copy_from_slice(&merged[at * row..][..row]);
        }
        out
    }
}

/// The vision tower's weights from the text encoder's files: the norms' and the merger's as the files hold them;
/// the patches' layer with its two frames summed; the queries', keys' and values' layer with each head of 80 held
/// as one of 128 (`HELD`), and the attention's layer reading them so; the MLP's layers held 3456 wide.
pub fn vision_weights(gpu: &Gpu, loaded: &Loaded, files: &[WeightFile]) -> Result<Duration> {
    let start = Instant::now();
    let floats = |name: &str| -> Result<(Vec<f32>, Vec<u64>)> {
        let file = files.iter().find(|f| f.get(name).is_some()).with_context(|| format!("the text encoder has no tensor named {name}"))?;
        let tensor = file.get(name).context("a tensor")?;
        let bytes = file.bytes(name)?;
        let numbers = match tensor.dtype {
            Dtype::BF16 => bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect(),
            Dtype::F32 => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            _ => bail!("{name} is {}, the text encoder's file holds bf16", tensor.dtype.name()),
        };
        Ok((numbers, tensor.shape.clone()))
    };
    let held = |numbers: &[f32]| -> Vec<u8> { numbers.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect() };
    // Where number `i` of a head of 80 is in a head of 128.
    let place = |i: u32| if i < V_DIM / 2 { i } else { i - V_DIM / 2 + HELD / 2 };
    for space in loaded.plan.buffers.iter().filter(|b| b.kind == Kind::Weight) {
        let name = space.name.as_str();
        let bytes = if let Some(block) = name.strip_suffix(".attn.qkv.held") {
            let (numbers, _) = floats(&format!("{block}.attn.qkv.weight"))?;
            let w = V_WIDTH as usize;
            let mut out = vec![0f32; (3 * V_HEADS * HELD) as usize * w];
            for row in 0..(3 * V_HEADS * V_DIM) {
                let (head, i) = (row / V_DIM, row % V_DIM);
                let to = (head * HELD + place(i)) as usize;
                out[to * w..][..w].copy_from_slice(&numbers[row as usize * w..][..w]);
            }
            held(&out)
        } else if let Some(block) = name.strip_suffix(".attn.qkv.bias.held") {
            let (numbers, _) = floats(&format!("{block}.attn.qkv.bias"))?;
            let mut out = vec![0f32; (3 * V_HEADS * HELD) as usize];
            for (row, v) in numbers.iter().enumerate() {
                let (head, i) = (row as u32 / V_DIM, row as u32 % V_DIM);
                out[(head * HELD + place(i)) as usize] = *v;
            }
            held(&out)
        } else if let Some(block) = name.strip_suffix(".attn.proj.held") {
            let (numbers, _) = floats(&format!("{block}.attn.proj.weight"))?;
            let (ins, held_ins) = ((V_HEADS * V_DIM) as usize, (V_HEADS * HELD) as usize);
            let mut out = vec![0f32; V_WIDTH as usize * held_ins];
            for o in 0..V_WIDTH as usize {
                for c in 0..ins as u32 {
                    let (head, i) = (c / V_DIM, c % V_DIM);
                    out[o * held_ins + (head * HELD + place(i)) as usize] = numbers[o * ins + c as usize];
                }
            }
            held(&out)
        } else if let Some(block) = name.strip_suffix(".mlp.gate_up.held") {
            let w = V_WIDTH as usize;
            let mut out = vec![0f32; 2 * V_HIDDEN_HELD as usize * w];
            for (part, layer) in ["gate_proj", "up_proj"].into_iter().enumerate() {
                let (numbers, _) = floats(&format!("{block}.mlp.{layer}.weight"))?;
                out[part * V_HIDDEN_HELD as usize * w..][..numbers.len()].copy_from_slice(&numbers);
            }
            held(&out)
        } else if let Some(block) = name.strip_suffix(".mlp.gate_up.bias.held") {
            let mut out = vec![0f32; 2 * V_HIDDEN_HELD as usize];
            for (part, layer) in ["gate_proj", "up_proj"].into_iter().enumerate() {
                let (numbers, _) = floats(&format!("{block}.mlp.{layer}.bias"))?;
                out[part * V_HIDDEN_HELD as usize..][..numbers.len()].copy_from_slice(&numbers);
            }
            held(&out)
        } else if let Some(block) = name.strip_suffix(".mlp.down_proj.held") {
            let (numbers, _) = floats(&format!("{block}.mlp.down_proj.weight"))?;
            let (ins, held_ins) = (V_HIDDEN as usize, V_HIDDEN_HELD as usize);
            let mut out = vec![0f32; V_WIDTH as usize * held_ins];
            for o in 0..V_WIDTH as usize {
                out[o * held_ins..][..ins].copy_from_slice(&numbers[o * ins..][..ins]);
            }
            held(&out)
        } else if name == "visual.patch_embed.held" {
            // [1280][3][2][14][14]: the two frames are the same picture, so their weights are summed.
            let (numbers, _) = floats("visual.patch_embed.proj.weight")?;
            let window = (PATCH * PATCH) as usize;
            let mut out = vec![0f32; (V_WIDTH * PATCH_HELD) as usize];
            for o in 0..V_WIDTH as usize {
                for c in 0..3 {
                    for k in 0..window {
                        let at = |frame: usize| ((o * 3 + c) * 2 + frame) * window + k;
                        out[o * PATCH_HELD as usize + c * window + k] = numbers[at(0)] + numbers[at(1)];
                    }
                }
            }
            held(&out)
        } else {
            held(&floats(name)?.0)
        };
        if bytes.len() as u64 != space.bytes {
            bail!("{name} holds {} bytes once converted, the model expects {}", bytes.len(), space.bytes);
        }
        gpu.fill(loaded, name, &bytes)?;
    }
    Ok(start.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_s_tokens_are_placed_on_its_rows_and_columns() {
        let ids = [1, VISION_START, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, VISION_END, 7];
        let places = positions(&ids, &[(2, 3)]).unwrap();
        assert_eq!(places[..2], [[0; 3], [1; 3]]);
        assert_eq!(places[2..8], [[2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4]]);
        // After the picture: its start plus its longer side.
        assert_eq!(places[8..], [[5; 3], [6; 3]]);
        let turns = turns(&places, 128);
        assert_eq!(turns.len(), 128 * 128);
        // Pair 16 of the fourth token (a row's) turns by the row (2), pair 40 by the column (3).
        let at = |token: usize, pair: usize| turns[token * 128 + 2 * pair];
        let f = |pair: u32| (1.0 / THETA.powf(2.0 * pair as f64 / 128.0)) as f32;
        assert_eq!(at(3, 16), from_bf16(to_bf16((2.0 * f(16)).cos())));
        assert_eq!(at(3, 40), from_bf16(to_bf16((3.0 * f(40)).cos())));
        assert_eq!((turns[127 * 128], turns[127 * 128 + 1]), (1.0, 0.0));
    }

    #[test]
    fn windows_are_4_x_4_merged_patches_row_by_row() {
        // 28 x 28 patches: 14 x 14 merged, windows of 4, 4, 4 and 2 a side.
        let v = Vision { rows: 28, cols: 28 };
        let windows = v.windows();
        assert_eq!(windows.len(), 16);
        assert_eq!(windows[0][..5], [0, 1, 2, 3, 14]);
        assert_eq!(windows[3], [12, 13, 26, 27, 40, 41, 54, 55]);
        assert_eq!(windows.iter().map(Vec::len).sum::<usize>(), 196);
        let order = v.order();
        let merged: Vec<u8> = order.iter().flat_map(|m| std::iter::repeat_n(*m as u8, 2 * WIDTH as usize)).collect();
        let back = v.in_order(&merged);
        assert_eq!((back[0], back[2 * WIDTH as usize * 15]), (0, 15));
    }

    #[test]
    fn the_plans_read_every_weight_once() {
        let lm = Language { tokens: 256 }.plan();
        let layer = 2 * (2 * 3584 + (3584 + 2 * 512) * 3584 + (3584 + 2 * 512) + 3584 * 3584 + 3 * 18944 * 3584) as u64;
        assert_eq!(lm.bytes(Kind::Weight), 28 * layer + 2 * 3584);
        let vision = Vision { rows: 28, cols: 28 }.plan();
        let weights = vision.buffers.iter().filter(|b| b.kind == Kind::Weight).count();
        assert_eq!(weights, 1 + 32 * 10 + 5);
        // A window's attention: the 12 windows of 4 x 4 and the 4 smaller ones, in the 28 windowed blocks.
        assert_eq!(vision.calls.iter().filter(|c| c.label.ends_with("a window's attention")).count(), 28 * 16);
    }

    #[test]
    fn patches_are_given_in_the_tower_s_order() {
        let v = Vision { rows: 4, cols: 4 };
        let (h, w) = (56usize, 56usize);
        let planes: Vec<f32> = (0..3 * h * w).map(|i| if i == 14 * w + 28 { 1.0 } else { 0.0 }).collect();
        let bytes = v.given(&planes);
        // Pixel (14, 28) of red: patch (1, 2), the second merged patch's bottom left, its first number.
        let at = (4 + 2) * PATCH_HELD as usize * 2;
        assert_eq!(from_bf16(u16::from_le_bytes([bytes[at], bytes[at + 1]])), 1.0);
    }
}
