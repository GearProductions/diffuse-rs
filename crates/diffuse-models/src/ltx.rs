//! LTX-2.5 (Lightricks' video and audio model, 22B, distilled), written from its makers' code (`ltx-core` of
//! Lightricks/LTX-2 at c3a7efb1) and the published weight files (`Lightricks/LTX-2.5` at 69ecadd4).
//!
//! This part: what the transformer reads of a prompt. Gemma 4's 49 states of each token (`gemma4`) are each
//! normed by their root mean square (no weights), laid side by side (188 160 numbers a token) and projected twice:
//! to 4096 numbers for the video, 2048 for the audio (`text_embedding_projection`, each scaled first by the square
//! root of its width over Gemma's). Each goes through a connector (`*_embeddings_connector`): the prompt's rows
//! first and every row after them, to 1024, a learnt register (row `p`, register `p % 128`); then 8 blocks
//! (attention over all 1024 rows, gated by head, LTX's split RoPE at places 0 to 1023; a GELU MLP), each half
//! normed before (no weights) and added; a last norm.

use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{HeadGates, NormRope, NormTo, Registers};

use crate::gemma4::Gemma4;

/// The frequencies of LTX's RoPE: `n` of them, `pi / 2` times `theta` to the powers 0 to 1 spaced evenly, in
/// doubles then rounded to floats (`generate_freq_grid_np`).
pub fn frequencies(theta: f64, n: usize) -> Vec<f32> {
    let step = 1.0 / (n - 1) as f64;
    (0..n)
        .map(|k| {
            let power = if k == n - 1 { 1.0 } else { k as f64 * step };
            (theta.powf(power) * std::f64::consts::PI / 2.0) as f32
        })
        .collect()
}

/// A split RoPE's turns for tokens at fractional places (each token's `axes` places, each its position over the
/// axis' largest): for each token, `inner / 2` pairs of cosine and sine, head after head as `NormRope` reads them.
/// Pair `g` is the identity below the padding (`inner / 2` less the angles there are), and otherwise frequency `k`
/// on axis `a` (`g - pad = k * axes + a`), its angle `frequency * (2 * place - 1)` in floats, cos and sin rounded to
/// bf16 as the reference rounds them.
pub fn split_turns(places: &[f32], axes: usize, inner: usize, theta: f64) -> Vec<f32> {
    let n = inner / (2 * axes);
    let pad = inner / 2 - n * axes;
    let omega = frequencies(theta, n);
    let round = |v: f32| crate::flux2::from_bf16(crate::flux2::to_bf16(v));
    let mut turns = Vec::with_capacity(places.len() / axes * inner);
    for token in places.chunks(axes) {
        for g in 0..inner / 2 {
            if g < pad {
                turns.extend([1.0, 0.0]);
                continue;
            }
            let (k, a) = ((g - pad) / axes, (g - pad) % axes);
            let angle = omega[k] * (token[a] * 2.0 - 1.0);
            turns.extend([round(angle.cos()), round(angle.sin())]);
        }
    }
    turns
}

/// One of the two connectors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Connector {
    pub width: u32,
    pub heads: u32,
    pub dim: u32,
    pub hidden: u32,
    pub name: &'static str,
    /// What the features are multiplied by before their projection: the square root of the width over Gemma's.
    pub scale: f32,
}

impl Connector {
    pub const VIDEO: Connector = Connector { width: 4096, heads: 32, dim: 128, hidden: 16384, name: "video", scale: 1.032_795_6 };
    pub const AUDIO: Connector = Connector { width: 2048, heads: 32, dim: 64, hidden: 8192, name: "audio", scale: 0.730_296_74 };
    pub const BLOCKS: u32 = 8;
    pub const REGISTERS: u32 = 128;
    /// The rows a connector runs on, whatever the prompt's length.
    pub const ROWS: u32 = 1024;
    pub const THETA: f64 = 10_000.0;
    /// The largest place of its RoPE.
    pub const MAX_PLACE: f32 = 4096.0;

    fn prefix(&self) -> String {
        format!("model.diffusion_model.{}_embeddings_connector", self.name)
    }

    /// Its RoPE's turns at places 0 to 1023.
    pub fn turns(&self) -> Vec<f32> {
        let places: Vec<f32> = (0..Self::ROWS).map(|p| p as f32 / Self::MAX_PLACE).collect();
        split_turns(&places, 1, self.width as usize, Self::THETA)
    }

    /// The projection's weights with their columns brought into the plan's order: the file's column `d * 49 + l`
    /// (channel `d` of state `l`) becomes column `l * 3840 + d`, as each token's 49 states lie one after another.
    /// `weights` are the file's bf16 bytes (`width` rows of 188 160).
    pub fn features_weights(&self, weights: &[u8], threads: usize) -> Vec<u8> {
        let (states, gemma) = (Gemma4::STATES as usize, Gemma4::WIDTH as usize);
        let k = states * gemma;
        let rows = self.width as usize;
        assert_eq!(weights.len(), rows * k * 2, "the projection is {rows} rows of {k}");
        let mut out = vec![0u8; weights.len()];
        let per = rows.div_ceil(threads.max(1));
        std::thread::scope(|s| {
            for (chunk, first) in out.chunks_mut(per * k * 2).zip((0..).step_by(per)) {
                s.spawn(move || {
                    for (r, row) in chunk.chunks_mut(k * 2).enumerate() {
                        let from = &weights[(first + r) * k * 2..][..k * 2];
                        for l in 0..states {
                            for d in 0..gemma {
                                let (to, at) = ((l * gemma + d) * 2, (d * states + l) * 2);
                                row[to..to + 2].copy_from_slice(&from[at..at + 2]);
                            }
                        }
                    }
                });
            }
        });
        out
    }
}

/// The prompt's way to the transformer: the features of Gemma's states and both connectors, for prompts of up to
/// `tokens` rows of states (a multiple of 128).
#[derive(Clone, Copy, Debug)]
pub struct PromptPath {
    pub tokens: u32,
}

impl PromptPath {
    /// The plan. Given before a run: `states` (tokens x 49 x 3840, bf16: `TextEncoder::states`, rows past the
    /// prompt anything), `prompt` (one unsigned integer: the prompt's tokens), `turns.video` and `turns.audio`
    /// (`Connector::turns`), and once, `features.video` and `features.audio` (`Connector::features_weights`) and
    /// `features.video.scales` / `features.audio.scales` (the connector's `scale`, one float an output). The results
    /// are `video` (1024 x 4096, bf16) and `audio` (1024 x 2048).
    pub fn plan(&self) -> Plan {
        let t = self.tokens;
        assert!(t.is_multiple_of(128) && t <= Connector::ROWS, "the prompt's rows are taken 128 at a time, up to 1024");
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let size = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64;
        let (gemma, states_n) = (Gemma4::WIDTH, Gemma4::STATES);
        let k = gemma * states_n;
        let rows = Connector::ROWS;

        let mut p = Plan::new();
        let states = p.buffer("states", size(t, k), Kind::Input);
        let prompt = p.buffer("prompt", 4, Kind::Input);
        // Each state of each token normed alone, in place.
        let norm = NormTo { tokens: t * states_n, width: gemma, elem: bf, weights: None, eps: 1e-6, times: 1.0, out_stride: gemma, out_at: 0 };
        p.call("the states, normed", norm.kernel(), norm.groups(), &[(states, 0), (states, 0)], 0.0);

        let widest = Connector::VIDEO;
        let normed = p.buffer("normed", size(rows, widest.width), Kind::Scratch);
        let qkv = p.buffer("qkv", size(rows, 3 * widest.width), Kind::Scratch);
        let attended = p.buffer("attended", size(rows, widest.width), Kind::Scratch);
        let middle = p.buffer("middle", size(rows, widest.width), Kind::Scratch);
        let hidden = p.buffer("hidden", size(rows, widest.hidden), Kind::Scratch);
        for c in [Connector::VIDEO, Connector::AUDIO] {
            let (w, name, prefix) = (c.width, c.name, c.prefix());
            let stream = p.buffer(&format!("{name}.stream"), size(rows, w), Kind::Scratch);
            let weights = p.buffer(&format!("features.{name}"), size(w, k), Kind::Input);
            let scales = p.buffer(&format!("features.{name}.scales"), w as u64 * 4, Kind::Input);
            let bias = p.buffer(&format!("text_embedding_projection.{name}_aggregate_embed.bias"), size(1, w), Kind::Weight);
            let g = Gemm { bias: true, scales: true, ..Gemm::new(t, w, k, bf, tile) };
            p.call(format!("{name}: features"), g.kernel(), g.groups(), &[(states, 0), (weights, 0), (stream, 0), (bias, 0), (scales, 0)], flops(&g));
            let registers = p.buffer(&format!("{prefix}.learnable_registers"), size(Connector::REGISTERS, w), Kind::Weight);
            let fill = Registers { tokens: rows, width: w, registers: Connector::REGISTERS, elem: bf };
            p.call(format!("{name}: registers"), fill.kernel(), fill.groups(), &[(registers, 0), (prompt, 0), (stream, 0)], 0.0);

            let turns = p.buffer(&format!("turns.{name}"), rows as u64 * w as u64 * 4, Kind::Input);
            let plain = NormTo { tokens: rows, width: w, elem: bf, weights: None, eps: 1e-6, times: 1.0, out_stride: w, out_at: 0 };
            let attention = Attention {
                heads: c.heads,
                tokens: rows,
                dim: c.dim,
                elem: bf,
                scale: 1.0 / (c.dim as f32).sqrt(),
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
                limit: false,
                parts: 1,
                walk: 1,
                kv_tokens: 0,
                kv_stride: 0,
                int8: false,
            };
            let attention_flops = 4.0 * rows as f64 * rows as f64 * w as f64;
            for b in 0..Connector::BLOCKS {
                let block = format!("{prefix}.transformer_1d_blocks.{b}");
                let at = |part: &str| format!("{block}.{part}");
                p.call(format!("{name} {b}: norm"), plain.kernel(), plain.groups(), &[(stream, 0), (normed, 0)], 0.0);
                let parts = ["to_q", "to_k", "to_v"].map(|x| at(&format!("attn1.{x}.weight")));
                let weights = p.weights(&at("attn1.qkv"), &parts, size(3 * w, w));
                let parts = ["to_q", "to_k", "to_v"].map(|x| at(&format!("attn1.{x}.bias")));
                let bias = p.weights(&at("attn1.qkv.bias"), &parts, size(1, 3 * w));
                let g = Gemm { bias: true, ..Gemm::new(rows, 3 * w, w, bf, tile) };
                p.call(
                    format!("{name} {b}: queries, keys, values"),
                    g.kernel(),
                    g.groups(),
                    &[(normed, 0), (weights, 0), (qkv, 0), (bias, 0)],
                    flops(&g),
                );
                for (side, from) in [("q", 0), ("k", w)] {
                    let rope =
                        NormRope { tokens: rows, width: w, dim: c.dim, stride: 3 * w, at: from, elem: bf, weights: bf, eps: 1e-6, turns: true };
                    let scale = p.buffer(&at(&format!("attn1.{side}_norm.weight")), size(1, w), Kind::Weight);
                    p.call(format!("{name} {b}: {side}, norm and RoPE"), rope.kernel(), rope.groups(), &[(qkv, 0), (scale, 0), (turns, 0)], 0.0);
                }
                let binds = [(qkv, 0), (qkv, 0), (qkv, 0), (attended, 0)];
                p.call(format!("{name} {b}: attention"), attention.kernel(), attention.groups(), &binds, attention_flops);
                let gates = HeadGates { tokens: rows, width: w, heads: c.heads, dim: c.dim, elem: bf };
                let (gw, gb) = (
                    p.buffer(&at("attn1.to_gate_logits.weight"), size(c.heads, w), Kind::Weight),
                    p.buffer(&at("attn1.to_gate_logits.bias"), size(1, c.heads), Kind::Weight),
                );
                p.call(format!("{name} {b}: heads' gates"), gates.kernel(), gates.groups(), &[(normed, 0), (gw, 0), (gb, 0), (attended, 0)], 0.0);
                let (weights, bias) = (
                    p.buffer(&at("attn1.to_out.0.weight"), size(w, w), Kind::Weight),
                    p.buffer(&at("attn1.to_out.0.bias"), size(1, w), Kind::Weight),
                );
                let g = Gemm { bias: true, plus: Some(Plus::Start), ..Gemm::new(rows, w, w, bf, tile) };
                let binds = [(attended, 0), (weights, 0), (middle, 0), (stream, 0), (bias, 0)];
                p.call(format!("{name} {b}: attention's layer and sum"), g.kernel(), g.groups(), &binds, flops(&g));

                p.call(format!("{name} {b}: second norm"), plain.kernel(), plain.groups(), &[(middle, 0), (normed, 0)], 0.0);
                let (weights, bias) = (
                    p.buffer(&at("ff.net.0.proj.weight"), size(c.hidden, w), Kind::Weight),
                    p.buffer(&at("ff.net.0.proj.bias"), size(1, c.hidden), Kind::Weight),
                );
                let g = Gemm { bias: true, gelu: true, tanh: true, ..Gemm::new(rows, c.hidden, w, bf, tile) };
                p.call(format!("{name} {b}: the MLP"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (hidden, 0), (bias, 0)], flops(&g));
                let (weights, bias) =
                    (p.buffer(&at("ff.net.2.weight"), size(w, c.hidden), Kind::Weight), p.buffer(&at("ff.net.2.bias"), size(1, w), Kind::Weight));
                let g = Gemm { bias: true, plus: Some(Plus::Start), ..Gemm::new(rows, w, c.hidden, bf, tile) };
                let binds = [(hidden, 0), (weights, 0), (stream, 0), (middle, 0), (bias, 0)];
                p.call(format!("{name} {b}: second layer and sum"), g.kernel(), g.groups(), &binds, flops(&g));
            }
            let out = p.buffer(name, size(rows, w), Kind::Output);
            p.call(format!("{name}: last norm"), plain.kernel(), plain.groups(), &[(stream, 0), (out, 0)], 0.0);
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequencies_run_from_a_quarter_turn_to_theta_times_it() {
        let f = frequencies(10_000.0, 2048);
        assert_eq!(f[0], std::f32::consts::FRAC_PI_2);
        assert_eq!(f[2047], (10_000.0 * std::f64::consts::PI / 2.0) as f32);
        assert!(f.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn split_turns_pad_with_the_identity_and_lay_heads_one_after_another() {
        // Three axes over 4096 numbers: 682 frequencies an axis, 2 pairs of padding first.
        let turns = split_turns(&[0.5, 0.25, 0.75], 3, 4096, 10_000.0);
        assert_eq!(turns.len(), 4096);
        assert_eq!(&turns[..4], &[1.0, 0.0, 1.0, 0.0]);
        // Pair 2 is frequency 0 on the first axis, at place 0.5: angle 0.
        assert_eq!(&turns[4..6], &[1.0, 0.0]);
        // Pair 3 is frequency 0 on the second axis, at 0.25: angle -pi/4.
        let c = crate::flux2::from_bf16(crate::flux2::to_bf16((-std::f32::consts::FRAC_PI_4).cos()));
        assert_eq!(turns[6], c);
    }

    #[test]
    fn the_prompt_path_reads_both_projections_biases_and_connectors() {
        let plan = PromptPath { tokens: 128 }.plan();
        // The norm; for each connector its features and registers, 8 blocks of 10 calls, a last norm.
        assert_eq!(plan.calls.len(), 1 + 2 * (2 + 8 * 10 + 1));
        let block = |w: u64, h: u64| 3 * w * w + 3 * w + 2 * w + 32 * w + 32 + w * w + w + 2 * w * h + h + w;
        let weights = 2 * (4096 + 2048 + 128 * 4096 + 128 * 2048 + 8 * (block(4096, 16384) + block(2048, 8192)));
        assert_eq!(plan.bytes(Kind::Weight), weights);
    }
}
