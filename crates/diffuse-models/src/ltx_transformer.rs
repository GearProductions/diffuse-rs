//! LTX-2.5's transformer (`ltx-core`'s `LTXModel` with its `BasicAVTransformerBlock`s), written from its makers'
//! code and the weight file: 48 blocks over two streams of tokens, the video's (4096 numbers a token, 32 heads of
//! 128) and the audio's (2048, 32 heads of 64).
//!
//! A block, each step's input normed (root mean square, no weights) and modulated by the timestep (`* (1 + scale) +
//! shift`), each result gated by the timestep and added to its stream:
//! - video self-attention (LTX's split RoPE over time, rows and columns), then text cross-attention (the prompt's
//!   1024 rows of context modulated too); the same for the audio (RoPE over time);
//! - audio to video and video to audio cross-attention, both from the streams as they were before either (RoPE
//!   over time on both sides);
//! - the feed-forward of each (GELU, tanh approximation; the video's without biases).
//!
//! Every attention normalises its queries and keys across all heads with learnt weights, and gates each head's
//! result by `2 sigmoid` of a product of its input. The timestep's vectors come from eight small MLPs of the
//! noise level; each block adds them to tables of its own.
//!
//! The products' weights are held in 8 bits (`gemm::pack_int8`, a scale for each 128 numbers of a row, made from
//! the bf16 file when it loads) and widened to bf16 just before each product (`Widen8`): 22 GB of weights in 11.
//! Measured on this model's layers, the 8-bit products are 0.6 to 1.3 % (rms) from the bf16 ones
//! (`scripts/reference/ltx_quant_error.py`).
//!
//! Without audio (`audio` 0, the makers' runs with no audio modality, as their HDR IC-LoRA pipeline makes), the
//! blocks are the video's alone: self-attention, text cross-attention and feed-forward, no crossing.
//!
//! An IC-LoRA (video to video) adds two things. Its layers' weights are the model's plus `B A` (rank-`r` factors,
//! the strength folded into `B`), added into the widened weights just before each product as the makers fuse them
//! (`ltx-core`'s `loader/lora.py`). And the reference video's clean latent comes after the generated tokens as
//! tokens of its own (`VideoConditionByReferenceLatent`): at the generated tokens' places, without the first
//! frame's vector, attended to by every token and through the whole block, but at a timestep of their own (the
//! step's times `1 - strength`, 0 at full strength) in the rows of the modulation that the makers take per token
//! (the block's own 9, the crossing's scales and shifts, the output's), and with their velocity unused.

use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling, Widen8};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{AdaRows, HeadGates, Modulate, NormBy, NormRope};

use crate::flux2::{from_bf16, to_bf16};
use crate::ltx::split_turns;

const PREFIX: &str = "model.diffusion_model";
const VIDEO: u32 = 4096;
const AUDIO: u32 = 2048;
const HEADS: u32 = 32;
const CHANNELS: u32 = 128;
const CONTEXT: u32 = 1024;
/// Rows of each stream's modulation a step: 9 of the block's own, 2 of the prompt's, 4 of the cross-attention's,
/// its gate, then the timestep's vector twice (the output's shift and scale).
const MODULATION: u32 = 18;
/// Of them, the rows each block adds its tables to.
const BLOCK_ROWS: u32 = 16;

/// The transformer laid out for one size of video and audio, and a stage of so many steps.
#[derive(Clone, Copy, Debug)]
pub struct Transformer {
    /// The video's latent: frames, rows and columns (the pixels' over 8, 32 and 32).
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
    /// The audio's latent frames (25 a second); 0 for video alone.
    pub audio: u32,
    /// The noise levels the stage samples at: rows of the timestep's vectors, made once a stage.
    pub steps: u32,
    /// The products' weights in 8 bits, a scale for each `group` numbers of a row (`GROUP`, or 32 for the closest);
    /// 0 for bf16 as the file holds them.
    pub group: u32,
    /// Products kept in bf16 when the rest are in 8 bits: those whose buffer name contains one of these.
    pub exact: &'static [&'static str],
    /// Whether the video's tokens are followed by as many tokens of a reference video (an IC-LoRA's).
    pub reference: bool,
    /// A LoRA's layers (`transformer_blocks.0.attn1.to_q`), merged into their weights before each product, and its
    /// rank.
    pub lora: Lora,
}

/// A LoRA's layers and rank, as the plan holds it: each layer's `B` (its outputs x rank, the strength folded in)
/// and `A` transposed (its inputs x rank), both bf16, given before a run as `{layer}.lora_b` and `{layer}.lora_a`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lora {
    pub layers: &'static [&'static str],
    pub rank: u32,
}

/// Which buffers' bindings each step moves, and by how many bytes a step.
pub struct Shifts {
    pub names: Vec<&'static str>,
    pub bytes: Vec<u64>,
}

impl Transformer {
    pub const BLOCKS: u32 = 48;
    /// Numbers of a row that share one scale, in the 8-bit weights as they are made by default.
    pub const GROUP: u32 = 128;
    pub const THETA: f64 = 10_000.0;

    pub fn video_tokens(&self) -> u32 {
        self.frames * self.rows * self.cols
    }

    /// The video's tokens and the reference's after them.
    pub fn sequence(&self) -> u32 {
        self.video_tokens() * if self.reference { 2 } else { 1 }
    }

    /// Rows the plan runs on: the tokens to a multiple of 128 (the rows after them are seen by no token).
    pub fn video_rows(&self) -> u32 {
        self.sequence().next_multiple_of(128)
    }

    /// Rows of the timestep's vectors: a step's, then with a reference as many again of the reference's.
    pub fn levels(&self) -> u32 {
        self.steps * if self.reference { 2 } else { 1 }
    }

    pub fn audio_rows(&self) -> u32 {
        self.audio.next_multiple_of(128)
    }

    /// The streams a block runs: the video's, and the audio's if there is audio.
    pub fn streams(&self) -> usize {
        if self.audio == 0 { 1 } else { 2 }
    }

    /// The video tokens' places as the makers compute them (`VideoLatentTools`, `get_pixel_coords` with the
    /// causal fix, middles of each token's span): time in seconds over 20, rows and columns in pixels over 2048.
    pub fn video_places(&self, fps: f32) -> Vec<[f32; 3]> {
        self.video_places_at(0, fps)
    }

    /// The places of a tile of this size whose first frame is latent frame `first` of a longer video: the makers'
    /// places of those tokens, moved so that the tile's start is 0 on every axis (`VideoModalityTilingHelper` with
    /// `normalize_positions`). Spans of rows and columns move with their tile, so only the time differs from a video
    /// of the tile's size, and it is the same for every `first` after 0 (each latent frame after the first spans 8
    /// of the video's frames) but for the rounding of the floats, which is the makers'.
    pub fn video_places_at(&self, first: u32, fps: f32) -> Vec<[f32; 3]> {
        let span = |f: u32| (((8 * f + 1) as i64 - 8).max(0) as f32 / fps, (8 * f + 1) as f32 / fps);
        let origin = span(first).0;
        let mut places = Vec::with_capacity(self.video_tokens() as usize);
        for f in first..first + self.frames {
            let (start, end) = span(f);
            let t = ((start - origin) + (end - origin)) / 2.0 / 20.0;
            for i in 0..self.rows {
                let h = (32 * i) as f32 + 16.0;
                for j in 0..self.cols {
                    let w = (32 * j) as f32 + 16.0;
                    places.push([t, h / 2048.0, w / 2048.0]);
                }
            }
        }
        places
    }

    /// The audio tokens' places (`AudioPatchifier`, causal): the middle of each latent frame's span of seconds,
    /// over 20.
    pub fn audio_places(&self) -> Vec<f32> {
        let seconds = |n: u32| -> f32 {
            let mel = ((n * 4) as i64 + 1 - 4).max(0) as f32;
            mel * 160.0 / 16000.0
        };
        (0..self.audio).map(|n| (seconds(n) + seconds(n + 1)) / 2.0 / 20.0).collect()
    }

    /// The plan's turns: `turns.video` (self-attention, three axes over 4096), `turns.video_cross` (time only, over
    /// 2048), `turns.audio` (time, over 2048; the audio's side of the cross-attention too), each to its rows (the
    /// padding turns by nothing).
    pub fn turns(&self, fps: f32) -> [Vec<f32>; 3] {
        self.turns_at(0, fps)
    }

    /// The turns of a tile whose first frame is latent frame `first` (`video_places_at`).
    pub fn turns_at(&self, first: u32, fps: f32) -> [Vec<f32>; 3] {
        let places = self.video_places_at(first, fps);
        let pad = |mut turns: Vec<f32>, rows: u32, width: u32| {
            turns.extend(std::iter::repeat_n([1.0f32, 0.0], ((rows * width / 2) as usize).saturating_sub(turns.len() / 2)).flatten());
            turns
        };
        // (A reference's tokens at its own places, which are the video's: its latent is the video's size.)
        let copies = if self.reference { 2 } else { 1 };
        let all: Vec<f32> = (0..copies).flat_map(|_| places.iter().flatten().copied()).collect();
        let time: Vec<f32> = (0..copies).flat_map(|_| places.iter().map(|p| p[0])).collect();
        [
            pad(split_turns(&all, 3, VIDEO as usize, Self::THETA), self.video_rows(), VIDEO),
            pad(split_turns(&time, 1, AUDIO as usize, Self::THETA), self.video_rows(), AUDIO),
            pad(split_turns(&self.audio_places(), 1, AUDIO as usize, Self::THETA), self.audio_rows(), AUDIO),
        ]
    }

    /// The plan's `time.input`: for each noise level, the sines of its timestep (1000 times it), 256 numbers, cos
    /// first, rounded to bf16 as the model takes them; rows to 128. With a reference, the stage's levels then the
    /// reference's timestep at each (`levels()` rows).
    pub fn time_input(sigmas: &[f32]) -> Vec<u8> {
        assert!(sigmas.len() <= 128, "at most 128 noise levels a stage");
        let mut out = Vec::with_capacity(128 * 256 * 2);
        let exponent = -(10000f64.ln() as f32);
        for &sigma in sigmas {
            let t = sigma * 1000.0;
            let angles: Vec<f32> = (0..128).map(|i| t * (exponent * i as f32 / 128.0).exp()).collect();
            for a in &angles {
                out.extend(to_bf16((*a as f64).cos() as f32).to_le_bytes());
            }
            for a in &angles {
                out.extend(to_bf16((*a as f64).sin() as f32).to_le_bytes());
            }
        }
        out.resize(128 * 256 * 2, 0);
        out
    }

    /// The plan's `start.video`: the learnt vector of the first frame's place (`keyframes_abs_pos_embedding`) on
    /// the first frame's tokens, zeros elsewhere.
    pub fn video_start(&self, keyframe: &[u8]) -> Vec<u8> {
        self.video_start_at(0, keyframe)
    }

    /// The `start.video` of a tile whose first frame is latent frame `first`: the vector only on the video's own
    /// first frame (the one latent frame made from a single frame), so in no tile that starts after it (the makers
    /// slice their `keyframes_mask`, made for the whole video, to each tile).
    pub fn video_start_at(&self, first: u32, keyframe: &[u8]) -> Vec<u8> {
        let row = VIDEO as usize * 2;
        assert_eq!(keyframe.len(), row, "the keyframe's vector is 4096 bf16");
        let mut out = vec![0u8; self.video_rows() as usize * row];
        let marked = if first == 0 { self.rows * self.cols } else { 0 };
        for t in 0..marked as usize {
            out[t * row..(t + 1) * row].copy_from_slice(keyframe);
        }
        out
    }

    /// The plan's `counts`: the video's tokens (a reference's included), then 16 bytes in, the audio's.
    pub fn counts(&self) -> Vec<u8> {
        let mut out = vec![0u8; 32];
        out[..4].copy_from_slice(&self.sequence().to_le_bytes());
        out[16..20].copy_from_slice(&self.audio.to_le_bytes());
        out
    }

    /// How a step's pass reads its own rows of the modulation.
    pub fn shifts(&self) -> Shifts {
        let block = |w: u32| (Self::BLOCKS * BLOCK_ROWS * w) as u64 * 2;
        let mut shifts = Shifts { names: vec!["ada.video", "ada.video_out"], bytes: vec![block(VIDEO), 2 * VIDEO as u64 * 2] };
        if self.streams() == 2 {
            shifts.names.extend(["ada.audio", "ada.audio_out"]);
            shifts.bytes.extend([block(AUDIO), 2 * AUDIO as u64 * 2]);
        }
        shifts
    }

    /// The calls that make the timestep's vectors for every step (run once a stage, before the passes); the rest
    /// of the plan is one pass.
    pub fn preparing(&self) -> usize {
        // 8 modules of 3 products (2 without audio: the crossings' are not made), the stream's own with the
        // output's vector twice more; two tables' sums a stream.
        let streams = self.streams();
        let modules = if streams == 2 { 8 * 3 } else { 2 * 3 };
        modules + streams * 2 + streams * 2
    }

    /// The multiply-adds of a pass, doubled (a LoRA's merges left out).
    pub fn flops(&self) -> f64 {
        let (tv, ta, c) = (self.sequence() as f64, self.audio as f64, CONTEXT as f64);
        let (v, a) = (VIDEO as f64, AUDIO as f64);
        // (The crossings' products, with audio.)
        let crossing = if self.audio == 0 { 0.0 } else { v * a + a * v + v * a + 2.0 * a * v };
        let video = tv * (4.0 * v * v + 2.0 * v * v + 2.0 * 4.0 * v * v + crossing) + c * 2.0 * v * v;
        let audio = ta * (4.0 * a * a + 2.0 * a * a + 2.0 * 4.0 * a * a + a * a + a * a + 2.0 * a * a + a * v) + c * 2.0 * a * a;
        let attention = 4.0 * (tv * tv * v + tv * c * v + ta * ta * a + ta * c * a + 2.0 * tv * ta * a);
        Self::BLOCKS as f64 * (2.0 * (video + audio) + attention)
    }

    /// The plan. Given once: `context.video` (1024 x 4096 bf16), `context.audio` (1024 x 2048), `turns.video`,
    /// `turns.video_cross`, `turns.audio` (`Transformer::turns`), `start.video` (`Transformer::video_start`),
    /// `counts` (`Transformer::counts`), a LoRA's factors; once a stage, `time.input`
    /// (`Transformer::time_input`); before each pass, `latent.video` (rows x 128 bf16: the video's, then a
    /// reference's) and `latent.audio`. Each pass leaves `velocity.video` and `velocity.audio` (rows x 128 bf16). The
    /// first `preparing()` calls make the timestep's vectors; a pass runs the rest with `shifts()` times its step.
    pub fn plan(&self) -> Plan {
        // (Without audio its buffers are a block of rows that no call reads.)
        let (tv, ta) = (self.video_rows(), self.audio_rows().max(128));
        let streams = self.streams();
        assert!(self.levels() >= 1 && self.levels() <= 128, "1 to 128 levels a stage, a reference's included");
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let size = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64;
        let name = |s: &str| format!("{PREFIX}.{s}");

        let mut p = Plan::new();
        let latent = [p.buffer("latent.video", size(tv, CHANNELS), Kind::Input), p.buffer("latent.audio", size(ta, CHANNELS), Kind::Input)];
        let context = [p.buffer("context.video", size(CONTEXT, VIDEO), Kind::Input), p.buffer("context.audio", size(CONTEXT, AUDIO), Kind::Input)];
        let turns_video = p.buffer("turns.video", tv as u64 * VIDEO as u64 * 4, Kind::Input);
        let turns_cross = p.buffer("turns.video_cross", tv as u64 * AUDIO as u64 * 4, Kind::Input);
        let turns_audio = p.buffer("turns.audio", ta as u64 * AUDIO as u64 * 4, Kind::Input);
        let start_video = p.buffer("start.video", size(tv, VIDEO), Kind::Input);
        // (The audio's count 16 bytes in: a binding starts on 16 bytes.)
        let counts = p.buffer("counts", 32, Kind::Input);
        let time_input = p.buffer("time.input", size(128, 256), Kind::Input);
        let velocity = [p.buffer("velocity.video", size(tv, CHANNELS), Kind::Output), p.buffer("velocity.audio", size(ta, CHANNELS), Kind::Output)];

        // The widest product's weights, widened from 8 bits or with a LoRA's added.
        let lora = self.lora;
        let wide = (self.group != 0 || lora.rank != 0).then(|| p.buffer("wide", 16384 * 4096 * 2, Kind::Scratch));
        // A product's weights: the file's tensors one after another, in 8 bits (codes and scales given before a
        // run, widened into `wide` by a call just before the product) or as they are; then each part a LoRA has
        // plus its `B A`, into `wide`.
        let (group, exact) = (self.group, self.exact);
        let product = |p: &mut Plan, label: &str, buffer: &str, parts: &[String], n: u32, k: u32| -> usize {
            let held = if group == 0 || exact.iter().any(|e| buffer.contains(e)) {
                p.weights(buffer, parts, size(n, k))
            } else {
                let codes = p.buffer(&format!("{buffer}.codes"), n as u64 * k as u64, Kind::Input);
                p.buffers[codes].parts = parts.to_vec();
                let scales = p.buffer(&format!("{buffer}.scales"), (n * k / group) as u64 * 4, Kind::Input);
                let widen = Widen8 { n, k, group };
                let wide = wide.expect("the 8-bit plan has its widening buffer");
                p.call(format!("{label}: widened"), widen.kernel(), widen.groups(), &[(codes, 0), (scales, 0), (wide, 0)], 0.0);
                wide
            };
            let layers: Vec<&str> = parts
                .iter()
                .map(|x| x.strip_prefix(PREFIX).and_then(|l| l.strip_prefix('.')).and_then(|l| l.strip_suffix(".weight")).unwrap_or(x))
                .collect();
            let merged: Vec<bool> = layers.iter().map(|l| lora.layers.contains(l)).collect();
            if !merged.contains(&true) {
                return held;
            }
            let wide = wide.expect("a LoRA's plan has its widening buffer");
            // (From weights held as they are, into `wide`: then every part of the product must be merged, or the
            // others would not be there.)
            assert!(held == wide || !merged.contains(&false), "{buffer}: a LoRA has some of a product's parts, and its weights are not widened");
            let (each, r) = (n / parts.len() as u32, lora.rank);
            for (j, layer) in layers.iter().enumerate().filter(|(j, _)| merged[*j]) {
                let b = p.buffer(&format!("{layer}.lora_b"), size(each, r), Kind::Input);
                let a = p.buffer(&format!("{layer}.lora_a"), size(k, r), Kind::Input);
                // (In place in `wide`: its rows and columns are multiples of a block's.)
                let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(each, k, r, bf, tile) };
                let at = j as u64 * size(each, k);
                p.call(format!("{label}: {layer}, the LoRA's"), g.kernel(), g.groups(), &[(b, 0), (a, 0), (wide, at), (held, at)], flops(&g));
            }
            wide
        };

        // The timestep's vectors: for each module, `linear_1` and SiLU, `linear_2` (the vector itself, kept by the
        // two the output reads) and SiLU, `linear` into its rows of the stream's modulation.
        let modulation = [
            p.buffer("modulation.video", size(128, MODULATION * VIDEO), Kind::Scratch),
            p.buffer("modulation.audio", size(128, MODULATION * AUDIO), Kind::Scratch),
        ];
        let hidden_time = p.buffer("time.hidden", size(128, VIDEO), Kind::Scratch);
        let silu_time = p.buffer("time.silu", size(128, VIDEO), Kind::Scratch);
        let modules: [(&str, usize, u32, u32, u32, bool); 8] = [
            ("adaln_single", 0, VIDEO, 9, 0, true),
            ("prompt_adaln_single", 0, VIDEO, 2, 9, false),
            ("av_ca_video_scale_shift_adaln_single", 0, VIDEO, 4, 11, false),
            ("av_ca_a2v_gate_adaln_single", 0, VIDEO, 1, 15, false),
            ("audio_adaln_single", 1, AUDIO, 9, 0, true),
            ("audio_prompt_adaln_single", 1, AUDIO, 2, 9, false),
            ("av_ca_audio_scale_shift_adaln_single", 1, AUDIO, 4, 11, false),
            ("av_ca_v2a_gate_adaln_single", 1, AUDIO, 1, 15, false),
        ];
        // (Without audio, the video's own two: its crossing's rows are not read.)
        for (module, stream, w, rows, at, output) in modules.into_iter().filter(|m| streams == 2 || m.1 == 0 && !m.0.starts_with("av_ca")) {
            let weight = |p: &mut Plan, part: &str, bytes: u64| p.buffer(&name(&format!("{module}.{part}")), bytes, Kind::Weight);
            let (w1, b1) = (
                weight(&mut p, "emb.timestep_embedder.linear_1.weight", size(w, 256)),
                weight(&mut p, "emb.timestep_embedder.linear_1.bias", size(1, w)),
            );
            let g = Gemm { bias: true, silu: true, ..Gemm::new(128, w, 256, bf, tile) };
            p.call(format!("{module}: first layer"), g.kernel(), g.groups(), &[(time_input, 0), (w1, 0), (hidden_time, 0), (b1, 0)], flops(&g));
            let (w2, b2) = (
                weight(&mut p, "emb.timestep_embedder.linear_2.weight", size(w, w)),
                weight(&mut p, "emb.timestep_embedder.linear_2.bias", size(1, w)),
            );
            if output {
                for twice in [16, 17] {
                    let g = Gemm { bias: true, out_stride: MODULATION * w, out_at: twice * w, ..Gemm::new(128, w, w, bf, tile) };
                    let binds = [(hidden_time, 0), (w2, 0), (modulation[stream], 0), (b2, 0)];
                    p.call(format!("{module}: the timestep's vector"), g.kernel(), g.groups(), &binds, flops(&g));
                }
            }
            let g = Gemm { bias: true, silu: true, ..Gemm::new(128, w, w, bf, tile) };
            p.call(format!("{module}: second layer"), g.kernel(), g.groups(), &[(hidden_time, 0), (w2, 0), (silu_time, 0), (b2, 0)], flops(&g));
            let (w3, b3) = (weight(&mut p, "linear.weight", size(rows * w, w)), weight(&mut p, "linear.bias", size(1, rows * w)));
            let g = Gemm { bias: true, out_stride: MODULATION * w, out_at: at * w, ..Gemm::new(128, rows * w, w, bf, tile) };
            p.call(format!("{module}: its vectors"), g.kernel(), g.groups(), &[(silu_time, 0), (w3, 0), (modulation[stream], 0), (b3, 0)], flops(&g));
        }
        // Each block's tables plus the step's vectors, for every step; the output's the same.
        let mut ada = [0usize; 2];
        let mut ada_out = [0usize; 2];
        for (stream, (w, label)) in [(VIDEO, "video"), (AUDIO, "audio")].into_iter().enumerate().take(streams) {
            let parts: Vec<String> = (0..Self::BLOCKS)
                .flat_map(|b| {
                    let table = |t: &str| name(&format!("transformer_blocks.{b}.{t}"));
                    if stream == 0 {
                        [table("scale_shift_table"), table("prompt_scale_shift_table"), table("scale_shift_table_a2v_ca_video")]
                    } else {
                        [table("audio_scale_shift_table"), table("audio_prompt_scale_shift_table"), table("scale_shift_table_a2v_ca_audio")]
                    }
                })
                .collect();
            let tables = p.weights(&format!("tables.{label}"), &parts, (Self::BLOCKS * BLOCK_ROWS * w) as u64 * 4);
            ada[stream] = p.buffer(&format!("ada.{label}"), size(self.levels(), Self::BLOCKS * BLOCK_ROWS * w), Kind::Scratch);
            let rows = AdaRows { tables: Self::BLOCKS, steps: self.levels(), width: BLOCK_ROWS * w, stride: MODULATION * w, at: 0, elem: bf };
            p.call(
                format!("{label}: the blocks' modulation"),
                rows.kernel(),
                rows.groups(),
                &[(tables, 0), (modulation[stream], 0), (ada[stream], 0)],
                0.0,
            );
            let table = p.buffer(&name(if stream == 0 { "scale_shift_table" } else { "audio_scale_shift_table" }), (2 * w) as u64 * 4, Kind::Weight);
            ada_out[stream] = p.buffer(&format!("ada.{label}_out"), size(self.levels(), 2 * w), Kind::Scratch);
            let rows = AdaRows { tables: 1, steps: self.levels(), width: 2 * w, stride: MODULATION * w, at: 16 * w, elem: bf };
            p.call(
                format!("{label}: the output's modulation"),
                rows.kernel(),
                rows.groups(),
                &[(table, 0), (modulation[stream], 0), (ada_out[stream], 0)],
                0.0,
            );
        }
        debug_assert_eq!(p.calls.len(), self.preparing());

        // The pass. The streams, a block's modulated inputs, queries, keys and values, the attention's results,
        // the feed-forward's hidden numbers.
        let stream = [p.buffer("stream.video", size(tv, VIDEO), Kind::Scratch), p.buffer("stream.audio", size(ta, AUDIO), Kind::Scratch)];
        let normed = [p.buffer("normed.video", size(tv, VIDEO), Kind::Scratch), p.buffer("normed.audio", size(ta, AUDIO), Kind::Scratch)];
        let normed2 = [p.buffer("normed2.video", size(tv, VIDEO), Kind::Scratch), p.buffer("normed2.audio", size(ta, AUDIO), Kind::Scratch)];
        let qkv = [p.buffer("qkv.video", size(tv, 3 * VIDEO), Kind::Scratch), p.buffer("qkv.audio", size(ta, 3 * AUDIO), Kind::Scratch)];
        let attended = [p.buffer("attended.video", size(tv, VIDEO), Kind::Scratch), p.buffer("attended.audio", size(ta, AUDIO), Kind::Scratch)];
        let context_mod =
            [p.buffer("context_mod.video", size(CONTEXT, VIDEO), Kind::Scratch), p.buffer("context_mod.audio", size(CONTEXT, AUDIO), Kind::Scratch)];
        let context_kv = [
            p.buffer("context_kv.video", size(CONTEXT, 2 * VIDEO), Kind::Scratch),
            p.buffer("context_kv.audio", size(CONTEXT, 2 * AUDIO), Kind::Scratch),
        ];
        let hidden = [p.buffer("hidden.video", size(tv, 4 * VIDEO), Kind::Scratch), p.buffer("hidden.audio", size(ta, 4 * AUDIO), Kind::Scratch)];
        let cross_q = [p.buffer("cross_q.video", size(tv, AUDIO), Kind::Scratch), p.buffer("cross_q.audio", size(ta, AUDIO), Kind::Scratch)];
        let cross_kv =
            [p.buffer("cross_kv.video", size(tv, 2 * AUDIO), Kind::Scratch), p.buffer("cross_kv.audio", size(ta, 2 * AUDIO), Kind::Scratch)];
        let cross_out = [p.buffer("cross_out.video", size(tv, AUDIO), Kind::Scratch), p.buffer("cross_out.audio", size(ta, AUDIO), Kind::Scratch)];
        let rows_of = [tv, ta];
        let width = [VIDEO, AUDIO];
        let dim = [VIDEO / HEADS, AUDIO / HEADS];
        let label = ["video", "audio"];
        // The bytes of a block's row of a stream's modulation.
        let ada_at = |s: usize, b: u32, row: u32| ((b * BLOCK_ROWS + row) * width[s]) as u64 * 2;
        let row_bytes = |s: usize| width[s] as u64 * 2;

        // Into the streams: the latents' layer (and the first frame's place, on the video).
        let patchify = ["patchify_proj", "audio_patchify_proj"];
        for s in 0..streams {
            let (w, b) = (
                p.buffer(&name(&format!("{}.weight", patchify[s])), size(width[s], CHANNELS), Kind::Weight),
                p.buffer(&name(&format!("{}.bias", patchify[s])), size(1, width[s]), Kind::Weight),
            );
            let g = Gemm { bias: true, plus: (s == 0).then_some(Plus::Start), ..Gemm::new(rows_of[s], width[s], CHANNELS, bf, tile) };
            let mut binds = vec![(latent[s], 0), (w, 0), (stream[s], 0)];
            if s == 0 {
                binds.push((start_video, 0));
            }
            binds.push((b, 0));
            p.call(format!("{}: into the stream", label[s]), g.kernel(), g.groups(), &binds, flops(&g));
        }

        let attention = |heads_dim: u32, tokens: u32, kv_tokens: u32, stride: u32, kv_stride: u32, k_at: u32, v_at: u32, out_stride: u32| Attention {
            heads: HEADS,
            tokens,
            dim: heads_dim,
            elem: bf,
            scale: 1.0 / (heads_dim as f32).sqrt(),
            stride,
            q_at: 0,
            k_at,
            v_at,
            out_stride,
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
            kv_tokens,
            kv_stride,
            int8: false,
        };
        let modulate = |norm: NormBy, tokens: u32, width: u32| Modulate { tokens, width, elem: bf, norm, eps: 1e-6, split: None };
        // The video's reference tokens read their rows of the modulation a stage's steps further (the blocks', and
        // the output's).
        let reference = self.reference;
        let split = |s: usize, per_level: u32| (s == 0 && reference).then(|| (self.video_tokens(), self.steps * per_level));
        let block_split = |s: usize| split(s, Self::BLOCKS * BLOCK_ROWS * width[s]);
        // A gated layer's sum into its stream: the product of `input` by `weights` with its bias, times the gate
        // at `gate_row` of the block's modulation, added in place.
        for b in 0..Self::BLOCKS {
            let block = |part: &str| name(&format!("transformer_blocks.{b}.{part}"));
            let weight = |p: &mut Plan, part: &str, bytes: u64| p.buffer(&block(part), bytes, Kind::Weight);
            let biases = |p: &mut Plan, label: &str, parts: &[&str], n: u32| {
                let parts: Vec<String> = parts.iter().map(|x| block(x)).collect();
                p.weights(&block(label), &parts, size(1, n))
            };

            // Each stream's self-attention, then its text cross-attention.
            for s in 0..streams {
                let (w, t, d, l) = (width[s], rows_of[s], dim[s], label[s]);
                let attn = if s == 0 { "attn1" } else { "audio_attn1" };
                let turns = if s == 0 { turns_video } else { turns_audio };
                let m = Modulate { split: block_split(s), ..modulate(NormBy::Rms, t, w) };
                let binds = [(stream[s], 0), (ada[s], ada_at(s, b, 1)), (ada[s], ada_at(s, b, 0)), (normed[s], 0)];
                p.call(format!("{b} {l}: norm"), m.kernel(), m.groups(), &binds, 0.0);
                let parts = ["to_q", "to_k", "to_v"].map(|x| block(&format!("{attn}.{x}.weight")));
                let weights = product(&mut p, &format!("{b} {l}"), &block(&format!("{attn}.qkv")), &parts, 3 * w, w);
                let bias = biases(
                    &mut p,
                    &format!("{attn}.qkv.bias"),
                    &[&format!("{attn}.to_q.bias"), &format!("{attn}.to_k.bias"), &format!("{attn}.to_v.bias")],
                    3 * w,
                );
                let g = Gemm { bias: true, ..Gemm::new(t, 3 * w, w, bf, tile) };
                p.call(
                    format!("{b} {l}: queries, keys, values"),
                    g.kernel(),
                    g.groups(),
                    &[(normed[s], 0), (weights, 0), (qkv[s], 0), (bias, 0)],
                    flops(&g),
                );
                for (side, at) in [("q", 0), ("k", w)] {
                    let rope = NormRope { tokens: t, width: w, dim: d, stride: 3 * w, at, elem: bf, weights: bf, eps: 1e-6, turns: true };
                    let scale = weight(&mut p, &format!("{attn}.{side}_norm.weight"), size(1, w));
                    p.call(format!("{b} {l}: {side}, norm and RoPE"), rope.kernel(), rope.groups(), &[(qkv[s], 0), (scale, 0), (turns, 0)], 0.0);
                }
                let a = attention(d, t, 0, 3 * w, 0, w, 2 * w, w);
                let count = (counts, 16 * s as u64);
                p.call(
                    format!("{b} {l}: attention"),
                    a.kernel(),
                    a.groups(),
                    &[(qkv[s], 0), (qkv[s], 0), (qkv[s], 0), (attended[s], 0), count],
                    4.0 * t as f64 * t as f64 * w as f64,
                );
                let gates = HeadGates { tokens: t, width: w, heads: HEADS, dim: d, elem: bf };
                let (gw, gb) = (
                    weight(&mut p, &format!("{attn}.to_gate_logits.weight"), size(HEADS, w)),
                    weight(&mut p, &format!("{attn}.to_gate_logits.bias"), size(1, HEADS)),
                );
                p.call(format!("{b} {l}: heads' gates"), gates.kernel(), gates.groups(), &[(normed[s], 0), (gw, 0), (gb, 0), (attended[s], 0)], 0.0);
                let weights = product(
                    &mut p,
                    &format!("{b} {l}"),
                    &block(&format!("{attn}.to_out.0.weight")),
                    &[block(&format!("{attn}.to_out.0.weight"))],
                    w,
                    w,
                );
                let bias = weight(&mut p, &format!("{attn}.to_out.0.bias"), size(1, w));
                let g = Gemm { bias: true, plus: Some(Plus::Gated(0)), split: block_split(s), ..Gemm::new(t, w, w, bf, tile) };
                let binds = [(attended[s], 0), (weights, 0), (stream[s], 0), (stream[s], 0), (ada[s], ada_at(s, b, 2)), (bias, 0)];
                p.call(format!("{b} {l}: attention's layer, gated"), g.kernel(), g.groups(), &binds, flops(&g));

                // The text: queries of the stream modulated (rows 6, 7), keys and values of the context modulated
                // by the prompt's rows (9, 10), no RoPE; gated by row 8.
                let attn = if s == 0 { "attn2" } else { "audio_attn2" };
                let binds = [(stream[s], 0), (ada[s], ada_at(s, b, 7)), (ada[s], ada_at(s, b, 6)), (normed[s], 0)];
                p.call(format!("{b} {l}: text, norm"), m.kernel(), m.groups(), &binds, 0.0);
                let weights =
                    product(&mut p, &format!("{b} {l} text"), &block(&format!("{attn}.to_q.weight")), &[block(&format!("{attn}.to_q.weight"))], w, w);
                let bias = weight(&mut p, &format!("{attn}.to_q.bias"), size(1, w));
                let g = Gemm { bias: true, ..Gemm::new(t, w, w, bf, tile) };
                p.call(
                    format!("{b} {l}: text, queries"),
                    g.kernel(),
                    g.groups(),
                    &[(normed[s], 0), (weights, 0), (attended[s], 0), (bias, 0)],
                    flops(&g),
                );
                let cm = modulate(NormBy::None, CONTEXT, w);
                let binds = [(context[s], 0), (ada[s], ada_at(s, b, 10)), (ada[s], ada_at(s, b, 9)), (context_mod[s], 0)];
                p.call(format!("{b} {l}: the prompt, modulated"), cm.kernel(), cm.groups(), &binds, 0.0);
                let parts = ["to_k", "to_v"].map(|x| block(&format!("{attn}.{x}.weight")));
                let weights = product(&mut p, &format!("{b} {l} text"), &block(&format!("{attn}.kv")), &parts, 2 * w, w);
                let bias = biases(&mut p, &format!("{attn}.kv.bias"), &[&format!("{attn}.to_k.bias"), &format!("{attn}.to_v.bias")], 2 * w);
                let g = Gemm { bias: true, ..Gemm::new(CONTEXT, 2 * w, w, bf, tile) };
                p.call(
                    format!("{b} {l}: text, keys and values"),
                    g.kernel(),
                    g.groups(),
                    &[(context_mod[s], 0), (weights, 0), (context_kv[s], 0), (bias, 0)],
                    flops(&g),
                );
                let q_norm = NormRope { tokens: t, width: w, dim: d, stride: w, at: 0, elem: bf, weights: bf, eps: 1e-6, turns: false };
                let scale = weight(&mut p, &format!("{attn}.q_norm.weight"), size(1, w));
                p.call(format!("{b} {l}: text, queries' norm"), q_norm.kernel(), q_norm.groups(), &[(attended[s], 0), (scale, 0)], 0.0);
                let k_norm = NormRope { tokens: CONTEXT, stride: 2 * w, ..q_norm };
                let scale = weight(&mut p, &format!("{attn}.k_norm.weight"), size(1, w));
                p.call(format!("{b} {l}: text, keys' norm"), k_norm.kernel(), k_norm.groups(), &[(context_kv[s], 0), (scale, 0)], 0.0);
                let a = Attention { limit: false, ..attention(d, t, CONTEXT, w, 2 * w, 0, w, w) };
                let binds = [(attended[s], 0), (context_kv[s], 0), (context_kv[s], 0), (qkv[s], 0)];
                p.call(format!("{b} {l}: text, attention"), a.kernel(), a.groups(), &binds, 4.0 * t as f64 * CONTEXT as f64 * w as f64);
                let (gw, gb) = (
                    weight(&mut p, &format!("{attn}.to_gate_logits.weight"), size(HEADS, w)),
                    weight(&mut p, &format!("{attn}.to_gate_logits.bias"), size(1, HEADS)),
                );
                p.call(format!("{b} {l}: text, heads' gates"), gates.kernel(), gates.groups(), &[(normed[s], 0), (gw, 0), (gb, 0), (qkv[s], 0)], 0.0);
                let weights = product(
                    &mut p,
                    &format!("{b} {l} text"),
                    &block(&format!("{attn}.to_out.0.weight")),
                    &[block(&format!("{attn}.to_out.0.weight"))],
                    w,
                    w,
                );
                let bias = weight(&mut p, &format!("{attn}.to_out.0.bias"), size(1, w));
                let g = Gemm { bias: true, plus: Some(Plus::Gated(0)), split: block_split(s), ..Gemm::new(t, w, w, bf, tile) };
                let binds = [(qkv[s], 0), (weights, 0), (stream[s], 0), (stream[s], 0), (ada[s], ada_at(s, b, 8)), (bias, 0)];
                p.call(format!("{b} {l}: text, layer, gated"), g.kernel(), g.groups(), &binds, flops(&g));
            }

            // Audio to video and video to audio, both from the streams as they are now. Each stream's inputs:
            // rows 11, 12 (scale, shift) as the audio-to-video side, rows 13, 14 as the video-to-audio side.
            for s in 0..2 * (streams - 1) {
                let m = Modulate { split: block_split(s), ..modulate(NormBy::Rms, rows_of[s], width[s]) };
                let binds = [(stream[s], 0), (ada[s], ada_at(s, b, 11)), (ada[s], ada_at(s, b, 12)), (normed[s], 0)];
                p.call(format!("{b} {}: audio to video, norm", label[s]), m.kernel(), m.groups(), &binds, 0.0);
                let binds = [(stream[s], 0), (ada[s], ada_at(s, b, 13)), (ada[s], ada_at(s, b, 14)), (normed2[s], 0)];
                p.call(format!("{b} {}: video to audio, norm", label[s]), m.kernel(), m.groups(), &binds, 0.0);
            }
            // (query stream, key stream, module, the query side's inputs, the key side's, the queries' turns, the
            // keys').
            let crossings = [
                (0usize, 1usize, "audio_to_video_attn", normed[0], normed[1], turns_cross, turns_audio),
                (1, 0, "video_to_audio_attn", normed2[1], normed2[0], turns_audio, turns_cross),
            ];
            for (q, k, attn, q_in, kv_in, q_turns, k_turns) in crossings.into_iter().take(2 * (streams - 1)) {
                let (tq, tk, l) = (rows_of[q], rows_of[k], label[q]);
                let weights = product(
                    &mut p,
                    &format!("{b} {l} cross"),
                    &block(&format!("{attn}.to_q.weight")),
                    &[block(&format!("{attn}.to_q.weight"))],
                    AUDIO,
                    width[q],
                );
                let bias = weight(&mut p, &format!("{attn}.to_q.bias"), size(1, AUDIO));
                let g = Gemm { bias: true, ..Gemm::new(tq, AUDIO, width[q], bf, tile) };
                p.call(format!("{b} {l}: cross, queries"), g.kernel(), g.groups(), &[(q_in, 0), (weights, 0), (cross_q[q], 0), (bias, 0)], flops(&g));
                let parts = ["to_k", "to_v"].map(|x| block(&format!("{attn}.{x}.weight")));
                let weights = product(&mut p, &format!("{b} {l} cross"), &block(&format!("{attn}.kv")), &parts, 2 * AUDIO, width[k]);
                let bias = biases(&mut p, &format!("{attn}.kv.bias"), &[&format!("{attn}.to_k.bias"), &format!("{attn}.to_v.bias")], 2 * AUDIO);
                let g = Gemm { bias: true, ..Gemm::new(tk, 2 * AUDIO, width[k], bf, tile) };
                p.call(
                    format!("{b} {l}: cross, keys and values"),
                    g.kernel(),
                    g.groups(),
                    &[(kv_in, 0), (weights, 0), (cross_kv[k], 0), (bias, 0)],
                    flops(&g),
                );
                let q_rope =
                    NormRope { tokens: tq, width: AUDIO, dim: AUDIO / HEADS, stride: AUDIO, at: 0, elem: bf, weights: bf, eps: 1e-6, turns: true };
                let scale = weight(&mut p, &format!("{attn}.q_norm.weight"), size(1, AUDIO));
                p.call(
                    format!("{b} {l}: cross, queries' norm and RoPE"),
                    q_rope.kernel(),
                    q_rope.groups(),
                    &[(cross_q[q], 0), (scale, 0), (q_turns, 0)],
                    0.0,
                );
                let k_rope = NormRope { tokens: tk, stride: 2 * AUDIO, ..q_rope };
                let scale = weight(&mut p, &format!("{attn}.k_norm.weight"), size(1, AUDIO));
                p.call(
                    format!("{b} {l}: cross, keys' norm and RoPE"),
                    k_rope.kernel(),
                    k_rope.groups(),
                    &[(cross_kv[k], 0), (scale, 0), (k_turns, 0)],
                    0.0,
                );
                let a = attention(AUDIO / HEADS, tq, tk, AUDIO, 2 * AUDIO, 0, AUDIO, AUDIO);
                let count = (counts, 16 * k as u64);
                let binds = [(cross_q[q], 0), (cross_kv[k], 0), (cross_kv[k], 0), (cross_out[q], 0), count];
                p.call(format!("{b} {l}: cross, attention"), a.kernel(), a.groups(), &binds, 4.0 * tq as f64 * tk as f64 * AUDIO as f64);
                let gates = HeadGates { tokens: tq, width: width[q], heads: HEADS, dim: AUDIO / HEADS, elem: bf };
                let (gw, gb) = (
                    weight(&mut p, &format!("{attn}.to_gate_logits.weight"), size(HEADS, width[q])),
                    weight(&mut p, &format!("{attn}.to_gate_logits.bias"), size(1, HEADS)),
                );
                p.call(
                    format!("{b} {l}: cross, heads' gates"),
                    gates.kernel(),
                    gates.groups(),
                    &[(q_in, 0), (gw, 0), (gb, 0), (cross_out[q], 0)],
                    0.0,
                );
                // (Written beside the stream, not into it: the other crossing still reads the stream as it was.)
                let weights = product(
                    &mut p,
                    &format!("{b} {l} cross"),
                    &block(&format!("{attn}.to_out.0.weight")),
                    &[block(&format!("{attn}.to_out.0.weight"))],
                    width[q],
                    AUDIO,
                );
                let bias = weight(&mut p, &format!("{attn}.to_out.0.bias"), size(1, width[q]));
                let g = Gemm { bias: true, plus: Some(Plus::Gated(0)), ..Gemm::new(tq, width[q], AUDIO, bf, tile) };
                let binds = [(cross_out[q], 0), (weights, 0), (attended[q], 0), (stream[q], 0), (ada[q], ada_at(q, b, 15)), (bias, 0)];
                p.call(format!("{b} {l}: cross, layer, gated"), g.kernel(), g.groups(), &binds, flops(&g));
            }

            // Each stream's feed-forward (rows 3, 4 in, row 5 its gate), from the stream the crossing made (the
            // stream itself without audio).
            for s in 0..streams {
                let (w, t, l) = (width[s], rows_of[s], label[s]);
                let crossed = if streams == 2 { attended[s] } else { stream[s] };
                let ff = if s == 0 { "ff" } else { "audio_ff" };
                let m = Modulate { split: block_split(s), ..modulate(NormBy::Rms, t, w) };
                let binds = [(crossed, 0), (ada[s], ada_at(s, b, 4)), (ada[s], ada_at(s, b, 3)), (normed[s], 0)];
                p.call(format!("{b} {l}: feed-forward, norm"), m.kernel(), m.groups(), &binds, 0.0);
                let weights = product(
                    &mut p,
                    &format!("{b} {l} ff"),
                    &block(&format!("{ff}.net.0.proj.weight")),
                    &[block(&format!("{ff}.net.0.proj.weight"))],
                    4 * w,
                    w,
                );
                let mut g = Gemm { gelu: true, tanh: true, ..Gemm::new(t, 4 * w, w, bf, tile) };
                let mut binds = vec![(normed[s], 0), (weights, 0), (hidden[s], 0)];
                if s == 1 {
                    g.bias = true;
                    binds.push((weight(&mut p, &format!("{ff}.net.0.proj.bias"), size(1, 4 * w)), 0));
                }
                p.call(format!("{b} {l}: feed-forward"), g.kernel(), g.groups(), &binds, flops(&g));
                let weights =
                    product(&mut p, &format!("{b} {l} ff"), &block(&format!("{ff}.net.2.weight")), &[block(&format!("{ff}.net.2.weight"))], w, 4 * w);
                let mut g = Gemm { plus: Some(Plus::Gated(0)), split: block_split(s), ..Gemm::new(t, w, 4 * w, bf, tile) };
                let mut binds = vec![(hidden[s], 0), (weights, 0), (stream[s], 0), (crossed, 0), (ada[s], ada_at(s, b, 5))];
                if s == 1 {
                    g.bias = true;
                    binds.push((weight(&mut p, &format!("{ff}.net.2.bias"), size(1, w)), 0));
                }
                p.call(format!("{b} {l}: feed-forward's layer, gated"), g.kernel(), g.groups(), &binds, flops(&g));
            }
        }

        // Out: a layer norm modulated by the output's rows (shift, then scale) and the last layer.
        let proj = ["proj_out", "audio_proj_out"];
        for s in 0..streams {
            let m = Modulate { split: split(s, 2 * width[s]), ..modulate(NormBy::Layer, rows_of[s], width[s]) };
            let binds = [(stream[s], 0), (ada_out[s], row_bytes(s)), (ada_out[s], 0), (normed[s], 0)];
            p.call(format!("{}: the last norm", label[s]), m.kernel(), m.groups(), &binds, 0.0);
            let (w, b) = (
                p.buffer(&name(&format!("{}.weight", proj[s])), size(CHANNELS, width[s]), Kind::Weight),
                p.buffer(&name(&format!("{}.bias", proj[s])), size(1, CHANNELS), Kind::Weight),
            );
            let g = Gemm { bias: true, ..Gemm::new(rows_of[s], CHANNELS, width[s], bf, tile) };
            p.call(format!("{}: velocity", label[s]), g.kernel(), g.groups(), &[(normed[s], 0), (w, 0), (velocity[s], 0), (b, 0)], flops(&g));
        }
        p
    }

    /// The denoised latents of a pass, as the reference makes them: `x - v * sigma` in floats, rounded to bf16.
    pub fn denoised(latent: &[u8], velocity: &[u8], sigma: f32) -> Vec<u8> {
        latent
            .as_chunks::<2>()
            .0
            .iter()
            .zip(velocity.as_chunks::<2>().0)
            .flat_map(|(x, v)| {
                let (x, v) = (from_bf16(u16::from_le_bytes(*x)), from_bf16(u16::from_le_bytes(*v)));
                to_bf16(x - v * sigma).to_le_bytes()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_s_places_start_at_zero_and_only_the_first_frame_is_marked() {
        let t = Transformer {
            frames: 2,
            rows: 1,
            cols: 2,
            audio: 1,
            steps: 1,
            group: Transformer::GROUP,
            exact: &[],
            reference: false,
            lora: Lora::default(),
        };
        // From frame 0, a tile is the video of its size; from frame 3, its frames span 0..8 and 8..16 of the video's.
        assert_eq!(t.video_places_at(0, 24.0), t.video_places(24.0));
        let later = t.video_places_at(3, 24.0);
        assert!((later[0][0] - 4.0 / 24.0 / 20.0).abs() < 1e-7 && (later[2][0] - 12.0 / 24.0 / 20.0).abs() < 1e-7, "{later:?}");
        assert!(later.iter().zip(t.video_places_at(7, 24.0)).all(|(a, b)| (a[0] - b[0]).abs() < 1e-7 && a[1..] == b[1..]));
        let key = vec![1u8; 4096 * 2];
        assert!(t.video_start_at(0, &key)[..2 * 4096 * 2].iter().all(|&b| b == 1));
        assert!(t.video_start_at(3, &key).iter().all(|&b| b == 0));
    }

    #[test]
    fn places_follow_the_causal_fix_and_the_middles_of_spans() {
        let t = Transformer {
            frames: 3,
            rows: 2,
            cols: 2,
            audio: 3,
            steps: 1,
            group: Transformer::GROUP,
            exact: &[],
            reference: false,
            lora: Lora::default(),
        };
        let video = t.video_places(24.0);
        // Frame 0 spans [0, 1/24), frame 1 [1/24, 9/24).
        assert_eq!(video[0], [1.0 / 24.0 / 2.0 / 20.0, 16.0 / 2048.0, 16.0 / 2048.0]);
        assert_eq!(video[4][0], (1.0 / 24.0 + 9.0 / 24.0) / 2.0 / 20.0);
        assert_eq!(video[3][1..], [48.0 / 2048.0, 48.0 / 2048.0]);
        // Audio frame 0 spans [0, 0.01), frame 1 [0.01, 0.05).
        let audio = t.audio_places();
        assert_eq!(audio[0], 0.005 / 20.0);
        assert_eq!(audio[1], 0.03 / 20.0);
    }

    #[test]
    fn a_reference_follows_the_video_at_its_places_and_a_lora_merges_into_its_layers() {
        let lora =
            Lora { layers: &["transformer_blocks.0.attn1.to_q", "transformer_blocks.0.attn1.to_v", "transformer_blocks.3.ff.net.2"], rank: 128 };
        let t = Transformer { frames: 2, rows: 3, cols: 5, audio: 7, steps: 8, group: Transformer::GROUP, exact: &[], reference: true, lora };
        assert_eq!((t.video_tokens(), t.sequence(), t.video_rows(), t.levels()), (30, 60, 128, 16));
        assert_eq!(u32::from_le_bytes(t.counts()[..4].try_into().unwrap()), 60);
        // The guide's tokens turn as the video's, then the padding by nothing.
        let [video, cross, _] = t.turns(24.0);
        let (a, b) = (&video[..30 * 4096], &video[30 * 4096..60 * 4096]);
        assert_eq!(a, b);
        assert_eq!(cross[..30 * 2048], cross[30 * 2048..60 * 2048]);
        assert!(video[60 * 4096..].chunks(2).all(|p| p == [1.0, 0.0]));
        // The first frame's vector only on the video's own first frame.
        let key = vec![1u8; 4096 * 2];
        let start = t.video_start(&key);
        assert!(start[..15 * 8192].iter().all(|&x| x == 1) && start[15 * 8192..].iter().all(|&x| x == 0));
        // One merge a layer the LoRA has, each with its two factors; a fused product's part at its own rows.
        let plan = t.plan();
        let merges: Vec<_> = plan.calls.iter().filter(|c| c.label.ends_with("the LoRA's")).collect();
        assert_eq!(merges.len(), 3);
        assert_eq!(plan.buffers.iter().filter(|b| b.name.ends_with(".lora_a") || b.name.ends_with(".lora_b")).count(), 6);
        let v = merges.iter().find(|c| c.label.contains("attn1.to_v")).unwrap();
        assert_eq!(v.binds[2].1, 2 * 4096 * 4096 * 2);
        // The modulation of every level, the guide's after the steps'.
        let ada = plan.buffers.iter().find(|b| b.name == "ada.video").unwrap();
        assert_eq!(ada.bytes, 16 * 48 * 16 * 4096 * 2);
        // In bf16, a product the LoRA has a part of cannot be merged into `wide` from its file's weights.
        let bare = std::panic::catch_unwind(|| Transformer { group: 0, ..t }.plan());
        assert!(bare.is_err());
        let whole = Lora { layers: &["transformer_blocks.3.ff.net.2"], rank: 128 };
        let plan = Transformer { group: 0, lora: whole, ..t }.plan();
        assert_eq!(plan.calls.iter().filter(|c| c.label.ends_with("the LoRA's")).count(), 1);
    }

    #[test]
    fn the_plan_reads_every_block_weight_and_prepares_first() {
        let t = Transformer { frames: 2, rows: 8, cols: 8, audio: 51, steps: 8, group: 0, exact: &[], reference: false, lora: Lora::default() };
        let plan = t.plan();
        assert_eq!(plan.calls[t.preparing() - 1].label, "audio: the output's modulation");
        // The products' weights in bf16 (the 8-bit plan holds them as inputs instead).
        let products: u64 = plan.buffers.iter().filter(|b| b.kind == Kind::Weight && b.name.contains("transformer_blocks")).map(|b| b.bytes).sum();
        let (v, a) = (4096u64, 2048u64);
        let attention = |w: u64| 4 * w * w + 4 * w + 2 * w + 32 * w + 32;
        let cross = |wq: u64| a * wq + a + 2 * a * (6144 - wq) + 2 * a + 2 * a + 32 * wq + 32 + wq * a + wq;
        let block = 2 * attention(v) + 2 * attention(a) + cross(v) + cross(a) + 2 * 4 * v * v + 2 * 4 * a * a + 4 * a + a;
        assert_eq!(products, 2 * 48 * block);
        let tables: u64 = plan.buffers.iter().filter(|b| b.name.starts_with("tables.")).map(|b| b.bytes).sum();
        assert_eq!(tables, 48 * 16 * (v + a) * 4);
        // In 8 bits, each product has its codes and its scales.
        let eight = Transformer { group: Transformer::GROUP, ..t }.plan();
        let codes = eight.buffers.iter().filter(|b| b.name.ends_with(".codes")).count();
        // Five a stream in its two attentions, three a crossing, two a feed-forward.
        assert_eq!(codes, 48 * 20);
    }
}
