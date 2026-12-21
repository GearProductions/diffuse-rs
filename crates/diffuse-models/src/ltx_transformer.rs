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
//! A LoRA's layers have the model's weights plus `B A` (rank-`r` factors, the strength folded into `B`), added into
//! the widened weights just before each product as the makers fuse them (`ltx-core`'s `loader/lora.py`).
//!
//! What conditions the clip (a picture held in place or shown as a guide, an IC-LoRA's reference video:
//! `ltx_tokens`) are tokens among the clip's, or after them, at timesteps of their own: the step's times the
//! token's mask, 0 for one kept clean. The timestep's vectors are made for each mask there is (the makers'
//! `DenoiseMask.values`), and every token says which it is at (`levels.video`): the makers take per token the
//! block's own 9 rows, the crossing's scales and shifts and the output's. The prompt's rows are the stream's own
//! level's, and the crossing's gate the other stream's.
//!
//! The model that is not distilled is guided (`guided`): a step is up to four passes (`Pass`), the prompt's, the
//! negative prompt's, one whose block 28 has its self-attentions pass their values through (spatio-temporal guidance)
//! and one without the crossings of video and audio. The plan holds each other way a pass can go beside the ordinary
//! one, on the same buffers and weights, and `calls` says which of its calls a pass runs.

use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling, Widen8};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{AdaRows, CopyFrom, HeadGates, Modulate, NormBy, NormRope};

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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transformer {
    /// The video's latent: frames, rows and columns (the pixels' over 8, 32 and 32); no frames for audio alone.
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
    /// Tokens after the video's own, of what conditions it (at most: a tile may keep fewer).
    pub extra: u32,
    /// How many masks the video's tokens have, and the audio's: the rows of the timestep's vectors are a stage's
    /// steps for the first, then for the second. 1: every token is at the step's own level.
    pub masks: [u32; 2],
    /// A LoRA's layers (`transformer_blocks.0.attn1.to_q`), merged into their weights before each product, and its
    /// rank.
    pub lora: Lora,
    /// Whether the plan holds what the guiding passes need: two contexts, and the calls of `Pass::Values` and
    /// `Pass::Apart`.
    pub guided: bool,
    /// The video's self-attention computed on the blocks of tokens that matter, the others by their means
    /// (`diffuse_spirv::sparse`): how it chooses them, and the passes that are whole all the same. The tokens are then to
    /// come in the order of `sparse::compact`.
    pub sparse: Option<Sparse>,
}

/// Which of a stage's passes attend sparsely, and how few blocks they keep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sparse {
    /// Standard deviations over its row's mean that a block's score must reach to be computed exactly.
    pub tau: f32,
    /// The stage's first noise levels whose passes attend to everything: where the picture is laid out.
    pub whole: u32,
}

impl Sparse {
    /// Tokens under which a video's attention is not worth sparing.
    pub const LEAST: u32 = 4096;

    /// How a stage of `levels` noise levels over scenes of `tokens` tokens at least attends, asked for at `tau`: whole
    /// without tokens enough, and from noise whole over the first fifth of its levels, where the picture is laid out.
    pub fn of(tau: Option<f32>, tokens: u32, levels: u32, from_noise: bool) -> Option<Sparse> {
        let whole = if from_noise { levels.div_ceil(5) } else { 0 };
        tau.filter(|_| tokens >= Self::LEAST).map(|tau| Sparse { tau, whole })
    }
}

/// The passes of a guided step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// The prompt's, the only one without guidance.
    Prompt,
    /// The negative prompt's.
    Negative,
    /// The prompt's, the self-attentions of block `Transformer::PERTURBED` handing on each token's own value.
    Values,
    /// The prompt's, the video and the audio each alone.
    Apart,
}

/// Which passes run a call, of those not every pass runs: those with (or without) the perturbed block's attentions, the crossings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    Attending,
    Handing,
    Crossing,
    Alone,
    /// The whole self-attention of a plan that has the sparse one too, and the sparse one.
    Whole,
    Spare,
}

/// A LoRA's layers and rank, as the plan holds it: each layer's `B` (its outputs x rank, the strength folded in)
/// and `A` transposed (its inputs x rank), both bf16, given before a run as `{layer}.lora_b` and `{layer}.lora_a`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lora {
    pub layers: &'static [&'static str],
    pub rank: u32,
}

impl Lora {
    /// The rank its factors are held at on the card: a whole number of the products' tiles of 64, the rest zeros.
    pub fn held(rank: u32) -> u32 {
        rank.next_multiple_of(64)
    }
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
    /// The block whose self-attentions spatio-temporal guidance perturbs (`stg_blocks` of LTX-2.3 and later).
    pub const PERTURBED: u32 = 28;
    pub const THETA: f64 = 10_000.0;

    /// For a stage of `steps` in weights of `group` (0: bf16), with no size yet: `ltx_tokens::Scene::layout` gives it.
    pub fn of(steps: u32, group: u32) -> Transformer {
        Transformer {
            frames: 0,
            rows: 0,
            cols: 0,
            extra: 0,
            masks: [1; 2],
            audio: 0,
            steps,
            group,
            exact: &[],
            lora: Lora::default(),
            guided: false,
            sparse: None,
        }
    }

    pub fn video_tokens(&self) -> u32 {
        self.frames * self.rows * self.cols
    }

    /// The video's tokens and the ones after them, at most.
    pub fn sequence(&self) -> u32 {
        self.video_tokens() + self.extra
    }

    /// Rows the plan runs on: the tokens to a multiple of 128 (the rows after them are seen by no token).
    pub fn video_rows(&self) -> u32 {
        self.sequence().next_multiple_of(128)
    }

    /// Rows of the timestep's vectors: a step's for each mask.
    pub fn levels(&self) -> u32 {
        self.steps * self.masks[0].max(self.masks[1])
    }

    pub fn audio_rows(&self) -> u32 {
        self.audio.next_multiple_of(128)
    }

    /// The streams a block runs: the video's (0) if there is a video, the audio's (1) if there is audio.
    pub fn streams(&self) -> std::ops::Range<usize> {
        usize::from(self.frames == 0)..if self.audio == 0 { 1 } else { 2 }
    }

    /// The plan's `turns.video` (self-attention, three axes over 4096) and `turns.video_cross` (time only, over
    /// 2048), for the video's tokens at `places` (`ltx_tokens::Window`), each to its rows (the padding turns by
    /// nothing).
    pub fn video_turns(&self, places: &[[f32; 3]]) -> [Vec<f32>; 2] {
        let time: Vec<f32> = places.iter().map(|p| p[0]).collect();
        let rows = self.video_rows();
        [
            padded(split_turns(places.as_flattened(), 3, VIDEO as usize, Self::THETA), rows, VIDEO),
            padded(split_turns(&time, 1, AUDIO as usize, Self::THETA), rows, AUDIO),
        ]
    }

    /// The plan's `turns.audio` (time, over 2048; the audio's side of the cross-attention too).
    pub fn audio_turns(&self, places: &[[f32; 3]]) -> Vec<f32> {
        let time: Vec<f32> = places.iter().map(|p| p[0]).collect();
        padded(split_turns(&time, 1, AUDIO as usize, Self::THETA), self.audio_rows(), AUDIO)
    }

    /// The plan's `levels.video` or `levels.audio`, each token's mask by its place in `masks`; the padding's the
    /// first.
    pub fn token_levels(rows: u32, level: &[u32]) -> Vec<u8> {
        let mut out: Vec<u8> = level.iter().flat_map(|l| l.to_le_bytes()).collect();
        out.resize(rows as usize * 4, 0);
        out
    }

    /// The plan's `time.video` or `time.audio`: for each noise level, the sines of its timestep (1000 times it), 256
    /// numbers, cos first, rounded to bf16 as the model takes them; rows to 128. The stage's levels times the first
    /// mask, then times the second (`levels()` rows).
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

    /// The plan's `start.video`: the learnt vector of a frame that stands alone (`keyframes_abs_pos_embedding`) on
    /// the tokens `marked`, zeros elsewhere.
    pub fn video_start(&self, marked: &[bool], keyframe: &[u8]) -> Vec<u8> {
        let row = VIDEO as usize * 2;
        assert_eq!(keyframe.len(), row, "the keyframe's vector is 4096 bf16");
        let mut out = vec![0u8; self.video_rows() as usize * row];
        for (t, _) in marked.iter().enumerate().filter(|(_, m)| **m) {
            out[t * row..(t + 1) * row].copy_from_slice(keyframe);
        }
        out
    }

    /// The plan's `counts`: the video's tokens (the pass's own and `extra` after them), then 16 bytes in, the
    /// audio's.
    pub fn counts(&self, extra: u32) -> Vec<u8> {
        let mut out = vec![0u8; 32];
        out[..4].copy_from_slice(&(self.video_tokens() + extra).to_le_bytes());
        out[16..20].copy_from_slice(&self.audio.to_le_bytes());
        out
    }

    /// How a step's pass reads its own rows of the modulation.
    pub fn shifts(&self) -> Shifts {
        let block = |w: u32| (Self::BLOCKS * BLOCK_ROWS * w) as u64 * 2;
        let mut shifts = Shifts { names: Vec::new(), bytes: Vec::new() };
        if self.streams().contains(&0) {
            shifts.names.extend(["ada.video", "ada.video_out"]);
            shifts.bytes.extend([block(VIDEO), 2 * VIDEO as u64 * 2]);
        }
        if self.streams().contains(&1) {
            shifts.names.extend(["ada.audio", "ada.audio_out"]);
            shifts.bytes.extend([block(AUDIO), 2 * AUDIO as u64 * 2]);
        }
        shifts
    }

    /// The calls that make the timestep's vectors for every step (run once a stage, before the passes); the rest
    /// of the plan is one pass.
    pub fn preparing(&self) -> usize {
        // 8 modules of 3 products (2 with one stream: the crossings' are not made), the stream's own with the
        // output's vector twice more; two tables' sums a stream.
        let streams = self.streams().len();
        let modules = if streams == 2 { 8 * 3 } else { 2 * 3 };
        modules + streams * 2 + streams * 2
    }

    /// The multiply-adds of a pass, doubled (a LoRA's merges left out).
    pub fn flops(&self) -> f64 {
        let (tv, ta) = (self.sequence() as f64, self.audio as f64);
        // (The prompt's, in each stream there is.)
        let [cv, ca] = [0, 1].map(|s| if self.streams().contains(&s) { CONTEXT as f64 } else { 0.0 });
        let (v, a) = (VIDEO as f64, AUDIO as f64);
        // (The crossings' products, with audio.)
        let crossing = if self.streams().len() < 2 { 0.0 } else { v * a + a * v + v * a + 2.0 * a * v };
        let video = tv * (4.0 * v * v + 2.0 * v * v + 2.0 * 4.0 * v * v + crossing) + cv * 2.0 * v * v;
        let crossing = if self.streams().len() < 2 { 0.0 } else { a * a + a * a + 2.0 * a * a + a * v };
        let audio = ta * (4.0 * a * a + 2.0 * a * a + 2.0 * 4.0 * a * a + crossing) + ca * 2.0 * a * a;
        let attention = 4.0 * (tv * tv * v + tv * cv * v + ta * ta * a + ta * ca * a + 2.0 * tv * ta * a);
        Self::BLOCKS as f64 * (2.0 * (video + audio) + attention)
    }

    /// The plan. Given once: `context.video` (1024 x 4096 bf16), `context.audio` (1024 x 2048), `turns.video`,
    /// `turns.video_cross` (`Transformer::video_turns`), `turns.audio` (`Transformer::audio_turns`), `start.video`
    /// (`Transformer::video_start`), `counts` (`Transformer::counts`), `levels.video` and `levels.audio` where
    /// there is more than one mask (`Transformer::token_levels`), a LoRA's factors; once a stage, `time.video` and
    /// `time.audio` (`Transformer::time_input`); before each pass, `latent.video` (rows x 128 bf16) and
    /// `latent.audio`. Each pass leaves `velocity.video` and `velocity.audio` (rows x 128 bf16). The
    /// first `preparing()` calls make the timestep's vectors; a pass runs the rest with `shifts()` times its step.
    pub fn plan(&self) -> Plan {
        self.laid().0
    }

    /// The calls of a pass, in order, its video's self-attention `sparse` or whole: all after the preparing ones unless
    /// the plan is guided or has both.
    pub fn calls(&self, pass: Pass, sparse: bool) -> Vec<usize> {
        let runs = |of: &Of| match of {
            Of::Whole => !sparse,
            Of::Spare => sparse,
            Of::Attending => pass != Pass::Values,
            Of::Handing => pass == Pass::Values,
            Of::Crossing => pass != Pass::Apart,
            Of::Alone => pass == Pass::Apart,
        };
        let (plan, only) = self.laid();
        // (A call may be of two kinds: the whole attention of the perturbed block.)
        let runs = |i: usize| only.iter().filter(|(calls, _)| calls.contains(&i)).all(|(_, of)| runs(of));
        (self.preparing()..plan.calls.len()).filter(|&i| runs(i)).collect()
    }

    /// The plan, and which passes run its calls where that is not all of them.
    fn laid(&self) -> (Plan, Vec<(std::ops::Range<usize>, Of)>) {
        let mut only = Vec::new();
        // (Without one of the two its buffers are a block of rows that no call reads.)
        let (tv, ta) = (self.video_rows().max(128), self.audio_rows().max(128));
        let streams = self.streams();
        assert!(!streams.is_empty(), "a video, a sound or both");
        let both = streams.len() == 2;
        assert!(self.levels() >= 1 && self.levels() <= 128, "1 to 128 levels a stage, each mask's included");
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let size = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64;
        let name = |s: &str| format!("{PREFIX}.{s}");

        let mut p = Plan::new();
        let latent = [p.buffer("latent.video", size(tv, CHANNELS), Kind::Input), p.buffer("latent.audio", size(ta, CHANNELS), Kind::Input)];
        // (Guided, the negative prompt's after the prompt's.)
        let contexts = if self.guided { 2 * CONTEXT } else { CONTEXT };
        let context = [p.buffer("context.video", size(contexts, VIDEO), Kind::Input), p.buffer("context.audio", size(contexts, AUDIO), Kind::Input)];
        let turns_video = p.buffer("turns.video", tv as u64 * VIDEO as u64 * 4, Kind::Input);
        let turns_cross = p.buffer("turns.video_cross", tv as u64 * AUDIO as u64 * 4, Kind::Input);
        let turns_audio = p.buffer("turns.audio", ta as u64 * AUDIO as u64 * 4, Kind::Input);
        let start_video = p.buffer("start.video", size(tv, VIDEO), Kind::Input);
        // (The audio's count 16 bytes in: a binding starts on 16 bytes.)
        let counts = p.buffer("counts", 32, Kind::Input);
        let times = [p.buffer("time.video", size(128, 256), Kind::Input), p.buffer("time.audio", size(128, 256), Kind::Input)];
        // (Only where a token is at a level of its own: a buffer read for nothing else.)
        let levels = [("levels.video", tv), ("levels.audio", ta)];
        let levels = [0, 1].map(|s| (self.masks[s] > 1).then(|| p.buffer(levels[s].0, levels[s].1 as u64 * 4, Kind::Input)));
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
        // (Of one stream alone, its own two: its crossing's rows are not read.)
        // (The crossings' gates are at the other stream's level.)
        for (module, stream, w, rows, at, output) in modules.into_iter().filter(|m| both || streams.contains(&m.1) && !m.0.starts_with("av_ca")) {
            let clock = if module.contains("gate") { 1 - stream } else { stream };
            let weight = |p: &mut Plan, part: &str, bytes: u64| p.buffer(&name(&format!("{module}.{part}")), bytes, Kind::Weight);
            let (w1, b1) = (
                weight(&mut p, "emb.timestep_embedder.linear_1.weight", size(w, 256)),
                weight(&mut p, "emb.timestep_embedder.linear_1.bias", size(1, w)),
            );
            let g = Gemm { bias: true, silu: true, ..Gemm::new(128, w, 256, bf, tile) };
            p.call(format!("{module}: first layer"), g.kernel(), g.groups(), &[(times[clock], 0), (w1, 0), (hidden_time, 0), (b1, 0)], flops(&g));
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
        for (stream, (w, label)) in [(VIDEO, "video"), (AUDIO, "audio")].into_iter().enumerate().filter(|(s, _)| streams.contains(s)) {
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
        let spare = self.sparse.filter(|_| self.frames != 0);
        let spared = spare.map(|_| {
            let k = diffuse_spirv::sparse::Sparse {
                heads: HEADS,
                tokens: tv,
                dim: VIDEO / HEADS,
                elem: bf,
                scale: 0.0,
                stride: 3 * VIDEO,
                q_at: 0,
                k_at: 0,
                v_at: 0,
                out_stride: VIDEO,
                tau: 0.0,
            };
            [p.buffer("sparse.means", k.pooled_bytes(), Kind::Scratch), p.buffer("sparse.map", k.map_bytes(), Kind::Scratch)]
        });
        let rows_of = [tv, ta];
        let width = [VIDEO, AUDIO];
        let dim = [VIDEO / HEADS, AUDIO / HEADS];
        let label = ["video", "audio"];
        // The bytes of a block's row of a stream's modulation.
        let ada_at = |s: usize, b: u32, row: u32| ((b * BLOCK_ROWS + row) * width[s]) as u64 * 2;
        let row_bytes = |s: usize| width[s] as u64 * 2;

        // Into the streams: the latents' layer (and the first frame's place, on the video).
        let patchify = ["patchify_proj", "audio_patchify_proj"];
        for s in streams.clone() {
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
        let modulate = |norm: NormBy, tokens: u32, width: u32| Modulate { tokens, width, elem: bf, norm, eps: 1e-6, levels: None };
        // A token at a mask of its own reads the modulation (the blocks', and the output's) a stage's steps further
        // for each mask before it.
        let apart = |s: usize, per_level: u32| levels[s].map(|_| self.steps * per_level);
        let block_apart = |s: usize| apart(s, Self::BLOCKS * BLOCK_ROWS * width[s]);
        let with_levels = |s: usize, mut binds: Vec<(usize, u64)>| {
            binds.extend(levels[s].map(|l| (l, 0)));
            binds
        };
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
            for s in streams.clone() {
                let (w, t, d, l) = (width[s], rows_of[s], dim[s], label[s]);
                let attn = if s == 0 { "attn1" } else { "audio_attn1" };
                let turns = if s == 0 { turns_video } else { turns_audio };
                let m = Modulate { levels: block_apart(s), ..modulate(NormBy::Rms, t, w) };
                let binds = with_levels(s, vec![(stream[s], 0), (ada[s], ada_at(s, b, 1)), (ada[s], ada_at(s, b, 0)), (normed[s], 0)]);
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
                let attending = p.calls.len();
                for (side, at) in [("q", 0), ("k", w)] {
                    let rope = NormRope { tokens: t, width: w, dim: d, stride: 3 * w, at, elem: bf, weights: bf, eps: 1e-6, turns: true };
                    let scale = weight(&mut p, &format!("{attn}.{side}_norm.weight"), size(1, w));
                    p.call(format!("{b} {l}: {side}, norm and RoPE"), rope.kernel(), rope.groups(), &[(qkv[s], 0), (scale, 0), (turns, 0)], 0.0);
                }
                let a = attention(d, t, 0, 3 * w, 0, w, 2 * w, w);
                let count = (counts, 16 * s as u64);
                if let Some(sparse) = spare.filter(|_| s == 0) {
                    let k = diffuse_spirv::sparse::Sparse {
                        heads: HEADS,
                        tokens: t,
                        dim: d,
                        elem: bf,
                        scale: a.scale,
                        stride: 3 * w,
                        q_at: 0,
                        k_at: w,
                        v_at: 2 * w,
                        out_stride: w,
                        tau: sparse.tau,
                    };
                    let [means, map] = spared.expect("the sparse plan has its means and map");
                    let first = p.calls.len();
                    p.call(format!("{b} {l}: blocks' means"), k.pool(), k.pool_groups(), &[(qkv[s], 0), (means, 0), count], 0.0);
                    p.call(format!("{b} {l}: blocks' scores"), k.score(), k.score_groups(), &[(means, 0), (map, 0)], 0.0);
                    p.call(format!("{b} {l}: blocks chosen"), k.choose(), k.choose_groups(), &[(map, 0), count], 0.0);
                    let binds = [(qkv[s], 0), (means, 0), (map, 0), count, (attended[s], 0)];
                    p.call(format!("{b} {l}: sparse attention"), k.attend(), k.attend_groups(), &binds, 0.0);
                    only.push((first..p.calls.len(), Of::Spare));
                    only.push((p.calls.len()..p.calls.len() + 1, Of::Whole));
                }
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
                if self.guided && b == Self::PERTURBED {
                    // (The values as they are, without the heads' gates.)
                    only.push((attending..p.calls.len(), Of::Attending));
                    let own = CopyFrom { tokens: t, width: w, elem: bf, stride: 3 * w, at: 2 * w };
                    only.push((p.calls.len()..p.calls.len() + 1, Of::Handing));
                    p.call(format!("{b} {l}: each token's own value"), own.kernel(), own.groups(), &[(qkv[s], 0), (attended[s], 0)], 0.0);
                }
                let weights = product(
                    &mut p,
                    &format!("{b} {l}"),
                    &block(&format!("{attn}.to_out.0.weight")),
                    &[block(&format!("{attn}.to_out.0.weight"))],
                    w,
                    w,
                );
                let bias = weight(&mut p, &format!("{attn}.to_out.0.bias"), size(1, w));
                let g = Gemm { bias: true, plus: Some(Plus::Gated(0)), levels: block_apart(s), ..Gemm::new(t, w, w, bf, tile) };
                let binds =
                    with_levels(s, vec![(attended[s], 0), (weights, 0), (stream[s], 0), (stream[s], 0), (ada[s], ada_at(s, b, 2)), (bias, 0)]);
                p.call(format!("{b} {l}: attention's layer, gated"), g.kernel(), g.groups(), &binds, flops(&g));

                // The text: queries of the stream modulated (rows 6, 7), keys and values of the context modulated
                // by the prompt's rows (9, 10), no RoPE; gated by row 8.
                let attn = if s == 0 { "attn2" } else { "audio_attn2" };
                let binds = with_levels(s, vec![(stream[s], 0), (ada[s], ada_at(s, b, 7)), (ada[s], ada_at(s, b, 6)), (normed[s], 0)]);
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
                let g = Gemm { bias: true, plus: Some(Plus::Gated(0)), levels: block_apart(s), ..Gemm::new(t, w, w, bf, tile) };
                let binds = with_levels(s, vec![(qkv[s], 0), (weights, 0), (stream[s], 0), (stream[s], 0), (ada[s], ada_at(s, b, 8)), (bias, 0)]);
                p.call(format!("{b} {l}: text, layer, gated"), g.kernel(), g.groups(), &binds, flops(&g));
            }

            // Audio to video and video to audio, both from the streams as they are now. Each stream's inputs:
            // rows 11, 12 (scale, shift) as the audio-to-video side, rows 13, 14 as the video-to-audio side.
            let crossing = p.calls.len();
            for s in streams.clone().filter(|_| both) {
                let m = Modulate { levels: block_apart(s), ..modulate(NormBy::Rms, rows_of[s], width[s]) };
                let binds = with_levels(s, vec![(stream[s], 0), (ada[s], ada_at(s, b, 11)), (ada[s], ada_at(s, b, 12)), (normed[s], 0)]);
                p.call(format!("{b} {}: audio to video, norm", label[s]), m.kernel(), m.groups(), &binds, 0.0);
                let binds = with_levels(s, vec![(stream[s], 0), (ada[s], ada_at(s, b, 13)), (ada[s], ada_at(s, b, 14)), (normed2[s], 0)]);
                p.call(format!("{b} {}: video to audio, norm", label[s]), m.kernel(), m.groups(), &binds, 0.0);
            }
            // (query stream, key stream, module, the query side's inputs, the key side's, the queries' turns, the
            // keys').
            let crossings = [
                (0usize, 1usize, "audio_to_video_attn", normed[0], normed[1], turns_cross, turns_audio),
                (1, 0, "video_to_audio_attn", normed2[1], normed2[0], turns_audio, turns_cross),
            ];
            for (q, k, attn, q_in, kv_in, q_turns, k_turns) in crossings.into_iter().filter(|_| both) {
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
            // stream itself where there is one alone).
            let guided = self.guided && both;
            if guided {
                only.push((crossing..p.calls.len(), Of::Crossing));
            }
            for s in streams.clone() {
                let (w, t, l) = (width[s], rows_of[s], label[s]);
                let crossed = if both { attended[s] } else { stream[s] };
                let ff = if s == 0 { "ff" } else { "audio_ff" };
                let m = Modulate { levels: block_apart(s), ..modulate(NormBy::Rms, t, w) };
                let binds = with_levels(s, vec![(crossed, 0), (ada[s], ada_at(s, b, 4)), (ada[s], ada_at(s, b, 3)), (normed[s], 0)]);
                p.call(format!("{b} {l}: feed-forward, norm"), m.kernel(), m.groups(), &binds, 0.0);
                if guided {
                    let mut binds = binds;
                    binds[0].0 = stream[s];
                    p.call(format!("{b} {l}: feed-forward, norm, uncrossed"), m.kernel(), m.groups(), &binds, 0.0);
                    only.extend([(p.calls.len() - 2..p.calls.len() - 1, Of::Crossing), (p.calls.len() - 1..p.calls.len(), Of::Alone)]);
                }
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
                let mut g = Gemm { plus: Some(Plus::Gated(0)), levels: block_apart(s), ..Gemm::new(t, w, 4 * w, bf, tile) };
                let mut binds = vec![(hidden[s], 0), (weights, 0), (stream[s], 0), (crossed, 0), (ada[s], ada_at(s, b, 5))];
                if s == 1 {
                    g.bias = true;
                    binds.push((weight(&mut p, &format!("{ff}.net.2.bias"), size(1, w)), 0));
                }
                let binds = with_levels(s, binds);
                p.call(format!("{b} {l}: feed-forward's layer, gated"), g.kernel(), g.groups(), &binds, flops(&g));
                if guided {
                    let mut binds = binds;
                    binds[3].0 = stream[s];
                    p.call(format!("{b} {l}: feed-forward's layer, gated, uncrossed"), g.kernel(), g.groups(), &binds, flops(&g));
                    only.extend([(p.calls.len() - 2..p.calls.len() - 1, Of::Crossing), (p.calls.len() - 1..p.calls.len(), Of::Alone)]);
                }
            }
        }

        // Out: a layer norm modulated by the output's rows (shift, then scale) and the last layer.
        let proj = ["proj_out", "audio_proj_out"];
        for s in streams.clone() {
            let m = Modulate { levels: apart(s, 2 * width[s]), ..modulate(NormBy::Layer, rows_of[s], width[s]) };
            let binds = with_levels(s, vec![(stream[s], 0), (ada_out[s], row_bytes(s)), (ada_out[s], 0), (normed[s], 0)]);
            p.call(format!("{}: the last norm", label[s]), m.kernel(), m.groups(), &binds, 0.0);
            let (w, b) = (
                p.buffer(&name(&format!("{}.weight", proj[s])), size(CHANNELS, width[s]), Kind::Weight),
                p.buffer(&name(&format!("{}.bias", proj[s])), size(1, CHANNELS), Kind::Weight),
            );
            let g = Gemm { bias: true, ..Gemm::new(rows_of[s], CHANNELS, width[s], bf, tile) };
            p.call(format!("{}: velocity", label[s]), g.kernel(), g.groups(), &[(normed[s], 0), (w, 0), (velocity[s], 0), (b, 0)], flops(&g));
        }
        (p, only)
    }

    /// The denoised latents of a pass, as the reference makes them: `x - v * sigma` in floats, `sigma` each token's
    /// own level, rounded to bf16.
    pub fn denoised(latent: &[u8], velocity: &[u8], sigma: impl Fn(usize) -> f32) -> Vec<u8> {
        let token = CHANNELS as usize * 2;
        let mut out = Vec::with_capacity(latent.len());
        for (t, (x, v)) in latent.chunks(token).zip(velocity.chunks(token)).enumerate() {
            let sigma = sigma(t);
            for (x, v) in x.as_chunks::<2>().0.iter().zip(v.as_chunks::<2>().0) {
                let (x, v) = (from_bf16(u16::from_le_bytes(*x)), from_bf16(u16::from_le_bytes(*v)));
                out.extend(to_bf16(x - v * sigma).to_le_bytes());
            }
        }
        out
    }
}

/// Turns to `rows` rows of `width` numbers, the rows after theirs turning by nothing.
fn padded(mut turns: Vec<f32>, rows: u32, width: u32) -> Vec<f32> {
    turns.extend(std::iter::repeat_n([1.0f32, 0.0], ((rows * width / 2) as usize).saturating_sub(turns.len() / 2)).flatten());
    turns
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sound_alone_reads_only_the_audio_s_weights() {
        let t = Transformer {
            frames: 0,
            rows: 0,
            cols: 0,
            extra: 0,
            masks: [1; 2],
            audio: 250,
            steps: 8,
            group: 128,
            exact: &[],
            lora: Lora::default(),
            guided: false,
            sparse: None,
        };
        assert_eq!((t.streams(), t.shifts().names), (1..2, vec!["ada.audio", "ada.audio_out"]));
        let plan = t.plan();
        let read: Vec<&str> = plan.buffers.iter().filter(|b| b.kind == Kind::Weight || !b.parts.is_empty()).map(|b| b.name.as_str()).collect();
        assert!(!read.is_empty() && read.iter().all(|n| n.contains("audio")), "{read:?}");
        assert!(plan.calls.iter().all(|c| !c.label.contains("video")));
    }

    fn laid(extra: u32, masks: [u32; 2], lora: Lora) -> Transformer {
        Transformer {
            frames: 2,
            rows: 3,
            cols: 5,
            extra,
            masks,
            audio: 7,
            steps: 8,
            group: Transformer::GROUP,
            exact: &[],
            lora,
            guided: false,
            sparse: None,
        }
    }

    #[test]
    fn tokens_after_the_video_s_are_rows_of_its_and_a_lora_merges_into_its_layers() {
        let lora =
            Lora { layers: &["transformer_blocks.0.attn1.to_q", "transformer_blocks.0.attn1.to_v", "transformer_blocks.3.ff.net.2"], rank: 128 };
        let t = laid(30, [2, 1], lora);
        assert_eq!((t.video_tokens(), t.sequence(), t.video_rows(), t.levels()), (30, 60, 128, 16));
        assert_eq!(u32::from_le_bytes(t.counts(30)[..4].try_into().unwrap()), 60);
        // The padding turns by nothing.
        let [video, cross] = t.video_turns(&[[0.25; 3]; 60]);
        assert_eq!((video.len(), cross.len()), (128 * 4096, 128 * 2048));
        assert!(video[60 * 4096..].chunks(2).all(|p| p == [1.0, 0.0]) && video[59 * 4096..60 * 4096].chunks(2).any(|p| p != [1.0, 0.0]));
        // The vector of a frame alone only on the tokens marked.
        let key = vec![1u8; 4096 * 2];
        let start = t.video_start(&[true, false, true], &key);
        assert!(start.chunks(8192).enumerate().all(|(i, row)| row.iter().all(|&x| x == u8::from(i == 0 || i == 2))));
        // One merge a layer the LoRA has, each with its two factors; a fused product's part at its own rows.
        let plan = t.plan();
        let merges: Vec<_> = plan.calls.iter().filter(|c| c.label.ends_with("the LoRA's")).collect();
        assert_eq!(merges.len(), 3);
        assert_eq!(plan.buffers.iter().filter(|b| b.name.ends_with(".lora_a") || b.name.ends_with(".lora_b")).count(), 6);
        let v = merges.iter().find(|c| c.label.contains("attn1.to_v")).unwrap();
        assert_eq!(v.binds[2].1, 2 * 4096 * 4096 * 2);
        // The modulation of every mask's levels, one after another.
        let ada = plan.buffers.iter().find(|b| b.name == "ada.video").unwrap();
        assert_eq!(ada.bytes, 16 * 48 * 16 * 4096 * 2);
        // In bf16, a product the LoRA has a part of cannot be merged into `wide` from its file's weights.
        let bare = std::panic::catch_unwind(|| Transformer { group: 0, ..t }.plan());
        assert!(bare.is_err());
        assert_eq!([1, 32, 64, 128, 200].map(Lora::held), [64, 64, 64, 128, 256]);
        let whole = Lora { layers: &["transformer_blocks.3.ff.net.2"], rank: Lora::held(32) };
        let plan = Transformer { group: 0, lora: whole, ..t }.plan();
        assert_eq!(plan.calls.iter().filter(|c| c.label.ends_with("the LoRA's")).count(), 1);
    }

    #[test]
    fn the_plan_reads_every_block_weight_and_prepares_first() {
        let t = Transformer { rows: 8, cols: 8, audio: 51, group: 0, ..laid(0, [1, 1], Lora::default()) };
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

    #[test]
    fn a_sparse_plan_run_whole_is_the_dense_plan() {
        let sparse = Some(Sparse { tau: 1.3, whole: 2 });
        for guided in [false, true] {
            let dense = Transformer { rows: 8, cols: 8, guided, ..laid(0, [1, 1], Lora::default()) };
            let both = Transformer { sparse, ..dense };
            let labels = |t: &Transformer, pass: Pass, sparse: bool| -> Vec<String> {
                let plan = t.plan();
                t.calls(pass, sparse).into_iter().map(|i| plan.calls[i].label.clone()).collect()
            };
            for pass in if guided { vec![Pass::Prompt, Pass::Values, Pass::Apart] } else { vec![Pass::Prompt] } {
                let whole = labels(&dense, pass, false);
                assert_eq!(labels(&both, pass, false), whole);
                // Sparse: four calls in the place of each block's one, but where the block hands on its own values.
                let blocks = if pass == Pass::Values { 47 } else { 48 };
                let spared = labels(&both, pass, true);
                assert_eq!(spared.len(), whole.len() + 3 * blocks);
                assert!(!spared.iter().any(|l| l.ends_with(" video: attention")) && spared.iter().any(|l| l == "5 audio: attention"));
            }
        }
    }

    #[test]
    fn only_a_stream_with_masks_reads_its_tokens_levels() {
        let binds = |t: &Transformer, stream: &str| -> Vec<usize> {
            let plan = t.plan();
            let level = plan.buffers.iter().position(|b| b.name == format!("levels.{stream}"));
            plan.calls.iter().filter(|c| level.is_some_and(|l| c.binds.iter().any(|b| b.0 == l))).map(|c| c.binds.len()).collect()
        };
        assert!(binds(&laid(0, [1, 1], Lora::default()), "video").is_empty());
        let t = laid(30, [3, 1], Lora::default());
        // A block's five norms (two of them the crossings') and three gated layers, and the last norm.
        assert_eq!((binds(&t, "video").len(), binds(&t, "audio").len()), (48 * 8 + 1, 0));
        // The crossings' gates are at the other stream's level.
        let plan = t.plan();
        let first = |module: &str| plan.calls.iter().find(|c| c.label == format!("{module}: first layer")).unwrap().binds[0].0;
        let named = |b: usize| plan.buffers[b].name.as_str();
        assert_eq!((named(first("av_ca_a2v_gate_adaln_single")), named(first("av_ca_v2a_gate_adaln_single"))), ("time.audio", "time.video"));
        assert_eq!((named(first("adaln_single")), named(first("audio_prompt_adaln_single"))), ("time.video", "time.audio"));
    }
}
