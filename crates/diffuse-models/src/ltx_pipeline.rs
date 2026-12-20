//! LTX-2.5 on the card: its parts loaded from the published files (`Lightricks/LTX-2.5`), each laid out for a
//! prompt's length or a video's size.

use crate::gemma4::Gemma4;
use crate::klein::{Held, Loading};
use crate::load;
use crate::ltx::{Connector, PromptPath};
use crate::ltx_transformer::{Lora, Transformer as Layout};
use crate::ltx_video::{Upsampler as UpsamplerPlan, VideoDecoder, VideoEncoder};
use crate::tiles::{Grid, Span};
use anyhow::{Context as _, Result, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_text::SentencePiece;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

/// The tokenizer the text encoder's file carries (`tokenizer_json`).
pub fn tokenizer(file: &WeightFile) -> Result<SentencePiece> {
    let json = std::str::from_utf8(file.bytes("tokenizer_json")?).context("the text encoder's tokenizer is not text")?;
    SentencePiece::from_json(json)
}

/// Gemma 4's text tower on the card, laid out for prompts of up to so many tokens.
pub struct TextEncoder<'a> {
    encoder: crate::parts::Encoder<'a>,
    model: Gemma4,
    pub loading: Loading,
}

impl<'a> TextEncoder<'a> {
    /// For prompts of up to `tokens` tokens, `<bos>` included (taken 128 at a time).
    pub fn load(gpu: &'a Gpu, file: &'a WeightFile, tokens: u32, threads: usize) -> Result<Self> {
        let start = Instant::now();
        let model = Gemma4 { tokens: Gemma4::rows(tokens) };
        let plan = crate::affine::Affine::from_file(file)?.plan(model.plan())?;
        let (encoder, mut loading) = crate::parts::Encoder::load(gpu, file, plan, threads, ("ones", Gemma4::ones()), Some("model.layers."))?;
        loading.ready = start.elapsed();
        Ok(TextEncoder { encoder, model, loading })
    }

    /// The number of parts loaded for each prompt, one for a resident encoder.
    pub fn parts(&self) -> usize {
        self.encoder.parts()
    }

    /// How many of its layers are streamed from the machine's memory, and their bytes.
    pub fn streamed(&self) -> (usize, u64) {
        self.encoder.streamed()
    }

    /// The 49 states of a prompt's ids (`Gemma4::ids`): for each token, its 49 rows of 3840 bf16 one after another.
    pub fn states(&self, ids: &[u32]) -> Result<Vec<u8>> {
        ensure!(
            !ids.is_empty() && ids.len() <= self.model.tokens as usize,
            "the encoder is laid out for prompts of 1 to {} tokens",
            self.model.tokens
        );
        let table = self.encoder.file.bytes("model.embed_tokens.weight")?;
        let [local, global] = self.model.turns(ids.len() as u32);
        let bytes = |v: Vec<f32>| v.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let [mut states] = self.encoder.run(
            &[
                ("embeddings", &self.model.embeddings(ids, table)),
                ("turns.local", &bytes(local)),
                ("turns.global", &bytes(global)),
                ("prompt", &(ids.len() as u32).to_le_bytes()),
            ],
            ["states"],
        )?;
        states.truncate(ids.len() * (Gemma4::STATES * Gemma4::WIDTH) as usize * 2);
        ensure!(floats(&states).all(f32::is_finite), "non-finite Gemma 4 prompt states");
        Ok(states)
    }
}

/// The prompt's way from Gemma's states to the transformer (`PromptPath`) on the card, laid out for prompts of up
/// to so many tokens: the features' projections (from the text encoder's file) and both connectors (from the
/// transformer's).
pub struct Prompt<'a> {
    held: Held<'a>,
    model: PromptPath,
    pub loading: Loading,
}

/// What the transformer reads of a prompt: 1024 rows of 4096 bf16 for the video, of 2048 for the audio.
pub struct Context {
    pub video: Vec<u8>,
    pub audio: Vec<u8>,
}

impl Context {
    /// A context made once and kept in a file, as an IC-LoRA trained on one caption ships it (the makers'
    /// `--text-embeddings`, read by `hdr_ic_lora._load_video_context`): `video_context` (or `video_prompt_embeds`),
    /// 1024 x 4096 bf16, and `audio_context` (or `audio_prompt_embeds`) if there is one.
    pub fn open(path: &std::path::Path) -> Result<Context> {
        let file = WeightFile::open(path)?;
        let read = |names: [&str; 2], width: usize| -> Result<Option<Vec<u8>>> {
            let Some(name) = names.into_iter().find(|n| file.get(n).is_some()) else {
                return Ok(None);
            };
            let t = file.get(name).expect("found");
            ensure!(t.dtype == diffuse_weights::Dtype::BF16, "{}: {name} is {}, bf16 is expected", path.display(), t.dtype.name());
            let rows = t.shape.iter().product::<u64>() as usize / width;
            ensure!(
                t.shape.last() == Some(&(width as u64)) && rows == 1024,
                "{}: {name} is {:?}, 1024 rows of {width} are expected",
                path.display(),
                t.shape
            );
            Ok(Some(file.bytes(name)?.to_vec()))
        };
        let video = read(["video_context", "video_prompt_embeds"], 4096)?
            .with_context(|| format!("{} holds no video_context (or video_prompt_embeds)", path.display()))?;
        let audio = read(["audio_context", "audio_prompt_embeds"], 2048)?.unwrap_or_default();
        Ok(Context { video, audio })
    }
}

impl<'a> Prompt<'a> {
    /// `files` are the text encoder's file and the transformer's, in that order.
    pub fn load(gpu: &'a Gpu, files: &[WeightFile], tokens: u32, threads: usize) -> Result<Self> {
        let start = Instant::now();
        ensure!(files.len() == 2, "the text encoder's file and the transformer's");
        let model = PromptPath { tokens: Gemma4::rows(tokens) };
        let held = Held::new(gpu, model.plan())?;
        let weights = load::weights_from(gpu, &held, files, threads)?;
        for c in [Connector::VIDEO, Connector::AUDIO] {
            let name = c.name;
            let file = files[0].bytes(&format!("text_embedding_projection.{name}_aggregate_embed.weight"))?;
            gpu.fill(&held, &format!("features.{name}"), &c.features_weights(file, threads))?;
            let scales: Vec<u8> = std::iter::repeat_n(c.scale.to_le_bytes(), c.width as usize).flatten().collect();
            gpu.fill(&held, &format!("features.{name}.scales"), &scales)?;
            let turns: Vec<u8> = c.turns().iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.fill(&held, &format!("turns.{name}"), &turns)?;
        }
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: weights.took };
        Ok(Prompt { held, model, loading })
    }

    /// The context of a prompt's states (`TextEncoder::states`).
    pub fn context(&self, states: &[u8]) -> Result<Context> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let row = (Gemma4::STATES * Gemma4::WIDTH) as usize * 2;
        let tokens = states.len() / row;
        ensure!(tokens >= 1 && tokens * row == states.len() && tokens <= self.model.tokens as usize, "states of 1 to {} tokens", self.model.tokens);
        let mut padded = states.to_vec();
        padded.resize(self.model.tokens as usize * row, 0);
        gpu.fill(loaded, "states", &padded)?;
        gpu.fill(loaded, "prompt", &(tokens as u32).to_le_bytes())?;
        gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
        Ok(Context { video: gpu.read(loaded, "video")?, audio: gpu.read(loaded, "audio")? })
    }
}

/// LTX's transformer on the card, laid out for one size of video and audio and a stage's steps.
pub struct Transformer<'a> {
    held: Held<'a>,
    pub model: Layout,
    pub loading: Loading,
    /// Bytes of weights on the card.
    pub weights: u64,
    /// The first frame's learnt vector (`keyframes_abs_pos_embedding`), for another size's `start.video`.
    keyframe: Vec<u8>,
    fps: f32,
    /// Where the 8-bit weights' load went.
    pub packed: Packed,
    affine: crate::affine::Affine,
    /// The latent frame of the video the turns and `start.video` on the card are for (the first of a tile).
    first: std::cell::Cell<u32>,
    /// With a reference video, how strongly it holds (`VideoConditionByReferenceLatent`'s strength): its tokens'
    /// timestep is the step's times `1 - strength`. 1 by default, the makers' (`video_conditioning`'s).
    pub guide_strength: f32,
}

/// A LoRA of LTX-2.5's transformer (an IC-LoRA's, or any other), at a strength: its file, and its layers and rank
/// as the transformer's plan takes them. Its factors are `diffusion_model.{layer}.lora_A.weight` (rank x inputs)
/// and `.lora_B.weight` (outputs x rank), added as `strength B A`, without a scale for the rank or an alpha
/// (`ltx-core`'s `loader/lora.py`).
pub struct LoraWeights {
    pub file: WeightFile,
    pub strength: f32,
    pub lora: Lora,
}

impl LoraWeights {
    pub fn open(path: &std::path::Path, strength: f32) -> Result<LoraWeights> {
        let file = WeightFile::open(path)?;
        // (An IC-LoRA trained on a reference smaller than the video, or slower, places its tokens otherwise.)
        for key in ["reference_downscale_factor", "reference_temporal_scale_factor"] {
            let factor = file.metadata().get(key).map(|v| v.trim().parse::<f64>()).transpose().with_context(|| format!("{key} is not a number"))?;
            ensure!(
                factor.is_none_or(|f| f == 1.0),
                "{}: a reference at {key} {} is not supported yet, only 1",
                path.display(),
                factor.unwrap_or(1.0)
            );
        }
        let mut layers = Vec::new();
        let mut rank = 0;
        for t in file.tensors() {
            let Some(layer) = t.name.strip_prefix("diffusion_model.").and_then(|n| n.strip_suffix(".lora_A.weight")) else {
                continue;
            };
            let b = file.get(&format!("diffusion_model.{layer}.lora_B.weight")).with_context(|| format!("{layer} has an A and no B"))?;
            ensure!(t.shape.len() == 2 && b.shape.len() == 2 && b.shape[1] == t.shape[0], "{layer}: factors of {:?} and {:?}", t.shape, b.shape);
            ensure!(rank == 0 || rank == t.shape[0], "{layer} is of rank {}, the others {rank}", t.shape[0]);
            rank = t.shape[0];
            layers.push(&*Box::leak(layer.to_string().into_boxed_str()));
        }
        ensure!(!layers.is_empty(), "{} holds no LoRA of LTX's transformer (no diffusion_model.*.lora_A.weight)", path.display());
        let layers: &'static [&'static str] = Box::leak(layers.into_boxed_slice());
        Ok(LoraWeights { file, strength, lora: Lora { layers, rank: rank as u32 } })
    }
}

pub use crate::load::Packed;

impl<'a> Transformer<'a> {
    /// The transformer of `file` (the published bf16 one; in 8 bits as `model` says, packed here), with a prompt's
    /// context, for video at `fps` frames a second.
    pub fn load(gpu: &'a Gpu, file: &WeightFile, model: Layout, context: &Context, fps: f32, threads: usize) -> Result<Self> {
        Self::load_staged(gpu, file, model, &[], context, fps, threads)
    }

    /// The same, to be laid out for the `later` stages too (`restage`): blocks the card cannot hold with the rest,
    /// at the largest stage's size, are streamed onto it as each pass comes to them.
    pub fn load_staged(
        gpu: &'a Gpu,
        file: &WeightFile,
        model: Layout,
        later: &[Layout],
        context: &Context,
        fps: f32,
        threads: usize,
    ) -> Result<Self> {
        let start = Instant::now();
        let affine = crate::affine::Affine::from_file(file)?;
        ensure!(!affine.used() || model.lora.rank == 0, "Q4 does not support LoRA merging");
        let laid = |model: Layout| if affine.used() { Layout { group: 0, ..model } } else { model };
        // Metal keeps a single copy of each block. No staging slots to size.
        let later = if cfg!(all(target_os = "macos", target_arch = "aarch64")) { &[][..] } else { later };
        let later = later.iter().map(|&l| affine.plan(laid(l).plan())).collect::<Result<Vec<_>>>()?;
        let held = Held::streamed_for(gpu, affine.plan(laid(model).plan())?, "transformer_blocks.", &later)?;
        let filled = load::weights(gpu, &held, file, threads)?;
        let mut weights = filled.bytes;
        // The 8-bit products: each buffer's tensors packed one after another, rows by rows.
        let (sent, packed) = load::packed(gpu, &held, std::slice::from_ref(file), model.group, threads)?;
        weights += sent;

        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let [video, cross, audio] = model.turns(fps);
        gpu.fill(&held, "turns.video", &to_bytes(&video))?;
        gpu.fill(&held, "turns.video_cross", &to_bytes(&cross))?;
        let keyframe = file.bytes("model.diffusion_model.keyframes_abs_pos_embedding")?.to_vec();
        gpu.fill(&held, "start.video", &model.video_start(&keyframe))?;
        gpu.fill(&held, "counts", &model.counts())?;
        gpu.fill(&held, "context.video", &context.video)?;
        // (Without audio its buffers are read by no call.)
        if model.audio != 0 {
            gpu.fill(&held, "turns.audio", &to_bytes(&audio))?;
            gpu.fill(&held, "context.audio", &context.audio)?;
        }
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        Ok(Transformer { held, model, loading, weights, keyframe, fps, packed, affine, first: std::cell::Cell::new(0), guide_strength: 1.0 })
    }

    /// How many of its blocks are streamed from the machine's memory, and their bytes.
    pub fn streamed(&self) -> (usize, u64) {
        self.held.streamed()
    }

    /// A LoRA's factors onto the card, the strength folded into `B` and `A` transposed (the plan's `{layer}.lora_b`
    /// and `{layer}.lora_a`): for a model laid out with that LoRA.
    pub fn lora(&self, lora: &LoraWeights) -> Result<()> {
        let (gpu, held) = (self.held.gpu, &*self.held);
        let floats = |name: &str| -> Result<Vec<f32>> {
            let t = lora.file.get(name).with_context(|| format!("the LoRA has no tensor named {name}"))?;
            ensure!(t.dtype == diffuse_weights::Dtype::BF16, "{name} is {}, a LoRA of bf16 is expected", t.dtype.name());
            Ok(lora.file.bytes(name)?.as_chunks::<2>().0.iter().map(|b| crate::flux2::from_bf16(u16::from_le_bytes(*b))).collect())
        };
        let bf16 = |v: f32| crate::flux2::to_bf16(v).to_le_bytes();
        let r = lora.lora.rank as usize;
        let names: Vec<String> = held.plan.buffers.iter().filter(|b| b.name.ends_with(".lora_b")).map(|b| b.name.clone()).collect();
        for name in names {
            let layer = name.trim_end_matches(".lora_b");
            let b = floats(&format!("diffusion_model.{layer}.lora_B.weight"))?;
            gpu.fill(held, &name, &b.iter().flat_map(|v| bf16(v * lora.strength)).collect::<Vec<u8>>())?;
            let a = floats(&format!("diffusion_model.{layer}.lora_A.weight"))?;
            let k = a.len() / r;
            let mut t = vec![0u8; a.len() * 2];
            for (i, v) in a.iter().enumerate() {
                let (row, col) = (i / k, i % k);
                t[(col * r + row) * 2..][..2].copy_from_slice(&bf16(*v));
            }
            gpu.fill(held, &format!("{layer}.lora_a"), &t)?;
        }
        Ok(())
    }

    /// The same transformer laid out for another size (the second stage's), its weights and the prompt's context
    /// kept on the card: what depends on the size is made again.
    pub fn restage(&mut self, model: Layout) -> Result<()> {
        ensure!(model.group == self.model.group && model.exact == self.model.exact, "a stage of the same weights");
        let keep = |space: &diffuse_spirv::plan::Space| {
            space.kind == Kind::Weight
                || [".codes", ".scales", ".lora_a", ".lora_b"].iter().any(|e| space.name.ends_with(e))
                || space.name.starts_with("context.")
        };
        ensure!(model.lora.rank == 0 || model.lora.layers == self.model.lora.layers, "a stage with a LoRA follows one with the same LoRA");
        let layout = if self.affine.used() { Layout { group: 0, ..model } } else { model };
        self.held.replan(self.affine.plan(layout.plan())?, keep)?;
        let (gpu, held) = (self.held.gpu, &*self.held);
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let [video, cross, audio] = model.turns(self.fps);
        gpu.fill(held, "turns.video", &to_bytes(&video))?;
        gpu.fill(held, "turns.video_cross", &to_bytes(&cross))?;
        if model.audio != 0 {
            gpu.fill(held, "turns.audio", &to_bytes(&audio))?;
        }
        gpu.fill(held, "start.video", &model.video_start(&self.keyframe))?;
        gpu.fill(held, "counts", &model.counts())?;
        self.model = model;
        self.first.set(0);
        Ok(())
    }

    /// Places the passes that follow on a tile of the video whose first frame is latent frame `first`: its tokens'
    /// turns and the first frame's vector, made again only when the tile's frames change.
    pub fn at(&self, first: u32) -> Result<()> {
        if self.first.get() == first {
            return Ok(());
        }
        let (gpu, held, m) = (self.held.gpu, &*self.held, self.model);
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let [video, cross, _] = m.turns_at(first, self.fps);
        gpu.fill(held, "turns.video", &to_bytes(&video))?;
        gpu.fill(held, "turns.video_cross", &to_bytes(&cross))?;
        gpu.fill(held, "start.video", &m.video_start_at(first, &self.keyframe))?;
        self.first.set(first);
        Ok(())
    }

    /// The timestep's vectors for a stage's noise levels (at most `model.steps`): run once before its passes. With a
    /// reference, its tokens' levels too (each the step's times `1 - guide_strength`).
    pub fn prepare(&self, sigmas: &[f32]) -> Result<()> {
        ensure!(sigmas.len() <= self.model.steps as usize, "the transformer is laid out for {} steps", self.model.steps);
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let mut levels = sigmas.to_vec();
        if self.model.reference {
            levels.resize(self.model.steps as usize, 0.0);
            levels.extend(sigmas.iter().map(|s| s * (1.0 - self.guide_strength)));
        }
        gpu.fill(loaded, "time.input", &Layout::time_input(&levels))?;
        gpu.run_plan(loaded, 0..self.model.preparing(), 1)?;
        Ok(())
    }

    /// The streams after block `block` of a pass at the first prepared level (tokens x width bf16 each): to find
    /// where a pass parts from the reference's.
    pub fn streams_after(&self, block: u32, video: &[u8], audio: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let m = self.model;
        let row = 128 * 2;
        let pad = |x: &[u8], rows: u32| {
            let mut v = x.to_vec();
            v.resize(rows as usize * row, 0);
            v
        };
        gpu.fill(loaded, "latent.video", &pad(video, m.video_rows()))?;
        gpu.fill(loaded, "latent.audio", &pad(audio, m.audio_rows()))?;
        let prefix = format!("{block} ");
        let end = loaded.plan.calls.iter().rposition(|c| c.label.starts_with(&prefix)).context("no such block")? + 1;
        gpu.run_plan(loaded, m.preparing()..end, 1)?;
        let mut v = gpu.read(loaded, "stream.video")?;
        v.truncate(m.video_tokens() as usize * 4096 * 2);
        let mut a = gpu.read(loaded, "stream.audio")?;
        a.truncate(m.audio as usize * 2048 * 2);
        Ok((v, a))
    }

    /// Block `block` alone on streams given (video tokens x 4096 bf16, audio tokens x 2048), at the first prepared
    /// level: the streams after it. To tell a block's own error from what the blocks before it handed on.
    pub fn block_alone(&self, block: u32, video: &[u8], audio: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);

        let pad = |x: &[u8], bytes: u64| {
            let mut v = x.to_vec();
            v.resize(bytes as usize, 0);
            v
        };
        let bytes = |name: &str| loaded.plan.buffers.iter().find(|b| b.name == name).map(|b| b.bytes).unwrap_or(0);
        gpu.fill(loaded, "stream.video", &pad(video, bytes("stream.video")))?;
        gpu.fill(loaded, "stream.audio", &pad(audio, bytes("stream.audio")))?;
        let prefix = format!("{block} ");
        let calls = &loaded.plan.calls;
        let first = calls.iter().position(|c| c.label.starts_with(&prefix)).context("no such block")?;
        let end = calls.iter().rposition(|c| c.label.starts_with(&prefix)).context("no such block")? + 1;
        gpu.run_plan(loaded, first..end, 1)?;
        let mut v = gpu.read(loaded, "stream.video")?;
        v.truncate(video.len());
        let mut a = gpu.read(loaded, "stream.audio")?;
        a.truncate(audio.len());
        Ok((v, a))
    }

    /// A buffer as it is right after the call labelled `label` of a pass at the first prepared level, from the
    /// start of the pass: to find where a pass parts from the reference's.
    pub fn after(&self, label: &str, buffer: &str, video: &[u8], audio: &[u8]) -> Result<Vec<u8>> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let m = self.model;
        let pad = |x: &[u8], rows: u32| {
            let mut v = x.to_vec();
            v.resize(rows as usize * 256, 0);
            v
        };
        gpu.fill(loaded, "latent.video", &pad(video, m.video_rows()))?;
        gpu.fill(loaded, "latent.audio", &pad(audio, m.audio_rows()))?;
        let end = loaded.plan.calls.iter().position(|c| c.label == label).with_context(|| format!("no call labelled {label}"))? + 1;
        // (A call of the preparation: from the start of it.)
        let start = if end <= m.preparing() { 0 } else { m.preparing() };
        gpu.run_plan(loaded, start..end, 1)?;
        gpu.read(loaded, buffer)
    }

    /// For a check: the pass at step `step` run from its start to call `end` (of the pass) `times` times, as one
    /// submission; how many different results there were (of the buffers the last call binds, the weights aside).
    pub fn distinct_results(&self, step: usize, video: &[u8], audio: &[u8], end: usize, times: usize) -> Result<usize> {
        use std::hash::{Hash as _, Hasher as _};
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let m = self.model;
        let pad = |x: &[u8], rows: u32| {
            let mut v = x.to_vec();
            v.resize(rows as usize * 256, 0);
            v
        };
        let shifts = m.shifts();
        let by: Vec<(&str, u64)> = shifts.names.iter().zip(shifts.bytes).map(|(n, b)| (*n, b * step as u64)).collect();
        let end = m.preparing().saturating_add(end).min(loaded.plan.calls.len());
        let mut seen = std::collections::HashSet::new();
        for _ in 0..times {
            gpu.fill(loaded, "latent.video", &pad(video, m.video_rows()))?;
            gpu.fill(loaded, "latent.audio", &pad(audio, m.audio_rows()))?;
            gpu.run_plan_shifted(loaded, m.preparing()..end, 1, &by)?;
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for (buffer, _) in &loaded.plan.calls[end - 1].binds {
                let space = &loaded.plan.buffers[*buffer];
                if space.kind == Kind::Weight || space.name.ends_with(".codes") || space.name.ends_with(".scales") {
                    continue;
                }
                gpu.read(loaded, &space.name)?.hash(&mut h);
            }
            seen.insert(h.finish());
        }
        Ok(seen.len())
    }

    /// For a check: the pass at step `step` run to call `calls.start`, then each call of `calls` run `trials` times
    /// alone from the same state (the buffers it binds written back before each); the calls whose results were
    /// not all the same, with how many different ones.
    pub fn racing_calls(
        &self,
        step: usize,
        video: &[u8],
        audio: &[u8],
        calls: std::ops::Range<usize>,
        trials: usize,
    ) -> Result<Vec<(String, usize)>> {
        use std::hash::{Hash as _, Hasher as _};
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let m = self.model;
        let pad = |x: &[u8], rows: u32| {
            let mut v = x.to_vec();
            v.resize(rows as usize * 256, 0);
            v
        };
        let shifts = m.shifts();
        let by: Vec<(&str, u64)> = shifts.names.iter().zip(shifts.bytes).map(|(n, b)| (*n, b * step as u64)).collect();
        gpu.fill(loaded, "latent.video", &pad(video, m.video_rows()))?;
        gpu.fill(loaded, "latent.audio", &pad(audio, m.audio_rows()))?;
        let first = m.preparing();
        gpu.run_plan_shifted(loaded, first..first + calls.start, 1, &by)?;
        let mut racing = Vec::new();
        for c in calls {
            let c = first + c;
            if c >= loaded.plan.calls.len() {
                break;
            }
            let mut names: Vec<String> = Vec::new();
            for (buffer, _) in &loaded.plan.calls[c].binds {
                let space = &loaded.plan.buffers[*buffer];
                if space.kind != Kind::Weight && !space.name.ends_with(".codes") && !space.name.ends_with(".scales") && !names.contains(&space.name) {
                    names.push(space.name.clone());
                }
            }
            let saved: Vec<Vec<u8>> = names.iter().map(|n| gpu.read(loaded, n)).collect::<Result<_>>()?;
            // The buffers the call changes: only those are written back and compared.
            gpu.run_plan_shifted(loaded, c..c + 1, 1, &by)?;
            let mut changed = Vec::new();
            for (n, before) in names.iter().zip(&saved) {
                if gpu.read(loaded, n)? != *before {
                    changed.push((n.clone(), before));
                }
            }
            let mut seen = std::collections::HashSet::new();
            for _ in 0..trials {
                for (n, bytes) in &changed {
                    gpu.fill(loaded, n, bytes)?;
                }
                gpu.run_plan_shifted(loaded, c..c + 1, 1, &by)?;
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for (n, _) in &changed {
                    gpu.read(loaded, n)?.hash(&mut h);
                }
                seen.insert(h.finish());
            }
            if seen.len() > 1 {
                racing.push((format!("{} (call {})", loaded.plan.calls[c].label, c - first), seen.len()));
            }
        }
        Ok(racing)
    }

    /// The label of call `index` of a pass.
    pub fn label(&self, index: usize) -> String {
        self.held.plan.calls.get(self.model.preparing() + index).map(|c| c.label.clone()).unwrap_or_default()
    }

    /// One pass at step `step` of the prepared levels: the velocities of the video's and the audio's latents
    /// (tokens x 128 bf16 each), and the time on the card. With a reference, `video` is the video's tokens then the
    /// reference's, and the velocities are the video's.
    pub fn pass(&self, step: usize, video: &[u8], audio: &[u8]) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let m = self.model;
        let row = 128 * 2;
        ensure!(
            video.len() == m.sequence() as usize * row && audio.len() == m.audio as usize * row,
            "latents of the size the transformer is laid out for"
        );
        let pad = |x: &[u8], rows: u32| {
            let mut v = x.to_vec();
            v.resize(rows as usize * row, 0);
            v
        };
        gpu.fill(loaded, "latent.video", &pad(video, m.video_rows()))?;
        if m.audio != 0 {
            gpu.fill(loaded, "latent.audio", &pad(audio, m.audio_rows()))?;
        }
        let shifts = m.shifts();
        let by: Vec<(&str, u64)> = shifts.names.iter().zip(shifts.bytes).map(|(n, b)| (*n, b * step as u64)).collect();
        let took = gpu.run_plan_shifted(loaded, m.preparing()..loaded.plan.calls.len(), 1, &by)?;
        let mut v = gpu.read(loaded, "velocity.video")?;
        v.truncate(m.video_tokens() as usize * row);
        let a = if m.audio == 0 {
            Vec::new()
        } else {
            let mut a = gpu.read(loaded, "velocity.audio")?;
            a.truncate(audio.len());
            a
        };
        ensure!(floats(&v).chain(floats(&a)).all(f32::is_finite), "non-finite LTX velocity at step {}", step + 1);
        Ok((v, a, took))
    }
}

/// The video autoencoder's encoder on the card, for frames of one size.
pub struct Encoder<'a> {
    held: Held<'a>,
    pub model: VideoEncoder,
    pub loading: Loading,
}

impl<'a> Encoder<'a> {
    /// From the convolutional autoencoder's file.
    pub fn load(gpu: &'a Gpu, file: &WeightFile, model: VideoEncoder) -> Result<Self> {
        let start = Instant::now();
        let held = Held::new(gpu, model.plan())?;
        let weights = crate::ltx_video::weights(gpu, &held, file, file)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights };
        Ok(Encoder { held, model, loading })
    }

    /// The latent of frames (`VideoEncoder::pixels` of them, red, green and blue bytes): `frames x rows x cols`
    /// tokens of 128 bf16, normalised, and the time on the card.
    pub fn encode(&self, rgb: &[u8]) -> Result<(Vec<u8>, std::time::Duration)> {
        self.encode_pixels(&self.model.pixels_of(rgb)?)
    }

    /// `encode` of frames read as `source` says: bytes as they are, or bytes in an HDR working space.
    fn encode_as(&self, rgb: &[u8], source: Option<crate::hdr::Source>) -> Result<(Vec<u8>, std::time::Duration)> {
        match source {
            None => self.encode(rgb),
            Some(source) => self.encode_pixels(&self.model.pixels_of_values(&crate::hdr::working_frames(source, rgb))?),
        }
    }

    fn encode_pixels(&self, pixels: &[u8]) -> Result<(Vec<u8>, std::time::Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        gpu.fill(loaded, "pixels", pixels)?;
        let took = gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
        Ok((gpu.read(loaded, "latent")?, took))
    }

    /// The latent of frames encoded tile by tile over `tiles` (latent cells; this encoder laid out for one tile), as
    /// the makers' `tiled_encode` does: each tile's frames from frame `8 x` its first latent frame (on to `8 (last - 1)
    /// + 1`) and pixels from `32 x` its first row and column, encoded alone, its latent weighted by its blend masks
    /// (in time fading in from 0, `compute_trapezoidal_mask_1d(..., True)`; in space not), added up in floats and
    /// divided by the weights' sum. With one tile, `encode`'s latent.
    pub fn encode_tiled(&self, rgb: &[u8], tiles: &Grid) -> Result<(Vec<u8>, std::time::Duration)> {
        self.encode_tiled_as(rgb, tiles, None)
    }

    /// `encode_tiled` of SDR frames in an HDR working space (ACEScct, as the makers' HDR pipeline encodes its
    /// reference), each tile's pixels made from its bytes as it is encoded, so the frames are never all floats.
    pub fn encode_tiled_working(&self, rgb: &[u8], tiles: &Grid, source: crate::hdr::Source) -> Result<(Vec<u8>, std::time::Duration)> {
        self.encode_tiled_as(rgb, tiles, Some(source))
    }

    fn encode_tiled_as(&self, rgb: &[u8], tiles: &Grid, source: Option<crate::hdr::Source>) -> Result<(Vec<u8>, std::time::Duration)> {
        let m = self.model;
        ensure!(tiles.tile() == [m.frames, m.rows, m.cols], "the encoder is laid out for the tiles");
        if tiles.tiles().len() == 1 {
            return self.encode_as(rgb, source);
        }
        let [f, r, c] = tiles.shape.map(|v| v as usize);
        let (height, width) = (32 * r, 32 * c);
        ensure!(rgb.len() == (8 * (f - 1) + 1) * height * width * 3, "the frames are the latent's size");
        let masks: [Vec<Vec<f32>>; 3] =
            [0, 1, 2].map(|a| tiles.spans[a].iter().map(|s| crate::tiles::trapezoid(s.len, s.left, s.right, a == 0)).collect());
        let sums: [Vec<f32>; 3] = [0, 1, 2].map(|a| {
            let mut sum = vec![0f32; tiles.shape[a] as usize];
            for (s, w) in tiles.spans[a].iter().zip(&masks[a]) {
                for (k, v) in w.iter().enumerate() {
                    sum[s.start as usize + k] += v;
                }
            }
            sum
        });
        let (pf, ph, pw) = m.pixels();
        let (pf, ph, pw) = (pf as usize, ph as usize, pw as usize);
        const LATENT: usize = 128;
        use crate::flux2::{from_bf16, to_bf16};
        let mut sum = vec![0f32; f * r * c * LATENT];
        let mut took = std::time::Duration::ZERO;
        let mut crop = vec![0u8; pf * ph * pw * 3];
        for tile in tiles.tiles() {
            let [f0, r0, c0] = tiles.start(tile).map(|v| v as usize);
            let (t0, y0, x0) = (8 * f0, 32 * r0, 32 * c0);
            for t in 0..pf {
                for y in 0..ph {
                    let from = (((t0 + t) * height + y0 + y) * width + x0) * 3;
                    let to = (t * ph + y) * pw * 3;
                    crop[to..to + pw * 3].copy_from_slice(&rgb[from..from + pw * 3]);
                }
            }
            let (latent, t) = self.encode_as(&crop, source)?;
            took += t;
            let [wf, wr, wc] = [0, 1, 2].map(|a| &masks[a][tile[a]]);
            let (tr, tc) = (m.rows as usize, m.cols as usize);
            for (cell, v) in latent.as_chunks::<2>().0.chunks(LATENT).enumerate() {
                let (lf, lr, lc) = (cell / (tr * tc), (cell / tc) % tr, cell % tc);
                let weight = wf[lf] * wr[lr] * wc[lc];
                let at = (((f0 + lf) * r + r0 + lr) * c + c0 + lc) * LATENT;
                for (s, b) in sum[at..at + LATENT].iter_mut().zip(v) {
                    *s += weight * from_bf16(u16::from_le_bytes(*b));
                }
            }
        }
        let mut out = Vec::with_capacity(sum.len() * 2);
        for (cell, v) in sum.chunks(LATENT).enumerate() {
            let weight = sums[0][cell / (r * c)] * sums[1][(cell / c) % r] * sums[2][cell % c];
            out.extend(v.iter().flat_map(|s| to_bf16(s / weight).to_le_bytes()));
        }
        Ok((out, took))
    }
}

/// The video autoencoder's decoder on the card, for latents of one size.
pub struct Decoder<'a> {
    held: Held<'a>,
    pub model: VideoDecoder,
    pub loading: Loading,
}

impl<'a> Decoder<'a> {
    /// From the convolutional autoencoder's file.
    pub fn load(gpu: &'a Gpu, file: &WeightFile, model: VideoDecoder) -> Result<Self> {
        let start = Instant::now();
        let held = Held::new(gpu, model.plan())?;
        let weights = crate::ltx_video::weights(gpu, &held, file, file)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights };
        Ok(Decoder { held, model, loading })
    }

    /// The frames of a latent (`frames x rows x cols` tokens of 128 bf16): `VideoDecoder::frames`' bytes, and the
    /// time on the card.
    pub fn decode(&self, latent: &[u8]) -> Result<(Vec<u8>, std::time::Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        gpu.fill(loaded, "latent", latent)?;
        let took = gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
        let patches = gpu.read(loaded, "patches")?;
        Ok((self.model.frames(&patches), took))
    }

    /// The decoder's last numbers before they are frames (`patches`), for a check.
    pub fn patches(&self, latent: &[u8]) -> Result<Vec<u8>> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        gpu.fill(loaded, "latent", latent)?;
        gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
        gpu.read(loaded, "patches")
    }

    /// The frames of a latent decoded tile by tile over `tiles` (this decoder laid out for one tile), as the makers'
    /// `tiled_decode` does: each tile decoded as a video of its own, its pixels weighted by its blend masks in
    /// pixels (`map_spatial_slice`, `map_temporal_slice`: a tile after the first in time fades in from 0 at its first
    /// frame, the one its first latent frame makes alone), added up in floats and divided by the weights' sum, which
    /// is not 1 where frames are shared. Frames are made into bytes as soon as no later tile reaches them. With one
    /// tile, `decode`'s frames.
    pub fn decode_tiled(&self, latent: &[u8], tiles: &Grid) -> Result<(Vec<u8>, std::time::Duration)> {
        let [f, r, c] = tiles.shape.map(|v| v as usize);
        let frame = 32 * r * 32 * c * 3;
        let mut out = vec![0u8; (8 * (f - 1) + 1) * frame];
        let took = self.decode_tiled_with(latent, tiles, false, &mut |t, values| {
            for (o, v) in out[t * frame..(t + 1) * frame].iter_mut().zip(values) {
                *o = crate::ltx_video::byte(*v);
            }
            Ok(())
        })?;
        Ok((out, took))
    }

    /// `decode_tiled`, each frame handed to `emit` (its index, then `height x width x 3` values, -1 to 1) as soon as
    /// no later tile reaches it, so that a long video's frames are never all held. With `float`, the decoder's last
    /// numbers as floats; else rounded to bf16 as the makers' bf16 decoder makes them.
    pub fn decode_tiled_with(
        &self,
        latent: &[u8],
        tiles: &Grid,
        float: bool,
        emit: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<std::time::Duration> {
        let m = self.model;
        ensure!(tiles.tile() == [m.frames, m.rows, m.cols], "the decoder is laid out for the tiles");
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let [f, r, c] = tiles.shape.map(|v| v as usize);
        let lengths = [8 * (f - 1) + 1, 32 * r, 32 * c];
        let (count, height, width) = (lengths[0], lengths[1], lengths[2]);
        let pixels = |axis: usize, s: &Span| -> (usize, Vec<f32>) {
            if axis == 0 {
                let left = if s.left == 0 { 0 } else { 1 + 8 * (s.left - 1) };
                (8 * s.start as usize, crate::tiles::trapezoid(1 + 8 * (s.len - 1), left, 8 * s.right, true))
            } else {
                (32 * s.start as usize, crate::tiles::trapezoid(32 * s.len, 32 * s.left, 32 * s.right, false))
            }
        };
        let masks: [Vec<(usize, Vec<f32>)>; 3] = [0, 1, 2].map(|a| tiles.spans[a].iter().map(|s| pixels(a, s)).collect());
        let sums: [Vec<f32>; 3] = [0, 1, 2].map(|a| {
            let mut sum = vec![0f32; lengths[a]];
            for (start, w) in &masks[a] {
                for (k, v) in w.iter().enumerate() {
                    sum[start + k] += v;
                }
            }
            sum
        });
        let frame = height * width * 3;
        let mut open: std::collections::BTreeMap<usize, Vec<f32>> = std::collections::BTreeMap::new();
        let mut took = std::time::Duration::ZERO;
        for (ti, (t0, wt)) in masks[0].iter().enumerate() {
            for (ri, (y0, wy)) in masks[1].iter().enumerate() {
                for (ci, (x0, wx)) in masks[2].iter().enumerate() {
                    gpu.fill(loaded, "latent", &tiles.gather(latent, 128 * 2, [ti, ri, ci]))?;
                    took += gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
                    let mut values = m.values(&gpu.read(loaded, "patches")?);
                    if !float {
                        values.iter_mut().for_each(|v| *v = crate::ltx_video::bf16(*v));
                    }
                    let (th, tw) = (wy.len(), wx.len());
                    for (k, &a) in wt.iter().enumerate() {
                        if a == 0.0 {
                            continue;
                        }
                        let sum = open.entry(t0 + k).or_insert_with(|| vec![0f32; frame]);
                        for (y, &b) in wy.iter().enumerate() {
                            let (to, from) = (((y0 + y) * width + x0) * 3, (k * th + y) * tw * 3);
                            for (x, &cw) in wx.iter().enumerate() {
                                let w = a * b * cw;
                                for ch in 0..3 {
                                    sum[to + 3 * x + ch] += w * values[from + 3 * x + ch];
                                }
                            }
                        }
                    }
                }
            }
            // The frames before the next tile in time are whole.
            let done = masks[0].get(ti + 1).map_or(count, |next| next.0);
            let whole: Vec<usize> = open.range(..done).map(|(t, _)| *t).collect();
            for t in whole {
                let mut sum = open.remove(&t).expect("an open frame");
                for y in 0..height {
                    for x in 0..width {
                        let weight = sums[0][t] * sums[1][y] * sums[2][x];
                        for ch in 0..3 {
                            sum[(y * width + x) * 3 + ch] /= weight;
                        }
                    }
                }
                emit(t, &sum)?;
            }
        }
        ensure!(open.is_empty(), "every frame made");
        Ok(took)
    }
}

/// The video decoder's tiles in latent cells (frames, rows, columns) and what neighbours share: the makers' default
/// in pixels (`TileSizeConfig.default()`: 768 sharing 64) and their 24 frames shared, but 121 frames a tile rather
/// than 80, as a 5 s clip of 768 x 512 decodes whole on a 24 GB card.
pub const DECODE_TILE: [u32; 3] = [16, 24, 24];
pub const DECODE_OVERLAP: [u32; 3] = [3, 2, 2];

/// The latent upsampler on the card, for latents of one size.
pub struct Upsampler<'a> {
    held: Held<'a>,
    pub model: UpsamplerPlan,
    pub loading: Loading,
}

impl<'a> Upsampler<'a> {
    /// From the upsampler's file, with the statistics of the video autoencoder's.
    pub fn load(gpu: &'a Gpu, file: &WeightFile, vae: &WeightFile, model: UpsamplerPlan) -> Result<Self> {
        let start = Instant::now();
        let held = Held::new(gpu, model.plan())?;
        let weights = crate::ltx_video::weights(gpu, &held, file, vae)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights };
        Ok(Upsampler { held, model, loading })
    }

    /// A latent twice as many pixels (`frames x 2 rows x 2 cols` tokens), and the time on the card.
    pub fn upsample(&self, latent: &[u8]) -> Result<(Vec<u8>, std::time::Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        gpu.fill(loaded, "latent", latent)?;
        let took = gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
        Ok((gpu.read(loaded, "upsampled")?, took))
    }
}

/// A sound decoded, each stage kept: the 16 kHz sound (clamped), the extension's spectrogram, its residual, and
/// the 48 kHz result (left and right); the time on the card and on the CPU.
pub struct Sound {
    pub wave16: [Vec<f32>; 2],
    pub mel: Vec<[Vec<f32>; 2]>,
    pub residual: [Vec<f32>; 2],
    pub samples: [Vec<f32>; 2],
    pub card: std::time::Duration,
    pub cpu: std::time::Duration,
}

/// A sound's left and right samples.
pub type Stereo = [Vec<f32>; 2];

/// The sound decoder on the card (`ltx_audio`), for latents of one length.
pub struct SoundDecoder<'a> {
    vocoder: Held<'a>,
    extension: Held<'a>,
    pub model: crate::ltx_audio::AudioDecoder,
    /// The extension's STFT bases and mel filters (floats, from the file).
    basis: Vec<f32>,
    filters: Vec<f32>,
    threads: usize,
    pub loading: Loading,
}

impl<'a> SoundDecoder<'a> {
    pub fn load(gpu: &'a Gpu, file: &WeightFile, model: crate::ltx_audio::AudioDecoder, threads: usize) -> Result<Self> {
        let start = Instant::now();
        let (built, extended) = (model.vocoder(), model.extension());
        let vocoder = Held::new(gpu, built.plan)?;
        let extension = Held::new(gpu, extended.plan)?;
        let mut weights = crate::ltx_audio::weights(gpu, &vocoder, &built.recipes, file)?;
        weights += crate::ltx_audio::weights(gpu, &extension, &extended.recipes, file)?;
        let floats = |name: &str| -> Result<Vec<f32>> {
            Ok(file
                .bytes(name)
                .with_context(|| format!("{}: no tensor {name}", file.path().display()))?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| crate::flux2::from_bf16(u16::from_le_bytes(*b)))
                .collect())
        };
        let basis = floats("vocoder.mel_stft.stft_fn.forward_basis")?;
        let filters = floats("vocoder.mel_stft.mel_basis")?;
        let loading = Loading { ready: start.elapsed(), compiling: vocoder.compiling + extension.compiling, weights };
        Ok(SoundDecoder { vocoder, extension, model, basis, filters, threads, loading })
    }

    /// The decoder's spectrogram as the vocoder read it (rows of [left, right] bins), from the last decode.
    pub fn spectrogram(&self) -> Result<Vec<[Vec<f32>; 2]>> {
        let bytes = self.vocoder.gpu.read(&self.vocoder, "mel")?;
        let numbers: Vec<f32> = bytes.as_chunks::<2>().0.iter().map(|b| half::f16::from_bits(u16::from_le_bytes(*b)).to_f32()).collect();
        let (rows, pad) = (self.model.rows() as usize, 32usize);
        Ok((0..rows).map(|r| [0, 1].map(|s| numbers[((pad + r) * 2 + s) * 64..((pad + r) * 2 + s + 1) * 64].to_vec())).collect())
    }

    /// A decoder layer's result, for a check: the plan run to the last call whose label starts with `label` (a
    /// convolution), its result's `frames x bins` pixels of `channels`, channels first.
    pub fn probe(&self, latent: &[u8], label: &str, frames: u32, bins: u32, channels: u32) -> Result<Vec<f32>> {
        let (gpu, vocoder) = (self.vocoder.gpu, &*self.vocoder);
        let last = vocoder.plan.calls.iter().rposition(|c| c.label.starts_with(label)).with_context(|| format!("no call {label}"))?;
        gpu.fill(vocoder, "latent", latent)?;
        gpu.run_plan(vocoder, 0..last + 1, 1)?;
        let (buffer, at) = vocoder.plan.calls[last].binds[2];
        let bytes = gpu.read(vocoder, &vocoder.plan.buffers[buffer].name)?;
        let video = diffuse_spirv::video::Video::new(frames, 1, bins);
        let image = video.image;
        let mut out = vec![0f32; (channels * frames * bins) as usize];
        for c in 0..channels {
            for f in 0..frames {
                for m in 0..bins {
                    let i = at as usize + (((f * image.pixels() + image.at(0, m)) * channels + c) * 2) as usize;
                    out[((c * frames + f) * bins + m) as usize] = crate::flux2::from_bf16(u16::from_le_bytes([bytes[i], bytes[i + 1]]));
                }
            }
        }
        Ok(out)
    }

    /// A vocoder layer's result, for a check: the plan run to the last call whose label starts with `label`, its
    /// result's `len` rows of `channels` (of `elem`, from `row` on of the buffer it writes), channels first.
    /// From `extension_mel` when given, the extension's plan.
    #[allow(clippy::too_many_arguments)]
    pub fn probe_line(
        &self,
        latent: &[u8],
        extension_mel: Option<&[[Vec<f32>; 2]]>,
        label: &str,
        len: u32,
        channels: u32,
        elem: diffuse_spirv::Elem,
        row: u32,
    ) -> Result<Vec<f32>> {
        let gpu = self.vocoder.gpu;
        let vocoder = if extension_mel.is_some() && !latent.is_empty() { &*self.extension } else { &*self.vocoder };
        let last = vocoder.plan.calls.iter().rposition(|c| c.label.starts_with(label)).with_context(|| format!("no call {label}"))?;
        // (An empty latent: the vocoder from the spectrogram given, its plan from its first convolution.)
        let mut first = 0;
        match extension_mel {
            Some(mel) if latent.is_empty() => {
                gpu.fill(vocoder, "mel", &crate::ltx_audio::AudioDecoder::mel_line(mel, false))?;
                first = vocoder.plan.calls.iter().position(|c| c.label.starts_with("vocoder.vocoder.conv_pre")).context("no vocoder")?;
            }
            Some(mel) => gpu.fill(vocoder, "mel", &crate::ltx_audio::AudioDecoder::mel_line(mel, self.model.split))?,
            None => gpu.fill(vocoder, "latent", latent)?,
        }
        gpu.run_plan(vocoder, first..last + 1, 1)?;
        let call = &vocoder.plan.calls[last];
        // A product writes its third buffer, an elementwise kernel its last.
        let (buffer, _) = if label.ends_with("Snake") || label.ends_with("mean") { *call.binds.last().unwrap() } else { call.binds[2] };
        let bytes = gpu.read(vocoder, &vocoder.plan.buffers[buffer].name)?;
        let eb = elem.bytes() as usize;
        let mut out = vec![0f32; (len * channels) as usize];
        for r in 0..len as usize {
            for c in 0..channels as usize {
                let i = ((row as usize + r) * channels as usize + c) * eb;
                out[c * len as usize + r] = match elem {
                    diffuse_spirv::Elem::F32 => f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()),
                    _ => half::f16::from_bits(u16::from_le_bytes([bytes[i], bytes[i + 1]])).to_f32(),
                };
            }
        }
        Ok(out)
    }

    /// The vocoders alone from a given spectrogram (rows of [left, right] bins, as the decoder makes them), for a
    /// check: the 16 kHz sound (not clamped) and the extension's residual from a given spectrogram of its own.
    pub fn vocode(&self, mel: &[[Vec<f32>; 2]], extension_mel: &[[Vec<f32>; 2]]) -> Result<(Stereo, Stereo)> {
        let (gpu, vocoder, extension) = (self.vocoder.gpu, &*self.vocoder, &*self.extension);
        let sides = |bytes: &[u8]| -> [Vec<f32>; 2] {
            let all: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            [0, 1].map(|s| all.as_chunks::<16>().0.iter().map(|row| row[s]).collect())
        };
        let first = vocoder.plan.calls.iter().position(|c| c.label.starts_with("vocoder.vocoder.conv_pre")).context("no vocoder")?;
        gpu.fill(vocoder, "mel", &crate::ltx_audio::AudioDecoder::mel_line(mel, false))?;
        gpu.run_plan(vocoder, first..vocoder.plan.calls.len(), 1)?;
        let wave16 = sides(&gpu.read(vocoder, "wave")?);
        gpu.fill(extension, "mel", &crate::ltx_audio::AudioDecoder::mel_line(extension_mel, self.model.split))?;
        gpu.run_plan(extension, 0..extension.plan.calls.len(), 1)?;
        Ok((wave16, sides(&gpu.read(extension, "residual")?)))
    }

    /// The sound of a latent (`tokens` tokens of 128 bf16, as the transformer makes them).
    pub fn decode(&self, latent: &[u8]) -> Result<Sound> {
        let (gpu, vocoder, extension) = (self.vocoder.gpu, &*self.vocoder, &*self.extension);
        // Two numbers of each row of 16: the left and the right.
        let sides = |bytes: &[u8]| -> [Vec<f32>; 2] {
            let all: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            [0, 1].map(|s| all.as_chunks::<16>().0.iter().map(|row| row[s]).collect())
        };
        gpu.fill(vocoder, "latent", latent)?;
        let mut card = gpu.run_plan(vocoder, 0..vocoder.plan.calls.len(), 1)?;
        let wave16 = sides(&gpu.read(vocoder, "wave")?).map(|s| s.into_iter().map(|v| v.clamp(-1.0, 1.0)).collect::<Vec<f32>>());
        let start = Instant::now();
        let mel = crate::ltx_audio::spectrogram(&wave16, &self.basis, &self.filters, self.threads);
        let mut cpu = start.elapsed();
        gpu.fill(extension, "mel", &crate::ltx_audio::AudioDecoder::mel_line(&mel, self.model.split))?;
        card += gpu.run_plan(extension, 0..extension.plan.calls.len(), 1)?;
        let residual = sides(&gpu.read(extension, "residual")?);
        let start = Instant::now();
        let samples = [0, 1].map(|s| {
            let skip = crate::ltx_audio::resampled(&wave16[s]);
            residual[s].iter().zip(skip).map(|(r, k)| crate::flux2::from_bf16(crate::flux2::to_bf16((r + k).clamp(-1.0, 1.0)))).collect()
        });
        cpu += start.elapsed();
        Ok(Sound { wave16, mel, residual, samples, card, cpu })
    }
}

/// The distilled pipeline's noise levels: the first stage's (at half the size), then the second's (at the size,
/// from the first's result upsampled and noised again to its first level).
pub const STAGE1: [f32; 9] = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0];
pub const STAGE2: [f32; 4] = [0.909375, 0.725, 0.421875, 0.0];

/// Where the sampler's noise comes from: each draw `numbers` normal numbers as bf16 bytes, in the makers' order
/// (the first stage's video and audio; at each step but the last, its video's then its audio's; the second stage's
/// video and audio; its steps').
pub trait Noise {
    fn draw(&mut self, numbers: usize) -> Vec<u8>;
}

/// Normal numbers of a seed (xoshiro256++ seeded by splitmix64, Box-Muller), rounded to bf16 as the makers' noise is
/// drawn. Not their numbers: PyTorch's generator on a GPU is its own.
pub struct Gaussian {
    state: [u64; 4],
}

impl Gaussian {
    pub fn new(seed: u64) -> Gaussian {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Gaussian { state: [next(), next(), next(), next()] }
    }

    fn next(&mut self) -> u64 {
        let s = &mut self.state;
        let out = (s[0].wrapping_add(s[3])).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// A number in (0, 1].
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }
}

impl Noise for Gaussian {
    fn draw(&mut self, numbers: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(numbers * 2);
        while out.len() < numbers * 2 {
            let (r, angle) = ((-2.0 * self.unit().ln()).sqrt(), std::f64::consts::TAU * self.unit());
            for v in [r * angle.cos(), r * angle.sin()] {
                if out.len() < numbers * 2 {
                    out.extend(crate::flux2::to_bf16(v as f32).to_le_bytes());
                }
            }
        }
        out
    }
}

/// bf16 bytes as floats.
fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes.as_chunks::<2>().0.iter().map(|b| crate::flux2::from_bf16(u16::from_le_bytes(*b)))
}

/// A latent noised to level `level` from `latent` (both bf16): `torch.lerp(latent, noise, level)` in floats as a GPU
/// computes it for a level of a half or more (`noise - (noise - latent) (1 - level)`), rounded to bf16.
pub fn renoised(latent: &[u8], noise: &[u8], level: f32) -> Vec<u8> {
    let rest = 1.0 - level;
    floats(latent)
        .zip(floats(noise))
        .flat_map(|(x, n)| {
            let v = if level >= 0.5 { n - (n - x) * rest } else { x + level * (n - x) };
            crate::flux2::to_bf16(v).to_le_bytes()
        })
        .collect()
}

/// One ancestral Euler step (eta 1) from level `sigma` to `next` (not 0): `ltx-core`'s `EulerAncestralDiffusionStep`
/// in floats, rounded to bf16.
pub fn ancestral(latent: &[u8], denoised: &[u8], sigma: f32, next: f32, noise: &[u8]) -> Vec<u8> {
    let ratio = 1.0 + (next / sigma - 1.0);
    let down = next * ratio;
    let down_ratio = down / sigma;
    let (alpha_next, alpha_down) = (1.0 - next, 1.0 - down);
    let renoise = (next * next - down * down * (alpha_next * alpha_next) / (alpha_down * alpha_down)).max(0.0).sqrt();
    let scale = alpha_next / alpha_down;
    floats(latent)
        .zip(floats(denoised))
        .zip(floats(noise))
        .flat_map(|((x, d), n)| {
            let v = down_ratio * x + (1.0 - down_ratio) * d;
            crate::flux2::to_bf16(scale * v + n * renoise).to_le_bytes()
        })
        .collect()
}

/// The denoised latents of one step at level `sigma`, made tile by tile over `tiles` (the transformer laid out for
/// one tile): each tile's video weighted by its blend masks and added up, the audio's averaged over the tiles, as
/// every tile sees all of it (`TiledDiffusionModel`); in floats, then rounded to bf16. With one tile, the pass's own
/// denoised latents. With a guide (a reference video's latent, the video's size), each tile's tokens are followed by
/// the guide's of the same cells, clean.
pub fn denoised(
    transformer: &Transformer,
    tiles: &Grid,
    step: usize,
    sigma: f32,
    video: &[u8],
    audio: &[u8],
    guide: Option<&[u8]>,
) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
    let row = 128 * 2;
    let all = tiles.tiles();
    let (mut sum_v, mut sum_a) = (vec![0f32; video.len() / 2], vec![0f32; audio.len() / 2]);
    let mut took = std::time::Duration::ZERO;
    for &tile in &all {
        transformer.at(tiles.start(tile)[0])?;
        let mut latent = tiles.gather(video, row, tile);
        let own = latent.len();
        if let Some(guide) = guide {
            latent.extend(tiles.gather(guide, row, tile));
        }
        let (v, a, t) = transformer.pass(step, &latent, audio)?;
        took += t;
        tiles.add(&mut sum_v, 128, tile, &floats(&Layout::denoised(&latent[..own], &v, sigma)).collect::<Vec<_>>());
        for (s, d) in sum_a.iter_mut().zip(floats(&Layout::denoised(audio, &a, sigma))) {
            *s += d;
        }
    }
    let n = all.len() as f32;
    let bf16 = |v: f32| crate::flux2::to_bf16(v).to_le_bytes();
    Ok((sum_v.into_iter().flat_map(bf16).collect(), sum_a.into_iter().flat_map(|v| bf16(v / n)).collect(), took))
}

/// A stage of the sampler from `video` and `audio` (tokens x 128 bf16, already noised to the first level): each
/// level the denoised latents (a pass a tile of `tiles`), an ancestral step to the next level; the last level's
/// denoised latents. Logs each step through `log`. With a guide, every pass sees it (`denoised`).
#[allow(clippy::too_many_arguments)]
pub fn stage(
    transformer: &Transformer,
    tiles: &Grid,
    sigmas: &[f32],
    mut video: Vec<u8>,
    mut audio: Vec<u8>,
    guide: Option<&[u8]>,
    noise: &mut dyn Noise,
    log: &mut dyn FnMut(String),
) -> Result<(Vec<u8>, Vec<u8>)> {
    let steps = sigmas.len() - 1;
    let m = transformer.model;
    ensure!(tiles.tile() == [m.frames, m.rows, m.cols], "the transformer is laid out for the tiles");
    transformer.prepare(&sigmas[..steps])?;
    let count = tiles.tiles().len();
    for (i, pair) in sigmas.windows(2).enumerate() {
        let (sigma, next) = (pair[0], pair[1]);
        let (dv, da, took) = denoised(transformer, tiles, i, sigma, &video, &audio, guide)?;
        let tiled = if count > 1 { format!(" ({count} tiles)") } else { String::new() };
        log(format!("step {}/{steps} at {sigma}: {:.0} ms{tiled}", i + 1, took.as_secs_f64() * 1e3));
        if next == 0.0 {
            return Ok((dv, da));
        }
        let (nv, na) = (noise.draw(video.len() / 2), noise.draw(audio.len() / 2));
        video = ancestral(&video, &dv, sigma, next, &nv);
        audio = ancestral(&audio, &da, sigma, next, &na);
    }
    Ok((video, audio))
}

/// What to make: a prompt, the video's size (sides multiples of 64, frames one more than a multiple of 8), its
/// frames a second, and the seed of its noise.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: f32,
    pub seed: u64,
    /// The transformer's 8-bit weights: a scale for each `group` numbers of a row (`Layout::GROUP`, or 32 for
    /// results closer to the bf16 model's, 1.7 GB more).
    pub group: u32,
    /// How the sampling is tiled; none by default.
    pub tiling: Tiling,
    /// A LoRA of the transformer, and its strength.
    pub lora: Option<(std::path::PathBuf, f32)>,
    /// An IC-LoRA's guide video (with `lora`).
    pub guide: Option<Guide>,
    /// One stage at the size, the first stage's 8 levels from noise (as the makers run Refine-Details), rather than
    /// two.
    pub one_stage: bool,
}

/// An IC-LoRA's guide: the video it is conditioned on, as frames of RGB bytes at the video's size (`width x height`,
/// `frames` of them) and, for a first stage at half the size that sees it, at half the size; and how strongly it
/// holds (1 by default).
#[derive(Clone)]
pub struct Guide {
    pub frames: Vec<u8>,
    pub half: Option<Vec<u8>>,
    pub strength: f32,
}

impl std::fmt::Debug for Guide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Guide {{ {} bytes of frames, strength {} }}", self.frames.len(), self.strength)
    }
}

/// The window each pass of the transformer sees, in the video's pixels and frames, and what neighbouring windows
/// share (`ltx-pipelines`' `FixedSizeSpatialTiling` over the frames too); 0 leaves an axis whole. The frames' window
/// tiles both stages; the pixels' tiles the second (the first, at half the size, is sampled whole, so that the
/// picture is made once and the second stage's windows only add detail to it).
#[derive(Clone, Copy, Debug, Default)]
pub struct Tiling {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    /// Pixels shared across and down, frames shared.
    pub overlap: [u32; 3],
}

impl Tiling {
    /// The makers' share when none is given: half a window, to a multiple of 32 pixels (`spatial_tiled_ic_lora_
    /// stages`' `overlap_fraction`), 24 frames (`TileSizeConfig.default()`).
    pub fn new(width: u32, height: u32, frames: u32) -> Tiling {
        Tiling { width, height, frames, overlap: [width / 2 / 32 * 32, height / 2 / 32 * 32, 24.min(frames.saturating_sub(1) / 2 / 8 * 8)] }
    }

    fn check(&self) -> Result<()> {
        for (side, name) in [(self.width, "width"), (self.height, "height")] {
            ensure!(side == 0 || (side >= 64 && side.is_multiple_of(32)), "a window's {name} is 64 pixels or more, a multiple of 32: {side} is not");
        }
        ensure!(
            self.frames == 0 || (self.frames >= 9 && self.frames % 8 == 1),
            "a window's frames are one more than a multiple of 8, 9 or more: {} is not",
            self.frames
        );
        let [x, y, f] = self.overlap;
        ensure!(x.is_multiple_of(32) && y.is_multiple_of(32) && f.is_multiple_of(8), "the windows share multiples of 32 pixels and 8 frames");
        ensure!(self.width == 0 || 2 * x <= self.width, "the windows share at most half their width");
        ensure!(self.height == 0 || 2 * y <= self.height, "the windows share at most half their height");
        ensure!(self.frames == 0 || 2 * f < self.frames, "the windows share less than half their frames");
        Ok(())
    }

    /// The tiles of a latent of `shape` (frames, rows, columns of 32 pixels) at the second stage's size.
    fn second(&self, shape: [u32; 3]) -> Result<Grid> {
        let window = [
            if self.frames == 0 { shape[0] } else { (self.frames - 1) / 8 + 1 },
            if self.height == 0 { shape[1] } else { self.height / 32 },
            if self.width == 0 { shape[2] } else { self.width / 32 },
        ];
        Grid::new(shape, window, [self.overlap[2] / 8, self.overlap[1] / 32, self.overlap[0] / 32])
    }

    /// The tiles of the first stage's latent: its frames only.
    fn first(&self, shape: [u32; 3]) -> Result<Grid> {
        let frames = if self.frames == 0 { shape[0] } else { (self.frames - 1) / 8 + 1 };
        Grid::new(shape, [frames, shape[1], shape[2]], [self.overlap[2] / 8, 0, 0])
    }
}

impl Request {
    /// The audio's latent frames: the video's seconds at 25 a second, rounded as Python rounds
    /// (`AudioLatentShape.from_video_pixel_shape`).
    pub fn audio_tokens(&self) -> u32 {
        (self.frames as f64 / self.fps as f64 * 25.0).round_ties_even() as u32
    }

    /// The first stage's transformer layout (half the size), with its steps.
    fn first(&self) -> Layout {
        Layout {
            frames: (self.frames - 1) / 8 + 1,
            rows: self.height / 64,
            cols: self.width / 64,
            audio: self.audio_tokens(),
            steps: STAGE1.len() as u32 - 1,
            group: self.group,
            exact: &[],
            reference: false,
            lora: Lora::default(),
        }
    }

    /// Whether the windows split the picture (not only the frames).
    fn spatial(&self) -> bool {
        self.tiling.width != 0 || self.tiling.height != 0
    }

    /// The stages: for each, whether it is at half the size, its levels, and whether it runs with the guide (with
    /// a guide, the LoRA only there). The makers' IC-LoRA recipes (`ic_lora.py`): the first stage with the guide,
    /// the second without (`DEFAULT_IC_LORA_STAGES`), or with it too when the windows split the picture
    /// (`spatial_tiled_ic_lora_stages`: a window of the second stage would otherwise make its own picture); or one
    /// stage at the size.
    fn stages(&self) -> Vec<(bool, &'static [f32], bool)> {
        let guided = self.guide.is_some();
        if self.one_stage {
            return vec![(false, &STAGE1, guided)];
        }
        vec![(true, &STAGE1, guided), (false, &STAGE2, guided && self.spatial())]
    }

    fn check(&self) -> Result<()> {
        ensure!(
            self.width.is_multiple_of(64) && self.height.is_multiple_of(64) && self.width >= 128 && self.height >= 128,
            "the sides are multiples of 64, 128 or more: {}x{} is not",
            self.width,
            self.height
        );
        ensure!(self.frames % 8 == 1, "the frames are one more than a multiple of 8 (49, 97, 121...): {} is not", self.frames);
        ensure!(self.fps > 0.0 && self.audio_tokens() >= 1, "at least a twenty-fifth of a second");
        if let Some(guide) = &self.guide {
            ensure!(self.lora.is_some(), "a guide video goes with the IC-LoRA trained on it");
            let bytes = (self.width * self.height * 3 * self.frames) as usize;
            ensure!(guide.frames.len() == bytes, "the guide's frames are the video's size");
            let half = self.stages().iter().any(|(half, _, guided)| *half && *guided);
            ensure!(!half || guide.half.as_ref().is_some_and(|h| h.len() == bytes / 4), "the guide at half the size, for the first stage");
        }
        self.tiling.check()
    }
}

/// A clip: its frames (`count` pictures of `width x height` RGB bytes, one after another) and its sound (48 kHz,
/// left and right).
pub struct Clip {
    pub frames: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub fps: f32,
    pub sound: [Vec<f32>; 2],
}

/// LTX-2.5's distilled two-stage pipeline (`DistilledPipeline`): the prompt read by Gemma 4 and the connectors; the
/// video and its sound sampled at half the size (8 levels), the video's latent upsampled and both noised again
/// and sampled at the size (3 levels); both decoded. `files` are the text encoder's, the transformer's, the
/// upsampler's, the video autoencoder's and the audio autoencoder's. Each part is on the card only while it runs.
/// The noise is this engine's (`Gaussian`), so a seed's video is not the makers' for that seed. With a LoRA and a
/// guide, the makers' IC-LoRA pipeline (`ICLoraPipeline`, `Request::stages`); `one_stage` samples once at the size.
pub fn make(gpu: &Gpu, files: &[WeightFile; 5], request: &Request, threads: usize, log: &mut dyn FnMut(String)) -> Result<Clip> {
    make_with_steps(gpu, files, request, threads, [8, 3], log)
}

fn schedule(steps: [usize; 2]) -> Result<(Vec<f32>, &'static [f32])> {
    let [first, second] = steps;
    ensure!((1..=8).contains(&first) && (1..=3).contains(&second), "use 1–8 steps for stage one and 1–3 for stage two");
    let mut coarse = vec![STAGE1[0]];
    coarse.extend_from_slice(&STAGE1[STAGE1.len() - first..]);
    let refine = &STAGE2[STAGE2.len() - second - 1..];
    Ok((coarse, refine))
}

// On unified memory the CPU can prepare an independent plan while the
// GPU runs the preceding one. Both plans own their buffers until the join.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn prepare_during<A, B: Send>(run: impl FnOnce() -> Result<A>, prepare: impl FnOnce() -> Result<B> + Send) -> Result<(A, B)> {
    std::thread::scope(|scope| {
        let pending = scope.spawn(prepare);
        let result = run();
        let ready = pending.join().map_err(|_| anyhow::anyhow!("LTX loader panicked"))?;
        Ok((result?, ready?))
    })
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn prepare_during<A, B>(run: impl FnOnce() -> Result<A>, prepare: impl FnOnce() -> Result<B>) -> Result<(A, B)> {
    Ok((run()?, prepare()?))
}

/// An optional shorter distilled schedule changes the generated motion and sound.
/// The first stage starts at pure noise. The refinement stage starts at the
/// first retained noise level and adds correspondingly less noise.
pub fn make_with_steps(
    gpu: &Gpu,
    files: &[WeightFile; 5],
    request: &Request,
    threads: usize,
    steps: [usize; 2],
    log: &mut dyn FnMut(String),
) -> Result<Clip> {
    request.check()?;
    let [first, second] = steps;
    let (coarse, refine) = schedule(steps)?;
    ensure!(!request.one_stage || second == 3, "stage two steps require two stages");
    if steps != [8, 3] {
        log(format!("Approximate LTX-2.5 with {} coarse and {} refinement steps", first, if request.one_stage { 0 } else { second }));
    }
    let start = Instant::now();
    let ids = Gemma4::ids(&tokenizer(&files[0])?, &request.prompt);
    let encoder = TextEncoder::load(gpu, &files[0], ids.len() as u32, threads)?;
    let states = encoder.states(&ids)?;
    if encoder.parts() > 1 {
        log(format!("Gemma 4 loaded in {} parts", encoder.parts()));
    }
    let (streamed, _) = encoder.streamed();
    drop(encoder);
    // (The connectors read the text encoder's file and the transformer's.)
    let context = Prompt::load(gpu, &files[..2], ids.len() as u32, threads)?.context(&states)?;
    let streaming = if streamed > 0 { format!(", {streamed} of the encoder's layers streamed from the machine's memory") } else { String::new() };
    log(format!("the prompt ({} tokens) read in {:.1} s{streaming}", ids.len(), start.elapsed().as_secs_f64()));

    // The guide's latents, before the transformer is on the card: at each size a stage that sees it runs at.
    let mut stages: Vec<(bool, &[f32], bool)> = request.stages();
    stages[0].1 = &coarse;
    if stages.len() == 2 {
        stages[1].1 = refine;
    }
    let whole = request.first();
    let half_shape = [whole.frames, whole.rows, whole.cols];
    let full_shape = [whole.frames, 2 * whole.rows, 2 * whole.cols];
    let mut guides: [Option<Vec<u8>>; 2] = [None, None];
    if let Some(guide) = &request.guide {
        let start = Instant::now();
        for (half, _, guided) in &stages {
            let (at, frames, shape) = if *half { (0, guide.half.as_deref(), half_shape) } else { (1, Some(&guide.frames[..]), full_shape) };
            if !guided || guides[at].is_some() {
                continue;
            }
            let frames = frames.context("the guide at half the size")?;
            // (Whole where it fits the decoder's tiles, else in them: a whole 1080p clip would not fit the card.)
            let tiles = Grid::new(shape, DECODE_TILE, DECODE_OVERLAP)?;
            let [f, r, c] = tiles.tile();
            let encoder = Encoder::load(gpu, &files[3], VideoEncoder { frames: f, rows: r, cols: c })?;
            guides[at] = Some(encoder.encode_tiled(frames, &tiles)?.0);
        }
        log(format!("the guide encoded in {:.1} s", start.elapsed().as_secs_f64()));
    }
    let lora = request.lora.as_ref().map(|(path, strength)| LoraWeights::open(path, *strength)).transpose()?;

    let start = Instant::now();
    // Each stage's tiles: at half the size, the frames' windows only unless the guide is seen (then the windows'
    // size in latent cells, as the makers tile both stages in pixels of the stage's own size).
    let tiles: Vec<Grid> = stages
        .iter()
        .map(|(half, _, guided)| match (*half, *guided && request.spatial()) {
            (true, false) => request.tiling.first(half_shape),
            (true, true) => request.tiling.second(half_shape),
            (false, _) => request.tiling.second(full_shape),
        })
        .collect::<Result<_>>()?;
    let layout = |i: usize| {
        let [frames, rows, cols] = tiles[i].tile();
        let (_, sigmas, guided) = stages[i];
        // (With a guide, the LoRA only where it is seen; a LoRA alone on every stage.)
        let lora_on = lora.is_some() && (guided || request.guide.is_none());
        let lora = if lora_on { lora.as_ref().map(|l| l.lora).unwrap_or_default() } else { Lora::default() };
        Layout { frames, rows, cols, steps: sigmas.len() as u32 - 1, reference: guided, lora, ..whole }
    };
    for (i, grid) in tiles.iter().enumerate() {
        let n = grid.tiles().len();
        if n > 1 {
            let [f, r, c] = grid.tile();
            // (A latent cell is 64 pixels of the video at half the size, 32 at the size.)
            let px = if stages[i].0 { 64 } else { 32 };
            log(format!("stage {}: {n} tiles of {} frames, {} x {} pixels", i + 1, 8 * (f - 1) + 1, px * c, px * r));
        }
    }
    let later: Vec<Layout> = (1..stages.len()).map(layout).collect();
    let mut transformer = Transformer::load_staged(gpu, &files[1], layout(0), &later, &context, request.fps, threads)?;
    if let (Some(lora), true) = (&lora, layout(0).lora.rank != 0) {
        transformer.lora(lora)?;
    }
    transformer.guide_strength = request.guide.as_ref().map_or(1.0, |g| g.strength);
    if transformer.affine.used() {
        log(format!(
            "the transformer ready in {:.1} s ({:.1} GB of weights, affine Q4)",
            start.elapsed().as_secs_f64(),
            transformer.weights as f64 / 1e9
        ));
    } else {
        let p = transformer.packed;
        let (streamed, bytes) = transformer.streamed();
        if streamed > 0 {
            log(format!("{streamed} of the transformer's blocks, {:.1} GB, streamed from the machine's memory", bytes as f64 / 1e9));
        }
        log(format!(
            "the transformer ready in {:.1} s ({:.1} GB of weights; its bf16 weights {:.1} s, the 8-bit ones read in {:.1} s beside packing {:.1} s and sending {:.1} s)",
            start.elapsed().as_secs_f64(),
            transformer.weights as f64 / 1e9,
            transformer.loading.weights.as_secs_f64(),
            p.reading.as_secs_f64(),
            p.packing.as_secs_f64(),
            p.sending.as_secs_f64()
        ));
    }
    // The makers' two generators: the first stage's, then the second's.
    let mut noise = Gaussian::new(request.seed.wrapping_add(10_000));
    let first_shape = if stages[0].0 { half_shape } else { full_shape };
    let (tokens, audio_numbers) = (first_shape.iter().product::<u32>() as usize * 128, whole.audio as usize * 128);
    // (Noised to level 1 from nothing: the noise itself.)
    let (video, audio) = (noise.draw(tokens), noise.draw(audio_numbers));
    let guide = |i: usize| if stages[i].2 { guides[usize::from(!stages[i].0)].as_deref() } else { None };
    let ((mut video, mut audio), up) = prepare_during(
        || stage(&transformer, &tiles[0], stages[0].1, video, audio, guide(0), &mut noise, log),
        || {
            stages
                .get(1)
                .map(|_| {
                    let model = UpsamplerPlan { frames: whole.frames, rows: whole.rows, cols: whole.cols };
                    Upsampler::load(gpu, &files[2], &files[3], model)
                })
                .transpose()
        },
    )?;
    if let Some(up) = up {
        let upsampled = up.upsample(&video)?.0;
        drop(up);
        transformer.restage(layout(1))?;
        let mut noise = Gaussian::new(request.seed.wrapping_add(20_000));
        let (nv, na) = (noise.draw(upsampled.len() / 2), noise.draw(audio.len() / 2));
        let (v, a) = (renoised(&upsampled, &nv, refine[0]), renoised(&audio, &na, refine[0]));
        (video, audio) = stage(&transformer, &tiles[1], refine, v, a, guide(1), &mut noise, log)?;
    }
    drop(transformer);
    log(format!("sampled in {:.1} s", start.elapsed().as_secs_f64()));

    let start = Instant::now();
    let shape = full_shape;
    let tiles = Grid::new(shape, DECODE_TILE, DECODE_OVERLAP)?;
    let [frames, rows, cols] = tiles.tile();
    let ((frames, _), decoder) = prepare_during(
        || Decoder::load(gpu, &files[3], VideoDecoder { frames, rows, cols })?.decode_tiled(&video, &tiles),
        || SoundDecoder::load(gpu, &files[4], crate::ltx_audio::AudioDecoder::new(whole.audio), threads),
    )?;
    let sound = decoder.decode(&audio)?;
    let n = tiles.tiles().len();
    log(format!("decoded in {:.1} s{}", start.elapsed().as_secs_f64(), if n > 1 { format!(" ({n} tiles)") } else { String::new() }));
    let (count, height, width) = VideoDecoder { frames: shape[0], rows: shape[1], cols: shape[2] }.pixels();
    Ok(Clip { frames, width, height, count, fps: request.fps, sound: sound.samples })
}

/// What the makers' HDR IC-LoRA pipeline makes (`HDRICLoraPipeline`): an SDR video's HDR in ACEScct. The source's
/// frames are RGB bytes at the size it is made at (sides multiples of 32, frames one more than a multiple of 8:
/// padded by the caller as the makers pad, by reflection and by the last frame again).
pub struct HdrRequest {
    pub source: Vec<u8>,
    /// What the source's values are (`--input-colorspace`).
    pub space: crate::hdr::Source,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    /// Frames a second it plays at (the transformer's clock is held to 30 above that, as the makers hold it).
    pub fps: f32,
    pub seed: u64,
    pub group: u32,
    pub tiling: Tiling,
    /// The IC-LoRA (at 1, as the makers fix it) and the context it was trained on (`--text-embeddings`).
    pub lora: std::path::PathBuf,
    pub embedding: std::path::PathBuf,
}

impl HdrRequest {
    fn check(&self) -> Result<()> {
        ensure!(
            self.width.is_multiple_of(32) && self.height.is_multiple_of(32) && self.width >= 64 && self.height >= 64,
            "the sides are multiples of 32, 64 or more: {}x{} is not",
            self.width,
            self.height
        );
        ensure!(self.frames % 8 == 1, "the frames are one more than a multiple of 8: {} is not", self.frames);
        ensure!(self.source.len() == (self.width * self.height * 3) as usize * self.frames as usize, "the source's frames are the video's size");
        self.tiling.check()
    }
}

/// The makers' HDR IC-LoRA pipeline without its seam keyframes (`HDRICLoraPipeline` with `keyframe_strength=None`,
/// their `--no-keyframes`): the source in ACEScct encoded as the IC-LoRA's reference; one stage of the distilled
/// levels from noise at the size, video alone (no audio modality), the context read from the LoRA's file of it, the
/// LoRA at 1; the latent decoded by the convolutional decoder with its last numbers in floats. Each frame goes to
/// `emit` as soon as it is decoded: its index and `height x width x 3` ACEScct codes (`[0, 1]`). `files` are the
/// transformer's and the video autoencoder's. Tiled as `request.tiling` says, the windows fused at every step.
pub fn make_hdr(
    gpu: &Gpu,
    files: &[WeightFile; 2],
    request: &HdrRequest,
    threads: usize,
    log: &mut dyn FnMut(String),
    emit: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    request.check()?;
    let context = Context::open(&request.embedding)?;
    let shape = [(request.frames - 1) / 8 + 1, request.height / 32, request.width / 32];

    let start = Instant::now();
    let guide = {
        // (Whole where it fits the decoder's tiles, else in them.)
        let tiles = Grid::new(shape, DECODE_TILE, DECODE_OVERLAP)?;
        let [f, r, c] = tiles.tile();
        let encoder = Encoder::load(gpu, &files[1], VideoEncoder { frames: f, rows: r, cols: c })?;
        encoder.encode_tiled_working(&request.source, &tiles, request.space)?.0
    };
    log(format!("the source in ACEScct, encoded in {:.1} s", start.elapsed().as_secs_f64()));

    let start = Instant::now();
    let lora = LoraWeights::open(&request.lora, 1.0)?;
    let tiles = request.tiling.second(shape)?;
    let [frames, rows, cols] = tiles.tile();
    let layout =
        Layout { frames, rows, cols, audio: 0, steps: STAGE1.len() as u32 - 1, group: request.group, exact: &[], reference: true, lora: lora.lora };
    let n = tiles.tiles().len();
    if n > 1 {
        log(format!("{n} tiles of {} frames, {} x {} pixels", 8 * (frames - 1) + 1, 32 * cols, 32 * rows));
    }
    // (`_conditioning_fps`: the transformer's clock at most 30 a second.)
    let clock = if request.fps > 30.0 { 30.0 } else { request.fps };
    let transformer = Transformer::load(gpu, &files[0], layout, &context, clock, threads)?;
    transformer.lora(&lora)?;
    log(format!("the transformer ready in {:.1} s ({:.1} GB on the card)", start.elapsed().as_secs_f64(), transformer.weights as f64 / 1e9));

    let start = Instant::now();
    let mut noise = Gaussian::new(request.seed.wrapping_add(10_000));
    let video = noise.draw(shape.iter().product::<u32>() as usize * 128);
    let (video, _) = stage(&transformer, &tiles, &STAGE1, video, Vec::new(), Some(&guide), &mut noise, log)?;
    drop(transformer);
    log(format!("sampled in {:.1} s", start.elapsed().as_secs_f64()));

    let start = Instant::now();
    let tiles = Grid::new(shape, DECODE_TILE, DECODE_OVERLAP)?;
    let [f, r, c] = tiles.tile();
    let decoder = Decoder::load(gpu, &files[1], VideoDecoder { frames: f, rows: r, cols: c })?;
    decoder.decode_tiled_with(&video, &tiles, true, &mut |t, values| {
        // (`from_vae_range`: the codes are the decoded values to [0, 1].)
        let codes: Vec<f32> = values.iter().map(|v| ((v + 1.0) / 2.0).clamp(0.0, 1.0)).collect();
        emit(t, &codes)
    })?;
    log(format!("decoded in {:.1} s", start.elapsed().as_secs_f64()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortened_schedules_keep_both_endpoints() -> Result<()> {
        let (one, two) = schedule([8, 3])?;
        assert_eq!(one, STAGE1);
        assert_eq!(two, STAGE2);
        let (one, two) = schedule([5, 1])?;
        assert_eq!(one, [1., 0.975, 0.909375, 0.725, 0.421875, 0.]);
        assert_eq!(two, [0.421875, 0.]);
        for invalid in [[0, 1], [9, 1], [1, 0], [1, 4]] {
            assert!(schedule(invalid).is_err());
        }
        Ok(())
    }

    fn request(width: u32, height: u32, frames: u32) -> Request {
        Request {
            prompt: String::new(),
            width,
            height,
            frames,
            fps: 24.0,
            seed: 1,
            group: Layout::GROUP,
            tiling: Tiling::default(),
            lora: None,
            guide: None,
            one_stage: false,
        }
    }

    #[test]
    fn a_request_s_sizes_are_the_makers() {
        // The reference's run: 49 frames at 24 a second, 51 audio tokens; 121 frames, 126.
        assert_eq!((request(768, 512, 49).audio_tokens(), request(768, 512, 121).audio_tokens()), (51, 126));
        let first = request(768, 512, 49).first();
        assert_eq!((first.frames, first.rows, first.cols, first.steps), (7, 8, 12, 8));
        assert!(request(768, 512, 49).check().is_ok() && request(1024, 576, 121).check().is_ok());
        for wrong in [request(760, 512, 49), request(768, 512, 48), request(64, 512, 49)] {
            assert!(wrong.check().is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn noise_is_normal_and_level_one_is_the_noise_itself() {
        let noise = Gaussian::new(7).draw(100_000);
        let values: Vec<f32> = floats(&noise).collect();
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32;
        assert!(mean.abs() < 0.02 && (variance - 1.0).abs() < 0.02, "mean {mean}, variance {variance}");
        assert_eq!(Gaussian::new(7).draw(64), noise[..128], "a seed's noise is the same every time");
        assert_ne!(Gaussian::new(8).draw(64), noise[..128]);
        let latent = Gaussian::new(9).draw(1000);
        assert_eq!(renoised(&latent, &noise[..2000], 1.0), noise[..2000]);
        assert_eq!(renoised(&latent, &noise[..2000], 0.0), latent);
    }
}
