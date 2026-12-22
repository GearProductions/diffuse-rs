//! LTX-2.5 on the card: its parts loaded from the published files (`Lightricks/LTX-2.5`), each laid out for a
//! prompt's length or a video's size.

use crate::gemma4::Gemma4;
use crate::klein::{Held, Loading};
use crate::load;
use crate::ltx::{Connector, PromptPath};
use crate::ltx_chunks::{Chunk, Joined, chunks, latent_frames, sound_frames};
use crate::ltx_tokens::{Scene, TOKEN, Tokens};
use crate::ltx_transformer::{Lora, Pass, Sparse, Transformer as Layout};
use crate::ltx_video::{Upsampler as UpsamplerPlan, VideoDecoder, VideoEncoder};
use crate::progress::{self, Watch};
use crate::step_cache::StepCache;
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

/// A pass, whether its attention is sparse, and the plan's calls it runs.
type Listed = ((Pass, bool), std::rc::Rc<Vec<usize>>);

/// LTX's transformer on the card, laid out for one size of video and audio and a stage's steps.
pub struct Transformer<'a> {
    held: Held<'a>,
    pub model: Layout,
    pub loading: Loading,
    /// Bytes of weights on the card.
    pub weights: u64,
    /// The first frame's learnt vector (`keyframes_abs_pos_embedding`), for another size's `start.video`.
    keyframe: Vec<u8>,
    /// Where the 8-bit weights' load went.
    pub packed: Packed,
    affine: crate::affine::Affine,
    /// Boundaries of the BF16 layout's calls after Q4 unpacking is inserted.
    offsets: Vec<usize>,
    /// The stage's tokens and tiles, and the tile whose places are on the card.
    pub scene: Scene,
    tile: std::cell::Cell<Option<usize>>,
    /// The calls of each pass of a guided step, sparse or whole (`Layout::calls`), as they are first run.
    calls: std::cell::RefCell<Vec<Listed>>,
    /// The card's order of the tile's tokens where the attention is sparse (`diffuse_spirv::sparse::compact`): the token
    /// at each of its rows.
    order: std::cell::RefCell<Vec<u32>>,
}

/// An IC-LoRA of LTX-2.5's transformer at a strength: its file, and its layers and rank as the transformer's plan
/// takes them, for the stages that see its guide and not the others. (A LoRA for every stage is merged into the
/// weights as they load: `lora::merge`.) Its factors are `diffusion_model.{layer}.lora_A.weight` (rank x inputs) and
/// `.lora_B.weight` (outputs x rank), added as `strength B A`, without a scale for the rank or an alpha
/// (`ltx-core`'s `loader/lora.py`).
pub struct LoraWeights {
    pub file: WeightFile,
    pub strength: f32,
    pub lora: Lora,
    /// How many times smaller than the video on each side the guide it was trained on is, and how many times fewer
    /// frames a second it has (`reference_downscale_factor`, `reference_temporal_scale_factor`).
    pub smaller: u32,
    pub slower: u32,
}

impl LoraWeights {
    pub fn open(path: &std::path::Path, strength: f32) -> Result<LoraWeights> {
        let file = WeightFile::open(path)?;
        let factor = |key: &str| -> Result<u32> {
            let Some(text) = file.metadata().get(key) else { return Ok(1) };
            let factor: f64 = text.trim().parse().with_context(|| format!("{}: {key} is {text}", path.display()))?;
            ensure!((1.0..=16.0).contains(&factor) && factor.fract() == 0.0, "{}: {key} is {text}, a whole number is expected", path.display());
            Ok(factor as u32)
        };
        let (smaller, slower) = (factor("reference_downscale_factor")?, factor("reference_temporal_scale_factor")?);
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
        Ok(LoraWeights { file, strength, lora: Lora { layers, rank: Lora::held(rank as u32) }, smaller, slower })
    }
}

pub use crate::load::Packed;

impl<'a> Transformer<'a> {
    /// The transformer of `file` (the published bf16 one; in 8 bits as `like` says, packed here), with a prompt's
    /// context, laid out for `scene`.
    pub fn load(gpu: &'a Gpu, file: &WeightFile, scene: Scene, like: Layout, context: &Context, threads: usize) -> Result<Self> {
        Self::load_staged(gpu, file, scene, like, &[], context, threads)
    }

    /// The same, to be laid out for the `later` stages too (`restage`): blocks the card cannot hold with the rest,
    /// at the largest stage's size, are streamed onto it as each pass comes to them.
    pub fn load_staged(
        gpu: &'a Gpu,
        file: &WeightFile,
        scene: Scene,
        like: Layout,
        later: &[Layout],
        context: &Context,
        threads: usize,
    ) -> Result<Self> {
        let start = Instant::now();
        let model = scene.layout(like);
        let affine = crate::affine::Affine::from_file(file)?;
        ensure!(!affine.used() || model.lora.rank == 0, "Q4 does not support LoRA merging");
        ensure!(!affine.used() || !model.guided, "Q4 does not support guidance");
        let laid = |model: Layout| if affine.used() { Layout { group: 0, ..model } } else { model };
        // Metal keeps a single copy of each block. No staging slots to size.
        let later = if cfg!(all(target_os = "macos", target_arch = "aarch64")) { &[][..] } else { later };
        let later = later.iter().map(|&l| affine.plan(laid(l).plan())).collect::<Result<Vec<_>>>()?;
        let (plan, offsets) = affine.plan_with_offsets(laid(model).plan())?;
        let held = Held::streamed_for(gpu, plan, "transformer_blocks.", &later)?;
        let filled = load::weights(gpu, &held, file, threads)?;
        let mut weights = filled.bytes;
        // The 8-bit products: each buffer's tensors packed one after another, rows by rows.
        let (sent, packed) = load::packed(gpu, &held, std::slice::from_ref(file), model.group, threads)?;
        weights += sent;

        let keyframe = file.bytes("model.diffusion_model.keyframes_abs_pos_embedding")?.to_vec();
        gpu.fill(&held, "context.video", &context.video)?;
        // (Without audio its buffers are read by no call.)
        if model.audio != 0 {
            gpu.fill(&held, "context.audio", &context.audio)?;
        }
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        let made = Transformer {
            held,
            model,
            loading,
            weights,
            keyframe,
            packed,
            affine,
            offsets,
            scene,
            tile: std::cell::Cell::new(None),
            calls: Default::default(),
            order: Default::default(),
        };
        made.sound()?;
        made.at(0)?;
        Ok(made)
    }

    /// How many of its blocks are streamed from the machine's memory, and their bytes.
    pub fn streamed(&self) -> (usize, u64) {
        self.held.streamed()
    }

    /// Says what it took to be ready.
    pub(crate) fn told(&self, took: std::time::Duration, watch: &mut Watch) {
        let (took, size) = (took.as_secs_f64(), self.weights as f64 / 1e9);
        if self.affine.used() {
            return watch.say(format!("the transformer ready in {took:.1} s ({size:.1} GB of weights, affine Q4)"));
        }
        let p = self.packed;
        let (streamed, bytes) = self.streamed();
        if streamed > 0 {
            watch.say(format!("{streamed} of the transformer's blocks, {:.1} GB, streamed from the machine's memory", bytes as f64 / 1e9));
        }
        watch.say(format!(
            "the transformer ready in {took:.1} s ({size:.1} GB of weights; its bf16 weights {:.1} s, the 8-bit ones read in {:.1} s beside packing {:.1} s and sending {:.1} s)",
            self.loading.weights.as_secs_f64(),
            p.reading.as_secs_f64(),
            p.packing.as_secs_f64(),
            p.sending.as_secs_f64()
        ));
    }

    /// A LoRA's factors onto the card, the strength folded into `B` and `A` transposed (the plan's `{layer}.lora_b`
    /// and `{layer}.lora_a`): for a model laid out with that LoRA.
    pub fn lora(&self, lora: &LoraWeights) -> Result<()> {
        let (gpu, held) = (self.held.gpu, &*self.held);
        let floats = |name: &str| -> Result<Vec<f32>> {
            let t = lora.file.get(name).with_context(|| format!("the LoRA has no tensor named {name}"))?;
            diffuse_weights::to_floats(&t.dtype, lora.file.bytes(name)?).with_context(|| name.to_string())
        };
        let bf16 = |v: f32| crate::flux2::to_bf16(v).to_le_bytes();
        let r = lora.lora.rank as usize;
        let names: Vec<String> = held.plan.buffers.iter().filter(|b| b.name.ends_with(".lora_b")).map(|b| b.name.clone()).collect();
        for name in names {
            let layer = name.trim_end_matches(".lora_b");
            let b = floats(&format!("diffusion_model.{layer}.lora_B.weight"))?;
            // (The plan's rank is the LoRA's or, for its products' tiles, a few more: zeros.)
            let a = floats(&format!("diffusion_model.{layer}.lora_A.weight"))?;
            let own = lora.file.get(&format!("diffusion_model.{layer}.lora_A.weight")).context("a LoRA's layer")?.shape[0] as usize;
            let mut t = vec![0u8; b.len() / own * r * 2];
            for (i, v) in b.iter().enumerate() {
                t[(i / own * r + i % own) * 2..][..2].copy_from_slice(&bf16(v * lora.strength));
            }
            gpu.fill(held, &name, &t)?;
            let k = a.len() / own;
            let mut t = vec![0u8; k * r * 2];
            for (i, v) in a.iter().enumerate() {
                let (row, col) = (i / k, i % k);
                t[(col * r + row) * 2..][..2].copy_from_slice(&bf16(*v));
            }
            gpu.fill(held, &format!("{layer}.lora_a"), &t)?;
        }
        Ok(())
    }

    /// The same transformer laid out for another scene (the second stage's), its weights and the prompt's context
    /// kept on the card: what depends on the size is made again. A LoRA the last stage did not have is to be given
    /// (`lora`) before the passes.
    pub fn restage(&mut self, scene: Scene, like: Layout) -> Result<()> {
        let model = scene.layout(like);
        ensure!(model.group == self.model.group && model.exact == self.model.exact, "a stage of the same weights");
        ensure!(model.guided == self.model.guided, "a stage with the same contexts");
        // (The same sizes, as one chunk's after another's: only what the scene puts on the card.)
        if model == self.model {
            self.scene = scene;
            self.tile.set(None);
            self.sound()?;
            return self.at(0);
        }
        let keep = |space: &diffuse_spirv::plan::Space| {
            space.kind == Kind::Weight
                || [".codes", ".scales", ".lora_a", ".lora_b"].iter().any(|e| space.name.ends_with(e))
                || space.name.starts_with("context.")
        };
        let (new, old) = (model.lora, self.model.lora);
        ensure!(new.rank == 0 || old.rank == 0 || new.layers == old.layers, "a stage with a LoRA follows one with the same LoRA");
        let layout = if self.affine.used() { Layout { group: 0, ..model } } else { model };
        let (plan, offsets) = self.affine.plan_with_offsets(layout.plan())?;
        self.held.replan(plan, keep)?;
        self.offsets = offsets;
        (self.model, self.scene) = (model, scene);
        self.tile.set(None);
        self.calls.borrow_mut().clear();
        self.sound()?;
        self.at(0)
    }

    /// The sound's places and masks onto the card, once a stage.
    fn sound(&self) -> Result<()> {
        let (gpu, held, m) = (self.held.gpu, &*self.held, self.model);
        if m.audio == 0 {
            return Ok(());
        }
        let window = self.scene.sound.windows(&Grid::whole(self.scene.sound.grid)).swap_remove(0);
        gpu.fill(held, "turns.audio", &bytes_of(&m.audio_turns(&window.places)))?;
        if m.masks[1] > 1 {
            gpu.fill(held, "levels.audio", &Layout::token_levels(m.audio_rows(), &window.level))?;
        }
        Ok(())
    }

    /// Places the passes that follow on tile `tile` of the scene: its tokens' turns and masks, the vector of the
    /// frames that stand alone and how many tokens there are, sent again only when they are not the card's.
    pub fn at(&self, tile: usize) -> Result<()> {
        let tile = self.scene.same[tile];
        if self.tile.get() == Some(tile) {
            return Ok(());
        }
        let (gpu, held, m, window) = (self.held.gpu, &*self.held, self.model, &self.scene.windows[tile]);
        // (Sparse, the tokens in blocks near each other: the video's own, then those after them. The model reads a
        // token's place from its turns, not from its row.)
        let order: Vec<u32> = if m.sparse.is_some() {
            let own = m.video_tokens() as usize;
            let extra = diffuse_spirv::sparse::compact(&window.places[own..]).into_iter().map(|t| t + own as u32);
            diffuse_spirv::sparse::compact(&window.places[..own]).into_iter().chain(extra).collect()
        } else {
            (0..window.places.len() as u32).collect()
        };
        fn put<T: Copy>(order: &[u32], of: &[T]) -> Vec<T> {
            order.iter().map(|&t| of[t as usize]).collect()
        }
        if m.frames != 0 {
            let [turns, cross] = m.video_turns(&put(&order, &window.places));
            gpu.fill(held, "turns.video", &bytes_of(&turns))?;
            gpu.fill(held, "turns.video_cross", &bytes_of(&cross))?;
            gpu.fill(held, "start.video", &m.video_start(&put(&order, &window.marked), &self.keyframe))?;
        }
        gpu.fill(held, "counts", &m.counts(window.extra.len() as u32))?;
        if m.masks[0] > 1 {
            gpu.fill(held, "levels.video", &Layout::token_levels(m.video_rows(), &put(&order, &window.level)))?;
        }
        *self.order.borrow_mut() = if m.sparse.is_some() { order } else { Vec::new() };
        self.tile.set(Some(tile));
        Ok(())
    }

    /// The timestep's vectors for a stage's noise levels (at most `model.steps`), times each mask its tokens have:
    /// run once before its passes.
    pub fn prepare(&self, sigmas: &[f32]) -> Result<()> {
        ensure!(sigmas.len() <= self.model.steps as usize, "the transformer is laid out for {} steps", self.model.steps);
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let mut steps = sigmas.to_vec();
        steps.resize(self.model.steps as usize, 0.0);
        for (name, tokens) in [("time.video", &self.scene.video), ("time.audio", &self.scene.sound)] {
            let levels: Vec<f32> = tokens.levels().iter().flat_map(|mask| steps.iter().map(move |s| s * mask)).collect();
            gpu.fill(loaded, name, &Layout::time_input(&levels))?;
        }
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

    /// One pass at step `step` of the prepared levels, on the tile `at` placed it on: the velocities of the latents
    /// `video` (the tile's own tokens, then those appended that it keeps) and `audio` (tokens x 128 bf16 each), and
    /// the time on the card.
    pub fn pass(&self, step: usize, video: &[u8], audio: &[u8]) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
        self.pass_of(Pass::Prompt, step, video, audio)
    }

    /// The same of any pass of a guided step.
    pub fn pass_of(&self, pass: Pass, step: usize, video: &[u8], audio: &[u8]) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let m = self.model;
        let row = 128 * 2;
        ensure!(
            (m.video_tokens()..=m.sequence()).contains(&((video.len() / row) as u32)) && audio.len() == m.audio as usize * row,
            "latents of the size the transformer is laid out for"
        );
        let pad = |x: &[u8], rows: u32| {
            let mut v = x.to_vec();
            v.resize(rows as usize * row, 0);
            v
        };
        let order = self.order.borrow();
        if m.frames != 0 {
            let ordered: Vec<u8> = order.iter().flat_map(|&t| &video[t as usize * row..][..row]).copied().collect();
            gpu.fill(loaded, "latent.video", &pad(if order.is_empty() { video } else { &ordered }, m.video_rows()))?;
        }
        if m.audio != 0 {
            gpu.fill(loaded, "latent.audio", &pad(audio, m.audio_rows()))?;
        }
        let shifts = m.shifts();
        let mut by: Vec<(&str, u64)> = shifts.names.iter().zip(shifts.bytes).map(|(n, b)| (*n, b * step as u64)).collect();
        ensure!(m.guided || pass == Pass::Prompt, "a transformer laid out without guidance");
        let took = if m.guided || m.sparse.is_some() {
            if pass == Pass::Negative {
                for name in ["context.video", "context.audio"] {
                    let space = loaded.plan.buffers.iter().find(|b| b.name == name).context("the contexts")?;
                    by.push((name, space.bytes / 2));
                }
            }
            let kind = (pass, m.sparse.is_some_and(|s| step >= s.whole as usize));
            let calls = self.calls.borrow().iter().find(|(k, _)| *k == kind).map(|(_, calls)| calls.clone());
            let calls = calls.unwrap_or_else(|| {
                let selected = if self.affine.used() {
                    // Sparse and dense passes select calls in the unpacked layout.
                    // Include the unpack before each selected product.
                    let layout = Layout { group: 0, ..m };
                    layout.calls(kind.0, kind.1).into_iter().flat_map(|i| self.offsets[i]..self.offsets[i + 1]).collect()
                } else {
                    m.calls(kind.0, kind.1)
                };
                let calls = std::rc::Rc::new(selected);
                self.calls.borrow_mut().push((kind, calls.clone()));
                calls
            });
            gpu.run_listed_shifted(loaded, &calls, 1, &by)?
        } else {
            gpu.run_plan_shifted(loaded, m.preparing()..loaded.plan.calls.len(), 1, &by)?
        };
        let mut v = if m.frames == 0 { Vec::new() } else { gpu.read(loaded, "velocity.video")? };
        v.truncate(video.len());
        if !order.is_empty() {
            let mut back = vec![0; v.len()];
            order.iter().zip(v.chunks(row)).for_each(|(&t, of)| back[t as usize * row..][..row].copy_from_slice(of));
            v = back;
        }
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
        self.encode_tiled_as(rgb, tiles, &|rgb| self.model.pixels_of(rgb))
    }

    /// `encode_tiled` of SDR frames in an HDR working space (ACEScct, as the makers' HDR pipeline encodes its
    /// reference), each tile's pixels made from its bytes as it is encoded, so the frames are never all floats.
    pub fn encode_tiled_working(&self, rgb: &[u8], tiles: &Grid, source: crate::hdr::Source) -> Result<(Vec<u8>, std::time::Duration)> {
        self.encode_tiled_as(rgb, tiles, &|rgb| self.model.pixels_of_values(&crate::hdr::working_frames(source, rgb)))
    }

    /// `encode_tiled` of frames of values from 0 to 1.
    pub fn encode_tiled_values(&self, values: &[f32], tiles: &Grid) -> Result<(Vec<u8>, std::time::Duration)> {
        self.encode_tiled_as(values, tiles, &|values| self.model.pixels_of_values(values))
    }

    /// `encode_tiled` of frames of any numbers, `pixels` the encoder's of a tile's.
    fn encode_tiled_as<T: Copy + Default>(
        &self,
        rgb: &[T],
        tiles: &Grid,
        pixels: &dyn Fn(&[T]) -> Result<Vec<u8>>,
    ) -> Result<(Vec<u8>, std::time::Duration)> {
        let m = self.model;
        ensure!(tiles.tile() == [m.frames, m.rows, m.cols], "the encoder is laid out for the tiles");
        if tiles.tiles().len() == 1 {
            return self.encode_pixels(&pixels(rgb)?);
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
        let mut crop = vec![T::default(); pf * ph * pw * 3];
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
            let (latent, t) = self.encode_pixels(&pixels(&crop)?)?;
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
        self.decode_tiled_watched(latent, tiles, &mut Watch::none())
    }

    /// The same, each tile told to `watch`.
    pub(crate) fn decode_tiled_watched(&self, latent: &[u8], tiles: &Grid, watch: &mut Watch) -> Result<(Vec<u8>, std::time::Duration)> {
        let [f, r, c] = tiles.shape.map(|v| v as usize);
        let frame = 32 * r * 32 * c * 3;
        let mut out = vec![0u8; (8 * (f - 1) + 1) * frame];
        let took = self.decode_tiled_with(latent, tiles, false, watch, &mut |t, values| {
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
        watch: &mut Watch,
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
                    let run = gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
                    took += run;
                    watch.done(run)?;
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

    /// A latent of twice as many pixels (`frames x 2 rows x 2 cols` tokens) or frames (`2 frames - 1`), and the time on
    /// the card.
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

    /// The same in doubles, as the second-order sampler draws it.
    fn fine(&mut self, numbers: usize) -> Vec<f64> {
        floats(&self.draw(numbers)).map(f64::from).collect()
    }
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
        self.fine(numbers).into_iter().flat_map(|v| crate::flux2::to_bf16(v as f32).to_le_bytes()).collect()
    }

    fn fine(&mut self, numbers: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(numbers + 1);
        while out.len() < numbers {
            let (r, angle) = ((-2.0 * self.unit().ln()).sqrt(), std::f64::consts::TAU * self.unit());
            out.extend([r * angle.cos(), r * angle.sin()]);
        }
        out.truncate(numbers);
        out
    }
}

/// Floats as bytes.
fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Floats rounded to bf16, as bytes.
fn rounded(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|&v| crate::flux2::to_bf16(v).to_le_bytes()).collect()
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

/// One ancestral Euler step, `eta` of its noise made anew, from level `sigma` to `next` (not 0): `ltx-core`'s `EulerAncestralDiffusionStep`
/// in floats, rounded to bf16.
pub fn ancestral(latent: &[u8], denoised: &[u8], sigma: f32, next: f32, eta: f32, noise: &[u8]) -> Vec<u8> {
    let ratio = 1.0 + (next / sigma - 1.0) * eta;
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

/// The denoised latents of one step at level `sigma`, made tile by tile over the scene's tiles: each tile's video
/// weighted by its blend masks and added up, the audio's averaged over the tiles, as every tile sees all of it, and
/// an appended token's over the tiles that keep it (`TiledDiffusionModel`); in floats, then rounded to bf16. With one
/// tile, the pass's own denoised latents. `video` is the video's tokens then the appended ones.
pub fn denoised(transformer: &Transformer, step: usize, sigma: f32, video: &[u8], audio: &[u8]) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
    denoised_by(transformer, Pass::Prompt, step, sigma, video, audio)
}

/// How one stream of a guided step leaves its unguided passes (`MultiModalGuiderParams`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guidance {
    /// Away from the negative prompt's result: 1 for none.
    pub prompt: f32,
    /// Away from the result with the perturbed block's attentions passed over: 0 for none.
    pub perturbed: f32,
    /// Away from the stream's result without the other stream: 1 for none.
    pub crossed: f32,
    /// How far the guided result is brought back to the prompt's result's spread: 0 to 1.
    pub rescale: f32,
}

impl Guidance {
    /// The makers' for the video and the sound of LTX-2.3 and later.
    pub const VIDEO: Guidance = Guidance { prompt: 3.0, perturbed: 1.0, crossed: 3.0, rescale: 0.7 };
    pub const SOUND: Guidance = Guidance { prompt: 7.0, perturbed: 1.0, crossed: 3.0, rescale: 0.7 };
    /// Theirs with the second-order sampler (`LTX_2_3_HQ_PARAMS`).
    pub const VIDEO_FINE: Guidance = Guidance { prompt: 3.0, perturbed: 0.0, crossed: 3.0, rescale: 0.45 };
    pub const SOUND_FINE: Guidance = Guidance { prompt: 7.0, perturbed: 0.0, crossed: 3.0, rescale: 1.0 };

    /// The passes a step of two such streams takes, the prompt's first.
    pub fn passes(both: &[Guidance; 2]) -> Vec<Pass> {
        let mut passes = vec![Pass::Prompt];
        passes.extend(both.iter().any(|g| g.prompt != 1.0).then_some(Pass::Negative));
        passes.extend(both.iter().any(|g| g.perturbed != 0.0).then_some(Pass::Values));
        passes.extend(both.iter().any(|g| g.crossed != 1.0).then_some(Pass::Apart));
        passes
    }

    /// The guided result of a stream's results by each pass (bf16), `mask` its tokens' masks: the spreads are the
    /// tokens' that are made. As `MultiModalGuider.calculate`, in floats, rounded to bf16.
    pub fn apply(&self, passes: &[Pass], made: &[Vec<u8>], mask: &[f32]) -> Vec<u8> {
        let of = |pass: Pass| passes.iter().position(|p| *p == pass).map(|i| floats(&made[i]).collect::<Vec<f32>>());
        let prompt = of(Pass::Prompt).unwrap_or_default();
        let mut guided = prompt.clone();
        let ways = [(Pass::Negative, self.prompt - 1.0), (Pass::Values, self.perturbed), (Pass::Apart, self.crossed - 1.0)];
        for (pass, by) in ways.into_iter().filter(|(_, by)| *by != 0.0) {
            for ((g, p), x) in guided.iter_mut().zip(&prompt).zip(of(pass).unwrap_or_default()) {
                *g += by * (p - x);
            }
        }
        if self.rescale != 0.0 {
            let spread = |values: &[f32]| -> f64 {
                let made = || values.chunks(128).zip(mask).filter(|(_, m)| **m != 0.0).flat_map(|(t, _)| t.iter().map(|v| *v as f64));
                let count = made().count() as f64;
                let mean = made().sum::<f64>() / count;
                (made().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt()
            };
            if mask.iter().any(|m| *m != 0.0) {
                let factor = (self.rescale as f64 * (spread(&prompt) / spread(&guided)) + (1.0 - self.rescale as f64)) as f32;
                guided.iter_mut().for_each(|v| *v *= factor);
            }
        }
        rounded(&guided)
    }
}

/// The denoised latents of a guided step (`_guided_denoise`): each of its passes, then each stream's guidance.
pub fn guided(
    transformer: &Transformer,
    by: &[Guidance; 2],
    step: usize,
    sigma: f32,
    video: &[u8],
    audio: &[u8],
) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
    guided_watched(transformer, by, step, sigma, video, audio, &mut Watch::none())
}

fn guided_watched(
    transformer: &Transformer,
    by: &[Guidance; 2],
    step: usize,
    sigma: f32,
    video: &[u8],
    audio: &[u8],
    watch: &mut Watch,
) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
    let passes = Guidance::passes(by);
    let (mut videos, mut sounds, mut took) = (Vec::new(), Vec::new(), std::time::Duration::ZERO);
    for (i, &pass) in passes.iter().enumerate() {
        let (v, a, t) = denoised_watched(transformer, pass, step, sigma, video, audio, (i, passes.len()), watch)?;
        videos.push(v);
        sounds.push(a);
        took += t;
    }
    let scene = &transformer.scene;
    Ok((by[0].apply(&passes, &videos, &scene.video.mask), by[1].apply(&passes, &sounds, &scene.sound.mask), took))
}

/// The denoised latents of one pass of a step.
pub fn denoised_by(
    transformer: &Transformer,
    pass: Pass,
    step: usize,
    sigma: f32,
    video: &[u8],
    audio: &[u8],
) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
    denoised_watched(transformer, pass, step, sigma, video, audio, (0, 1), &mut Watch::none())
}

/// The same, each tile told to `watch`: the pass is the `nth` of the step's `of`.
#[allow(clippy::too_many_arguments)]
fn denoised_watched(
    transformer: &Transformer,
    pass: Pass,
    step: usize,
    sigma: f32,
    video: &[u8],
    audio: &[u8],
    (nth, of): (usize, usize),
    watch: &mut Watch,
) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
    let scene = &transformer.scene;
    let (row, own) = (TOKEN, scene.video.own());
    let (levels, given) = (scene.video.levels(), &scene.sound.mask);
    let all = scene.tiles.tiles();
    let (mut sum_v, mut sum_a) = (vec![0f32; video.len() / 2], vec![0f32; audio.len() / 2]);
    let mut kept = vec![0f32; scene.video.len() - own];
    let mut took = std::time::Duration::ZERO;
    for (i, (&tile, window)) in all.iter().zip(&scene.windows).enumerate() {
        transformer.at(i)?;
        let mut latent = if own == 0 { Vec::new() } else { scene.tiles.gather(video, row, tile) };
        let mine = latent.len() / 2;
        for &t in &window.extra {
            latent.extend_from_slice(&video[(own + t as usize) * row..][..row]);
        }
        let (v, a, t) = transformer.pass_of(pass, step, &latent, audio)?;
        took += t;
        watch.passed(nth * all.len() + i + 1, of * all.len(), t)?;
        let made: Vec<f32> = floats(&Layout::denoised(&latent, &v, |t| sigma * levels[window.level[t] as usize])).collect();
        if own > 0 {
            scene.tiles.add(&mut sum_v[..own * 128], 128, tile, &made[..mine]);
        }
        for (&t, values) in window.extra.iter().zip(made[mine..].chunks(128)) {
            kept[t as usize] += 1.0;
            for (s, d) in sum_v[(own + t as usize) * 128..].iter_mut().zip(values) {
                *s += d;
            }
        }
        for (s, d) in sum_a.iter_mut().zip(floats(&Layout::denoised(audio, &a, |t| sigma * given[t]))) {
            *s += d;
        }
    }
    for (n, values) in kept.iter().zip(sum_v[own * 128..].chunks_mut(128)).filter(|(n, _)| **n > 1.0) {
        values.iter_mut().for_each(|v| *v /= n);
    }
    let n = all.len() as f32;
    sum_a.iter_mut().for_each(|v| *v /= n);
    Ok((rounded(&sum_v), rounded(&sum_a), took))
}

/// How a stage goes from one level to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Way {
    /// Ancestral Euler steps, noise added again at each, all of what a step can (1) or a part: the distilled model's.
    Ancestral(f32),
    /// Euler steps without noise: the dev model's.
    Euler,
    /// Second-order steps of two passes each (`res_2s`), with noise: the makers' for the dev model at its best.
    Second,
}

/// A stage's steps, and its guidance (the video's, the sound's) if it has one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub way: Way,
    pub guidance: Option<[Guidance; 2]>,
    /// Steps skipped up to this threshold (`step_cache`), by Euler steps alone.
    pub cache: Option<f64>,
}

impl Sampling {
    pub const DISTILLED: Sampling = Sampling { way: Way::Ancestral(1.0), guidance: None, cache: None };

    /// The least level a second-order step goes to, for its logarithm; the last pass takes the rest away.
    const LEAST: f32 = 0.0011;

    /// The levels the transformer is run at over `sigmas` (which end with 0), in order.
    pub fn levels(&self, sigmas: &[f32]) -> Vec<f32> {
        let steps = &sigmas[..sigmas.len() - 1];
        if self.way != Way::Second {
            return steps.to_vec();
        }
        let next = steps.iter().skip(1).copied().chain([Self::LEAST]);
        let mut levels: Vec<f32> = steps.iter().zip(next).flat_map(|(&s, n)| [s, (s as f64 * n as f64).sqrt() as f32]).collect();
        levels.push(Self::LEAST);
        levels
    }
}

/// The dev model's levels (`LTX2Scheduler`): `steps` of them evenly from 1, shifted by a video of `tokens` tokens
/// (4096 where the makers give none), stretched for the last to be 0.1, then 0.
pub fn dev_schedule(steps: usize, tokens: usize) -> Vec<f32> {
    let slope = (2.05 - 0.95) / (4096.0 - 1024.0);
    let shift = (tokens as f64 * slope + (0.95 - slope * 1024.0)).exp();
    let (count, by) = (steps + 1, -1.0 / steps as f32);
    // (`torch.linspace`, from both ends.)
    let even = |i: usize| if i < count / 2 { 1.0 + by * i as f32 } else { -by * (count - i - 1) as f32 };
    let shifted: Vec<f32> = (0..steps).map(|i| shift as f32 / (shift as f32 + (1.0 / even(i) - 1.0))).collect();
    let scale = (1.0 - shifted[steps - 1]) / (1.0 - 0.1);
    shifted.iter().map(|s| 1.0 - (1.0 - s) / scale).chain([0.0]).collect()
}

/// One Euler step from level `sigma` to `next` (`EulerDiffusionStep`), in floats, rounded to bf16.
fn euler(latent: &[u8], denoised: &[u8], sigma: f32, next: f32) -> Vec<u8> {
    let by = next - sigma;
    floats(latent).zip(floats(denoised)).flat_map(|(x, d)| crate::flux2::to_bf16(x + (x - d) / sigma * by).to_le_bytes()).collect()
}

/// A second-order step's weights over `h`, the logarithm of its levels' ratio (`get_res2s_coefficients`): the first
/// result's in the middle, then each result's at the end.
fn second_order(h: f64) -> [f64; 3] {
    let one = |z: f64| if z.abs() < 1e-10 { 1.0 } else { (z.exp() - 1.0) / z };
    let two = |z: f64| if z.abs() < 1e-10 { 0.5 } else { (z.exp() - 1.0 - z) / (z * z) };
    let b2 = two(-h) / 0.5;
    [0.5 * one(-h * 0.5), one(-h) - b2, b2]
}

/// A latent moved from level `sigma` to `next` towards `denoised`, half of the noise it keeps drawn again
/// (`Res2sDiffusionStep` at eta 0.5): `noise` is first brought to mean 0 and deviation 1.
fn stirred(from: &[f64], denoised: &[f64], sigma: f64, next: f64, mut noise: Vec<f64>) -> Vec<f64> {
    let count = noise.len() as f64;
    let mean = noise.iter().sum::<f64>() / count;
    let deviation = (noise.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt();
    noise.iter_mut().for_each(|v| *v = (*v - mean) / deviation);
    let up = next * 0.5;
    let kept = (next * next - up * up).sqrt();
    let alpha = 1.0 - next + kept;
    let down = kept / alpha;
    let each = from.iter().zip(denoised).zip(&noise);
    each.map(|((x, d), n)| {
        let eps = (x - d) / (sigma - next);
        alpha * (x - sigma * eps + down * eps) + up * n
    })
    .collect()
}

/// A stage of the sampler over the transformer's scene, from `video` and `audio` (their tokens x 128 bf16, already
/// noised to the first level: `Tokens::noised`): each level the denoised latents (a pass a tile), an ancestral step
/// to the next level; the last level's denoised latents. After each of the two, a token is as clean as its mask
/// says. Each step is told to `watch`.
pub fn stage(
    transformer: &Transformer,
    sigmas: &[f32],
    video: Vec<u8>,
    audio: Vec<u8>,
    noise: &mut dyn Noise,
    watch: &mut Watch,
) -> Result<(Vec<u8>, Vec<u8>)> {
    sampled(transformer, &Sampling::DISTILLED, sigmas, video, audio, noise, watch)
}

/// The same in any way, with or without guidance (`euler_denoising_loop`, `res2s_audio_video_denoising_loop`).
pub fn sampled(
    transformer: &Transformer,
    how: &Sampling,
    sigmas: &[f32],
    video: Vec<u8>,
    audio: Vec<u8>,
    noise: &mut dyn Noise,
    watch: &mut Watch,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let scene = &transformer.scene;
    ensure!(video.len() == scene.video.len() * TOKEN && audio.len() == scene.sound.len() * TOKEN, "latents of the scene's tokens");
    let levels = how.levels(sigmas);
    transformer.prepare(&levels)?;
    let count = scene.windows.len();
    let tiled = if count > 1 { format!(" ({count} tiles)") } else { String::new() };
    let made = |level: usize, video: &[u8], audio: &[u8], watch: &mut Watch| match &how.guidance {
        Some(by) => guided_watched(transformer, by, level, levels[level], video, audio, watch),
        None => denoised_watched(transformer, Pass::Prompt, level, levels[level], video, audio, (0, 1), watch),
    };
    ensure!(how.cache.is_none() || how.way == Way::Euler, "steps are not skipped where fresh noise is drawn");
    let cache = how.cache.map(|threshold| StepCache::new(threshold, levels.len())).transpose()?.map(std::cell::RefCell::new);
    let passes = |level: usize, video: &[u8], audio: &[u8], watch: &mut Watch| match &cache {
        Some(cache) => cached(&mut cache.borrow_mut(), levels[level], [video, audio], |[video, audio]| made(level, video, audio, watch)),
        None => made(level, video, audio, watch),
    };
    walked(how.way, &levels, [&scene.video, &scene.sound], [video, audio], &passes, noise, &tiled, watch)
}

/// The denoised latents of the two streams, by `made` or, where the cache skips the step, from the last ones.
fn cached(
    cache: &mut StepCache,
    sigma: f32,
    latents: [&[u8]; 2],
    made: impl FnOnce([&[u8]; 2]) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)>,
) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
    let x = latents.map(|bytes| floats(bytes).collect::<Vec<f32>>());
    let mut by_model = None;
    // (The streams' velocities, `(latents - denoised) / sigma`: what a cache takes and gives.)
    let velocities = cache.velocities([&x[0], &x[1]], || {
        let (video, audio, took) = made(latents)?;
        let velocity = |x: &[f32], denoised: &[u8]| x.iter().zip(floats(denoised)).map(|(x, d)| (x - d) / sigma).collect();
        let velocities = [velocity(&x[0], &video), velocity(&x[1], &audio)];
        by_model = Some((video, audio, took));
        Ok(velocities)
    })?;
    Ok(by_model.unwrap_or_else(|| {
        let [video, audio] = [0, 1].map(|s| rounded(&x[s].iter().zip(&velocities[s]).map(|(x, v)| x - sigma * v).collect::<Vec<f32>>()));
        (video, audio, std::time::Duration::ZERO)
    }))
}

/// What a step's passes make of the latents at the level of a place in the list: the denoised latents, and the time.
type Passes<'a> = dyn Fn(usize, &[u8], &[u8], &mut Watch) -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> + 'a;

/// The steps over `levels` (`Sampling::levels`) from the two latents, the denoised ones made by `passes`. Each level
/// is a part of the watched stage, and its line of text ends with `tiled`.
#[allow(clippy::too_many_arguments)]
fn walked(
    way: Way,
    levels: &[f32],
    [of_video, of_sound]: [&Tokens; 2],
    [mut video, mut audio]: [Vec<u8>; 2],
    passes: &Passes,
    noise: &mut dyn Noise,
    tiled: &str,
    watch: &mut Watch,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let held = |tokens: &Tokens, values: Vec<u8>| {
        if tokens.mask.iter().all(|&m| m == 1.0) {
            return values;
        }
        let mut values: Vec<f32> = floats(&values).collect();
        tokens.held(&mut values);
        rounded(&values)
    };
    // (What a step's passes make of the latents at the `level`th level, what is given put back.)
    let made = |level: usize, video: &[u8], audio: &[u8], watch: &mut Watch| -> Result<(Vec<u8>, Vec<u8>, std::time::Duration)> {
        let (v, a, took) = passes(level, video, audio, watch)?;
        watch.done(took)?;
        Ok((held(of_video, v), held(of_sound, a), took))
    };
    let ms = |took: std::time::Duration| took.as_secs_f64() * 1e3;
    if way == Way::Second {
        let steps = levels.len() / 2;
        for i in 0..steps {
            let (sigma, next) = (levels[2 * i], levels[2 * i + 2]);
            let (first_v, first_a, first) = made(2 * i, &video, &audio, watch)?;
            let h = -(next as f64 / sigma as f64).ln();
            let middle = (sigma as f64 * next as f64).sqrt();
            let mut half = |tokens: &Tokens, latent: &[u8], result: &[u8]| {
                let mut step = Second::new(latent, result, h);
                let drawn = noise.fine(latent.len() / 2);
                let between = step.middle(tokens, sigma as f64, middle, drawn);
                (step, between)
            };
            let (mut sv, mid_v) = half(of_video, &video, &first_v);
            let (mut sa, mid_a) = half(of_sound, &audio, &first_a);
            let (second_v, second_a, second) = made(2 * i + 1, &mid_v, &mid_a, watch)?;
            video = sv.end(of_video, &second_v, sigma as f64, next as f64, noise.fine(video.len() / 2));
            audio = sa.end(of_sound, &second_a, sigma as f64, next as f64, noise.fine(audio.len() / 2));
            watch.say(format!("step {}/{steps} at {sigma}: {:.0} ms{tiled}", i + 1, ms(first + second)));
        }
        let (v, a, took) = made(2 * steps, &video, &audio, watch)?;
        watch.say(format!("the last noise taken away: {:.0} ms{tiled}", ms(took)));
        return Ok((v, a));
    }
    let steps = levels.len();
    for (i, &sigma) in levels.iter().enumerate() {
        let (dv, da, took) = made(i, &video, &audio, watch)?;
        let made = if took.is_zero() { "skipped".to_string() } else { format!("{:.0} ms{tiled}", ms(took)) };
        watch.say(format!("step {}/{steps} at {sigma}: {made}", i + 1));
        let Some(&next) = levels.get(i + 1) else {
            return Ok((dv, da));
        };
        let Way::Ancestral(eta) = way else {
            video = euler(&video, &dv, sigma, next);
            audio = euler(&audio, &da, sigma, next);
            continue;
        };
        let (nv, na) = (noise.draw(video.len() / 2), noise.draw(audio.len() / 2));
        video = held(of_video, ancestral(&video, &dv, sigma, next, eta, &nv));
        audio = held(of_sound, ancestral(&audio, &da, sigma, next, eta, &na));
    }
    Ok((video, audio))
}

/// One stream's second-order step, in doubles: where it starts from, the first result, and the weights.
struct Second {
    anchor: Vec<f64>,
    result: Vec<f64>,
    h: f64,
    by: [f64; 3],
}

impl Second {
    fn new(latent: &[u8], result: &[u8], h: f64) -> Second {
        let doubles = |values: &[u8]| floats(values).map(f64::from).collect();
        Second { anchor: doubles(latent), result: doubles(result), h, by: second_order(h) }
    }

    /// The latent (bf16) at the step's middle level, half of its noise drawn again. The start is then moved for the
    /// step to pass by it: the makers go `start = middle - c (result - start)` 100 times over, whose end is
    /// `(middle - c result) / (1 - c)` (c is under 0.23 where they do).
    fn middle(&mut self, tokens: &Tokens, sigma: f64, middle: f64, noise: Vec<f64>) -> Vec<u8> {
        let c = self.h * self.by[0];
        let towards: Vec<f64> = self.anchor.iter().zip(&self.result).map(|(x, d)| x + c * (d - x)).collect();
        let mut at = stirred(&self.anchor, &towards, sigma, middle, noise);
        tokens.held_fine(&mut at);
        if self.h < 0.5 && sigma > 0.03 {
            self.anchor = at.iter().zip(&self.result).map(|(m, d)| (m - c * d) / (1.0 - c)).collect();
        }
        at.iter().flat_map(|&v| crate::flux2::to_bf16(v as f32).to_le_bytes()).collect()
    }

    /// The latent at the step's end, from the result at its middle.
    fn end(&mut self, tokens: &Tokens, second: &[u8], sigma: f64, next: f64, noise: Vec<f64>) -> Vec<u8> {
        let [_, b1, b2] = self.by;
        let results = self.result.iter().zip(floats(second));
        let towards: Vec<f64> = self.anchor.iter().zip(results).map(|(x, (d, e))| x + self.h * (b1 * (d - x) + b2 * (e as f64 - x))).collect();
        let mut at = stirred(&self.anchor, &towards, sigma, next, noise);
        tokens.held_fine(&mut at);
        at.iter().flat_map(|&v| crate::flux2::to_bf16(v as f32).to_le_bytes()).collect()
    }
}

/// What to make: a prompt, the video's size (sides multiples of 64, frames one more than a multiple of 8), its
/// frames a second, and the seed of its noise.
#[derive(Debug)]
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
    /// An IC-LoRA and the video that guides it, seen by the stages that `stages` says.
    pub guide: Option<Guide>,
    /// Pictures the video is made from, seen by every stage.
    pub images: Vec<Still>,
    /// One stage at the size, the first stage's 8 levels from noise (as the makers run Refine-Details), rather than
    /// two.
    pub one_stage: bool,
    /// A long video made in chunks of at most so many frames, each going on from the last `carry` frames of the one
    /// before (the makers' are 97 and 25); 0: whole.
    pub chunk: u32,
    pub carry: u32,
    /// What the video goes on from: its first frames and their sound, given (17 frames or more).
    pub before: Option<Taken>,
    /// A video of which a part is made again, in one stage at its size.
    pub retake: Option<Retake>,
    /// A sound (48 kHz) the video is made to go with. The clip's sound is then this one itself.
    pub heard: Option<Stereo>,
    /// The dev model's way, when the transformer's file is the dev model's: the distilled model's when none.
    pub dev: Option<Dev>,
    /// The diffusion decoder's file, to decode the pictures with it rather than with the convolutional one.
    pub diffusion: Option<WeightFile>,
    /// The video's attention spared at the full size, for long and large clips: only the blocks of tokens whose score is
    /// this many standard deviations over their row's mean are computed exactly, the others by their means (1: about a
    /// sixth; 1.3: a tenth). Another clip than without, near it. None: every token attends to every token.
    pub sparse: Option<f32>,
}

/// How the dev model makes a clip (`TI2VidTwoStagesPipeline`, and `TI2VidTwoStagesHQPipeline` when `fine`): the first
/// stage (or the only one) guided over `steps` levels; the second with the distilled LoRA in its weights, over the
/// distilled model's 3 levels.
pub struct Dev {
    /// What the clip is guided away from.
    pub negative: String,
    /// The video's guidance and the sound's.
    pub guidance: [Guidance; 2],
    pub steps: usize,
    /// Second-order steps, two passes each, in both stages.
    pub fine: bool,
    /// The first stage's steps whose result is expected to be what the last ones say it will be are skipped, up to this
    /// threshold (`step_cache`); none skipped when none. Not when `fine`.
    pub cache: Option<f64>,
    /// The second stage's weights: the dev model's with the distilled LoRA merged into them.
    pub refiner: Option<WeightFile>,
}

impl Dev {
    /// The makers' negative prompt (`DEFAULT_NEGATIVE_PROMPT`).
    pub const NEGATIVE: &str = "has_subtitles, has_blurbox, transition from black, transition to black, speech_ending_short, \
        blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, \
        grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, \
        deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, \
        wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of \
        field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent \
        lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny \
        valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, \
        mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, \
        off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward \
        pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, \
        inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts.";

    /// The steps the makers take: 30, or 15 of two passes.
    pub fn steps(fine: bool) -> usize {
        if fine { 15 } else { 30 }
    }

    /// The makers' guidance of the video and of the sound.
    pub fn guidance(fine: bool) -> [Guidance; 2] {
        if fine { [Guidance::VIDEO_FINE, Guidance::SOUND_FINE] } else { [Guidance::VIDEO, Guidance::SOUND] }
    }

    /// How each stage is sampled.
    fn sampling(&self, first: bool) -> Sampling {
        let way = if self.fine { Way::Second } else { Way::Euler };
        Sampling { way, guidance: first.then_some(self.guidance), cache: self.cache.filter(|_| first) }
    }

    fn check(&self, request: &Request) -> Result<()> {
        ensure!((1..=100).contains(&self.steps), "1 to 100 steps, not {}", self.steps);
        ensure!(self.cache.is_none() || !self.fine, "steps are not skipped where fresh noise is drawn: not with the fine way");
        self.cache.map(|threshold| StepCache::new(threshold, self.steps)).transpose()?;
        ensure!(request.guide.is_none(), "an IC-LoRA's guide is seen by the distilled model, not the dev model");
        ensure!(request.one_stage || self.refiner.is_some(), "the dev model's second stage has the distilled LoRA in its weights");
        Ok(())
    }
}

impl std::fmt::Debug for Dev {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Dev {{ {} steps, fine {}, {:?}, away from {:?} }}", self.steps, self.fine, self.guidance, self.negative)
    }
}

/// Frames of an existing video (RGB bytes at the size) and the sound that goes with them (48 kHz), if it has one.
pub struct Taken {
    pub frames: Vec<u8>,
    pub sound: Option<Stereo>,
}

impl std::fmt::Debug for Taken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Taken {{ {} bytes of frames, {} samples }}", self.frames.len(), self.sound.as_ref().map_or(0, |s| s[0].len()))
    }
}

/// An existing video of which `span` (seconds) is made again (`RetakePipeline`): its pictures, its sound, or both.
/// What is not made again is seen by what is. A video without a sound is given one.
#[derive(Debug)]
pub struct Retake {
    pub source: Taken,
    pub span: [f32; 2],
    pub video: bool,
    pub sound: bool,
}

/// Frames of RGB, one after the other: bytes of display values, or floats of what the model sees, from 0 to 1 (display
/// values, or ACEScct codes with a LoRA trained on them: `hdr::Space::to`).
pub enum Frames {
    Bytes(Vec<u8>),
    Floats(Vec<f32>),
}

impl Frames {
    /// How many numbers.
    pub fn len(&self) -> usize {
        match self {
            Frames::Bytes(v) => v.len(),
            Frames::Floats(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The latent of the frames `which`, each `frame` numbers.
    fn encoded(&self, which: &[usize], frame: usize, encoder: &Encoder, tiles: &Grid) -> Result<Vec<u8>> {
        fn some<'a, T: Copy>(of: &'a [T], which: &[usize], frame: usize) -> std::borrow::Cow<'a, [T]> {
            match which {
                [first, .., last] if last - first + 1 == which.len() => of[first * frame..(last + 1) * frame].into(),
                _ => which.iter().flat_map(|t| &of[t * frame..][..frame]).copied().collect(),
            }
        }
        Ok(match self {
            Frames::Bytes(v) => encoder.encode_tiled(&some(v, which, frame), tiles)?.0,
            Frames::Floats(v) => encoder.encode_tiled_values(&some(v, which, frame), tiles)?.0,
        })
    }
}

impl From<Vec<u8>> for Frames {
    fn from(bytes: Vec<u8>) -> Self {
        Frames::Bytes(bytes)
    }
}

/// An IC-LoRA's guide: the LoRA, and the video it is conditioned on as frames of RGB (`frames` of the clip, each
/// `width x height` over what the LoRA asks, `LoraWeights::smaller`) and, for a first stage at half the size that
/// sees it, at half of that; and how strongly it holds (1 by default).
pub struct Guide {
    pub lora: LoraWeights,
    pub frames: Frames,
    pub half: Option<Frames>,
    pub strength: f32,
}

impl Guide {
    /// Its latent among a video's tokens, for a stage at half the size or at the size. (A slower guide has the
    /// clip's first frame, then one in every `slower`: `temporal_subsample`.) Of a chunk, the frames it spans, without
    /// the tokens that touch what it is given.
    fn put(&self, gpu: &Gpu, vae: &WeightFile, half: bool, video: &mut Tokens, chunk: &Chunk, fps: f32) -> Result<()> {
        let (smaller, slower) = (self.lora.smaller, self.lora.slower);
        let [f, r, c] = video.grid;
        let grid = [(f - 1) / slower + 1, r / smaller, c / smaller];
        let frames = if half { self.half.as_ref().context("the guide at half the size")? } else { &self.frames };
        let frame = (32 * grid[1] * 32 * grid[2] * 3) as usize;
        let which: Vec<usize> = std::iter::once(0).chain((1..=8 * (f - 1)).step_by(slower as usize)).map(|t| (chunk.start + t) as usize).collect();
        let (encoder, tiles) = encoder_for(gpu, vae, grid)?;
        let skipped = if chunk.before == 0 { 0 } else { (chunk.before - 1).div_ceil(8 * slower) + 1 };
        video.reference_after(skipped, &frames.encoded(&which, frame, &encoder, &tiles)?, grid, self.strength, (smaller, slower), fps)
    }
}

/// The video encoder for a latent of a size: whole where it fits the decoder's tiles, else in them (a whole 1080p
/// clip would not fit the card).
pub(crate) fn encoder_for<'a>(gpu: &'a Gpu, vae: &WeightFile, shape: [u32; 3]) -> Result<(Encoder<'a>, Grid)> {
    let tiles = Grid::new(shape, DECODE_TILE, DECODE_OVERLAP)?;
    let [frames, rows, cols] = tiles.tile();
    Ok((Encoder::load(gpu, vae, VideoEncoder { frames, rows, cols })?, tiles))
}

/// A picture that conditions the video: its RGB bytes at its own size, scaled to cover each stage's and cropped to
/// its middle.
#[derive(Clone)]
pub struct Still {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// The video's frame it is at. A guide's may be before the video (negative) or past its end.
    pub frame: i32,
    /// Held in place of the frame, so that the video passes through it (frame 0, or one more than a multiple of 8);
    /// or shown beside the video as a guide.
    pub place: bool,
    /// How much of it is kept: 1 as it is, less lets the model change it.
    pub strength: f32,
}

impl std::fmt::Debug for Still {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let how = if self.place { "in place of" } else { "a guide at" };
        write!(f, "Still {{ {} x {}, {how} frame {}, strength {} }}", self.width, self.height, self.frame, self.strength)
    }
}

impl Still {
    /// The latent frame that one held in place of `frame` replaces: the first latent frame is frame 0 alone, the next
    /// frames 1 to 8.
    pub fn latent_frame(frame: i32) -> Option<u32> {
        match frame {
            0 => Some(0),
            f if f > 0 && f % 8 == 1 => Some((f as u32 - 1) / 8 + 1),
            _ => None,
        }
    }

    /// Its latent among a video's tokens, at the video's frame `frame` (its own, counted from the start of the chunk
    /// that has it): in place of the frame, or a guide after them.
    pub fn put(&self, video: &mut Tokens, latent: &[u8], frame: i32, fps: f32) -> Result<()> {
        match Self::latent_frame(frame).filter(|_| self.place) {
            Some(at) => video.replace(at, latent, self.strength),
            None => video.guide(latent, frame, self.strength, fps),
        }
    }

    pub(crate) fn check(&self, frames: u32) -> Result<()> {
        ensure!(self.width >= 2 && self.height >= 2 && self.rgb.len() == (self.width * self.height * 3) as usize, "a picture of its own size");
        ensure!((0.0..=1.0).contains(&self.strength), "a picture's strength is from 0 to 1, not {}", self.strength);
        if self.place {
            ensure!(
                Self::latent_frame(self.frame).is_some_and(|f| f < (frames - 1) / 8 + 1),
                "a picture takes the place of frame 0, or of one that is one more than a multiple of 8, inside the video: frame {} can only be a guide",
                self.frame
            );
        }
        Ok(())
    }

    /// Its values from 0 to 1 at `width x height`, scaled to cover it and cropped to the middle as the makers do
    /// (`resize_and_center_crop`: bilinear, between the four nearest pixels). A picture twice the size or more is
    /// first halved, by the mean of each 2 x 2, for the bilinear to skip none of its pixels.
    pub fn fitted(&self, width: u32, height: u32) -> Vec<f32> {
        let (mut w, mut h) = (self.width as usize, self.height as usize);
        let (to_w, to_h) = (width as usize, height as usize);
        let mut from: Vec<f32> = self.rgb.iter().map(|&v| v as f32).collect();
        while w >= 2 * to_w && h >= 2 * to_h {
            let (hw, hh) = (w / 2, h / 2);
            let mut half = Vec::with_capacity(hw * hh * 3);
            for y in 0..hh {
                for x in 0..hw {
                    for c in 0..3 {
                        let at = |dy: usize, dx: usize| from[((2 * y + dy) * w + 2 * x + dx) * 3 + c];
                        half.push((at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1)) / 4.0);
                    }
                }
            }
            (from, w, h) = (half, hw, hh);
        }
        let scale = (to_h as f64 / h as f64).max(to_w as f64 / w as f64);
        let (new_w, new_h) = ((w as f64 * scale).ceil() as usize, (h as f64 * scale).ceil() as usize);
        let (left, top) = ((new_w - to_w) / 2, (new_h - to_h) / 2);
        // Each output's two source cells and the second's share (`align_corners=False`).
        let axis = |to: usize, first: usize, new: usize, old: usize| -> Vec<(usize, usize, f32)> {
            let ratio = old as f32 / new as f32;
            (first..first + to)
                .map(|i| {
                    let x = ((i as f32 + 0.5) * ratio - 0.5).max(0.0);
                    let cell = (x as usize).min(old - 1);
                    (cell, (cell + 1).min(old - 1), x - cell as f32)
                })
                .collect()
        };
        let (across, down) = (axis(to_w, left, new_w, w), axis(to_h, top, new_h, h));
        let mut out = Vec::with_capacity(to_w * to_h * 3);
        for &(y0, y1, ty) in &down {
            for &(x0, x1, tx) in &across {
                for c in 0..3 {
                    let at = |y: usize, x: usize| from[(y * w + x) * 3 + c];
                    let row = |y: usize| at(y, x0) * (1.0 - tx) + at(y, x1) * tx;
                    out.push((row(y0) * (1.0 - ty) + row(y1) * ty) / 255.0);
                }
            }
        }
        out
    }
}

impl std::fmt::Debug for Guide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Guide {{ {} numbers of frames, strength {} }}", self.frames.len(), self.strength)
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
        sound_frames(self.frames, self.fps)
    }

    /// The latent frames, rows and columns of `frames` of the video, at the size or at half of it.
    fn shape(&self, frames: u32, half: bool) -> [u32; 3] {
        let cell = if half { 64 } else { 32 };
        [latent_frames(frames), self.height / cell, self.width / cell]
    }

    /// Bytes of a frame at the size.
    fn frame(&self) -> usize {
        (self.width * self.height * 3) as usize
    }

    /// The chunks the video is made in.
    pub fn chunks(&self) -> Result<Vec<Chunk>> {
        let before = self.before.as_ref().map_or(0, |b| b.frames.len() / self.frame()) as u32;
        chunks(self.frames, self.chunk, self.carry, before)
    }

    /// Whether the windows split the picture (not only the frames).
    fn spatial(&self) -> bool {
        self.tiling.width != 0 || self.tiling.height != 0
    }

    /// The stages: for each, whether it is at half the size, its levels, and whether it runs with the guide and its
    /// LoRA. The makers' IC-LoRA recipes (`ic_lora.py`): the first stage with the guide,
    /// the second without (`DEFAULT_IC_LORA_STAGES`), or with it too when the windows split the picture
    /// (`spatial_tiled_ic_lora_stages`: a window of the second stage would otherwise make its own picture); or one
    /// stage at the size.
    fn stages(&self) -> Vec<Stage> {
        let guided = self.guide.is_some();
        let Some(dev) = &self.dev else {
            let stage = |half: bool, sigmas: &[f32], guided: bool| Stage { half, sigmas: sigmas.to_vec(), guided, how: Sampling::DISTILLED };
            return match self.one_stage {
                true => vec![stage(false, &STAGE1, guided)],
                false => vec![stage(true, &STAGE1, guided), stage(false, &STAGE2, guided && self.spatial())],
            };
        };
        // (The makers' scheduler is told the video's size by the second-order pipeline only.)
        let tokens = if dev.fine { self.shape(self.frames, !self.one_stage).iter().product::<u32>() as usize } else { 4096 };
        let sigmas = dev_schedule(dev.steps, tokens);
        let mut stages = vec![Stage { half: !self.one_stage, sigmas, guided, how: dev.sampling(true) }];
        if !self.one_stage {
            stages.push(Stage { half: false, sigmas: STAGE2.to_vec(), guided: false, how: dev.sampling(false) });
        }
        stages
    }

    /// Checks what is given of the video or its sound, and the chunks.
    fn given(&self) -> Result<()> {
        let cut = self.chunks()?;
        if let Some(dev) = &self.dev {
            dev.check(self)?;
        }
        ensure!(cut.len() == 1 || self.tiling.frames == 0, "a video is made in chunks, or sampled in windows of its frames: not both");
        if let Some(guide) = &self.guide {
            let slower = guide.lora.slower;
            let whole = cut.iter().all(|c| ((c.frames - 1) / 8).is_multiple_of(slower) && (c.start / 8).is_multiple_of(slower));
            ensure!(whole, "each chunk is a whole number of this IC-LoRA's guide frames ({slower} times slower than the clip)");
        }
        let sound = |s: &Stereo| s[0].len() == s[1].len() && !s[0].is_empty();
        let same = "a sound is a left and a right side of one length";
        ensure!(self.heard.as_ref().is_none_or(sound), "{same}");
        if let Some(before) = &self.before {
            let given = before.frames.len() / self.frame();
            ensure!(
                before.frames.len().is_multiple_of(self.frame()) && given % 8 == 1 && given >= 17 && given < self.frames as usize,
                "a video goes on from 17 frames or more, one more than a multiple of 8, and is longer than them: {given} are given"
            );
            ensure!(before.sound.as_ref().is_none_or(sound), "{same}");
            let placed = |i: &Still| i.place && (i.frame as usize) < given;
            ensure!(!self.images.iter().any(placed), "a picture cannot take the place of a frame that is given");
        }
        if let Some(retake) = &self.retake {
            ensure!(self.one_stage && cut.len() == 1, "a retake is one stage at the size, in one piece");
            ensure!(self.before.is_none() && self.heard.is_none(), "a retake has its own video and sound");
            ensure!(retake.source.frames.len() == self.frame() * self.frames as usize, "the video to retake is of the clip's size");
            ensure!(retake.source.sound.as_ref().is_none_or(sound), "{same}");
            ensure!(retake.video || retake.sound, "a retake makes the pictures again, the sound, or both");
            let ([from, to], end) = (retake.span, self.frames as f32 / self.fps);
            ensure!(from < to && to > 0.0 && from < end, "a retake's part starts before it ends, inside the clip's {end:.2} s");
        }
        Ok(())
    }

    fn check(&self) -> Result<()> {
        // (Halved, a side is still a multiple of the latent's 32 pixels.)
        let cell = if self.one_stage { 32 } else { 64 };
        ensure!(
            self.width.is_multiple_of(cell) && self.height.is_multiple_of(cell) && self.width >= 128 && self.height >= 128,
            "the sides are multiples of {cell}, 128 or more: {}x{} is not",
            self.width,
            self.height
        );
        ensure!(self.frames % 8 == 1, "the frames are one more than a multiple of 8 (49, 97, 121...): {} is not", self.frames);
        ensure!(self.fps > 0.0 && self.audio_tokens() >= 1, "at least a twenty-fifth of a second");
        if let Some(guide) = &self.guide {
            let (smaller, slower) = (guide.lora.smaller, guide.lora.slower);
            let half = self.stages().iter().any(|s| s.half && s.guided);
            let least = 32 * smaller * if half { 2 } else { 1 };
            ensure!(
                self.width.is_multiple_of(least) && self.height.is_multiple_of(least) && ((self.frames - 1) / 8).is_multiple_of(slower),
                "this IC-LoRA's guide is {smaller} times smaller and {slower} times slower than the clip: sides that are multiples of {least} and frames one more than a multiple of {} are needed",
                8 * slower
            );
            let bytes = (self.width / smaller * (self.height / smaller) * 3) as usize * self.frames as usize;
            ensure!(guide.frames.len() == bytes, "the guide's frames are of the size its LoRA asks");
            ensure!(!half || guide.half.as_ref().is_some_and(|h| h.len() == bytes / 4), "the guide at half the size, for the first stage");
        }
        self.images.iter().try_for_each(|image| image.check(self.frames))?;
        self.given()?;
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

/// A scene's latents noised to a stage's first level, from the video's and the sound's own if there are any.
pub(crate) fn noised(scene: &Scene, latents: [Option<&[u8]>; 2], level: f32, noise: &mut dyn Noise) -> (Vec<u8>, Vec<u8>) {
    let [nv, na] = [&scene.video, &scene.sound].map(|t| noise.draw(t.len() * 128));
    (scene.video.noised(latents[0], &nv, level), scene.sound.noised(latents[1], &na, level))
}

/// LTX-2.5's distilled two-stage pipeline (`DistilledPipeline`): the prompt read by Gemma 4 and the connectors; the
/// video and its sound sampled at half the size (8 levels), the video's latent upsampled and both noised again
/// and sampled at the size (3 levels); both decoded. `files` are the text encoder's, the transformer's, the
/// upsampler's, the video autoencoder's and the audio autoencoder's. Each part is on the card only while it runs.
/// The noise is this engine's (`Gaussian`), so a seed's video is not the makers' for that seed. With a guide, the
/// makers' IC-LoRA pipeline (`ICLoraPipeline`, `Request::stages`); `one_stage` samples once at the size. LoRAs for
/// every stage are merged into the transformer's file first (`lora::merge`).
pub fn make(gpu: &Gpu, files: &[WeightFile; 5], request: &Request, threads: usize, watch: &mut Watch) -> Result<Clip> {
    make_with_steps(gpu, files, request, threads, [8, 3], watch)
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

/// The prompt as the transformer reads it: its tokens through Gemma 4, then the connectors (which read the text
/// encoder's file and the transformer's, `files`).
pub(crate) fn read_prompt(gpu: &Gpu, files: &[WeightFile], prompt: &str, threads: usize, watch: &mut Watch) -> Result<Context> {
    watch.begin(progress::Stage::EncodeText, 1)?;
    let start = Instant::now();
    let ids = Gemma4::ids(&tokenizer(&files[0])?, prompt);
    let encoder = TextEncoder::load(gpu, &files[0], ids.len() as u32, threads)?;
    let states = encoder.states(&ids)?;
    if encoder.parts() > 1 {
        watch.say(format!("Gemma 4 loaded in {} parts", encoder.parts()));
    }
    let (streamed, _) = encoder.streamed();
    drop(encoder);
    let context = Prompt::load(gpu, &files[..2], ids.len() as u32, threads)?.context(&states)?;
    let streaming = if streamed > 0 { format!(", {streamed} of the encoder's layers streamed from the machine's memory") } else { String::new() };
    watch.say(format!("the prompt ({} tokens) read in {:.1} s{streaming}", ids.len(), start.elapsed().as_secs_f64()));
    watch.done(start.elapsed())?;
    Ok(context)
}

/// `tokens` of a sound's latent from its `from`th, nothing after its end (`audio_latent_for_layout`).
fn part(latent: &[u8], from: u32, tokens: u32) -> Vec<u8> {
    let start = (from as usize * TOKEN).min(latent.len());
    let mut out = latent[start..].to_vec();
    out.resize(tokens as usize * TOKEN, 0);
    out
}

/// Frames at half the size, each pixel the mean of four.
fn halved(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb.len() / 4);
    for frame in rgb.chunks(width * height * 3) {
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                for c in 0..3 {
                    let at = |dy: usize, dx: usize| frame[((y + dy) * width + x + dx) * 3 + c] as u32;
                    out.push(((at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1) + 2) / 4) as u8);
                }
            }
        }
    }
    out
}

/// A sound cut to the samples (48 kHz) of `frames` of a video, silence after its end.
pub(crate) fn lasting(mut sound: Stereo, frames: u32, fps: f32) -> Stereo {
    let samples = (frames as f64 / fps as f64 * 48_000.0).round_ties_even() as usize;
    sound.iter_mut().for_each(|side| side.resize(samples, 0.0));
    sound
}

/// A stage of the run: whether it is at half the size, its levels, whether it sees the guide, and each chunk's scene.
struct Run {
    half: bool,
    sigmas: Vec<f32>,
    how: Sampling,
    guided: bool,
    scenes: Vec<Scene>,
}

/// A stage as the request has it (`Request::stages`).
struct Stage {
    half: bool,
    sigmas: Vec<f32>,
    guided: bool,
    how: Sampling,
}

/// What each chunk of each stage sees, before the transformer is on the card: the pictures' and the guide's latents at
/// the size it runs at, what is given of the video and of the sound, and its tiles. (At half the size, the frames'
/// windows only unless the guide is seen: then the windows' size in latent cells, as the makers tile both stages in
/// pixels of the stage's own size.) A chunk that goes on from another has the place of what it will be given.
fn runs(
    gpu: &Gpu,
    files: &[WeightFile; 5],
    request: &Request,
    cut: &[Chunk],
    stages: Vec<Stage>,
    threads: usize,
    watch: &mut Watch,
) -> Result<Vec<Run>> {
    let given =
        !request.images.is_empty() || request.guide.is_some() || request.before.is_some() || request.retake.is_some() || request.heard.is_some();
    if given {
        watch.begin(progress::Stage::EncodeGuide, stages.len() * cut.len())?;
    }
    let fps = request.fps;
    let listen = |sound: &Stereo| crate::ltx_listen::encode(gpu, &files[4], sound, 48_000, threads);
    let heard = request.heard.as_ref().map(listen).transpose()?;
    let retaken = match &request.retake {
        Some(Retake { source: Taken { sound: Some(sound), .. }, .. }) => Some(listen(sound)?),
        _ => None,
    };
    let before = match &request.before {
        Some(Taken { sound: Some(sound), .. }) => Some(listen(sound)?),
        _ => None,
    };
    let mut runs = Vec::new();
    for (i, Stage { half, sigmas, guided, how }) in stages.into_iter().enumerate() {
        let [_, rows, cols] = request.shape(1, half);
        // (Frames that are given, at the stage's size.)
        let encoded = |rgb: &[u8]| -> Result<Vec<u8>> {
            let small = half.then(|| halved(rgb, request.width as usize, request.height as usize));
            let (encoder, tiles) = encoder_for(gpu, &files[3], request.shape((rgb.len() / request.frame()) as u32, half))?;
            Ok(encoder.encode_tiled(small.as_deref().unwrap_or(rgb), &tiles)?.0)
        };
        let stills = if request.images.is_empty() { None } else { Some(encoder_for(gpu, &files[3], [1, rows, cols])?) };
        let mut scenes = Vec::new();
        for chunk in cut {
            let start = Instant::now();
            let shape = request.shape(chunk.frames, half);
            let mut video = Tokens::video(shape, fps);
            let mut sound = Tokens::sound(sound_frames(chunk.frames, fps));
            let tokens = sound.own() as u32;
            if let Some(retake) = &request.retake {
                let latent = encoded(&retake.source.frames)?;
                if retake.video {
                    video.retake(&latent, retake.span)?
                } else {
                    video.freeze(&latent)?
                }
                if let Some(latent) = retaken.as_ref().map(|l| part(l, 0, tokens)) {
                    if retake.sound { sound.retake(&latent, retake.span)? } else { sound.freeze(&latent)? }
                }
            }
            if let Some((encoder, tiles)) = &stills {
                for image in &request.images {
                    if let Some(frame) = chunk.local(image.frame, request.frames) {
                        let latent = encoder.encode_tiled_values(&image.fitted(32 * cols, 32 * rows), tiles)?.0;
                        image.put(&mut video, &latent, frame, fps)?;
                    }
                }
            }
            if let Some(guide) = request.guide.as_ref().filter(|_| guided) {
                guide.put(gpu, &files[3], half, &mut video, chunk, fps)?;
            }
            match (&request.before, chunk.start) {
                (Some(taken), 0) => {
                    video.replace(0, &encoded(&taken.frames)?, 1.0)?;
                    if let Some(latent) = &before {
                        sound.replace(0, &part(latent, 0, sound_frames(chunk.before, fps).max(1)), 1.0)?;
                    }
                }
                (_, 0) => (),
                _ => {
                    let nothing = |tokens: u32| vec![0; tokens as usize * TOKEN];
                    video.replace(0, &nothing(latent_frames(chunk.before) * rows * cols), 1.0)?;
                    sound.replace(0, &nothing(sound_frames(chunk.before, fps).max(1)), 1.0)?;
                }
            }
            if let Some(latent) = &heard {
                sound.freeze(&part(latent, sound_frames(chunk.start, fps), tokens))?;
            }
            // (The dev model's second stage hears the first's sound, kept as it is: its place.)
            if i > 0 && how.way == Way::Euler && heard.is_none() {
                sound.freeze(&vec![0; tokens as usize * TOKEN])?;
            }
            let tiles = if half && !(guided && request.spatial()) { request.tiling.first(shape)? } else { request.tiling.second(shape)? };
            scenes.push(Scene::new(video, sound, tiles)?);
            if given {
                watch.done(start.elapsed())?;
            }
        }
        runs.push(Run { half, sigmas, how, guided, scenes });
    }
    Ok(runs)
}

/// An optional shorter distilled schedule changes the generated motion and sound.
/// The first stage starts at pure noise. The refinement stage starts at the
/// first retained noise level and adds correspondingly less noise.
pub fn make_with_steps(gpu: &Gpu, files: &[WeightFile; 5], request: &Request, threads: usize, steps: [usize; 2], watch: &mut Watch) -> Result<Clip> {
    made(gpu, files, request, threads, steps, watch, None)
}

/// A clip (`make`) whose frames are floats, for a guide of floats: each is handed to `emit` as soon as it is decoded, its
/// index and `height x width x 3` values from 0 to 1, of the space the guide is in. The clip that comes back has its
/// sound and no frames. Whole: not in chunks, nor going on from another clip, nor a retake.
pub fn make_floats(
    gpu: &Gpu,
    files: &[WeightFile; 5],
    request: &Request,
    threads: usize,
    watch: &mut Watch,
    emit: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
) -> Result<Clip> {
    ensure!(request.before.is_none() && request.retake.is_none(), "frames as floats are of a clip made whole");
    made(gpu, files, request, threads, [8, 3], watch, Some(emit))
}

/// What takes a clip's frames as floats.
type Emit<'a> = &'a mut dyn FnMut(usize, &[f32]) -> Result<()>;

fn made(
    gpu: &Gpu,
    files: &[WeightFile; 5],
    request: &Request,
    threads: usize,
    steps: [usize; 2],
    watch: &mut Watch,
    emit: Option<Emit>,
) -> Result<Clip> {
    request.check()?;
    let cut = request.chunks()?;
    ensure!(emit.is_none() || cut.len() == 1, "frames as floats are of a clip made whole, not in chunks");
    let [first, second] = steps;
    let (coarse, refine) = schedule(steps)?;
    ensure!(request.dev.is_none() || steps == [8, 3], "the distilled model's steps are not the dev model's");
    ensure!(!request.one_stage || second == 3, "stage two steps require two stages");
    if steps != [8, 3] {
        watch.say(format!("Approximate LTX-2.5 with {} coarse and {} refinement steps", first, if request.one_stage { 0 } else { second }));
    }
    let context = read_prompt(gpu, &files[..2], &request.prompt, threads, watch)?;
    // (A guided stage has the negative prompt's context after the prompt's.)
    let both = match &request.dev {
        Some(dev) => {
            let negative = read_prompt(gpu, &files[..2], &dev.negative, threads, watch)?;
            Some(Context { video: [&context.video[..], &negative.video].concat(), audio: [&context.audio[..], &negative.audio].concat() })
        }
        None => None,
    };

    let mut stages = request.stages();
    if request.dev.is_none() {
        stages[0].sigmas = coarse;
        if stages.len() == 2 {
            stages[1].sigmas = refine.to_vec();
        }
    }
    let start = Instant::now();
    let runs = runs(gpu, files, request, &cut, stages, threads, watch)?;
    let mut seen = Vec::new();
    match request.images.len() {
        0 => (),
        1 => seen.push("1 picture".to_string()),
        n => seen.push(format!("{n} pictures")),
    }
    let others = [
        (request.guide.is_some(), "the guide"),
        (request.before.is_some(), "the clip before"),
        (request.retake.is_some(), "the clip"),
        (request.heard.is_some(), "the sound"),
    ];
    seen.extend(others.iter().filter(|(given, _)| *given).map(|(_, what)| what.to_string()));
    if !seen.is_empty() {
        watch.say(format!("{} encoded in {:.1} s", seen.join(" and "), start.elapsed().as_secs_f64()));
    }

    let start = Instant::now();
    let layout = |run: &Run| {
        let lora = request.guide.as_ref().filter(|_| run.guided).map(|g| g.lora.lora).unwrap_or_default();
        let steps = run.how.levels(&run.sigmas).len() as u32;
        // (Sparse at the full size.)
        let tokens = run.scenes.iter().map(|s| s.layout(Layout::of(steps, 0)).sequence()).min().unwrap_or(0);
        let sparse = Sparse::of(request.sparse.filter(|_| !run.half), tokens, steps, run.sigmas[0] == 1.0);
        Layout { lora, guided: run.how.guidance.is_some(), sparse, ..Layout::of(steps, request.group) }
    };
    if request.sparse.is_some() && runs.iter().all(|run| layout(run).sparse.is_none()) {
        watch.say(format!("(attending whole all the same: fewer than {} tokens at the full size)", Sparse::LEAST));
    }
    for (i, run) in runs.iter().enumerate() {
        let (scene, n) = (&run.scenes[0], run.scenes[0].windows.len());
        if n > 1 {
            let [f, r, c] = scene.tiles.tile();
            // (A latent cell is 64 pixels of the video at half the size, 32 at the size.)
            let px = if run.half { 64 } else { 32 };
            watch.say(format!("stage {}: {n} tiles of {} frames, {} x {} pixels", i + 1, 8 * (f - 1) + 1, px * c, px * r));
        }
    }
    // (Every other size the transformer will be laid out for, with the same weights: the dev model's second stage has
    // its own.)
    let refiner = request.dev.as_ref().and_then(|d| d.refiner.as_ref());
    let laid_out = |runs: &[Run]| {
        let mut later: Vec<Layout> = Vec::new();
        for run in runs {
            for scene in &run.scenes {
                let laid = scene.layout(layout(run));
                if !later.contains(&laid) {
                    later.push(laid);
                }
            }
        }
        later.remove(0);
        later
    };
    // (Every pass of the transformer over the clip, of all the stages and chunks.)
    let steps = runs.iter().map(|run| run.how.levels(&run.sigmas).len() * run.scenes.len()).sum();
    let mut later = laid_out(if refiner.is_some() { &runs[..1] } else { &runs });
    let mut transformer: Option<Transformer> = None;
    let mut made: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut upsampler: Option<(Upsampler, [u32; 3])> = None;
    let last_stage = runs.len() - 1;
    for (s, run) in runs.into_iter().enumerate() {
        let like = layout(&run);
        if s > 0 && refiner.is_some() {
            transformer = None;
            later = laid_out(std::slice::from_ref(&run));
        }
        // The makers' two generators: the first stage's, then the second's.
        let mut noise = Gaussian::new(request.seed.wrapping_add(10_000 * (s as u64 + 1)));
        // (All of them before the transformer is laid out for this stage.)
        for (chunk, (video, _)) in cut.iter().zip(&mut made) {
            let shape = request.shape(chunk.frames, true);
            if upsampler.as_ref().is_none_or(|u| u.1 != shape) {
                drop(upsampler.take());
                let [frames, rows, cols] = shape;
                upsampler = Some((Upsampler::load(gpu, &files[2], &files[3], UpsamplerPlan { frames, rows, cols, time: false })?, shape));
            }
            *video = upsampler.as_ref().context("the upsampler")?.0.upsample(video)?.0;
        }
        upsampler = None;
        let count = run.scenes.len();
        let mut carried: Option<(Vec<u8>, Vec<u8>)> = None;
        for (i, (mut scene, chunk)) in run.scenes.into_iter().zip(&cut).enumerate() {
            if let Some((video, sound)) = &carried {
                scene.video.replace(0, video, 1.0)?;
                if !scene.sound.frozen {
                    scene.sound.replace(0, sound, 1.0)?;
                }
            }
            // (The first stage's sound, for a second that keeps it.)
            if let Some((_, sound)) = made.get(i).filter(|_| scene.sound.frozen && request.heard.is_none()) {
                scene.sound.freeze(sound)?;
            }
            match &mut transformer {
                Some(transformer) => transformer.restage(scene, like)?,
                None => {
                    let file = refiner.filter(|_| s > 0).unwrap_or(&files[1]);
                    let context = both.as_ref().filter(|_| like.guided).unwrap_or(&context);
                    transformer = Some(watch.loading(|watch| {
                        let loaded = Transformer::load_staged(gpu, file, scene, like, &later, context, threads)?;
                        if let Some(guide) = request.guide.as_ref().filter(|_| run.guided) {
                            loaded.lora(&guide.lora)?;
                        }
                        loaded.told(start.elapsed(), watch);
                        Ok(loaded)
                    })?);
                }
            }
            if s == 0 && i == 0 {
                watch.begin(progress::Stage::Sample, steps)?;
            }
            let transformer = transformer.as_ref().context("the transformer")?;
            if count > 1 {
                let (from, to) = (chunk.start + chunk.before, chunk.start + chunk.frames - 1);
                watch.say(format!("stage {}, chunk {} of {count}: frames {from} to {to}", s + 1, i + 1));
            }
            let from = made.get(i).map(|(v, a)| [Some(v.as_slice()), Some(a.as_slice())]).unwrap_or([None, None]);
            let (video, audio) = noised(&transformer.scene, from, run.sigmas[0], &mut noise);
            // (On unified memory, the first upsampler is made while the last pass before it runs.)
            let shape = request.shape(cut[0].frames, true);
            let next = s < last_stage && i + 1 == count;
            let ((mut video, audio), up) = prepare_during(
                || sampled(transformer, &run.how, &run.sigmas, video, audio, &mut noise, watch),
                || {
                    let [frames, rows, cols] = shape;
                    next.then(|| Upsampler::load(gpu, &files[2], &files[3], UpsamplerPlan { frames, rows, cols, time: false })).transpose()
                },
            )?;
            upsampler = up.map(|u| (u, shape));
            video.truncate(transformer.scene.video.own() * TOKEN);
            if chunk.after > 0 {
                let tail = |latent: &[u8], tokens: u32| latent[latent.len() - tokens as usize * TOKEN..].to_vec();
                let [_, rows, cols] = transformer.scene.video.grid;
                let sound = sound_frames(chunk.after, request.fps).max(1);
                carried = Some((tail(&video, latent_frames(chunk.after) * rows * cols), tail(&audio, sound)));
            }
            match made.get_mut(i) {
                // (The makers keep the dev model's first sound, though its second stage may hear one of its own.)
                Some(was) if request.dev.is_some() => was.0 = video,
                Some(was) => *was = (video, audio),
                None => made.push((video, audio)),
            }
        }
    }
    drop(transformer);
    watch.say(format!("sampled in {:.1} s", start.elapsed().as_secs_f64()));

    let start = Instant::now();
    let (clip, tiles) = decoded(gpu, files, request, &cut, &made, threads, watch, emit)?;
    watch.say(format!("decoded in {:.1} s{}", start.elapsed().as_secs_f64(), if tiles > 1 { format!(" ({tiles} tiles)") } else { String::new() }));
    Ok(clip)
}

/// Decoded values, -1 to 1, as the codes they are, 0 to 1 (`from_vae_range`).
fn unit(values: &[f32]) -> Vec<f32> {
    values.iter().map(|v| ((v + 1.0) / 2.0).clamp(0.0, 1.0)).collect()
}

/// The clip of the chunks' latents (each its video's and its sound's), and how many tiles a chunk was decoded in.
/// What was given and is not made again is the clip's as it came, not decoded.
fn decoded(
    gpu: &Gpu,
    files: &[WeightFile; 5],
    request: &Request,
    cut: &[Chunk],
    made: &[(Vec<u8>, Vec<u8>)],
    threads: usize,
    watch: &mut Watch,
    mut emit: Option<Emit>,
) -> Result<(Clip, usize)> {
    let (frames, fps) = (request.frames, request.fps);
    let given_video = request.retake.as_ref().filter(|r| !r.video).map(|r| &r.source.frames);
    let given_sound = match &request.retake {
        Some(retake) if !retake.sound => retake.source.sound.as_ref(),
        _ => request.heard.as_ref(),
    };
    let speaker_for = |chunk: &Chunk| -> Result<(SoundDecoder, u32)> {
        let tokens = sound_frames(chunk.frames, fps);
        Ok((SoundDecoder::load(gpu, &files[4], crate::ltx_audio::AudioDecoder::new(tokens), threads)?, tokens))
    };
    let cuts = cut.iter().map(|chunk| Grid::new(request.shape(chunk.frames, false), DECODE_TILE, DECODE_OVERLAP)).collect::<Result<Vec<_>>>()?;
    ensure!(emit.is_none() || request.diffusion.is_none(), "the diffusion decoder gives bytes, not floats");
    // (The diffusion decoder has tiles of its own, chosen for the card, and is told as one piece of work a chunk.)
    let count = |tiles: &Grid| if request.diffusion.is_some() { 1 } else { tiles.tiles().len() };
    let mut tiled = cuts.iter().map(count).max().unwrap_or(1);
    let pictured: usize = cuts.iter().filter(|_| given_video.is_none()).map(count).sum();
    watch.begin(progress::Stage::Decode, pictured + if given_sound.is_none() { cut.len() } else { 0 })?;
    let mut speaker: Option<(SoundDecoder, u32)> = None;
    let mut pictures: Vec<Vec<u8>> = Vec::new();
    if given_video.is_none() {
        let mut decoder: Option<Decoder> = None;
        let mut diffusion: Option<(crate::ltx_diffusion_vae::Decoder, [u32; 3])> = None;
        for ((chunk, tiles), (video, _)) in cut.iter().zip(&cuts).zip(made) {
            let shape = tiles.shape;
            let first = speaker.is_none() && given_sound.is_none();
            let decode = || -> Result<Vec<u8>> {
                if let Some(file) = &request.diffusion {
                    if diffusion.as_ref().is_none_or(|d| d.1 != shape) {
                        drop(diffusion.take());
                        diffusion = Some((crate::ltx_diffusion_vae::Decoder::load(gpu, file, shape, &[])?, shape));
                    }
                    let decoder = &diffusion.as_ref().context("the diffusion decoder")?.0;
                    tiled = tiled.max(decoder.tiles().0);
                    let (picture, took) = decoder.decode(video, &[], request.seed)?;
                    watch.done(took)?;
                    return Ok(picture);
                }
                let tile = tiles.tile();
                if decoder.as_ref().is_none_or(|d| [d.model.frames, d.model.rows, d.model.cols] != tile) {
                    drop(decoder.take());
                    let [frames, rows, cols] = tile;
                    decoder = Some(Decoder::load(gpu, &files[3], VideoDecoder { frames, rows, cols })?);
                }
                let decoder = decoder.as_ref().context("the decoder")?;
                if let Some(emit) = &mut emit {
                    decoder.decode_tiled_with(video, tiles, true, watch, &mut |t, values| emit(t, &unit(values)))?;
                    return Ok(Vec::new());
                }
                Ok(decoder.decode_tiled_watched(video, tiles, watch)?.0)
            };
            let (picture, ready) = prepare_during(decode, || first.then(|| speaker_for(chunk)).transpose())?;
            pictures.push(picture);
            speaker = speaker.or(ready);
        }
    }
    let mut sounds: Vec<Stereo> = Vec::new();
    if given_sound.is_none() {
        for (chunk, (_, audio)) in cut.iter().zip(made) {
            if speaker.as_ref().is_none_or(|(_, tokens)| *tokens != sound_frames(chunk.frames, fps)) {
                drop(speaker.take());
                speaker = Some(speaker_for(chunk)?);
            }
            let start = Instant::now();
            sounds.push(speaker.as_ref().context("the sound's decoder")?.0.decode(audio)?.samples);
            watch.done(start.elapsed())?;
        }
    }
    let mut clip = Joined::default();
    if cut.len() == 1 && request.before.is_none() {
        clip.frames = pictures.pop().or_else(|| given_video.cloned()).context("the pictures")?;
        clip.sound = sounds.pop().unwrap_or_default();
    } else {
        if let Some(before) = &request.before {
            clip.frames = before.frames.clone();
            clip.sound = lasting(before.sound.clone().unwrap_or_default(), cut[0].before, fps);
        }
        for (i, (chunk, picture)) in cut.iter().zip(pictures).enumerate() {
            let sound = sounds.get_mut(i).map(std::mem::take).unwrap_or_default();
            clip.add(&picture, request.frame(), &sound, chunk.before as usize, fps)?;
        }
    }
    if let Some(given) = given_sound {
        clip.sound = lasting(given.clone(), frames, fps);
    }
    Ok((Clip { frames: clip.frames, width: request.width, height: request.height, count: frames, fps, sound: clip.sound }, tiled))
}

/// A sound to make from a prompt, without a video.
#[derive(Debug)]
pub struct SoundRequest {
    pub prompt: String,
    pub seconds: f32,
    pub seed: u64,
    /// As a video's (`Request::group`).
    pub group: u32,
}

/// A sound from a prompt (`T2AOneStagePipeline`, on the distilled levels): the audio's half of the transformer alone,
/// one stage of 8 levels from noise, decoded to 48 kHz left and right. `files` are the text encoder's, the
/// transformer's and the audio autoencoder's.
pub fn make_sound(gpu: &Gpu, files: &[WeightFile; 3], request: &SoundRequest, threads: usize, watch: &mut Watch) -> Result<Stereo> {
    ensure!((0.2..=60.0).contains(&request.seconds), "a sound of 0.2 to 60 seconds, not {}", request.seconds);
    let context = read_prompt(gpu, &files[..2], &request.prompt, threads, watch)?;
    let start = Instant::now();
    let tokens = (request.seconds as f64 * 25.0).round_ties_even() as u32;
    let like = Layout::of(STAGE1.len() as u32 - 1, request.group);
    let transformer = watch.loading(|watch| {
        let loaded = Transformer::load(gpu, &files[1], Scene::sound(Tokens::sound(tokens)), like, &context, threads)?;
        loaded.told(start.elapsed(), watch);
        Ok(loaded)
    })?;
    watch.begin(progress::Stage::Sample, STAGE1.len() - 1)?;
    let mut noise = Gaussian::new(request.seed.wrapping_add(10_000));
    let (video, audio) = noised(&transformer.scene, [None, None], STAGE1[0], &mut noise);
    let (_, audio) = stage(&transformer, &STAGE1, video, audio, &mut noise, watch)?;
    drop(transformer);
    watch.say(format!("sampled in {:.1} s", start.elapsed().as_secs_f64()));
    let start = Instant::now();
    watch.begin(progress::Stage::Decode, 1)?;
    let sound = SoundDecoder::load(gpu, &files[2], crate::ltx_audio::AudioDecoder::new(tokens), threads)?.decode(&audio)?;
    watch.say(format!("decoded in {:.1} s", start.elapsed().as_secs_f64()));
    watch.done(start.elapsed())?;
    Ok(sound.samples)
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
    watch: &mut Watch,
    emit: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    request.check()?;
    let context = Context::open(&request.embedding)?;
    let shape = [(request.frames - 1) / 8 + 1, request.height / 32, request.width / 32];

    let start = Instant::now();
    watch.begin(progress::Stage::EncodeGuide, 1)?;
    let guide = {
        // (Whole where it fits the decoder's tiles, else in them.)
        let tiles = Grid::new(shape, DECODE_TILE, DECODE_OVERLAP)?;
        let [f, r, c] = tiles.tile();
        let encoder = Encoder::load(gpu, &files[1], VideoEncoder { frames: f, rows: r, cols: c })?;
        encoder.encode_tiled_working(&request.source, &tiles, request.space)?.0
    };
    watch.say(format!("the source in ACEScct, encoded in {:.1} s", start.elapsed().as_secs_f64()));
    watch.done(start.elapsed())?;

    let start = Instant::now();
    let lora = LoraWeights::open(&request.lora, 1.0)?;
    ensure!((lora.smaller, lora.slower) == (1, 1), "an HDR IC-LoRA's guide is the video itself");
    let tiles = request.tiling.second(shape)?;
    let [frames, rows, cols] = tiles.tile();
    let n = tiles.tiles().len();
    if n > 1 {
        watch.say(format!("{n} tiles of {} frames, {} x {} pixels", 8 * (frames - 1) + 1, 32 * cols, 32 * rows));
    }
    // (`_conditioning_fps`: the transformer's clock at most 30 a second.)
    let clock = if request.fps > 30.0 { 30.0 } else { request.fps };
    let mut video = Tokens::video(shape, clock);
    video.reference(&guide, shape, 1.0, (1, 1), clock)?;
    let own = video.own() * TOKEN;
    let layout = Layout { lora: lora.lora, ..Layout::of(STAGE1.len() as u32 - 1, request.group) };
    let transformer = watch.loading(|_| {
        let loaded = Transformer::load(gpu, &files[0], Scene::new(video, Tokens::sound(0), tiles)?, layout, &context, threads)?;
        loaded.lora(&lora)?;
        Ok(loaded)
    })?;
    watch.say(format!("the transformer ready in {:.1} s ({:.1} GB on the card)", start.elapsed().as_secs_f64(), transformer.weights as f64 / 1e9));

    let start = Instant::now();
    watch.begin(progress::Stage::Sample, STAGE1.len() - 1)?;
    let mut noise = Gaussian::new(request.seed.wrapping_add(10_000));
    let (video, audio) = noised(&transformer.scene, [None, None], STAGE1[0], &mut noise);
    let (mut video, _) = stage(&transformer, &STAGE1, video, audio, &mut noise, watch)?;
    video.truncate(own);
    drop(transformer);
    watch.say(format!("sampled in {:.1} s", start.elapsed().as_secs_f64()));

    let start = Instant::now();
    let tiles = Grid::new(shape, DECODE_TILE, DECODE_OVERLAP)?;
    let [f, r, c] = tiles.tile();
    let decoder = Decoder::load(gpu, &files[1], VideoDecoder { frames: f, rows: r, cols: c })?;
    watch.begin(progress::Stage::Decode, tiles.tiles().len())?;
    decoder.decode_tiled_with(&video, &tiles, true, watch, &mut |t, values: &[f32]| emit(t, &unit(values)))?;
    watch.say(format!("decoded in {:.1} s", start.elapsed().as_secs_f64()));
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

    #[test]
    fn the_dev_model_s_levels_and_guidance_are_the_makers() {
        // (`LTX2Scheduler` of 30 steps, and of 15 for a video of 7 x 16 x 24 tokens.)
        let (long, fine) = (dev_schedule(30, 4096), dev_schedule(15, 2688));
        let near = |have: &[f32], want: &[f32]| have.len() == want.len() && have.iter().zip(want).all(|(a, b)| (a - b).abs() < 3e-6);
        assert!(long.len() == 31 && near(&long[..4], &[1.0, 0.994957, 0.989603, 0.9839084]) && near(&long[27..], &[0.3875408, 0.2661204, 0.1, 0.0]));
        let want = [1.0, 0.9819809, 0.9618499, 0.9392124, 0.913569, 0.8842788, 0.8505042, 0.8111297, 0.7646371, 0.7089041, 0.640872, 0.5559647];
        assert!(near(&fine[..12], &want) && near(&fine[12..], &[0.4470146, 0.3021248, 0.1, 0.0]));
        // (`MultiModalGuider.calculate` over three tokens, the last given.)
        let wave = |a: f64, b: f64| rounded(&(0..3 * 128).map(|i| (a * i as f64 + b).sin() as f32).collect::<Vec<_>>());
        let passes = Guidance::passes(&[Guidance::VIDEO; 2]);
        let guided = Guidance::VIDEO.apply(&passes, &[wave(1.0, 0.0), wave(1.0, 0.2), wave(1.1, 0.0), wave(0.9, 0.0)], &[1.0, 0.5, 0.0]);
        let guided: Vec<f32> = floats(&guided).collect();
        assert!(near(&guided[..4], &[-0.1796875, 0.3222656, 0.4921875, 0.121582]) && near(&guided[128..130], &[0.4179688, -0.0742188]));
        assert_eq!(Guidance::passes(&[Guidance::VIDEO_FINE, Guidance::SOUND_FINE]), [Pass::Prompt, Pass::Negative, Pass::Apart]);
    }

    /// The makers' loops over a denoiser of one line, on two small streams: their latents, each token's first three
    /// numbers.
    #[test]
    fn the_dev_model_s_loops_are_the_makers() -> Result<()> {
        struct Waves(f64);
        impl Noise for Waves {
            fn draw(&mut self, _: usize) -> Vec<u8> {
                unreachable!("these loops draw in doubles, or nothing")
            }
            fn fine(&mut self, numbers: usize) -> Vec<f64> {
                self.0 += 1.0;
                (0..numbers).map(|i| (1.7 * i as f64 + self.0).cos()).collect()
            }
        }
        let wave = |tokens: usize, by: fn(f64) -> f64, a: f64| rounded(&(0..tokens * 128).map(|i| by(a * i as f64) as f32).collect::<Vec<_>>());
        let (mut video, mut sound) = (Tokens::sound(3), Tokens::sound(2));
        (video.clean, video.mask) = (wave(3, f64::cos, 0.3), vec![1.0, 0.5, 0.0]);
        sound.clean = wave(2, f64::cos, 0.7);
        let sigmas = [1.0, 0.9, 0.7, 0.4, 0.0];
        let run = |way: Way| {
            let levels = Sampling { way, guidance: None, cache: None }.levels(&sigmas);
            let half = |x: &[u8], level: usize| rounded(&floats(x).map(|v| v * (1.0 - levels[level]) * 0.5 + 0.25).collect::<Vec<_>>());
            let passes = |level: usize, v: &[u8], a: &[u8], _: &mut Watch| Ok((half(v, level), half(a, level), std::time::Duration::ZERO));
            let from = [wave(3, f64::sin, 0.3), wave(2, f64::sin, 0.7)];
            let (v, a) = walked(way, &levels, [&video, &sound], from, &passes, &mut Waves(0.0), "", &mut Watch::none())?;
            let firsts = |x: &[u8]| floats(x).collect::<Vec<_>>().chunks(128).flat_map(|t| t[..3].to_vec()).collect::<Vec<f32>>();
            anyhow::Ok([firsts(&v), firsts(&a)])
        };
        let near = |have: &[f32], want: &[f32]| have.len() == want.len() && have.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.004);
        let [v, a] = run(Way::Second)?;
        assert!(near(&v, &[0.4863281, 0.4804688, 0.4707031, 0.6953125, 0.53125, 0.3339844, 0.1679688, -0.1308594, -0.4179688]), "{v:?}");
        assert!(near(&a, &[0.484375, 0.4726562, 0.4804688, 0.4863281, 0.4941406, 0.4746094]), "{a:?}");
        let [v, a] = run(Way::Euler)?;
        assert!(near(&v, &[0.296875, 0.3359375, 0.3730469, 0.59375, 0.484375, 0.34375, 0.1679688, -0.1308594, -0.4179688]), "{v:?}");
        assert!(near(&a, &[0.296875, 0.3847656, 0.4296875, 0.4316406, 0.3945312, 0.3105469]), "{a:?}");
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
            guide: None,
            images: Vec::new(),
            one_stage: false,
            chunk: 0,
            carry: 25,
            before: None,
            retake: None,
            heard: None,
            dev: None,
            diffusion: None,
            sparse: None,
        }
    }

    #[test]
    fn what_is_given_must_fit_the_clip() {
        let frames = |n: usize| Taken { frames: vec![0; 128 * 128 * 3 * n], sound: None };
        let base = || request(128, 128, 49);
        let checks = |r: Request| r.check().is_ok();
        assert!(checks(Request { before: Some(frames(25)), ..base() }));
        assert!(!checks(Request { before: Some(frames(24)), ..base() }) && !checks(Request { before: Some(frames(49)), ..base() }));
        let retake = |n, span| Some(Retake { source: frames(n), span, video: true, sound: true });
        assert!(checks(Request { retake: retake(49, [0.5, 1.0]), one_stage: true, ..base() }));
        assert!(!checks(Request { retake: retake(49, [0.5, 1.0]), ..base() }), "two stages");
        assert!(!checks(Request { retake: retake(41, [0.5, 1.0]), one_stage: true, ..base() }), "another length");
        assert!(!checks(Request { retake: retake(49, [3.0, 4.0]), one_stage: true, ..base() }), "after the clip");
        assert!(checks(Request { chunk: 97, ..request(128, 128, 241) }));
        assert!(!checks(Request { chunk: 97, tiling: Tiling::new(0, 0, 49), ..request(128, 128, 241) }), "chunks and windows");
        // One stage alone may have sides that are not multiples of 64.
        assert!(checks(Request { one_stage: true, ..request(160, 128, 49) }) && !checks(request(160, 128, 49)));
    }

    #[test]
    fn half_the_size_is_the_mean_of_each_four_pixels() {
        let row = |v: [u8; 4]| v.into_iter().flat_map(|v| [v; 3]).collect::<Vec<u8>>();
        assert_eq!(halved(&[row([0, 4, 10, 10]), row([8, 0, 10, 14])].concat(), 4, 2), [3, 3, 3, 11, 11, 11]);
        let sound = lasting([vec![1.0; 10], vec![1.0; 10]], 1, 24.0);
        assert_eq!((sound[0].len(), sound[1][9], sound[1][10]), (2000, 1.0, 0.0));
        assert_eq!(part(&vec![1; 3 * TOKEN], 2, 2).iter().map(|b| *b as usize).sum::<usize>(), TOKEN);
    }

    #[test]
    fn a_request_s_sizes_are_the_makers() {
        // The reference's run: 49 frames at 24 a second, 51 audio tokens; 121 frames, 126.
        assert_eq!((request(768, 512, 49).audio_tokens(), request(768, 512, 121).audio_tokens()), (51, 126));
        assert_eq!((request(768, 512, 49).shape(49, true), request(768, 512, 49).shape(49, false)), ([7, 8, 12], [7, 16, 24]));
        assert!(request(768, 512, 49).check().is_ok() && request(1024, 576, 121).check().is_ok());
        for wrong in [request(760, 512, 49), request(768, 512, 48), request(64, 512, 49)] {
            assert!(wrong.check().is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn a_picture_is_scaled_to_cover_and_cropped_and_takes_only_a_latent_frame_s_place() {
        let still = |frame: i32, place: bool| Still { rgb: vec![0; 4 * 2 * 3], width: 4, height: 2, frame, place, strength: 1.0 };
        let fits =
            [(0, true, true), (41, true, true), (49, true, false), (40, true, false), (-24, false, true), (-1, true, false), (60, false, true)];
        for (frame, place, fits) in fits {
            assert_eq!(still(frame, place).check(49).is_ok(), fits, "{frame} {place}");
        }
        assert_eq!((Still::latent_frame(0), Still::latent_frame(41)), (Some(0), Some(6)));
        // 4 x 2 to 2 x 2: the middle two columns as they are. To 8 x 4: `interpolate`'s bilinear, twice the size.
        let ramp = Still { rgb: (0..8).flat_map(|i| [(i % 4) * 10u8, 0, 255]).collect(), ..still(0, true) };
        let red = |v: Vec<f32>| -> Vec<f32> { v.chunks(3).map(|p| (p[0] * 255.0 * 100.0).round() / 100.0).collect() };
        assert_eq!(red(ramp.fitted(2, 2)), [10.0, 20.0, 10.0, 20.0]);
        assert_eq!(red(ramp.fitted(8, 4))[..8], [0.0, 2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 30.0]);
        // Twice the size or more is halved first.
        assert_eq!(red(ramp.fitted(2, 1)), [5.0, 25.0]);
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
