//! FLUX.2 Klein 4B from a prompt to a picture: the text encoder, the sampling, the decoder. Each is a model put on
//! the card, run as many times as wanted and freed when dropped. The encoder can load in parts per prompt. The most held at once
//! is the transformer; kept, a picture more costs no loading.
//!
//! The examples that compare the engine with the reference implementations run these same models.

use crate::flux2::{Klein, Products, SingleBlock, TimeIn, to_bf16};
use crate::flux2_vae;
use crate::load;
use crate::qwen3::{Qwen3, Size};
use crate::sampler::{self, Kept, Move};
use crate::step_cache::StepCache;
use anyhow::{Result, ensure};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_text::Tokenizer;
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::WeightFile;
use std::time::{Duration, Instant};

/// Tokens a prompt is padded to.
pub const TEXT: u32 = 512;

/// What getting a model ready took: all of it, and in it the kernels' compiling and the weights' loading.
#[derive(Clone, Copy, Debug, Default)]
pub struct Loading {
    pub ready: Duration,
    pub compiling: Duration,
    pub weights: Duration,
}

/// A plan on the card, freed when dropped.
pub(crate) struct Held<'a> {
    pub(crate) gpu: &'a Gpu,
    loaded: Option<Loaded>,
}

impl<'a> Held<'a> {
    pub(crate) fn new(gpu: &'a Gpu, plan: Plan) -> Result<Self> {
        Ok(Held { gpu, loaded: Some(gpu.load(plan)?) })
    }

    /// The same, the weights of the blocks named by `marker` that the card cannot hold with the rest kept in the
    /// machine's memory and copied onto the card as their calls come (`stream::choose`, `Gpu::load_streamed`).
    pub(crate) fn streamed(gpu: &'a Gpu, plan: Plan, marker: &str) -> Result<Self> {
        Self::streamed_for(gpu, plan, marker, &[])
    }

    /// The same, for `later` plans of the model too (`Held::replan` keeps the blocks streamed): the blocks chosen so
    /// that the largest fits.
    pub(crate) fn streamed_for(gpu: &'a Gpu, plan: Plan, marker: &str, later: &[Plan]) -> Result<Self> {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return Self::new(gpu, plan);
        }
        let (now, most) = (crate::parts::bytes(&plan), later.iter().map(crate::parts::bytes).max().unwrap_or(0));
        let budget = crate::parts::budget(gpu).saturating_sub(most.saturating_sub(now));
        let blocks = crate::stream::choose(&plan, marker, budget)?;
        Ok(Held { gpu, loaded: Some(gpu.load_streamed(plan, blocks)?) })
    }

    /// Another plan of the same model in place of this one, keeping the buffers `keep` says to (of the same name,
    /// size and kind in both) with what they hold (`Gpu::replan`).
    pub(crate) fn replan(&mut self, plan: Plan, keep: impl Fn(&diffuse_spirv::plan::Space) -> bool) -> Result<()> {
        let old = self.loaded.take().expect("a plan is held until it is dropped");
        self.loaded = Some(self.gpu.replan(old, plan, keep)?);
        Ok(())
    }
}

impl std::ops::Deref for Held<'_> {
    type Target = Loaded;
    fn deref(&self) -> &Loaded {
        self.loaded.as_ref().expect("a plan is held until it is dropped")
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        if let Some(loaded) = self.loaded.take() {
            self.gpu.unload(loaded);
        }
    }
}

/// The text encoder on the card: the layers of Qwen3-4B whose states a model reads (Klein's 27, Z-Image's 35).
pub struct TextEncoder<'a> {
    encoder: crate::parts::Encoder<'a>,
    tokenizer: Tokenizer,
    tokens: u32,
    states: &'static [u32],
    pub loading: Loading,
}

impl<'a> TextEncoder<'a> {
    /// Klein's text encoder.
    pub fn load(gpu: &'a Gpu, file: &'a WeightFile, threads: usize) -> Result<Self> {
        Self::load_for(gpu, file, threads, Qwen3::KLEIN)
    }

    /// The encoder for the states a model reads (`Qwen3::KLEIN`, `Qwen3::Z_IMAGE`).
    pub fn load_for(gpu: &'a Gpu, file: &'a WeightFile, threads: usize, states: &'static [u32]) -> Result<Self> {
        Self::load_sized(gpu, file, threads, states, None)
    }

    /// Z-Image reads only valid tokens. On Metal, size the causal encoder for this
    /// prompt and the empty guidance prompt. Klein needs all 512 output rows.
    pub fn load_z_image(gpu: &'a Gpu, file: &'a WeightFile, threads: usize, prompt: &str) -> Result<Self> {
        Self::load_sized(gpu, file, threads, Qwen3::Z_IMAGE, Some(prompt))
    }

    fn load_sized(gpu: &'a Gpu, file: &'a WeightFile, threads: usize, states: &'static [u32], prompt: Option<&str>) -> Result<Self> {
        let start = Instant::now();
        let tokenizer = Tokenizer::qwen3()?;
        let tokens = match prompt {
            Some(text) if cfg!(all(target_os = "macos", target_arch = "aarch64")) => {
                let count = tokenizer.encode_z_image(text).len().max(tokenizer.encode_z_image("").len());
                (count.min(TEXT as usize) as u32).next_multiple_of(128)
            }
            _ => TEXT,
        };
        let mut bound = 0f32;
        let layout = Qwen3 { tokens, bounded: false, states, size: Size::QWEN3_4B };
        for (queries, keys) in layout.attention_scales() {
            let block = SingleBlock::klein(128, false);
            bound = bound.max(block.score_bound(&Qwen3::numbers(file.bytes(&queries)?), &Qwen3::numbers(file.bytes(&keys)?)));
        }
        let plan = Qwen3 { bounded: bound < SingleBlock::BOUNDED_UNDER, ..layout }.plan();
        let turns = Qwen3::turns(tokens).into_iter().flat_map(f32::to_le_bytes).collect();
        let (encoder, mut loading) = crate::parts::Encoder::load(gpu, file, plan, threads, ("turns", turns), None)?;
        loading.ready = start.elapsed();
        Ok(TextEncoder { encoder, tokenizer, tokens, states, loading })
    }

    /// The number of parts loaded for each prompt, one for a resident encoder.
    pub fn parts(&self) -> usize {
        self.encoder.parts()
    }

    fn encode<const N: usize>(&self, ids: &[u32], count: u32, outputs: [&str; N]) -> Result<[Vec<u8>; N]> {
        let embeddings = Qwen3::embeddings(ids, self.encoder.file.bytes("model.embed_tokens.weight")?);
        self.encoder.run(&[("embeddings", &embeddings), ("prompt", &count.to_le_bytes())], outputs)
    }

    /// The states Z-Image reads of a prompt: its own tokens (the prompt in Z-Image's template, at most `TEXT`),
    /// each the state after layer 35, 2560 numbers in bf16. Of an encoder loaded for `Qwen3::Z_IMAGE`.
    pub fn z_image(&self, prompt: &str) -> Result<Vec<u8>> {
        ensure!(self.states == Qwen3::Z_IMAGE, "the encoder is not laid out for Z-Image's states");
        let ids = self.tokenizer.encode_z_image(prompt);
        ensure!(ids.len().min(TEXT as usize) <= self.tokens as usize, "the encoder was sized for a shorter prompt");
        let (ids, mask) = self.tokenizer.pad_to(ids, self.tokens as usize);
        let count = mask.iter().sum::<u32>();
        let [mut states] = self.encode(&ids, count, [&format!("states.{}", Qwen3::Z_IMAGE[0])])?;
        states.truncate(count as usize * Qwen3::WIDTH as usize * 2);
        Ok(states)
    }

    /// The states Klein reads of each prompt, one prompt after the other: `TEXT` tokens of 7680 numbers in bf16
    /// each.
    pub fn states(&self, prompts: &[&str]) -> Result<Vec<u8>> {
        ensure!(self.states == Qwen3::KLEIN, "the encoder is not laid out for Klein's states");
        let mut all = Vec::new();
        let outputs = Qwen3::STATES.map(|n| format!("states.{n}"));
        for prompt in prompts {
            let (ids, mask) = self.tokenizer.encode_klein(prompt, TEXT as usize);
            let [a, b, c] = self.encode(&ids, mask.iter().sum(), outputs.each_ref().map(String::as_str))?;
            all.extend(Qwen3::context([&a, &b, &c]));
        }
        Ok(all)
    }
}

/// A sampling's result and what it took.
#[derive(Clone, Debug)]
pub struct Sampled {
    /// The final latents: `rows * cols` tokens of 128 floats.
    pub latents: Vec<f32>,
    /// The steps: all of it, and the part the kernels ran.
    pub took: Duration,
    pub on_card: Duration,
    /// The operations of the steps' products, for a rate.
    pub flops: f64,
    /// Bytes of the card's memory the process held, by the driver's count, after each step (empty where the
    /// driver does not say): what the driver takes for itself to run the kernels shows here and nowhere else.
    pub held: Vec<u64>,
    /// What each step's submission took on the card, in order: a long one among short ones is a stall.
    pub steps: Vec<Duration>,
}

impl Sampled {
    /// The steps' times in words: the usual one, and each step that took half as long again or more ("169 ms a
    /// step; step 12: 1840 ms").
    pub fn slow_steps(&self) -> String {
        let ms = |d: &Duration| d.as_secs_f64() * 1e3;
        let mut sorted: Vec<f64> = self.steps.iter().map(ms).collect();
        sorted.sort_by(f64::total_cmp);
        let usual = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
        let slow: Vec<String> =
            self.steps.iter().enumerate().filter(|(_, d)| ms(d) >= usual * 1.5).map(|(i, d)| format!("step {}: {:.0} ms", i + 1, ms(d))).collect();
        if slow.is_empty() { format!("{usual:.0} ms a step, none slow") } else { format!("{usual:.0} ms a step; {}", slow.join(", ")) }
    }

    /// The card's memory the process held by the driver's count, after each step where the count changed
    /// ("7996 MB after step 1, 9100 MB after step 3"), or `None` where the driver does not say. What the driver
    /// takes for itself to run the kernels is in this count and in no buffer of the engine's.
    pub fn held_changes(&self) -> Option<String> {
        let changed = |step: usize| step == 0 || self.held[step - 1] != self.held[step];
        let said: Vec<String> =
            (0..self.held.len()).filter(|s| changed(*s)).map(|s| format!("{} MB after step {}", self.held[s] >> 20, s + 1)).collect();
        (!said.is_empty()).then(|| said.join(", "))
    }
}

/// The transformer on the card, laid out for pictures of one size sampled in so many steps: guided (the base
/// model: each step two passes, the empty prompt's and the prompt's) or not (the model distilled to sample in
/// four steps: one pass).
pub struct Transformer<'a> {
    held: Held<'a>,
    time_in: TimeIn,
    rows: u32,
    cols: u32,
    /// Tokens of the reference pictures, after the image's.
    refs: u32,
    steps: u32,
    passes: u32,
    step_flops: f64,
    pub loading: Loading,
    /// Bytes on the card: the weights, and what a step writes.
    pub weights: u64,
    pub written: u64,
}

impl<'a> Transformer<'a> {
    /// With 8-bit `products` the blocks' large products are in 8-bit floats (`Klein::f8`, `Klein::eight`), their
    /// weights packed on the card as they load.
    #[allow(clippy::too_many_arguments)]
    pub fn load(gpu: &'a Gpu, file: &WeightFile, rows: u32, cols: u32, steps: u32, guided: bool, products: Products, threads: usize) -> Result<Self> {
        Self::with_references(gpu, file, rows, cols, &[], steps, guided, products, threads)
    }

    /// The same for an image made from reference pictures: the rows and columns of each one's tokens, given to the card by
    /// `references` before a sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn with_references(
        gpu: &'a Gpu,
        file: &WeightFile,
        rows: u32,
        cols: u32,
        references: &[(u32, u32)],
        steps: u32,
        guided: bool,
        products: Products,
        threads: usize,
    ) -> Result<Self> {
        let (f8, eight, int8_scores) = (products.f8(), products.eight(), products.int8_scores());
        ensure!(steps >= 1, "a sampling is at least one step");
        let (start, img, passes) = (Instant::now(), rows * cols, if guided { 2 } else { 1 });
        let mut bound = 0f32;
        for (queries, keys) in Klein::attention_scales() {
            let all = |names: &[String]| -> Result<Vec<f32>> {
                Ok(names.iter().map(|n| file.bytes(n).map(Qwen3::numbers)).collect::<Result<Vec<_>>>()?.concat())
            };
            bound = bound.max(SingleBlock::klein(128, false).score_bound(&all(&queries)?, &all(&keys)?));
        }
        let refs = references.iter().map(|(rows, cols)| rows * cols).sum();
        let bounded = bound < SingleBlock::BOUNDED_UNDER;
        let plan = Klein { txt: TEXT, img, refs, batch: passes, bounded, sampling: Some(steps), f8, eight, int8_scores }.plan();
        let (step_flops, written) = (plan.flops(), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output));
        let weights = plan.bytes(Kind::Weight) + if f8 { plan.bytes(Kind::Input) } else { 0 };
        let held = Held::new(gpu, plan)?;
        let mut filled = load::weights(gpu, &held, file, threads)?;
        if f8 {
            let begun = Instant::now();
            load::packed_f8(gpu, &held, std::slice::from_ref(file), eight, threads)?;
            filled.took += begun.elapsed();
        }
        let time_in = TimeIn::new(file.bytes("time_in.in_layer.weight")?, file.bytes("time_in.out_layer.weight")?);
        let places = [Klein::places(TEXT, rows, cols), Klein::reference_places(references)].concat();
        let turns: Vec<u8> = Klein::turns(&places).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&held, "turns", &turns)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        Ok(Transformer { held, time_in, rows, cols, refs, steps, passes, step_flops, loading, weights, written })
    }

    /// The reference pictures' tokens on the card (`inputs::Encoder::klein`, one picture's after another), for every
    /// sampling from then on.
    pub fn references(&self, tokens: &[f32]) -> Result<()> {
        ensure!(tokens.len() == (self.refs * Klein::LATENT) as usize, "the references are not {} tokens of {}", self.refs, Klein::LATENT);
        let bytes: Vec<u8> = tokens.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect();
        self.held.gpu.upload(self.held.buffer("latents")?, (self.rows * self.cols * Klein::LATENT) as u64 * 2, &bytes)
    }

    /// The label and kernel of a step's dispatch by its place in the step, for saying which one was slow.
    pub fn call(&self, at: usize) -> String {
        let calls = &self.held.plan.calls;
        let call = &calls[at % calls.len()];
        format!("{} (dispatch {} of {}, kernel {}, groups {:?})", call.label, at % calls.len(), calls.len(), call.kernel, call.groups)
    }

    /// A sampling from `noise` (`rows * cols` tokens of 128 floats) along `schedule` (`Klein::schedule`, of the
    /// steps the transformer was laid out for). Guided, `context` is the empty prompt's states then the prompt's
    /// (`TextEncoder::states`) and `guidance` how far past the prompt's prediction a step goes; not guided, the
    /// prompt's states alone and no guidance. Everything a step reads is on the card before the first step, and
    /// the latents are read once at the end.
    pub fn sample(&self, context: &[u8], noise: &[f32], schedule: &[f64], guidance: Option<f32>) -> Result<Sampled> {
        let (gpu, loaded, steps, start) = (self.held.gpu, &*self.held, self.steps, Instant::now());
        ensure!(
            schedule.len() == steps as usize + 1,
            "the transformer is laid out for {steps} steps, the schedule is of {}",
            schedule.len().max(1) - 1
        );
        self.given(context, noise, &schedule[..steps as usize], guidance)?;
        gpu.fill(loaded, "steps", &Klein::steps(schedule, guidance.unwrap_or(0.0)))?;
        gpu.fill(loaded, "state", &noise.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        // (The image's rows alone: the references' after them stay as they were given.)
        gpu.upload(loaded.buffer("latents")?, 0, &noise.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        let (mut each, mut held) = (Vec::new(), Vec::new());
        for step in 0..steps as u64 {
            let shifts = [("vec", step * Klein::VEC_STEP), ("steps", step * Klein::STEP_ROW)];
            each.push(gpu.run_plan_shifted(loaded, 0..loaded.plan.calls.len(), 1, &shifts)?);
            held.extend(gpu.on_card());
        }
        let running = each.iter().sum();
        let latents = gpu.read(loaded, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        Ok(Sampled { latents, took: start.elapsed(), on_card: running, flops: self.step_flops * steps as f64, held, steps: each })
    }

    /// What every pass of a sampling reads, put on the card: the prompts' states and each noise level's vector.
    fn given(&self, context: &[u8], noise: &[f32], levels: &[f64], guidance: Option<f32>) -> Result<()> {
        let (gpu, loaded, passes) = (self.held.gpu, &*self.held, self.passes);
        ensure!(guidance.is_some() == (passes == 2), "a guidance is given to a guided sampling, and only to one");
        let numbers = (self.rows * self.cols * Klein::LATENT) as usize;
        ensure!(noise.len() == numbers, "the noise is not {} x {} tokens of {}", self.rows, self.cols, Klein::LATENT);
        ensure!(context.len() == (passes * TEXT * Klein::CONTEXT * 2) as usize, "the context is not the states of {passes} prompts");
        gpu.fill(loaded, "context", context)?;
        gpu.fill(loaded, "vec", &vectors(levels, self.steps, |t| self.time_in.vec(t)))
    }

    /// The same by any sampler: `moves` (`Sampler::moves` of a schedule), of as many calls as the steps the
    /// transformer was laid out for or fewer. `fresh` draws a call's noise where the sampler asks for one, laid out
    /// as the latents; `kept` is what is kept of a picture, if any; `cache` skips the calls it can.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        context: &[u8],
        noise: &[f32],
        moves: &[Move],
        guidance: Option<f32>,
        kept: Option<&Kept>,
        mut cache: Option<&mut StepCache>,
        fresh: impl FnMut(usize) -> Vec<f32>,
    ) -> Result<Sampled> {
        let (start, levels) = (Instant::now(), moves.iter().map(|m| m.sigma).collect::<Vec<_>>());
        ensure!(!moves.is_empty() && moves.len() <= self.steps as usize, "the transformer is laid out for {} calls, not {}", self.steps, moves.len());
        self.given(context, noise, &levels, guidance)?;
        let mut passes = Passes::new(&self.held, 0, &[("vec", Klein::VEC_STEP)], (1.0, guidance.unwrap_or(0.0)))?;
        let velocity = |call: usize, x: &[f32]| passes.keeping(kept, cache.as_deref_mut(), call, moves[call].sigma, x);
        let latents = sampler::walk(moves, noise.to_vec(), velocity, fresh)?;
        Ok(passes.sampled(latents, start, self.step_flops))
    }
}

/// The vectors of noise levels, one after another, in a buffer laid out for `steps` of them.
pub(crate) fn vectors(levels: &[f64], steps: u32, vec: impl Fn(f32) -> Vec<u8> + Sync) -> Vec<u8> {
    let mut all: Vec<u8> = std::thread::scope(|threads| {
        let started: Vec<_> = levels.iter().map(|t| threads.spawn(|| vec(*t as f32))).collect();
        started.into_iter().flat_map(|t| t.join().expect("a timestep's vector")).collect()
    });
    all.resize(all.len() / levels.len().max(1) * steps as usize, 0);
    all
}

/// A plan whose last call is a step along the prediction, run for the prediction alone: the step is taken from
/// zeros, over the whole of the time, and so holds the velocity (guided, where there are two passes).
pub(crate) struct Passes<'a, 'b> {
    held: &'a Held<'b>,
    /// The first of a step's calls (the ones before are the prompt's).
    from: usize,
    /// What each call reads a part of its own of, and how far apart the parts are.
    parts: &'static [(&'static str, u64)],
    each: Vec<Duration>,
    on_card: Vec<u64>,
}

impl<'a, 'b> Passes<'a, 'b> {
    /// `(along, guidance)`: a row of the plan's `steps`, 1 or -1 as the prediction is the velocity or its opposite.
    pub(crate) fn new(held: &'a Held<'b>, from: usize, parts: &'static [(&'static str, u64)], (along, guidance): (f32, f32)) -> Result<Self> {
        let mut row = vec![0u8; held.plan.buffers.iter().find(|b| b.name == "steps").map_or(0, |b| b.bytes as usize)];
        ensure!(row.len() >= 8, "the plan has no step");
        row[..4].copy_from_slice(&along.to_le_bytes());
        row[4..8].copy_from_slice(&guidance.to_le_bytes());
        held.gpu.fill(held, "steps", &row)?;
        Ok(Passes { held, from, parts, each: Vec::new(), on_card: Vec::new() })
    }

    /// The velocity at the noise level of a call (its place in the parts) of the latents `x`.
    pub(crate) fn velocity(&mut self, call: usize, x: &[f32]) -> Result<Vec<f32>> {
        let (gpu, loaded) = (self.held.gpu, &**self.held);
        let mut bytes = vec![0u8; x.len() * 2];
        bytes.as_chunks_mut::<2>().0.iter_mut().zip(x).for_each(|(b, v)| *b = to_bf16(*v).to_le_bytes());
        gpu.upload(loaded.buffer("latents")?, 0, &bytes)?;
        gpu.fill(loaded, "state", &vec![0u8; x.len() * 4])?;
        let shifts: Vec<_> = self.parts.iter().map(|(name, bytes)| (*name, call as u64 * bytes)).collect();
        self.each.push(gpu.run_plan_shifted(loaded, self.from..loaded.plan.calls.len(), 1, &shifts)?);
        self.on_card.extend(gpu.on_card());
        Ok(gpu.read(loaded, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// The same with what is `kept` of a picture, at the call's noise level, and unless the `cache` skips it.
    pub(crate) fn keeping(&mut self, kept: Option<&Kept>, cache: Option<&mut StepCache>, call: usize, level: f64, x: &[f32]) -> Result<Vec<f32>> {
        let mut model = |x: &[f32]| self.velocity(call, x);
        let model = |x: &[f32]| match cache {
            Some(cache) => cache.velocity(x, model),
            None => model(x),
        };
        match kept {
            Some(kept) => kept.velocity(level, x, model),
            None => model(x),
        }
    }

    pub(crate) fn sampled(self, latents: Vec<f32>, start: Instant, step_flops: f64) -> Sampled {
        let flops = step_flops * self.each.len() as f64;
        Sampled { latents, took: start.elapsed(), on_card: self.each.iter().sum(), flops, held: self.on_card, steps: self.each }
    }
}

/// A decoding's result and what it took.
#[derive(Clone, Debug)]
pub struct Decoded {
    pub width: u32,
    pub height: u32,
    /// Three bytes a pixel: red, green, blue.
    pub rgb: Vec<u8>,
    /// The same numbers before they are cut to a byte: -1 is black, 1 is white.
    pub numbers: Vec<f32>,
    pub took: Duration,
}

/// The decoder on the card, laid out for pictures of one size.
pub struct Decoder<'a> {
    held: Held<'a>,
    layout: flux2_vae::Decoder,
    pub loading: Loading,
    /// Bytes on the card: the weights, and what a decoding writes.
    pub weights: u64,
    pub written: u64,
}

impl<'a> Decoder<'a> {
    pub fn load(gpu: &'a Gpu, file: &WeightFile, rows: u32, cols: u32) -> Result<Self> {
        let (start, layout) = (Instant::now(), flux2_vae::Decoder::flux2_of(file, rows, cols)?);
        let plan = layout.plan();
        let (weights, written) = (plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output));
        let held = Held::new(gpu, plan)?;
        let filled = flux2_vae::weights(gpu, &held, file)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled };
        Ok(Decoder { held, layout, loading, weights, written })
    }

    /// The picture of a sampling's final latents.
    pub fn decode(&self, latents: &[f32]) -> Result<Decoded> {
        let (gpu, loaded, layout, start) = (self.held.gpu, &*self.held, self.layout, Instant::now());
        let numbers = (layout.rows * layout.cols * 4 * flux2_vae::Decoder::LATENT) as usize;
        ensure!(latents.len() == numbers, "the latents are not {} x {} tokens of {}", layout.rows, layout.cols, 4 * flux2_vae::Decoder::LATENT);
        gpu.fill(loaded, "tokens", &latents.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
        let picture = gpu.read(loaded, "picture")?;
        let image = layout.picture();
        Ok(Decoded { width: image.width, height: image.height, rgb: layout.rgb(&picture), numbers: layout.numbers(&picture), took: start.elapsed() })
    }
}

/// `count` numbers drawn from the normal distribution, the same for the same seed on every machine: the noise a
/// sampling starts from. (SplitMix64 for the bits, Box and Muller's pairs for the shape. Not PyTorch's generator:
/// a seed here is not the same picture as that seed there.)
pub fn noise(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    let mut uniform = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        // In (0, 1]: never 0, whose logarithm is not a number.
        (((z ^ (z >> 31)) >> 11) + 1) as f64 / (1u64 << 53) as f64
    };
    let mut numbers = Vec::with_capacity(count + 1);
    while numbers.len() < count {
        let (radius, angle) = ((-2.0 * uniform().ln()).sqrt(), std::f64::consts::TAU * uniform());
        numbers.extend([(radius * angle.cos()) as f32, (radius * angle.sin()) as f32]);
    }
    numbers.truncate(count);
    numbers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sizes_the_command_names_are_laid_out() {
        // 1024 x 768, 768 x 768, 512 x 512: the transformer's plan and its places for each.
        for (rows, cols) in [(48u32, 64u32), (64, 48), (48, 48), (32, 32)] {
            let plan = Klein {
                refs: 0,
                txt: TEXT,
                img: rows * cols,
                batch: 2,
                bounded: true,
                sampling: Some(4),
                f8: false,
                eight: crate::flux2::Eight::Floats,
                int8_scores: false,
            }
            .plan();
            assert_eq!(plan.calls.len(), 323, "{rows} x {cols}");
            let distilled = Klein {
                refs: 0,
                txt: TEXT,
                img: rows * cols,
                batch: 1,
                bounded: true,
                sampling: Some(4),
                f8: false,
                eight: crate::flux2::Eight::Floats,
                int8_scores: false,
            }
            .plan();
            assert!(distilled.bytes(Kind::Scratch) < plan.bytes(Kind::Scratch), "{rows} x {cols}");
            assert_eq!(Klein::places(TEXT, rows, cols).len(), (TEXT + rows * cols) as usize, "{rows} x {cols}");
            assert_eq!(Klein::schedule(4, rows * cols).len(), 5);
        }
    }

    #[test]
    fn noise_is_normal_and_the_same_for_a_seed() {
        let a = noise(7, 200_001);
        assert_eq!((a.len(), &a[..100]), (200_001, &noise(7, 100)[..]));
        assert_ne!(a[..100], noise(8, 100)[..]);
        let n = a.len() as f64;
        let mean = a.iter().map(|v| *v as f64).sum::<f64>() / n;
        let var = a.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n;
        let fourth = a.iter().map(|v| (*v as f64 - mean).powi(4)).sum::<f64>() / n;
        // (A normal's fourth moment is three times its variance squared.)
        assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.01 && (fourth / (var * var) - 3.0).abs() < 0.05, "{mean} {var} {fourth}");
        assert!(a.iter().all(|v| v.is_finite()));
    }
}
