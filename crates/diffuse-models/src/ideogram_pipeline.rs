//! Ideogram 4.6 dev from a prompt to a picture: the text encoder (the text tower of Qwen3-VL-8B, 13 of its
//! states), the sampling (12 steps, no guidance), FLUX.2's decoder on Ideogram's latents. Each is a model put on the
//! card once and freed when dropped: the encoder (14 GB) and the transformer (18.5 GB) are never on the card
//! together, which a card of 24 GB could not hold.

use crate::flux2::{Products, SingleBlock, from_bf16, to_bf16};
use crate::flux2_vae;
use crate::ideogram::{Ideogram, TimeEmbed};
use crate::klein::{Decoded, Held, Loading, Passes, Sampled, vectors};
use crate::load;
use crate::parts::{self, Parted};
use crate::qwen3::{Qwen3, Size};
use crate::sampler::{self, Kept, Move};
use crate::step_cache::StepCache;
use anyhow::{Context, Result, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_text::Tokenizer;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

/// The prompt's ids as the model reads it: one user turn of the chat, the assistant's opened (the reference's
/// `_tokenize` for a prompt without reference pictures; Qwen3-VL's tokenizer is Qwen3's).
pub fn ids(prompt: &str) -> Result<Vec<u32>> {
    let ids = Tokenizer::qwen3()?.encode_z_image(prompt);
    ensure!(ids.len() <= Ideogram::MAX_PROMPT as usize, "the prompt is {} tokens; Ideogram reads at most {}", ids.len(), Ideogram::MAX_PROMPT);
    Ok(ids)
}

/// The sizes the model makes (the reference's `check_sizes`): sides multiples of 16 from 256 to 8192, at most
/// 4096 x 4096 pixels, at most 6 times as long as wide.
pub fn check_size(width: u32, height: u32) -> Result<()> {
    ensure!(width.is_multiple_of(16) && height.is_multiple_of(16), "Ideogram's sides are multiples of 16: {width}x{height} is not");
    let (short, long) = (width.min(height), width.max(height));
    ensure!(
        short >= 256 && long <= 8192 && width as u64 * height as u64 <= 4096 * 4096 && long <= 6 * short,
        "{width}x{height} is outside the sizes Ideogram makes: each side 256 to 8192, at most 4096x4096 pixels, at most 6:1"
    );
    Ok(())
}

/// The text encoder on the card, laid out for prompts of up to so many tokens: whole where the card holds it (13.9 GB),
/// else in parts loaded one after another for each prompt (`parts`). Krea 2's and FLUX 3's too, of another size and other states.
pub struct TextEncoder<'a> {
    gpu: &'a Gpu,
    size: Size,
    read: &'static [u32],
    card: OnCard<'a>,
    file: &'a WeightFile,
    tokens: u32,
    turns: Vec<u8>,
    threads: usize,
    pub loading: Loading,
}

enum OnCard<'a> {
    Whole(Held<'a>),
    Parts(Parted),
}

impl<'a> TextEncoder<'a> {
    /// For prompts of up to `tokens` tokens (taken 128 at a time).
    pub fn load(gpu: &'a Gpu, file: &'a WeightFile, tokens: u32, threads: usize) -> Result<Self> {
        Self::load_as(gpu, file, Size::QWEN3_VL_8B, Qwen3::IDEOGRAM, tokens, threads)
    }

    /// The same of a language model of another size, the states after the layers `read`.
    pub fn load_as(gpu: &'a Gpu, file: &'a WeightFile, size: Size, read: &'static [u32], tokens: u32, threads: usize) -> Result<Self> {
        let start = Instant::now();
        let tokens = tokens.max(1).next_multiple_of(128);
        let layout = Qwen3 { tokens, bounded: false, states: read, size };
        let mut bound = 0f32;
        for (queries, keys) in layout.attention_scales() {
            bound =
                bound.max(SingleBlock::klein(128, false).score_bound(&Qwen3::numbers(file.bytes(&queries)?), &Qwen3::numbers(file.bytes(&keys)?)));
        }
        let plan = Qwen3 { bounded: bound < SingleBlock::BOUNDED_UNDER, ..layout }.plan();
        let turns: Vec<u8> = size.turns(tokens).iter().flat_map(|v| v.to_le_bytes()).collect();
        let budget = parts::budget(gpu);
        if parts::bytes(&plan) > budget {
            let parted = Parted::new(plan, budget)?;
            let loading = Loading { ready: start.elapsed(), ..Loading::default() };
            return Ok(TextEncoder { gpu, size, read, card: OnCard::Parts(parted), file, tokens, turns, threads, loading });
        }
        let held = Held::new(gpu, plan)?;
        let weights = load::weights(gpu, &held, file, threads)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: weights.took };
        Ok(TextEncoder { gpu, size, read, card: OnCard::Whole(held), file, tokens, turns, threads, loading })
    }

    /// The parts the encoder runs in for each prompt: 1 where the card holds it whole.
    pub fn parts(&self) -> usize {
        match &self.card {
            OnCard::Whole(_) => 1,
            OnCard::Parts(parted) => parted.parts.len(),
        }
    }

    /// The states the transformer reads of a prompt's ids (`ids`), in the order of the layers read (Ideogram's 13:
    /// `Qwen3::IDEOGRAM`): each the prompt's tokens' rows of 4096 bf16 (2560 of the 4B).
    pub fn states(&self, ids: &[u32]) -> Result<Vec<Vec<u8>>> {
        self.run(ids, ids.len(), &self.turns)
    }

    /// The same with one row more: the states of the token `padding` after the prompt, as `transformers` computes a
    /// padded prompt's. Every padding token reads the prompt and no padding, itself neither, from place 1: their rows are
    /// all this one.
    pub fn padded_states(&self, ids: &[u32], padding: u32) -> Result<Vec<Vec<u8>>> {
        let row = Qwen3::DIM as usize * 4;
        ensure!(ids.len() < self.tokens as usize, "the encoder is laid out for prompts of 1 to {} tokens", self.tokens - 1);
        let mut turns = self.turns.clone();
        turns.copy_within(row..2 * row, ids.len() * row);
        self.run(&[ids, &[padding]].concat(), ids.len(), &turns)
    }

    /// The states of `ids`, of which the first `prompt` are seen by the others.
    fn run(&self, ids: &[u32], prompt: usize, turns: &[u8]) -> Result<Vec<Vec<u8>>> {
        let gpu = self.gpu;
        ensure!(!ids.is_empty() && ids.len() <= self.tokens as usize, "the encoder is laid out for prompts of 1 to {} tokens", self.tokens);
        let mut padded = ids.to_vec();
        padded.resize(self.tokens as usize, 0);
        let table = self.file.bytes(&self.size.table())?;
        let embeddings = self.size.embeddings(&padded, table);
        let prompt = (prompt as u32).to_le_bytes();
        let names: Vec<String> = self.read.iter().map(|n| format!("states.{n}")).collect();
        let mut states = match &self.card {
            OnCard::Whole(held) => {
                gpu.fill(held, "embeddings", &embeddings)?;
                gpu.fill(held, "prompt", &prompt)?;
                gpu.fill(held, "turns", turns)?;
                gpu.run_plan(held, 0..held.plan.calls.len(), 1)?;
                names.iter().map(|name| gpu.read(held, name)).collect::<Result<Vec<_>>>()?
            }
            OnCard::Parts(parted) => {
                let inputs = [("embeddings", &embeddings[..]), ("prompt", &prompt[..]), ("turns", turns)];
                let outputs: Vec<&str> = names.iter().map(String::as_str).collect();
                parted.run(gpu, std::slice::from_ref(self.file), self.threads, &inputs, &outputs)?.outputs
            }
        };
        let row = self.size.width as usize * 2;
        for state in &mut states {
            state.truncate(ids.len() * row);
        }
        Ok(states)
    }
}

/// Ideogram's transformer on the card, laid out for pictures of one size, a prompt's length and a sampling of so
/// many steps.
pub struct Transformer<'a> {
    held: Held<'a>,
    time: TimeEmbed,
    model: Ideogram,
    rows: u32,
    cols: u32,
    steps: u32,
    prompt_calls: usize,
    step_flops: f64,
    pub loading: Loading,
    /// Bytes on the card: the weights, and what a step writes.
    pub weights: u64,
    pub written: u64,
}

impl<'a> Transformer<'a> {
    /// From the transformer's files (its shards), for a picture of `rows` x `cols` tokens (16 pixels a side each)
    /// and a prompt of so many tokens. With 8-bit `products` the blocks' large products are in 8 bits
    /// (`Ideogram::products`), their weights packed on the card as they load.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gpu: &'a Gpu,
        files: &[WeightFile],
        rows: u32,
        cols: u32,
        prompt: u32,
        steps: u32,
        products: Products,
        threads: usize,
    ) -> Result<Self> {
        ensure!(steps >= 1, "a sampling is at least one step");
        let start = Instant::now();
        let tensor = |name: &str| -> Result<&[u8]> {
            files.iter().find_map(|f| f.get(name).map(|_| f.bytes(name))).with_context(|| format!("no file of the transformer has {name}"))?
        };
        let numbers =
            |name: &str| -> Result<Vec<f32>> { Ok(tensor(name)?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()) };
        let mut bound = 0f32;
        for n in 0..Ideogram::LAYERS {
            let scales = |part: &str| numbers(&format!("layers.{n}.attention.{part}.weight"));
            bound = bound.max(Ideogram::score_bound(&scales("norm_q")?, &scales("norm_k")?));
        }
        let model = Ideogram { prompt, img: rows * cols, bounded: SingleBlock::shift(bound), sampling: Some(steps), products };
        let plan = model.plan();
        let prompt_calls = Ideogram::prompt_calls(&plan);
        let step_flops = plan.calls[prompt_calls..].iter().map(|c| c.flops).sum();
        let weights = plan.bytes(Kind::Weight) + if products.f8() { plan.bytes(Kind::Input) } else { 0 };
        let written = plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output);
        let held = Held::new(gpu, plan)?;
        let mut filled = load::weights_from(gpu, &held, files, threads)?;
        if products.f8() {
            let begun = Instant::now();
            load::packed_f8(gpu, &held, files, products.eight(), threads)?;
            filled.took += begun.elapsed();
        }
        let pair = |name: &str| -> Result<[&[u8]; 2]> { Ok([tensor(&format!("{name}.weight"))?, tensor(&format!("{name}.bias"))?]) };
        let time = TimeEmbed::new(pair("t_embedding.mlp_in")?, pair("t_embedding.mlp_out")?, pair("adaln_proj")?);
        let turns: Vec<u8> = model.turns(rows, cols).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&held, "turns", &turns)?;
        let (image, prompt) = Ideogram::biases(
            tensor("input_proj.bias")?,
            tensor("llm_cond_proj.bias")?,
            tensor("embed_image_indicator.weight")?,
            tensor("reference_latent_indicator.weight")?,
        );
        gpu.fill(&held, "image.bias", &image)?;
        gpu.fill(&held, "prompt.bias", &prompt)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        Ok(Transformer { held, time, model, rows, cols, steps, prompt_calls, step_flops, loading, weights, written })
    }

    /// The shift of the attention's bounded softmax, if the scores' bound let it skip its running largest score.
    pub fn bounded(&self) -> Option<f32> {
        self.model.bounded
    }

    /// A sampling from `noise` (the picture's tokens, 128 numbers each in the model's order) with the prompt's
    /// states (`TextEncoder::states`), along the makers' schedule for the picture's size. The latents it ends with,
    /// laid out as the noise.
    pub fn sample(&self, states: &[Vec<u8>], noise: &[f32]) -> Result<Sampled> {
        let (gpu, loaded, start) = (self.held.gpu, &*self.held, Instant::now());
        let times = Ideogram::schedule(self.steps, 16 * self.rows, 16 * self.cols);
        self.given(states, noise, &times[..self.steps as usize].iter().map(|t| *t as f64).collect::<Vec<_>>())?;
        gpu.fill(loaded, "steps", &Ideogram::steps(&times))?;
        gpu.fill(loaded, "state", &noise.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.fill(loaded, "latents", &noise.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        let calls = loaded.plan.calls.len();
        let mut each = vec![gpu.run_plan(loaded, 0..self.prompt_calls, 1)?];
        let mut held = Vec::new();
        for step in 0..self.steps as u64 {
            let shifts = [("vec", step * Ideogram::VEC_STEP), ("steps", step * Ideogram::STEP_ROW)];
            each.push(gpu.run_plan_shifted(loaded, self.prompt_calls..calls, 1, &shifts)?);
            held.extend(gpu.on_card());
        }
        let on_card = each.iter().sum();
        let latents = gpu.read(loaded, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let flops = self.step_flops * self.steps as f64;
        Ok(Sampled { latents, took: start.elapsed(), on_card, flops, held, steps: each[1..].to_vec() })
    }

    /// What every pass of a sampling reads, put on the card: the prompt's states and each time's vector.
    fn given(&self, states: &[Vec<u8>], noise: &[f32], times: &[f64]) -> Result<()> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        ensure!(noise.len() == (self.model.img * Ideogram::LATENT) as usize, "the noise is not {} tokens of 128", self.model.img);
        let states: Vec<&[u8]> = states.iter().map(|s| s.as_slice()).collect();
        gpu.fill(loaded, "context", &self.model.context(&states))?;
        gpu.fill(loaded, "vec", &vectors(times, self.steps, |t| self.time.vec(t)))
    }

    /// The noise levels of the makers' schedule in so many steps for the picture's size: its times are how much of
    /// the picture is there, 1 less the noise. (The last is a hair over 0, as theirs.)
    pub fn schedule(&self, steps: u32) -> Vec<f64> {
        Ideogram::schedule(steps, 16 * self.rows, 16 * self.cols).iter().map(|t| 1.0 - *t as f64).collect()
    }

    /// The same by any sampler: `moves` (`Sampler::moves` of a `schedule`), of as many calls as the steps the
    /// transformer was laid out for or fewer. `fresh` draws a call's noise where the sampler asks for one, laid out
    /// as the latents; `kept` is what is kept of a picture, if any; `cache` skips the calls it can.
    pub fn walk(
        &self,
        states: &[Vec<u8>],
        noise: &[f32],
        moves: &[Move],
        kept: Option<&Kept>,
        mut cache: Option<&mut StepCache>,
        fresh: impl FnMut(usize) -> Vec<f32>,
    ) -> Result<Sampled> {
        let (start, times) = (Instant::now(), moves.iter().map(|m| 1.0 - m.sigma).collect::<Vec<_>>());
        ensure!(!moves.is_empty() && moves.len() <= self.steps as usize, "the transformer is laid out for {} calls, not {}", self.steps, moves.len());
        self.given(states, noise, &times)?;
        self.held.gpu.run_plan(&self.held, 0..self.prompt_calls, 1)?;
        // (The model's time runs towards the picture: its velocity is the opposite of the noise levels'.)
        let mut passes = Passes::new(&self.held, self.prompt_calls, &[("vec", Ideogram::VEC_STEP)], (-1.0, 1.0))?;
        let velocity = |call: usize, x: &[f32]| passes.keeping(kept, cache.as_deref_mut(), call, moves[call].sigma, x);
        let latents = sampler::walk(moves, noise.to_vec(), velocity, fresh)?;
        Ok(passes.sampled(latents, start, self.step_flops))
    }

    /// One pass at time `t` on the picture's tokens `x` (bf16 as the model takes them) with the prompt's states:
    /// the velocity (the picture's tokens, 128 numbers each, as floats) and what the pass took on the card. For
    /// checking against the reference.
    pub fn pass(&self, states: &[Vec<u8>], x: &[f32], t: f32) -> Result<(Vec<f32>, std::time::Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        ensure!(x.len() == (self.model.img * Ideogram::LATENT) as usize, "x is not {} tokens of 128", self.model.img);
        let states: Vec<&[u8]> = states.iter().map(|s| s.as_slice()).collect();
        gpu.fill(loaded, "context", &self.model.context(&states))?;
        let mut vec = self.time.vec(t);
        vec.resize((self.steps * Ideogram::VEC_ROWS * Ideogram::TIME * 2) as usize, 0);
        gpu.fill(loaded, "vec", &vec)?;
        gpu.fill(loaded, "latents", &x.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.run_plan(loaded, 0..self.prompt_calls, 1)?;
        // (The plan's last call is the step: the pass is the calls before it.)
        let took = gpu.run_plan(loaded, self.prompt_calls..loaded.plan.calls.len() - 1, 1)?;
        let prediction = gpu.read(loaded, "prediction")?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect();
        Ok((prediction, took))
    }

    /// A pass settled, and without the calls whose label holds `kind` (none for the whole pass): the calls run, and
    /// the least of a few runs' time. Run after `pass`, on what it left on the card. For measuring what each kind
    /// of call costs among the others.
    pub fn pass_without(&self, kind: Option<&str>) -> Result<(usize, std::time::Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        let calls = &loaded.plan.calls;
        let listed: Vec<usize> = (self.prompt_calls..calls.len() - 1).filter(|&c| kind.is_none_or(|kind| !calls[c].label.contains(kind))).collect();
        gpu.run_listed(loaded, &listed, 2)?;
        let least =
            (0..3).map(|_| gpu.run_listed(loaded, &listed, 3).map(|d| d / 3)).collect::<Result<Vec<_>>>()?.into_iter().min().unwrap_or_default();
        Ok((listed.len(), least))
    }

    /// The operations of a step's products, for a rate.
    pub fn step_flops(&self) -> f64 {
        self.step_flops
    }

    /// Calls of a step.
    pub fn step_calls(&self) -> usize {
        self.held.plan.calls.len() - self.prompt_calls
    }
}

/// FLUX.2's decoder on the card, laid out for pictures of one size, its latents' statistics Ideogram's.
pub struct Decoder<'a> {
    held: Held<'a>,
    layout: flux2_vae::Decoder,
    pub loading: Loading,
    pub weights: u64,
    pub written: u64,
}

impl<'a> Decoder<'a> {
    pub fn load(gpu: &'a Gpu, file: &WeightFile, rows: u32, cols: u32) -> Result<Self> {
        let (start, layout) = (Instant::now(), flux2_vae::Decoder::flux2(rows, cols));
        let plan = layout.plan();
        let (weights, written) = (plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output));
        let held = Held::new(gpu, plan)?;
        let filled = flux2_vae::weights(gpu, &held, file)?;
        // (Ideogram's statistics in place of the file's running ones: its latents are normalised its own way.)
        gpu.fill(&held, flux2_vae::Decoder::LATENTS, &Ideogram::decoder_latents())?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled };
        Ok(Decoder { held, layout, loading, weights, written })
    }

    /// The picture of a sampling's final latents (the picture's tokens in the model's order).
    pub fn decode(&self, latents: &[f32]) -> Result<Decoded> {
        let (gpu, loaded, layout, start) = (self.held.gpu, &*self.held, self.layout, Instant::now());
        let numbers = (layout.rows * layout.cols * Ideogram::LATENT) as usize;
        ensure!(latents.len() == numbers, "the latents are not {} x {} tokens of 128", layout.rows, layout.cols);
        let tokens = Ideogram::decoder_tokens(latents);
        gpu.fill(loaded, "tokens", &tokens.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
        let picture = gpu.read(loaded, "picture")?;
        let image = layout.picture();
        Ok(Decoded { width: image.width, height: image.height, rgb: layout.rgb(&picture), numbers: layout.numbers(&picture), took: start.elapsed() })
    }
}
