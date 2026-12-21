//! Krea 2 (Raw and Turbo) from a prompt to a picture: the text encoder (the text tower of Qwen3-VL-4B, 12 of its
//! states), the sampling (Turbo: 8 steps, one pass each; Raw: 52 guided steps), Qwen-Image's decoder. Each is put on
//! the card once and freed when dropped. The transformer is 26 GB in bf16: the blocks a card cannot hold are streamed
//! onto it as each pass comes to them (`stream`).

use crate::flux2::{Products, SingleBlock, from_bf16, to_bf16};
use crate::ideogram_pipeline::TextEncoder;
use crate::inputs::Picture;
use crate::klein::{Decoded, Held, Loading, Sampled};
use crate::krea2::{Krea2, Learnt, TURBO_MU};
use crate::qwen3::{Qwen3, Size};
use crate::sampler::{self, Kept, Move};
use crate::step_cache::{self, StepCache};
use crate::{load, qwen_vae};
use anyhow::{Result, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_text::{KREA_DROPPED, Tokenizer};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

/// The prompt's ids in the makers' template.
pub fn ids(prompt: &str) -> Result<Vec<u32>> {
    let ids = Tokenizer::qwen3()?.encode_krea(prompt);
    let read = ids.len() - KREA_DROPPED;
    ensure!(read <= Krea2::MAX_PROMPT as usize, "the prompt is {read} tokens; Krea 2 reads at most {}", Krea2::MAX_PROMPT);
    Ok(ids)
}

/// The text encoder on the card, for prompts of up to so many ids.
pub fn text_encoder<'a>(gpu: &'a Gpu, file: &'a WeightFile, ids: usize, threads: usize) -> Result<TextEncoder<'a>> {
    TextEncoder::load_as(gpu, file, Size::QWEN3_VL_4B, Qwen3::KREA, ids as u32, threads)
}

/// The 12 states the transformer reads of a prompt's ids: the encoder's, without the template's opening.
pub fn states(encoder: &TextEncoder, ids: &[u32]) -> Result<Vec<Vec<u8>>> {
    let mut states = encoder.states(ids)?;
    for state in &mut states {
        state.drain(..KREA_DROPPED * Krea2::CONTEXT as usize * 2);
    }
    Ok(states)
}

/// The tokens of a prompt's states.
pub fn tokens(states: &[Vec<u8>]) -> u32 {
    (states[0].len() / (Krea2::CONTEXT as usize * 2)) as u32
}

/// Which of the two models: they differ in their sampling only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Raw,
    Turbo,
}

impl Variant {
    /// The noise levels of a sampling of a picture of so many tokens.
    pub fn times(self, steps: u32, img: u32) -> Vec<f32> {
        Krea2::schedule(steps, if self == Variant::Turbo { TURBO_MU } else { Krea2::mu(img) })
    }
}

/// Krea 2's transformer on the card, laid out for pictures of one size, the prompts' lengths and a sampling's times.
pub struct Transformer<'a> {
    held: Held<'a>,
    model: Krea2,
    times: Vec<f32>,
    prompt_calls: usize,
    step_flops: f64,
    pub loading: Loading,
    /// Bytes on the card: the weights, and what a step writes.
    pub weights: u64,
    pub written: u64,
}

impl<'a> Transformer<'a> {
    /// From the transformer's file, for a picture of `rows` x `cols` tokens (16 pixels a side each), prompts of so many
    /// tokens (one, or the empty prompt's and the prompt's for a guided sampling) and a sampling along `times`
    /// (`Variant::times`). With 8-bit `products` the blocks' large products are in 8 bits, their weights packed on the
    /// card as they load.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gpu: &'a Gpu,
        files: &[WeightFile],
        rows: u32,
        cols: u32,
        prompts: &[u32],
        times: &[f32],
        products: Products,
        threads: usize,
    ) -> Result<Self> {
        ensure!(times.len() >= 2, "a sampling is at least one step");
        ensure!(matches!(prompts.len(), 1 | 2), "a sampling has one prompt, or two");
        let start = Instant::now();
        let learnt = Learnt::new(files);
        let steps = times.len() as u32 - 1;
        let model = Krea2 {
            prompt: prompts.iter().copied().max().unwrap_or(0),
            img: rows * cols,
            passes: prompts.len() as u32,
            bounded: learnt.score_bounds()?.map(SingleBlock::shift),
            steps,
            products,
            second_layer: products.outliers(gpu.caps.coop_f8),
        };
        let plan = model.plan();
        let prompt_calls = Krea2::prompt_calls(&plan);
        let step_flops = plan.calls[prompt_calls..].iter().map(|c| c.flops).sum::<f64>() * prompts.len() as f64;
        let weights = plan.bytes(Kind::Weight) + if products.f8() { plan.bytes(Kind::Input) } else { 0 };
        let written = plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output);
        let held = Held::streamed(gpu, plan, "blocks.")?;
        // (The timesteps' vectors are made on the CPU while the weights go to the card.)
        let (filled, mods) = std::thread::scope(|scope| -> Result<_> {
            let mods = scope.spawn(|| learnt.mods(&times[..steps as usize], threads));
            let mut filled = load::weights_from(gpu, &held, files, threads)?;
            if products.f8() {
                let begun = Instant::now();
                load::packed_f8(gpu, &held, files, products.eight(), threads)?;
                filled.took += begun.elapsed();
            }
            Ok((filled, mods.join().expect("the timesteps' vectors")?))
        })?;
        let turns: Vec<u8> = model.turns(rows, cols).iter().flat_map(|v| v.to_le_bytes()).collect();
        for (name, bytes) in
            [("mods", mods), ("norms", learnt.norms()?), ("projector", learnt.projector()?), ("turns", turns), ("counts", model.counts(prompts))]
        {
            gpu.fill(&held, name, &bytes)?;
        }
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        Ok(Transformer { held, model, times: times.to_vec(), prompt_calls, step_flops, loading, weights, written })
    }

    /// How many blocks' attentions have bounded scores, and so skip the running largest score.
    pub fn bounded(&self) -> usize {
        self.model.bounded.iter().flatten().count()
    }

    /// How many of its blocks are streamed from the machine's memory, and their bytes.
    pub fn streamed(&self) -> (usize, u64) {
        self.held.streamed()
    }

    /// The prompts' parts of the stream, for the passes that follow.
    fn prompts(&self, states: &[Vec<Vec<u8>>]) -> Result<std::time::Duration> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        ensure!(states.len() == self.model.passes as usize, "the plan takes {} prompts", self.model.passes);
        let mut took = std::time::Duration::ZERO;
        for (pass, states) in states.iter().enumerate() {
            gpu.fill(loaded, "states", &self.model.states(states))?;
            took += gpu.run_plan_shifted(loaded, 0..self.prompt_calls, 1, &self.shifts(pass as u64, 0))?;
        }
        Ok(took)
    }

    /// Where a pass of a step is bound in the buffers that hold one part for each.
    fn shifts(&self, pass: u64, step: u64) -> [(&'static str, u64); 4] {
        [
            ("mods", step * Krea2::MODS_STEP),
            ("prompt", pass * self.model.prompt_part()),
            ("counts", pass * Krea2::COUNTS),
            ("prediction", pass * self.model.prediction_part()),
        ]
    }

    /// A sampling from `noise` (the picture's tokens, 64 numbers each: each channel's 2 x 2 pixels in turn) with the
    /// prompts' states (`states`: the empty prompt's first when guided). The latents it ends with, laid out as the
    /// noise.
    pub fn sample(&self, states: &[Vec<Vec<u8>>], noise: &[f32], guidance: f32) -> Result<Sampled> {
        let (gpu, loaded, start) = (self.held.gpu, &*self.held, Instant::now());
        ensure!(noise.len() == (self.model.img * Krea2::LATENT) as usize, "the noise is not {} tokens of 64", self.model.img);
        gpu.fill(loaded, "steps", &Krea2::steps(&self.times, guidance))?;
        gpu.fill(loaded, "state", &noise.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.fill(loaded, "latents", &noise.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        let last = loaded.plan.calls.len() - 1;
        let mut each = vec![self.prompts(states)?];
        let mut held = Vec::new();
        for step in 0..self.model.steps as u64 {
            let mut took = std::time::Duration::ZERO;
            // (The step reads every pass's prediction: with one pass it is the end of that pass's submission.)
            for pass in 0..self.model.passes as u64 {
                let (single, moved) = (self.model.passes == 1, ("steps", step * Krea2::STEP_ROW));
                let shifts: Vec<_> = self.shifts(pass, step).into_iter().chain([moved]).collect();
                took += gpu.run_plan_shifted(loaded, self.prompt_calls..if single { last + 1 } else { last }, 1, &shifts)?;
                if !single && pass + 1 == self.model.passes as u64 {
                    took += gpu.run_plan_shifted(loaded, last..last + 1, 1, &[moved])?;
                }
            }
            each.push(took);
            held.extend(gpu.on_card());
        }
        let on_card = each.iter().sum();
        let latents = gpu.read(loaded, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let flops = self.step_flops * self.model.steps as f64;
        Ok(Sampled { latents, took: start.elapsed(), on_card, flops, held, steps: each[1..].to_vec() })
    }

    /// The same by any sampler, along `moves` (`Sampler::moves`), whose calls are at the levels the transformer was laid out
    /// for (`sampler::called`). `kept` is what is kept of a picture, if any; `cache` skips the calls it can; `fresh` draws a
    /// call's noise where the sampler asks for one, laid out as the latents.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        states: &[Vec<Vec<u8>>],
        noise: &[f32],
        moves: &[Move],
        guidance: f32,
        kept: Option<&Kept>,
        mut cache: Option<&mut StepCache>,
        fresh: impl FnMut(usize) -> Vec<f32>,
    ) -> Result<Sampled> {
        let (gpu, loaded, start) = (self.held.gpu, &*self.held, Instant::now());
        ensure!(noise.len() == (self.model.img * Krea2::LATENT) as usize, "the noise is not {} tokens of 64", self.model.img);
        let own = moves.len() == self.model.steps as usize && moves.iter().zip(&self.times).all(|(m, t)| (m.sigma - *t as f64).abs() < 1e-6);
        ensure!(own, "a call for each of the noise levels the transformer is laid out for");
        // (The last call is a step along the prediction: from zeros over the whole of the time, it is the velocity.)
        gpu.fill(loaded, "steps", &Krea2::steps(&[0.0].repeat(self.times.len()), guidance))?;
        gpu.upload(loaded.buffer("steps")?, 0, &1f32.to_le_bytes())?;
        self.prompts(states)?;
        let (last, passes, zeros) = (loaded.plan.calls.len() - 1, self.model.passes as u64, vec![0u8; noise.len() * 4]);
        let (mut each, mut held) = (Vec::new(), Vec::new());
        let mut pass = |call: usize, x: &[f32]| -> Result<Vec<f32>> {
            gpu.fill(loaded, "latents", &x.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
            gpu.fill(loaded, "state", &zeros)?;
            let mut took = std::time::Duration::ZERO;
            for pass in 0..passes {
                took += gpu.run_plan_shifted(loaded, self.prompt_calls..last, 1, &self.shifts(pass, call as u64))?;
            }
            took += gpu.run_plan(loaded, last..last + 1, 1)?;
            each.push(took);
            held.extend(gpu.on_card());
            Ok(gpu.read(loaded, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
        };
        let velocity = |call: usize, x: &[f32]| step_cache::velocity(kept, cache.as_deref_mut(), moves[call].sigma, x, |x| pass(call, x));
        let latents = sampler::walk(moves, noise.to_vec(), velocity, fresh)?;
        let flops = self.step_flops * each.len() as f64;
        Ok(Sampled { latents, took: start.elapsed(), on_card: each.iter().sum(), flops, held, steps: each })
    }

    /// The first step's passes on the picture's tokens `x` with the prompts' states: each pass's velocity (the picture's
    /// tokens, 64 numbers each) and what the last pass took on the card. For checking against the reference.
    pub fn pass(&self, states: &[Vec<Vec<u8>>], x: &[f32]) -> Result<(Vec<Vec<f32>>, std::time::Duration)> {
        let (gpu, loaded) = (self.held.gpu, &*self.held);
        ensure!(x.len() == (self.model.img * Krea2::LATENT) as usize, "x is not {} tokens of 64", self.model.img);
        gpu.fill(loaded, "latents", &x.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        self.prompts(states)?;
        let mut took = std::time::Duration::ZERO;
        for pass in 0..self.model.passes as u64 {
            took = gpu.run_plan_shifted(loaded, self.prompt_calls..loaded.plan.calls.len() - 1, 1, &self.shifts(pass, 0))?;
        }
        let numbers: Vec<f32> = gpu.read(loaded, "prediction")?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect();
        Ok((numbers.chunks(x.len()).map(<[f32]>::to_vec).collect(), took))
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
}

/// A picture as the transformer's tokens, laid out as the noise, by Qwen-Image's encoder (its means).
pub fn encoded(gpu: &Gpu, file: &WeightFile, picture: &Picture) -> Result<Vec<f32>> {
    ensure!(picture.width.is_multiple_of(16) && picture.height.is_multiple_of(16), "the picture's sides are not multiples of 16");
    qwen_vae::encoded(gpu, file, &picture.rgb, (picture.width, picture.height))
}

/// Qwen-Image's decoder on the card, laid out for pictures of one size.
pub struct Decoder<'a> {
    held: Held<'a>,
    layout: qwen_vae::Decoder,
    pub loading: Loading,
}

impl<'a> Decoder<'a> {
    pub fn load(gpu: &'a Gpu, file: &WeightFile, rows: u32, cols: u32) -> Result<Self> {
        let (start, layout) = (Instant::now(), qwen_vae::Decoder { rows, cols });
        let held = Held::new(gpu, layout.plan())?;
        let weights = qwen_vae::weights(gpu, &held, file)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights };
        Ok(Decoder { held, layout, loading })
    }

    /// The picture of a sampling's final latents (the picture's tokens as the transformer makes them).
    pub fn decode(&self, latents: &[f32]) -> Result<Decoded> {
        let (gpu, loaded, layout, start) = (self.held.gpu, &*self.held, self.layout, Instant::now());
        ensure!(
            latents.len() == (layout.rows * layout.cols * Krea2::LATENT) as usize,
            "the latents are not {} x {} tokens",
            layout.rows,
            layout.cols
        );
        gpu.fill(loaded, "tokens", &latents.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
        let picture = gpu.read(loaded, "picture")?;
        let image = layout.picture();
        Ok(Decoded { width: image.width, height: image.height, rgb: layout.rgb(&picture), numbers: layout.numbers(&picture), took: start.elapsed() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_template_opens_with_the_34_tokens_the_transformer_does_not_read() {
        let tokenizer = Tokenizer::qwen3().unwrap();
        let (empty, fox) = (ids("").unwrap(), ids("a red fox").unwrap());
        // The user's turn opens (`<|im_start|>user\n`), then the prompt, then five tokens close it and open the answer.
        assert_eq!(tokenizer.decode(&fox[KREA_DROPPED - 3..KREA_DROPPED]), "<|im_start|>user\n");
        assert_eq!(tokenizer.decode(&fox[KREA_DROPPED..fox.len() - 5]), "a red fox");
        assert_eq!(empty.len(), KREA_DROPPED + 5);
        assert_eq!(empty[KREA_DROPPED..], fox[fox.len() - 5..]);
        assert!(ids(&"fox ".repeat(600)).is_err());
    }

    #[test]
    fn turbo_s_times_do_not_depend_on_the_size() {
        assert_eq!(Variant::Turbo.times(8, 1024), Variant::Turbo.times(8, 4096));
        assert!(Variant::Raw.times(52, 1024)[26] < Variant::Raw.times(52, 4096)[26]);
    }
}
