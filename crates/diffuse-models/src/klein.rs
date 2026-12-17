//! FLUX.2 Klein 4B from a prompt to a picture: the text encoder, the guided sampling, the decoder, one after the
//! other on the card, each freed before the next is loaded, so that the most held at once is the transformer.
//!
//! Each step is a function of its own, and the examples that compare the engine with the reference
//! implementations call these same functions.

use crate::flux2::{Klein, SingleBlock, TimeIn, to_bf16};
use crate::flux2_vae::{self, Decoder};
use crate::load;
use crate::qwen3::Qwen3;
use anyhow::{Result, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_text::Tokenizer;
use diffuse_vk::Gpu;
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

/// The states Klein reads of each prompt, one prompt after the other (`TEXT` tokens of 7680 numbers in bf16
/// each), by the text encoder, which is loaded for this and freed after. Also what loading took, and the encoding.
pub fn states(gpu: &Gpu, file: &WeightFile, prompts: &[&str], threads: usize) -> Result<(Vec<u8>, Loading, Duration)> {
    let start = Instant::now();
    let mut bound = 0f32;
    for (queries, keys) in Qwen3::attention_scales() {
        bound = bound.max(SingleBlock::klein(128, false).score_bound(&Qwen3::numbers(file.bytes(&queries)?), &Qwen3::numbers(file.bytes(&keys)?)));
    }
    let loaded = gpu.load(Qwen3 { tokens: TEXT, bounded: bound < SingleBlock::BOUNDED_UNDER }.plan())?;
    let result = (|| {
        let weights = load::weights(gpu, &loaded, file, threads)?;
        let loading = Loading { ready: start.elapsed(), compiling: loaded.compiling, weights: weights.took };
        let tokenizer = Tokenizer::qwen3()?;
        let turns: Vec<u8> = Qwen3::turns(TEXT).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&loaded, "turns", &turns)?;
        let (mut all, encoding) = (Vec::new(), Instant::now());
        for prompt in prompts {
            let (ids, mask) = tokenizer.encode_klein(prompt, TEXT as usize);
            gpu.fill(&loaded, "embeddings", &Qwen3::embeddings(&ids, file.bytes("model.embed_tokens.weight")?))?;
            gpu.fill(&loaded, "prompt", &mask.iter().sum::<u32>().to_le_bytes())?;
            gpu.run_plan(&loaded, 0..loaded.plan.calls.len(), 1)?;
            let [a, b, c] = Qwen3::STATES.map(|n| gpu.read(&loaded, &format!("states.{n}")));
            all.extend(Qwen3::context([&a?, &b?, &c?]));
        }
        Ok((all, loading, encoding.elapsed()))
    })();
    gpu.unload(loaded);
    result
}

/// A sampling's result and what it took.
#[derive(Clone, Debug)]
pub struct Sampled {
    /// The final latents: `rows * cols` tokens of 128 floats.
    pub latents: Vec<f32>,
    pub loading: Loading,
    /// The steps: all of it, and the part the kernels ran.
    pub took: Duration,
    pub on_card: Duration,
    /// The operations of the steps' products, for a rate.
    pub flops: f64,
    /// Bytes on the card: the weights, and what a step writes.
    pub weights: u64,
    pub written: u64,
}

/// A sampling from `noise` (`rows * cols` tokens of 128 floats) along `schedule` (`Klein::schedule`). With a
/// `guidance` (the base model), each step is two passes and `context` is the empty prompt's states then the
/// prompt's (`states`); without (the model distilled to sample in four steps), one pass and the prompt's states
/// alone. The transformer is loaded for this and freed after. Everything a step reads is on the card before the
/// first step, and the latents are read once at the end.
pub fn sample(
    gpu: &Gpu,
    file: &WeightFile,
    context: &[u8],
    noise: &[f32],
    rows: u32,
    cols: u32,
    schedule: &[f64],
    guidance: Option<f32>,
    threads: usize,
) -> Result<Sampled> {
    ensure!(schedule.len() >= 2, "a schedule is at least one step: two timesteps");
    let (start, img, steps) = (Instant::now(), rows * cols, schedule.len() as u32 - 1);
    ensure!(noise.len() == (img * Klein::LATENT) as usize, "the noise is not {img} tokens of {}", Klein::LATENT);
    let passes = if guidance.is_some() { 2 } else { 1 };
    ensure!(context.len() == (passes * TEXT * Klein::CONTEXT * 2) as usize, "the context is not the states of {passes} prompts");
    let mut bound = 0f32;
    for (queries, keys) in Klein::attention_scales() {
        let all = |names: &[String]| -> Result<Vec<f32>> {
            Ok(names.iter().map(|n| file.bytes(n).map(Qwen3::numbers)).collect::<Result<Vec<_>>>()?.concat())
        };
        bound = bound.max(SingleBlock::klein(128, false).score_bound(&all(&queries)?, &all(&keys)?));
    }
    let plan = Klein { txt: TEXT, img, batch: passes, bounded: bound < SingleBlock::BOUNDED_UNDER, sampling: Some(steps) }.plan();
    let (flops, weights, written) = (plan.flops() * steps as f64, plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output));
    let loaded = gpu.load(plan)?;
    let result = (|| {
        let filled = load::weights(gpu, &loaded, file, threads)?;
        let loading = Loading { ready: start.elapsed(), compiling: loaded.compiling, weights: filled.took };
        let sampling = Instant::now();
        let time_in = TimeIn::new(file.bytes("time_in.in_layer.weight")?, file.bytes("time_in.out_layer.weight")?);
        let turns: Vec<u8> = Klein::turns(&Klein::places(TEXT, rows, cols)).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&loaded, "turns", &turns)?;
        gpu.fill(&loaded, "context", context)?;
        let vecs: Vec<u8> = std::thread::scope(|threads| {
            let started: Vec<_> = schedule[..steps as usize].iter().map(|t| threads.spawn(|| time_in.vec(*t as f32))).collect();
            started.into_iter().flat_map(|t| t.join().expect("a timestep's vector")).collect()
        });
        gpu.fill(&loaded, "vec", &vecs)?;
        gpu.fill(&loaded, "steps", &Klein::steps(schedule, guidance.unwrap_or(0.0)))?;
        gpu.fill(&loaded, "state", &noise.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.fill(&loaded, "latents", &noise.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        let mut on_card = Duration::ZERO;
        for step in 0..steps as u64 {
            let shifts = [("vec", step * Klein::VEC_STEP), ("steps", step * Klein::STEP_ROW)];
            on_card += gpu.run_plan_shifted(&loaded, 0..loaded.plan.calls.len(), 1, &shifts)?;
        }
        let latents = gpu.read(&loaded, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        Ok(Sampled { latents, loading, took: sampling.elapsed(), on_card, flops, weights, written })
    })();
    gpu.unload(loaded);
    result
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
    pub loading: Loading,
    pub took: Duration,
}

/// The picture of a sampling's final latents, by the decoder, which is loaded for this and freed after.
pub fn decode(gpu: &Gpu, file: &WeightFile, latents: &[f32], rows: u32, cols: u32) -> Result<Decoded> {
    let (start, decoder) = (Instant::now(), Decoder { rows, cols });
    ensure!(latents.len() == (rows * cols * 4 * Decoder::LATENT) as usize, "the latents are not {rows} x {cols} tokens of {}", 4 * Decoder::LATENT);
    let loaded = gpu.load(decoder.plan())?;
    let result = (|| {
        let weights = flux2_vae::weights(gpu, &loaded, file)?;
        let loading = Loading { ready: start.elapsed(), compiling: loaded.compiling, weights };
        gpu.fill(&loaded, "tokens", &latents.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let decoding = Instant::now();
        gpu.run_plan(&loaded, 0..loaded.plan.calls.len(), 1)?;
        let picture = gpu.read(&loaded, "picture")?;
        let image = decoder.picture();
        Ok(Decoded {
            width: image.width,
            height: image.height,
            rgb: decoder.rgb(&picture),
            numbers: decoder.numbers(&picture),
            loading,
            took: decoding.elapsed(),
        })
    })();
    gpu.unload(loaded);
    result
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
            let plan = Klein { txt: TEXT, img: rows * cols, batch: 2, bounded: true, sampling: Some(4) }.plan();
            assert_eq!(plan.calls.len(), 323, "{rows} x {cols}");
            let distilled = Klein { txt: TEXT, img: rows * cols, batch: 1, bounded: true, sampling: Some(4) }.plan();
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
