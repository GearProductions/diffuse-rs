//! Z-Image from a prompt to a picture: the text encoder (`klein::TextEncoder` laid out for Z-Image's states), the
//! guided sampling, FLUX.1's decoder. Each is a model put on the card once and freed when dropped, as Klein's.

use crate::flux2::{SingleBlock, from_bf16, to_bf16};
use crate::flux2_vae;
use crate::klein::{Decoded, Held, Loading, Sampled};
use crate::load;
use crate::zimage::{TimeEmbed, ZImage};
use anyhow::{Context, Result, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

/// The pipeline's sampling as its makers set it (diffusers' `ZImagePipeline`): 50 steps, guidance 5, the noise
/// levels moved towards the noise by 6.
pub const STEPS: u32 = 50;
pub const GUIDANCE: f32 = 5.0;
pub const SHIFT: f64 = 6.0;

/// Z-Image's transformer on the card, laid out for pictures of one size, two prompts' lengths (the empty
/// prompt's, then the prompt's) and a guided sampling of so many steps.
pub struct Transformer<'a> {
    held: Held<'a>,
    time: TimeEmbed,
    model: ZImage,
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
    /// and prompts of so many tokens (`TextEncoder::z_image`'s rows).
    pub fn load(gpu: &'a Gpu, files: &[WeightFile], rows: u32, cols: u32, prompts: [u32; 2], steps: u32, threads: usize) -> Result<Self> {
        ensure!(steps >= 1, "a sampling is at least one step");
        let img = rows * cols;
        ensure!(img >= 128 && img.is_multiple_of(ZImage::PAD), "Z-Image's pictures are a multiple of 32 squares of 16 pixels, 128 at least");
        let start = Instant::now();
        let tensor = |name: &str| -> Result<&[u8]> {
            files.iter().find_map(|f| f.get(name).map(|_| f.bytes(name))).with_context(|| format!("no file of the transformer has {name}"))?
        };
        let mut bound = 0f32;
        for (block, _) in ZImage::blocks() {
            let numbers = |name: &str| -> Result<Vec<f32>> {
                Ok(tensor(&format!("{block}.{name}"))?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect())
            };
            bound = bound.max(SingleBlock::klein(128, false).score_bound(&numbers("attention.norm_q.weight")?, &numbers("attention.norm_k.weight")?));
        }
        let model = ZImage { prompts, img, batch: 2, bounded: bound < SingleBlock::BOUNDED_UNDER, sampling: Some(steps) };
        let plan = model.plan();
        let prompt_calls = ZImage::prompt_calls(&plan);
        let step_flops = plan.calls[prompt_calls..].iter().map(|c| c.flops).sum();
        let (weights, written) = (plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output));
        let held = Held::new(gpu, plan)?;
        let filled = load::weights_from(gpu, &held, files, threads)?;
        let time = TimeEmbed::new(
            [tensor("t_embedder.mlp.0.weight")?, tensor("t_embedder.mlp.0.bias")?],
            [tensor("t_embedder.mlp.2.weight")?, tensor("t_embedder.mlp.2.bias")?],
        );
        let (turns, prompt_turns) = model.turns(rows, cols);
        let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        gpu.fill(&held, "turns", &floats(&turns))?;
        gpu.fill(&held, "prompt.turns", &floats(&prompt_turns))?;
        gpu.fill(&held, "limits", &model.limits())?;
        gpu.fill(&held, "pads", &model.pads(tensor("cap_pad_token")?))?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        Ok(Transformer { held, time, model, rows, cols, steps, prompt_calls, step_flops, loading, weights, written })
    }

    /// A guided sampling from `noise` (16 channels of `2 rows` x `2 cols` latent pixels, channel by channel) with
    /// the empty prompt's states and the prompt's (`TextEncoder::z_image`), `guidance` past the prompt's
    /// prediction. The latents it ends with, laid out as the noise.
    pub fn sample(&self, states: [&[u8]; 2], noise: &[f32], guidance: f32) -> Result<Sampled> {
        let (gpu, loaded, start) = (self.held.gpu, &*self.held, Instant::now());
        let (height, width) = (2 * self.rows, 2 * self.cols);
        ensure!(noise.len() == (ZImage::CHANNELS * height * width) as usize, "the noise is not 16 channels of {height} x {width}");
        let sigmas = ZImage::schedule(self.steps, SHIFT);
        gpu.fill(loaded, "context", &self.model.context(&states))?;
        let vecs: Vec<u8> = std::thread::scope(|threads| {
            let started: Vec<_> = sigmas[..self.steps as usize].iter().map(|s| threads.spawn(|| self.time.vec(*s as f32))).collect();
            started.into_iter().flat_map(|t| t.join().expect("a timestep's vector")).collect()
        });
        gpu.fill(loaded, "vec", &vecs)?;
        gpu.fill(loaded, "steps", &ZImage::steps(&sigmas, guidance))?;
        let x = ZImage::pack(noise, height, width);
        gpu.fill(loaded, "state", &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.fill(loaded, "latents", &x.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        let calls = loaded.plan.calls.len();
        let mut each = vec![gpu.run_plan(loaded, 0..self.prompt_calls, 1)?];
        let mut held = Vec::new();
        for step in 0..self.steps as u64 {
            let shifts = [("vec", step * ZImage::VEC_STEP), ("steps", step * ZImage::STEP_ROW)];
            each.push(gpu.run_plan_shifted(loaded, self.prompt_calls..calls, 1, &shifts)?);
            held.extend(gpu.on_card());
        }
        let on_card = each.iter().sum();
        let tokens: Vec<f32> = gpu.read(loaded, "state")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let latents = ZImage::unpack(&tokens, height, width);
        let flops = self.step_flops * self.steps as f64;
        Ok(Sampled { latents, took: start.elapsed(), on_card, flops, held, steps: each[1..].to_vec() })
    }
}

/// FLUX.1's decoder on the card (Z-Image's), laid out for pictures of one size.
pub struct Decoder<'a> {
    held: Held<'a>,
    layout: flux2_vae::Decoder,
    pub loading: Loading,
    pub weights: u64,
    pub written: u64,
}

impl<'a> Decoder<'a> {
    pub fn load(gpu: &'a Gpu, file: &WeightFile, rows: u32, cols: u32) -> Result<Self> {
        let (start, layout) = (Instant::now(), flux2_vae::Decoder::flux1(rows, cols));
        let plan = layout.plan();
        let (weights, written) = (plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output));
        let held = Held::new(gpu, plan)?;
        let filled = flux2_vae::weights(gpu, &held, file)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled };
        Ok(Decoder { held, layout, loading, weights, written })
    }

    /// The picture of a sampling's final latents (16 channels of `2 rows` x `2 cols`, channel by channel).
    pub fn decode(&self, latents: &[f32]) -> Result<Decoded> {
        let (gpu, loaded, layout, start) = (self.held.gpu, &*self.held, self.layout, Instant::now());
        let tokens = layout.tokens(latents);
        gpu.fill(loaded, "tokens", &tokens.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.run_plan(loaded, 0..loaded.plan.calls.len(), 1)?;
        let picture = gpu.read(loaded, "picture")?;
        let image = layout.picture();
        Ok(Decoded { width: image.width, height: image.height, rgb: layout.rgb(&picture), numbers: layout.numbers(&picture), took: start.elapsed() })
    }
}
