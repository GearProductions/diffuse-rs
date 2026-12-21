//! Z-Image from a prompt to a picture: the text encoder (`klein::TextEncoder` laid out for Z-Image's states), the
//! guided sampling, FLUX.1's decoder. Each is a model put on the card once and freed when dropped, as Klein's.

use crate::flux2::{Products, SingleBlock, from_bf16, to_bf16};
use crate::flux2_vae;
use crate::klein::{Decoded, Held, Loading, Passes, Sampled, vectors};
use crate::load;
use crate::sampler::{self, Kept, Move};
use crate::step_cache::StepCache;
use crate::zimage::{TimeEmbed, ZImage};
use anyhow::{Context, Result, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_vk::Gpu;
use diffuse_weights::{Dtype, WeightFile, to_floats};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

/// The pipeline's sampling as its makers set it (diffusers' `ZImagePipeline`): 50 steps, guidance 5, the noise
/// levels moved towards the noise by 6.
pub const STEPS: u32 = 50;
pub const GUIDANCE: f32 = 5.0;
pub const SHIFT: f64 = 6.0;

/// The layers of a control of Z-Image among a transformer's files, if one of them is one (`control`).
fn control_layers(files: &[WeightFile]) -> Option<u32> {
    let has = |name: &str| files.iter().any(|f| f.get(name).is_some());
    let layers = (0..).take_while(|n| has(&format!("control_layers.{n}.after_proj.weight"))).count() as u32;
    (layers > 0).then_some(layers)
}

/// A control for Z-Image (`Z-Image-Fun-Controlnet-Union-2.1.safetensors`, its Tile, or their lite ones), what it makes counted
/// `strength` times, 1 as it was trained: one more of the transformer's files, for `Transformer::load`.
pub fn control(mut file: WeightFile, strength: f32) -> Result<WeightFile> {
    let layers = control_layers(std::slice::from_ref(&file)).filter(|n| [3, 15].contains(n));
    let layers = layers.filter(|_| file.get("control_noise_refiner.0.before_proj.weight").is_some());
    let layers = layers.with_context(|| {
        format!("{} is not a control of Z-Image known here: Z-Image-Fun-Controlnet-Union-2.1, its Tile, or their lite ones", file.path().display())
    })?;
    if strength != 1.0 {
        for (block, _) in ZImage::control_blocks(layers) {
            for part in ["weight", "bias"] {
                let name = format!("{block}.after_proj.{part}");
                let own = to_floats(&Dtype::BF16, file.bytes(&name)?)?;
                let width = if part == "bias" { own.len() } else { ZImage::WIDTH as usize };
                let rows = own.len() / width;
                let add = move |rows: Range<usize>, out: &mut [f32]| {
                    out.iter_mut().zip(&own[rows.start * width..rows.end * width]).for_each(|(o, w)| *o += (strength - 1.0) * w)
                };
                file.patch(&name, 0..rows, Arc::new(add))?;
            }
        }
    }
    Ok(file)
}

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
        Self::with_adapter(gpu, files, rows, cols, prompts, steps, threads, None, Products::Bf16)
    }

    /// With a control among the files (`control`), `controlled` gives it its picture before a sampling. The optional distillation adapter takes one positive prompt, without CFG. With 8-bit `products` the blocks'
    /// large products are in 8 bits (`ZImage::products`), their weights packed on the card as they load.
    #[allow(clippy::too_many_arguments)]
    pub fn with_adapter(
        gpu: &'a Gpu,
        files: &[WeightFile],
        rows: u32,
        cols: u32,
        prompts: [u32; 2],
        steps: u32,
        threads: usize,
        adapter: Option<&WeightFile>,
        products: Products,
    ) -> Result<Self> {
        ensure!(steps >= 1, "a sampling is at least one step");
        ensure!(adapter.is_none() || !products.f8(), "the distillation adapter is merged into bf16 weights: not with 8-bit products");
        let img = rows * cols;
        ensure!(img >= 128 && img.is_multiple_of(ZImage::PAD), "Z-Image's pictures are a multiple of 32 squares of 16 pixels, 128 at least");
        let start = Instant::now();
        let control = control_layers(files);
        let tensor = |name: &str| -> Result<&[u8]> {
            files.iter().find_map(|f| f.get(name).map(|_| f.bytes(name))).with_context(|| format!("no file of the transformer has {name}"))?
        };
        let mut bound = 0f32;
        for (block, _) in ZImage::blocks().into_iter().chain(control.map_or(Vec::new(), ZImage::control_blocks)) {
            let numbers = |name: &str| -> Result<Vec<f32>> {
                Ok(tensor(&format!("{block}.{name}"))?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect())
            };
            bound = bound.max(SingleBlock::klein(128, false).score_bound(&numbers("attention.norm_q.weight")?, &numbers("attention.norm_k.weight")?));
        }
        let (prompts, batch) = if adapter.is_some() { ([prompts[1], 0], 1) } else { (prompts, 2) };
        let model = ZImage {
            prompts,
            img,
            batch,
            bounded: bound < SingleBlock::BOUNDED_UNDER,
            sampling: Some(steps),
            products,
            int8_scores: products.int8_scores(),
            second_layer: products.outliers(gpu.caps.coop_f8),
            control,
        };
        let plan = model.plan();
        let prompt_calls = ZImage::prompt_calls(&plan);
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
        if let Some(adapter) = adapter {
            merge(gpu, &held, adapter)?;
        }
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

    /// The control's picture on the card (`inputs::control_tokens`), for every sampling from then on.
    pub fn controlled(&self, tokens: &[u8]) -> Result<()> {
        self.held.gpu.fill(&self.held, "control", tokens)
    }

    /// A guided sampling from `noise` (16 channels of `2 rows` x `2 cols` latent pixels, channel by channel) with
    /// the empty prompt's states and the prompt's (`TextEncoder::z_image`), `guidance` past the prompt's
    /// prediction. The latents it ends with, laid out as the noise.
    pub fn sample(&self, states: [&[u8]; 2], noise: &[f32], guidance: f32) -> Result<Sampled> {
        let (gpu, loaded, start) = (self.held.gpu, &*self.held, Instant::now());
        let (height, width) = (2 * self.rows, 2 * self.cols);
        let sigmas = self.schedule(self.steps);
        let x = self.given(states, noise, &sigmas[..self.steps as usize])?;
        gpu.fill(loaded, "steps", &ZImage::steps(&sigmas, guidance))?;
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

    /// The noise levels of a sampling in so many steps, from 1 to 0: moved towards the noise by the model's shift, or
    /// the distillation adapter's.
    pub fn schedule(&self, steps: u32) -> Vec<f64> {
        ZImage::schedule(steps, if self.model.batch == 1 { 3.0 } else { SHIFT })
    }

    /// What every pass of a sampling reads, put on the card: the prompts' states and each noise level's vector. The
    /// noise as the model's tokens.
    fn given(&self, states: [&[u8]; 2], noise: &[f32], levels: &[f64]) -> Result<Vec<f32>> {
        let (gpu, loaded, height, width) = (self.held.gpu, &*self.held, 2 * self.rows, 2 * self.cols);
        ensure!(noise.len() == (ZImage::CHANNELS * height * width) as usize, "the noise is not 16 channels of {height} x {width}");
        let states = if self.model.batch == 1 { [states[1], &[][..]] } else { states };
        gpu.fill(loaded, "context", &self.model.context(&states))?;
        gpu.fill(loaded, "vec", &vectors(levels, self.steps, |s| self.time.vec(s)))?;
        Ok(ZImage::pack(noise, height, width))
    }

    /// The same by any sampler: `moves` (`Sampler::moves` of a `schedule`), of as many calls as the steps the
    /// transformer was laid out for or fewer. `fresh` draws a call's noise where the sampler asks for one, laid out
    /// as the noise; `kept` is what is kept of a picture, laid out as the noise too, if any; `cache` skips the calls it can.
    #[allow(clippy::too_many_arguments)]
    pub fn walk(
        &self,
        states: [&[u8]; 2],
        noise: &[f32],
        moves: &[Move],
        guidance: f32,
        kept: Option<&Kept>,
        mut cache: Option<&mut StepCache>,
        mut fresh: impl FnMut(usize) -> Vec<f32>,
    ) -> Result<Sampled> {
        let (start, levels) = (Instant::now(), moves.iter().map(|m| m.sigma).collect::<Vec<_>>());
        ensure!(!moves.is_empty() && moves.len() <= self.steps as usize, "the transformer is laid out for {} calls, not {}", self.steps, moves.len());
        let (height, width) = (2 * self.rows, 2 * self.cols);
        let x = self.given(states, noise, &levels)?;
        self.held.gpu.run_plan(&self.held, 0..self.prompt_calls, 1)?;
        // (The model predicts the picture less the noise: the velocity's opposite.)
        let mut passes = Passes::new(&self.held, self.prompt_calls, &[("vec", ZImage::VEC_STEP)], (-1.0, 1.0 + guidance))?;
        let kept = kept.map(|k| k.laid_out(|v| ZImage::pack(v, height, width)));
        let velocity = |call: usize, x: &[f32]| passes.keeping(kept.as_ref(), cache.as_deref_mut(), call, moves[call].sigma, x);
        let tokens = sampler::walk(moves, x, velocity, |call| ZImage::pack(&fresh(call), height, width))?;
        Ok(passes.sampled(ZImage::unpack(&tokens, height, width), start, self.step_flops))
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

/// Merge the rank-128 Z-Image distillation adapter into the resident weights.
/// The q,k,v and gate,up matrices occupy consecutive regions of one buffer.
fn merge(gpu: &Gpu, held: &Held<'_>, adapter: &WeightFile) -> Result<()> {
    use diffuse_spirv::{
        Elem,
        gemm::{Gemm, Plus, Tiling},
    };
    use diffuse_weights::Dtype;
    const R: u32 = 128;
    let (a, b) = (gpu.buffer(2 * 10240 * R as u64)?, gpu.buffer(2 * 10240 * R as u64)?);
    let mut kernels = std::collections::HashMap::new();
    let mut matched = 0;
    for space in held.plan.buffers.iter().filter(|s| s.kind == Kind::Weight) {
        let mut offset = 0;
        for name in space.tensors() {
            let Some(base) = name.strip_suffix(".weight") else { continue };
            let prefix = format!("diffusion_model.{base}");
            let (n, k) = if base.ends_with("feed_forward.w2") {
                (3840, 10240)
            } else if base.ends_with("feed_forward.w1") || base.ends_with("feed_forward.w3") {
                (10240, 3840)
            } else if ["attention.to_q", "attention.to_k", "attention.to_v"].iter().any(|s| base.ends_with(s)) {
                (3840, 3840)
            } else {
                continue;
            };
            let read = |field: &str, shape: &[u64]| -> Result<&[u8]> {
                let key = format!("{prefix}.{field}");
                ensure!(adapter.get(&key).is_some_and(|t| t.dtype == Dtype::BF16 && t.shape == shape), "invalid Z-Image adapter tensor {key}");
                adapter.bytes(&key)
            };
            let alpha = read("alpha", &[])?;
            ensure!(from_bf16(u16::from_le_bytes([alpha[0], alpha[1]])) == R as f32, "expected rank-128 adapter with alpha 128");
            let up = read("lora_up.weight", &[n as u64, R as u64])?;
            let down = read("lora_down.weight", &[R as u64, k as u64])?;
            let mut transposed = vec![0; down.len()];
            for (j, pair) in transposed.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let at = 2 * ((j % R as usize) * k as usize + j / R as usize);
                pair.copy_from_slice(&down[at..at + 2]);
            }
            gpu.upload(&a, 0, up)?;
            gpu.upload(&b, 0, &transposed)?;
            let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(n, k, R, Elem::Bf16, Tiling::workgroup(128, 128, 128, 64)) };
            if let std::collections::hash_map::Entry::Vacant(slot) = kernels.entry((n, k)) {
                slot.insert(gpu.pipeline(&g.kernel())?);
            }
            let target = held.buffer(&space.name)?;
            let len = 2 * n as u64 * k as u64;
            ensure!(offset + len <= space.bytes, "bad adapter range");
            gpu.run(
                &[diffuse_vk::Step {
                    pipeline: &kernels[&(n, k)],
                    buffers: &[&a, &b, target, target],
                    groups: g.groups(),
                    offsets: &[0, 0, offset, offset],
                    beside: false,
                }],
                1,
            )?;
            matched += 1;
            offset += len;
        }
    }
    ensure!(matched == 204 && adapter.tensors().len() == matched * 3, "incomplete Z-Image adapter");
    gpu.free(a);
    gpu.free(b);
    for (_, kernel) in kernels {
        gpu.free_pipeline(kernel)
    }
    Ok(())
}
