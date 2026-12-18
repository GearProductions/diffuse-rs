//! Qwen-Image-Edit (2509 and 2511) on the card: the transformer's pass and the modulation of a sampling's levels.

use crate::klein::{Held, Loading};
use crate::load::{self, Packed};
use crate::qwen_image::{CONTEXT, Modulation, QwenImage};
use anyhow::{Result, ensure};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::{Duration, Instant};

/// The vectors of every block for each of `sigmas` (`Modulation`'s `table`, a level a row), made by the
/// modulation's plan with its weights on the card only while it runs.
pub fn modulation(gpu: &Gpu, files: &[WeightFile], sigmas: &[f32], threads: usize) -> Result<Vec<u8>> {
    let held = Held::new(gpu, Modulation { levels: sigmas.len() as u32 }.plan())?;
    load::weights_from(gpu, &held, files, threads)?;
    gpu.fill(&held, "time.input", &Modulation::time_input(sigmas))?;
    gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
    gpu.read(&held, "table")
}

/// The transformer on the card for one size, its products in 8 bits as `model.group` says.
pub struct Transformer<'a> {
    held: Held<'a>,
    pub model: QwenImage,
    pub loading: Loading,
    /// Bytes of weights on the card, and how the 8-bit ones were made.
    pub weights: u64,
    pub packed: Packed,
}

impl<'a> Transformer<'a> {
    pub fn load(gpu: &'a Gpu, files: &[WeightFile], model: QwenImage, threads: usize) -> Result<Self> {
        let start = Instant::now();
        let held = Held::new(gpu, model.plan())?;
        let filled = load::weights_from(gpu, &held, files, threads)?;
        let (sent, packed) = load::packed(gpu, &held, files, model.group, threads)?;
        let turns: Vec<u8> = model.turns().iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&held, "turns", &turns)?;
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        Ok(Transformer { held, model, loading, weights: filled.bytes + sent, packed })
    }

    /// One pass: `latents` (the noise's tokens then the picture's, x 64 bf16), a prompt's states (`text` rows x
    /// 3584 bf16) and the step's `mods` (`QwenImage::mods`). The velocity of the noise's tokens, and the time.
    pub fn pass(&self, latents: &[u8], context: &[u8], mods: &[u8]) -> Result<(Vec<u8>, Duration)> {
        let (gpu, held, m) = (self.held.gpu, &*self.held, self.model);
        let row = CONTEXT as usize * 2;
        ensure!(context.len().is_multiple_of(row), "a prompt's states are rows of 3584 bf16");
        let text = (context.len() / row) as u32;
        ensure!(text <= m.text, "a prompt of {text} tokens, the transformer is laid out for {}", m.text);
        let mut padded = context.to_vec();
        padded.resize(m.text as usize * row, 0);
        gpu.fill(held, "latents", latents)?;
        gpu.fill(held, "context", &padded)?;
        gpu.fill(held, "counts", &m.counts(text))?;
        gpu.fill(held, "mods", mods)?;
        let took = gpu.run_plan(held, 0..held.plan.calls.len(), 1)?;
        Ok((gpu.read(held, "velocity")?, took))
    }
}
