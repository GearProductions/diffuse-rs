//! Qwen-Image-Edit (2509 and 2511) on the card: the text encoder (Qwen2.5-VL-7B, a prompt read with its
//! picture), the transformer's pass and the modulation of a sampling's levels, and how the pipeline
//! (`QwenImageEditPlusPipeline`) sizes and prepares its pictures.

use crate::klein::{Held, Loading};
use crate::load::{self, Packed};
use crate::qwen_image::{CONTEXT, Modulation, QwenImage};
use crate::qwen25vl::{self, Language, Vision};
use crate::resample::{Filter, resize};
use anyhow::{Context as _, Result, ensure};
use diffuse_text::Tokenizer;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::path::Path;
use std::time::{Duration, Instant};

/// The picture the text encoder reads is resized to about this many pixels, the one the autoencoder encodes and
/// the result to about this many (`CONDITION_IMAGE_SIZE`, `VAE_IMAGE_SIZE`).
pub const CONDITION_AREA: f64 = 384.0 * 384.0;
pub const PICTURE_AREA: f64 = 1024.0 * 1024.0;
/// The prompt's template, and the tokens of it the transformer does not read (the system's part).
pub const TEMPLATE: [&str; 2] = [
    "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n",
    "<|im_end|>\n<|im_start|>assistant\n",
];
pub const DROPPED: usize = 64;
/// What stands for a picture in the prompt, before its tokens are counted.
pub const PICTURE: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// A size of about `area` pixels with the picture's ratio of width to height, each side a multiple of 32
/// (`calculate_dimensions`): (width, height).
pub fn sized(area: f64, width: u32, height: u32) -> (u32, u32) {
    let ratio = width as f64 / height as f64;
    let w = (area * ratio).sqrt();
    let h = w / ratio;
    // (Python's `round`: halves to even.)
    let round = |v: f64| {
        let r = v.round();
        if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - 1.0 } else { r }
    };
    ((round(w / 32.0) * 32.0) as u32, (round(h / 32.0) * 32.0) as u32)
}

/// The size the vision tower reads a picture at (`smart_resize`): each side the nearest multiple of 28, the whole
/// kept between 56 x 56 and 12 845 056 pixels. (height, width).
pub fn vision_size(height: u32, width: u32) -> (u32, u32) {
    let factor = 28.0;
    let (h, w) = (height as f64, width as f64);
    let round = |v: f64| {
        let r = v.round();
        if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - 1.0 } else { r }
    };
    let (mut hb, mut wb) = (round(h / factor) * factor, round(w / factor) * factor);
    let (least, most) = (56.0 * 56.0, 12_845_056.0);
    if hb * wb > most {
        let beta = (h * w / most).sqrt();
        hb = factor.max((h / beta / factor).floor() * factor);
        wb = factor.max((w / beta / factor).floor() * factor);
    } else if hb * wb < least {
        let beta = (least / (h * w)).sqrt();
        hb = (h * beta / factor).ceil() * factor;
        wb = (w * beta / factor).ceil() * factor;
    }
    (hb as u32, wb as u32)
}

/// What the vision tower reads of a picture (8-bit red, green and blue, `height` x `width`): resized to the
/// condition's size (Lanczos, as the pipeline resizes it), then to the tower's (bicubic, as the processor does),
/// normalised by CLIP's statistics; three planes. With the tower that reads them.
pub fn vision_picture(rgb: &[u8], height: u32, width: u32) -> (Vision, Vec<f32>) {
    let (cw, ch) = sized(CONDITION_AREA, width, height);
    let condition = resize(rgb, height, width, 3, ch, cw, Filter::Lanczos);
    let (vh, vw) = vision_size(ch, cw);
    let seen = resize(&condition, ch, cw, 3, vh, vw, Filter::Bicubic);
    let pixels = (vh * vw) as usize;
    let mut planes = vec![0f32; 3 * pixels];
    for (i, px) in seen.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            // (The processor: rescaled, then normalised, in floats.)
            planes[c * pixels + i] = (px[c] as f32 * (1.0 / 255.0) - qwen25vl::MEAN[c]) / qwen25vl::STD[c];
        }
    }
    (Vision { rows: vh / qwen25vl::PATCH, cols: vw / qwen25vl::PATCH }, planes)
}

/// The prompt's tokens with a picture of `merged` patches (rows, columns) in it, in the template.
pub fn prompt_ids(tokenizer: &Tokenizer, prompt: &str, merged: (u32, u32)) -> Vec<u32> {
    let text = format!("{}Picture 1: {PICTURE}{prompt}{}", TEMPLATE[0], TEMPLATE[1]);
    let mut ids = Vec::new();
    for id in tokenizer.encode(&text) {
        if id == qwen25vl::IMAGE_PAD {
            ids.extend(std::iter::repeat_n(id, (merged.0 * merged.1) as usize));
        } else {
            ids.push(id);
        }
    }
    ids
}

/// The text encoder on the card: the vision tower for one picture's size and the language model, in bf16.
pub struct TextEncoder<'a> {
    vision: Held<'a>,
    language: Held<'a>,
    tokens: u32,
    files: Vec<WeightFile>,
    pub tokenizer: Tokenizer,
    pub tower: Vision,
    pub loading: Duration,
}

impl<'a> TextEncoder<'a> {
    /// `folder` is the model's (its `text_encoder` and `tokenizer` folders are read).
    pub fn load(gpu: &'a Gpu, folder: &Path, tower: Vision, threads: usize) -> Result<Self> {
        let start = Instant::now();
        let files = load::opened(&folder.join("text_encoder"))?;
        let tokenizer = Tokenizer::from_files(
            &folder.join("tokenizer").join("vocab.json"),
            &folder.join("tokenizer").join("merges.txt"),
            &folder.join("tokenizer").join("tokenizer_config.json"),
        )?;
        let vision = Held::new(gpu, tower.plan())?;
        qwen25vl::vision_weights(gpu, &vision, &files)?;
        let tokens = 256;
        let language = Held::new(gpu, Language { tokens }.plan())?;
        load::weights_from(gpu, &language, &files, threads)?;
        Ok(TextEncoder { vision, language, tokens, files, tokenizer, tower, loading: start.elapsed() })
    }

    /// The picture as the language model reads it: a merged patch's 3584 numbers (bf16) each, row after row.
    pub fn picture(&self, planes: &[f32]) -> Result<Vec<u8>> {
        let (gpu, held) = (self.vision.gpu, &*self.vision);
        gpu.fill(held, "patches", &self.tower.given(planes))?;
        let turns: Vec<u8> = self.tower.turns().iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(held, "turns", &turns)?;
        gpu.run_plan(held, 0..held.plan.calls.len(), 1)?;
        Ok(self.tower.in_order(&gpu.read(held, "merged")?))
    }

    /// The vision plan's calls' labels, and a buffer of it after its first `calls` calls: for checks.
    pub fn vision_calls(&self) -> Vec<String> {
        self.vision.plan.calls.iter().map(|c| c.label.clone()).collect()
    }
    pub fn picture_to(&self, planes: &[f32], calls: usize, buffer: &str) -> Result<Vec<u8>> {
        let (gpu, held) = (self.vision.gpu, &*self.vision);
        gpu.fill(held, "patches", &self.tower.given(planes))?;
        let turns: Vec<u8> = self.tower.turns().iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(held, "turns", &turns)?;
        gpu.run_plan(held, 0..calls, 1)?;
        gpu.read(held, buffer)
    }

    /// The language model's last states (tokens x 3584, bf16) of a prompt's `ids` with the picture's rows
    /// (`picture`) in place of its tokens.
    pub fn states(&mut self, ids: &[u32], picture: &[u8]) -> Result<Vec<u8>> {
        let gpu = self.language.gpu;
        let tokens = (ids.len() as u32).next_multiple_of(128);
        if tokens != self.tokens {
            self.language.replan(Language { tokens }.plan(), |space| space.kind == diffuse_spirv::plan::Kind::Weight)?;
            self.tokens = tokens;
        }
        let table_file =
            self.files.iter().find(|f| f.get("model.embed_tokens.weight").is_some()).context("the text encoder has no embedding table")?;
        let table = table_file.bytes("model.embed_tokens.weight")?;
        let row = qwen25vl::WIDTH as usize * 2;
        let mut embeddings = vec![0u8; tokens as usize * row];
        let mut pictures = picture.chunks_exact(row);
        for (n, id) in ids.iter().enumerate() {
            let from = if *id == qwen25vl::IMAGE_PAD {
                pictures.next().context("more picture tokens than the picture's rows")?
            } else {
                &table[*id as usize * row..][..row]
            };
            embeddings[n * row..][..row].copy_from_slice(from);
        }
        let merged = self.tower.merged();
        let places = qwen25vl::positions(ids, &[merged])?;
        let turns: Vec<u8> = qwen25vl::turns(&places, tokens).iter().flat_map(|v| v.to_le_bytes()).collect();
        let held = &*self.language;
        gpu.fill(held, "embeddings", &embeddings)?;
        gpu.fill(held, "turns", &turns)?;
        gpu.fill(held, "prompt", &(ids.len() as u32).to_le_bytes())?;
        gpu.run_plan(held, 0..held.plan.calls.len(), 1)?;
        let mut states = gpu.read(held, "states")?;
        states.truncate(ids.len() * row);
        Ok(states)
    }

    /// What the transformer reads of a prompt (its states past the template's system part).
    pub fn context(&mut self, prompt: &str, picture: &[u8]) -> Result<Vec<u8>> {
        let ids = prompt_ids(&self.tokenizer, prompt, self.tower.merged());
        let states = self.states(&ids, picture)?;
        Ok(states[DROPPED * qwen25vl::WIDTH as usize * 2..].to_vec())
    }
}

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
