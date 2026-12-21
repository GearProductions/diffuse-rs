//! Qwen-Image-Edit (2509 and 2511) on the card: the text encoder (Qwen2.5-VL-7B, a prompt read with its
//! picture), the transformer's pass and the modulation of a sampling's levels, and how the pipeline
//! (`QwenImageEditPlusPipeline`) sizes and prepares its pictures.

use crate::inputs::{self, Picture};
use crate::klein::{Held, Loading};
use crate::load::{self, Packed};
use crate::qwen_image::{CONTEXT, Modulation, QwenImage};
use crate::qwen25vl::{self, Language, Vision};
use crate::resample::{Filter, resize};
use crate::step_cache::StepCache;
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

/// The prompt's tokens with pictures of `merged` patches (rows, columns) before it, in the template.
pub fn prompt_ids(tokenizer: &Tokenizer, prompt: &str, merged: &[(u32, u32)]) -> Vec<u32> {
    let pictures: String = (1..=merged.len()).map(|n| format!("Picture {n}: {PICTURE}")).collect();
    let text = format!("{}{pictures}{prompt}{}", TEMPLATE[0], TEMPLATE[1]);
    let (mut ids, mut merged) = (Vec::new(), merged.iter());
    for id in tokenizer.encode(&text) {
        if let Some(merged) = (id == qwen25vl::IMAGE_PAD).then(|| merged.next()).flatten() {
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
    /// The merged patches (rows, columns) of each picture the prompts are read with: `tower`'s, or `pictures`'.
    seen: Vec<(u32, u32)>,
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
        // (Layers the card cannot hold with the rest, the vision tower's included, are streamed onto it as each
        // prompt comes to them; chosen so that a prompt of 2048 tokens with the picture's fits too.)
        let later = [Language { tokens: 2048 }.plan()];
        let language = Held::streamed_for(gpu, Language { tokens }.plan(), "model.layers.", &later)?;
        load::weights_from(gpu, &language, &files, threads)?;
        Ok(TextEncoder { vision, language, tokens, files, tokenizer, tower, seen: vec![tower.merged()], loading: start.elapsed() })
    }

    /// How many of the language model's layers are streamed from the machine's memory, and their bytes.
    pub fn streamed(&self) -> (usize, u64) {
        self.language.streamed()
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

    /// Several pictures' rows, one picture's after another, the tower laid out again for each size (`vision_picture`): the
    /// prompts are then read with them.
    pub fn pictures(&mut self, given: &[(Vision, Vec<f32>)]) -> Result<Vec<u8>> {
        let mut rows = Vec::new();
        for (tower, planes) in given {
            if (tower.rows, tower.cols) != (self.tower.rows, self.tower.cols) {
                self.vision.replan(tower.plan(), |space| space.kind == diffuse_spirv::plan::Kind::Weight)?;
                self.tower = *tower;
            }
            rows.extend(self.picture(planes)?);
        }
        self.seen = given.iter().map(|(tower, _)| tower.merged()).collect();
        Ok(rows)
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
        let places = qwen25vl::positions(ids, &self.seen)?;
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
        let ids = prompt_ids(&self.tokenizer, prompt, &self.seen);
        let states = self.states(&ids, picture)?;
        Ok(states[DROPPED * qwen25vl::WIDTH as usize * 2..].to_vec())
    }
}

/// The vectors of every block for each of `sigmas` (`Modulation`'s `table`, a level a row), made by the
/// modulation's plan with its weights on the card only while it runs.
pub fn modulation(gpu: &Gpu, files: &[WeightFile], sigmas: &[f32], threads: usize) -> Result<Vec<u8>> {
    // (Every block's modulation layers in bf16, 13.6 GB: those the card cannot hold are streamed.)
    let held = Held::streamed(gpu, Modulation { levels: sigmas.len() as u32 }.plan(), "transformer_blocks.")?;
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
        // (Blocks the card cannot hold with the rest are streamed onto it as each pass comes to them.)
        let held = Held::streamed(gpu, model.plan(), "transformer_blocks.")?;
        let filled = load::weights_from(gpu, &held, files, threads)?;
        let (sent, packed) = load::packed(gpu, &held, files, model.group, threads)?;
        let turns: Vec<u8> = model.turns().iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&held, "turns", &turns)?;
        if model.zero_picture {
            // (The noise's tokens at the step's level, the picture's at none.)
            let level = |row: u32| u32::from(row >= model.noise_tokens());
            gpu.fill(&held, "levels", &(0..model.image_tokens()).flat_map(|row| level(row).to_le_bytes()).collect::<Vec<u8>>())?;
        }
        let loading = Loading { ready: start.elapsed(), compiling: held.compiling, weights: filled.took };
        Ok(Transformer { held, model, loading, weights: filled.bytes + sent, packed })
    }

    /// How many of its blocks are streamed from the machine's memory, and their bytes.
    pub fn streamed(&self) -> (usize, u64) {
        self.held.streamed()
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

/// The sampling's noise levels (`FlowMatchEulerDiscreteScheduler` as the pipeline sets it): `steps` from 1 down to
/// `1 / steps`, shifted by `mu` (from the noise's token count, 256 to 8192 tokens taking 0.5 to 0.9) on the
/// exponential curve, stretched so the last is 0.02, then 0.
pub fn sigmas(steps: u32, tokens: u32) -> Vec<f32> {
    let (base_len, max_len, base_shift, max_shift, terminal) = (256.0, 8192.0, 0.5, 0.9, 0.02);
    let m = (max_shift - base_shift) / (max_len - base_len);
    let mu: f64 = tokens as f64 * m + (base_shift - m * base_len);
    let n = steps as usize;
    let linear: Vec<f64> = (0..n).map(|i| if n == 1 { 1.0 } else { 1.0 + (1.0 / n as f64 - 1.0) * i as f64 / (n - 1) as f64 }).collect();
    let shifted: Vec<f64> = linear.iter().map(|t| mu.exp() / (mu.exp() + (1.0 / t - 1.0))).collect();
    let scale = (1.0 - shifted[n - 1]) / (1.0 - terminal);
    let mut out: Vec<f32> = shifted.iter().map(|s| (1.0 - (1.0 - s) / scale) as f32).collect();
    out.push(0.0);
    out
}

/// `steps` levels from 1 down to `1 / steps`, moved towards the noise by `shift` whatever the size, then 0: what the
/// Lightning LoRAs are distilled for (`base_shift` and `max_shift` both `ln 3`, no `shift_terminal`).
pub fn shifted(steps: u32, shift: f64) -> Vec<f32> {
    let level = |i: u32| (steps - i) as f64 / steps as f64;
    (0..steps).map(|i| (shift * level(i) / (1.0 + (shift - 1.0) * level(i))) as f32).chain([0.0]).collect()
}

/// What an edit is asked for.
#[derive(Clone)]
pub struct EditRequest<'a> {
    /// The picture: 8-bit red, green and blue, `height` x `width`.
    pub picture: &'a [u8],
    pub height: u32,
    pub width: u32,
    /// Pictures beside it, for the prompt to speak of ("the lamp of picture 2"): up to two, at their own sizes.
    pub more: &'a [Picture],
    /// Where the picture is made anew, a number from 0 to 1 for each of its pixels; the rest is kept as it is, but for the
    /// scaling to the result's size. By default everywhere.
    pub mask: Option<&'a [f32]>,
    pub prompt: &'a str,
    /// The prompt guided away from (the model's card: a space).
    pub negative: &'a str,
    pub steps: u32,
    /// True classifier-free guidance's scale (1: none, one pass a step).
    pub cfg: f32,
    pub seed: u64,
    /// The result's width and height (multiples of 16); by default the picture's ratio at about 1024 x 1024.
    pub size: Option<(u32, u32)>,
    /// Numbers of the transformer's 8-bit weights that share a scale.
    pub group: u32,
    /// The starting noise (tokens x 64), in place of the seed's: for checks against a reference.
    pub noise: Option<Vec<f32>>,
    /// The prompts' states (tokens x 3584, bf16) in place of the text encoder's, the negative's too when guided:
    /// for checks of the sampling alone.
    pub contexts: Option<(Vec<u8>, Option<Vec<u8>>)>,
    /// LoRAs of the transformer, merged into it as it loads.
    pub loras: &'a [crate::lora::Lora],
    /// The noise levels' shift, the same for every size and with no last level but 0 (the Lightning LoRAs': 3); by
    /// default the pipeline's, which grows with the size.
    pub shift: Option<f64>,
    pub sampler: crate::sampler::Sampler,
    /// Steps whose result is expected to be what the last ones say it will be are skipped, up to this threshold
    /// (`step_cache`); by default none.
    pub cache: Option<f64>,
}

/// An edit's result: 8-bit red, green and blue, and what each stage took.
pub struct Edited {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub stages: Vec<(String, Duration)>,
    /// The latents the sampling ended with (tokens x 64, normalised), for checks.
    pub latents: Vec<f32>,
    /// What the transformer read of the prompt and of the negative prompt, for checks.
    pub contexts: (Vec<u8>, Option<Vec<u8>>),
    /// What each LoRA changed.
    pub merged: Vec<crate::lora::Merged>,
    /// The model's calls that were skipped, by their places.
    pub skipped: Vec<usize>,
}

/// An edit of a picture with Qwen-Image-Edit (the model's folder as `diffusers` lays it out: `text_encoder`,
/// `tokenizer`, `vae`; the transformer's folder, 2511's or 2509's, apart): the picture encoded, the prompts read
/// with it, the noise sampled with the picture's tokens beside it, the result decoded. One stage's model is on the
/// card at a time.
pub fn edit(gpu: &Gpu, folder: &Path, transformer: &Path, request: &EditRequest, threads: usize) -> Result<Edited> {
    let mut stages = Vec::new();
    let (h, w) = (request.height, request.width);
    let (vw, vh) = sized(PICTURE_AREA, w, h);
    let (ow, oh) = request.size.unwrap_or((vw, vh));
    ensure!(ow.is_multiple_of(16) && oh.is_multiple_of(16), "the result's sides are multiples of 16");
    let config = std::fs::read_to_string(transformer.join("config.json")).context("the model's transformer has no config.json")?;
    // 2511 says `"zero_cond_t": true`; 2509 has no such key.
    let zero_picture = config.split_whitespace().collect::<String>().contains("\"zero_cond_t\":true");

    // The picture as the autoencoder reads it: Lanczos to its size, -1 to 1; its latents.
    let begun = Instant::now();
    let vae_file = WeightFile::open(folder.join("vae").join("diffusion_pytorch_model.safetensors"))?;
    ensure!(request.more.len() < QwenImage::PICTURES, "an edit reads at most {} pictures", QwenImage::PICTURES);
    ensure!(request.mask.is_none() || (ow, oh) == (vw, vh), "a mask keeps the picture's size: {vw} x {vh}");
    let resized = resize(request.picture, h, w, 3, vh, vw, Filter::Lanczos);
    let encoded = |resized: &[u8], width: u32, height: u32| -> Result<Vec<f32>> {
        let encoder = crate::qwen_vae::Encoder { height, width };
        let held = Held::new(gpu, encoder.plan())?;
        crate::qwen_vae::weights(gpu, &held, &vae_file)?;
        let given: Vec<f32> = resized.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
        gpu.fill(&held, "picture", &encoder.given(&given))?;
        gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
        Ok(encoder.tokens(&gpu.read(&held, "latents")?))
    };
    let mut picture_tokens = encoded(&resized, vw, vh)?;
    let mut grids = [(vh / 16, vw / 16), (0, 0), (0, 0)];
    for (n, picture) in request.more.iter().enumerate() {
        let (vw, vh) = sized(PICTURE_AREA, picture.width, picture.height);
        let resized = resize(&picture.rgb, picture.height, picture.width, 3, vh, vw, Filter::Lanczos);
        picture_tokens.extend(encoded(&resized, vw, vh)?);
        grids[n + 1] = (vh / 16, vw / 16);
    }
    let what = if request.more.is_empty() { "the picture" } else { "the pictures" };
    stages.push((format!("{what} encoded"), begun.elapsed()));

    // The prompts, read with the picture.
    let begun = Instant::now();
    let seen: Vec<(Vision, Vec<f32>)> = std::iter::once(vision_picture(request.picture, h, w))
        .chain(request.more.iter().map(|p| vision_picture(&p.rgb, p.height, p.width)))
        .collect();
    let guided = request.cfg > 1.0;
    let mut streamed = 0;
    let (context, negative) = if let Some(given) = &request.contexts {
        given.clone()
    } else {
        let mut text = TextEncoder::load(gpu, folder, seen[0].0, threads)?;
        streamed = text.streamed().0;
        let picture = text.pictures(&seen)?;
        let context = text.context(request.prompt, &picture)?;
        let negative = if guided { Some(text.context(request.negative, &picture)?) } else { None };
        (context, negative)
    };
    let streaming = if streamed > 0 { format!(" ({streamed} of the encoder's layers streamed from the machine's memory)") } else { String::new() };
    stages.push((format!("the prompts read{streaming}"), begun.elapsed()));

    // Every step's modulation, and timestep 0's for the picture's tokens (2511).
    let begun = Instant::now();
    let mut files = load::opened(transformer)?;
    let merged = crate::lora::merge(&mut files, request.loras)?;
    let noise_grid = (oh / 16, ow / 16);
    let levels = match request.shift {
        Some(shift) => shifted(request.steps, shift),
        None => sigmas(request.steps, noise_grid.0 * noise_grid.1),
    };
    // (Each call's level, and 0 last.)
    let moves = request.sampler.moves(&levels.iter().map(|l| *l as f64).collect::<Vec<_>>());
    let mut cache = request.cache.map(|threshold| StepCache::of(threshold, &moves)).transpose()?;
    let mut wanted: Vec<f32> = moves.iter().map(|m| m.sigma as f32).collect();
    wanted.push(0.0);
    let table = modulation(gpu, &files, &wanted, threads)?;
    stages.push(("the modulation".to_string(), begun.elapsed()));

    let begun = Instant::now();
    let row = CONTEXT as usize * 2;
    let text = (context.len() / row).max(negative.as_ref().map_or(0, |n| n.len() / row)) as u32;
    let model = QwenImage { noise: noise_grid, pictures: grids, text, group: request.group, zero_picture };
    let transformer = Transformer::load(gpu, &files, model, threads)?;
    let weights = transformer.weights;
    let (streamed, streamed_bytes) = transformer.streamed();
    let streaming = if streamed > 0 {
        format!(", {streamed} blocks of it, {:.1} GB, streamed from the machine's memory", streamed_bytes as f64 / 1e9)
    } else {
        String::new()
    };
    stages.push((format!("the transformer loaded ({:.1} GB{streaming})", weights as f64 / 1e9), begun.elapsed()));

    let begun = Instant::now();
    let tokens = model.noise_tokens() as usize;
    let numbers = tokens * crate::qwen_image::LATENT as usize;
    let mut latents: Vec<f32> = match &request.noise {
        Some(noise) => {
            ensure!(noise.len() == numbers, "the noise given is {} numbers, the result's {numbers}", noise.len());
            noise.clone()
        }
        None => {
            use crate::ltx_pipeline::Noise;
            let drawn = crate::ltx_pipeline::Gaussian::new(request.seed).draw(numbers);
            drawn.as_chunks::<2>().0.iter().map(|b| crate::flux2::from_bf16(u16::from_le_bytes(*b))).collect()
        }
    };
    let bf = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| crate::flux2::to_bf16(*x).to_le_bytes()).collect() };
    let floats = |b: &[u8]| -> Vec<f32> { b.as_chunks::<2>().0.iter().map(|x| crate::flux2::from_bf16(u16::from_le_bytes(*x))).collect() };
    let picture_bytes = bf(&picture_tokens);
    let zero = moves.len();
    let passed = |call: usize, latents: &[f32]| -> Result<Vec<f32>> {
        let mods = QwenImage::mods(&table, call, zero);
        let mut given = bf(latents);
        given.extend_from_slice(&picture_bytes);
        let (cond, _) = transformer.pass(&given, &context, &mods)?;
        let cond = floats(&cond);
        Ok(match &negative {
            Some(negative) => {
                let (neg, _) = transformer.pass(&given, negative, &mods)?;
                let neg = floats(&neg);
                // True CFG, then each token's vector rescaled to the guided prediction's length.
                let mut out = vec![0f32; numbers];
                let width = crate::qwen_image::LATENT as usize;
                for t in 0..tokens {
                    let (c, n) = (&cond[t * width..][..width], &neg[t * width..][..width]);
                    let comb: Vec<f32> = c.iter().zip(n).map(|(c, n)| n + request.cfg * (c - n)).collect();
                    let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let by = length(c) / length(&comb).max(1e-12);
                    for (o, v) in out[t * width..][..width].iter_mut().zip(&comb) {
                        *o = v * by;
                    }
                }
                out
            }
            None => cond,
        })
    };
    let mut velocity = |call: usize, latents: &[f32]| match &mut cache {
        Some(cache) => cache.velocity(latents, |latents| passed(call, latents)),
        None => passed(call, latents),
    };
    // (The mask at the result's size, by its pixels and by its tokens.)
    let mask = request.mask.map(|mask| {
        let bytes: Vec<u8> = mask.iter().flat_map(|m| [(m * 255.0).round() as u8; 3]).collect();
        Picture { rgb: resize(&bytes, h, w, 3, vh, vw, Filter::Bicubic), width: vw, height: vh }.mask()
    });
    if let Some(mask) = &mask {
        let width = crate::qwen_image::LATENT as usize;
        let kept = crate::sampler::Kept {
            latents: picture_tokens[..numbers].to_vec(),
            noise: latents.clone(),
            mask: inputs::squares(mask, vw, 16).iter().flat_map(|m| std::iter::repeat_n(*m, width)).collect(),
        };
        let keeping = |call: usize, x: &[f32]| kept.velocity(moves[call].sigma, x, |x| velocity(call, x));
        latents = crate::sampler::walk(&moves, latents, keeping, |call| crate::sampler::fresh(request.seed, call, numbers))?;
    } else if request.sampler == crate::sampler::Sampler::Euler {
        for step in 0..request.steps as usize {
            let (dt, velocity) = (levels[step + 1] - levels[step], velocity(step, &latents)?);
            latents.iter_mut().zip(&velocity).for_each(|(x, v)| *x += dt * v);
        }
    } else {
        latents = crate::sampler::walk(&moves, latents, velocity, |call| crate::sampler::fresh(request.seed, call, numbers))?;
    }
    let skipped = cache.map_or(Vec::new(), |cache| cache.skipped().to_vec());
    let passes = (moves.len() - skipped.len()) * if guided { 2 } else { 1 };
    stages.push((format!("{} steps ({passes} passes)", request.steps), begun.elapsed()));
    drop(transformer);

    let begun = Instant::now();
    let decoder = crate::qwen_vae::Decoder { rows: oh / 16, cols: ow / 16 };
    let mut rgb = {
        let held = Held::new(gpu, decoder.plan())?;
        crate::qwen_vae::weights(gpu, &held, &vae_file)?;
        gpu.fill(&held, "tokens", &latents.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
        decoder.rgb(&gpu.read(&held, "picture")?)
    };
    if let Some(mask) = &mask {
        Picture { rgb: resized, width: vw, height: vh }.under(&mut rgb, mask);
    }
    stages.push(("the result decoded".to_string(), begun.elapsed()));
    Ok(Edited { rgb, width: ow, height: oh, stages, latents, contexts: (context, negative), merged, skipped })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_are_sized_as_the_pipeline_sizes_them() {
        // 1024 x 680: the condition 480 x 320 (about 384 x 384), read as 476 x 308 (22 x 34 patches); the
        // autoencoder's picture and the result 1248 x 832.
        assert_eq!(sized(CONDITION_AREA, 1024, 680), (480, 320));
        assert_eq!(vision_size(320, 480), (308, 476));
        assert_eq!(sized(PICTURE_AREA, 1024, 680), (1248, 832));
        assert_eq!(sized(PICTURE_AREA, 1024, 1024), (1024, 1024));
    }

    #[test]
    fn the_noise_levels_end_at_the_terminal_level_then_zero() {
        let levels = sigmas(40, 4096);
        assert_eq!(levels.len(), 41);
        assert!((levels[0] - 1.0).abs() < 1e-6 && (levels[39] - 0.02).abs() < 1e-6 && levels[40] == 0.0);
        assert!(levels.windows(2).all(|w| w[1] < w[0]));
    }
}
