//! Kandinsky ImageSR 2.0 from a picture to a larger (or a corrected) one: FLUX.1's encoder, the transformer and
//! FLUX.1's decoder, each laid out for a tile of 1024 x 1024 pixels and held on the card together; the tiles'
//! interpolation and blending on the CPU, as the reference pipeline (`kandinsky_image_sr`'s `pipeline.py`) does them.

use crate::flux2::{SingleBlock, from_bf16, to_bf16};
use crate::flux2_vae::{self, Decoder, Encoder};
use crate::kandinsky_sr::{KandinskySr, OutModulation, bicubic, tile_positions, window};
use crate::klein::{Held, Loading};
use crate::load;
use crate::zimage::ZImage;
use anyhow::{Context, Result, bail, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::{Duration, Instant};

/// The three models on the card, laid out for one timestep.
pub struct Upscaler<'a> {
    encoder: Held<'a>,
    transformer: Held<'a>,
    decoder: Held<'a>,
    t: f32,
    pub loading: Loading,
    /// Bytes on the card: the weights, and what a tile writes.
    pub weights: u64,
    pub written: u64,
    /// The operations of a tile's transformer, for a rate.
    pub flops: f64,
    /// The bound the learnt scales put on every attention's scores (under 78, the softmax keeps no largest score:
    /// `SingleBlock::shift`).
    pub bound: f32,
}

/// What a tile's three parts took on the card.
#[derive(Clone, Copy, Debug, Default)]
pub struct Parts {
    pub encoder: Duration,
    pub transformer: Duration,
    pub decoder: Duration,
}

impl std::ops::AddAssign for Parts {
    fn add_assign(&mut self, other: Parts) {
        self.encoder += other.encoder;
        self.transformer += other.transformer;
        self.decoder += other.decoder;
    }
}

/// An upscaled picture.
pub struct Upscaled {
    pub width: u32,
    pub height: u32,
    /// Three bytes a pixel: red, green, blue.
    pub rgb: Vec<u8>,
    pub tiles: usize,
    pub took: Duration,
    pub on_card: Parts,
}

/// Three planes (red, green, blue) as one row after another of pixels of three numbers, and back.
fn interleaved(planes: &[f32]) -> Vec<f32> {
    let n = planes.len() / 3;
    (0..3 * n).map(|i| planes[(i % 3) * n + i / 3]).collect()
}

fn planar(pixels: &[f32]) -> Vec<f32> {
    let n = pixels.len() / 3;
    (0..3 * n).map(|i| pixels[(i % n) * 3 + i / n]).collect()
}

impl<'a> Upscaler<'a> {
    /// From the transformer's file (`file`) and the autoencoder's, for the timestep `t` (one of `KandinskySr::TIMESTEPS`:
    /// `KandinskySr::creativity` names them).
    pub fn load(gpu: &'a Gpu, file: &WeightFile, vae: &WeightFile, t: f32, threads: usize) -> Result<Self> {
        let start = Instant::now();
        let Some(step) = KandinskySr::step_of(t) else {
            bail!("the model is baked for the timesteps {:?}, not {t}", KandinskySr::TIMESTEPS);
        };
        let tensor = |name: &str| -> Result<&[u8]> { file.get(name).map(|_| file.bytes(name)).context(format!("the transformer has no {name}"))? };
        let bf16s = |bytes: &[u8]| -> Vec<f32> { bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect() };
        // Every attention's scores stay under a bound its learnt scales give: under it, the softmax needs no
        // largest score.
        let mut bound = 0f32;
        for n in 0..KandinskySr::BLOCKS {
            let of = |part: &str| format!("visual_transformer_blocks.{n}.self_attention.{part}_norm.weight");
            let (q, k) = (bf16s(tensor(&of("query"))?), bf16s(tensor(&of("key"))?));
            bound = bound.max(SingleBlock::klein(128, false).score_bound(&q, &k));
        }
        let model = KandinskySr { step, shift: SingleBlock::shift(bound) };
        let (encoder, decoder) = (Encoder { height: KandinskySr::TILE, width: KandinskySr::TILE }, Decoder::flux1(64, 64));
        let plans = [encoder.plan(), model.plan(), decoder.plan()];
        let flops = plans[1].flops();
        let weights = plans.iter().map(|p| p.bytes(Kind::Weight)).sum();
        let written = plans.iter().map(|p| p.bytes(Kind::Scratch) + p.bytes(Kind::Output)).sum();
        let [e, m, d] = plans;
        let (encoder, transformer, decoder) = (Held::new(gpu, e)?, Held::new(gpu, m)?, Held::new(gpu, d)?);
        let mut took = load::weights(gpu, &transformer, transformer_file(file)?, threads)?.took;
        took += flux2_vae::weights(gpu, &encoder, vae)?;
        took += flux2_vae::weights(gpu, &decoder, vae)?;
        // The pipeline decodes `latents / scale`, without the shift FLUX.1's config also gives.
        let affine = &decoder.plan.buffers[decoder.plan.find(Decoder::FLUX1_LATENTS).context("FLUX.1's decoder scales its latents")?];
        let numbers = (affine.bytes / 8) as usize;
        let scales = std::iter::repeat_n(1.0f32, numbers).chain(std::iter::repeat_n(0.0, numbers));
        gpu.fill(&decoder, Decoder::FLUX1_LATENTS, &scales.flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let out = OutModulation::new(
            tensor("out_layer.modulation.out_layer.weight")?,
            tensor("out_layer.modulation.out_layer.bias")?,
            tensor("time_embed_table")?,
        );
        gpu.fill(&transformer, "last", &out.last(step))?;
        gpu.fill(&transformer, "turns", &KandinskySr::turns().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let compiling = encoder.compiling + transformer.compiling + decoder.compiling;
        let loading = Loading { ready: start.elapsed(), compiling, weights: took };
        Ok(Upscaler { encoder, transformer, decoder, t, loading, weights, written, flops, bound })
    }

    /// The three plans on the card (encoder, transformer, decoder): to time their runs one by one.
    pub fn plans(&self) -> [&diffuse_vk::Loaded; 3] {
        [&self.encoder, &self.transformer, &self.decoder]
    }

    /// The encoder's mean of a tile (three planes of 1024 x 1024, 0 to 1): 16 channels of 128 x 128.
    pub fn encode(&self, planes: &[f32]) -> Result<(Vec<f32>, Duration)> {
        let (gpu, layout) = (self.encoder.gpu, Encoder { height: KandinskySr::TILE, width: KandinskySr::TILE });
        let pixels: Vec<f32> = interleaved(planes).iter().map(|v| v * 2.0 - 1.0).collect();
        gpu.fill(&self.encoder, "picture", &layout.given(&pixels))?;
        let took = gpu.run_plan(&self.encoder, 0..self.encoder.plan.calls.len(), 1)?;
        Ok((layout.mean(&gpu.read(&self.encoder, "latents")?), took))
    }

    /// The transformer's velocity for a tile's latents (the mean times the scale), laid out as they are.
    pub fn predict(&self, latents: &[f32]) -> Result<(Vec<f32>, Duration)> {
        let gpu = self.transformer.gpu;
        let side = KandinskySr::SIDE;
        let tokens: Vec<u8> = ZImage::pack(latents, side, side).iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect();
        gpu.fill(&self.transformer, "latents", &tokens)?;
        let took = gpu.run_plan(&self.transformer, 0..self.transformer.plan.calls.len(), 1)?;
        let prediction: Vec<f32> =
            gpu.read(&self.transformer, "prediction")?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect();
        Ok((KandinskySr::unpack(&prediction), took))
    }

    /// The decoder's picture of corrected latents: three planes of 1024 x 1024, 0 to 1.
    pub fn decode(&self, latents: &[f32]) -> Result<(Vec<f32>, Duration)> {
        let (gpu, layout) = (self.decoder.gpu, Decoder::flux1(64, 64));
        let scaled: Vec<f32> = latents.iter().map(|v| v / KandinskySr::SCALE).collect();
        gpu.fill(&self.decoder, "tokens", &layout.tokens(&scaled).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let took = gpu.run_plan(&self.decoder, 0..self.decoder.plan.calls.len(), 1)?;
        let numbers = layout.numbers(&gpu.read(&self.decoder, "picture")?);
        Ok((planar(&numbers.iter().map(|v| (v.clamp(-1.0, 1.0) + 1.0) * 0.5).collect::<Vec<f32>>()), took))
    }

    /// A tile through the three: encoded, corrected by the step `latents - t * velocity`, decoded.
    pub fn tile(&self, planes: &[f32]) -> Result<(Vec<f32>, Parts)> {
        let (mean, encoder) = self.encode(planes)?;
        let latents: Vec<f32> = mean.iter().map(|v| v * KandinskySr::SCALE).collect();
        let (velocity, transformer) = self.predict(&latents)?;
        let corrected: Vec<f32> = latents.iter().zip(&velocity).map(|(x, v)| x - self.t * v).collect();
        let (picture, decoder) = self.decode(&corrected)?;
        Ok((picture, Parts { encoder, transformer, decoder }))
    }

    /// A picture (three bytes a pixel) upscaled `factor` times (1, 2 or 4; 1 corrects it at its size): tiles of
    /// `1024 / factor` pixels a quarter apart, each enlarged by bicubic interpolation, through the three, blended.
    pub fn upscale(&self, rgb: &[u8], width: u32, height: u32, factor: u32) -> Result<Upscaled> {
        ensure!(matches!(factor, 1 | 2 | 4), "the model upscales 1, 2 or 4 times");
        ensure!(rgb.len() == (width * height * 3) as usize && width > 0 && height > 0, "a picture of {width} x {height}, three bytes a pixel");
        let start = Instant::now();
        let (tile, lq) = (KandinskySr::TILE, KandinskySr::TILE / factor);
        let stride = ((lq as f64 * (1.0 - KandinskySr::OVERLAP)) as u32).max(1);
        // The picture as floats, three planes, its last row and column repeated up to a tile if it is smaller.
        let (ph, pw) = (height.max(lq), width.max(lq));
        let mut planes = vec![0f32; (3 * ph * pw) as usize];
        for c in 0..3 {
            for y in 0..ph {
                for x in 0..pw {
                    let from = ((y.min(height - 1) * width + x.min(width - 1)) * 3 + c) as usize;
                    planes[((c * ph + y) * pw + x) as usize] = rgb[from] as f32 / 255.0;
                }
            }
        }
        let (tops, lefts) = (tile_positions(ph, lq, stride), tile_positions(pw, lq, stride));
        let (oh, ow) = (ph * factor, pw * factor);
        let (mut sums, mut weights) = (vec![0f32; (3 * oh * ow) as usize], vec![0f32; (oh * ow) as usize]);
        let mut on_card = Parts::default();
        for (row, &top) in tops.iter().enumerate() {
            for (col, &left) in lefts.iter().enumerate() {
                let mut part = vec![0f32; (3 * lq * lq) as usize];
                for c in 0..3 {
                    for y in 0..lq {
                        let from = ((c * ph + top + y) * pw + left) as usize;
                        let to = ((c * lq + y) * lq) as usize;
                        part[to..to + lq as usize].copy_from_slice(&planes[from..from + lq as usize]);
                    }
                }
                if factor != 1 {
                    part = bicubic(&part, lq, lq, tile, tile);
                }
                part.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
                let (picture, parts) = self.tile(&part)?;
                on_card += parts;
                let wy = window(tile, row == 0, row + 1 == tops.len());
                let wx = window(tile, col == 0, col + 1 == lefts.len());
                let (y0, x0) = (top * factor, left * factor);
                for y in 0..tile {
                    for x in 0..tile {
                        let w = wy[y as usize] * wx[x as usize];
                        let at = ((y0 + y) * ow + x0 + x) as usize;
                        weights[at] += w;
                        for c in 0..3 {
                            sums[(c * oh * ow) as usize + at] += picture[((c * tile + y) * tile + x) as usize] * w;
                        }
                    }
                }
            }
        }
        // Blended and cut to the picture's own size; to bytes as PyTorch's `.to(torch.uint8)` does (truncated).
        let (out_h, out_w) = (height * factor, width * factor);
        let mut out = Vec::with_capacity((out_h * out_w * 3) as usize);
        for y in 0..out_h {
            for x in 0..out_w {
                let at = (y * ow + x) as usize;
                let w = weights[at].max(1e-6);
                for c in 0..3 {
                    out.push((sums[(c * oh * ow) as usize + at] / w * 255.0).clamp(0.0, 255.0) as u8);
                }
            }
        }
        Ok(Upscaled { width: out_w, height: out_h, rgb: out, tiles: tops.len() * lefts.len(), took: start.elapsed(), on_card })
    }
}

/// (The transformer's weights are one file.)
fn transformer_file(file: &WeightFile) -> Result<&WeightFile> {
    ensure!(file.get("visual_embeddings.in_layer.weight").is_some(), "{} is not Kandinsky ImageSR's transformer", file.path().display());
    Ok(file)
}
