//! Pictures given to the image models: what a sampling begins from (image to image), what it keeps (inpainting), what it
//! is made from (Klein's references) and what guides it (Z-Image's control). FLUX's encoders on the card, and the latents
//! they make laid out as each model's sampling has them.

use crate::flux2::{Klein, from_bf16, to_bf16};
use crate::flux2_vae::{self, Decoder, Latents};
use crate::ideogram::Ideogram;
use crate::klein::Held;
use crate::qwen_vae;
use crate::resample::{Filter, resize};
use crate::zimage::ZImage;
use anyhow::{Context, Result, ensure};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;

/// A picture: 8-bit red, green and blue, row after row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// The middle `to_w` x `to_h` of a picture of `channels` numbers a pixel.
fn middle(pixels: &[u8], (width, height): (u32, u32), channels: u32, (to_w, to_h): (u32, u32)) -> Vec<u8> {
    let (left, top, c) = (((width - to_w) / 2) as usize, ((height - to_h) / 2) as usize, channels as usize);
    let rows = pixels.chunks_exact(width as usize * c).skip(top).take(to_h as usize);
    rows.flat_map(|row| &row[left * c..(left + to_w as usize) * c]).copied().collect()
}

impl Picture {
    pub fn new(rgb: Vec<u8>, width: u32, height: u32) -> Result<Picture> {
        ensure!(rgb.len() == (width * height * 3) as usize, "a picture of {width} x {height} is not {} bytes", rgb.len());
        Ok(Picture { rgb, width, height })
    }

    /// Scaled to cover `width` x `height` (Lanczos) and its middle kept: the picture itself where it is of that size.
    pub fn covering(&self, width: u32, height: u32) -> Picture {
        if (width, height) == (self.width, self.height) {
            return self.clone();
        }
        let by = (width as f64 / self.width as f64).max(height as f64 / self.height as f64);
        let side = |own: u32, least: u32| ((own as f64 * by).round() as u32).max(least);
        let (w, h) = (side(self.width, width), side(self.height, height));
        let scaled = resize(&self.rgb, self.height, self.width, 3, h, w, Filter::Lanczos);
        Picture { rgb: middle(&scaled, (w, h), 3, (width, height)), width, height }
    }

    /// As Klein is shown a reference: shrunk to at most 1024 x 1024 pixels' worth, the sides cut to multiples of 16 (the
    /// makers' `default_prep`, whose limit is that for several pictures).
    pub fn reference(&self) -> Result<Picture> {
        let (most, pixels) = (1024.0 * 1024.0, self.width as f64 * self.height as f64);
        let (mut rgb, mut w, mut h) = (self.rgb.clone(), self.width, self.height);
        if pixels > most {
            let by = (most / pixels).sqrt();
            (w, h) = ((self.width as f64 * by) as u32, (self.height as f64 * by) as u32);
            rgb = resize(&self.rgb, self.height, self.width, 3, h, w, Filter::Lanczos);
        }
        let (to_w, to_h) = (w / 16 * 16, h / 16 * 16);
        ensure!(to_w >= 64 && to_h >= 64, "a reference of {} x {} is too small: its sides are 64 pixels or more", self.width, self.height);
        Ok(Picture { rgb: middle(&rgb, (w, h), 3, (to_w, to_h)), width: to_w, height: to_h })
    }

    /// The size a picture is made at from this one, when none is asked for: its own where it is 1024 x 1024 pixels' worth
    /// or less, shrunk to that otherwise; sides of 16-pixel squares, in all a multiple of `squares`.
    pub fn size(&self, squares: u32) -> (u32, u32) {
        let (w, h) = (self.width as f64 / 16.0, self.height as f64 / 16.0);
        let by = (4096.0 / (w * h)).sqrt().min(1.0);
        let (w, h) = (w * by, h * by);
        let near = |v: f64| (v as u32).saturating_sub(8).max(1)..=v as u32 + 9;
        let off = |c: u32, r: u32| (c as f64 / w).ln().abs() + (r as f64 / h).ln().abs();
        let fits = |(c, r): &(u32, u32)| (c * r).is_multiple_of(squares) && c * r >= 128;
        let all = near(w).flat_map(|c| near(h).map(move |r| (c, r))).filter(fits);
        let (c, r) = all.min_by(|a, b| off(a.0, a.1).total_cmp(&off(b.0, b.1))).unwrap_or((64, 64));
        (16 * c, 16 * r)
    }

    /// Its brightness from 0 to 1, a number a pixel: a mask as it is drawn, white where the picture is made anew.
    pub fn mask(&self) -> Vec<f32> {
        // (Rec. 601's weights, as PIL turns a picture grey.)
        self.rgb.as_chunks::<3>().0.iter().map(|[r, g, b]| (299 * *r as u32 + 587 * *g as u32 + 114 * *b as u32) as f32 / 255_000.0).collect()
    }

    /// This picture where `mask` is 0, `made` where it is 1, both of its size.
    pub fn under(&self, made: &mut [u8], mask: &[f32]) {
        for ((to, own), m) in made.as_chunks_mut::<3>().0.iter_mut().zip(self.rgb.as_chunks::<3>().0).zip(mask) {
            for (to, own) in to.iter_mut().zip(own) {
                *to = (*to as f32 * m + *own as f32 * (1.0 - m)).round() as u8;
            }
        }
    }
}

/// A mask of `width` numbers a row by squares of `side` pixels: each its largest, so that a square that is to be made
/// anew in part is made anew.
pub fn squares(mask: &[f32], width: u32, side: u32) -> Vec<f32> {
    let (width, side) = (width as usize, side as usize);
    let (cols, rows) = (width / side, mask.len() / width / side);
    let mut out = vec![0f32; rows * cols];
    for (y, row) in mask.chunks_exact(width).take(rows * side).enumerate() {
        for (x, m) in row.iter().take(cols * side).enumerate() {
            let to = &mut out[y / side * cols + x / side];
            *to = to.max(*m);
        }
    }
    out
}

/// A mask laid out as a sampling's latents of tokens (Klein's, Ideogram's): a 16-pixel square's number for each of its
/// token's 128.
pub fn token_mask(mask: &[f32], width: u32) -> Vec<f32> {
    squares(mask, width, 16).iter().flat_map(|m| std::iter::repeat_n(*m, Klein::LATENT as usize)).collect()
}

/// A mask laid out as Krea 2's tokens: each of 16 channels' four 8-pixel squares in turn.
pub fn krea2_mask(mask: &[f32], width: u32) -> Vec<f32> {
    let (squares, w) = (squares(mask, width, 8), width as usize / 8);
    let token = |t: usize| {
        let at = t / (w / 2) * 2 * w + t % (w / 2) * 2;
        [squares[at], squares[at + 1], squares[at + w], squares[at + w + 1]].repeat(qwen_vae::LATENT as usize)
    };
    (0..squares.len() / 4).flat_map(token).collect()
}

/// A mask laid out as Z-Image's noise: 16 channels of 8-pixel squares.
pub fn channel_mask(mask: &[f32], width: u32) -> Vec<f32> {
    squares(mask, width, 8).repeat(ZImage::CHANNELS as usize)
}

/// FLUX's encoder on the card, laid out for pictures of one size: FLUX.1's or FLUX.2's.
pub struct Encoder<'a> {
    held: Held<'a>,
    layout: flux2_vae::Encoder,
    /// FLUX.2's statistics of its latents, where the file holds them.
    statistics: Option<Vec<f32>>,
}

impl<'a> Encoder<'a> {
    pub fn load(gpu: &'a Gpu, file: &WeightFile, latents: Latents, width: u32, height: u32) -> Result<Self> {
        ensure!(width.is_multiple_of(16) && height.is_multiple_of(16), "the encoder's pictures have sides that are multiples of 16");
        let layout = flux2_vae::Encoder { height, width, latents };
        let held = Held::new(gpu, layout.plan())?;
        flux2_vae::weights(gpu, &held, file)?;
        let statistics = (latents == Latents::Flux2 && file.get("bn.running_mean").is_some()).then(|| flux2_vae::statistics(file)).transpose()?;
        Ok(Encoder { held, layout, statistics })
    }

    /// The latents' mean for a picture: 16 or 32 channels of an eighth of its sides, channel by channel.
    pub fn mean(&self, picture: &Picture) -> Result<Vec<f32>> {
        self.mean_of(&picture.rgb.iter().map(|v| *v as f32 / 127.5 - 1.0).collect::<Vec<_>>())
    }

    /// The same for red, green and blue from -1 to 1.
    pub fn mean_of(&self, given: &[f32]) -> Result<Vec<f32>> {
        let layout = self.layout;
        ensure!(given.len() == (layout.width * layout.height * 3) as usize, "the encoder is laid out for {} x {}", layout.width, layout.height);
        self.held.gpu.fill(&self.held, "picture", &layout.given(given))?;
        self.held.gpu.run_plan(&self.held, 0..self.held.plan.calls.len(), 1)?;
        Ok(layout.mean(&self.held.gpu.read(&self.held, "latents")?))
    }

    /// A picture as Klein's tokens (of 128 numbers).
    pub fn klein(&self, picture: &Picture) -> Result<Vec<f32>> {
        let statistics = self.statistics.as_ref().context("the autoencoder's file has no statistics of its latents (bn.running_mean)")?;
        Ok(klein_tokens(&self.mean(picture)?, picture.width / 16, statistics))
    }

    /// A picture as Z-Image's latents, laid out as its noise.
    pub fn z_image(&self, picture: &Picture) -> Result<Vec<f32>> {
        self.z_image_of(&picture.rgb.iter().map(|v| *v as f32 / 127.5 - 1.0).collect::<Vec<_>>())
    }

    /// What Z-Image's control reads (`control_tokens`) of a control picture and, for inpainting, of the picture and its mask
    /// (a number a pixel): the masked part is shown to it grey. Without them, all grey and nothing kept; without a control
    /// picture, that one all grey.
    pub fn z_image_control(&self, file: &WeightFile, control: Option<&Picture>, inpaint: Option<(&Picture, &[f32])>) -> Result<Vec<u8>> {
        let (width, height) = (self.layout.width, self.layout.height);
        let (shown, keep) = match inpaint {
            Some((picture, mask)) => {
                let pixels = picture.rgb.as_chunks::<3>().0.iter().zip(mask);
                let shown = pixels.flat_map(|(p, m)| p.map(|v| if *m >= 0.5 { 0.0 } else { v as f32 / 127.5 - 1.0 })).collect();
                (shown, squares(mask, width, 8).iter().map(|m| if *m >= 0.5 { 0.0 } else { 1.0 }).collect())
            }
            None => (vec![0.0; (width * height * 3) as usize], vec![0.0; (width / 8 * (height / 8)) as usize]),
        };
        let control = match control {
            Some(control) => self.z_image(control)?,
            None => self.z_image_of(&vec![0.0; (width * height * 3) as usize])?,
        };
        control_tokens(file, &control, &keep, &self.z_image_of(&shown)?, width / 16)
    }

    fn z_image_of(&self, given: &[f32]) -> Result<Vec<f32>> {
        Ok(self.mean_of(given)?.iter().map(|v| (v - Decoder::FLUX1_SHIFT) * Decoder::FLUX1_SCALE).collect())
    }

    /// A picture as Ideogram's tokens.
    pub fn ideogram(&self, picture: &Picture) -> Result<Vec<f32>> {
        Ok(Ideogram::picture_tokens(&self.mean(picture)?, picture.height / 16, picture.width / 16))
    }
}

/// FLUX.2's 32 channels of latents as tokens of 128 (a channel's 2 x 2 pixels together), less their mean over their
/// spread (`statistics`: the 128 spreads, then the means).
fn klein_tokens(mean: &[f32], cols: u32, statistics: &[f32]) -> Vec<f32> {
    let (w, n) = (2 * cols as usize, Klein::LATENT as usize);
    let h = mean.len() / (n / 4) / w;
    let mut out = vec![0f32; mean.len()];
    for (i, v) in mean.iter().enumerate() {
        let (ch, y, x) = (i / (h * w), i / w % h, i % w);
        let slot = 4 * ch + y % 2 * 2 + x % 2;
        out[((y / 2) * (w / 2) + x / 2) * n + slot] = (v - statistics[n + slot]) / statistics[slot];
    }
    out
}

/// Numbers of a latent pixel of Z-Image's control: the control picture's 16 channels, 1 where the picture given to inpaint
/// is kept, and that picture's 16 channels.
const CONTROL: usize = 33;

/// Z-Image's control (`alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1`): its input as the transformer takes it, `control` and
/// `inpaint` laid out as the noise (a control picture's latents, and the latents of the picture to inpaint with its masked
/// part grey), `keep` a number for each 8-pixel square (1 where the picture is kept). Each 2 x 2 squares' 132 numbers
/// through the control's first layer, in floats on the machine: once for a sampling. The bytes of `ZImage`'s `control`.
pub fn control_tokens(file: &WeightFile, control: &[f32], keep: &[f32], inpaint: &[f32], cols: u32) -> Result<Vec<u8>> {
    let (squares, w) = (keep.len(), 2 * cols as usize);
    let channels = ZImage::CHANNELS as usize;
    ensure!(control.len() == channels * squares && inpaint.len() == channels * squares, "the control's pictures are not of the image's size");
    let floats = |name: &str, count: usize| -> Result<Vec<f32>> {
        let numbers: Vec<f32> = file.bytes(name)?.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect();
        ensure!(numbers.len() == count, "{name} has {} numbers, not {count}: this control is of another kind", numbers.len());
        Ok(numbers)
    };
    let (width, ins) = (ZImage::WIDTH as usize, 4 * CONTROL);
    let weights = floats("control_all_x_embedder.2-1.weight", width * ins)?;
    let bias = floats("control_all_x_embedder.2-1.bias", width)?;
    let tokens = squares / 4;
    let given = |token: usize| -> Vec<f32> {
        let (row, col) = (token / cols as usize, token % cols as usize);
        let mut given = Vec::with_capacity(ins);
        for pixel in 0..4 {
            let at = (2 * row + pixel / 2) * w + 2 * col + pixel % 2;
            given.extend((0..channels).map(|c| control[c * squares + at]));
            given.push(keep[at]);
            given.extend((0..channels).map(|c| inpaint[c * squares + at]));
        }
        given
    };
    let mut out = vec![0u8; tokens * width * 2];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    std::thread::scope(|scope| {
        for (part, bytes) in out.chunks_mut(tokens.div_ceil(threads) * width * 2).enumerate() {
            let (given, weights, bias, first) = (&given, &weights, &bias, part * tokens.div_ceil(threads));
            scope.spawn(move || {
                for (token, row) in bytes.chunks_exact_mut(width * 2).enumerate() {
                    let x = given(first + token);
                    for ((to, w), b) in row.as_chunks_mut::<2>().0.iter_mut().zip(weights.chunks_exact(ins)).zip(bias) {
                        let sum: f32 = w.iter().zip(&x).map(|(w, x)| w * x).sum();
                        *to = to_bf16(sum + b).to_le_bytes();
                    }
                }
            });
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(width: u32, height: u32) -> Picture {
        Picture::new((0..width * height * 3).map(|i| (i * 7 % 251) as u8).collect(), width, height).unwrap()
    }

    #[test]
    fn a_picture_is_fitted_to_a_size() {
        let p = picture(64, 32);
        assert_eq!(p.covering(64, 32), p);
        // (Cut, not squeezed: a picture of the right height loses its sides.)
        let cut = p.covering(32, 32);
        assert_eq!((cut.width, cut.height, &cut.rgb[..3]), (32, 32, &p.rgb[16 * 3..17 * 3]));
        assert_eq!(p.covering(256, 256).rgb.len(), 256 * 256 * 3);
        assert_eq!((picture(1000, 700).size(1), picture(1000, 700).size(32)), ((1008, 704), (1024, 704)));
        let (w, h) = picture(3000, 2000).size(32);
        assert!((w / 16 * (h / 16)).is_multiple_of(32) && (0.9..1.05).contains(&((w * h) as f64 / 1048576.0)), "{w} x {h}");
        let r = picture(2100, 1400).reference().unwrap();
        assert_eq!((r.width, r.height), (1248, 832));
        assert_eq!(picture(200, 130).reference().unwrap().width, 192);
        assert!(p.reference().is_err());
    }

    #[test]
    fn a_mask_is_taken_by_squares_and_put_back_by_pixels() {
        let mut p = Picture::new(vec![0; 32 * 16 * 3], 32, 16).unwrap();
        p.rgb[(3 * 32 + 17) * 3..][..3].copy_from_slice(&[255; 3]);
        let mask = p.mask();
        assert_eq!((squares(&mask, 32, 16), squares(&mask, 32, 8)), (vec![0.0, 1.0], vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
        assert_eq!((token_mask(&mask, 32).len(), channel_mask(&mask, 32).len()), (256, 128));
        // (Pixel (17, 3) is in the second token's first square: the first of each channel's four numbers.)
        let krea2 = krea2_mask(&mask, 32);
        assert_eq!((krea2.len(), &krea2[60..72]), (128, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0][..]));
        let mut made = vec![200u8; 32 * 16 * 3];
        picture(32, 16).under(&mut made, &mask);
        assert_eq!((made[(3 * 32 + 17) * 3], &made[..6]), (200, &picture(32, 16).rgb[..6]));
    }

    #[test]
    fn a_picture_s_latents_are_what_the_decoders_undo() {
        // Two tokens, side by side: 32 channels of 2 x 4.
        let mean: Vec<f32> = (0..32 * 2 * 4).map(|i| i as f32 / 16.0).collect();
        let statistics: Vec<f32> = (0..256).map(|i| if i < 128 { 1.0 + i as f32 / 128.0 } else { (i - 128) as f32 / 64.0 }).collect();
        let tokens = klein_tokens(&mean, 2, &statistics);
        // Channel 1's pixel (1, 2) is token 1's number 4 + 2.
        let v = mean[8 + 4 + 2];
        assert_eq!(tokens[128 + 6], (v - statistics[128 + 6]) / statistics[6]);
        // Ideogram's: through the decoder's order and statistics, the same latents in Klein's order.
        let own = Ideogram::decoder_tokens(&Ideogram::picture_tokens(&mean, 1, 2));
        let undo: Vec<f32> = Ideogram::decoder_latents().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let plain = klein_tokens(&mean, 2, &[vec![1.0; 128], vec![0.0; 128]].concat());
        for (i, (a, b)) in own.iter().zip(&plain).enumerate() {
            assert!((a * undo[i % 128] + undo[128 + i % 128] - b).abs() < 1e-4, "number {i}");
        }
    }
}
