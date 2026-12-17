//! FLUX.2's autoencoder, the half that makes a picture of latents: the tokens a sampling ends with, unpacked into
//! an image of 32 channels, then convolutions, group norms, one attention in the middle and three doublings, up
//! to three channels at sixteen times the tokens' grid (black-forest-labs/flux2, `autoencoder.py`).
//!
//! Every image on the way is laid out with its border of zeros (`diffuse_spirv::image`), so that a convolution is
//! a product on the matrix units. The weights are named as the files name them (the `diffusers` names:
//! `decoder.up_blocks.0` is the first level run, the smallest); they are f32 there and bf16 on the card, a
//! convolution's with its window brought first.

use crate::flux2::{SingleBlock, to_bf16};
use anyhow::{Context, Result, bail, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Conv, Gemm, Plus, Tiling};
use diffuse_spirv::image::{Doubled, GroupNorm, GroupStats, GroupSums, Image, Spread, Unpatched};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, WeightFile};
use std::time::{Duration, Instant};

/// The decoder for a grid of `rows` x `cols` latent tokens: a picture of `16 * rows` x `16 * cols` pixels.
#[derive(Clone, Copy, Debug)]
pub struct Decoder {
    pub rows: u32,
    pub cols: u32,
}

/// The plan as it is built: the images on the way live in three buffers (a block's input, its normed image, its
/// convolution's result), each as large as its largest use.
struct Build {
    p: Plan,
    slots: [usize; 3],
    partial: usize,
    stats: usize,
}

const BF: Elem = Elem::Bf16;

impl Build {
    /// One of the three image buffers that is none of `busy`, made large enough for `image` with `channels`: the
    /// smallest that already is, or else the largest, which has the least to grow.
    fn slot(&mut self, busy: &[usize], image: Image, channels: u32) -> usize {
        let need = image.bytes(channels, BF);
        let free = || self.slots.iter().copied().filter(|s| !busy.contains(s));
        let fits = free().filter(|s| self.p.buffers[*s].bytes >= need).min_by_key(|s| self.p.buffers[*s].bytes);
        let slot = fits.or_else(|| free().max_by_key(|s| self.p.buffers[*s].bytes)).expect("three buffers are enough for a block");
        self.hold(slot, image, channels);
        slot
    }

    fn hold(&mut self, slot: usize, image: Image, channels: u32) {
        let space = &mut self.p.buffers[slot];
        space.bytes = space.bytes.max(image.bytes(channels, BF));
    }

    /// A group norm of `from` into `to` (an image, or flat tokens): the sums, the statistics, the norm.
    fn norm(&mut self, name: &str, image: Image, channels: u32, from: usize, to: usize, swish: bool, flat: bool) {
        let sums = GroupSums { image, channels, sets: Decoder::SETS, elem: BF };
        let space = &mut self.p.buffers[self.partial];
        space.bytes = space.bytes.max(sums.bytes());
        self.p.call(format!("{name}: sums"), sums.kernel(), sums.groups(), &[(from, 0), (self.partial, 0)], 0.0);
        let count = (image.height * image.width * (channels / Decoder::SETS)) as f32;
        let stats = GroupStats { chunks: sums.groups()[0], channels, sets: Decoder::SETS, count, eps: Decoder::EPS };
        let affine = self.p.weights(&format!("{name}.weight+bias"), &[format!("{name}.weight"), format!("{name}.bias")], channels as u64 * 8);
        self.p.call(format!("{name}: statistics"), stats.kernel(), stats.groups(), &[(self.partial, 0), (affine, 0), (self.stats, 0)], 0.0);
        let norm = GroupNorm { image, channels, elem: BF, swish, flat };
        self.p.call(format!("{name}: norm"), norm.kernel(), norm.groups(), &[(from, 0), (self.stats, 0), (to, 0)], 0.0);
    }

    /// A convolution of `from` (`ins` channels) into `to` (`outs`, of which the file has `real`), with its bias,
    /// added to `start` if there is one. `taps` is 9 or 1.
    fn conv(&mut self, name: &str, image: Image, taps: u32, ins: u32, outs: u32, from: usize, to: usize, start: Option<usize>) {
        let g = Gemm {
            conv: Some(Conv { image, taps }),
            bias: true,
            plus: start.map(|_| Plus::Start),
            panel: 0,
            ..Gemm::new(image.pixels(), outs, ins, BF, Decoder::tiling(outs, ins))
        };
        let weights = self.p.buffer(&format!("{name}.weight"), (taps * outs * ins) as u64 * 2, Kind::Weight);
        let bias = self.p.buffer(&format!("{name}.bias"), outs as u64 * 2, Kind::Weight);
        let mut binds = vec![(from, 0), (weights, 0), (to, 0)];
        binds.extend(start.map(|s| (s, 0)));
        binds.push((bias, 0));
        let flops = 2.0 * (image.height * image.width) as f64 * (taps * outs) as f64 * ins as f64;
        self.p.call(format!("{name}: convolution"), g.kernel(), g.groups(), &binds, flops);
    }

    /// A residual block on the image in `x`: norm, swish, convolution, twice, added to `x` (through a 1 x 1
    /// convolution when the channels change). Returns where the result is.
    fn block(&mut self, name: &str, image: Image, ins: u32, outs: u32, x: usize) -> usize {
        let normed = self.slot(&[x], image, ins.max(outs));
        self.norm(&format!("{name}.norm1"), image, ins, x, normed, true, false);
        let h = self.slot(&[x, normed], image, outs);
        self.conv(&format!("{name}.conv1"), image, 9, ins, outs, normed, h, None);
        self.norm(&format!("{name}.norm2"), image, outs, h, normed, true, false);
        if ins == outs {
            // (`h` is free again: the second convolution reads `normed` and adds `x`.)
            self.conv(&format!("{name}.conv2"), image, 9, outs, outs, normed, h, Some(x));
            h
        } else {
            self.conv(&format!("{name}.conv_shortcut"), image, 1, ins, outs, x, h, None);
            // (`x` is free once the shortcut has read it.)
            let out = self.slot(&[normed, h], image, outs);
            self.conv(&format!("{name}.conv2"), image, 9, outs, outs, normed, out, Some(h));
            out
        }
    }
}

impl Decoder {
    /// Channels of a latent pixel; a token is a 2 x 2 patch of them.
    pub const LATENT: u32 = 32;
    /// Groups of a group norm.
    pub const SETS: u32 = 32;
    pub const EPS: f32 = 1e-6;
    /// What is added to the latents' variances before their root.
    pub const LATENT_EPS: f32 = 1e-4;
    /// Channels in the middle, then of the four levels in the order they run; three blocks a level.
    pub const MIDDLE: u32 = 512;
    pub const LEVELS: [u32; 4] = [512, 512, 256, 128];
    pub const BLOCKS: u32 = 3;
    /// Numbers a pixel of the result: red, green, blue, then zeros up to a tile of the matrix units.
    pub const HELD: u32 = 16;
    /// The buffer of the latents' scales and shifts, made of the file's `bn.running_var` and `bn.running_mean`.
    pub const LATENTS: &str = "bn.scale+shift";

    /// The picture.
    pub fn picture(&self) -> Image {
        Image::new(16 * self.rows, 16 * self.cols)
    }

    /// How the matrix units hold a convolution's tiles: by workgroup where the sizes allow the tiles the
    /// transformer runs on, by subgroup for the few small layers.
    fn tiling(outs: u32, ins: u32) -> Tiling {
        if outs >= 128 && ins.is_multiple_of(64) { Tiling::workgroup(128, 128, 128, 64) } else { Tiling::subgroup(4, (outs / 16).min(4), 16) }
    }

    /// The plan. Given before a run: `tokens`, the latents as a sampling ends with them (`rows * cols` tokens of
    /// 128 floats). The result is `picture`: `picture()` with `HELD` numbers a pixel in bf16, the first three red,
    /// green and blue from -1 to 1.
    pub fn plan(&self) -> Plan {
        let tokens = self.rows * self.cols;
        assert!(tokens >= 32, "the middle attention takes its queries 128 pixels at a time: 32 tokens at least");
        let mut p = Plan::new();
        let given = p.buffer("tokens", tokens as u64 * 4 * Self::LATENT as u64 * 4, Kind::Input);
        let slots = ["image.a", "image.b", "image.c"].map(|name| p.buffer(name, 0, Kind::Scratch));
        let partial = p.buffer("norm.sums", 0, Kind::Scratch);
        let stats = p.buffer("norm.scales+shifts", Self::MIDDLE as u64 * 8, Kind::Scratch);
        let mut b = Build { p, slots, partial, stats };

        // The tokens, their statistics undone, as an image of 32 channels; then the two first convolutions.
        let unpatched = Unpatched { rows: self.rows, cols: self.cols, channels: Self::LATENT, tokens: Elem::F32, elem: BF };
        let mut image = unpatched.image();
        let latents = b.p.buffer(Self::LATENTS, 8 * Self::LATENT as u64 * 4, Kind::Weight);
        let z = b.slot(&[], image, Self::LATENT);
        b.p.call("latents to an image", unpatched.kernel(), unpatched.groups(), &[(given, 0), (latents, 0), (z, 0)], 0.0);
        let q = b.slot(&[z], image, Self::LATENT);
        b.conv("post_quant_conv", image, 1, Self::LATENT, Self::LATENT, z, q, None);
        let mut x = b.slot(&[q], image, Self::MIDDLE);
        b.conv("decoder.conv_in", image, 9, Self::LATENT, Self::MIDDLE, q, x, None);

        // The middle: a block, an attention of one head over the pixels, a block.
        let w = Self::MIDDLE;
        x = b.block("decoder.mid_block.resnets.0", image, w, w, x);
        {
            let (name, pixels) = ("decoder.mid_block.attentions.0", image.height * image.width);
            let rows = |n: u32| pixels as u64 * n as u64 * 2;
            let normed = b.p.buffer("flat.normed", rows(w), Kind::Scratch);
            // (The attention reads whole blocks of keys: past the last pixel, to the end of the last block walked.)
            let slack = SingleBlock::key_slack(pixels) as u64 * 3 * w as u64 * 2;
            let qkv = b.p.buffer("flat.qkv", rows(3 * w) + slack, Kind::Scratch);
            b.p.zeros_from(qkv, rows(3 * w));
            let attended = b.p.buffer("flat.attended", rows(w), Kind::Scratch);
            b.norm(&format!("{name}.group_norm"), image, w, x, normed, false, true);
            let tile = Tiling::workgroup(128, 128, 128, 64);
            let parts = |what: &str| ["to_q", "to_k", "to_v"].map(|layer| format!("{name}.{layer}.{what}"));
            let g = Gemm { bias: true, ..Gemm::new(pixels, 3 * w, w, BF, tile) };
            let weights = b.p.weights(&format!("{name}.to_qkv.weight"), &parts("weight"), (3 * w * w) as u64 * 2);
            let bias = b.p.weights(&format!("{name}.to_qkv.bias"), &parts("bias"), 3 * w as u64 * 2);
            let flops = |outs: u32| 2.0 * pixels as f64 * outs as f64 * w as f64;
            b.p.call("middle: queries, keys, values", g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (qkv, 0), (bias, 0)], flops(3 * w));
            let attention = Attention {
                heads: 1,
                tokens: pixels,
                dim: 128,
                elem: BF,
                scale: (w as f32).powf(-0.5),
                stride: 3 * w,
                q_at: 0,
                k_at: w,
                v_at: 2 * w,
                out_stride: w,
                out_offset: 0,
                threads: 256,
                rows: 128,
                keys: SingleBlock::KEYS,
                narrow: 32,
                bounded: false,
                reload: true,
                kv_group: 1,
                causal: false,
                limit: false,
                parts: w / 128,
                walk: SingleBlock::WALK,
            };
            let binds = [(qkv, 0), (qkv, 0), (qkv, 0), (attended, 0)];
            // (The scores are computed once a part of the head.)
            let scores = 2.0 * (w / 128) as f64 * pixels as f64 * pixels as f64 * w as f64;
            b.p.call("middle: attention", attention.kernel(), attention.groups(), &binds, scores + 2.0 * pixels as f64 * pixels as f64 * w as f64);
            let g = Gemm { bias: true, ..Gemm::new(pixels, w, w, BF, tile) };
            let weights = b.p.buffer(&format!("{name}.to_out.0.weight"), (w * w) as u64 * 2, Kind::Weight);
            let bias = b.p.buffer(&format!("{name}.to_out.0.bias"), w as u64 * 2, Kind::Weight);
            b.p.call("middle: attention's layer", g.kernel(), g.groups(), &[(attended, 0), (weights, 0), (normed, 0), (bias, 0)], flops(w));
            let spread = Spread { image, channels: w, elem: BF };
            b.p.call("middle: sum", spread.kernel(), spread.groups(), &[(normed, 0), (x, 0)], 0.0);
        }
        x = b.block("decoder.mid_block.resnets.1", image, w, w, x);

        // The levels: three blocks, then the image doubled and a convolution over it, but for the last.
        let mut ins = w;
        for (level, outs) in Self::LEVELS.into_iter().enumerate() {
            for block in 0..Self::BLOCKS {
                x = b.block(&format!("decoder.up_blocks.{level}.resnets.{block}"), image, ins, outs, x);
                ins = outs;
            }
            if level + 1 < Self::LEVELS.len() {
                let doubled = Doubled { image, channels: ins, elem: BF };
                image = image.doubled();
                let up = b.slot(&[x], image, ins);
                b.p.call(format!("level {level}: doubled"), doubled.kernel(), doubled.groups(), &[(x, 0), (up, 0)], 0.0);
                x = b.slot(&[up], image, ins);
                b.conv(&format!("decoder.up_blocks.{level}.upsamplers.0.conv"), image, 9, ins, ins, up, x, None);
            }
        }

        // The last norm and the convolution to red, green and blue.
        let normed = b.slot(&[x], image, ins);
        b.norm("decoder.conv_norm_out", image, ins, x, normed, true, false);
        let picture = b.p.buffer("picture", image.bytes(Self::HELD, BF), Kind::Output);
        b.conv("decoder.conv_out", image, 9, ins, Self::HELD, normed, picture, None);
        b.p
    }

    /// The picture's bytes, three a pixel (red, green, blue), from the plan's `picture` buffer: -1 is black, 1
    /// is white, what is outside is cut.
    pub fn rgb(&self, picture: &[u8]) -> Vec<u8> {
        let image = self.picture();
        let mut rgb = Vec::with_capacity((image.height * image.width * 3) as usize);
        for y in 0..image.height {
            for x in 0..image.width {
                let at = (image.at(y, x) * Self::HELD * 2) as usize;
                for c in 0..3 {
                    let v = crate::flux2::from_bf16(u16::from_le_bytes([picture[at + 2 * c], picture[at + 2 * c + 1]]));
                    rgb.push((127.5 * (v.clamp(-1.0, 1.0) + 1.0)).round() as u8);
                }
            }
        }
        rgb
    }

    /// The same numbers as floats, three a pixel, uncut: what a reference's result is compared with.
    pub fn numbers(&self, picture: &[u8]) -> Vec<f32> {
        let image = self.picture();
        let mut all = Vec::with_capacity((image.height * image.width * 3) as usize);
        for y in 0..image.height {
            for x in 0..image.width {
                let at = (image.at(y, x) * Self::HELD * 2) as usize;
                all.extend((0..3).map(|c| crate::flux2::from_bf16(u16::from_le_bytes([picture[at + 2 * c], picture[at + 2 * c + 1]]))));
            }
        }
        all
    }
}

/// A convolution's or a layer's weights as the card holds them, from the file's f32: `[outs][ins][h][w]` becomes,
/// for each pixel of the window (row by row), `held` rows of `ins` in bf16, the rows past the file's `outs` zeros.
/// A plain layer (`[outs][ins]`) or a bias (`[outs]`) is a window of one pixel.
pub fn window_first(numbers: &[f32], shape: &[u64], held: usize) -> Vec<u8> {
    let outs = shape.first().copied().unwrap_or(1) as usize;
    let ins = shape.get(1).copied().unwrap_or(1) as usize;
    let window = shape.iter().skip(2).product::<u64>() as usize;
    assert!(numbers.len() == outs * ins * window && held >= outs, "the weights are not the shape they say");
    let mut bytes = vec![0u8; window * held * ins * 2];
    for (i, v) in numbers.iter().enumerate() {
        // (The file's order: output, input, then the window's pixel.)
        let (out, input, tap) = (i / (ins * window), (i / window) % ins, i % window);
        let at = ((tap * held + out) * ins + input) * 2;
        bytes[at..at + 2].copy_from_slice(&to_bf16(*v).to_le_bytes());
    }
    bytes
}

/// Fills a decoder's weights from the autoencoder's file. The file holds f32: a norm's weights and biases go to
/// the card as they are, everything else as bf16 (`window_first`), and the latents' scales and shifts are made of
/// their running statistics. A tensor that is missing or not the size the plan expects is said by name.
pub fn weights(gpu: &Gpu, loaded: &Loaded, file: &WeightFile) -> Result<Duration> {
    let start = Instant::now();
    let floats = |name: &str| -> Result<(Vec<f32>, Vec<u64>)> {
        let tensor = file.get(name).with_context(|| format!("{}: the file has no tensor named {name}", file.path().display()))?;
        ensure!(tensor.dtype == Dtype::F32, "{name} is {}, the decoder's file holds f32", tensor.dtype.name());
        Ok((file.bytes(name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(), tensor.shape.clone()))
    };
    for space in loaded.plan.buffers.iter().filter(|b| b.kind == Kind::Weight) {
        let bytes: Vec<u8> = if space.name == Decoder::LATENTS {
            let ((var, _), (mean, _)) = (floats("bn.running_var")?, floats("bn.running_mean")?);
            let scales = var.iter().map(|v| (v + Decoder::LATENT_EPS).sqrt());
            scales.chain(mean.iter().copied()).flat_map(|v| v.to_le_bytes()).collect()
        } else {
            let parts = space.tensors().into_iter().map(floats).collect::<Result<Vec<_>>>()?;
            let numbers: u64 = parts.iter().map(|(n, _)| n.len() as u64).sum();
            if numbers * 4 == space.bytes {
                parts.iter().flat_map(|(n, _)| n.iter().flat_map(|v| v.to_le_bytes())).collect()
            } else if let [(numbers, shape)] = &parts[..] {
                // (One tensor: the buffer may hold more outputs than the file has.)
                let row = numbers.len() as u64 / shape.first().copied().unwrap_or(1).max(1);
                window_first(numbers, shape, (space.bytes / (2 * row.max(1))) as usize)
            } else {
                parts.iter().flat_map(|(n, shape)| window_first(n, shape, shape.first().copied().unwrap_or(1) as usize)).collect()
            }
        };
        if bytes.len() as u64 != space.bytes {
            bail!("{} holds {} bytes once converted, the model expects {}", space.name, bytes.len(), space.bytes);
        }
        gpu.fill(loaded, &space.name, &bytes)?;
    }
    Ok(start.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flux2::from_bf16;

    #[test]
    fn the_decoder_is_laid_out_whole() {
        let decoder = Decoder { rows: 64, cols: 64 };
        let plan = decoder.plan();
        assert_eq!(decoder.picture(), Image::new(1024, 1024));
        // Unpacking and two convolutions; fourteen blocks of eight runs, one more in the two whose channels
        // change; the attention's seven; three doublings of two; the last norm's three and the last layer.
        let (blocks, shortcuts) = (2 + 4 * 3, 2);
        assert_eq!(plan.calls.len(), 3 + blocks * 8 + shortcuts + 7 + 3 * 2 + 4);
        // The three image buffers: the largest uses are the last level's, two at 256 channels and one at 128.
        let last = Image::new(1024, 1024);
        let mut sizes = ["image.a", "image.b", "image.c"].map(|name| plan.buffers[plan.find(name).unwrap()].bytes);
        sizes.sort();
        assert_eq!(sizes, [last.bytes(128, BF), last.bytes(256, BF), last.bytes(256, BF)]);
        assert!(plan.bytes(Kind::Scratch) < 1500 << 20, "{} MB written", plan.bytes(Kind::Scratch) >> 20);
        // The decoder's weights: 49.5 million numbers in bf16, and the norms' in f32.
        assert!((90 << 20..110 << 20).contains(&plan.bytes(Kind::Weight)), "{} MB of weights", plan.bytes(Kind::Weight) >> 20);
        assert!(plan.kernels.len() < 70, "{} kernels", plan.kernels.len());
    }

    #[test]
    fn other_sizes_are_laid_out_with_the_same_runs() {
        // (Not square, small, and the sizes the command names.)
        for (rows, cols) in [(48, 64), (64, 48), (48, 48), (32, 32), (16, 8), (80, 64), (45, 80), (63, 63), (9, 15)] {
            let decoder = Decoder { rows, cols };
            let plan = decoder.plan();
            assert_eq!((plan.calls.len(), decoder.picture()), (134, Image::new(16 * rows, 16 * cols)), "{rows} x {cols}");
            let picture = plan.buffers[plan.find("picture").unwrap()].bytes;
            assert_eq!(picture, decoder.picture().bytes(Decoder::HELD, BF), "{rows} x {cols}");
        }
    }

    #[test]
    fn a_convolution_s_weights_are_held_window_first() {
        // Two outputs, three inputs, a window of 2 x 2: number (out, in, tap) is 100 * out + 10 * in + tap.
        let numbers: Vec<f32> = (0..2 * 3 * 4).map(|i| (100 * (i / 12) + 10 * ((i / 4) % 3) + i % 4) as f32).collect();
        let held = window_first(&numbers, &[2, 3, 2, 2], 4);
        let at = |tap: usize, out: usize, input: usize| {
            let i = ((tap * 4 + out) * 3 + input) * 2;
            from_bf16(u16::from_le_bytes([held[i], held[i + 1]]))
        };
        assert_eq!((held.len(), at(0, 0, 0), at(3, 1, 2), at(2, 0, 1), at(1, 2, 0), at(3, 3, 2)), (4 * 4 * 3 * 2, 0.0, 123.0, 12.0, 0.0, 0.0));
        // A bias: one number an output, zeros after.
        assert_eq!(window_first(&[1.0, 2.0, 3.0], &[3], 16).len(), 32);
    }
}
