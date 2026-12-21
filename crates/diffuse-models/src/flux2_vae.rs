//! FLUX.2's autoencoder, the half that makes a picture of latents: the tokens a sampling ends with, unpacked into
//! an image of 32 channels, then convolutions, group norms, one attention in the middle and three doublings, up
//! to three channels at sixteen times the tokens' grid (black-forest-labs/flux2, `autoencoder.py`).
//!
//! FLUX.1's (which Z-Image decodes with) is the same but for its latents: 16 channels, a fixed scale and shift
//! (from the model's config) where FLUX.2 undoes its statistics, and no 1 x 1 convolution before the decoder.
//!
//! FLUX.1's encoder (Kandinsky ImageSR's way in) is the decoder run backwards: four levels of two blocks, three
//! halvings, the middle's attention, and a convolution to the latents' mean and spread, of which only the mean
//! is computed (the pipelines take the distribution's mode).
//!
//! Every image on the way is laid out with its border of zeros (`diffuse_spirv::image`), so that a convolution is
//! a product on the matrix units. The weights are named as the files name them (the `diffusers` names:
//! `decoder.up_blocks.0` is the first level run, the smallest); they are f32 there and bf16 on the card, a
//! convolution's with its window brought first.

use crate::flux2::{SingleBlock, to_bf16};
use anyhow::{Context, Result, bail, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Conv, Gemm, Plus, Tiling, Window};
use diffuse_spirv::image::{Doubled, GroupNorm, GroupStats, GroupSums, Halved, Image, Spread, Unpatched};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, WeightFile};
use std::time::{Duration, Instant};

/// The decoder for a grid of `rows` x `cols` latent tokens: a picture of `16 * rows` x `16 * cols` pixels.
#[derive(Clone, Copy, Debug)]
pub struct Decoder {
    pub rows: u32,
    pub cols: u32,
    pub latents: Latents,
    /// Channels of the four levels in the order they run; the middle has the first's. `LEVELS`, or `SMALL`.
    pub levels: [u32; 4],
}

/// Which autoencoder's latents the decoder starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Latents {
    /// FLUX.2's: 32 channels, their statistics in the file (`bn.running_var`, `bn.running_mean`), then a 1 x 1
    /// convolution (`post_quant_conv`).
    Flux2,
    /// FLUX.1's: 16 channels, divided by `FLUX1_SCALE` and shifted by `FLUX1_SHIFT`.
    Flux1,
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
        let window = if taps == 9 { Window::ALL } else { Window::ONE };
        let g = Gemm {
            conv: Some(Conv::new(image, window)),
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

    /// The attention in the middle of an autoencoder, on the image in `x` (`w` channels): a group norm, one head
    /// over the pixels, a layer, the result added to `x` in place.
    fn middle(&mut self, name: &str, image: Image, w: u32, x: usize) {
        let pixels = image.height * image.width;
        let rows = |n: u32| pixels as u64 * n as u64 * 2;
        let normed = self.p.buffer("flat.normed", rows(w), Kind::Scratch);
        // (The attention reads whole blocks of keys: past the last pixel, to the end of the last block walked.)
        let slack = SingleBlock::key_slack(pixels) as u64 * 3 * w as u64 * 2;
        let qkv = self.p.buffer("flat.qkv", rows(3 * w) + slack, Kind::Scratch);
        self.p.zeros_from(qkv, rows(3 * w));
        let attended = self.p.buffer("flat.attended", rows(w), Kind::Scratch);
        self.norm(&format!("{name}.group_norm"), image, w, x, normed, false, true);
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let parts = |what: &str| ["to_q", "to_k", "to_v"].map(|layer| format!("{name}.{layer}.{what}"));
        let g = Gemm { bias: true, ..Gemm::new(pixels, 3 * w, w, BF, tile) };
        let weights = self.p.weights(&format!("{name}.to_qkv.weight"), &parts("weight"), (3 * w * w) as u64 * 2);
        let bias = self.p.weights(&format!("{name}.to_qkv.bias"), &parts("bias"), 3 * w as u64 * 2);
        let flops = |outs: u32| 2.0 * pixels as f64 * outs as f64 * w as f64;
        self.p.call("middle: queries, keys, values", g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (qkv, 0), (bias, 0)], flops(3 * w));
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
            shift: 0.0,
            reload: true,
            kv_group: 1,
            causal: false,
            limit: false,
            parts: w / 128,
            walk: SingleBlock::WALK,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        };
        let binds = [(qkv, 0), (qkv, 0), (qkv, 0), (attended, 0)];
        // (The scores are computed once a part of the head.)
        let scores = 2.0 * (w / 128) as f64 * pixels as f64 * pixels as f64 * w as f64;
        self.p.call("middle: attention", attention.kernel(), attention.groups(), &binds, scores + 2.0 * pixels as f64 * pixels as f64 * w as f64);
        let g = Gemm { bias: true, ..Gemm::new(pixels, w, w, BF, tile) };
        let weights = self.p.buffer(&format!("{name}.to_out.0.weight"), (w * w) as u64 * 2, Kind::Weight);
        let bias = self.p.buffer(&format!("{name}.to_out.0.bias"), w as u64 * 2, Kind::Weight);
        self.p.call("middle: attention's layer", g.kernel(), g.groups(), &[(attended, 0), (weights, 0), (normed, 0), (bias, 0)], flops(w));
        let spread = Spread { image, channels: w, elem: BF };
        self.p.call("middle: sum", spread.kernel(), spread.groups(), &[(normed, 0), (x, 0)], 0.0);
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
    /// FLUX.2's decoder.
    pub fn flux2(rows: u32, cols: u32) -> Decoder {
        Decoder { rows, cols, latents: Latents::Flux2, levels: Self::LEVELS }
    }
    /// FLUX.2's decoder as wide as the file's: the published one, or its small one (`SMALL`: the same latents, a
    /// third of the weights), which MOSS-Image ships.
    pub fn flux2_of(file: &WeightFile, rows: u32, cols: u32) -> Result<Decoder> {
        // (Black Forest Labs' own name for it is the same.)
        let name = "decoder.conv_in.weight";
        let tensor = file.get(name).with_context(|| format!("{}: no tensor named {name}", file.path().display()))?;
        let levels = [Self::LEVELS, Self::SMALL].into_iter().find(|l| Some(&(l[0] as u64)) == tensor.shape.first());
        let levels = levels.with_context(|| format!("{}: a decoder of {:?} is not FLUX.2's", file.path().display(), tensor.shape))?;
        Ok(Decoder { levels, ..Decoder::flux2(rows, cols) })
    }
    /// FLUX.1's decoder.
    pub fn flux1(rows: u32, cols: u32) -> Decoder {
        Decoder { rows, cols, latents: Latents::Flux1, levels: Self::LEVELS }
    }
    /// Channels of a latent pixel; a token is a 2 x 2 patch of them.
    pub fn channels(&self) -> u32 {
        match self.latents {
            Latents::Flux2 => 32,
            Latents::Flux1 => 16,
        }
    }
    /// FLUX.2's channels of a latent pixel.
    pub const LATENT: u32 = 32;
    /// FLUX.1's latents are `(pixel - shift) * scale` (its config's `scaling_factor` and `shift_factor`).
    pub const FLUX1_SCALE: f32 = 0.3611;
    pub const FLUX1_SHIFT: f32 = 0.1159;
    /// The buffer of FLUX.1's latents' scales and shifts, made of the two constants.
    pub const FLUX1_LATENTS: &str = "latents.scale+shift";
    /// Groups of a group norm.
    pub const SETS: u32 = 32;
    pub const EPS: f32 = 1e-6;
    /// What is added to the latents' variances before their root.
    pub const LATENT_EPS: f32 = 1e-4;
    /// Channels in the middle, then of the four levels in the order they run; three blocks a level.
    pub const MIDDLE: u32 = 512;
    pub const LEVELS: [u32; 4] = [512, 512, 256, 128];
    /// FLUX.2's small decoder's.
    pub const SMALL: [u32; 4] = [384, 384, 192, 96];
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

    /// Latents (`channels()` of `2 * rows` x `2 * cols` pixels, channel by channel) as the plan's `tokens`: 2 x 2
    /// patches, a token's numbers each channel's four pixels in turn (FLUX.2's order).
    pub fn tokens(&self, latents: &[f32]) -> Vec<f32> {
        let (h, w, c) = (2 * self.rows as usize, 2 * self.cols as usize, self.channels() as usize);
        assert_eq!(latents.len(), c * h * w, "the latents are {c} channels of {h} x {w}");
        let mut tokens = vec![0f32; latents.len()];
        for (i, v) in latents.iter().enumerate() {
            let (ch, y, x) = (i / (h * w), i / w % h, i % w);
            tokens[((y / 2) * (w / 2) + x / 2) * 4 * c + ch * 4 + (y % 2) * 2 + x % 2] = *v;
        }
        tokens
    }

    /// The plan. Given before a run: `tokens`, the latents as a sampling ends with them (`rows * cols` tokens of
    /// `4 * channels()` floats, as `tokens` lays them out). The result is `picture`: `picture()` with `HELD` numbers a pixel in bf16, the first three red,
    /// green and blue from -1 to 1.
    pub fn plan(&self) -> Plan {
        let tokens = self.rows * self.cols;
        assert!(tokens >= 32, "the middle attention takes its queries 128 pixels at a time: 32 tokens at least");
        let mut p = Plan::new();
        let channels = self.channels();
        let given = p.buffer("tokens", tokens as u64 * 4 * channels as u64 * 4, Kind::Input);
        let slots = ["image.a", "image.b", "image.c"].map(|name| p.buffer(name, 0, Kind::Scratch));
        let partial = p.buffer("norm.sums", 0, Kind::Scratch);
        let stats = p.buffer("norm.scales+shifts", self.levels[0] as u64 * 8, Kind::Scratch);
        let mut b = Build { p, slots, partial, stats };

        // The tokens, their scale and shift undone, as an image; then FLUX.2's 1 x 1 convolution and the first.
        let unpatched = Unpatched { rows: self.rows, cols: self.cols, channels, tokens: Elem::F32, elem: BF };
        let mut image = unpatched.image();
        let name = if self.latents == Latents::Flux2 { Self::LATENTS } else { Self::FLUX1_LATENTS };
        let latents = b.p.buffer(name, 8 * channels as u64 * 4, Kind::Weight);
        let z = b.slot(&[], image, channels);
        b.p.call("latents to an image", unpatched.kernel(), unpatched.groups(), &[(given, 0), (latents, 0), (z, 0)], 0.0);
        let q = match self.latents {
            Latents::Flux2 => {
                let q = b.slot(&[z], image, channels);
                b.conv("post_quant_conv", image, 1, channels, channels, z, q, None);
                q
            }
            Latents::Flux1 => z,
        };
        let w = self.levels[0];
        let mut x = b.slot(&[q], image, w);
        b.conv("decoder.conv_in", image, 9, channels, w, q, x, None);

        // The middle: a block, an attention of one head over the pixels, a block.
        x = b.block("decoder.mid_block.resnets.0", image, w, w, x);
        b.middle("decoder.mid_block.attentions.0", image, w, x);
        x = b.block("decoder.mid_block.resnets.1", image, w, w, x);

        // The levels: three blocks, then the image doubled and a convolution over it, but for the last.
        let mut ins = w;
        for (level, outs) in self.levels.into_iter().enumerate() {
            for block in 0..Self::BLOCKS {
                x = b.block(&format!("decoder.up_blocks.{level}.resnets.{block}"), image, ins, outs, x);
                ins = outs;
            }
            if level + 1 < self.levels.len() {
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

/// The encoder for a picture of `height` x `width` pixels (multiples of 8): latents of FLUX.1's 16 channels or
/// FLUX.2's 32, at an eighth of its sides.
#[derive(Clone, Copy, Debug)]
pub struct Encoder {
    pub height: u32,
    pub width: u32,
    pub latents: Latents,
}

impl Encoder {
    /// Channels of the four levels; two blocks a level, the first three followed by a halving.
    pub const LEVELS: [u32; 4] = [128, 256, 512, 512];
    pub const BLOCKS: u32 = 2;
    /// Numbers a pixel of the picture given: red, green, blue, then zeros up to a tile's depth of the matrix units.
    pub const HELD: u32 = 16;
    /// The first convolution's weights, held with `HELD` inputs where the file has 3.
    pub const FIRST: &str = "encoder.conv_in.weight";
    /// FLUX.2's layer after the last convolution.
    const QUANT: &str = "quant_conv.weight";

    /// FLUX.1's encoder.
    pub fn flux1(height: u32, width: u32) -> Encoder {
        Encoder { height, width, latents: Latents::Flux1 }
    }
    /// FLUX.2's: its file has one more layer after the last convolution, a pixel at a time, which is multiplied into that
    /// convolution as the weights load (`weights`).
    pub fn flux2(height: u32, width: u32) -> Encoder {
        Encoder { height, width, latents: Latents::Flux2 }
    }
    /// Channels of the latents: the mean's, the first half of what the encoder ends with.
    pub fn channels(&self) -> u32 {
        Decoder { rows: 0, cols: 0, latents: self.latents, levels: Decoder::LEVELS }.channels()
    }

    pub fn picture(&self) -> Image {
        Image::new(self.height, self.width)
    }
    pub fn image(&self) -> Image {
        Image::new(self.height / 8, self.width / 8)
    }

    /// The plan. Given before a run: `picture`, `picture()` with `HELD` numbers a pixel in bf16, the first three
    /// red, green and blue from -1 to 1 (`given`). The result is `latents`: `image()` with the mean's
    /// `channels()` a pixel, bf16 (`mean` reads it).
    pub fn plan(&self) -> Plan {
        assert!(self.height.is_multiple_of(8) && self.width.is_multiple_of(8), "the encoder halves the picture three times");
        let mut p = Plan::new();
        let mut image = self.picture();
        let given = p.buffer("picture", image.bytes(Self::HELD, BF), Kind::Input);
        let slots = ["image.a", "image.b", "image.c"].map(|name| p.buffer(name, 0, Kind::Scratch));
        let partial = p.buffer("norm.sums", 0, Kind::Scratch);
        let stats = p.buffer("norm.scales+shifts", Decoder::MIDDLE as u64 * 8, Kind::Scratch);
        let mut b = Build { p, slots, partial, stats };

        let mut ins = Self::LEVELS[0];
        let mut x = b.slot(&[], image, ins);
        b.conv("encoder.conv_in", image, 9, Self::HELD, ins, given, x, None);
        // The levels: two blocks, then a convolution of stride 2 (at stride 1, every second pixel kept).
        for (level, outs) in Self::LEVELS.into_iter().enumerate() {
            for block in 0..Self::BLOCKS {
                x = b.block(&format!("encoder.down_blocks.{level}.resnets.{block}"), image, ins, outs, x);
                ins = outs;
            }
            if level + 1 < Self::LEVELS.len() {
                let full = b.slot(&[x], image, ins);
                b.conv(&format!("encoder.down_blocks.{level}.downsamplers.0.conv"), image, 9, ins, ins, x, full, None);
                let halved = Halved { image, channels: ins, elem: BF };
                image = image.halved();
                x = b.slot(&[full], image, ins);
                b.p.call(format!("level {level}: halved"), halved.kernel(), halved.groups(), &[(full, 0), (x, 0)], 0.0);
            }
        }

        // The middle: a block, an attention of one head over the pixels, a block; the last norm and convolution.
        let w = Decoder::MIDDLE;
        x = b.block("encoder.mid_block.resnets.0", image, w, w, x);
        b.middle("encoder.mid_block.attentions.0", image, w, x);
        x = b.block("encoder.mid_block.resnets.1", image, w, w, x);
        let normed = b.slot(&[x], image, w);
        b.norm("encoder.conv_norm_out", image, w, x, normed, true, false);
        let latents = b.p.buffer("latents", image.bytes(self.channels(), BF), Kind::Output);
        b.conv("encoder.conv_out", image, 9, w, self.channels(), normed, latents, None);
        b.p
    }

    /// The plan's `picture` from three numbers a pixel (red, green, blue, -1 to 1, row after row), rounded to bf16
    /// as the reference hands them to its bf16 encoder.
    pub fn given(&self, rgb: &[f32]) -> Vec<u8> {
        let image = self.picture();
        assert_eq!(rgb.len(), (image.height * image.width * 3) as usize, "three numbers a pixel");
        let mut bytes = vec![0u8; image.bytes(Self::HELD, BF) as usize];
        for y in 0..image.height {
            for x in 0..image.width {
                let (from, at) = (((y * image.width + x) * 3) as usize, (image.at(y, x) * Self::HELD * 2) as usize);
                for c in 0..3 {
                    bytes[at + 2 * c..at + 2 * c + 2].copy_from_slice(&to_bf16(rgb[from + c]).to_le_bytes());
                }
            }
        }
        bytes
    }

    /// The latents' mean from the plan's `latents`: `channels()` of `image()`, channel by channel.
    pub fn mean(&self, latents: &[u8]) -> Vec<f32> {
        let image = self.image();
        let (h, w, c) = (image.height as usize, image.width as usize, self.channels() as usize);
        let mut all = vec![0f32; c * h * w];
        for y in 0..h {
            for x in 0..w {
                let at = image.at(y as u32, x as u32) as usize * c * 2;
                for ch in 0..c {
                    all[(ch * h + y) * w + x] = crate::flux2::from_bf16(u16::from_le_bytes([latents[at + 2 * ch], latents[at + 2 * ch + 1]]));
                }
            }
        }
        all
    }
}

/// A convolution's or a layer's weights as the card holds them, from the file's f32: `[outs][ins][h][w]` becomes,
/// for each pixel of the window (row by row), `held` rows of `ins` in bf16, the rows past the file's `outs` zeros
/// (or the file's rows past `held` left out: the encoder computes its mean alone). A plain layer (`[outs][ins]`)
/// or a bias (`[outs]`) is a window of one pixel.
pub fn window_first(numbers: &[f32], shape: &[u64], held: usize) -> Vec<u8> {
    let ins = shape.get(1).copied().unwrap_or(1) as usize;
    window_first_wide(numbers, shape, held, ins)
}

/// The same with each row `wide` numbers, the inputs past the file's zeros (the encoder's first convolution reads
/// pixels of 16 numbers, three of them colours).
pub fn window_first_wide(numbers: &[f32], shape: &[u64], held: usize, wide: usize) -> Vec<u8> {
    let outs = shape.first().copied().unwrap_or(1) as usize;
    let ins = shape.get(1).copied().unwrap_or(1) as usize;
    let window = shape.iter().skip(2).product::<u64>() as usize;
    assert!(numbers.len() == outs * ins * window && wide >= ins, "the weights are not the shape they say");
    let mut bytes = vec![0u8; window * held * wide * 2];
    for (i, v) in numbers.iter().enumerate() {
        // (The file's order: output, input, then the window's pixel.)
        let (out, input, tap) = (i / (ins * window), (i / window) % ins, i % window);
        if out < held {
            let at = ((tap * held + out) * wide + input) * 2;
            bytes[at..at + 2].copy_from_slice(&to_bf16(*v).to_le_bytes());
        }
    }
    bytes
}

/// The name Black Forest Labs' own code gives a tensor the engine names as `diffusers` does: the same weights,
/// the levels counted from the other end in the decoder (`up_blocks.0` is `up.3`), a 1 x 1 convolution where
/// `diffusers` has a layer (the same numbers). `None` where the names are the same.
pub fn bfl_name(name: &str) -> Option<String> {
    let (stem, end) = name.rsplit_once('.')?;
    let parts: Vec<&str> = stem.split('.').collect();
    let renamed = match parts[..] {
        ["post_quant_conv"] => "decoder.post_quant_conv".to_string(),
        ["quant_conv"] => "encoder.quant_conv".to_string(),
        [part, "conv_norm_out"] => format!("{part}.norm_out"),
        [part, "mid_block", "resnets", i, ref rest @ ..] => {
            let block = if i == "0" { "block_1" } else { "block_2" };
            [&[part, "mid", block][..], rest].concat().join(".").replace("conv_shortcut", "nin_shortcut")
        }
        [part, "mid_block", "attentions", "0", ref rest @ ..] => {
            let what = match rest {
                ["group_norm"] => "norm",
                ["to_q"] => "q",
                ["to_k"] => "k",
                ["to_v"] => "v",
                ["to_out", "0"] => "proj_out",
                _ => return None,
            };
            format!("{part}.mid.attn_1.{what}")
        }
        ["decoder", "up_blocks", level, "resnets", block, what] => {
            let level = 3 - level.parse::<u32>().ok()?.min(3);
            format!("decoder.up.{level}.block.{block}.{}", what.replace("conv_shortcut", "nin_shortcut"))
        }
        ["decoder", "up_blocks", level, "upsamplers", "0", "conv"] => format!("decoder.up.{}.upsample.conv", 3 - level.parse::<u32>().ok()?.min(3)),
        ["encoder", "down_blocks", level, "resnets", block, what] => {
            format!("encoder.down.{level}.block.{block}.{}", what.replace("conv_shortcut", "nin_shortcut"))
        }
        ["encoder", "down_blocks", level, "downsamplers", "0", "conv"] => format!("encoder.down.{level}.downsample.conv"),
        _ => return None,
    };
    Some(format!("{renamed}.{end}"))
}

/// A layer of `outs` x `outs` weights (`mix`) over what another makes, as one layer: that one's weights (or its bias), an
/// output's numbers after another's, each output's now the mix of all.
fn mixed(mix: &[f32], outs: usize, numbers: &[f32]) -> Vec<f32> {
    let row = numbers.len() / outs;
    let mut mixed = vec![0f32; numbers.len()];
    for (weights, to) in mix.chunks_exact(outs).zip(mixed.chunks_exact_mut(row)) {
        for (by, from) in weights.iter().zip(numbers.chunks_exact(row)) {
            to.iter_mut().zip(from).for_each(|(to, v)| *to += by * v);
        }
    }
    mixed
}

/// A tensor's numbers and shape, by the engine's name for it.
fn read(file: &WeightFile, name: &str) -> Result<(Vec<f32>, Vec<u64>)> {
    // Older Z-Image imports kept the extra conv2d in the encoder's first and last layers.
    let alternative = || {
        let (stem, end) = name.rsplit_once('.')?;
        match stem {
            "encoder.conv_in" | "encoder.conv_out" => Some(format!("{stem}.conv2d.{end}")),
            _ => bfl_name(name),
        }
    };
    let alias = if file.get(name).is_none() { alternative().filter(|key| file.get(key).is_some()) } else { None };
    let name = alias.as_deref().unwrap_or(name);
    let tensor = file.get(name).with_context(|| format!("{}: the file has no tensor named {name}", file.path().display()))?;
    let bytes = file.bytes(name)?;
    let numbers = match tensor.dtype {
        Dtype::F32 => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        Dtype::BF16 => bytes.as_chunks::<2>().0.iter().map(|b| crate::flux2::from_bf16(u16::from_le_bytes(*b))).collect(),
        _ => bail!("{name} is {}, an autoencoder's file holds f32 or bf16", tensor.dtype.name()),
    };
    Ok((numbers, tensor.shape.clone()))
}

/// FLUX.2's statistics of its latents as the file keeps them: the scale of each of a token's 128 numbers, then the
/// shifts.
pub fn statistics(file: &WeightFile) -> Result<Vec<f32>> {
    let ((var, _), (mean, _)) = (read(file, "bn.running_var")?, read(file, "bn.running_mean")?);
    ensure!(var.len() == 128 && mean.len() == 128, "the latents' statistics are of 128 numbers");
    Ok(var.iter().map(|v| (v + Decoder::LATENT_EPS).sqrt()).chain(mean).collect())
}

/// Fills a decoder's or an encoder's weights from the autoencoder's file. The file holds f32 (FLUX.2's) or bf16 (Z-Image's copy of
/// FLUX.1's): a norm's weights and biases go to the card as f32, everything else as bf16 (`window_first`), and
/// the latents' scales and shifts are made of FLUX.2's running statistics or FLUX.1's constants. A tensor that is
/// missing or not the size the plan expects is said by name.
pub fn weights(gpu: &Gpu, loaded: &Loaded, file: &WeightFile) -> Result<Duration> {
    let start = Instant::now();
    let floats = |name: &str| read(file, name);
    for space in loaded.plan.buffers.iter().filter(|b| b.kind == Kind::Weight) {
        let bytes: Vec<u8> = if space.name == Decoder::LATENTS {
            statistics(file)?.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else if space.name == Decoder::FLUX1_LATENTS {
            let numbers = (space.bytes / 8) as usize;
            let scales = std::iter::repeat_n(1.0 / Decoder::FLUX1_SCALE, numbers);
            scales.chain(std::iter::repeat_n(Decoder::FLUX1_SHIFT, numbers)).flat_map(|v| v.to_le_bytes()).collect()
        } else if space.name == Encoder::FIRST {
            let (numbers, shape) = floats(Encoder::FIRST)?;
            window_first_wide(&numbers, &shape, Encoder::LEVELS[0] as usize, Encoder::HELD as usize)
        } else if space.name.starts_with("encoder.conv_out.") && [Encoder::QUANT, "encoder.quant_conv.weight"].iter().any(|n| file.get(n).is_some()) {
            let ((mix, outs), (numbers, shape)) = (floats(Encoder::QUANT)?, floats(&space.name)?);
            let mut mixed = mixed(&mix, outs[0] as usize, &numbers);
            if space.name.ends_with(".bias") {
                mixed.iter_mut().zip(floats("quant_conv.bias")?.0).for_each(|(v, b)| *v += b);
            }
            window_first(&mixed, &shape, (space.bytes / (2 * shape.iter().skip(1).product::<u64>())) as usize)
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
        let decoder = Decoder::flux2(64, 64);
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
    fn the_small_decoder_is_laid_out_whole() {
        let (small, full) = (Decoder { levels: Decoder::SMALL, ..Decoder::flux2(64, 64) }.plan(), Decoder::flux2(64, 64).plan());
        assert_eq!(small.calls.len(), full.calls.len());
        // Numbers of the published small decoder: 27.8 million (its norms' in floats).
        assert_eq!(small.buffers[small.find("decoder.conv_in.weight").unwrap()].bytes, 9 * 384 * 32 * 2);
        let ratio = small.bytes(Kind::Weight) as f64 / full.bytes(Kind::Weight) as f64;
        assert!((0.55..0.58).contains(&ratio), "{ratio}");
    }

    #[test]
    fn other_sizes_are_laid_out_with_the_same_runs() {
        // (Not square, small, and the sizes the command names.)
        for (rows, cols) in [(48, 64), (64, 48), (48, 48), (32, 32), (16, 8), (80, 64), (45, 80), (63, 63), (9, 15)] {
            let decoder = Decoder::flux2(rows, cols);
            let plan = decoder.plan();
            assert_eq!((plan.calls.len(), decoder.picture()), (134, Image::new(16 * rows, 16 * cols)), "{rows} x {cols}");
            let picture = plan.buffers[plan.find("picture").unwrap()].bytes;
            assert_eq!(picture, decoder.picture().bytes(Decoder::HELD, BF), "{rows} x {cols}");
        }
    }

    #[test]
    fn flux1_s_decoder_starts_from_16_channels_without_the_first_layer() {
        let (flux1, flux2) = (Decoder::flux1(32, 48).plan(), Decoder::flux2(32, 48).plan());
        assert_eq!(flux1.calls.len() + 1, flux2.calls.len());
        assert!(flux1.find("post_quant_conv.weight").is_none() && flux1.find(Decoder::FLUX1_LATENTS).is_some());
        assert_eq!(flux1.buffers[flux1.find("decoder.conv_in.weight").unwrap()].bytes, 9 * 512 * 16 * 2);
        // A token's numbers: channel 1's four pixels are numbers 4 to 7.
        let decoder = Decoder::flux1(1, 2);
        let latents: Vec<f32> = (0..16 * 2 * 4).map(|i| i as f32).collect();
        let tokens = decoder.tokens(&latents);
        assert_eq!(&tokens[4..8], &[8.0, 9.0, 12.0, 13.0]);
        assert_eq!(tokens[64], 2.0);
    }

    #[test]
    fn flux1_s_encoder_is_laid_out_whole() {
        let encoder = Encoder::flux1(1024, 1024);
        let plan = encoder.plan();
        assert_eq!(encoder.image(), Image::new(128, 128));
        // Two convolutions; ten blocks of eight runs, one more in the two whose channels change; three halvings
        // of two; the attention's seven; the last norm's three.
        assert_eq!(plan.calls.len(), 2 + 10 * 8 + 2 + 3 * 2 + 7 + 3);
        let latents = plan.buffers[plan.find("latents").unwrap()].bytes;
        assert_eq!(latents, Image::new(128, 128).bytes(16, BF));
        assert_eq!(plan.buffers[plan.find(Encoder::FIRST).unwrap()].bytes, 9 * 128 * 16 * 2);
        assert_eq!(plan.buffers[plan.find("encoder.conv_out.weight").unwrap()].bytes, 9 * 16 * 512 * 2);
        // The encoder's weights: 34.2 million numbers in bf16, less the spread's half of the last convolution.
        assert!((60 << 20..75 << 20).contains(&plan.bytes(Kind::Weight)), "{} MB of weights", plan.bytes(Kind::Weight) >> 20);
        // A pixel given: its colours, then zeros.
        let given = Encoder::flux1(8, 8).given(&[0.5; 8 * 8 * 3]);
        let at = Image::new(8, 8).at(0, 0) as usize * 32;
        assert_eq!((from_bf16(u16::from_le_bytes([given[at + 4], given[at + 5]])), given[at + 6]), (0.5, 0));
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
        // The first output alone, its rows four numbers wide.
        let wide = window_first_wide(&numbers, &[2, 3, 2, 2], 1, 4);
        let at = |tap: usize, input: usize| from_bf16(u16::from_le_bytes([wide[(tap * 4 + input) * 2], wide[(tap * 4 + input) * 2 + 1]]));
        assert_eq!((wide.len(), at(3, 2), at(1, 3)), (4 * 4 * 2, 23.0, 0.0));
    }

    #[test]
    fn every_weight_is_found_in_black_forest_labs_names() {
        // The tensors of FLUX.2's autoencoder as ComfyUI downloads it (Comfy-Org/Flux-2-Klein-4B, revision 5b3abca).
        let bfl: std::collections::HashSet<&str> = include_str!("flux2_vae_bfl_names.txt").lines().collect();
        let plans = [Decoder::flux2(64, 64).plan(), Encoder::flux1(1024, 1024).plan(), Encoder::flux2(1024, 1024).plan()];
        let mut seen = 0;
        for plan in &plans {
            for space in plan.buffers.iter().filter(|b| b.kind == Kind::Weight && b.name != Decoder::LATENTS) {
                for name in space.tensors() {
                    let theirs = bfl_name(name).unwrap_or_else(|| name.to_string());
                    assert!(bfl.contains(theirs.as_str()), "{name} is read as {theirs}, which the file does not hold");
                    seen += 1;
                }
            }
        }
        assert!(seen > 200, "{seen} tensors");
        assert_eq!(bfl_name("decoder.up_blocks.0.upsamplers.0.conv.weight").as_deref(), Some("decoder.up.3.upsample.conv.weight"));
        assert_eq!(bfl_name("decoder.conv_in.weight"), None);
    }
}
