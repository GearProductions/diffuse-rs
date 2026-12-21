//! Qwen-Image's autoencoder (`AutoencoderKLQwenImage`, Wan 2.1's design) for one picture: latents of 16 channels
//! at an eighth of its sides. Its convolutions are causal in time (3 x 3 x 3, the two frames before read as
//! zeros at the first frame), so for a picture alone each is its last frame's 3 x 3 window, and its changes in
//! time (`time_conv`) are not run at all (`diffusers` skips them at the first frame).
//!
//! The decoder: the latents times their channels' spreads plus their means (the model's config), a 1 x 1
//! convolution (`post_quant_conv`), a convolution to 384 channels, the middle (a block, an attention of one head
//! over the pixels, a block), four levels of three blocks with a doubling between them (nearest pixels, then a
//! convolution to half the channels), and pixel norm, SiLU and a convolution to red, green and blue. A block:
//! pixel norm with weights and SiLU, a convolution, twice, added to the input (through a 1 x 1 convolution when
//! the channels change).
//!
//! The encoder: a convolution from red, green and blue to 96 channels, four levels of two blocks with a halving
//! between them (one row and one column of zeros after the picture, a convolution of stride 2), the middle, pixel
//! norm, SiLU, a convolution to 32 channels and a 1 x 1 one (`quant_conv`), of which only the 16 means are
//! computed (the pipeline takes the distribution's mode).
//!
//! Every image is laid out as `diffuse_spirv::image` lays it out (in its border of zeros), so a convolution is a
//! product on the matrix units, as FLUX's autoencoder is (`flux2_vae`).

use crate::flux2::{SingleBlock, from_bf16, to_bf16};
use crate::flux2_vae::{window_first, window_first_wide};
use crate::klein::Held;
use anyhow::{Context, Result, bail};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Conv, Gemm, Plus, Tiling, Window};
use diffuse_spirv::image::{Doubled, Halved, Image, PixelRms, Spread, Unpatched};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, WeightFile};
use std::time::{Duration, Instant};

const BF: Elem = Elem::Bf16;
/// Channels of a latent pixel.
pub const LATENT: u32 = 16;
/// Channels of the middle; of the decoder's four levels as they run, and of the encoder's.
const MIDDLE: u32 = 384;
const UP: [u32; 4] = [384, 384, 192, 96];
const DOWN: [u32; 4] = [96, 192, 384, 384];
/// What is added to a pixel's mean square: `F.normalize`'s floor (1e-12 on the norm) is far below any pixel's.
const EPS: f32 = 1e-24;
/// The latents' means and spreads (the autoencoder's config, `latents_mean` and `latents_std`).
pub const MEANS: [f32; 16] =
    [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921];
pub const SPREADS: [f32; 16] =
    [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916];
/// Numbers a pixel of a picture on the card: red, green, blue, then zeros up to a tile of the matrix units.
pub const HELD: u32 = 16;
/// The buffer of the latents' spreads and means, made of the two constants.
const STATS: &str = "latents.spreads+means";
/// The encoder's first convolution's weights, held with `HELD` inputs where the file has 3.
const FIRST: &str = "encoder.conv_in.weight";

/// How the matrix units hold a convolution's tiles: by workgroup where the sizes allow it, by subgroup else.
fn tiling(outs: u32, ins: u32) -> Tiling {
    if outs >= 128 && ins.is_multiple_of(64) { Tiling::workgroup(128, 128, 128, 64) } else { Tiling::subgroup(4, (outs / 16).min(4), 16) }
}

/// The plan as it is built: the images on the way live in three buffers, each as large as its largest use.
struct Build {
    p: Plan,
    slots: [usize; 3],
}

impl Build {
    fn new() -> Build {
        let mut p = Plan::new();
        let slots = ["image.a", "image.b", "image.c"].map(|name| p.buffer(name, 0, Kind::Scratch));
        Build { p, slots }
    }

    /// One of the three image buffers that is none of `busy`, made large enough for `image` with `channels`.
    fn slot(&mut self, busy: &[usize], image: Image, channels: u32) -> usize {
        let need = image.bytes(channels, BF);
        let free = || self.slots.iter().copied().filter(|s| !busy.contains(s));
        let fits = free().filter(|s| self.p.buffers[*s].bytes >= need).min_by_key(|s| self.p.buffers[*s].bytes);
        let slot = fits.or_else(|| free().max_by_key(|s| self.p.buffers[*s].bytes)).expect("three buffers are enough for a block");
        let space = &mut self.p.buffers[slot];
        space.bytes = space.bytes.max(need);
        slot
    }

    /// A pixel norm of `from` into `to` with the weights `{name}.gamma`, then SiLU if `swish`.
    fn norm(&mut self, name: &str, image: Image, channels: u32, from: usize, to: usize, swish: bool, flat: bool) {
        let gamma = self.p.buffer(&format!("{name}.gamma"), channels as u64 * 4, Kind::Weight);
        let norm = PixelRms { image, channels, eps: EPS, elem: BF, swish, flat };
        self.p.call(format!("{name}: norm"), norm.kernel(), norm.groups(), &[(from, 0), (gamma, 0), (to, 0)], 0.0);
    }

    /// A convolution of `from` (`ins` channels) into `to` (`outs`), with its bias, added to `start` if there is one.
    /// `taps` is 9 or 1.
    fn conv(&mut self, name: &str, image: Image, taps: u32, ins: u32, outs: u32, from: usize, to: usize, start: Option<usize>) {
        let window = if taps == 9 { Window::ALL } else { Window::ONE };
        let g = Gemm {
            conv: Some(Conv::new(image, window)),
            bias: true,
            plus: start.map(|_| Plus::Start),
            panel: 0,
            ..Gemm::new(image.pixels(), outs, ins, BF, tiling(outs, ins))
        };
        let weights = self.p.buffer(&format!("{name}.weight"), (taps * outs * ins) as u64 * 2, Kind::Weight);
        let bias = self.p.buffer(&format!("{name}.bias"), outs as u64 * 2, Kind::Weight);
        let mut binds = vec![(from, 0), (weights, 0), (to, 0)];
        binds.extend(start.map(|s| (s, 0)));
        binds.push((bias, 0));
        let flops = 2.0 * (image.height * image.width) as f64 * (taps * outs) as f64 * ins as f64;
        self.p.call(format!("{name}: convolution"), g.kernel(), g.groups(), &binds, flops);
    }

    /// The attention in the middle, on the image in `x`: a pixel norm, one head of 384 over the pixels, a layer,
    /// the result added to `x` in place.
    fn middle(&mut self, name: &str, image: Image, x: usize) {
        let (w, pixels) = (MIDDLE, image.height * image.width);
        let rows = |n: u32| pixels as u64 * n as u64 * 2;
        let normed = self.p.buffer("flat.normed", rows(w), Kind::Scratch);
        // (The attention reads whole blocks of keys: past the last pixel, to the end of the last block walked.)
        let slack = SingleBlock::key_slack(pixels) as u64 * 3 * w as u64 * 2;
        let qkv = self.p.buffer("flat.qkv", rows(3 * w) + slack, Kind::Scratch);
        self.p.zeros_from(qkv, rows(3 * w));
        let attended = self.p.buffer("flat.attended", rows(w), Kind::Scratch);
        self.norm(&format!("{name}.norm"), image, w, x, normed, false, true);
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let g = Gemm { bias: true, ..Gemm::new(pixels, 3 * w, w, BF, tile) };
        let weights = self.p.buffer(&format!("{name}.to_qkv.weight"), (3 * w * w) as u64 * 2, Kind::Weight);
        let bias = self.p.buffer(&format!("{name}.to_qkv.bias"), 3 * w as u64 * 2, Kind::Weight);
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
        let scores = 2.0 * (w / 128) as f64 * pixels as f64 * pixels as f64 * w as f64;
        self.p.call("middle: attention", attention.kernel(), attention.groups(), &binds, scores + 2.0 * pixels as f64 * pixels as f64 * w as f64);
        let g = Gemm { bias: true, ..Gemm::new(pixels, w, w, BF, tile) };
        let weights = self.p.buffer(&format!("{name}.proj.weight"), (w * w) as u64 * 2, Kind::Weight);
        let bias = self.p.buffer(&format!("{name}.proj.bias"), w as u64 * 2, Kind::Weight);
        self.p.call("middle: attention's layer", g.kernel(), g.groups(), &[(attended, 0), (weights, 0), (normed, 0), (bias, 0)], flops(w));
        let spread = Spread { image, channels: w, elem: BF };
        self.p.call("middle: sum", spread.kernel(), spread.groups(), &[(normed, 0), (x, 0)], 0.0);
    }

    /// A residual block on the image in `x`. Returns where the result is.
    fn block(&mut self, name: &str, image: Image, ins: u32, outs: u32, x: usize) -> usize {
        let normed = self.slot(&[x], image, ins.max(outs));
        self.norm(&format!("{name}.norm1"), image, ins, x, normed, true, false);
        let h = self.slot(&[x, normed], image, outs);
        self.conv(&format!("{name}.conv1"), image, 9, ins, outs, normed, h, None);
        self.norm(&format!("{name}.norm2"), image, outs, h, normed, true, false);
        if ins == outs {
            self.conv(&format!("{name}.conv2"), image, 9, outs, outs, normed, h, Some(x));
            h
        } else {
            self.conv(&format!("{name}.conv_shortcut"), image, 1, ins, outs, x, h, None);
            let out = self.slot(&[normed, h], image, outs);
            self.conv(&format!("{name}.conv2"), image, 9, outs, outs, normed, out, Some(h));
            out
        }
    }

    /// The middle: a block, the attention, a block.
    fn mid(&mut self, part: &str, image: Image, x: usize) -> usize {
        let x = self.block(&format!("{part}.mid_block.resnets.0"), image, MIDDLE, MIDDLE, x);
        self.middle(&format!("{part}.mid_block.attentions.0"), image, x);
        self.block(&format!("{part}.mid_block.resnets.1"), image, MIDDLE, MIDDLE, x)
    }
}

/// The decoder for a grid of `rows` x `cols` latent tokens (2 x 2 latent pixels each): a picture of `16 * rows`
/// x `16 * cols` pixels.
#[derive(Clone, Copy, Debug)]
pub struct Decoder {
    pub rows: u32,
    pub cols: u32,
}

impl Decoder {
    pub fn picture(&self) -> Image {
        Image::new(16 * self.rows, 16 * self.cols)
    }

    /// The plan. Given before a run: `tokens`, the latents as the transformer makes them (`rows * cols` tokens of
    /// 64 floats: each channel's 2 x 2 pixels in turn), normalised. The result is `picture`: `picture()` with
    /// `HELD` numbers a pixel in bf16, the first three red, green and blue from -1 to 1.
    pub fn plan(&self) -> Plan {
        assert!(self.rows * self.cols >= 32, "the middle attention takes its queries 128 pixels at a time: 32 tokens at least");
        let mut b = Build::new();
        let given = b.p.buffer("tokens", (self.rows * self.cols * 4 * LATENT) as u64 * 4, Kind::Input);
        let unpatched = Unpatched { rows: self.rows, cols: self.cols, channels: LATENT, tokens: Elem::F32, elem: BF };
        let mut image = unpatched.image();
        let stats = b.p.buffer(STATS, 8 * 4 * LATENT as u64, Kind::Weight);
        let z = b.slot(&[], image, LATENT);
        b.p.call("latents to an image", unpatched.kernel(), unpatched.groups(), &[(given, 0), (stats, 0), (z, 0)], 0.0);
        let q = b.slot(&[z], image, LATENT);
        b.conv("post_quant_conv", image, 1, LATENT, LATENT, z, q, None);
        let mut x = b.slot(&[q], image, MIDDLE);
        b.conv("decoder.conv_in", image, 9, LATENT, MIDDLE, q, x, None);
        x = b.mid("decoder", image, x);

        // The levels: three blocks, then the image doubled and a convolution to half the channels, but for the last.
        let mut ins = MIDDLE;
        for (level, outs) in UP.into_iter().enumerate() {
            for block in 0..3 {
                x = b.block(&format!("decoder.up_blocks.{level}.resnets.{block}"), image, ins, outs, x);
                ins = outs;
            }
            if level + 1 < UP.len() {
                let doubled = Doubled { image, channels: ins, elem: BF };
                image = image.doubled();
                let up = b.slot(&[x], image, ins);
                b.p.call(format!("level {level}: doubled"), doubled.kernel(), doubled.groups(), &[(x, 0), (up, 0)], 0.0);
                x = b.slot(&[up], image, ins / 2);
                b.conv(&format!("decoder.up_blocks.{level}.upsamplers.0.resample.1"), image, 9, ins, ins / 2, up, x, None);
                ins /= 2;
            }
        }
        let normed = b.slot(&[x], image, ins);
        b.norm("decoder.norm_out", image, ins, x, normed, true, false);
        let picture = b.p.buffer("picture", image.bytes(HELD, BF), Kind::Output);
        b.conv("decoder.conv_out", image, 9, ins, HELD, normed, picture, None);
        b.p
    }

    /// The picture's numbers, three a pixel (red, green, blue), from the plan's `picture` buffer, cut to -1..1 as
    /// `diffusers` cuts them.
    pub fn numbers(&self, picture: &[u8]) -> Vec<f32> {
        let image = self.picture();
        let mut all = Vec::with_capacity((image.height * image.width * 3) as usize);
        for y in 0..image.height {
            for x in 0..image.width {
                let at = (image.at(y, x) * HELD * 2) as usize;
                all.extend((0..3).map(|c| from_bf16(u16::from_le_bytes([picture[at + 2 * c], picture[at + 2 * c + 1]])).clamp(-1.0, 1.0)));
            }
        }
        all
    }

    /// The picture's bytes, three a pixel: `(v + 1) / 2` of 255, rounded.
    pub fn rgb(&self, picture: &[u8]) -> Vec<u8> {
        self.numbers(picture).iter().map(|v| (127.5 * (v + 1.0)).round() as u8).collect()
    }
}

/// The encoder for a picture of `height` x `width` pixels (multiples of 8).
#[derive(Clone, Copy, Debug)]
pub struct Encoder {
    pub height: u32,
    pub width: u32,
}

impl Encoder {
    pub fn picture(&self) -> Image {
        Image::new(self.height, self.width)
    }
    pub fn latents(&self) -> Image {
        Image::new(self.height / 8, self.width / 8)
    }

    /// The plan. Given before a run: `picture`, `picture()` with `HELD` numbers a pixel in bf16, the first three
    /// red, green and blue from -1 to 1 (`given`). The result is `latents`: `latents()` with the means' 16
    /// channels a pixel, bf16 (`tokens` reads them).
    pub fn plan(&self) -> Plan {
        assert!(self.height.is_multiple_of(8) && self.width.is_multiple_of(8), "the encoder halves the picture three times");
        assert!(self.height * self.width >= 128 * 64, "the middle attention takes its queries 128 pixels at a time");
        let mut b = Build::new();
        let mut image = self.picture();
        let given = b.p.buffer("picture", image.bytes(HELD, BF), Kind::Input);
        let mut ins = DOWN[0];
        let mut x = b.slot(&[], image, ins);
        b.conv("encoder.conv_in", image, 9, HELD, ins, given, x, None);
        // The levels: two blocks, then a convolution of stride 2 (at stride 1, every second pixel kept). The
        // file numbers the blocks and the halvings in one list.
        let mut at = 0;
        for (level, outs) in DOWN.into_iter().enumerate() {
            for _ in 0..2 {
                x = b.block(&format!("encoder.down_blocks.{at}"), image, ins, outs, x);
                ins = outs;
                at += 1;
            }
            if level + 1 < DOWN.len() {
                let full = b.slot(&[x], image, ins);
                b.conv(&format!("encoder.down_blocks.{at}.resample.1"), image, 9, ins, ins, x, full, None);
                let halved = Halved { image, channels: ins, elem: BF };
                image = image.halved();
                x = b.slot(&[full], image, ins);
                b.p.call(format!("level {level}: halved"), halved.kernel(), halved.groups(), &[(full, 0), (x, 0)], 0.0);
                at += 1;
            }
        }
        x = b.mid("encoder", image, x);
        let normed = b.slot(&[x], image, MIDDLE);
        b.norm("encoder.norm_out", image, MIDDLE, x, normed, true, false);
        let both = b.slot(&[normed], image, 2 * LATENT);
        b.conv("encoder.conv_out", image, 9, MIDDLE, 2 * LATENT, normed, both, None);
        let latents = b.p.buffer("latents", image.bytes(LATENT, BF), Kind::Output);
        b.conv("quant_conv", image, 1, 2 * LATENT, LATENT, both, latents, None);
        b.p
    }

    /// The plan's `picture` from three numbers a pixel (red, green, blue, -1 to 1, row after row).
    pub fn given(&self, rgb: &[f32]) -> Vec<u8> {
        let image = self.picture();
        assert_eq!(rgb.len(), (image.height * image.width * 3) as usize, "three numbers a pixel");
        let mut bytes = vec![0u8; image.bytes(HELD, BF) as usize];
        for y in 0..image.height {
            for x in 0..image.width {
                let (from, at) = (((y * image.width + x) * 3) as usize, (image.at(y, x) * HELD * 2) as usize);
                for c in 0..3 {
                    bytes[at + 2 * c..at + 2 * c + 2].copy_from_slice(&to_bf16(rgb[from + c]).to_le_bytes());
                }
            }
        }
        bytes
    }

    /// The latents as the transformer reads them, from the plan's `latents`: normalised (`(x - mean) / spread`)
    /// and packed into tokens of 2 x 2 pixels, each channel's four pixels in turn.
    pub fn tokens(&self, latents: &[u8]) -> Vec<f32> {
        let image = self.latents();
        let (rows, cols, c) = (image.height / 2, image.width / 2, LATENT as usize);
        let mut tokens = vec![0f32; (rows * cols) as usize * 4 * c];
        for y in 0..image.height {
            for x in 0..image.width {
                let at = image.at(y, x) as usize * c * 2;
                let token = ((y / 2) * cols + x / 2) as usize * 4 * c;
                let place = ((y % 2) * 2 + x % 2) as usize;
                for ch in 0..c {
                    let v = from_bf16(u16::from_le_bytes([latents[at + 2 * ch], latents[at + 2 * ch + 1]]));
                    tokens[token + ch * 4 + place] = (v - MEANS[ch]) / SPREADS[ch];
                }
            }
        }
        tokens
    }
}

/// A picture (`rgb`, row after row, of `width` x `height`) as the transformer's tokens: the encoder put on the card, run and
/// freed.
pub fn encoded(gpu: &Gpu, file: &WeightFile, rgb: &[u8], (width, height): (u32, u32)) -> Result<Vec<f32>> {
    let encoder = Encoder { height, width };
    let held = Held::new(gpu, encoder.plan())?;
    weights(gpu, &held, file)?;
    let given: Vec<f32> = rgb.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
    gpu.fill(&held, "picture", &encoder.given(&given))?;
    gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
    Ok(encoder.tokens(&gpu.read(&held, "latents")?))
}

/// Fills a decoder's or an encoder's weights from the autoencoder's file (bf16): a norm's weights go to the card
/// as floats; a convolution's as bf16, its last frame's window first (`window_first`); the latents' spreads and
/// means are made of the config's constants. A tensor that is missing or not the size the plan expects is said by
/// name.
pub fn weights(gpu: &Gpu, loaded: &Loaded, file: &WeightFile) -> Result<Duration> {
    let start = Instant::now();
    let floats = |name: &str| -> Result<(Vec<f32>, Vec<u64>)> {
        let theirs = if file.get(name).is_some() { name.to_string() } else { wan_name(name) };
        let name = theirs.as_str();
        let tensor = file.get(name).with_context(|| format!("{}: the file has no tensor named {name}", file.path().display()))?;
        let bytes = file.bytes(name)?;
        let numbers = match tensor.dtype {
            Dtype::F32 => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            Dtype::BF16 => bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect(),
            _ => bail!("{name} is {}, the autoencoder's file holds f32 or bf16", tensor.dtype.name()),
        };
        Ok((numbers, tensor.shape.clone()))
    };
    // A convolution in time and space ([outs][ins][frames][h][w]): its last frame's window, as a 2-D one.
    let last_frame = |(numbers, shape): (Vec<f32>, Vec<u64>)| -> (Vec<f32>, Vec<u64>) {
        if shape.len() != 5 {
            return (numbers, shape);
        }
        let (outer, frames, window) = ((shape[0] * shape[1]) as usize, shape[2] as usize, (shape[3] * shape[4]) as usize);
        let kept = (0..outer).flat_map(|i| numbers[(i * frames + frames - 1) * window..][..window].iter().copied()).collect();
        (kept, vec![shape[0], shape[1], shape[3], shape[4]])
    };
    for space in loaded.plan.buffers.iter().filter(|b| b.kind == Kind::Weight) {
        let bytes: Vec<u8> = if space.name == STATS {
            let spreads = (0..4 * LATENT as usize).map(|i| SPREADS[i / 4]);
            let means = (0..4 * LATENT as usize).map(|i| MEANS[i / 4]);
            spreads.chain(means).flat_map(|v| v.to_le_bytes()).collect()
        } else if space.name.ends_with(".gamma") {
            floats(&space.name)?.0.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else if space.name == FIRST {
            let (numbers, shape) = last_frame(floats(FIRST)?);
            window_first_wide(&numbers, &shape, DOWN[0] as usize, HELD as usize)
        } else {
            let (numbers, shape) = last_frame(floats(&space.name)?);
            let row = numbers.len() as u64 / shape.first().copied().unwrap_or(1).max(1);
            // (The buffer may hold fewer outputs than the file has, or more: the means alone, a picture's
            // channels padded.)
            window_first(&numbers, &shape, (space.bytes / (2 * row.max(1))) as usize)
        };
        if bytes.len() as u64 != space.bytes {
            bail!("{} holds {} bytes once converted, the model expects {}", space.name, bytes.len(), space.bytes);
        }
        gpu.fill(loaded, &space.name, &bytes)?;
    }
    Ok(start.elapsed())
}

/// A tensor's name in the files that keep Wan 2.1's own names (ComfyUI's `qwen_image_vae.safetensors`), from its
/// name in diffusers' (the plans'). The same numbers under other names.
fn wan_name(name: &str) -> String {
    for (ours, theirs) in [("post_quant_conv.", "conv2."), ("quant_conv.", "conv1.")] {
        if let Some(rest) = name.strip_prefix(ours) {
            return format!("{theirs}{rest}");
        }
    }
    let Some((half, rest)) = name.split_once('.') else { return name.to_string() };
    for (ours, theirs) in [("conv_in.", "conv1."), ("norm_out.", "head.0."), ("conv_out.", "head.2.")] {
        if let Some(rest) = rest.strip_prefix(ours) {
            return format!("{half}.{theirs}{rest}");
        }
    }
    let parts: Vec<&str> = rest.split('.').collect();
    let number = |i: usize| parts.get(i).and_then(|p| p.parse::<usize>().ok()).unwrap_or(0);
    // (Where the layer is, and how many parts of the name say so. A level of the decoder is three blocks and what
    // doubles the picture, one after another there.)
    let (at, taken) = match parts[..] {
        ["mid_block", "resnets", ..] => (format!("middle.{}", 2 * number(2)), 3),
        ["mid_block", "attentions", ..] => ("middle.1".to_string(), 3),
        ["up_blocks", _, "resnets", ..] => (format!("upsamples.{}", 4 * number(1) + number(3)), 4),
        ["up_blocks", _, "upsamplers", ..] => (format!("upsamples.{}", 4 * number(1) + 3), 4),
        ["down_blocks", ..] => (format!("downsamples.{}", number(1)), 2),
        _ => return name.to_string(),
    };
    let layer = parts[taken..].join(".");
    let renamed =
        [("norm1.", "residual.0."), ("conv1.", "residual.2."), ("norm2.", "residual.3."), ("conv2.", "residual.6."), ("conv_shortcut.", "shortcut.")];
    let layer = renamed.iter().find_map(|(ours, theirs)| layer.strip_prefix(ours).map(|rest| format!("{theirs}{rest}"))).unwrap_or(layer);
    format!("{half}.{at}.{layer}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of the file's tensors that a plan reads (its weight buffers, by name), the latents' constants aside.
    fn read(plan: &Plan) -> Vec<String> {
        let mut names: Vec<String> = plan.buffers.iter().filter(|b| b.kind == Kind::Weight && b.name != STATS).map(|b| b.name.clone()).collect();
        names.sort();
        names
    }

    #[test]
    fn the_decoder_reads_every_tensor_of_its_half_but_the_changes_in_time() {
        let plan = Decoder { rows: 8, cols: 8 }.plan();
        let names = read(&plan);
        // 4 levels: 3 blocks of 6 tensors (+2 for the shortcut of level 1's first), 3 doublings of 2; the middle 2
        // blocks of 6 and an attention of 5; conv_in 2, norm_out 1, conv_out 2, post_quant_conv 2.
        assert_eq!(names.len(), 4 * 3 * 6 + 2 + 3 * 2 + 2 * 6 + 5 + 2 + 1 + 2 + 2);
        assert!(names.contains(&"decoder.up_blocks.1.resnets.0.conv_shortcut.weight".to_string()));
        assert!(!names.iter().any(|n| n.contains("time_conv")));
    }

    #[test]
    fn the_layers_are_found_under_wans_names_too() {
        for (ours, theirs) in [
            ("post_quant_conv.weight", "conv2.weight"),
            ("quant_conv.bias", "conv1.bias"),
            ("decoder.conv_in.weight", "decoder.conv1.weight"),
            ("decoder.mid_block.resnets.1.norm2.gamma", "decoder.middle.2.residual.3.gamma"),
            ("decoder.mid_block.attentions.0.to_qkv.weight", "decoder.middle.1.to_qkv.weight"),
            ("decoder.up_blocks.1.resnets.0.conv_shortcut.weight", "decoder.upsamples.4.shortcut.weight"),
            ("decoder.up_blocks.3.resnets.2.conv2.bias", "decoder.upsamples.14.residual.6.bias"),
            ("decoder.up_blocks.2.upsamplers.0.resample.1.weight", "decoder.upsamples.11.resample.1.weight"),
            ("decoder.norm_out.gamma", "decoder.head.0.gamma"),
            ("encoder.conv_out.weight", "encoder.head.2.weight"),
            ("encoder.down_blocks.4.conv1.weight", "encoder.downsamples.4.residual.2.weight"),
        ] {
            assert_eq!(wan_name(ours), theirs);
        }
    }

    #[test]
    fn the_encoder_reads_the_means_alone() {
        let e = Encoder { height: 128, width: 64 };
        let plan = e.plan();
        let names = read(&plan);
        // 4 levels of 2 blocks of 6 (+2 for the shortcuts of levels 1 and 2), 3 halvings of 2; the middle 17;
        // conv_in 2, norm_out 1, conv_out 2, quant_conv 2.
        assert_eq!(names.len(), 4 * 2 * 6 + 2 * 2 + 3 * 2 + 17 + 2 + 1 + 2 + 2);
        let latents = plan.buffers.iter().find(|b| b.name == "latents").unwrap();
        assert_eq!(latents.bytes, e.latents().bytes(LATENT, BF));
        let quant = plan.buffers.iter().find(|b| b.name == "quant_conv.weight").unwrap();
        assert_eq!(quant.bytes, (LATENT * 2 * LATENT) as u64 * 2);
    }

    #[test]
    fn tokens_hold_each_channel_s_four_pixels_in_turn() {
        let e = Encoder { height: 32, width: 32 };
        let image = e.latents();
        let mut latents = vec![0u8; image.bytes(LATENT, BF) as usize];
        // Channel 3 of latent pixel (1, 2): token (0, 1), its bottom left.
        let at = image.at(1, 2) as usize * LATENT as usize * 2 + 3 * 2;
        latents[at..at + 2].copy_from_slice(&to_bf16(MEANS[3] + 2.0 * SPREADS[3]).to_le_bytes());
        let tokens = e.tokens(&latents);
        assert!((tokens[64 + 3 * 4 + 2] - 2.0).abs() < 0.02);
    }
}
