//! LTX-2.5's video autoencoder's decoder (the convolutional one, `vae/ltx-2.5-video-vae-conv-bf16.safetensors`:
//! `ltx-core`'s `ConvVideoDecoder`) and its latent upsampler (`latent_upscale_models/
//! ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`: `LatentUpsampler`), written from the makers' code and
//! the files.
//!
//! The decoder: the latents times their channels' spreads plus their means, a 3 x 3 x 3 convolution to 1024
//! channels, then five stages of residual blocks (pixel norm, SiLU, convolution, twice) with four spreads between
//! them (a convolution whose channels become frames and pixels: twice the frames and pixels, twice the frames
//! and pixels, twice the frames, twice the pixels; a spread in time drops its first frame), and a last
//! convolution to 48 channels: 4 x 4 pixels of red, green and blue. 8 frames a latent frame after the first, 32
//! x 32 pixels a latent pixel. In time a convolution reads copies of the first and the last frame past the ends.
//!
//! The upsampler: twice the latent pixels. A convolution, a group norm and SiLU, four residual blocks
//! (convolution, group norm, SiLU, convolution, group norm, the input added, SiLU), a 3 x 3 convolution frame by
//! frame to 4096 channels shuffled into 2 x 2 pixels of 1024, four more residual blocks, a convolution back to
//! 128 channels; the latents un-normalised before and normalised after with the autoencoder's statistics. Its
//! convolutions read zeros past the ends.
//!
//! The encoder (the same file's, `ltx-core`'s `VideoEncoder`): frames of `x / 127.5 - 1` patched into 4 x 4 pixels
//! of 48 channels, a convolution to 128, then residual blocks (pixel norm, SiLU, convolution, twice) with four
//! downsamplings between them (a convolution to a part of the channels spread from frames and pixels, plus the
//! input spread the same way with groups of channels averaged): twice fewer pixels, twice fewer frames, twice fewer
//! both, twice fewer both; pixel norm, SiLU and a convolution to the 128 means (its 129th channel, the log variance,
//! is not computed), normalised by the statistics. Its convolutions are causal: in time they read the two frames
//! before (copies of the first before it), none after.
//!
//! Every video on the way is laid out by `diffuse_spirv::video` (frames in their borders, a slot before and after
//! for the padding in time), so a convolution is a product on the matrix units.

use crate::flux2::from_bf16;
use anyhow::{Context, Result, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{Conv, Gemm, Plus, Tiling, Window};
use diffuse_spirv::image::{GroupStats, GroupSums};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::video::{DepthToSpace, Ends, FillEnds, Lead, PixelNorm, SpaceToDepth, Video, VideoGroupNorm, VideoIn, VideoOut};
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, WeightFile};
use std::time::{Duration, Instant};

const BF: Elem = Elem::Bf16;
/// A latent's channels.
const LATENT: u32 = 128;
/// The statistics' tensors, spreads then means, in the video autoencoder's file.
const STATS: [&str; 2] = ["per_channel_statistics.std-of-means", "per_channel_statistics.mean-of-means"];

/// The tiles of a convolution's product: workgroups of 128 x 128 where the channels allow it.
fn tiling(rows: u32, outs: u32, ins: u32) -> Tiling {
    if rows < 128 {
        return Tiling::subgroup((rows / 16).clamp(1, 4), (outs / 16).min(4), 16);
    }
    if outs >= 128 && ins.is_multiple_of(64) { Tiling::workgroup(128, 128, 128, 64) } else { Tiling::subgroup(4, (outs / 16).min(4), 16) }
}

/// A plan as it is built, with buffers grown to their largest use.
struct Build {
    p: Plan,
}

impl Build {
    fn grow(&mut self, buffer: usize, bytes: u64) {
        let space = &mut self.p.buffers[buffer];
        space.bytes = space.bytes.max(bytes);
    }

    /// A 3 x 3 (x 3 if `depth` is 3) convolution of `from` (`ins` channels, slot 0 on for three frames, slot 1 for
    /// one) into `to`'s frames, with its bias, added to `start`'s frames if there is one.
    #[allow(clippy::too_many_arguments)]
    fn conv(&mut self, name: &str, video: Video, depth: u32, ins: u32, outs: u32, from: usize, to: usize, start: Option<usize>) {
        self.conv_to(name, video, depth, ins, outs, from, to, start, BF);
    }

    /// `conv` with its results (and its bias, and `start`) in `out`'s numbers.
    #[allow(clippy::too_many_arguments)]
    fn conv_to(&mut self, name: &str, video: Video, depth: u32, ins: u32, outs: u32, from: usize, to: usize, start: Option<usize>, out: Elem) {
        self.grow(to, video.bytes(outs, out));
        let g = Gemm {
            conv: Some(Conv::video(video.image, Window::ALL, video.frames, depth)),
            bias: true,
            plus: start.map(|_| Plus::Start),
            panel: 0,
            out,
            ..Gemm::new(video.image.pixels() * video.frames, outs, ins, BF, tiling(video.image.pixels() * video.frames, outs, ins))
        };
        let weights = self.p.buffer(&format!("{name}.weight"), (depth * 9 * outs * ins) as u64 * 2, Kind::Weight);
        // (A bias of floats is made floats as it loads: `weights`.)
        let bias = self.p.buffer(&format!("{name}.bias"), outs as u64 * out.bytes() as u64, Kind::Weight);
        let a_at = if depth == 3 { 0 } else { video.slot_bytes(1, ins, BF) };
        let mut binds = vec![(from, a_at), (weights, 0), (to, video.slot_bytes(1, outs, out))];
        binds.extend(start.map(|s| (s, video.slot_bytes(1, outs, out))));
        binds.push((bias, 0));
        let flops = 2.0 * (video.frames * video.image.height * video.image.width) as f64 * (depth * 9 * outs) as f64 * ins as f64;
        self.p.call(format!("{name}: convolution"), g.kernel(), g.groups(), &binds, flops);
    }

    /// The pixel norm and SiLU of `from` into `to`, its ends copies.
    fn pixel_norm(&mut self, name: &str, video: Video, channels: u32, from: usize, to: usize) {
        self.grow(to, video.bytes(channels, BF));
        let k = PixelNorm { video, channels, eps: 1e-8, silu: true, ends: Ends::Copies, elem: BF };
        self.p.call(format!("{name}: pixel norm"), k.kernel(), k.groups(), &[(from, 0), (to, 0)], 0.0);
    }

    /// A group norm (32 groups, eps 1e-5, with its weights) of `from`'s frames into `to`, plus `residual` if there
    /// is one, then SiLU; the ends zeros.
    fn group_norm(&mut self, name: &str, video: Video, channels: u32, from: usize, to: usize, residual: Option<usize>, partial: usize, stats: usize) {
        self.grow(to, video.bytes(channels, BF));
        let sums = GroupSums { image: video.tall(), channels, sets: 32, elem: BF };
        self.grow(partial, sums.bytes());
        self.p.call(format!("{name}: sums"), sums.kernel(), sums.groups(), &[(from, video.slot_bytes(1, channels, BF)), (partial, 0)], 0.0);
        let count = (video.frames * video.image.height * video.image.width * (channels / 32)) as f32;
        let stat = GroupStats { chunks: sums.groups()[0], channels, sets: 32, count, eps: 1e-5 };
        let affine = self.p.weights(&format!("{name}.weight+bias"), &[format!("{name}.weight"), format!("{name}.bias")], channels as u64 * 8);
        self.p.call(format!("{name}: statistics"), stat.kernel(), stat.groups(), &[(partial, 0), (affine, 0), (stats, 0)], 0.0);
        let k = VideoGroupNorm { video, channels, residual: residual.is_some(), silu: true, ends: Ends::Zeros, elem: BF };
        let mut binds = vec![(from, 0), (stats, 0)];
        binds.extend(residual.map(|r| (r, 0)));
        binds.push((to, 0));
        self.p.call(format!("{name}: norm"), k.kernel(), k.groups(), &binds, 0.0);
    }
}

/// The convolutional decoder for a latent of `frames x rows x cols` (tokens of 128): `8 (frames - 1) + 1` frames
/// of `32 rows x 32 cols` pixels.
#[derive(Clone, Copy, Debug)]
pub struct VideoDecoder {
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
}

/// A stage's spread: its convolution's outputs, its frames' factor, its pixels' factor.
type Spread = (u32, u32, u32);

impl VideoDecoder {
    /// The stages after the first convolution: (residual blocks, channels, then the spread after them: its
    /// convolution's outputs, its frames' factor, its pixels' factor), the last with no spread.
    const STAGES: [(u32, u32, Option<Spread>); 5] =
        [(2, 1024, Some((4096, 2, 2))), (2, 512, Some((4096, 2, 2))), (4, 512, Some((512, 2, 1))), (6, 256, Some((512, 1, 2))), (4, 128, None)];

    /// The latents as a video.
    pub fn latents(&self) -> Video {
        Video::new(self.frames, self.rows, self.cols)
    }

    /// The video the last convolution makes: 48 channels, 4 x 4 pixels of three colours.
    pub fn result(&self) -> Video {
        Video::new(8 * (self.frames - 1) + 1, 8 * self.rows, 8 * self.cols)
    }

    /// The decoded frames, pixels and colours.
    pub fn pixels(&self) -> (u32, u32, u32) {
        let r = self.result();
        (r.frames, 4 * r.image.height, 4 * r.image.width)
    }

    /// The plan. Given before a run: `latent`, the tokens a sampling ends with (`frames x rows x cols` of 128 bf16,
    /// normalised). The result is `patches`: for each frame and pixel of `result()`, 48 numbers (`to_rgb`).
    pub fn plan(&self) -> Plan {
        let mut b = Build { p: Plan::new() };
        let v0 = self.latents();
        let tokens = (v0.frames * v0.image.height * v0.image.width) as u64;
        let latent = b.p.buffer("latent", tokens * LATENT as u64 * 2, Kind::Input);
        let stats = b.p.weights("statistics", &STATS.map(String::from), 2 * LATENT as u64 * 2);
        let mut x = b.p.buffer("video.x", 0, Kind::Scratch);
        let normed = b.p.buffer("video.normed", 0, Kind::Scratch);
        let mut hidden = b.p.buffer("video.hidden", 0, Kind::Scratch);
        let wide = b.p.buffer("video.wide", 0, Kind::Scratch);

        b.grow(normed, v0.bytes(LATENT, BF));
        let k = VideoIn { video: v0, channels: LATENT, ends: Ends::Copies, elem: BF };
        b.p.call("latents into a video", k.kernel(), k.groups(), &[(latent, 0), (stats, 0), (normed, 0)], 0.0);
        b.conv("decoder.conv_in.conv", v0, 3, LATENT, 1024, normed, x, None);

        let mut video = v0;
        for (stage, (blocks, channels, spread)) in Self::STAGES.into_iter().enumerate() {
            let at = 2 * stage;
            for r in 0..blocks {
                let name = format!("decoder.up_blocks.{at}.res_blocks.{r}");
                b.pixel_norm(&format!("{name}.norm1"), video, channels, x, normed);
                b.conv(&format!("{name}.conv1.conv"), video, 3, channels, channels, normed, hidden, None);
                b.pixel_norm(&format!("{name}.norm2"), video, channels, hidden, normed);
                // (Into the other buffer, not in place: a product's last tiles overlap their neighbours' and
                // would add the block's result twice.)
                b.conv(&format!("{name}.conv2.conv"), video, 3, channels, channels, normed, hidden, Some(x));
                std::mem::swap(&mut x, &mut hidden);
            }
            if let Some((outs, time, space)) = spread {
                let name = format!("decoder.up_blocks.{}.conv.conv", at + 1);
                let ends = FillEnds { video, channels, ends: Ends::Copies, elem: BF };
                b.p.call(format!("{name}: ends"), ends.kernel(), ends.groups(), &[(x, 0)], 0.0);
                b.conv(&name, video, 3, channels, outs, x, wide, None);
                let d2s = DepthToSpace { video, channels: outs / (time * space * space), time, space, dropped: time - 1, elem: BF };
                let next = d2s.result();
                b.grow(x, next.bytes(d2s.channels, BF));
                b.p.call(format!("{name}: depth to space"), d2s.kernel(), d2s.groups(), &[(wide, 0), (x, 0)], 0.0);
                video = next;
            }
        }
        b.pixel_norm("decoder.conv_norm_out", video, 128, x, normed);
        // The last convolution's sums kept in floats, not rounded to bf16: what an HDR video's log codes need (a
        // bf16 step at the top of ACEScct is ten units of linear light).
        let float = b.p.buffer("float", 0, Kind::Scratch);
        b.conv_to("decoder.conv_out.conv", video, 3, 128, 48, normed, float, None, Elem::F32);
        let out = VideoOut { video, channels: 48, normalize: false, elem: Elem::F32 };
        let pixels = (video.frames * video.image.height * video.image.width) as u64;
        let patches = b.p.buffer("patches", pixels * 48 * 4, Kind::Output);
        b.p.call("the frames", out.kernel(), out.groups(), &[(float, 0), (stats, 0), (patches, 0)], 0.0);
        b.p
    }

    /// The frames from the plan's `patches`: `frames x height x width x 3` bytes, red, green, blue, as the
    /// reference makes them (its last convolution's results in bf16, `(x + 1) / 2` in bf16, held to 0..1, times 255
    /// truncated).
    pub fn frames(&self, patches: &[u8]) -> Vec<u8> {
        self.values(patches).into_iter().map(|v| byte(bf16(v))).collect()
    }

    /// The decoded values (-1 to 1) of `patches` (floats), as frames of pixels of three colours.
    pub fn values(&self, patches: &[u8]) -> Vec<f32> {
        let r = self.result();
        let (f, h, w) = (r.frames as usize, r.image.height as usize, r.image.width as usize);
        let (height, width) = (4 * h, 4 * w);
        let mut out = vec![0f32; f * height * width * 3];
        let value = |at: usize| f32::from_le_bytes([patches[4 * at], patches[4 * at + 1], patches[4 * at + 2], patches[4 * at + 3]]);
        for t in 0..f {
            for y in 0..h {
                for x in 0..w {
                    let base = ((t * h + y) * w + x) * 48;
                    for c in 0..3 {
                        for q in 0..4 {
                            for rr in 0..4 {
                                // (Channel c * 16 + r * 4 + q is the pixel q down and r across.)
                                out[((t * height + 4 * y + q) * width + 4 * x + rr) * 3 + c] = value(base + c * 16 + rr * 4 + q);
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

/// A float rounded to bf16, as the makers' bf16 decoder holds its results.
pub fn bf16(v: f32) -> f32 {
    crate::flux2::from_bf16(crate::flux2::to_bf16(v))
}

/// A decoded value (-1 to 1) as a byte, as the makers make it in bf16: `(v + 1) / 2`, clamped, times 255, truncated.
pub fn byte(v: f32) -> u8 {
    let v = crate::flux2::from_bf16(crate::flux2::to_bf16(v + 1.0)) * 0.5;
    (v.clamp(0.0, 1.0) * 255.0) as u8
}

/// The latent upsampler for a latent of `frames x rows x cols`: the same frames, twice the rows and columns; or, for
/// `time`, twice the frames less the first (which is one frame of the video) and the same rows and columns, by the
/// temporal upscaler (`ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors`): half the channels, and a
/// convolution over the frames too where the other's is frame by frame.
#[derive(Clone, Copy, Debug)]
pub struct Upsampler {
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
    pub time: bool,
}

impl Upsampler {
    const BLOCKS: u32 = 4;

    /// The plan. Given before a run: `latent` (`frames x rows x cols` tokens of 128 bf16, normalised). The result
    /// is `upsampled`: `frames x 2 rows x 2 cols` tokens (or `2 frames - 1 x rows x cols`), normalised. The statistics
    /// are the video autoencoder's (`statistics`, from its file).
    pub fn plan(&self) -> Plan {
        let mut b = Build { p: Plan::new() };
        let (w, time, space) = if self.time { (512, 2, 1) } else { (1024, 1, 2) };
        let v0 = Video::new(self.frames, self.rows, self.cols);
        let v1 = v0.spread(time, space, time - 1);
        let tokens = (v0.frames * v0.image.height * v0.image.width) as u64;
        let latent = b.p.buffer("latent", tokens * LATENT as u64 * 2, Kind::Input);
        let stats = b.p.weights("statistics", &STATS.map(String::from), 2 * LATENT as u64 * 2);
        let s = b.p.buffer("up.stream", 0, Kind::Scratch);
        let h = b.p.buffer("up.hidden", 0, Kind::Scratch);
        let n = b.p.buffer("up.normed", 0, Kind::Scratch);
        let partial = b.p.buffer("up.partial", 0, Kind::Scratch);
        let folded = b.p.buffer("up.folded", w as u64 * 8, Kind::Scratch);

        b.grow(n, v0.bytes(LATENT, BF));
        let k = VideoIn { video: v0, channels: LATENT, ends: Ends::Zeros, elem: BF };
        b.p.call("latents into a video", k.kernel(), k.groups(), &[(latent, 0), (stats, 0), (n, 0)], 0.0);
        b.conv("initial_conv", v0, 3, LATENT, w, n, h, None);
        b.group_norm("initial_norm", v0, w, h, s, None, partial, folded);
        let blocks = |b: &mut Build, prefix: &str, video: Video| {
            for r in 0..Self::BLOCKS {
                let name = format!("{prefix}.{r}");
                b.conv(&format!("{name}.conv1"), video, 3, w, w, s, h, None);
                b.group_norm(&format!("{name}.norm1"), video, w, h, n, None, partial, folded);
                b.conv(&format!("{name}.conv2"), video, 3, w, w, n, h, None);
                b.group_norm(&format!("{name}.norm2"), video, w, h, s, Some(s), partial, folded);
            }
        };
        blocks(&mut b, "res_blocks", v0);
        // Frame by frame, 3 x 3 to 4096 channels, shuffled into 2 x 2 pixels; or over 3 frames, into 2 frames.
        b.conv("upsampler.0", v0, if self.time { 3 } else { 1 }, w, time * space * space * w, s, h, None);
        let shuffle = DepthToSpace { video: v0, channels: w, time, space, dropped: time - 1, elem: BF };
        b.grow(s, v1.bytes(w, BF));
        b.p.call("upsampler: pixel shuffle", shuffle.kernel(), shuffle.groups(), &[(h, 0), (s, 0)], 0.0);
        let ends = FillEnds { video: v1, channels: w, ends: Ends::Zeros, elem: BF };
        b.p.call("upsampler: ends", ends.kernel(), ends.groups(), &[(s, 0)], 0.0);
        blocks(&mut b, "post_upsample_res_blocks", v1);
        b.conv("final_conv", v1, 3, w, LATENT, s, h, None);
        let out = VideoOut { video: v1, channels: LATENT, normalize: true, elem: BF };
        let upsampled = b.p.buffer("upsampled", (v1.frames * v1.image.height * v1.image.width) as u64 * LATENT as u64 * 2, Kind::Output);
        b.p.call("latents out", out.kernel(), out.groups(), &[(h, 0), (stats, 0), (upsampled, 0)], 0.0);
        b.p
    }
}

/// The encoder for frames of `32 rows x 32 cols` pixels, `8 (frames - 1) + 1` of them: a latent of `frames x
/// rows x cols` tokens.
#[derive(Clone, Copy, Debug)]
pub struct VideoEncoder {
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
}

/// A stage of the encoder: residual blocks at so many channels, then (but for the last) a downsampling to so many
/// channels, of so many frames and pixels into one.
type Down = (u32, u32, Option<(u32, u32, u32)>);

impl VideoEncoder {
    /// The file's `encoder_blocks`: (residual blocks, channels, then the downsampling: its outputs, frames,
    /// pixels).
    const STAGES: [Down; 5] =
        [(4, 128, Some((256, 1, 2))), (6, 256, Some((512, 2, 1))), (4, 512, Some((1024, 2, 2))), (2, 1024, Some((1024, 2, 2))), (2, 1024, None)];
    /// Slots each video holds before its own: a causal convolution reads two frames before the first, three where a
    /// downsampling in time reads the first twice.
    const BEFORE: u32 = 2;

    /// The frames and pixels it encodes.
    pub fn pixels(&self) -> (u32, u32, u32) {
        (8 * (self.frames - 1) + 1, 32 * self.rows, 32 * self.cols)
    }

    /// The frames patched into 4 x 4 pixels of 48 channels.
    pub fn input(&self) -> Video {
        let (f, h, w) = self.pixels();
        Video::new(f, h / 4, w / 4)
    }

    /// Bytes of one of the plan's videos, the slots before it included.
    fn bytes(video: Video, channels: u32) -> u64 {
        video.bytes(channels, BF) + video.slot_bytes(Self::BEFORE, channels, BF)
    }

    /// Where a video's own layout starts in its buffer, from the slots before it.
    fn base(video: Video, channels: u32) -> u64 {
        video.slot_bytes(Self::BEFORE, channels, BF)
    }

    /// The plan. Given before a run: `pixels` (`pixels_of`'s bytes). The result is `latent`: `frames x rows x
    /// cols` tokens of 128 bf16, normalised.
    pub fn plan(&self) -> Plan {
        let mut b = Build { p: Plan::new() };
        let v0 = self.input();
        let pixels = b.p.buffer("pixels", Self::bytes(v0, 48), Kind::Input);
        let stats = b.p.weights("statistics", &STATS.map(String::from), 2 * LATENT as u64 * 2);
        let mut x = b.p.buffer("encoder.x", 0, Kind::Scratch);
        let normed = b.p.buffer("encoder.normed", 0, Kind::Scratch);
        let mut hidden = b.p.buffer("encoder.hidden", 0, Kind::Scratch);
        let wide = b.p.buffer("encoder.wide", 0, Kind::Scratch);

        // A causal convolution of `from` (its frame aligned with the result's first in slot `first`, 1 but where
        // the first frame is read twice) into `to`'s frames of `video`, added to `start`'s if there is one.
        #[allow(clippy::too_many_arguments)]
        fn conv(b: &mut Build, name: &str, video: Video, ins: u32, outs: u32, from: usize, first: u32, to: usize, start: Option<usize>) {
            b.grow(to, VideoEncoder::bytes(video, outs));
            let g = Gemm {
                conv: Some(Conv::video(video.image, Window::ALL, video.frames, 3)),
                bias: true,
                plus: start.map(|_| Plus::Start),
                panel: 0,
                ..Gemm::new(video.image.pixels() * video.frames, outs, ins, BF, tiling(video.image.pixels() * video.frames, outs, ins))
            };
            let weights = b.p.buffer(&format!("{name}.weight"), (27 * outs * ins) as u64 * 2, Kind::Weight);
            let bias = b.p.buffer(&format!("{name}.bias"), outs as u64 * 2, Kind::Weight);
            // (Output frame t reads the slots from `first + t - 2`: two frames before, then its own.)
            let a_at = VideoEncoder::base(video, ins) + video.slot_bytes(first, ins, BF) - video.slot_bytes(2, ins, BF);
            let out_at = VideoEncoder::base(video, outs) + video.slot_bytes(1, outs, BF);
            let mut binds = vec![(from, a_at), (weights, 0), (to, out_at)];
            binds.extend(start.map(|s| (s, out_at)));
            binds.push((bias, 0));
            let flops = 2.0 * (video.frames * video.image.height * video.image.width) as f64 * (27 * outs) as f64 * ins as f64;
            b.p.call(format!("{name}: convolution"), g.kernel(), g.groups(), &binds, flops);
        }
        // Copies of the first frame into the `before` slots before it.
        fn lead(b: &mut Build, name: &str, video: Video, channels: u32, buffer: usize, before: u32) {
            let k = Lead { video, channels, before, elem: BF };
            let at = VideoEncoder::base(video, channels) + video.slot_bytes(1, channels, BF) - video.slot_bytes(before, channels, BF);
            b.p.call(format!("{name}: frames before"), k.kernel(), k.groups(), &[(buffer, at)], 0.0);
        }
        // Pixel norm and SiLU into `to`, the frames before the first copies of it.
        fn norm(b: &mut Build, name: &str, video: Video, channels: u32, from: usize, to: usize) {
            b.grow(to, VideoEncoder::bytes(video, channels));
            let k = PixelNorm { video, channels, eps: 1e-8, silu: true, ends: Ends::Copies, elem: BF };
            let base = VideoEncoder::base(video, channels);
            b.p.call(format!("{name}: pixel norm"), k.kernel(), k.groups(), &[(from, base), (to, base)], 0.0);
            lead(b, name, video, channels, to, 2);
        }

        conv(&mut b, "encoder.conv_in.conv", v0, 48, 128, pixels, 1, x, None);
        let mut video = v0;
        for (stage, (blocks, channels, down)) in Self::STAGES.into_iter().enumerate() {
            let at = 2 * stage;
            for r in 0..blocks {
                let name = format!("encoder.down_blocks.{at}.res_blocks.{r}");
                norm(&mut b, &format!("{name}.norm1"), video, channels, x, normed);
                conv(&mut b, &format!("{name}.conv1.conv"), video, channels, channels, normed, 1, hidden, None);
                norm(&mut b, &format!("{name}.norm2"), video, channels, hidden, normed);
                // (Into the other buffer, not in place: a product's last tiles overlap their neighbours'.)
                conv(&mut b, &format!("{name}.conv2.conv"), video, channels, channels, normed, 1, hidden, Some(x));
                std::mem::swap(&mut x, &mut hidden);
            }
            if let Some((outs, time, space)) = down {
                let name = format!("encoder.down_blocks.{}.conv.conv", at + 1);
                let s2d = SpaceToDepth { video, channels, outputs: outs, time, space, elem: BF };
                // The input's frames before its first (and, read twice, the first itself) are copies of it.
                lead(&mut b, &name, video, channels, x, if time == 2 { 3 } else { 2 });
                let first = if time == 2 { 0 } else { 1 };
                conv(&mut b, &name, s2d.conv_video(), channels, s2d.conv_channels(), x, first, wide, None);
                let next = s2d.result();
                b.grow(hidden, Self::bytes(next, outs));
                let binds =
                    [(x, Self::base(video, channels)), (wide, Self::base(s2d.conv_video(), s2d.conv_channels())), (hidden, Self::base(next, outs))];
                b.p.call(format!("{name}: space to depth"), s2d.kernel(), s2d.groups(), &binds, 0.0);
                std::mem::swap(&mut x, &mut hidden);
                video = next;
            }
        }
        norm(&mut b, "encoder.conv_norm_out", video, 1024, x, normed);
        conv(&mut b, "encoder.conv_out.conv", video, 1024, LATENT, normed, 1, wide, None);
        let out = VideoOut { video, channels: LATENT, normalize: true, elem: BF };
        let tokens = (video.frames * video.image.height * video.image.width) as u64;
        let latent = b.p.buffer("latent", tokens * LATENT as u64 * 2, Kind::Output);
        b.p.call("latents out", out.kernel(), out.groups(), &[(wide, Self::base(video, LATENT)), (stats, 0), (latent, 0)], 0.0);
        b.p
    }

    /// The plan's `pixels`: frames (`frames x height x width x 3` bytes, red, green, blue) as the makers feed them
    /// (`x / 127.5 - 1` rounded to bf16), patched into 4 x 4 pixels of 48 channels (channel `colour * 16 + column * 4
    /// + row`), in the plan's layout with copies of the first frame before it and of the last after.
    pub fn pixels_of(&self, rgb: &[u8]) -> Result<Vec<u8>> {
        let value: Vec<[u8; 2]> = (0..256).map(|v| crate::flux2::to_bf16(v as f32 / 127.5 - 1.0).to_le_bytes()).collect();
        self.pixels_with(rgb.len(), &|at| value[rgb[at] as usize])
    }

    /// `pixels_of` for frames of working-space values (`[0, 1]`, as the makers' HDR pipeline gives its encoder
    /// ACEScct codes): each `2 v - 1` in bf16 (`to_vae_range`).
    pub fn pixels_of_values(&self, values: &[f32]) -> Result<Vec<u8>> {
        self.pixels_with(values.len(), &|at| crate::flux2::to_bf16(values[at] * 2.0 - 1.0).to_le_bytes())
    }

    /// The plan's `pixels` from `count` numbers of frames (`frames x height x width x 3`), `value` the bf16 of each.
    fn pixels_with(&self, count: usize, value: &dyn Fn(usize) -> [u8; 2]) -> Result<Vec<u8>> {
        let (f, h, w) = self.pixels();
        let (f, h, w) = (f as usize, h as usize, w as usize);
        ensure!(count == f * h * w * 3, "{f} frames of {w} x {h} pixels are {} numbers, not {count}", f * h * w * 3);
        let video = self.input();
        let mut out = vec![0u8; Self::bytes(video, 48) as usize];
        let before = (Self::BEFORE * video.image.pixels()) as usize;
        // Slot s (from -BEFORE to frames) shows frame s - 1 held to the frames.
        for slot in -(Self::BEFORE as i64)..=f as i64 {
            let frame = (slot - 1).clamp(0, f as i64 - 1) as usize;
            for y in 0..h / 4 {
                for x in 0..w / 4 {
                    let pixel = before as i64 + (slot * video.image.pixels() as i64) + video.image.at(y as u32, x as u32) as i64;
                    let at = pixel as usize * 48;
                    for c in 0..3 {
                        for r in 0..4 {
                            for q in 0..4 {
                                let to = (at + c * 16 + r * 4 + q) * 2;
                                out[to..to + 2].copy_from_slice(&value(((frame * h + 4 * y + q) * w + 4 * x + r) * 3 + c));
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

// The files already hold BF16. Transpose each output channel's input x tap
// matrix directly, keeping the destinations for all taps hot in cache.
fn window_first(numbers: &[[u8; 2]], shape: &[u64], held: usize, bytes: &mut Vec<u8>) {
    let ins = shape.get(1).copied().unwrap_or(1) as usize;
    let taps = shape.iter().skip(2).product::<u64>() as usize;
    let start = bytes.len();
    bytes.resize(start + 2 * held * ins * taps, 0);
    let dst = bytes[start..].as_chunks_mut::<2>().0;
    if taps == 1 {
        dst.copy_from_slice(&numbers[..dst.len()]);
        return;
    }
    for (out, row) in numbers.chunks_exact(ins * taps).take(held).enumerate() {
        for (input, window) in row.chunks_exact(taps).enumerate() {
            let mut at = out * ins + input;
            for &v in window {
                dst[at] = v;
                at += held * ins;
            }
        }
    }
}

/// Fills a decoder's or an upsampler's weights: from its own file, the statistics from the video autoencoder's
/// (`stats`, the same file for the decoder). A convolution's weights go to the card with their window first
/// (`flux2_vae::window_first`), a group norm's weights and biases as floats, the rest as they are.
pub fn weights(gpu: &Gpu, loaded: &Loaded, file: &WeightFile, stats: &WeightFile) -> Result<Duration> {
    let start = Instant::now();
    for space in loaded.plan.buffers.iter().filter(|b| b.kind == Kind::Weight) {
        let from = if space.name == "statistics" { stats } else { file };
        let mut parts = Vec::new();
        for name in space.tensors() {
            let tensor = from.get(name).with_context(|| format!("{}: the file has no tensor named {name}", from.path().display()))?;
            ensure!(tensor.dtype == Dtype::BF16, "{name} is {}, LTX's files hold bf16", tensor.dtype.name());
            let numbers = from.bytes(name)?.as_chunks::<2>().0;
            parts.push((numbers, &tensor.shape));
        }
        let count: u64 = parts.iter().map(|(n, _)| n.len() as u64).sum();
        let mut bytes = Vec::with_capacity(space.bytes as usize);
        for &(numbers, shape) in &parts {
            if count * 4 == space.bytes {
                bytes.extend(numbers.iter().flat_map(|b| from_bf16(u16::from_le_bytes(*b)).to_le_bytes()));
            } else {
                // The encoder's last convolution keeps only the mean rows.
                let outs = shape[0] as usize;
                let held = if parts.len() == 1 { (space.bytes as usize / 2 / (numbers.len() / outs)).min(outs) } else { outs };
                window_first(numbers, shape, held, &mut bytes);
            }
        }
        ensure!(bytes.len() as u64 == space.bytes, "{} holds {} bytes once converted, the model expects {}", space.name, bytes.len(), space.bytes);
        gpu.fill(loaded, &space.name, &bytes)?;
    }
    Ok(start.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_windows_match_float_layout_including_partial_rows() {
        for shape in [vec![8], vec![8, 5], vec![8, 5, 3, 3], vec![8, 5, 3, 3, 3]] {
            let floats: Vec<_> = (0..shape.iter().product::<u64>()).map(|i| i as f32 - 50.).collect();
            let bf: Vec<_> = floats.iter().map(|&v| crate::flux2::to_bf16(v).to_le_bytes()).collect();
            for held in [4, 8] {
                let mut bytes = vec![7, 9];
                window_first(&bf, &shape, held, &mut bytes);
                assert_eq!(&bytes[2..], crate::flux2_vae::window_first(&floats, &shape, held));
            }
        }
    }

    #[test]
    fn a_large_tile_s_calls_dispatch_within_the_device_s_reach() {
        // 768 x 768 pixels, 121 frames: its last convolution has 71 156 blocks of rows.
        for plan in [VideoDecoder { frames: 16, rows: 24, cols: 24 }.plan(), VideoDecoder { frames: 31, rows: 34, cols: 60 }.plan()] {
            for c in &plan.calls {
                assert!(
                    c.groups[1] <= diffuse_spirv::gemm::MOST_GROUPS && c.groups[2] <= diffuse_spirv::gemm::MOST_GROUPS,
                    "{} {:?}",
                    c.label,
                    c.groups
                );
            }
        }
    }

    #[test]
    fn the_decoder_makes_eight_frames_a_latent_frame_and_32_pixels_a_latent_pixel() {
        let d = VideoDecoder { frames: 7, rows: 16, cols: 24 };
        assert_eq!(d.pixels(), (49, 512, 768));
        let plan = d.plan();
        // The convolutions: in, two in each residual block, four spreads, out.
        let convs = plan.buffers.iter().filter(|b| b.kind == Kind::Weight && b.name.ends_with(".weight")).count();
        assert_eq!(convs, 1 + 2 * (2 + 2 + 4 + 6 + 4) + 4 + 1);
        // The file's decoder, every number of it (its header's count), and the statistics; the last convolution's
        // 48 biases are held as floats, as its output is.
        let numbers: u64 = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.bytes / 2).sum();
        assert_eq!(numbers - 48, 407_169_072 + 256);
    }

    #[test]
    fn the_encoder_makes_a_latent_frame_of_eight_frames_and_reads_the_first_twice() {
        let e = VideoEncoder { frames: 2, rows: 8, cols: 8 };
        assert_eq!(e.pixels(), (9, 256, 256));
        let plan = e.plan();
        let latent = plan.buffers.iter().find(|b| b.name == "latent").unwrap();
        assert_eq!(latent.bytes, 2 * 8 * 8 * 128 * 2);
        // The convolutions: in, two in each residual block, four downsamplings, out (its 128 means of 129).
        let convs = plan.buffers.iter().filter(|b| b.kind == Kind::Weight && b.name.ends_with(".weight")).count();
        assert_eq!(convs, 1 + 2 * (4 + 6 + 4 + 2 + 2) + 4 + 1);
        let out = plan.buffers.iter().find(|b| b.name == "encoder.conv_out.conv.weight").unwrap();
        assert_eq!(out.bytes, 27 * 128 * 1024 * 2);
        // A frame of the input from each of 9, the first copied into the two slots before it.
        let rgb: Vec<u8> = (0..9 * 256 * 256 * 3).map(|i| (i / (256 * 256 * 3)) as u8 * 10).collect();
        let pixels = e.pixels_of(&rgb).unwrap();
        let v = e.input();
        let at = |slot: i64| ((2 + slot) * v.image.pixels() as i64 + v.image.at(0, 0) as i64) as usize * 48 * 2;
        let value = |slot: i64| crate::flux2::from_bf16(u16::from_le_bytes([pixels[at(slot)], pixels[at(slot) + 1]]));
        assert_eq!([value(-2), value(-1), value(0), value(1)], [-1.0; 4]);
        assert!((value(2) - (10.0 / 127.5 - 1.0)).abs() < 1e-2 && (value(9) - (80.0 / 127.5 - 1.0)).abs() < 1e-2);
    }

    #[test]
    fn the_upsampler_doubles_the_pixels() {
        let u = Upsampler { frames: 7, rows: 8, cols: 12, time: false };
        let plan = u.plan();
        let out = plan.buffers.iter().find(|b| b.name == "upsampled").unwrap();
        assert_eq!(out.bytes, 7 * 16 * 24 * 128 * 2);
        let convs = plan.buffers.iter().filter(|b| b.kind == Kind::Weight && b.name.ends_with("conv1.weight")).count();
        assert_eq!(convs, 8);
    }
}
