//! Videos, and the kernels of a video autoencoder's decoder and a latent upsampler between their convolutions
//! (LTX-2's): latents into a video and back, the pixel norm, the group norm over a whole video, the frames at
//! the ends, and channels spread into time and space (depth to space).
//!
//! A `Video` is its frames one after the other, each an `Image` (pixels row after row inside a border of zeros),
//! with a frame more before the first and after the last: the padding in time a 3 x 3 x 3 convolution reads
//! (`gemm::Conv::video`), copies of the first and the last frame, or zeros. Frame `f` is in slot `f + 1`. Every
//! kernel here writes the borders' zeros with the frames; those that make a convolution's input write the ends
//! too.

use crate::image::Image;
use crate::{Elem, Kb, Kernel};

/// Threads of an elementwise kernel's workgroup.
const THREADS: u32 = 256;

/// An id of the kernel being built.
type Word = u32;

/// `frames` frames of `image`, in `frames + 2` slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Video {
    pub image: Image,
    pub frames: u32,
}

/// What the slots before the first frame and after the last hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ends {
    /// Copies of the first and the last frame (a causal video autoencoder's padding).
    Copies,
    /// Zeros (a plain 3-D convolution's).
    Zeros,
}

impl Video {
    pub fn new(frames: u32, height: u32, width: u32) -> Video {
        Video { image: Image::new(height, width), frames }
    }
    pub fn slots(&self) -> u32 {
        self.frames + 2
    }
    /// Pixels of a slot, border included.
    pub fn frame_pixels(&self) -> u32 {
        self.image.pixels()
    }
    /// Bytes of a buffer of this video with `channels` numbers of `elem` a pixel.
    pub fn bytes(&self, channels: u32, elem: Elem) -> u64 {
        (self.slots() as u64 * self.image.pixels() as u64 + 2 * self.image.lead() as u64) * channels as u64 * elem.bytes() as u64
    }
    /// Bytes from a buffer's start to the slot `slot`'s, with `channels` numbers of `elem` a pixel: where to bind
    /// a buffer for a kernel that walks frames from that slot on.
    pub fn slot_bytes(&self, slot: u32, channels: u32, elem: Elem) -> u64 {
        slot as u64 * self.image.pixels() as u64 * channels as u64 * elem.bytes() as u64
    }
    /// Where frame `f`'s pixel (y, x) is among a buffer's pixels.
    pub fn at(&self, f: u32, y: u32, x: u32) -> u32 {
        (f + 1) * self.image.pixels() + self.image.at(y, x)
    }
    /// The frames as one tall image (their borders between them): for a kernel that sums over all its pixels.
    /// Bound at slot 1, it is the frames alone.
    pub fn tall(&self) -> Image {
        let image = self.image;
        Image { height: self.frames * (image.height + 2) - 2, width: image.width, row: image.row }
    }
    /// The same video with frames and pixels so many times as many.
    pub fn spread(&self, time: u32, space: u32, dropped: u32) -> Video {
        Video::new(self.frames * time - dropped, self.image.height * space, self.image.width * space)
    }
}

/// Whether (y, x), counted from a frame's border's first row and pixel, is in the picture.
fn inside(kb: &mut Kb, image: Image, y: Word, x: Word) -> Word {
    let (one, h, w) = (kb.cu(1), kb.cu(image.height), kb.cu(image.width));
    // (Unsigned: 0 - 1 is the largest number, so one test is both sides.)
    let (y, x) = (kb.sub(y, one), kb.sub(x, one));
    let (rows, cols) = (kb.ult(y, h), kb.ult(x, w));
    kb.and(rows, cols)
}

/// A pixel of a slot, counted from its border's first: its row and its place in the row.
fn place(kb: &mut Kb, image: Image, pixel: Word) -> (Word, Word) {
    let row = kb.cu(image.row);
    let y = kb.udiv(pixel, row);
    let before = kb.mul(y, row);
    (y, kb.sub(pixel, before))
}

/// The frame a slot shows (`slot - 1` held to the frames: the ends copy the first and the last), and whether the
/// slot is a frame (not an end).
fn shown(kb: &mut Kb, video: Video, slot: Word) -> (Word, Word) {
    let (one, frames) = (kb.cu(1), kb.cu(video.frames));
    // max(slot, 1) = slot + 1 - min(slot, 1)
    let low = kb.umin(slot, one);
    let up = kb.add(slot, one);
    let at_least_one = kb.sub(up, low);
    let held = kb.umin(at_least_one, frames);
    let frame = kb.sub(held, one);
    // (Unsigned: slot 0 less 1 is the largest number.)
    let less = kb.sub(slot, one);
    (frame, kb.ult(less, frames))
}

/// Whether a number is kept: in the picture, and in a frame unless the ends are copies.
fn kept(kb: &mut Kb, ends: Ends, picture: Word, a_frame: Word) -> Word {
    if ends == Ends::Zeros { kb.and(picture, a_frame) } else { picture }
}

/// The walk of an elementwise kernel: workgroups across a slot's numbers (`x`) and down its slots or frames
/// (`y`). The number, its pixel and its channel, and whether it is one.
struct Walk {
    slot: Word,
    pixel: Word,
    channel: Word,
    real: Word,
}

fn walk(kb: &mut Kb, image: Image, channels: u32) -> Walk {
    let (chunk, slot, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
    let threads = kb.cu(THREADS);
    let first = kb.mul(chunk, threads);
    let number = kb.add(first, me);
    let c = kb.cu(channels);
    let pixel = kb.udiv(number, c);
    let before = kb.mul(pixel, c);
    let channel = kb.sub(number, before);
    let all = kb.cu(image.pixels() * channels);
    let real = kb.ult(number, all);
    Walk { slot, pixel, channel, real }
}

fn walk_groups(image: Image, channels: u32, slots: u32) -> [u32; 3] {
    [(image.pixels() * channels).div_ceil(THREADS), slots, 1]
}

/// Latent tokens (`frames x height x width` tokens of `channels`, row after row) into a video, each number
/// times its channel's spread plus its mean (`x * std + mean`, each step rounded as a reference in bf16 rounds
/// it), the ends as `ends` says. Buffers: the tokens; the statistics (`channels` spreads then `channels` means);
/// the video.
#[derive(Clone, Copy, Debug)]
pub struct VideoIn {
    pub video: Video,
    pub channels: u32,
    pub ends: Ends,
    pub elem: Elem,
}

impl VideoIn {
    pub fn groups(&self) -> [u32; 3] {
        walk_groups(self.video.image, self.channels, self.video.slots())
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (video, image) = (n.video, n.video.image);
        let mut kb = Kb::new(THREADS);
        let tokens = kb.storage(n.elem, true);
        let stats = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let w = walk(&mut kb, image, n.channels);
        let real = w.real;
        kb.if_(real, |kb| {
            let (y, x) = place(kb, image, w.pixel);
            let picture = inside(kb, image, y, x);
            let (frame, a_frame) = shown(kb, video, w.slot);
            let keep = kept(kb, n.ends, picture, a_frame);
            // The token: frame, row and column of the picture (y - 1, x - 1), channel.
            let one = kb.cu(1);
            let (py, px) = (kb.sub(y, one), kb.sub(x, one));
            let (hh, ww, cc) = (kb.cu(image.height), kb.cu(image.width), kb.cu(n.channels));
            let token = kb.mul(frame, hh);
            let token = kb.add(token, py);
            let token = kb.mul(token, ww);
            let token = kb.add(token, px);
            let token = kb.mul(token, cc);
            let token = kb.add(token, w.channel);
            let zero = kb.cf(0.0);
            // (Outside the picture the index is past the tokens: read the first instead, and keep zero.)
            let zero_u = kb.cu(0);
            let token = kb.uselect(keep, token, zero_u);
            let v = kb.load(tokens, token);
            let mean_at = kb.add(w.channel, cc);
            let (std, mean) = (kb.load(stats, w.channel), kb.load(stats, mean_at));
            let v = kb.fmul(v, std);
            let v = kb.round_bf16(v);
            let v = kb.fadd(v, mean);
            let v = kb.fselect(keep, v, zero);
            let (lead, per_slot) = (kb.cu(image.lead()), kb.cu(image.pixels()));
            let at = kb.mul(w.slot, per_slot);
            let at = kb.add(at, lead);
            let at = kb.add(at, w.pixel);
            let at = kb.mul(at, cc);
            let at = kb.add(at, w.channel);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// A video back to latent tokens: each frame's picture, row after row, `channels` numbers a token; optionally
/// minus its channel's mean and over its spread (`(x - mean) / std`, each step rounded). Buffers: the video; the
/// statistics (spreads then means, read when `normalize`); the tokens.
#[derive(Clone, Copy, Debug)]
pub struct VideoOut {
    pub video: Video,
    pub channels: u32,
    pub normalize: bool,
    pub elem: Elem,
}

impl VideoOut {
    pub fn groups(&self) -> [u32; 3] {
        [(self.video.image.height * self.video.image.width * self.channels).div_ceil(THREADS), self.video.frames, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let image = n.video.image;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let stats = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (chunk, frame, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let threads = kb.cu(THREADS);
        let first = kb.mul(chunk, threads);
        let number = kb.add(first, me);
        let per_frame = kb.cu(image.height * image.width * n.channels);
        let real = kb.ult(number, per_frame);
        kb.if_(real, |kb| {
            let cc = kb.cu(n.channels);
            let token = kb.udiv(number, cc);
            let before = kb.mul(token, cc);
            let channel = kb.sub(number, before);
            let ww = kb.cu(image.width);
            let y = kb.udiv(token, ww);
            let yw = kb.mul(y, ww);
            let px = kb.sub(token, yw);
            // Frame f's pixel (y, x): slot f + 1, a row and a pixel into the border.
            let (one, row, per_slot, lead) = (kb.cu(1), kb.cu(image.row), kb.cu(image.pixels()), kb.cu(image.lead()));
            let slot = kb.add(frame, one);
            let at = kb.mul(slot, per_slot);
            let at = kb.add(at, lead);
            let y1 = kb.add(y, one);
            let rows = kb.mul(y1, row);
            let at = kb.add(at, rows);
            let x1 = kb.add(px, one);
            let at = kb.add(at, x1);
            let at = kb.mul(at, cc);
            let at = kb.add(at, channel);
            let mut v = kb.load(x, at);
            if n.normalize {
                let mean_at = kb.add(channel, cc);
                let (std, mean) = (kb.load(stats, channel), kb.load(stats, mean_at));
                let d = kb.fsub(v, mean);
                let d = kb.round_bf16(d);
                v = kb.fdiv(d, std);
            }
            let out_at = kb.mul(frame, per_frame);
            let out_at = kb.add(out_at, number);
            kb.store(out, out_at, v);
        });
        kb.finish()
    }
}

/// The pixel norm of a video autoencoder, then SiLU if `silu`: each pixel's numbers over their root mean square
/// (`x / sqrt(mean(x^2) + eps)`, each step rounded as a reference in bf16 rounds it), into a video whose ends
/// are written as `ends` says. A subgroup a pixel. Buffers: the video; the result.
#[derive(Clone, Copy, Debug)]
pub struct PixelNorm {
    pub video: Video,
    pub channels: u32,
    pub eps: f32,
    pub silu: bool,
    pub ends: Ends,
    pub elem: Elem,
}

impl PixelNorm {
    const THREADS: u32 = 32;

    pub fn groups(&self) -> [u32; 3] {
        [self.video.image.pixels(), self.video.slots(), 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (video, image) = (n.video, n.video.image);
        let mut kb = Kb::new(Self::THREADS);
        let x = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let f32t = kb.ty(Elem::F32);
        let (pixel, slot, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (y, px) = place(&mut kb, image, pixel);
        let picture = inside(&mut kb, image, y, px);
        let (frame, a_frame) = shown(&mut kb, video, slot);
        let keep = kept(&mut kb, n.ends, picture, a_frame);
        let (one, cc, per_slot, lead, step) = (kb.cu(1), kb.cu(n.channels), kb.cu(image.pixels()), kb.cu(image.lead()), kb.cu(Self::THREADS));
        let src = kb.add(frame, one);
        let read = kb.mul(src, per_slot);
        let read = kb.add(read, lead);
        let read = kb.add(read, pixel);
        let read = kb.mul(read, cc);
        let write = kb.mul(slot, per_slot);
        let write = kb.add(write, lead);
        let write = kb.add(write, pixel);
        let write = kb.mul(write, cc);
        let sum = kb.var(f32t);
        let zero = kb.cf(0.0);
        kb.set(sum, zero);
        let start = kb.cu(0);
        let first = kb.add(start, me);
        kb.for_range(first, cc, step, |kb, i| {
            let at = kb.add(read, i);
            let v = kb.load(x, at);
            let sq = kb.fmul(v, v);
            let sq = kb.round_bf16(sq);
            let s = kb.get(sum);
            let s = kb.fadd(s, sq);
            kb.set(sum, s);
        });
        let mine = kb.get(sum);
        let all = kb.subgroup_add(mine);
        let count = kb.cf(n.channels as f32);
        let mean = kb.fdiv(all, count);
        let mean = kb.round_bf16(mean);
        let eps = kb.cf(n.eps);
        let v = kb.fadd(mean, eps);
        let v = kb.round_bf16(v);
        let inv = kb.inv_sqrt(v);
        let unit = kb.cf(1.0);
        let rms = kb.fdiv(unit, inv);
        let rms = kb.round_bf16(rms);
        kb.for_range(first, cc, step, |kb, i| {
            let at = kb.add(read, i);
            let v = kb.load(x, at);
            let v = kb.fdiv(v, rms);
            let mut v = kb.round_bf16(v);
            if n.silu {
                v = kb.silu(v);
            }
            let v = kb.fselect(keep, v, zero);
            let to = kb.add(write, i);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// A group norm's result over a video, from the folded statistics `image::GroupStats` makes (a scale and a shift
/// a channel, floats): `x * scale + shift`, rounded; then `+ residual` (rounded) if `residual`; then SiLU if
/// `silu`; into a video whose ends are written as `ends` says. Buffers: the video; the folded statistics; the
/// residual if `residual`; the result.
#[derive(Clone, Copy, Debug)]
pub struct VideoGroupNorm {
    pub video: Video,
    pub channels: u32,
    pub residual: bool,
    pub silu: bool,
    pub ends: Ends,
    pub elem: Elem,
}

impl VideoGroupNorm {
    pub fn groups(&self) -> [u32; 3] {
        walk_groups(self.video.image, self.channels, self.video.slots())
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (video, image) = (n.video, n.video.image);
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let folded = kb.storage(Elem::F32, true);
        let residual = n.residual.then(|| kb.storage(n.elem, true));
        let out = kb.storage(n.elem, false);
        let w = walk(&mut kb, image, n.channels);
        let real = w.real;
        kb.if_(real, |kb| {
            let (y, px) = place(kb, image, w.pixel);
            let picture = inside(kb, image, y, px);
            let (frame, a_frame) = shown(kb, video, w.slot);
            let keep = kept(kb, n.ends, picture, a_frame);
            let (one, two, cc, per_slot, lead) = (kb.cu(1), kb.cu(2), kb.cu(n.channels), kb.cu(image.pixels()), kb.cu(image.lead()));
            let src = kb.add(frame, one);
            let read = kb.mul(src, per_slot);
            let read = kb.add(read, lead);
            let read = kb.add(read, w.pixel);
            let read = kb.mul(read, cc);
            let read = kb.add(read, w.channel);
            let at = kb.mul(w.channel, two);
            let next = kb.add(at, one);
            let (scale, shift) = (kb.load(folded, at), kb.load(folded, next));
            let v = kb.load(x, read);
            let v = kb.fmul(v, scale);
            let v = kb.fadd(v, shift);
            let mut v = kb.round_bf16(v);
            if let Some(residual) = residual {
                let r = kb.load(residual, read);
                let s = kb.fadd(v, r);
                v = kb.round_bf16(s);
            }
            if n.silu {
                v = kb.silu(v);
            }
            let zero = kb.cf(0.0);
            let v = kb.fselect(keep, v, zero);
            let write = kb.mul(w.slot, per_slot);
            let write = kb.add(write, lead);
            let write = kb.add(write, w.pixel);
            let write = kb.mul(write, cc);
            let write = kb.add(write, w.channel);
            kb.store(out, write, v);
        });
        kb.finish()
    }
}

/// The ends of a video written: copies of its first and last frame, or zeros. Buffers: the video (written in
/// place).
#[derive(Clone, Copy, Debug)]
pub struct FillEnds {
    pub video: Video,
    pub channels: u32,
    pub ends: Ends,
    pub elem: Elem,
}

impl FillEnds {
    pub fn groups(&self) -> [u32; 3] {
        walk_groups(self.video.image, self.channels, 2)
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (video, image) = (n.video, n.video.image);
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, false);
        let w = walk(&mut kb, image, n.channels);
        let real = w.real;
        kb.if_(real, |kb| {
            // workgroup row 0 is the first end (slot 0, a copy of slot 1), row 1 the last (slot frames + 1, of slot
            // frames).
            let (cc, per_slot, lead) = (kb.cu(n.channels), kb.cu(image.pixels()), kb.cu(image.lead()));
            let last = kb.cu(video.frames + 1);
            let slot = kb.mul(w.slot, last);
            let span = kb.cu(video.frames - 1);
            let shown_slot = kb.mul(w.slot, span);
            let one = kb.cu(1);
            let shown_slot = kb.add(shown_slot, one);
            let at = |kb: &mut Kb, s: Word| {
                let at = kb.mul(s, per_slot);
                let at = kb.add(at, lead);
                let at = kb.add(at, w.pixel);
                let at = kb.mul(at, cc);
                kb.add(at, w.channel)
            };
            let from = at(kb, shown_slot);
            let to = at(kb, slot);
            let v = if n.ends == Ends::Copies { kb.load(x, from) } else { kb.cf(0.0) };
            kb.store(x, to, v);
        });
        kb.finish()
    }
}

/// A video's channels spread into time and space (depth to space): `channels * time * space * space` channels
/// become `channels`, each frame `time` frames and each pixel `space x space`; the first `dropped` frames left
/// out. Output channel `c` of sub-frame `i`, sub-row `j`, sub-column `k` is input channel
/// `((c * time + i) * space + j) * space + k` (`"b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3)"`). The
/// result's frames are written with their borders, not its ends. Buffers: the video; the result
/// (`video.spread(time, space, dropped)`).
#[derive(Clone, Copy, Debug)]
pub struct DepthToSpace {
    pub video: Video,
    pub channels: u32,
    pub time: u32,
    pub space: u32,
    pub dropped: u32,
    pub elem: Elem,
}

impl DepthToSpace {
    pub fn result(&self) -> Video {
        self.video.spread(self.time, self.space, self.dropped)
    }

    pub fn groups(&self) -> [u32; 3] {
        let out = self.result();
        walk_groups(out.image, self.channels, out.frames)
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (out_video, image_in) = (n.result(), n.video.image);
        let image = out_video.image;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let w = walk(&mut kb, image, n.channels);
        let real = w.real;
        kb.if_(real, |kb| {
            // (`w.slot` counts the result's frames here: frame t is slot t + 1.)
            let t = w.slot;
            let (y, px) = place(kb, image, w.pixel);
            let picture = inside(kb, image, y, px);
            let one = kb.cu(1);
            let (py, pxx) = (kb.sub(y, one), kb.sub(px, one));
            let (time, space) = (kb.cu(n.time), kb.cu(n.space));
            let dropped = kb.cu(n.dropped);
            let tt = kb.add(t, dropped);
            let f = kb.udiv(tt, time);
            let ft = kb.mul(f, time);
            let i = kb.sub(tt, ft);
            let sy = kb.udiv(py, space);
            let sys = kb.mul(sy, space);
            let j = kb.sub(py, sys);
            let sx = kb.udiv(pxx, space);
            let sxs = kb.mul(sx, space);
            let k = kb.sub(pxx, sxs);
            // The input channel.
            let c = kb.mul(w.channel, time);
            let c = kb.add(c, i);
            let c = kb.mul(c, space);
            let c = kb.add(c, j);
            let c = kb.mul(c, space);
            let c = kb.add(c, k);
            let in_channels = kb.cu(n.channels * n.time * n.space * n.space);
            // The input pixel: frame f's (sy, sx), a row and a pixel into its border.
            let (row_in, per_slot_in, lead_in) = (kb.cu(image_in.row), kb.cu(image_in.pixels()), kb.cu(image_in.lead()));
            let slot_in = kb.add(f, one);
            let at = kb.mul(slot_in, per_slot_in);
            let at = kb.add(at, lead_in);
            let sy1 = kb.add(sy, one);
            let rows = kb.mul(sy1, row_in);
            let at = kb.add(at, rows);
            let sx1 = kb.add(sx, one);
            let at = kb.add(at, sx1);
            let at = kb.mul(at, in_channels);
            let at = kb.add(at, c);
            // (Outside the picture: read the buffer's first number, keep zero.)
            let zero_u = kb.cu(0);
            let at = kb.uselect(picture, at, zero_u);
            let v = kb.load(x, at);
            let zero = kb.cf(0.0);
            let v = kb.fselect(picture, v, zero);
            let (cc, per_slot, lead) = (kb.cu(n.channels), kb.cu(image.pixels()), kb.cu(image.lead()));
            let slot = kb.add(t, one);
            let to = kb.mul(slot, per_slot);
            let to = kb.add(to, lead);
            let to = kb.add(to, w.pixel);
            let to = kb.mul(to, cc);
            let to = kb.add(to, w.channel);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// A video autoencoder's encoder's downsampling (LTX-2's `SpaceToDepthDownsample`, after its convolution): `time`
/// frames and `space x space` pixels become one, their channels its channels (output channel
/// `((c * time + i) * space + j) * space + k` is channel `c` of sub-frame `i`, sub-row `j`, sub-column `k`:
/// `"b c (d p1) (h p2) (w p3) -> b (c p1 p2 p3) d h w"`). The result is the convolution's result spread so, plus
/// the input spread so with each `group` channels in a row averaged (`group = channels * time * space^2 /
/// outputs`); the mean and the sum each rounded to bf16 as the reference rounds them.
///
/// With `time` 2 the input is read with its first frame twice (the reference's `cat([x[:, :, :1], x])`): its
/// frame `n` is the input's slot `n` (slot 0 holds a copy of the first frame), and the convolution's result has
/// one frame more than the input. The result's frames are written with their borders, its ends copies of its first
/// and last frame. Buffers: the input (`video`, `channels` a pixel), the convolution's result (`conv_channels()` a
/// pixel, its frame `n` in slot `n + 1`), the result (`result()`, `outputs` a pixel).
#[derive(Clone, Copy, Debug)]
pub struct SpaceToDepth {
    pub video: Video,
    pub channels: u32,
    pub outputs: u32,
    pub time: u32,
    pub space: u32,
    pub elem: Elem,
}

impl SpaceToDepth {
    /// The convolution's outputs: a part of the result's channels.
    pub fn conv_channels(&self) -> u32 {
        self.outputs / (self.time * self.space * self.space)
    }

    /// The frames the convolution makes: the input's, one more when time is halved.
    pub fn conv_video(&self) -> Video {
        Video { frames: self.video.frames + self.time - 1, ..self.video }
    }

    pub fn result(&self) -> Video {
        let v = self.video;
        Video::new(v.frames.div_ceil(self.time), v.image.height / self.space, v.image.width / self.space)
    }

    pub fn groups(&self) -> [u32; 3] {
        let out = self.result();
        walk_groups(out.image, self.outputs, out.slots())
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (out_video, image_in) = (n.result(), n.video.image);
        let image = out_video.image;
        let spread = n.time * n.space * n.space;
        assert!(n.outputs.is_multiple_of(spread) && (n.channels * spread).is_multiple_of(n.outputs), "the result's channels divide evenly");
        assert!(n.time == 1 || (n.time == 2 && n.video.frames % 2 == 1), "time is halved from an odd count of frames");
        let group = n.channels * spread / n.outputs;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let conv = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let w = walk(&mut kb, image, n.outputs);
        let real = w.real;
        kb.if_(real, |kb| {
            let (y, px) = place(kb, image, w.pixel);
            let picture = inside(kb, image, y, px);
            let (t, _) = shown(kb, out_video, w.slot);
            let one = kb.cu(1);
            let (py, pxx) = (kb.sub(y, one), kb.sub(px, one));
            let (time, space) = (kb.cu(n.time), kb.cu(n.space));
            // A channel's sub-frame, sub-row, sub-column and own channel: ((c * time + i) * space + j) * space + k.
            let split = |kb: &mut Kb, ch: Word| {
                let k = kb.umod(ch, space);
                let rest = kb.udiv(ch, space);
                let j = kb.umod(rest, space);
                let rest = kb.udiv(rest, space);
                let i = kb.umod(rest, time);
                let c = kb.udiv(rest, time);
                (c, i, j, k)
            };
            // Where channel `c` of the source pixel of sub-place (i, j, k) is, in a video of `image_in` whose frame
            // `t * time + i` is in slot that plus `slot_shift`.
            let source = |kb: &mut Kb, (c, i, j, k): (Word, Word, Word, Word), slot_shift: u32, channels: u32| {
                let frame = kb.mul(t, time);
                let frame = kb.add(frame, i);
                let shift = kb.cu(slot_shift);
                let slot = kb.add(frame, shift);
                let sy = kb.mul(py, space);
                let sy = kb.add(sy, j);
                let sx = kb.mul(pxx, space);
                let sx = kb.add(sx, k);
                let (row_in, per_slot_in, lead_in) = (kb.cu(image_in.row), kb.cu(image_in.pixels()), kb.cu(image_in.lead()));
                let at = kb.mul(slot, per_slot_in);
                let at = kb.add(at, lead_in);
                let sy1 = kb.add(sy, one);
                let rows = kb.mul(sy1, row_in);
                let at = kb.add(at, rows);
                let sx1 = kb.add(sx, one);
                let at = kb.add(at, sx1);
                let cc = kb.cu(channels);
                let at = kb.mul(at, cc);
                let at = kb.add(at, c);
                // (Outside the picture: read the buffer's first number, keep zero.)
                let zero_u = kb.cu(0);
                kb.uselect(picture, at, zero_u)
            };
            let parts = split(kb, w.channel);
            let at = source(kb, parts, 1, n.conv_channels());
            let conv_v = kb.load(conv, at);
            // The input's frame n is slot n with time halved (slot 0 the first frame's copy), slot n + 1 otherwise.
            let f32t = kb.ty(Elem::F32);
            let sum = kb.var(f32t);
            let zero = kb.cf(0.0);
            kb.set(sum, zero);
            for g in 0..group {
                let gc = kb.cu(group);
                let ch = kb.mul(w.channel, gc);
                let gi = kb.cu(g);
                let ch = kb.add(ch, gi);
                let parts = split(kb, ch);
                let at = source(kb, parts, 2 - n.time, n.channels);
                let v = kb.load(x, at);
                let s = kb.get(sum);
                let s = kb.fadd(s, v);
                kb.set(sum, s);
            }
            let s = kb.get(sum);
            let count = kb.cf(group as f32);
            let mean = kb.fdiv(s, count);
            let mean = kb.round_bf16(mean);
            let v = kb.fadd(conv_v, mean);
            let v = kb.fselect(picture, v, zero);
            let (cc, per_slot, lead) = (kb.cu(n.outputs), kb.cu(image.pixels()), kb.cu(image.lead()));
            let to = kb.mul(w.slot, per_slot);
            let to = kb.add(to, lead);
            let to = kb.add(to, w.pixel);
            let to = kb.mul(to, cc);
            let to = kb.add(to, w.channel);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// Copies of a video's first frame into the `before` slots before it (from slot `1 - before` to slot 0): a causal
/// convolution's padding in time, which reads two frames before the first, or three where the frames are read with
/// the first twice (`SpaceToDepth` with `time` 2). Bound `before - 1` slots before the video's own start (its
/// buffer holds as many slots more before it). Buffers: the video.
#[derive(Clone, Copy, Debug)]
pub struct Lead {
    pub video: Video,
    pub channels: u32,
    pub before: u32,
    pub elem: Elem,
}

impl Lead {
    pub fn groups(&self) -> [u32; 3] {
        walk_groups(self.video.image, self.channels, self.before)
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let image = n.video.image;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let w = walk(&mut kb, image, n.channels);
        let real = w.real;
        kb.if_(real, |kb| {
            // (Bound so that the first frame is slot `before`.)
            let (cc, per_slot, lead) = (kb.cu(n.channels), kb.cu(image.pixels()), kb.cu(image.lead()));
            let at = |kb: &mut Kb, s: Word| {
                let at = kb.mul(s, per_slot);
                let at = kb.add(at, lead);
                let at = kb.add(at, w.pixel);
                let at = kb.mul(at, cc);
                kb.add(at, w.channel)
            };
            let first = kb.cu(n.before);
            let from = at(kb, first);
            let to = at(kb, w.slot);
            let v = kb.load(x, from);
            kb.store(x, to, v);
        });
        kb.finish()
    }
}

/// Latent tokens of a spectrogram into its time rows (`video`: a frame a time row, a picture one row of `bins`
/// high), each number times its spread plus its mean (`x * std + mean`, each step rounded as a reference in bf16
/// rounds it), the ends zeros. A token is `latent` channels of `bins` numbers (`c * bins + bin`); a pixel has
/// `channels` numbers, the latent's then zeros. Buffers: the tokens; the statistics (floats: a spread a number of a
/// token, then a mean); the video.
#[derive(Clone, Copy, Debug)]
pub struct SpectrumIn {
    pub video: Video,
    pub latent: u32,
    pub channels: u32,
    pub elem: Elem,
}

impl SpectrumIn {
    pub fn groups(&self) -> [u32; 3] {
        walk_groups(self.video.image, self.channels, self.video.slots())
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (video, image) = (n.video, n.video.image);
        assert!(image.height == 1, "a spectrogram's frame is one row");
        let mut kb = Kb::new(THREADS);
        let tokens = kb.storage(n.elem, true);
        let stats = kb.storage(Elem::F32, true);
        let out = kb.storage(n.elem, false);
        let w = walk(&mut kb, image, n.channels);
        let real = w.real;
        kb.if_(real, |kb| {
            let (y, x) = place(kb, image, w.pixel);
            let picture = inside(kb, image, y, x);
            let (frame, a_frame) = shown(kb, video, w.slot);
            let keep = kb.and(picture, a_frame);
            let latent = kb.cu(n.latent);
            let of_latent = kb.ult(w.channel, latent);
            let keep = kb.and(keep, of_latent);
            // The token's number: frame, channel, bin (x - 1).
            let (one, bins) = (kb.cu(1), kb.cu(image.width));
            let bin = kb.sub(x, one);
            let width = kb.cu(n.latent * image.width);
            let number = kb.mul(w.channel, bins);
            let number = kb.add(number, bin);
            let token = kb.mul(frame, width);
            let token = kb.add(token, number);
            let zero_u = kb.cu(0);
            let (token, number) = (kb.uselect(keep, token, zero_u), kb.uselect(keep, number, zero_u));
            let v = kb.load(tokens, token);
            let mean_at = kb.add(number, width);
            let (std, mean) = (kb.load(stats, number), kb.load(stats, mean_at));
            let v = kb.fmul(v, std);
            let v = kb.round_bf16(v);
            let v = kb.fadd(v, mean);
            let zero = kb.cf(0.0);
            let v = kb.fselect(keep, v, zero);
            let (lead, per_slot, cc) = (kb.cu(image.lead()), kb.cu(image.pixels()), kb.cu(n.channels));
            let at = kb.mul(w.slot, per_slot);
            let at = kb.add(at, lead);
            let at = kb.add(at, w.pixel);
            let at = kb.mul(at, cc);
            let at = kb.add(at, w.channel);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// A spectrogram (a video of one-row pictures) with twice the frames and twice the pixels a row, each number
/// repeated (nearest-neighbour upsampling in time and frequency), the ends zeros. Buffers: the video; the result.
#[derive(Clone, Copy, Debug)]
pub struct Doubled {
    pub video: Video,
    pub channels: u32,
    pub elem: Elem,
}

impl Doubled {
    pub fn result(&self) -> Video {
        Video::new(2 * self.video.frames, 1, 2 * self.video.image.width)
    }

    pub fn groups(&self) -> [u32; 3] {
        let r = self.result();
        walk_groups(r.image, self.channels, r.slots())
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (from, to) = (n.video, n.result());
        assert!(from.image.height == 1, "a spectrogram's frame is one row");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let w = walk(&mut kb, to.image, n.channels);
        let real = w.real;
        kb.if_(real, |kb| {
            let (y, px) = place(kb, to.image, w.pixel);
            let picture = inside(kb, to.image, y, px);
            let (frame, a_frame) = shown(kb, to, w.slot);
            let keep = kb.and(picture, a_frame);
            // The source: frame / 2, pixel (x - 1) / 2 of its row.
            let (one, two) = (kb.cu(1), kb.cu(2));
            let pxx = kb.sub(px, one);
            let (sf, sx) = (kb.udiv(frame, two), kb.udiv(pxx, two));
            let zero_u = kb.cu(0);
            let sx = kb.uselect(keep, sx, zero_u);
            let (per_slot, first) = (kb.cu(from.image.pixels()), kb.cu(from.image.at(0, 0)));
            let slot = kb.add(sf, one);
            let at = kb.mul(slot, per_slot);
            let at = kb.add(at, first);
            let at = kb.add(at, sx);
            let cc = kb.cu(n.channels);
            let at = kb.mul(at, cc);
            let at = kb.add(at, w.channel);
            let v = kb.load(x, at);
            let zero = kb.cf(0.0);
            let v = kb.fselect(keep, v, zero);
            let (lead, to_slot) = (kb.cu(to.image.lead()), kb.cu(to.image.pixels()));
            let o = kb.mul(w.slot, to_slot);
            let o = kb.add(o, lead);
            let o = kb.add(o, w.pixel);
            let o = kb.mul(o, cc);
            let o = kb.add(o, w.channel);
            kb.store(out, o, v);
        });
        kb.finish()
    }
}

/// Every second frame and every second pixel of a spectrogram (a video of one-row pictures): frames 0, 2, 4...,
/// pixels 1, 3, 5..., the ends zeros. After a causal 3 x 3 convolution, what the same convolution makes at a stride
/// of 2 padded before in time and after in frequency. Buffers: the video; the result.
#[derive(Clone, Copy, Debug)]
pub struct Halved {
    pub video: Video,
    pub channels: u32,
    pub elem: Elem,
}

impl Halved {
    pub fn result(&self) -> Video {
        Video::new(self.video.frames.div_ceil(2), 1, self.video.image.width / 2)
    }

    pub fn groups(&self) -> [u32; 3] {
        let r = self.result();
        walk_groups(r.image, self.channels, r.slots())
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (from, to) = (n.video, n.result());
        assert!(from.image.height == 1, "a spectrogram's frame is one row");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let w = walk(&mut kb, to.image, n.channels);
        let real = w.real;
        kb.if_(real, |kb| {
            let (y, px) = place(kb, to.image, w.pixel);
            let picture = inside(kb, to.image, y, px);
            let (frame, a_frame) = shown(kb, to, w.slot);
            let keep = kb.and(picture, a_frame);
            // The source: frame 2 f, pixel 2 (x - 1) + 1 of its row.
            let (one, two, zero_u) = (kb.cu(1), kb.cu(2), kb.cu(0));
            let sx = kb.sub(px, one);
            let sx = kb.mul(sx, two);
            let sx = kb.add(sx, one);
            let sx = kb.uselect(keep, sx, zero_u);
            let (per_slot, first) = (kb.cu(from.image.pixels()), kb.cu(from.image.at(0, 0)));
            let slot = kb.mul(frame, two);
            let slot = kb.add(slot, one);
            let at = kb.mul(slot, per_slot);
            let at = kb.add(at, first);
            let at = kb.add(at, sx);
            let cc = kb.cu(n.channels);
            let at = kb.mul(at, cc);
            let at = kb.add(at, w.channel);
            let v = kb.load(x, at);
            let zero = kb.cf(0.0);
            let v = kb.fselect(keep, v, zero);
            let (lead, to_slot) = (kb.cu(to.image.lead()), kb.cu(to.image.pixels()));
            let o = kb.mul(w.slot, to_slot);
            let o = kb.add(o, lead);
            let o = kb.add(o, w.pixel);
            let o = kb.mul(o, cc);
            let o = kb.add(o, w.channel);
            kb.store(out, o, v);
        });
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_video_s_slots_and_its_buffer() {
        let video = Video::new(7, 16, 24);
        let p = 18 * 26;
        assert_eq!((video.slots(), video.frame_pixels(), video.at(0, 0, 0)), (9, p, p + 27 + 27));
        assert_eq!(video.bytes(128, Elem::Bf16), (9 * p as u64 + 54) * 256);
        assert_eq!(video.tall().pixels(), 7 * p);
        assert_eq!(video.spread(2, 2, 1), Video::new(13, 32, 48));
    }

    #[test]
    fn the_video_kernels_assemble() {
        let (video, elem) = (Video::new(7, 16, 24), Elem::Bf16);
        let input = VideoIn { video, channels: 128, ends: Ends::Copies, elem };
        assert_eq!((input.kernel().buffers, input.groups()), (3, [(18 * 26 * 128u32).div_ceil(256), 9, 1]));
        let zeros = VideoIn { ends: Ends::Zeros, ..input };
        assert_eq!(zeros.kernel().buffers, 3);
        let output = VideoOut { video, channels: 128, normalize: true, elem };
        assert_eq!((output.kernel().buffers, output.groups()), (3, [16 * 24 * 128 / 256, 7, 1]));
        let norm = PixelNorm { video, channels: 1024, eps: 1e-8, silu: true, ends: Ends::Copies, elem };
        assert_eq!((norm.kernel().buffers, norm.groups()), (2, [18 * 26, 9, 1]));
        let group = VideoGroupNorm { video, channels: 1024, residual: true, silu: true, ends: Ends::Zeros, elem };
        assert_eq!(group.kernel().buffers, 4);
        let ends = FillEnds { video, channels: 512, ends: Ends::Copies, elem };
        assert_eq!((ends.kernel().buffers, ends.groups()[1]), (1, 2));
        let spectrum = Video::new(51, 1, 16);
        let input = SpectrumIn { video: spectrum, latent: 8, channels: 16, elem };
        assert_eq!((input.kernel().buffers, input.groups()), (3, [(3 * 18 * 16u32).div_ceil(256), 53, 1]));
        let doubled = Doubled { video: spectrum, channels: 512, elem };
        assert_eq!((doubled.kernel().buffers, doubled.result()), (2, Video::new(102, 1, 32)));
        let halved = Halved { video: Video::new(101, 1, 32), channels: 512, elem };
        assert_eq!((halved.kernel().buffers, halved.result()), (2, Video::new(51, 1, 16)));
        let d2s = DepthToSpace { video, channels: 512, time: 2, space: 2, dropped: 1, elem };
        assert_eq!((d2s.result(), d2s.kernel().buffers), (Video::new(13, 32, 48), 2));
    }
}
