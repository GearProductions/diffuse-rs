//! Images, and the kernels of a convolutional autoencoder between its convolutions: the group norm (sums, statistics,
//! then the norm itself with its activation), the doubling and halving of an image, the unpacking of latent tokens into one.
//! And those of a spectral audio decoder (ACE Music's): the Snake activation, a transposed convolution's phases
//! interleaved into the larger image, and a 7 x 7 convolution's taps gathered into a spectrum.
//!
//! An `Image` is laid out for the convolution in `gemm`: pixels row after row, each pixel its channels, inside a
//! border of zeros, so that a 3 x 3 window is nine reads at fixed distances with no test at the edges. Every
//! kernel that writes an image writes the border's zeros with it: a buffer is never trusted to hold them.

use crate::{Elem, Kb, Kernel, Var};

/// Threads of a workgroup here: one subgroup, so that a sum over the workgroup is one instruction.
const THREADS: u32 = 32;
/// Numbers a thread takes, one after the other.
const RUN: u32 = 8;
/// Pixels a thread of `GroupSums` takes.
const PIXELS: u32 = 8;

/// An id of the kernel being built.
type Word = u32;

/// A picture of `height` x `width` pixels in its border: a row of zeros above and below, a pixel of zeros before
/// each row and `row - width - 1` (one at least) after. A buffer holds `lead()` pixels more before and after,
/// which no result depends on: the window of the border's first pixel starts there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub height: u32,
    pub width: u32,
    /// Pixels from a row's start to the next's.
    pub row: u32,
}

impl Image {
    pub fn new(height: u32, width: u32) -> Image {
        Image { height, width, row: width + 2 }
    }
    /// The picture's pixels and its border's: what a kernel writes.
    pub fn pixels(&self) -> u32 {
        (self.height + 2) * self.row
    }
    /// Pixels of a buffer before the border's first.
    pub fn lead(&self) -> u32 {
        self.row + 1
    }
    /// Bytes of a buffer of this image with `channels` numbers of `elem` a pixel.
    pub fn bytes(&self, channels: u32, elem: Elem) -> u64 {
        (self.pixels() + 2 * self.lead()) as u64 * channels as u64 * elem.bytes() as u64
    }
    /// Where the picture's pixel (y, x) is among a buffer's pixels.
    pub fn at(&self, y: u32, x: u32) -> u32 {
        self.lead() + (y + 1) * self.row + x + 1
    }
    /// The same image twice as high and wide.
    pub fn doubled(&self) -> Image {
        Image::new(2 * self.height, 2 * self.width)
    }
    /// The same image half as high and wide.
    pub fn halved(&self) -> Image {
        Image::new(self.height / 2, self.width / 2)
    }
}

/// The first `kept` numbers of every pixel of an image (`held` a pixel), pixel after pixel and row after row, without
/// the border: what is read back of a picture. Buffers: the image, the numbers.
#[derive(Clone, Copy, Debug)]
pub struct Packed {
    pub image: Image,
    pub held: u32,
    pub kept: u32,
    pub elem: Elem,
}

impl Packed {
    const THREADS: u32 = 64;

    pub fn groups(&self) -> [u32; 3] {
        [self.image.width.div_ceil(Self::THREADS), self.image.height, 1]
    }
    pub fn bytes(&self) -> u64 {
        (self.image.height * self.image.width * self.kept) as u64 * self.elem.bytes() as u64
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(Self::THREADS);
        let (from, to) = (kb.storage(n.elem, true), kb.storage(n.elem, false));
        let (group, y, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (threads, width) = (kb.cu(Self::THREADS), kb.cu(n.image.width));
        let first = kb.mul(group, threads);
        let x = kb.add(first, me);
        let inside = kb.ult(x, width);
        kb.if_(inside, |kb| {
            let (row, lead, held, kept) = (kb.cu(n.image.row), kb.cu(n.image.at(0, 0)), kb.cu(n.held), kb.cu(n.kept));
            let (line, out) = (kb.mul(y, row), kb.mul(y, width));
            let pixel = kb.add(line, lead);
            let (pixel, out) = (kb.add(pixel, x), kb.add(out, x));
            let (pixel, out) = (kb.mul(pixel, held), kb.mul(out, kept));
            for c in 0..n.kept {
                let c = kb.cu(c);
                let (at, to_at) = (kb.add(pixel, c), kb.add(out, c));
                let v = kb.load(from, at);
                kb.store(to, to_at, v);
            }
        });
        kb.finish()
    }
}

/// A thread's run of numbers in one row of an image, border included: what the kernels below walk. A run stays
/// inside one pixel (a pixel's numbers are a multiple of `RUN`), so that a pixel's place is worked out once a
/// thread and the loop over its numbers only reads, computes and writes.
struct Walk {
    /// The row, from the border's first.
    y: Word,
    /// The run's pixel in the row, and the row's number that is the pixel's first.
    pixel: Word,
    base: Word,
    /// The run: numbers `first..end` of the row's.
    first: Word,
    end: Word,
}

/// The workgroups for `rows` rows of `per_row` numbers.
fn walk_groups(per_row: u32, rows: u32) -> [u32; 3] {
    [per_row.div_ceil(THREADS * RUN), rows, 1]
}

fn walk(kb: &mut Kb, per_row: u32, channels: u32) -> Walk {
    assert!(channels.is_multiple_of(RUN), "a pixel's numbers are taken {RUN} at a time");
    let (chunk, y, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
    let (per_group, run, all, channels) = (kb.cu(THREADS * RUN), kb.cu(RUN), kb.cu(per_row), kb.cu(channels));
    let first = kb.mul(chunk, per_group);
    let mine = kb.mul(me, run);
    let first = kb.add(first, mine);
    let end = kb.add(first, run);
    let end = kb.umin(end, all);
    let pixel = kb.udiv(first, channels);
    let base = kb.mul(pixel, channels);
    Walk { y, pixel, base, first, end }
}

/// Whether (y, x), counted from the border's first row and pixel, is in the picture.
fn inside(kb: &mut Kb, image: Image, y: Word, x: Word) -> Word {
    let (one, h, w) = (kb.cu(1), kb.cu(image.height), kb.cu(image.width));
    // (Unsigned: 0 - 1 is the largest number, so one test is both sides.)
    let (y, x) = (kb.sub(y, one), kb.sub(x, one));
    let (rows, cols) = (kb.ult(y, h), kb.ult(x, w));
    kb.and(rows, cols)
}

/// The first half of a group norm: for each of `sets` groups of channels, the sum and the sum of squares over
/// some pixels, a workgroup's pixels at a time. The border's zeros add nothing, so nothing is tested.
/// Buffers: the image; the partial sums, floats, for each workgroup `sets` pairs (sum, sum of squares).
#[derive(Clone, Copy, Debug)]
pub struct GroupSums {
    pub image: Image,
    pub channels: u32,
    /// The norm's groups of channels (32 in the decoders so far).
    pub sets: u32,
    pub elem: Elem,
}

impl GroupSums {
    pub fn groups(&self) -> [u32; 3] {
        [self.image.pixels().div_ceil(THREADS * PIXELS), 1, 1]
    }
    /// Bytes of the partial sums.
    pub fn bytes(&self) -> u64 {
        self.groups()[0] as u64 * self.sets as u64 * 8
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.channels.is_multiple_of(n.sets), "a group norm's groups are equal shares of the channels");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let partial = kb.storage(Elem::F32, false);
        let f32t = kb.ty(Elem::F32);
        let (chunk, me) = (kb.workgroup_id(0), kb.local_index());
        let (per_group, run, pixels) = (kb.cu(THREADS * PIXELS), kb.cu(PIXELS), kb.cu(n.image.pixels()));
        let first = kb.mul(chunk, per_group);
        let mine = kb.mul(me, run);
        let first = kb.add(first, mine);
        let end = kb.add(first, run);
        let end = kb.umin(end, pixels);
        let zero = kb.cf(0.0);
        let sums: Vec<(Var, Var)> = (0..n.sets)
            .map(|_| {
                let (s, q) = (kb.var(f32t), kb.var(f32t));
                kb.set(s, zero);
                kb.set(q, zero);
                (s, q)
            })
            .collect();
        let share = n.channels / n.sets;
        let (one, channels, lead, per) = (kb.cu(1), kb.cu(n.channels), kb.cu(n.image.lead()), kb.cu(share));
        kb.for_range(first, end, one, |kb, pixel| {
            let at = kb.add(pixel, lead);
            let base = kb.mul(at, channels);
            for (set, (s, q)) in sums.iter().enumerate() {
                let from = kb.cu(set as u32 * share);
                let from = kb.add(base, from);
                let to = kb.add(from, per);
                kb.for_range(from, to, one, |kb, i| {
                    let v = kb.load(x, i);
                    let a = kb.get(*s);
                    let a = kb.fadd(a, v);
                    kb.set(*s, a);
                    let vv = kb.fmul(v, v);
                    let b = kb.get(*q);
                    let b = kb.fadd(b, vv);
                    kb.set(*q, b);
                });
            }
        });
        // The workgroup's sums, written by its first thread.
        let writer = kb.ult(me, one);
        let pairs = kb.cu(2 * n.sets);
        let out = kb.mul(chunk, pairs);
        for (set, (s, q)) in sums.iter().enumerate() {
            let (a, b) = (kb.get(*s), kb.get(*q));
            let (a, b) = (kb.subgroup_add(a), kb.subgroup_add(b));
            let at = kb.cu(2 * set as u32);
            let at = kb.add(out, at);
            let next = kb.add(at, one);
            kb.if_(writer, |kb| {
                kb.store(partial, at, a);
                kb.store(partial, next, b);
            });
        }
        kb.finish()
    }
}

/// The second half: the partial sums of `chunks` workgroups made each group's mean and `1 / sqrt(variance + eps)`
/// over `count` numbers (the picture's pixels times a group's channels), and those folded with the norm's
/// weights and biases into what the norm applies: for each channel a scale and a shift, `(x - mean) * by *
/// weight + bias` being `x * scale + shift`. A workgroup a group.
/// Buffers: the partial sums; the weights then the biases, floats, a channel each; the result, floats, `channels`
/// pairs (scale, shift).
#[derive(Clone, Copy, Debug)]
pub struct GroupStats {
    pub chunks: u32,
    pub channels: u32,
    pub sets: u32,
    pub count: f32,
    pub eps: f32,
}

impl GroupStats {
    pub fn groups(&self) -> [u32; 3] {
        [self.sets, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let share = n.channels / n.sets;
        assert!(n.channels.is_multiple_of(n.sets) && share <= THREADS, "a group's channels are written a thread each");
        let mut kb = Kb::new(THREADS);
        let partial = kb.storage(Elem::F32, true);
        let affine = kb.storage(Elem::F32, true);
        let folded = kb.storage(Elem::F32, false);
        let f32t = kb.ty(Elem::F32);
        let (set, me) = (kb.workgroup_id(0), kb.local_index());
        let (s, q) = (kb.var(f32t), kb.var(f32t));
        let zero = kb.cf(0.0);
        kb.set(s, zero);
        kb.set(q, zero);
        let (chunks, step, pairs, one, two) = (kb.cu(n.chunks), kb.cu(THREADS), kb.cu(2 * n.sets), kb.cu(1), kb.cu(2));
        let mine = kb.mul(set, two);
        kb.for_range(me, chunks, step, |kb, chunk| {
            let at = kb.mul(chunk, pairs);
            let at = kb.add(at, mine);
            let next = kb.add(at, one);
            let (a, b) = (kb.load(partial, at), kb.load(partial, next));
            let v = kb.get(s);
            let v = kb.fadd(v, a);
            kb.set(s, v);
            let v = kb.get(q);
            let v = kb.fadd(v, b);
            kb.set(q, v);
        });
        let (a, b) = (kb.get(s), kb.get(q));
        let (a, b) = (kb.subgroup_add(a), kb.subgroup_add(b));
        let (count, eps) = (kb.cf(n.count), kb.cf(n.eps));
        let mean = kb.fdiv(a, count);
        let square = kb.fdiv(b, count);
        let mm = kb.fmul(mean, mean);
        let var = kb.fsub(square, mm);
        let var = kb.fmax(var, zero);
        let var = kb.fadd(var, eps);
        let by = kb.inv_sqrt(var);
        // A thread a channel of the group.
        let (share, channels) = (kb.cu(share), kb.cu(n.channels));
        let writer = kb.ult(me, share);
        let channel = kb.mul(set, share);
        let channel = kb.add(channel, me);
        kb.if_(writer, |kb| {
            let bias_at = kb.add(channel, channels);
            let (weight, bias) = (kb.load(affine, channel), kb.load(affine, bias_at));
            let scale = kb.fmul(by, weight);
            let less = kb.fmul(mean, scale);
            let shift = kb.fsub(bias, less);
            let at = kb.mul(channel, two);
            let next = kb.add(at, one);
            kb.store(folded, at, scale);
            kb.store(folded, next, shift);
        });
        kb.finish()
    }
}

/// The norm itself: `x * scale + shift`, a channel's scale and shift from `GroupStats`, then `swish` when asked
/// (`v / (1 + exp(-v))`). The result is an image with its border of zeros, or, `flat`, the picture's pixels
/// alone, row after row: the tokens of an attention.
/// Buffers: the image; the scales and shifts (`GroupStats`); the result.
#[derive(Clone, Copy, Debug)]
pub struct GroupNorm {
    pub image: Image,
    pub channels: u32,
    pub elem: Elem,
    pub swish: bool,
    pub flat: bool,
}

impl GroupNorm {
    pub fn groups(&self) -> [u32; 3] {
        let (image, c) = (self.image, self.channels);
        if self.flat { walk_groups(image.width * c, image.height) } else { walk_groups(image.row * c, image.height + 2) }
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let folded = kb.storage(Elem::F32, true);
        let out = kb.storage(n.elem, false);
        let walk = walk(&mut kb, if n.flat { n.image.width } else { n.image.row } * n.channels, n.channels);
        let (one_u, two, channels) = (kb.cu(1), kb.cu(2), kb.cu(n.channels));
        let (row, lead, width) = (kb.cu(n.image.row), kb.cu(n.image.lead()), kb.cu(n.image.width));
        let (one, zero) = (kb.cf(1.0), kb.cf(0.0));
        // The row's first number where it is read and where it is written. A flat result's row is the picture's,
        // one row and one pixel inside the border.
        let y = if n.flat { kb.add(walk.y, one_u) } else { walk.y };
        let read = kb.mul(y, row);
        let read = kb.add(read, lead);
        let read = if n.flat { kb.add(read, one_u) } else { read };
        let read = kb.mul(read, channels);
        let write = if n.flat {
            let at = kb.mul(walk.y, width);
            kb.mul(at, channels)
        } else {
            read
        };
        let real = (!n.flat).then(|| inside(&mut kb, n.image, walk.y, walk.pixel));
        kb.for_range(walk.first, walk.end, one_u, |kb, i| {
            let channel = kb.sub(i, walk.base);
            let at = kb.mul(channel, two);
            let next = kb.add(at, one_u);
            let (scale, shift) = (kb.load(folded, at), kb.load(folded, next));
            let from = kb.add(read, i);
            let v = kb.load(x, from);
            let v = kb.fmul(v, scale);
            let mut v = kb.fadd(v, shift);
            if n.swish {
                let minus = kb.fsub(zero, v);
                let e = kb.exp(minus);
                let d = kb.fadd(one, e);
                v = kb.fdiv(v, d);
            }
            if let Some(real) = real {
                v = kb.fselect(real, v, zero);
            }
            let to = kb.add(write, i);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// A pixel norm with weights (Wan's and Qwen-Image's autoencoders, `RMS_norm`): each pixel's numbers over their
/// root mean square (`x / sqrt(mean(x^2) + eps)`, rounded), times a weight a channel, then `swish` when asked. The
/// result is an image with its border of zeros, or, `flat`, the picture's pixels alone, row after row: the tokens
/// of an attention. A subgroup a pixel.
/// Buffers: the image; the weights, floats, one a channel; the result.
#[derive(Clone, Copy, Debug)]
pub struct PixelRms {
    pub image: Image,
    pub channels: u32,
    pub eps: f32,
    pub elem: Elem,
    pub swish: bool,
    pub flat: bool,
}

impl PixelRms {
    pub fn groups(&self) -> [u32; 3] {
        let image = self.image;
        if self.flat { [image.width, image.height, 1] } else { [image.row, image.height + 2, 1] }
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let image = n.image;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let weights = kb.storage(Elem::F32, true);
        let out = kb.storage(n.elem, false);
        let f32t = kb.ty(Elem::F32);
        let (px, y, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (one, channels, row, lead, step) = (kb.cu(1), kb.cu(n.channels), kb.cu(image.row), kb.cu(image.lead()), kb.cu(THREADS));
        // The pixel read (a flat result's pixel is the picture's: one row and one pixel inside the border) and
        // the one written.
        let (ry, rx) = if n.flat { (kb.add(y, one), kb.add(px, one)) } else { (y, px) };
        let read = kb.mul(ry, row);
        let read = kb.add(read, lead);
        let read = kb.add(read, rx);
        let read = kb.mul(read, channels);
        let write = if n.flat {
            let width = kb.cu(image.width);
            let at = kb.mul(y, width);
            let at = kb.add(at, px);
            kb.mul(at, channels)
        } else {
            read
        };
        let real = (!n.flat).then(|| inside(&mut kb, image, y, px));
        let zero = kb.cf(0.0);
        let sum = kb.var(f32t);
        kb.set(sum, zero);
        kb.for_range(me, channels, step, |kb, i| {
            let at = kb.add(read, i);
            let v = kb.load(x, at);
            let sq = kb.fmul(v, v);
            let s = kb.get(sum);
            let s = kb.fadd(s, sq);
            kb.set(sum, s);
        });
        let mine = kb.get(sum);
        let all = kb.subgroup_add(mine);
        let count = kb.cf(n.channels as f32);
        let mean = kb.fdiv(all, count);
        let eps = kb.cf(n.eps);
        let v = kb.fadd(mean, eps);
        let inv = kb.inv_sqrt(v);
        kb.for_range(me, channels, step, |kb, i| {
            let at = kb.add(read, i);
            let v = kb.load(x, at);
            let v = kb.fmul(v, inv);
            let v = kb.round_bf16(v);
            let g = kb.load(weights, i);
            let mut v = kb.fmul(v, g);
            if n.swish {
                v = kb.round_bf16(v);
                v = kb.silu(v);
            }
            if let Some(real) = real {
                v = kb.fselect(real, v, zero);
            }
            let to = kb.add(write, i);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// An image twice as high and wide, each pixel repeated (the nearest pixel), with its border.
/// Buffers: the image; the doubled image (`image.doubled()`).
#[derive(Clone, Copy, Debug)]
pub struct Doubled {
    pub image: Image,
    pub channels: u32,
    pub elem: Elem,
}

impl Doubled {
    pub fn groups(&self) -> [u32; 3] {
        let to = self.image.doubled();
        walk_groups(to.row * self.channels, to.height + 2)
    }

    pub fn kernel(&self) -> Kernel {
        let (n, to) = (*self, self.image.doubled());
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let walk = walk(&mut kb, to.row * n.channels, n.channels);
        let (one, two, channels, zero) = (kb.cu(1), kb.cu(2), kb.cu(n.channels), kb.cf(0.0));
        let (row, lead, to_row, to_lead) = (kb.cu(n.image.row), kb.cu(n.image.lead()), kb.cu(to.row), kb.cu(to.lead()));
        let (last_y, last_x) = (kb.cu(n.image.height - 1), kb.cu(n.image.width - 1));
        let write = kb.mul(walk.y, to_row);
        let write = kb.add(write, to_lead);
        let write = kb.mul(write, channels);
        // The row read: half the picture's row, kept inside the picture for the border's rows (whose result is 0).
        let y = kb.sub(walk.y, one);
        let y = kb.udiv(y, two);
        let y = kb.umin(y, last_y);
        let y = kb.add(y, one);
        let read = kb.mul(y, row);
        let read = kb.add(read, lead);
        let read = kb.add(read, one);
        // The pixel read: half the picture's pixel, kept inside the picture likewise.
        let px = kb.sub(walk.pixel, one);
        let px = kb.udiv(px, two);
        let px = kb.umin(px, last_x);
        let read = kb.add(read, px);
        let read = kb.mul(read, channels);
        let real = inside(&mut kb, to, walk.y, walk.pixel);
        kb.for_range(walk.first, walk.end, one, |kb, i| {
            let channel = kb.sub(i, walk.base);
            let from = kb.add(read, channel);
            let v = kb.load(x, from);
            let v = kb.fselect(real, v, zero);
            let to = kb.add(write, i);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// Every second pixel of every second row, from the second: what a convolution of stride 2 is, of the same
/// convolution at stride 1 (an encoder's halving, `diffusers`' `Downsample2D`, pads one row and column of zeros
/// after the picture and none before, so its window over output pixel (y, x) is centred on input (2y+1, 2x+1)).
/// Buffers: the image (of even sides); the halved image (`image.halved()`), with its border.
#[derive(Clone, Copy, Debug)]
pub struct Halved {
    pub image: Image,
    pub channels: u32,
    pub elem: Elem,
}

impl Halved {
    pub fn groups(&self) -> [u32; 3] {
        let to = self.image.halved();
        walk_groups(to.row * self.channels, to.height + 2)
    }

    pub fn kernel(&self) -> Kernel {
        let (n, to) = (*self, self.image.halved());
        assert!(n.image.height.is_multiple_of(2) && n.image.width.is_multiple_of(2), "an image halved has even sides");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let walk = walk(&mut kb, to.row * n.channels, n.channels);
        let (one, two, channels, zero) = (kb.cu(1), kb.cu(2), kb.cu(n.channels), kb.cf(0.0));
        let (row, lead, to_row, to_lead) = (kb.cu(n.image.row), kb.cu(n.image.lead()), kb.cu(to.row), kb.cu(to.lead()));
        let (last_y, last_x) = (kb.cu(n.image.height), kb.cu(n.image.width));
        let write = kb.mul(walk.y, to_row);
        let write = kb.add(write, to_lead);
        let write = kb.mul(write, channels);
        // Output row y (from the border's) is the picture's y - 1, read from the picture's 2y - 1: the border's row
        // 2y. Kept inside the buffer for the border's rows, whose result is 0.
        let y = kb.mul(walk.y, two);
        let y = kb.umin(y, last_y);
        let read = kb.mul(y, row);
        let read = kb.add(read, lead);
        let px = kb.mul(walk.pixel, two);
        let px = kb.umin(px, last_x);
        let read = kb.add(read, px);
        let read = kb.mul(read, channels);
        let real = inside(&mut kb, to, walk.y, walk.pixel);
        kb.for_range(walk.first, walk.end, one, |kb, i| {
            let channel = kb.sub(i, walk.base);
            let from = kb.add(read, channel);
            let v = kb.load(x, from);
            let v = kb.fselect(real, v, zero);
            let to = kb.add(write, i);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// Latent tokens unpacked into the image a decoder starts from: a token is a 2 x 2 patch of pixels of
/// `channels` numbers (a channel's four pixels one after the other: top left, top right, bottom left, bottom
/// right), and each of a token's numbers is first scaled and shifted (the latents' statistics, undone).
/// Buffers: the tokens, `rows` x `cols` of them, `4 * channels` numbers each; the scales then the shifts, floats,
/// `4 * channels` each; the image (`image()`).
#[derive(Clone, Copy, Debug)]
pub struct Unpatched {
    pub rows: u32,
    pub cols: u32,
    pub channels: u32,
    pub tokens: Elem,
    pub elem: Elem,
}

impl Unpatched {
    pub fn image(&self) -> Image {
        Image::new(2 * self.rows, 2 * self.cols)
    }
    pub fn groups(&self) -> [u32; 3] {
        let to = self.image();
        walk_groups(to.row * self.channels, to.height + 2)
    }

    pub fn kernel(&self) -> Kernel {
        let (n, to) = (*self, self.image());
        let mut kb = Kb::new(THREADS);
        let tokens = kb.storage(n.tokens, true);
        let affine = kb.storage(Elem::F32, true);
        let out = kb.storage(n.elem, false);
        let walk = walk(&mut kb, to.row * n.channels, n.channels);
        let (one, two, four, channels, zero) = (kb.cu(1), kb.cu(2), kb.cu(4), kb.cu(n.channels), kb.cf(0.0));
        let (to_row, to_lead, cols, wide) = (kb.cu(to.row), kb.cu(to.lead()), kb.cu(n.cols), kb.cu(4 * n.channels));
        let (last_y, last_x) = (kb.cu(to.height - 1), kb.cu(to.width - 1));
        let write = kb.mul(walk.y, to_row);
        let write = kb.add(write, to_lead);
        let write = kb.mul(write, channels);
        // The picture's row, kept inside it for the border's rows; its token's row and which half of the patch.
        let y = kb.sub(walk.y, one);
        let y = kb.umin(y, last_y);
        let token_row = kb.udiv(y, two);
        let even = kb.mul(token_row, two);
        let half = kb.sub(y, even);
        let half = kb.mul(half, two);
        let row_first = kb.mul(token_row, cols);
        // The picture's pixel likewise; its token, and which side of the patch.
        let x = kb.sub(walk.pixel, one);
        let x = kb.umin(x, last_x);
        let token_col = kb.udiv(x, two);
        let even = kb.mul(token_col, two);
        let side = kb.sub(x, even);
        let place = kb.add(half, side);
        let token = kb.add(row_first, token_col);
        let token_first = kb.mul(token, wide);
        let real = inside(&mut kb, to, walk.y, walk.pixel);
        kb.for_range(walk.first, walk.end, one, |kb, i| {
            let channel = kb.sub(i, walk.base);
            // The token's number: the channel's four, the patch's place among them.
            let number = kb.mul(channel, four);
            let number = kb.add(number, place);
            let from = kb.add(token_first, number);
            let shift_at = kb.add(number, wide);
            let (v, scale, shift) = (kb.load(tokens, from), kb.load(affine, number), kb.load(affine, shift_at));
            let v = kb.fmul(v, scale);
            let v = kb.fadd(v, shift);
            let v = kb.fselect(real, v, zero);
            let to = kb.add(write, i);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// What closes an attention over an image: the picture's pixels, flat (row after row, no border), added to the
/// image they came from, in place. The border is written as zeros.
/// Buffers: the flat pixels; the image, read and written.
#[derive(Clone, Copy, Debug)]
pub struct Spread {
    pub image: Image,
    pub channels: u32,
    pub elem: Elem,
}

impl Spread {
    pub fn groups(&self) -> [u32; 3] {
        walk_groups(self.image.row * self.channels, self.image.height + 2)
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let flat = kb.storage(n.elem, true);
        let image = kb.storage(n.elem, false);
        let walk = walk(&mut kb, n.image.row * n.channels, n.channels);
        let (one, channels, zero) = (kb.cu(1), kb.cu(n.channels), kb.cf(0.0));
        let (row, lead, width) = (kb.cu(n.image.row), kb.cu(n.image.lead()), kb.cu(n.image.width));
        let (last_y, last_x) = (kb.cu(n.image.height - 1), kb.cu(n.image.width - 1));
        let at = kb.mul(walk.y, row);
        let at = kb.add(at, lead);
        let at = kb.mul(at, channels);
        let y = kb.sub(walk.y, one);
        let y = kb.umin(y, last_y);
        let read = kb.mul(y, width);
        let x = kb.sub(walk.pixel, one);
        let x = kb.umin(x, last_x);
        let read = kb.add(read, x);
        let read = kb.mul(read, channels);
        let real = inside(&mut kb, n.image, walk.y, walk.pixel);
        kb.for_range(walk.first, walk.end, one, |kb, i| {
            let channel = kb.sub(i, walk.base);
            let from = kb.add(read, channel);
            let to = kb.add(at, i);
            let (a, b) = (kb.load(image, to), kb.load(flat, from));
            let v = kb.fadd(a, b);
            let v = kb.fselect(real, v, zero);
            kb.store(image, to, v);
        });
        kb.finish()
    }
}

/// Which number of a Snake activation's parameters a number takes: its channel's, or its pixel's column's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Along {
    /// Rows of `channels` numbers (no image): parameters a channel.
    Channels(u32),
    /// An image, with its border: parameters a column of pixels (a spectrum's frequency bin).
    Columns(Image),
}

/// The Snake activation, `x + sin(alpha x)^2 * inverse_beta`, with `alpha` and `inverse_beta` learnt for each
/// channel or each column of an image (ACE Music's decoder; the file holds them as they are used, `exp` and the
/// inverse taken). An image's border is written as zeros.
/// Buffers: the numbers; the parameters, floats, the alphas then the inverse betas; the result.
#[derive(Clone, Copy, Debug)]
pub struct Snake {
    pub along: Along,
    pub channels: u32,
    pub elem: Elem,
}

impl Snake {
    /// Numbers a row walked, and rows: an image's rows of pixels with their border, or the rows of numbers.
    fn shape(&self) -> (u32, u32) {
        match self.along {
            Along::Channels(rows) => (self.channels, rows),
            Along::Columns(image) => (image.row * self.channels, image.height + 2),
        }
    }
    pub fn groups(&self) -> [u32; 3] {
        let (per_row, rows) = self.shape();
        walk_groups(per_row, rows)
    }
    /// The parameters' numbers, alphas and inverse betas.
    pub fn parameters(&self) -> u32 {
        match self.along {
            Along::Channels(_) => self.channels,
            Along::Columns(image) => image.width,
        }
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let (per_row, _) = n.shape();
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let params = kb.storage(Elem::F32, true);
        let out = kb.storage(n.elem, false);
        let walk = walk(&mut kb, per_row, n.channels);
        let (one, zero, inverse) = (kb.cu(1), kb.cf(0.0), kb.cu(n.parameters()));
        // Where the row starts, whether the run's pixel is the picture's, and the column's parameters.
        let (start, column) = match n.along {
            Along::Channels(_) => {
                let channels = kb.cu(n.channels);
                (kb.mul(walk.y, channels), None)
            }
            Along::Columns(image) => {
                let (row, lead, channels) = (kb.cu(image.row), kb.cu(image.lead()), kb.cu(n.channels));
                let at = kb.mul(walk.y, row);
                let at = kb.add(at, lead);
                let at = kb.mul(at, channels);
                let last = kb.cu(image.width - 1);
                let column = kb.sub(walk.pixel, one);
                let column = kb.umin(column, last);
                let real = inside(&mut kb, image, walk.y, walk.pixel);
                (at, Some((column, real)))
            }
        };
        let per_column = column.map(|(c, _)| {
            let ib_at = kb.add(c, inverse);
            (kb.load(params, c), kb.load(params, ib_at))
        });
        kb.for_range(walk.first, walk.end, one, |kb, i| {
            let at = kb.add(start, i);
            let v = kb.load(x, at);
            let (alpha, inverse_beta) = match per_column {
                Some(both) => both,
                None => {
                    let ib_at = kb.add(i, inverse);
                    (kb.load(params, i), kb.load(params, ib_at))
                }
            };
            let s = kb.fmul(v, alpha);
            let s = kb.sin(s);
            let s = kb.fmul(s, s);
            let s = kb.fmul(s, inverse_beta);
            let mut y = kb.fadd(v, s);
            if let Some((_, real)) = column {
                y = kb.fselect(real, y, zero);
            }
            kb.store(out, at, y);
        });
        kb.finish()
    }
}

/// A transposed convolution's results put in place, with the shortcut added: a transposed convolution of stride
/// (`stride[0]` down, `stride[1]` across) is computed as one convolution for each place of an output pixel in its
/// stride's block (a phase), over the input's grid; output pixel (y, x) is phase (y % s0, x % s1)'s result at
/// input pixel (y / s0, x / s1), plus the shortcut there (the nearest pixel of the input's resolution). The
/// border is written as zeros.
/// Buffers: the phases, `stride[0] * stride[1]` images of `image` one after the other (each `image.bytes()`); the
/// shortcut, an image of `image`; the result, an image of `stride` times `image`'s sides (`to()`).
#[derive(Clone, Copy, Debug)]
pub struct Interleaved {
    pub image: Image,
    pub stride: [u32; 2],
    pub channels: u32,
    pub elem: Elem,
}

impl Interleaved {
    pub fn to(&self) -> Image {
        Image::new(self.stride[0] * self.image.height, self.stride[1] * self.image.width)
    }
    pub fn groups(&self) -> [u32; 3] {
        let to = self.to();
        walk_groups(to.row * self.channels, to.height + 2)
    }

    pub fn kernel(&self) -> Kernel {
        let (n, to) = (*self, self.to());
        let mut kb = Kb::new(THREADS);
        let phases = kb.storage(n.elem, true);
        let shortcut = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let walk = walk(&mut kb, to.row * n.channels, n.channels);
        let (one, channels, zero) = (kb.cu(1), kb.cu(n.channels), kb.cf(0.0));
        let (to_row, to_lead) = (kb.cu(to.row), kb.cu(to.lead()));
        let write = kb.mul(walk.y, to_row);
        let write = kb.add(write, to_lead);
        let write = kb.mul(write, channels);
        // The output pixel in the picture (kept inside it for the border, whose result is 0), its input pixel and
        // its phase.
        let (s0, s1) = (kb.cu(n.stride[0]), kb.cu(n.stride[1]));
        let (last_y, last_x) = (kb.cu(to.height - 1), kb.cu(to.width - 1));
        let y = kb.sub(walk.y, one);
        let y = kb.umin(y, last_y);
        let x = kb.sub(walk.pixel, one);
        let x = kb.umin(x, last_x);
        let (iy, ix) = (kb.udiv(y, s0), kb.udiv(x, s1));
        let (by, bx) = (kb.mul(iy, s0), kb.mul(ix, s1));
        let (py, px) = (kb.sub(y, by), kb.sub(x, bx));
        let phase = kb.mul(py, s1);
        let phase = kb.add(phase, px);
        let (row, lead) = (kb.cu(n.image.row), kb.cu(n.image.lead()));
        let src = kb.add(iy, one);
        let src = kb.mul(src, row);
        let src = kb.add(src, lead);
        let src = kb.add(src, ix);
        let src = kb.add(src, one);
        let src = kb.mul(src, channels);
        let per_phase = kb.cu((n.image.pixels() + 2 * n.image.lead()) * n.channels);
        let from = kb.mul(phase, per_phase);
        let from = kb.add(from, src);
        let real = inside(&mut kb, to, walk.y, walk.pixel);
        kb.for_range(walk.first, walk.end, one, |kb, i| {
            let channel = kb.sub(i, walk.base);
            let (p, s) = (kb.add(from, channel), kb.add(src, channel));
            let (a, b) = (kb.load(phases, p), kb.load(shortcut, s));
            let v = kb.fadd(a, b);
            let v = kb.fselect(real, v, zero);
            let to = kb.add(write, i);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// A convolution of `side` x `side` pixels to `outs` numbers, from its taps computed by a product (a 1 x 1
/// convolution to `side * side * outs` numbers a pixel, `held` with the padding): output pixel (y, x)'s number
/// `c` is the bias plus, for each tap (ty, tx) of the window, the tap's number `c` of pixel (y + ty - side / 2,
/// x + tx - side / 2), the pixels outside the picture adding nothing. Written as floats, flat (row after row, no
/// border): `outs` numbers a pixel.
/// Buffers: the taps, an image with `held` numbers a pixel (tap (ty, tx)'s at `(ty * side + tx) * outs`); the
/// bias, `outs` floats; the result.
#[derive(Clone, Copy, Debug)]
pub struct Gathered {
    pub image: Image,
    pub side: u32,
    pub outs: u32,
    pub held: u32,
    pub elem: Elem,
}

/// Pixels of a row a workgroup of `Gathered` computes.
const GATHERED: u32 = 64;

impl Gathered {
    pub fn groups(&self) -> [u32; 3] {
        [self.image.width.div_ceil(GATHERED), self.image.height, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.side % 2 == 1 && n.side * n.side * n.outs <= n.held, "an odd window, its taps held by a pixel");
        let mut kb = Kb::new(GATHERED);
        let taps = kb.storage(n.elem, true);
        let bias = kb.storage(Elem::F32, true);
        let out = kb.storage(Elem::F32, false);
        let (wx, y, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (per, width) = (kb.cu(GATHERED), kb.cu(n.image.width));
        let x = kb.mul(wx, per);
        let x = kb.add(x, me);
        let here = kb.ult(x, width);
        let (half, row, lead, held) = (n.side / 2, kb.cu(n.image.row), kb.cu(n.image.lead()), kb.cu(n.held));
        let (h, w) = (kb.cu(n.image.height), kb.cu(n.image.width));
        kb.if_(here, |kb| {
            let mut sums: Vec<Word> = (0..n.outs)
                .map(|c| {
                    let c = kb.cu(c);
                    kb.load(bias, c)
                })
                .collect();
            for ty in 0..n.side {
                for tx in 0..n.side {
                    // The pixel read: (y + ty - half, x + tx - half), outside the picture when it wraps below 0
                    // (unsigned) or passes the last.
                    let (dy, dx, back) = (kb.cu(ty), kb.cu(tx), kb.cu(half));
                    let sy = kb.add(y, dy);
                    let sy = kb.sub(sy, back);
                    let sx = kb.add(x, dx);
                    let sx = kb.sub(sx, back);
                    let (in_y, in_x) = (kb.ult(sy, h), kb.ult(sx, w));
                    let real = kb.and(in_y, in_x);
                    // (Kept inside the buffer for the reads outside, whose numbers are not used.)
                    let one = kb.cu(1);
                    let (cy, cx) = (kb.add(sy, one), kb.add(sx, one));
                    let (top, left) = (kb.cu(n.image.height + 1), kb.cu(n.image.width + 1));
                    let (cy, cx) = (kb.umin(cy, top), kb.umin(cx, left));
                    let at = kb.mul(cy, row);
                    let at = kb.add(at, lead);
                    let at = kb.add(at, cx);
                    let at = kb.mul(at, held);
                    let zero = kb.cf(0.0);
                    for c in 0..n.outs {
                        let number = kb.cu((ty * n.side + tx) * n.outs + c);
                        let from = kb.add(at, number);
                        let v = kb.load(taps, from);
                        let v = kb.fselect(real, v, zero);
                        sums[c as usize] = kb.fadd(sums[c as usize], v);
                    }
                }
            }
            let outs = kb.cu(n.outs);
            let at = kb.mul(y, w);
            let at = kb.add(at, x);
            let at = kb.mul(at, outs);
            for (c, v) in sums.into_iter().enumerate() {
                let c = kb.cu(c as u32);
                let to = kb.add(at, c);
                kb.store(out, to, v);
            }
        });
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_s_border_and_its_buffer() {
        let image = Image::new(128, 128);
        assert_eq!((image.row, image.pixels(), image.lead(), image.at(0, 0)), (130, 130 * 130, 131, 131 + 131));
        assert_eq!(image.bytes(512, Elem::Bf16), (130 * 130 + 262) * 1024);
        assert_eq!(image.doubled(), Image::new(256, 256));
    }

    #[test]
    fn the_image_kernels_assemble() {
        let (image, elem) = (Image::new(128, 128), Elem::Bf16);
        let sums = GroupSums { image, channels: 512, sets: 32, elem };
        assert_eq!((sums.kernel().buffers, sums.groups(), sums.bytes()), (2, [67, 1, 1], 67 * 256));
        let stats = GroupStats { chunks: 67, channels: 512, sets: 32, count: 128.0 * 128.0 * 16.0, eps: 1e-6 };
        assert_eq!((stats.kernel().buffers, stats.groups()), (3, [32, 1, 1]));
        let norm = GroupNorm { image, channels: 512, elem, swish: true, flat: false };
        assert_eq!((norm.kernel().buffers, norm.groups()), (3, [260, 130, 1]));
        let flat = GroupNorm { swish: false, flat: true, ..norm };
        assert_eq!((flat.kernel().buffers, flat.groups()), (3, [256, 128, 1]));
        let doubled = Doubled { image, channels: 512, elem };
        assert_eq!((doubled.kernel().buffers, doubled.groups()), (2, [516, 258, 1]));
        let unpatched = Unpatched { rows: 64, cols: 64, channels: 32, tokens: Elem::F32, elem };
        assert_eq!((unpatched.image(), unpatched.kernel().buffers, unpatched.groups()), (image, 3, [17, 130, 1]));
        let halved = Halved { image, channels: 128, elem };
        assert_eq!((halved.kernel().buffers, halved.groups()), (2, [33, 66, 1]));
        let spread = Spread { image, channels: 512, elem };
        assert_eq!((spread.kernel().buffers, spread.groups()), (2, [260, 130, 1]));
    }
}
