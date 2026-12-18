//! Lines: a sound's samples one after the other, each its channels, and the kernels of a vocoder between its
//! convolutions (LTX-2's, a BigVGAN v2): its anti-aliased Snake activation, the mean of three residual blocks, and
//! a spectrogram (a `Video` of time rows, `video`) laid out as the line the vocoder reads.
//!
//! A `Line` has `pad` rows of zeros before its samples and after: a 1-D convolution of any dilation up to that
//! reach is a product whose taps are rows at fixed distances (`gemm::Conv::line`), with no test at the ends.
//! The kernels that make a convolution's input write those zeros with the samples.

use crate::video::Video;
use crate::{Elem, Kb, Kernel};

/// Threads of a workgroup.
const THREADS: u32 = 256;
/// Workgroups along x at most: a long line's are spread over y too.
const ACROSS: u32 = 32768;

/// An id of the kernel being built.
type Word = u32;

/// `len` samples between `pad` rows of zeros before and after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line {
    pub len: u32,
    pub pad: u32,
}

impl Line {
    /// Rows of a buffer of the line, its zeros included.
    pub fn rows(&self) -> u32 {
        self.len + 2 * self.pad
    }
    /// Bytes of a buffer of the line with `channels` numbers of `elem` a row.
    pub fn bytes(&self, channels: u32, elem: Elem) -> u64 {
        self.rows() as u64 * channels as u64 * elem.bytes() as u64
    }
    /// Bytes from a buffer's start to row `row` (the first sample is row `pad`).
    pub fn row_bytes(&self, row: u32, channels: u32, elem: Elem) -> u64 {
        row as u64 * channels as u64 * elem.bytes() as u64
    }
}

/// Stores `v` at `at`: as it is, or (`split`) as two halves, the high one at `at` and the low one (`v - high`)
/// `plane` numbers on.
fn store_split(kb: &mut Kb, out: crate::Buf, at: Word, v: Word, split: bool, plane: u32) {
    if split {
        let high = kb.nearest(Elem::F16, v);
        let low = kb.fsub(v, high);
        kb.store(out, at, high);
        let plane = kb.cu(plane);
        let lo_at = kb.add(at, plane);
        kb.store(out, lo_at, low);
    } else {
        kb.store(out, at, v);
    }
}

/// Workgroups for `numbers` numbers, a thread each.
fn groups_for(numbers: u32) -> [u32; 3] {
    let groups = numbers.div_ceil(THREADS);
    [groups.min(ACROSS), groups.div_ceil(ACROSS), 1]
}

/// The thread's number, and whether it is one of `numbers`.
fn number(kb: &mut Kb, numbers: u32) -> (Word, Word) {
    let (wx, wy, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
    let across = kb.cu(ACROSS);
    let group = kb.mul(wy, across);
    let group = kb.add(group, wx);
    let threads = kb.cu(THREADS);
    let first = kb.mul(group, threads);
    let n = kb.add(first, me);
    let all = kb.cu(numbers);
    (n, kb.ult(n, all))
}

/// A number's row and channel, the sample of the row (`row - pad`) and whether the row is a sample.
fn row_of(kb: &mut Kb, line: Line, channels: u32, n: Word) -> (Word, Word, Word) {
    let cc = kb.cu(channels);
    let row = kb.udiv(n, cc);
    let before = kb.mul(row, cc);
    let channel = kb.sub(n, before);
    let pad = kb.cu(line.pad);
    // (Unsigned: a row of the first zeros less `pad` is past the samples.)
    let sample = kb.sub(row, pad);
    let len = kb.cu(line.len);
    let real = kb.ult(sample, len);
    (sample, real, channel)
}

/// `max(a, b)` of unsigned numbers: `a + b - min(a, b)`.
fn umax(kb: &mut Kb, a: Word, b: Word) -> Word {
    let low = kb.umin(a, b);
    let both = kb.add(a, b);
    kb.sub(both, low)
}

/// `index - by` held to `0..len`, for `index` counted `by` places ahead (an index before the start is the first).
fn held(kb: &mut Kb, index: Word, by: u32, len: u32) -> Word {
    let by_w = kb.cu(by);
    let at_least = umax(kb, index, by_w);
    let i = kb.sub(at_least, by_w);
    let last = kb.cu(len - 1);
    kb.umin(i, last)
}

/// A vocoder's anti-aliased activation (BigVGAN v2's `Activation1d` of `SnakeBeta`): the line upsampled twice by
/// a 12-tap filter (its ends repeating its first and last sample), each number `u + sin(alpha u)^2 / beta`, then
/// filtered by another 12 taps and taken every second sample, ends repeated again; the result's padding zeros.
/// Buffers: the line (`input`); the parameters (floats: `channels` alphas, `channels` inverse betas, the 12 taps
/// of the upsampling and the 12 of the downsampling); the result (`output`), the same line. Floats inside. With
/// `split` the result is two lines of halves, the high halves' then the low ones' (`gemm::Conv::split_line`).
#[derive(Clone, Copy, Debug)]
pub struct Activation {
    pub line: Line,
    pub channels: u32,
    pub input: Elem,
    pub output: Elem,
    pub split: bool,
}

impl Activation {
    /// Taps of each filter.
    pub const TAPS: u32 = 12;

    pub fn groups(&self) -> [u32; 3] {
        groups_for(self.line.rows() * self.channels)
    }

    /// Floats of the parameters.
    pub fn parameters(&self) -> u32 {
        2 * self.channels + 2 * Self::TAPS
    }

    pub fn kernel(&self) -> Kernel {
        let a = *self;
        let (line, c, len) = (a.line, a.channels, a.line.len);
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(a.input, true);
        let params = kb.storage(Elem::F32, true);
        let out = kb.storage(a.output, false);
        let (n, any) = number(&mut kb, line.rows() * c);
        kb.if_(any, |kb| {
            let (sample, real, channel) = row_of(kb, line, c, n);
            let f32t = kb.ty(Elem::F32);
            let result = kb.var(f32t);
            let zero = kb.cf(0.0);
            kb.set(result, zero);
            kb.if_(real, |kb| {
                let cc = kb.cu(c);
                let alpha = kb.load(params, channel);
                let inv_at = kb.add(channel, cc);
                let inv_beta = kb.load(params, inv_at);
                let (pad, two) = (kb.cu(line.pad), kb.cu(2));
                let twice = kb.mul(sample, two);
                let mut acc = kb.cf(0.0);
                for t in 0..Self::TAPS {
                    // Sample m = 2n + t - 5 of the upsampled line, held to it (the downsampling's padding repeats
                    // its ends): `held` of 2n + t counted 5 ahead.
                    let tw = kb.cu(t);
                    let m5 = kb.add(twice, tw);
                    let m = held(kb, m5, 5, 2 * len);
                    // The upsampled sample: 2 sum over i of xp[i] f[m + 15 - 2i], i from (m + 5) / 2, six of them;
                    // the tap is 11 - 2q, less one for an odd m. xp[i] is the line's sample i - 5, held to it.
                    let five = kb.cu(5);
                    let m_5 = kb.add(m, five);
                    let i0 = kb.udiv(m_5, two);
                    let half = kb.udiv(m, two);
                    let evens = kb.mul(half, two);
                    let odd = kb.sub(m, evens);
                    let mut u = kb.cf(0.0);
                    for q in 0..6u32 {
                        let qw = kb.cu(q);
                        let i = kb.add(i0, qw);
                        let xi = held(kb, i, 5, len);
                        let row = kb.add(xi, pad);
                        let at = kb.mul(row, cc);
                        let at = kb.add(at, channel);
                        let xv = kb.load(x, at);
                        let tap = kb.cu(2 * c + 11 - 2 * q);
                        let tap = kb.sub(tap, odd);
                        let fv = kb.load(params, tap);
                        let p = kb.fmul(xv, fv);
                        u = kb.fadd(u, p);
                    }
                    let two_f = kb.cf(2.0);
                    let u = kb.fmul(u, two_f);
                    let au = kb.fmul(u, alpha);
                    let s = kb.sin(au);
                    let s2 = kb.fmul(s, s);
                    let s2 = kb.fmul(inv_beta, s2);
                    let snake = kb.fadd(u, s2);
                    let g_at = kb.cu(2 * c + Self::TAPS + t);
                    let g = kb.load(params, g_at);
                    let p = kb.fmul(snake, g);
                    acc = kb.fadd(acc, p);
                }
                kb.set(result, acc);
            });
            let v = kb.get(result);
            store_split(kb, out, n, v, a.split, line.rows() * c);
        });
        kb.finish()
    }
}

/// The mean of `count` lines (1: the line itself; 3: `(a + b + c) / 3`), the result's padding zeros, as `output`
/// or (`split`) two lines of halves. Buffers: the lines, the result.
#[derive(Clone, Copy, Debug)]
pub struct Mean {
    pub line: Line,
    pub channels: u32,
    pub count: u32,
    pub input: Elem,
    pub output: Elem,
    pub split: bool,
}

impl Mean {
    pub fn groups(&self) -> [u32; 3] {
        groups_for(self.line.rows() * self.channels)
    }

    pub fn kernel(&self) -> Kernel {
        let k = *self;
        let mut kb = Kb::new(THREADS);
        assert!(k.count == 1 || k.count == 3, "the mean of one line or three");
        let ins: Vec<_> = (0..k.count).map(|_| kb.storage(k.input, true)).collect();
        let out = kb.storage(k.output, false);
        let (n, any) = number(&mut kb, k.line.rows() * k.channels);
        kb.if_(any, |kb| {
            let (_, real, _) = row_of(kb, k.line, k.channels, n);
            let mut v = kb.load(ins[0], n);
            if k.count == 3 {
                let (b, c) = (kb.load(ins[1], n), kb.load(ins[2], n));
                let ab = kb.fadd(v, b);
                let abc = kb.fadd(ab, c);
                let three = kb.cf(3.0);
                v = kb.fdiv(abc, three);
            }
            let zero = kb.cf(0.0);
            let v = kb.fselect(real, v, zero);
            store_split(kb, out, n, v, k.split, k.line.rows() * k.channels);
        });
        kb.finish()
    }
}

/// A spectrogram (`video`: its time rows the frames, each a picture one row of `bins` high; `sides` of its
/// `channels` used) into a line of its rows, each row `sides x bins` numbers (side after side), its padding zeros:
/// a stereo mel spectrogram as a vocoder reads it. Buffers: the spectrogram, the line.
#[derive(Clone, Copy, Debug)]
pub struct SpectrumOut {
    pub video: Video,
    pub channels: u32,
    pub sides: u32,
    pub pad: u32,
    pub input: Elem,
    pub output: Elem,
}

impl SpectrumOut {
    pub fn line(&self) -> Line {
        Line { len: self.video.frames, pad: self.pad }
    }

    pub fn groups(&self) -> [u32; 3] {
        groups_for(self.line().rows() * self.width())
    }

    fn width(&self) -> u32 {
        self.sides * self.video.image.width
    }

    pub fn kernel(&self) -> Kernel {
        let k = *self;
        let (image, bins) = (k.video.image, k.video.image.width);
        let mut kb = Kb::new(THREADS);
        let spectrum = kb.storage(k.input, true);
        let out = kb.storage(k.output, false);
        let (n, any) = number(&mut kb, k.line().rows() * k.width());
        kb.if_(any, |kb| {
            let (frame, real, place) = row_of(kb, k.line(), k.width(), n);
            let b = kb.cu(bins);
            let side = kb.udiv(place, b);
            let before = kb.mul(side, b);
            let bin = kb.sub(place, before);
            // Frame f's pixel (0, bin): `Video::at(f, 0, bin)`, side `side` of its channels. (A row of the
            // padding reads frame 0, and keeps zero.)
            let zero_u = kb.cu(0);
            let frame = kb.uselect(real, frame, zero_u);
            let (one, per_slot) = (kb.cu(1), kb.cu(image.pixels()));
            let slot = kb.add(frame, one);
            let at = kb.mul(slot, per_slot);
            let first = kb.cu(image.at(0, 0));
            let at = kb.add(at, first);
            let at = kb.add(at, bin);
            let cc = kb.cu(k.channels);
            let at = kb.mul(at, cc);
            let at = kb.add(at, side);
            let v = kb.load(spectrum, at);
            let zero = kb.cf(0.0);
            let v = kb.fselect(real, v, zero);
            kb.store(out, n, v);
        });
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_kernels_assemble() {
        let line = Line { len: 1005, pad: 32 };
        assert_eq!((line.rows(), line.bytes(768, Elem::F32), line.row_bytes(32, 768, Elem::F16)), (1069, 1069 * 768 * 4, 32 * 768 * 2));
        let act = Activation { line, channels: 768, input: Elem::F32, output: Elem::F16, split: true };
        assert_eq!((act.kernel().buffers, act.parameters(), act.groups()), (3, 2 * 768 + 24, [(1069 * 768u32).div_ceil(256), 1, 1]));
        let mean = Mean { line, channels: 768, count: 3, input: Elem::F32, output: Elem::F16, split: true };
        assert_eq!((mean.kernel().buffers, Mean { count: 1, ..mean }.kernel().buffers), (4, 2));
        let long = Line { len: 480_000, pad: 32 };
        assert_eq!(Activation { line: long, ..act }.groups(), [32768, 44, 1]);
        let out = SpectrumOut { video: Video::new(201, 1, 64), channels: 16, sides: 2, pad: 32, input: Elem::Bf16, output: Elem::F16 };
        assert_eq!((out.kernel().buffers, out.line()), (2, Line { len: 201, pad: 32 }));
    }
}
