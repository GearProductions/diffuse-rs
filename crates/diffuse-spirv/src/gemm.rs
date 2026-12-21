//! The product of a batch of rows by a layer's weights, on the matrix units: `C[m][n] = sum over k of A[m][k] * W[n][k]`.
//!
//! `W` is read as the weight files hold it (a row an output, as PyTorch's `Linear`), so nothing is transposed at
//! load. A group of threads holds `tm` x `tn` tiles of results and walks the inner numbers a tile's depth at a time:
//! `tm` + `tn` loads feed `tm` x `tn` products, so larger blocks read less memory per product, until the tiles no
//! longer fit the threads' registers.
//!
//! Two ways to hold the tiles:
//! - by subgroup (32 threads, tiles of 16 x 16): what every GPU with matrix units offers;
//! - by workgroup (up to 256 threads, tiles of chosen sides): NVIDIA's second extension, where the driver cuts the
//!   tile into the units' own and stages the loads through the workgroup's shared memory.
//!
//! `W` may be 8-bit (`Elem::I8`, `pack_int8`): a signed byte a number and a float scale a row (`scales`). Its tiles
//! are read as bytes and widened to `A`'s type in the matrix units (exactly), and each output's sums multiplied by
//! its row's scale before anything else is done with them: half the memory of bf16 weights. On a Quadro RTX 6000
//! the widening costs the product 40 % of its speed (6144 x 4096 x 4096: 41 TFLOPS against 72), so a product of
//! many rows widens the codes to bf16 first (`Widen8`) and runs as bf16 with the same `scales`.

use crate::image::Image;
use crate::{CoopUse, Elem, Kb, Kernel, Layout, Scope};
use rspirv::spirv::{LoopControl, Word};
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether this process's card runs a product's walk over the inner numbers faster as a rolled loop when the walk is
/// not whole eights of blocks. The driver unrolls the loop (its bounds are constants); on a Quadro RTX 6000 the
/// unrolled loop runs 2.5 to 3 times slower when the blocks are not a multiple of 8 (3840 inner numbers, 60
/// blocks of 64: 24 TFLOPS; 4096: 68) and the rolled one does not (69), while on whole eights the unrolled loop is
/// the faster (10240 inner numbers: 74 TFLOPS, rolled 59). Measured when the device is opened, which sets it
/// before any plan is made; off, the kernels are as they were.
static ROLLED: AtomicBool = AtomicBool::new(false);

/// Sets whether a walk that is not whole eights of blocks stays rolled (`Gpu::open` does, from its measurement).
pub fn set_rolled(rolled: bool) {
    ROLLED.store(rolled, Ordering::Relaxed);
}

/// Whether a walk that is not whole eights of blocks stays rolled on this process's card.
pub fn rolled() -> bool {
    ROLLED.load(Ordering::Relaxed)
}

/// How the threads hold the tiles of a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    /// Who holds a tile.
    pub scope: Scope,
    /// Threads of a workgroup: the subgroup's size, or what the driver asks for a workgroup's matrices.
    pub threads: u32,
    /// A tile of results: rows by outputs.
    pub rows: u32,
    pub cols: u32,
    /// Inner numbers multiplied in one go.
    pub depth: u32,
    /// Tiles a group holds along the rows and along the outputs.
    pub tm: u32,
    pub tn: u32,
}

impl Tiling {
    /// `tm` x `tn` tiles of 16 x 16 held by a subgroup, `depth` deep (16 for halves, 32 for 8-bit numbers).
    pub fn subgroup(tm: u32, tn: u32, depth: u32) -> Tiling {
        Tiling { scope: Scope::Subgroup, threads: 32, rows: 16, cols: 16, depth, tm, tn }
    }
    /// One tile of chosen sides held by a workgroup of `threads`.
    pub fn workgroup(threads: u32, rows: u32, cols: u32, depth: u32) -> Tiling {
        Tiling { scope: Scope::Workgroup, threads, rows, cols, depth, tm: 1, tn: 1 }
    }
}

/// A product's sizes and number types, and what is done with its sums before they are written.
#[derive(Clone, Copy, Debug)]
pub struct Gemm {
    /// Rows of `A` and of `C` (tokens).
    pub m: u32,
    /// Outputs: rows of `W`, columns of `C`.
    pub n: u32,
    /// Inner size: columns of `A` and of `W`. A multiple of the tiling's depth.
    pub k: u32,
    pub a: Elem,
    pub w: Elem,
    /// The type the sums are kept in.
    pub acc: Elem,
    /// The type `C` is written in.
    pub out: Elem,
    pub tiling: Tiling,
    /// Blocks of outputs computed together down all the rows before the next ones are touched; 0 for the whole
    /// width. Every block of results reads its rows of `A` and its rows of `W` whole, and what is not in the GPU's
    /// cache comes from memory, once a block: a panel's weights are few enough to stay cached while the rows go
    /// by. `Gemm::cached` chooses.
    pub panel: u32,
    /// The row of `W` that is the first output: a layer's outputs can be computed a part at a time.
    pub w_at: u32,
    /// `C`'s rows are this long (0: `n`) and the results start at `out_at` in each: written where they are next
    /// read, beside what another kernel writes.
    pub out_stride: u32,
    pub out_at: u32,
    /// Not 0: a gated pair. Output `n` is `silu(first) * second`, the first from row `w_at + n` of `W` and the
    /// second from `pair` rows further, both sums in floats: the MLP's activation without its input ever written.
    pub pair: u32,
    /// The end of a block: the sums added to a start read from a fourth buffer (`m` x `n`, of `C`'s type), as
    /// they are or gated. Rounded once.
    pub plus: Option<Plus>,
    /// With a gated end, one more buffer, the last: each row's level (an integer), its gates that many times this
    /// number of gates further (tokens at timesteps of their own: a reference's, a kept frame's).
    pub levels: Option<u32>,
    /// A bias: one more buffer, the last, holds a number an output (of `C`'s type), added to the sums.
    pub bias: bool,
    /// The product as a convolution: `A`, `C` and the start are images, a pixel a row.
    pub conv: Option<Conv>,
    /// GELU (with the error function) of the sums, in floats, before they are rounded: an MLP's activation without
    /// its input ever written. With a plain product only, or one with a bias (then of the sum and the bias, rounded
    /// to bf16 first as the layer's result is).
    pub gelu: bool,
    /// One more buffer, after the bias: a float a row of `W` that its sums are multiplied by, before anything else
    /// (an 8-bit weight's scales; with `w: Elem::I8` always).
    pub scales: bool,
    /// GELU by its tanh approximation: of the sums with `gelu`, and of a pair's first in place of silu (Gemma's
    /// MLP, `gelu_tanh(gate) * up`).
    pub tanh: bool,
    /// SiLU of the sum and the bias, rounded to bf16 first as the layer's result is (a timestep's MLP). With a
    /// bias only.
    pub silu: bool,
    /// A pair's activation in place of `silu(first) * second`: MOSS-Image's soft-capped gate, the first the hidden
    /// numbers and the second their gate, `25 tanh(first / 25) * 4 tanh(second / 4) sigmoid(second)` (`Kb::situ`).
    pub situ: bool,
    /// One more buffer, the last: a float a row of `A` its sums are multiplied by (8-bit float rows packed on the
    /// card, `PackF8`). In PTX only: such a product runs on NVIDIA's cards from Ada on.
    pub row_scales: bool,
    /// The PTX product's 8-bit numbers are integers (`diffuse_cuda::gemm::Product::int8`), packed by `PackF8` with
    /// `int8`: `a` and `w` say `F8E4M3`, for 8-bit codes, all the same. From Ampere on.
    pub int8: bool,
}

/// Rows of bf16 packed to 8-bit floats with a scale a row, for a product of 8-bit floats with `row_scales`
/// (`diffuse_cuda::pack`). Buffers: the rows, the codes (`rows` x `k` bytes), the scales (`rows` floats). In PTX only.
#[derive(Clone, Copy, Debug)]
pub struct PackF8 {
    pub rows: u32,
    pub k: u32,
    /// What a row's largest magnitude becomes (`diffuse_cuda::pack::Pack::target`).
    pub target: f32,
    /// 8-bit integers in place of 8-bit floats (`Gemm::int8`).
    pub int8: bool,
}

impl PackF8 {
    /// The largest 8-bit float, what a row's largest number becomes for a product with float sums.
    pub const FULL: f32 = diffuse_cuda::pack::Pack::FULL;
    /// The largest 8-bit integer a code takes.
    pub const INT: f32 = diffuse_cuda::pack::Pack::INT;

    pub fn kernel(&self) -> Kernel {
        let p = diffuse_cuda::pack::Pack { rows: self.rows, k: self.k, target: self.target, int8: self.int8 };
        let ptx = crate::Ptx { text: p.ptx(), entry: "pack".into(), groups: p.groups(), threads: p.threads(), shared: 0 };
        Kernel {
            words: Vec::new(),
            buffers: 3,
            needs: crate::Needs::default(),
            ptx: Some(ptx),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            matrix: None,
        }
    }

    /// (A device that runs it takes the PTX's blocks; these are for the plan's count.)
    pub fn groups(&self) -> [u32; 3] {
        [self.rows.min(MOST_GROUPS), self.rows.div_ceil(MOST_GROUPS), 1]
    }
}

/// An 8-bit weight's codes (`pack_int8`) widened to bf16: the weight a bf16 product of many rows multiplies by.
/// With one scale a row (`group` 0), each code is the integer it is (exactly) and the product applies the `scales`
/// to its sums; with a scale for each `group` numbers of a row (a multiple of 16), each code is multiplied by its
/// group's scale here and rounded to the nearest bf16, and the product needs no scales. Buffers: the codes, the
/// scales when `group` is not 0 (floats, a row's one after another), the bf16 numbers; `n` rows of `k` (a multiple
/// of 16), from their start. Each thread widens 16 codes.
#[derive(Clone, Copy, Debug)]
pub struct Widen8 {
    pub n: u32,
    pub k: u32,
    pub group: u32,
}

impl Widen8 {
    const THREADS: u32 = 256;

    pub fn groups(&self) -> [u32; 3] {
        [(self.n * self.k / 16).div_ceil(Self::THREADS), 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let u = *self;
        assert!(u.k.is_multiple_of(16), "rows of a multiple of 16 codes");
        assert!(u.group == 0 || (u.group.is_multiple_of(16) && u.k.is_multiple_of(u.group)), "groups of a multiple of 16 that divide a row");
        let mut kb = Kb::new(Self::THREADS);
        let codes = kb.storage_quads(true);
        let scales = (u.group != 0).then(|| kb.storage(Elem::F32, true));
        let out = kb.storage_quads(false);
        let (group, me) = (kb.workgroup_id(0), kb.local_index());
        let threads = kb.cu(Self::THREADS);
        let at = kb.mul(group, threads);
        let quad = kb.add(at, me);
        let all = kb.cu(u.n * u.k / 16);
        let inside = kb.ult(quad, all);
        kb.if_(inside, |kb| {
            let words = kb.load_quad(codes, quad);
            // A code as the float it is: (byte + 128) mod 256 is its value plus 128, a float's mantissa below 2^23.
            let (half, low, mantissa, offset, sixteen) = (kb.cu(128), kb.cu(0xFF), kb.cu(0x4B00_0000), kb.cf(8_388_736.0), kb.cu(16));
            // A thread's 16 codes are in one group: the group of its first.
            let scale = scales.map(|scales| {
                let per = kb.cu(u.group / 16);
                let at = kb.udiv(quad, per);
                kb.load(scales, at)
            });
            let mut values = Vec::with_capacity(16);
            for word in words {
                for j in 0..4u32 {
                    let by = kb.cu(8 * j);
                    let code = kb.ushr(word, by);
                    let code = kb.add(code, half);
                    let code = kb.band(code, low);
                    let code = kb.bor(code, mantissa);
                    let code = kb.as_float(code);
                    let mut v = kb.fsub(code, offset);
                    if let Some(scale) = scale {
                        let scaled = kb.fmul(v, scale);
                        v = kb.round_bf16(scaled);
                    }
                    // (A small integer's float, and a float rounded to bf16, has its bf16 in its top half.)
                    let v = kb.bits(v);
                    values.push(kb.ushr(v, sixteen));
                }
            }
            // Two bf16 numbers a word (the first in its low half): 16 codes are two quads, at twice the codes' quad.
            let two = kb.cu(2);
            let first = kb.mul(quad, two);
            for part in 0..2 {
                let words: [u32; 4] = std::array::from_fn(|i| {
                    let high = kb.ushl(values[part * 8 + 2 * i + 1], sixteen);
                    kb.bor(values[part * 8 + 2 * i], high)
                });
                let by = kb.cu(part as u32);
                let at = kb.add(first, by);
                kb.store_quad(out, at, words);
            }
        });
        kb.finish()
    }
}

/// Rows of bf16 packed on the card as `pack_int8` packs them: `n` rows of `k` numbers, a scale for each `group` (a
/// multiple of 16). Buffers: the rows, the codes, the scales (floats, a row's one after another). A thread packs a
/// group. The codes and the scales are the CPU's, bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pack8 {
    pub n: u32,
    pub k: u32,
    pub group: u32,
}

impl Pack8 {
    const THREADS: u32 = 256;

    pub fn groups(&self) -> [u32; 3] {
        let all = (self.n * (self.k / self.group)).div_ceil(Self::THREADS);
        // (Past what a dispatch takes along x, the rest along y.)
        let fold = all.div_ceil(MOST_GROUPS);
        [all.div_ceil(fold), fold, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let p = *self;
        assert!(p.group.is_multiple_of(16) && p.group > 0 && p.k.is_multiple_of(p.group), "groups of a multiple of 16 that divide a row");
        let mut kb = Kb::new(Self::THREADS);
        let rows = kb.storage_quads(true);
        let codes = kb.storage_quads(false);
        let scales = kb.storage(Elem::F32, false);
        let (x, y, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (threads, across) = (kb.cu(Self::THREADS), kb.cu(self.groups()[0]));
        let at = kb.mul(y, across);
        let at = kb.add(at, x);
        let at = kb.mul(at, threads);
        let mine = kb.add(at, me);
        let all = kb.cu(p.n * (p.k / p.group));
        let inside = kb.ult(mine, all);
        kb.if_(inside, |kb| {
            let (zero, one, two, sixteen) = (kb.cu(0), kb.cu(1), kb.cu(2), kb.cu(16));
            // The group's 16 numbers `i` (two quads of the rows), as floats: a bf16 is a float's top half.
            let (runs, high) = (kb.cu(p.group / 16), kb.cu(0xFFFF_0000));
            let first = kb.mul(mine, runs);
            let sixteen_of = |kb: &mut Kb, i: Word| -> Vec<Word> {
                let run = kb.add(first, i);
                let at = kb.mul(run, two);
                let after = kb.add(at, one);
                let words = [kb.load_quad(rows, at), kb.load_quad(rows, after)].concat();
                words
                    .into_iter()
                    .flat_map(|w| {
                        let (a, b) = (kb.ushl(w, sixteen), kb.band(w, high));
                        [kb.as_float(a), kb.as_float(b)]
                    })
                    .collect()
            };
            let f32t = kb.ty(Elem::F32);
            let largest = kb.var(f32t);
            let none = kb.cf(0.0);
            kb.set(largest, none);
            kb.for_range(zero, runs, one, |kb, i| {
                let mut m = kb.get(largest);
                for v in sixteen_of(kb, i) {
                    let v = kb.fabs(v);
                    m = kb.fmax(m, v);
                }
                kb.set(largest, m);
            });
            let most = kb.cf(127.0);
            let largest = kb.get(largest);
            let scale = kb.fdiv_nearest(largest, most);
            let (some, unit) = (kb.fgt(largest, none), kb.cf(1.0));
            let scale = kb.fselect(some, scale, unit);
            kb.store(scales, mine, scale);
            let (half, ones) = (kb.cf(0.5), kb.cf(8_388_608.0));
            let (byte, all) = (kb.cu(0xFF), kb.cu(256));
            kb.for_range(zero, runs, one, |kb, i| {
                let values = sixteen_of(kb, i);
                let words: [Word; 4] = std::array::from_fn(|w| {
                    let mut word = zero;
                    for j in 0..4 {
                        let v = values[4 * w + j];
                        // The magnitude to the nearest whole number (by a float whose last bit is 1, halves to even,
                        // then a half that went down brought up); then its sign.
                        let size = kb.fabs(v);
                        let q = kb.fdiv_nearest(size, scale);
                        let whole = kb.fadd(q, ones);
                        let whole = kb.bits(whole);
                        let code = kb.band(whole, byte);
                        let near = kb.u2f(code);
                        let rest = kb.fsub(q, near);
                        let more = kb.add(code, one);
                        let below = kb.fgt(half, rest);
                        let code = kb.uselect(below, code, more);
                        let minus = kb.sub(all, code);
                        let negative = kb.fgt(none, v);
                        let code = kb.uselect(negative, minus, code);
                        let code = kb.band(code, byte);
                        let by = kb.cu(8 * j as u32);
                        let code = kb.ushl(code, by);
                        word = kb.bor(word, code);
                    }
                    word
                });
                let run = kb.add(first, i);
                kb.store_quad(codes, run, words);
            });
        });
        kb.finish()
    }
}

/// An 8-bit weight for `Gemm` (`w: Elem::I8`) or `Widen8`: each `group` numbers of a row (`k`, the whole row, for
/// `Gemm`'s scale a row) over their largest magnitude times 127, rounded to the nearest code (ties away from zero),
/// and the group's scale (that magnitude over 127; a group of zeros 1), a row's scales one after another. `rows`
/// are bf16 rows of `k` numbers, as a weight file holds them; spread over `threads`.
pub fn pack_int8(rows: &[u8], k: usize, group: usize, threads: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(k.is_multiple_of(group), "groups divide a row");
    let n = rows.len() / (2 * k);
    let mut codes = vec![0u8; n * k];
    let mut scales = vec![0f32; n * k / group];
    let per = n.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for ((codes, scales), first) in codes.chunks_mut(per * k).zip(scales.chunks_mut(per * k / group)).zip((0..).step_by(per)) {
            s.spawn(move || {
                for (r, (codes, scales)) in codes.chunks_mut(k).zip(scales.chunks_mut(k / group)).enumerate() {
                    let row = &rows[(first + r) * 2 * k..][..2 * k];
                    let value = |i: usize| f32::from_bits((u16::from_le_bytes([row[2 * i], row[2 * i + 1]]) as u32) << 16);
                    for ((codes, scale), start) in codes.chunks_mut(group).zip(scales.iter_mut()).zip((0..).step_by(group)) {
                        let largest = (start..start + group).fold(0f32, |m, i| m.max(value(i).abs()));
                        *scale = if largest > 0.0 { largest / 127.0 } else { 1.0 };
                        for (i, c) in codes.iter_mut().enumerate() {
                            *c = (value(start + i) / *scale).round().clamp(-127.0, 127.0) as i8 as u8;
                        }
                    }
                }
            });
        }
    });
    (codes, scales)
}

/// A weight for a product of 8-bit floats (`w: Elem::F8E4M3` with `scales`): each row of `k` numbers over its largest magnitude times 448, as
/// the nearest 8-bit float (`F8E4M3`, ties to even), and the row's scale (that magnitude over 448; a row of zeros
/// 1). `rows` are bf16 rows of `k` numbers, as a weight file holds them; spread over `threads`.
pub fn pack_fp8(rows: &[u8], k: usize, threads: usize) -> (Vec<u8>, Vec<f32>) {
    let n = rows.len() / (2 * k);
    let mut codes = vec![0u8; n * k];
    let mut scales = vec![0f32; n];
    let per = n.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for ((codes, scales), first) in codes.chunks_mut(per * k).zip(scales.chunks_mut(per)).zip((0..).step_by(per)) {
            s.spawn(move || {
                for (r, (codes, scale)) in codes.chunks_mut(k).zip(scales.iter_mut()).enumerate() {
                    let row = &rows[(first + r) * 2 * k..][..2 * k];
                    let value = |i: usize| f32::from_bits((u16::from_le_bytes([row[2 * i], row[2 * i + 1]]) as u32) << 16);
                    let largest = (0..k).fold(0f32, |m, i| m.max(value(i).abs()));
                    *scale = if largest > 0.0 { largest / 448.0 } else { 1.0 };
                    for (i, c) in codes.iter_mut().enumerate() {
                        *c = to_e4m3(value(i) / *scale);
                    }
                }
            });
        }
    });
    (codes, scales)
}

/// The 8-bit float (`F8E4M3`) nearest a number, by its code: a tie to the even code, a number past 448 448.
pub fn to_e4m3(v: f32) -> u8 {
    // The 8-bit floats from 0 to 448, in order: their codes are 0 to 126 (127 is not a number).
    static VALUES: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let values = VALUES.get_or_init(|| (0u8..127).map(e4m3).collect());
    let x = v.abs().min(448.0);
    // The nearest of the two 8-bit floats around it.
    let above = values.partition_point(|&y| y < x).min(126);
    let code = if above == 0 {
        0
    } else {
        let (lo, hi) = (values[above - 1], values[above]);
        let (dl, dh) = (x - lo, hi - x);
        if dl < dh || (dl == dh && (above - 1) % 2 == 0) { above - 1 } else { above }
    };
    code as u8 | if v < 0.0 && code != 0 { 0x80 } else { 0 }
}

/// An 8-bit float (4 bits of exponent, 3 of mantissa, `F8E4M3`) as a float.
pub fn e4m3(b: u8) -> f32 {
    let (s, e, m) = (if b & 0x80 != 0 { -1.0 } else { 1.0 }, ((b >> 3) & 15) as i32, (b & 7) as f32);
    if e == 0 { s * m / 8.0 * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

/// A convolution over an image as a product. Each of the picture's and its border's pixels is a row (`m` is
/// `image.pixels()`); the inner numbers are the window's pixels' channels, one pixel of the window after the
/// other, each read at its fixed distance from the row's pixel, which the border of zeros makes right at the
/// edges. `W` holds, for each pixel of the window (row by row), `n` rows of `k`: PyTorch's `[n][k][3][3]` with
/// its two last sides brought first. The border of `C` is written as zeros.
///
/// A video is `frames` such images one after the other (a frame's border its own), and a convolution over it may
/// also read `depth` frames: frame `f`'s results read frames `f..f + depth` of `A`, so a 3 x 3 x 3 convolution's
/// `A` holds a frame more before and after (its padding in time, which the caller writes) and `W` is PyTorch's
/// `[n][k][3][3][3]` with its three last sides brought first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv {
    pub image: Image,
    /// The window's pixels, as a rectangle of the 3 x 3 around the row's pixel.
    pub window: Window,
    /// Images one after the other, each a frame of the results.
    pub frames: u32,
    /// Frames of `A` each frame of results reads.
    pub depth: u32,
    /// Not 0: a convolution along a line of rows (a sound's samples, a row their channels) rather than over an
    /// image: tap `t` of the window's `height` reads `t * step` rows after the result's own row, counted from
    /// `A`'s binding (so `A` is bound the window's reach before the first result). `C`'s rows are all results:
    /// there is no border, and `m` is any number of rows.
    pub step: u32,
    /// A line's `depth` planes are this many rows apart, each read with the same weights: a number given as the
    /// sum of two halves (`Conv::split_line`).
    pub plane: u32,
}

impl Conv {
    /// A convolution over one image.
    pub fn new(image: Image, window: Window) -> Conv {
        Conv { image, window, frames: 1, depth: 1, step: 0, plane: 0 }
    }
    /// A convolution over a video's frames, reading `depth` frames of `A` for each.
    pub fn video(image: Image, window: Window, frames: u32, depth: u32) -> Conv {
        Conv { image, window, frames, depth, step: 0, plane: 0 }
    }
    /// A convolution along a line of rows: `taps` taps `step` rows apart (a 1-D convolution of that dilation).
    pub fn line(taps: u32, step: u32) -> Conv {
        assert!(taps >= 1 && step >= 1, "a line's convolution has taps, some rows apart");
        Conv { image: Image::new(1, 1), window: Window { y: 0, x: 0, height: taps, width: 1 }, frames: 1, depth: 1, step, plane: 0 }
    }
    /// The same over a line whose numbers are each two halves, the high ones' rows then, `plane` rows on, the low
    /// ones' (`x = high + low`): both read with the same weights, the sums near those of floats at twice the work.
    pub fn split_line(taps: u32, step: u32, plane: u32) -> Conv {
        Conv { depth: 2, plane, ..Conv::line(taps, step) }
    }
    /// The window's pixels over all the frames it reads.
    pub fn taps(&self) -> u32 {
        self.window.taps() * self.depth
    }
}

/// Which pixels around a pixel a convolution reads: a rectangle of the 3 x 3 centred on it, its first row and
/// column (0 above or left of the pixel, 1 its own, 2 below or right) and its height and width. A 3 x 3
/// convolution reads all nine (`ALL`), a 1 x 1 the pixel alone (`ONE`); a phase of a transposed convolution
/// reads 2 x 2 or 3 x 2 of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub y: u32,
    pub x: u32,
    pub height: u32,
    pub width: u32,
}

impl Window {
    pub const ALL: Window = Window { y: 0, x: 0, height: 3, width: 3 };
    pub const ONE: Window = Window { y: 1, x: 1, height: 1, width: 1 };
    /// The window's pixels.
    pub fn taps(&self) -> u32 {
        self.height * self.width
    }
}

/// What a product's sums are added to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plus {
    /// `C = start + sums`. `C` may be the start's own rows (in place) only when `m` and `n` are multiples of a
    /// block's: the last block along a side is moved back to overlap its neighbour's, and would add its sums twice.
    Start,
    /// `C = start + gates * sums`, output `n`'s gate from this number plus `n` of a fifth buffer (the timestep's
    /// modulation).
    Gated(u32),
}

/// The weights of a panel that stay in the cache of the card this was measured on (an RTX PRO 6000 Blackwell):
/// up to 6 MB ran at full speed, 12 MB 3 % slower, 50 MB 15 % slower, the whole 170 MB 29 % slower.
const CACHED_WEIGHTS: u64 = 6 << 20;

/// The most workgroups a dispatch has along y or z: the least Vulkan asks of a device (`maxComputeWorkGroupCount`),
/// and NVIDIA's.
pub const MOST_GROUPS: u32 = 65535;

impl Gemm {
    /// A plain product: all of `W`, `C` written row after row, in panels chosen for the cache.
    pub fn new(m: u32, n: u32, k: u32, elem: Elem, tiling: Tiling) -> Gemm {
        let plain = Gemm {
            m,
            n,
            k,
            a: elem,
            w: elem,
            acc: Elem::F32,
            out: elem,
            tiling,
            panel: 0,
            w_at: 0,
            out_stride: 0,
            out_at: 0,
            pair: 0,
            plus: None,
            levels: None,
            bias: false,
            conv: None,
            gelu: false,
            scales: false,
            tanh: false,
            silu: false,
            situ: false,
            row_scales: false,
            int8: false,
        };
        plain.cached()
    }

    /// The same product with its panels chosen for the cache. Without panels the weights are read whole once a
    /// block of rows; with them the rows are read whole once a panel. Panels are used when the weights do not
    /// stay cached anyway and that is a quarter of the reading or less (measured: at an eighth panels gain 29 %,
    /// at a half they cost 4 %).
    pub fn cached(self) -> Gemm {
        let t = self.tiling;
        let (across, down) = (self.n.div_ceil(t.cols * t.tn) as u64, self.m.div_ceil(t.rows * t.tm) as u64);
        let pair = if self.pair == 0 { 1 } else { 2 } * self.conv.map_or(1, |c| c.taps() as u64);
        let w_bytes = pair * self.n as u64 * self.k as u64 * self.w.bytes() as u64;
        let a_bytes = self.m as u64 * self.k as u64 * self.a.bytes() as u64;
        // The most blocks whose weights fit the cache, brought down to a number that divides the blocks across:
        // a last panel with spare places would move them back onto its last block, which a product adding to its
        // own start (a stream, in place) would then add to more than once (found on LTX-2.5: when those
        // workgroups did not run at once, the last 128 columns of its stream took the same sum two to five times).
        let most = (CACHED_WEIGHTS / (w_bytes / across)).max(1);
        let panel = (1..=most.min(across)).rev().find(|p| across.is_multiple_of(*p)).unwrap_or(1);
        let worth = w_bytes > 3 * CACHED_WEIGHTS && 4 * across.div_ceil(panel) * a_bytes <= down * w_bytes;
        Gemm { panel: if worth { panel as u32 } else { 0 }, ..self }
    }

    /// The workgroups to dispatch: along x the outputs' blocks of a panel, along y the rows' blocks, along z the
    /// panels. Rows' blocks past what a dispatch takes along y (`MOST_GROUPS`) are folded into z: `fold` times the
    /// panels, each fold the next `y` blocks.
    pub fn groups(&self) -> [u32; 3] {
        let (panel, down, panels) = self.blocks();
        let fold = down.div_ceil(MOST_GROUPS);
        [panel, down.div_ceil(fold), panels * fold]
    }

    /// The outputs' blocks of a panel, the rows' blocks, the panels.
    fn blocks(&self) -> (u32, u32, u32) {
        let t = self.tiling;
        let (across, down) = (self.n.div_ceil(t.cols * t.tn), self.m.div_ceil(t.rows * t.tm));
        let panel = if self.panel == 0 { across } else { self.panel.min(across) };
        (panel, down, across.div_ceil(panel))
    }

    /// The kernel, with its PTX form where there is one (`Gemm::ptx`). A product with `row_scales` is PTX only.
    pub fn kernel(&self) -> Kernel {
        if self.row_scales {
            let ptx = self.ptx().unwrap_or_else(|| panic!("no PTX product computes this one: {self:?}"));
            let buffers =
                3 + match self.plus {
                    Some(Plus::Gated(_)) => 2,
                    Some(Plus::Start) => 1,
                    None => 0,
                } + u32::from(self.bias)
                    + u32::from(self.scales)
                    + 1;
            return Kernel {
                words: Vec::new(),
                buffers,
                needs: crate::Needs::default(),
                ptx: Some(ptx),
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                matrix: None,
            };
        }
        Kernel {
            ptx: self.ptx(),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            matrix: Some(Box::new(crate::Matrix::Product(*self))),
            ..self.spirv()
        }
    }

    /// The same product in PTX (`diffuse_cuda::gemm`), for NVIDIA's cards from Ampere on: bf16 numbers (weights
    /// widened from 8 bits with their scales), sums in floats, with the same ends. `None` for convolutions, a
    /// gated sum with a bias, and other types.
    pub fn ptx(&self) -> Option<crate::Ptx> {
        let g = *self;
        let (bf, f8) = (Elem::Bf16, Elem::F8E4M3);
        let eight = g.a == f8 && g.w == f8;
        let kinds = ((g.a == bf && g.w == bf && !g.row_scales) || eight) && g.out == bf && g.acc == Elem::F32;
        let (gated, start) = match g.plus {
            None => (None, false),
            Some(Plus::Gated(at)) => (Some(at), false),
            Some(Plus::Start) => (None, true),
        };
        if !kinds || g.conv.is_some() {
            return None;
        }
        let mut p = diffuse_cuda::gemm::Product {
            w_at: g.w_at,
            out_stride: g.out_stride,
            out_at: g.out_at,
            pair: g.pair,
            gated,
            levels: g.levels,
            start,
            bias: g.bias,
            scales: g.scales,
            gelu: g.gelu,
            tanh: g.tanh,
            situ: g.situ,
            silu: g.silu,
            f8: eight,
            row_scales: g.row_scales,
            int8: eight && g.int8,
            ..diffuse_cuda::gemm::Product::new(g.m, g.n, g.k)
        };
        // Narrow layers in blocks of 128 x 128: more blocks fill the card's last wave (3072 outputs: 257.5 TFLOPS
        // against 238 on an RTX PRO 6000 Blackwell, docs/BENCH.md, 19 December).
        if g.pair == 0 && g.n <= 4096 {
            p = diffuse_cuda::gemm::Product { bn: 128, warps_n: 2, ..p };
        }
        // Weights past a large cache's share are read once a group of rows: all of them in one group (27648 outputs
        // of 3072: 275 TFLOPS against 244 in groups of 8).
        let w_bytes = g.n as u64 * g.k as u64 * g.w.bytes() as u64 * if g.pair == 0 { 1 } else { 2 };
        if w_bytes > 64 << 20 {
            p.group = g.m.div_ceil(p.bm);
        }
        p.fits().then(|| crate::Ptx { text: p.ptx(), entry: "product".into(), groups: p.groups(), threads: p.threads(), shared: p.shared() })
    }

    /// The kernel in SPIR-V. Buffers: `A` (m x k), `W` (its outputs x k), `C` (m rows), then the start and the gates
    /// when `plus`, then the bias, then an 8-bit weight's scales (floats, one a row of `W`), then the rows' levels.
    fn spirv(&self) -> Kernel {
        let (g, t) = (*self, self.tiling);
        assert!(g.k % t.depth == 0, "the inner size is walked a tile's depth at a time");
        assert!(g.m >= t.rows * t.tm && g.n >= t.cols * t.tn, "a block of tiles must fit the product");
        assert!((g.pair == 0 && g.plus.is_none()) || g.acc == Elem::F32, "pairs and gates are computed in floats");
        let stride = if g.out_stride == 0 { g.n } else { g.out_stride };
        assert!(g.out_at + g.n <= stride, "the results must fit their rows");
        // A gated sum's layer may have a bias of its own: then the layer's result, its gated part and the sum are
        // each rounded as the reference rounds them (LTX's `x + to_out(o) * gate`).
        let gated_bias = g.bias && matches!(g.plus, Some(Plus::Gated(_)));
        let finished = (g.bias && !gated_bias) || g.conv.is_some();
        let plain = g.pair == 0 && g.acc == Elem::F32 && !matches!(g.plus, Some(Plus::Gated(_)));
        assert!(!g.silu || (finished && g.conv.is_none() && g.plus.is_none() && !g.gelu), "SiLU goes with a bias");
        assert!(!gated_bias || (g.pair == 0 && g.acc == Elem::F32 && g.conv.is_none()), "a gated sum with a bias is of a plain product");
        assert!(!finished || plain, "a bias or an image's border goes with a plain sum");
        assert!(!g.gelu || (plain && g.conv.is_none() && g.plus.is_none()), "GELU goes with a plain product, or one with a bias");
        let bytes = g.w == Elem::I8;
        assert!(!bytes || (g.a.is_float() && g.a.bytes() == 2 && g.scales), "8-bit weights widen to halves and have scales");
        assert!(!g.scales || g.acc == Elem::F32, "scaled sums are floats");
        assert!(!g.tanh || g.gelu || g.pair != 0, "the tanh approximation is of a GELU or of a pair");
        assert!(!g.situ || (g.pair != 0 && !g.tanh), "the capped gate is a pair's");
        if let Some(conv) = g.conv.filter(|c| c.step == 0) {
            let whole = g.m == conv.image.pixels() * conv.frames && g.w_at == 0 && g.panel == 0;
            let w = conv.window;
            assert!(whole && w.taps() >= 1 && w.y + w.height <= 3 && w.x + w.width <= 3, "a convolution is over an image's pixels, inside 3 x 3");
            assert!(conv.frames >= 1 && conv.depth >= 1, "a convolution has frames and reads frames");
        }
        // An image's first pixel is `lead` pixels into its buffer; the window's pixels are read at these distances
        // (in pixels of `A`, in numbers of `W`).
        // (The window's top left pixel is `lead` pixels before the row's: a row up and a pixel left.)
        let lead = g.conv.filter(|c| c.step == 0).map_or(0, |c| c.image.lead());
        if let Some(conv) = g.conv.filter(|c| c.step != 0) {
            assert!(g.w_at == 0 && g.panel == 0, "a line's convolution reads all its weights");
            assert!(conv.frames == 1 && conv.window.width == 1, "a line's window is a column");
            assert!(conv.depth == 1 || conv.plane > 0, "a line's planes are some rows apart");
        }
        let taps: Vec<(u32, u32)> = match g.conv {
            Some(Conv { window: w, step, depth, plane, .. }) if step != 0 => {
                (0..depth).flat_map(|kt| (0..w.height).map(move |t| (kt * plane + t * step, t * g.n * g.k))).collect()
            }
            // (Frame `kt` of the window is `kt` images further on.)
            Some(Conv { image, window: w, depth, .. }) => (0..depth)
                .flat_map(|kt| {
                    (0..w.taps())
                        .map(move |t| (kt * image.pixels() + (w.y + t / w.width) * image.row + w.x + t % w.width, (kt * w.taps() + t) * g.n * g.k))
                })
                .collect(),
            None => vec![(0, 0)],
        };
        let mut kb = Kb::new(t.threads);
        let a = kb.storage(g.a, true);
        let w = kb.storage(g.w, true);
        let c = kb.storage(g.out, false);
        let start = g.plus.map(|_| kb.storage(g.out, true));
        let gates = match g.plus {
            Some(Plus::Gated(at)) => Some((kb.storage(g.out, true), at)),
            _ => None,
        };
        let bias = g.bias.then(|| kb.storage(g.out, true));
        let scales = g.scales.then(|| kb.storage(Elem::F32, true));
        let levels = g.levels.map(|apart| (kb.storage(Elem::U32, true), apart));
        let ta = kb.coop_ty(g.a, t.rows, t.depth, CoopUse::A, t.scope);
        let tb = kb.coop_ty(if bytes { g.a } else { g.w }, t.depth, t.cols, CoopUse::B, t.scope);
        let tb8 = bytes.then(|| kb.coop_ty(Elem::I8, t.depth, t.cols, CoopUse::B, t.scope));
        // A tile of `W`: an 8-bit weight's bytes widened to `A`'s type.
        let load_w = move |kb: &mut Kb, at: Word| {
            let stride = kb.cu(g.k);
            match tb8 {
                Some(tb8) => {
                    let codes = kb.coop_load(tb8, w, at, stride, Layout::ColumnMajor);
                    kb.coop_from_ints(tb, codes)
                }
                None => kb.coop_load(tb, w, at, stride, Layout::ColumnMajor),
            }
        };
        let tc = kb.coop_ty(g.acc, t.rows, t.cols, CoopUse::Acc, t.scope);
        let tout = kb.coop_ty(g.out, t.rows, t.cols, CoopUse::Acc, t.scope);
        // The sums are rounded to `C`'s type (`Kb::nearest`) by the last function they go through: the end's, else
        // the start's, else the pair's; a product with none of them gets one for the rounding alone.
        let to = if g.acc == Elem::F32 { g.out } else { Elem::F32 };
        let (round_at_end, round_at_start) = (finished, !finished && start.is_some());
        let round_at_pair = !finished && start.is_none() && g.pair != 0;
        let round_at_gelu = g.gelu && !finished;
        // silu(a) * b = a / (1 + exp(-a)) * b, for one place of a tile: (row, column, a, b).
        let (f32t, u32t) = (kb.ty(Elem::F32), kb.ty(Elem::U32));
        let pair = (g.pair != 0).then(|| {
            kb.func(f32t, &[u32t, u32t, f32t, f32t], move |kb, p| {
                if g.situ {
                    let v = kb.situ(p[2], p[3]);
                    return if round_at_pair { kb.nearest(to, v) } else { v };
                }
                if g.tanh {
                    let a = kb.gelu_tanh(p[2]);
                    let v = kb.fmul(a, p[3]);
                    return if round_at_pair { kb.nearest(to, v) } else { v };
                }
                let (zero, one) = (kb.cf(0.0), kb.cf(1.0));
                let minus = kb.fsub(zero, p[2]);
                let e = kb.exp(minus);
                let d = kb.fadd(one, e);
                let s = kb.fdiv(p[2], d);
                let v = kb.fmul(s, p[3]);
                if round_at_pair { kb.nearest(to, v) } else { v }
            })
        });
        // An 8-bit weight's sum times its row's scale, for one place of a tile: (row, column, sum, the tile's first
        // row of `W`).
        let scaled = scales.map(|scales| {
            kb.func(f32t, &[u32t, u32t, f32t, u32t], move |kb, p| {
                let at = kb.add(p[1], p[3]);
                let scale = kb.load(scales, at);
                kb.fmul(p[2], scale)
            })
        });
        // GELU of a sum, for one place of a tile: (row, column, sum).
        let gelu = (g.gelu && !finished).then(|| {
            kb.func(f32t, &[u32t, u32t, f32t], move |kb, p| {
                let v = if g.tanh { kb.gelu_tanh(p[2]) } else { kb.gelu(p[2]) };
                if round_at_gelu { kb.nearest(to, v) } else { v }
            })
        });
        // start + gate * sum, for one place of a tile: (row, column, sum, start, the tile's first gate[, the tile's
        // first bias]).
        assert!(levels.is_none() || gates.is_some(), "levels are of the gates");
        let gated = gates.map(|(gates, _)| {
            let mut params = vec![u32t, u32t, f32t, f32t, u32t];
            params.extend(gated_bias.then_some(u32t));
            // (With levels, last the tile's first row.)
            params.extend(levels.map(|_| u32t));
            kb.func(f32t, &params, move |kb, p| {
                let mut at = kb.add(p[1], p[4]);
                if let Some((levels, apart)) = levels {
                    let row = kb.add(p[0], p[p.len() - 1]);
                    let (level, apart) = (kb.load_u32(levels, row), kb.cu(apart));
                    let by = kb.mul(level, apart);
                    at = kb.add(at, by);
                }
                let gate = kb.load(gates, at);
                let v = match bias {
                    Some(bias) if gated_bias => {
                        let b_at = kb.add(p[1], p[5]);
                        let b = kb.load(bias, b_at);
                        let layer = kb.fadd(p[2], b);
                        let layer = kb.round_bf16(layer);
                        let by = kb.fmul(layer, gate);
                        let by = kb.round_bf16(by);
                        kb.fadd(p[3], by)
                    }
                    _ => {
                        let by = kb.fmul(gate, p[2]);
                        kb.fadd(p[3], by)
                    }
                };
                if round_at_start { kb.nearest(to, v) } else { v }
            })
        });
        // start + sum, for one place of a tile: (row, column, sum, start).
        let added = (g.plus == Some(Plus::Start) && !finished).then(|| {
            kb.func(f32t, &[u32t, u32t, f32t, f32t], move |kb, p| {
                let v = kb.fadd(p[2], p[3]);
                kb.nearest(to, v)
            })
        });
        // sum (+ start) + bias, and 0 on an image's border, for one place of a tile: (row, column, sum, the start
        // if there is one, the tile's first row, the tile's first output).
        let finish = finished.then(|| {
            let (starts, image, frames) = (start.is_some(), g.conv.filter(|c| c.step == 0).map(|c| c.image), g.conv.map_or(1, |c| c.frames));
            let mut params = vec![u32t, u32t, f32t];
            params.extend(starts.then_some(f32t));
            params.extend([u32t, u32t]);
            kb.func(f32t, &params, move |kb, p| {
                let (mut v, rest) = (p[2], if starts { 4 } else { 3 });
                if starts {
                    v = kb.fadd(v, p[3]);
                }
                if let Some(bias) = bias {
                    let at = kb.add(p[1], p[rest + 1]);
                    let b = kb.load(bias, at);
                    v = kb.fadd(v, b);
                }
                // A layer with a bias, then GELU: the layer's result is rounded as a reference writes it, first.
                if g.gelu {
                    let r = kb.round_bf16(v);
                    v = if g.tanh { kb.gelu_tanh(r) } else { kb.gelu(r) };
                }
                if g.silu {
                    let r = kb.round_bf16(v);
                    v = kb.silu(r);
                }
                if let Some(image) = image {
                    // (Unsigned: 0 - 1 is the largest number, so one test is both sides.)
                    let (row, one, h, w, zero) = (kb.cu(image.row), kb.cu(1), kb.cu(image.height), kb.cu(image.width), kb.cf(0.0));
                    let pixel = kb.add(p[0], p[rest]);
                    // (A video's pixel in its frame.)
                    let pixel = if frames > 1 {
                        let all = kb.cu(image.pixels());
                        let frame = kb.udiv(pixel, all);
                        let before = kb.mul(frame, all);
                        kb.sub(pixel, before)
                    } else {
                        pixel
                    };
                    let y = kb.udiv(pixel, row);
                    let before = kb.mul(y, row);
                    let x = kb.sub(pixel, before);
                    let (y, x) = (kb.sub(y, one), kb.sub(x, one));
                    let (rows, cols) = (kb.ult(y, h), kb.ult(x, w));
                    let real = kb.and(rows, cols);
                    v = kb.fselect(real, v, zero);
                }
                kb.nearest(to, v)
            })
        });

        // The block's first row and first output. The last block along each side is moved back to end where the
        // product ends: it computes again what its neighbour did, rather than past the end.
        let (wx, wy, wz) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.workgroup_id(2));
        // (Rows' blocks folded into z: z is a fold's panels, then the next fold's. A workgroup past the last block
        // ends at once; moved back onto it, it would add its sums twice to a product added to its own start.)
        let [_, ys, _] = g.groups();
        let (_, down, panels) = g.blocks();
        let (wy, wz) = if ys < down {
            let p = kb.cu(panels);
            let (fold, wz) = (kb.udiv(wz, p), kb.umod(wz, p));
            let ys = kb.cu(ys);
            let before = kb.mul(fold, ys);
            let wy = kb.add(before, wy);
            let d = kb.cu(down);
            let past = kb.uge(wy, d);
            kb.return_if(past);
            (wy, wz)
        } else {
            (wy, wz)
        };
        // (The outputs' block: its place in its panel, after the panels before. Past the last one it is moved back.)
        let panel = kb.cu(g.groups()[0]);
        let before = kb.mul(wz, panel);
        let wx = kb.add(before, wx);
        let (bm, bn) = (kb.cu(t.rows * t.tm), kb.cu(t.cols * t.tn));
        let (m_last, n_last) = (kb.cu(g.m - t.rows * t.tm), kb.cu(g.n - t.cols * t.tn));
        let m0 = kb.mul(wy, bm);
        let m0 = kb.umin(m0, m_last);
        let n0 = kb.mul(wx, bn);
        let n0 = kb.umin(n0, n_last);
        let (ck, cn) = (kb.cu(g.k), kb.cu(g.n));
        let a_base = kb.mul(m0, ck);
        let w_base = kb.mul(n0, ck);
        let w_first = kb.cu(g.w_at * g.k);
        let w_base = kb.add(w_base, w_first);

        // A tile's sums, and its second's for a gated pair.
        let zero = kb.coop_zero(tc);
        let mut sums = Vec::new();
        let mut seconds = Vec::new();
        for _ in 0..t.tm * t.tn {
            let v = kb.var(tc);
            kb.set(v, zero);
            sums.push(v);
            if g.pair != 0 {
                let v = kb.var(tc);
                kb.set(v, zero);
                seconds.push(v);
            }
        }
        let (from, step) = (kb.cu(0), kb.cu(t.depth));
        // (A convolution walks its inner numbers once for each pixel of the window.)
        // The walk over the inner numbers: left to the driver to unroll, or kept rolled where that is faster
        // (`rolled`).
        let control = if rolled() && !(g.k / t.depth).is_multiple_of(8) { LoopControl::DONT_UNROLL } else { LoopControl::NONE };
        // A convolution of several pixels on a card that keeps uneven walks rolled: its walks as one rolled loop,
        // the window's pixel worked out from the count. On a Quadro RTX 6000 (driver 581.42) nine walks of 2 to 8
        // blocks ran at 21 to 47 TFLOPS (128 to 512 channels), one walk of 18 to 72 blocks at 74 to 81, rolled;
        // unrolled it was no faster than the nine (`docs/BENCH.md`). Other cards keep the walks measured on them.
        let one_walk = match g.conv {
            Some(conv @ Conv { image, window, .. }) if rolled() && conv.taps() > 1 => Some((image, window, conv.depth, conv.step, conv.plane)),
            _ => None,
        };
        if let Some((image, window, depth, line_step, plane)) = one_walk {
            let all = kb.cu(window.taps() * depth * g.k);
            kb.for_range_with(from, all, step, LoopControl::DONT_UNROLL, |kb, q| {
                // The window's pixel and the channel: tap = q / k, ch = q - tap k; its distance from the window's
                // top left (y + tap / width) row + x + tap % width.
                let tap = kb.udiv(q, ck);
                let before = kb.mul(tap, ck);
                let ch = kb.sub(q, before);
                // (The frame of the window, and the pixel in it.)
                let per_frame = kb.cu(window.taps());
                let kt = kb.udiv(tap, per_frame);
                let kt_taps = kb.mul(kt, per_frame);
                let in_frame = kb.sub(tap, kt_taps);
                let width = kb.cu(window.width);
                let ty = kb.udiv(in_frame, width);
                let tyw = kb.mul(ty, width);
                let tx = kb.sub(in_frame, tyw);
                let (y0, x0) = (kb.cu(window.y), kb.cu(window.x));
                let ty = kb.add(ty, y0);
                let tx = kb.add(tx, x0);
                let a_tap = if line_step != 0 {
                    // (Along a line: the tap's rows, `step` apart, in its plane.)
                    let line_step = kb.cu(line_step);
                    let rows = kb.mul(in_frame, line_step);
                    let plane = kb.cu(plane);
                    let planes = kb.mul(kt, plane);
                    kb.add(rows, planes)
                } else {
                    let row = kb.cu(image.row);
                    let a_tap = kb.mul(ty, row);
                    let a_tap = kb.add(a_tap, tx);
                    let image_pixels = kb.cu(image.pixels());
                    let frames_on = kb.mul(kt, image_pixels);
                    kb.add(a_tap, frames_on)
                };
                let a_tap = kb.mul(a_tap, ck);
                let a_at = kb.add(a_base, a_tap);
                let a_at = kb.add(a_at, ch);
                let nk = kb.cu(g.n * g.k);
                // (A line's planes share their weights.)
                let w_tap = kb.mul(if line_step != 0 { in_frame } else { tap }, nk);
                let w_at = kb.add(w_base, w_tap);
                let w_at = kb.add(w_at, ch);
                let mut rows = Vec::new();
                for i in 0..t.tm {
                    let off = kb.cu(t.rows * i * g.k);
                    let at = kb.add(a_at, off);
                    rows.push(kb.coop_load(ta, a, at, ck, Layout::RowMajor));
                }
                let mut cols = Vec::new();
                for j in 0..t.tn {
                    let off = kb.cu(t.cols * j * g.k);
                    let at = kb.add(w_at, off);
                    cols.push(load_w(kb, at));
                }
                for i in 0..t.tm {
                    for j in 0..t.tn {
                        let at = (i * t.tn + j) as usize;
                        let s = kb.get(sums[at]);
                        let s = kb.coop_mul_add(tc, rows[i as usize], cols[j as usize], s);
                        kb.set(sums[at], s);
                    }
                }
            });
        }
        for (a_tap, w_tap) in taps.into_iter().filter(|_| one_walk.is_none()) {
            let walk = |kb: &mut Kb, q: u32| {
                let mut rows = Vec::new();
                for i in 0..t.tm {
                    let off = kb.cu((t.rows * i + a_tap) * g.k);
                    let at = kb.add(a_base, off);
                    let at = kb.add(at, q);
                    rows.push(kb.coop_load(ta, a, at, ck, Layout::RowMajor));
                }
                let (mut cols, mut cols2) = (Vec::new(), Vec::new());
                for j in 0..t.tn {
                    // (Inner number k of output n is at `n * k_size + k`: the tile's columns are the weights' rows.)
                    let off = kb.cu(t.cols * j * g.k + w_tap);
                    let at = kb.add(w_base, off);
                    let at = kb.add(at, q);
                    cols.push(load_w(kb, at));
                    if g.pair != 0 {
                        let further = kb.cu(g.pair * g.k);
                        let at = kb.add(at, further);
                        cols2.push(load_w(kb, at));
                    }
                }
                for i in 0..t.tm {
                    for j in 0..t.tn {
                        let at = (i * t.tn + j) as usize;
                        let s = kb.get(sums[at]);
                        let s = kb.coop_mul_add(tc, rows[i as usize], cols[j as usize], s);
                        kb.set(sums[at], s);
                        if g.pair != 0 {
                            let s = kb.get(seconds[at]);
                            let s = kb.coop_mul_add(tc, rows[i as usize], cols2[j as usize], s);
                            kb.set(seconds[at], s);
                        }
                    }
                }
            };
            kb.for_range_with(from, ck, step, control, walk);
        }
        // (An image's results and its start are `lead` pixels into their buffers.)
        let lead = kb.cu(lead);
        let m_first = kb.add(m0, lead);
        let start_base = kb.mul(m_first, cn);
        let start_base = kb.add(start_base, n0);
        let cs = kb.cu(stride);
        let c_base = kb.mul(m_first, cs);
        let c_base = kb.add(c_base, n0);
        for i in 0..t.tm {
            for j in 0..t.tn {
                let at = (i * t.tn + j) as usize;
                let (mut s, mut extras) = (kb.get(sums[at]), Vec::new());
                if let Some(scaled) = scaled {
                    let first = kb.cu(t.cols * j + g.w_at);
                    let first = kb.add(n0, first);
                    s = kb.coop_map(tc, s, scaled, &[first]);
                }
                if let Some(pair) = pair {
                    let mut second = kb.get(seconds[at]);
                    if let Some(scaled) = scaled {
                        let first = kb.cu(t.cols * j + g.w_at + g.pair);
                        let first = kb.add(n0, first);
                        second = kb.coop_map(tc, second, scaled, &[first]);
                    }
                    s = kb.coop_map(tc, s, pair, &[second]);
                }
                if let Some(gelu) = gelu {
                    s = kb.coop_map(tc, s, gelu, &[]);
                }
                if let Some(start) = start {
                    let off = kb.cu(t.rows * i * g.n + t.cols * j);
                    let from = kb.add(start_base, off);
                    let mut x = kb.coop_load(tout, start, from, cn, Layout::RowMajor);
                    if g.out != g.acc {
                        x = kb.coop_convert(tc, x);
                    }
                    if let (Some((_, gates_at)), Some(gated)) = (gates, gated) {
                        let first = kb.cu(t.cols * j + gates_at);
                        let first = kb.add(n0, first);
                        let mut extra = vec![x, first];
                        if gated_bias {
                            let col = kb.cu(t.cols * j);
                            extra.push(kb.add(n0, col));
                        }
                        if levels.is_some() {
                            let row = kb.cu(t.rows * i);
                            extra.push(kb.add(m0, row));
                        }
                        s = kb.coop_map(tc, s, gated, &extra);
                    } else if let Some(added) = added {
                        s = kb.coop_map(tc, s, added, &[x]);
                    } else {
                        extras.push(x);
                    }
                }
                if let Some(finish) = finish {
                    let (row, col) = (kb.cu(t.rows * i), kb.cu(t.cols * j));
                    extras.extend([kb.add(m0, row), kb.add(n0, col)]);
                    s = kb.coop_map(tc, s, finish, &extras);
                }
                if g.out != g.acc {
                    if !(round_at_end || round_at_start || round_at_pair || round_at_gelu) {
                        s = kb.coop_nearest(tc, s, to);
                    }
                    s = kb.coop_convert(tout, s);
                }
                let off = kb.cu(t.rows * i * stride + t.cols * j + g.out_at);
                let at = kb.add(c_base, off);
                kb.coop_store(s, c, at, cs, Layout::RowMajor);
            }
        }
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn product(m: u32, n: u32, k: u32, tiling: Tiling) -> Gemm {
        Gemm { out: Elem::F32, panel: 0, ..Gemm::new(m, n, k, Elem::Bf16, tiling) }
    }

    #[test]
    fn fp8_weights_are_the_nearest_8_bit_floats_of_each_row_over_its_scale() {
        let row: Vec<f32> = vec![0.5, -1.0, 0.0, 0.3, 2.0, -0.01, 1e-6, 0.75];
        let bytes: Vec<u8> = row.iter().flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let (codes, scales) = pack_fp8(&bytes, 8, 1);
        // bf16 keeps 2.0 whole: the scale is 2 / 448, and 2.0 is the largest 8-bit float.
        assert_eq!(scales, vec![2.0 / 448.0]);
        assert_eq!(e4m3(codes[4]) * scales[0], 2.0);
        for (i, &c) in codes.iter().enumerate() {
            let v = f32::from_bits(((row[i].to_bits() >> 16) as u32) << 16) / scales[0];
            let got = e4m3(c);
            // No 8-bit float is nearer to the number than the one chosen.
            let best = (0u8..=254).filter(|&b| b & 0x7F != 0x7F).map(e4m3).fold(f32::INFINITY, |m, y| m.min((y - v).abs()));
            assert_eq!((got - v).abs(), best, "number {i}");
        }
        assert_eq!((e4m3(0x7E), e4m3(0x08), e4m3(0x01)), (448.0, 2f32.powi(-6), 2f32.powi(-9)));
    }

    #[test]
    fn a_product_assembles_to_a_module_with_its_header() {
        let g = Gemm { a: Elem::F16, w: Elem::F16, out: Elem::F32, ..product(256, 256, 64, Tiling::subgroup(2, 2, 16)) };
        let k = g.kernel();
        assert_eq!(k.words[0], 0x0723_0203);
        assert_eq!(k.buffers, 3);
        assert!(k.needs.coop && !k.needs.bf16 && !k.needs.f8 && !k.needs.coop2);
        assert_eq!(g.groups(), [8, 8, 1]);
        // Results written as f16 are rounded to the nearest number by number, which takes the second extension.
        assert!(Gemm { out: Elem::F16, ..g }.kernel().needs.coop2);
    }

    #[test]
    fn rows_past_a_dispatch_fold_into_z_each_block_once() {
        // 70 000 blocks of 64 rows, two panels: two folds of 35 000 along y, z the panels of each fold.
        let tiling = Tiling::workgroup(64, 64, 64, 32);
        let g = Gemm { panel: 2, ..product(64 * 70_000, 256, 64, tiling) };
        let (panel, down, panels) = g.blocks();
        assert_eq!((panel, down, panels), (2, 70_000, 2));
        assert_eq!(g.groups(), [2, 35_000, 4]);
        // The kernel's arithmetic: each row block and panel once; workgroups past the last block end.
        let mut seen = std::collections::HashSet::new();
        let [_, ys, zs] = g.groups();
        for wz in 0..zs {
            for wy in 0..ys {
                let (fold, p) = (wz / panels, wz % panels);
                let row = fold * ys + wy;
                if row < down {
                    assert!(seen.insert((row, p)), "block {row} of panel {p} twice");
                }
            }
        }
        assert_eq!(seen.len(), (down * panels) as usize);
        // 65 535 blocks or fewer: as before, nothing folded.
        assert_eq!(product(64 * 65_535, 256, 64, tiling).groups()[1..], [65_535, 1]);
        // An odd count leaves the last fold short.
        let odd = product(64 * 65_537, 256, 64, tiling);
        assert_eq!(odd.groups()[1..], [32_769, 2]);
        assert!(odd.kernel().words.len() > product(64 * 65_535, 256, 64, tiling).kernel().words.len());
    }

    #[test]
    fn a_workgroup_s_tile_asks_for_the_second_extension() {
        let g = product(256, 256, 64, Tiling::workgroup(256, 128, 64, 32));
        let k = g.kernel();
        assert!(k.needs.coop && k.needs.bf16 && k.needs.coop2);
        assert_eq!(g.groups(), [4, 2, 1]);
    }

    #[test]
    fn panels_are_chosen_where_they_save_reading() {
        // Panels of three blocks of outputs: the last panel's spare block is moved back onto the last one.
        let g = product(256, 256, 64, Tiling::workgroup(256, 128, 64, 32));
        assert_eq!(Gemm { panel: 3, ..g }.groups(), [3, 2, 2]);
        assert_eq!(Gemm { panel: 9, ..g }.groups(), [4, 2, 1]);
        // A layer as wide as FLUX.2 Klein's first: 170 MB of weights computed 6 MB at a time.
        let tiling = Tiling::workgroup(128, 128, 128, 64);
        let wide = product(4608, 27648, 3072, tiling).cached();
        assert_eq!((wide.panel, wide.groups()), (8, [8, 36, 27]));
        assert_eq!(product(16896, 27648, 3072, tiling).cached().groups(), [8, 132, 27]);
        // The MLP's two halves of that layer as gated pairs, written into the second layer's input.
        let pairs = Gemm {
            n: 9216,
            w_at: 9216,
            pair: 9216,
            out_stride: 12288,
            out_at: 3072,
            ..product(4608, 9216, 3072, Tiling::workgroup(128, 128, 64, 64))
        };
        assert_eq!(pairs.cached().groups(), [8, 36, 18]);
        assert_eq!((pairs.kernel().buffers, Gemm { plus: Some(Plus::Gated(64)), ..g }.kernel().buffers), (3, 5));
        assert_eq!(Gemm { plus: Some(Plus::Start), ..g }.kernel().buffers, 4);
        assert_eq!(Gemm { gelu: true, ..g }.kernel().buffers, 3);
        // Weights small enough to stay cached, or rows as long to read as the weights: as they come.
        assert_eq!(product(4096, 3072, 3072, tiling).cached().groups(), [24, 32, 1]);
        assert_eq!(product(4608, 3072, 12288, tiling).cached().groups(), [24, 36, 1]);
    }
}
