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

use crate::image::Image;
use crate::{CoopUse, Elem, Kb, Kernel, Layout, Scope};
use rspirv::spirv::LoopControl;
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
    /// A bias: one more buffer, the last, holds a number an output (of `C`'s type), added to the sums.
    pub bias: bool,
    /// The product as a convolution: `A`, `C` and the start are images, a pixel a row.
    pub conv: Option<Conv>,
    /// GELU (with the error function) of the sums, in floats, before they are rounded: an MLP's activation without
    /// its input ever written. With a plain product only.
    pub gelu: bool,
}

/// A convolution over an image as a product. Each of the picture's and its border's pixels is a row (`m` is
/// `image.pixels()`); the inner numbers are the window's pixels' channels, one pixel of the window after the
/// other, each read at its fixed distance from the row's pixel, which the border of zeros makes right at the
/// edges. `W` holds, for each pixel of the window (row by row), `n` rows of `k`: PyTorch's `[n][k][3][3]` with
/// its two last sides brought first. The border of `C` is written as zeros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv {
    pub image: Image,
    /// The window's pixels, as a rectangle of the 3 x 3 around the row's pixel.
    pub window: Window,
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
    /// `C = start + sums`.
    Start,
    /// `C = start + gates * sums`, output `n`'s gate from this number plus `n` of a fifth buffer (the timestep's
    /// modulation).
    Gated(u32),
}

/// The weights of a panel that stay in the cache of the card this was measured on (an RTX PRO 6000 Blackwell):
/// up to 6 MB ran at full speed, 12 MB 3 % slower, 50 MB 15 % slower, the whole 170 MB 29 % slower.
const CACHED_WEIGHTS: u64 = 6 << 20;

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
            bias: false,
            conv: None,
            gelu: false,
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
        let pair = if self.pair == 0 { 1 } else { 2 } * self.conv.map_or(1, |c| c.window.taps() as u64);
        let w_bytes = pair * self.n as u64 * self.k as u64 * self.w.bytes() as u64;
        let a_bytes = self.m as u64 * self.k as u64 * self.a.bytes() as u64;
        let panel = (CACHED_WEIGHTS / (w_bytes / across)).max(1);
        let worth = w_bytes > 3 * CACHED_WEIGHTS && 4 * across.div_ceil(panel) * a_bytes <= down * w_bytes;
        Gemm { panel: if worth { panel as u32 } else { 0 }, ..self }
    }

    /// The workgroups to dispatch: along x the outputs' blocks of a panel, along y the rows' blocks, along z the
    /// panels.
    pub fn groups(&self) -> [u32; 3] {
        let t = self.tiling;
        let (across, down) = (self.n.div_ceil(t.cols * t.tn), self.m.div_ceil(t.rows * t.tm));
        let panel = if self.panel == 0 { across } else { self.panel.min(across) };
        [panel, down, across.div_ceil(panel)]
    }

    /// The kernel. Buffers: `A` (m x k), `W` (its outputs x k), `C` (m rows), then the start and the gates when
    /// `plus`, then the bias.
    pub fn kernel(&self) -> Kernel {
        let (g, t) = (*self, self.tiling);
        assert!(g.k % t.depth == 0, "the inner size is walked a tile's depth at a time");
        assert!(g.m >= t.rows * t.tm && g.n >= t.cols * t.tn, "a block of tiles must fit the product");
        assert!((g.pair == 0 && g.plus.is_none()) || g.acc == Elem::F32, "pairs and gates are computed in floats");
        let stride = if g.out_stride == 0 { g.n } else { g.out_stride };
        assert!(g.out_at + g.n <= stride, "the results must fit their rows");
        let finished = g.bias || g.conv.is_some();
        let plain = g.pair == 0 && g.acc == Elem::F32 && !matches!(g.plus, Some(Plus::Gated(_)));
        assert!(!finished || plain, "a bias or an image's border goes with a plain sum");
        assert!(!g.gelu || (plain && !finished && g.plus.is_none()), "GELU goes with a plain product");
        if let Some(conv) = g.conv {
            let whole = g.m == conv.image.pixels() && g.w_at == 0 && g.panel == 0;
            let w = conv.window;
            assert!(whole && w.taps() >= 1 && w.y + w.height <= 3 && w.x + w.width <= 3, "a convolution is over an image's pixels, inside 3 x 3");
        }
        // An image's first pixel is `lead` pixels into its buffer; the window's pixels are read at these distances
        // (in pixels of `A`, in numbers of `W`).
        // (The window's top left pixel is `lead` pixels before the row's: a row up and a pixel left.)
        let lead = g.conv.map_or(0, |c| c.image.lead());
        let taps: Vec<(u32, u32)> = match g.conv {
            Some(Conv { image, window: w }) => (0..w.taps()).map(|t| ((w.y + t / w.width) * image.row + w.x + t % w.width, t * g.n * g.k)).collect(),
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
        let ta = kb.coop_ty(g.a, t.rows, t.depth, CoopUse::A, t.scope);
        let tb = kb.coop_ty(g.w, t.depth, t.cols, CoopUse::B, t.scope);
        let tc = kb.coop_ty(g.acc, t.rows, t.cols, CoopUse::Acc, t.scope);
        let tout = kb.coop_ty(g.out, t.rows, t.cols, CoopUse::Acc, t.scope);
        // The sums are rounded to `C`'s type (`Kb::nearest`) by the last function they go through: the end's, else
        // the start's, else the pair's; a product with none of them gets one for the rounding alone.
        let to = if g.acc == Elem::F32 { g.out } else { Elem::F32 };
        let (round_at_end, round_at_start) = (finished, !finished && start.is_some());
        let round_at_pair = !finished && start.is_none() && g.pair != 0;
        let round_at_gelu = g.gelu;
        // silu(a) * b = a / (1 + exp(-a)) * b, for one place of a tile: (row, column, a, b).
        let (f32t, u32t) = (kb.ty(Elem::F32), kb.ty(Elem::U32));
        let pair = (g.pair != 0).then(|| {
            kb.func(f32t, &[u32t, u32t, f32t, f32t], move |kb, p| {
                let (zero, one) = (kb.cf(0.0), kb.cf(1.0));
                let minus = kb.fsub(zero, p[2]);
                let e = kb.exp(minus);
                let d = kb.fadd(one, e);
                let s = kb.fdiv(p[2], d);
                let v = kb.fmul(s, p[3]);
                if round_at_pair { kb.nearest(to, v) } else { v }
            })
        });
        // GELU of a sum, for one place of a tile: (row, column, sum).
        let gelu = g.gelu.then(|| {
            kb.func(f32t, &[u32t, u32t, f32t], move |kb, p| {
                let v = kb.gelu(p[2]);
                if round_at_gelu { kb.nearest(to, v) } else { v }
            })
        });
        // start + gate * sum, for one place of a tile: (row, column, sum, start, the tile's first gate).
        let gated = gates.map(|(gates, _)| {
            kb.func(f32t, &[u32t, u32t, f32t, f32t, u32t], move |kb, p| {
                let at = kb.add(p[1], p[4]);
                let gate = kb.load(gates, at);
                let by = kb.fmul(gate, p[2]);
                let v = kb.fadd(p[3], by);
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
            let (starts, image) = (start.is_some(), g.conv.map(|c| c.image));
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
                if let Some(image) = image {
                    // (Unsigned: 0 - 1 is the largest number, so one test is both sides.)
                    let (row, one, h, w, zero) = (kb.cu(image.row), kb.cu(1), kb.cu(image.height), kb.cu(image.width), kb.cf(0.0));
                    let pixel = kb.add(p[0], p[rest]);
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
            Some(Conv { image, window }) if rolled() && window.taps() > 1 => Some((image, window)),
            _ => None,
        };
        if let Some((image, window)) = one_walk {
            let all = kb.cu(window.taps() * g.k);
            kb.for_range_with(from, all, step, LoopControl::DONT_UNROLL, |kb, q| {
                // The window's pixel and the channel: tap = q / k, ch = q - tap k; its distance from the window's
                // top left (y + tap / width) row + x + tap % width.
                let tap = kb.udiv(q, ck);
                let before = kb.mul(tap, ck);
                let ch = kb.sub(q, before);
                let width = kb.cu(window.width);
                let ty = kb.udiv(tap, width);
                let tyw = kb.mul(ty, width);
                let tx = kb.sub(tap, tyw);
                let (y0, x0) = (kb.cu(window.y), kb.cu(window.x));
                let ty = kb.add(ty, y0);
                let tx = kb.add(tx, x0);
                let row = kb.cu(image.row);
                let a_tap = kb.mul(ty, row);
                let a_tap = kb.add(a_tap, tx);
                let a_tap = kb.mul(a_tap, ck);
                let a_at = kb.add(a_base, a_tap);
                let a_at = kb.add(a_at, ch);
                let nk = kb.cu(g.n * g.k);
                let w_tap = kb.mul(tap, nk);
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
                    cols.push(kb.coop_load(tb, w, at, ck, Layout::ColumnMajor));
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
                    cols.push(kb.coop_load(tb, w, at, ck, Layout::ColumnMajor));
                    if g.pair != 0 {
                        let further = kb.cu(g.pair * g.k);
                        let at = kb.add(at, further);
                        cols2.push(kb.coop_load(tb, w, at, ck, Layout::ColumnMajor));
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
                if let Some(pair) = pair {
                    let second = kb.get(seconds[at]);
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
                        s = kb.coop_map(tc, s, gated, &[x, first]);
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
