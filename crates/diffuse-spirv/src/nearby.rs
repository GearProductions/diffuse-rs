//! Attention over a picture's neighbourhood: each token sees the `window` x `window` tokens about it (at the
//! picture's edges, the nearest whole window), and no others (NATTEN's `na2d`, Kandinsky ImageSR 2.0 Flash's).
//!
//! The tokens are held cell by cell: `CELL` x `CELL` tokens of the picture, row by row, are rows next to each other,
//! so that a block of keys is one cell and is read whole. A block of queries, one cell or two side by side, walks
//! the cells its windows touch; the weights of the keys outside a query's own window are nothing.

use crate::{CoopUse, Elem, Kb, Kernel, Layout, Scope};

/// Tokens of a cell's side.
pub const CELL: u32 = 8;

/// The sizes. A token's row is `stride` numbers, a head's `dim` queries, keys and values at `q_at`, `k_at` and
/// `v_at` plus `head * dim` of it; the result is rows of `out_stride` numbers. The scores must be bounded (queries
/// and keys normed), as `Attention::bounded` and `Attention::shift` say.
#[derive(Clone, Copy, Debug)]
pub struct Nearby {
    pub heads: u32,
    /// Numbers a head.
    pub dim: u32,
    /// The picture's tokens, down and across.
    pub down: u32,
    pub across: u32,
    /// Tokens of a window's side, odd, no more than the picture's shorter side.
    pub window: u32,
    /// Cells of queries computed together, side by side: 1 or 2.
    pub cells: u32,
    /// The type of queries, keys, values and result. Sums are floats.
    pub elem: Elem,
    pub scale: f32,
    pub shift: f32,
    pub stride: u32,
    pub q_at: u32,
    pub k_at: u32,
    pub v_at: u32,
    pub out_stride: u32,
    pub threads: u32,
    /// Columns of the matrix that holds one number a query.
    pub narrow: u32,
}

impl Nearby {
    /// The cells a block of queries' windows touch, down and across.
    fn walk(&self) -> [u32; 2] {
        let reach = (self.window / 2).div_ceil(CELL);
        [1 + 2 * reach, self.cells + 2 * reach]
    }

    /// The cells held, down and across: the picture's, and as many more as a walk or a block of queries needs.
    pub fn cells_held(&self) -> [u32; 2] {
        let walk = self.walk();
        [self.down.div_ceil(CELL).max(walk[0]), self.across.div_ceil(CELL).max(walk[1]).next_multiple_of(self.cells)]
    }

    /// The rows of tokens held: every cell's, those past the picture's edges included.
    pub fn tokens(&self) -> u32 {
        let [down, across] = self.cells_held();
        down * across * CELL * CELL
    }

    /// Each row's token, (row, column) of the picture, or none past its edges.
    pub fn order(&self) -> Vec<Option<(u32, u32)>> {
        let [down, across] = self.cells_held();
        let cells = (0..down).flat_map(|y| (0..across).map(move |x| (y * CELL, x * CELL)));
        cells
            .flat_map(|(y, x)| (0..CELL * CELL).map(move |i| (y + i / CELL, x + i % CELL)))
            .map(|(y, x)| (y < self.down && x < self.across).then_some((y, x)))
            .collect()
    }

    /// The first cell a block of queries walks, along a side of `length` tokens held in `held` cells.
    #[cfg(test)]
    fn first(at: u32, length: u32, held: u32, window: u32, walk: u32) -> u32 {
        let reach = (window / 2).div_ceil(CELL);
        at.saturating_sub(reach).min((length - window) / CELL).min(held - walk)
    }

    /// The workgroups: along x the blocks of queries, along y the heads.
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens() / (CELL * CELL * self.cells), self.heads, 1]
    }

    /// Buffers: queries, keys, values, result.
    pub fn kernel(&self) -> Kernel {
        let a = *self;
        assert!(a.window % 2 == 1 && a.window <= a.down.min(a.across), "a window is odd and fits the picture");
        assert!(a.cells == 1 || a.cells == 2, "one or two cells of queries");
        let (keys, rows) = (CELL * CELL, CELL * CELL * a.cells);
        let mut kb = Kb::new(a.threads);
        let q = kb.storage(a.elem, true);
        let k = kb.storage(a.elem, true);
        let v = kb.storage(a.elem, true);
        let o = kb.storage(a.elem, false);
        let w = Scope::Workgroup;
        let t_q = kb.coop_ty(a.elem, rows, a.dim, CoopUse::A, w);
        let t_k = kb.coop_ty(a.elem, a.dim, keys, CoopUse::B, w);
        let t_s = kb.coop_ty(Elem::F32, rows, keys, CoopUse::Acc, w);
        let t_n = kb.coop_ty(Elem::F32, rows, a.narrow, CoopUse::Acc, w);
        let t_p = kb.coop_ty(a.elem, rows, keys, CoopUse::A, w);
        let t_v = kb.coop_ty(a.elem, keys, a.dim, CoopUse::B, w);
        let t_o = kb.coop_ty(Elem::F32, rows, a.dim, CoopUse::Acc, w);
        let t_out = kb.coop_ty(a.elem, rows, a.dim, CoopUse::Acc, w);

        let (f32t, u32t) = (kb.ty(Elem::F32), kb.ty(Elem::U32));
        let f_max = kb.func(f32t, &[f32t, f32t], |kb, p| kb.fmax(p[0], p[1]));
        let f_add = kb.func(f32t, &[f32t, f32t], |kb, p| kb.fadd(p[0], p[1]));
        let elem = a.elem;
        let f_div = kb.func(f32t, &[u32t, u32t, f32t, f32t], move |kb, p| {
            let v = kb.fdiv(p[2], p[3]);
            kb.nearest(elem, v)
        });
        // Whether a key's place along a side is outside the window of a query's: the window starts `window / 2`
        // before the query, moved to lie inside the picture.
        let outside = move |kb: &mut Kb, query: u32, key: u32, length: u32| {
            let (half, last, window) = (kb.cu(a.window / 2), kb.cu(length - a.window), kb.cu(a.window));
            let back = kb.umin(query, half);
            let start = kb.sub(query, back);
            let start = kb.umin(start, last);
            // (A key before the start wraps around to a large number.)
            let from = kb.sub(key, start);
            kb.uge(from, window)
        };
        // A key's weight for a query: (row, column, score, the queries' first row and column of the picture, the
        // keys').
        let f_weight = kb.func(f32t, &[u32t, u32t, f32t, u32t, u32t, u32t, u32t], move |kb, p| {
            let (cell, side) = (kb.cu(CELL * CELL), kb.cu(CELL));
            // (The query's cell of the block, then its place in the cell.)
            let which = kb.udiv(p[0], cell);
            let before = kb.mul(which, cell);
            let i = kb.sub(p[0], before);
            let split = |kb: &mut Kb, i: u32| {
                let y = kb.udiv(i, side);
                let row = kb.mul(y, side);
                (y, kb.sub(i, row))
            };
            let ((qy, qx), (ky, kx)) = (split(kb, i), split(kb, p[1]));
            let further = kb.mul(which, side);
            let qx = kb.add(qx, further);
            let (qy, qx, ky, kx) = (kb.add(qy, p[3]), kb.add(qx, p[4]), kb.add(ky, p[5]), kb.add(kx, p[6]));
            let (off_y, off_x) = (outside(kb, qy, ky, a.down), outside(kb, qx, kx, a.across));
            let off = kb.or(off_y, off_x);
            let (scale, zero) = (kb.cf(a.scale), kb.cf(0.0));
            let score = kb.fmul(p[2], scale);
            let score = if a.shift != 0.0 {
                let shift = kb.cf(a.shift);
                kb.fsub(score, shift)
            } else {
                score
            };
            let weight = kb.exp(score);
            let weight = kb.nearest(elem, weight);
            kb.fselect(off, zero, weight)
        });

        // The block of queries: its cells' place, the first of the cells its windows touch, the head.
        let ([held_down, held_across], [walk_down, walk_across]) = (a.cells_held(), a.walk());
        let (block, head) = (kb.workgroup_id(0), kb.workgroup_id(1));
        let (blocks, cells, side) = (kb.cu(held_across / a.cells), kb.cu(a.cells), kb.cu(CELL));
        let cy = kb.udiv(block, blocks);
        let before = kb.mul(cy, blocks);
        let cx = kb.sub(block, before);
        let cx = kb.mul(cx, cells);
        let reach = (a.window / 2).div_ceil(CELL);
        let first = |kb: &mut Kb, at: u32, length: u32, held: u32, walk: u32| {
            let (reach, last) = (kb.cu(reach), kb.cu(((length - a.window) / CELL).min(held - walk)));
            let back = kb.umin(at, reach);
            let at = kb.sub(at, back);
            kb.umin(at, last)
        };
        let ky = first(&mut kb, cy, a.down, held_down, walk_down);
        let kx = first(&mut kb, cx, a.across, held_across, walk_across);
        let (qy, qx) = (kb.mul(cy, side), kb.mul(cx, side));

        let (stride, dim, rows_u, keys_u) = (kb.cu(a.stride), kb.cu(a.dim), kb.cu(rows), kb.cu(keys));
        let head_off = kb.mul(head, dim);
        let q0 = kb.mul(block, rows_u);
        let place = |kb: &mut Kb, row: u32, at: u32| {
            let (row, at) = (kb.mul(row, stride), kb.cu(at));
            let at = kb.add(row, at);
            kb.add(at, head_off)
        };
        let q_at = place(&mut kb, q0, a.q_at);
        let queries = kb.coop_load(t_q, q, q_at, stride, Layout::RowMajor);
        let zero = kb.cf(0.0);
        let (total, sums) = (kb.var(t_n), kb.var(t_o));
        let init = kb.coop_const(t_n, zero);
        kb.set(total, init);
        let init = kb.coop_const(t_o, zero);
        kb.set(sums, init);
        let no_scores = kb.coop_zero(t_s);
        let (from, one, end) = (kb.cu(0), kb.cu(1), kb.cu(walk_down * walk_across));
        let (wide, held) = (kb.cu(walk_across), kb.cu(held_across));
        kb.for_range(from, end, one, |kb, i| {
            let y = kb.udiv(i, wide);
            let before = kb.mul(y, wide);
            let x = kb.sub(i, before);
            let (y, x) = (kb.add(ky, y), kb.add(kx, x));
            let cell = kb.mul(y, held);
            let cell = kb.add(cell, x);
            let k0 = kb.mul(cell, keys_u);
            let (k_at, v_at) = (place(kb, k0, a.k_at), place(kb, k0, a.v_at));
            let (ky, kx) = (kb.mul(y, side), kb.mul(x, side));
            let keys = kb.coop_load(t_k, k, k_at, stride, Layout::ColumnMajor);
            let scores = kb.coop_mul_add(t_s, queries, keys, no_scores);
            let weights = kb.coop_map(t_s, scores, f_weight, &[qy, qx, ky, kx]);
            let block_total = kb.coop_reduce_rows(t_n, weights, f_add);
            let t = kb.get(total);
            let t = kb.coop_fadd(t_n, t, block_total);
            kb.set(total, t);
            let weights = kb.coop_to_operand(t_p, weights);
            let values = kb.coop_load(t_v, v, v_at, stride, Layout::RowMajor);
            let s = kb.get(sums);
            let s = kb.coop_mul_add(t_o, weights, values, s);
            kb.set(sums, s);
        });

        let t = kb.get(total);
        let t = if a.narrow == a.dim { t } else { kb.coop_reduce_rows(t_o, t, f_max) };
        let s = kb.get(sums);
        let s = kb.coop_map(t_o, s, f_div, &[t]);
        let s = if a.elem == Elem::F32 { s } else { kb.coop_convert(t_out, s) };
        let out_stride = kb.cu(a.out_stride);
        let at = kb.mul(q0, out_stride);
        let at = kb.add(at, head_off);
        kb.coop_store(s, o, at, out_stride, Layout::RowMajor);
        let kernel = kb.finish();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let kernel = Kernel { matrix: Some(Box::new(crate::Matrix::Nearby(*self))), ..kernel };
        kernel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn over(down: u32, across: u32, cells: u32) -> Nearby {
        Nearby {
            heads: 20,
            dim: 128,
            down,
            across,
            window: 31,
            cells,
            elem: Elem::Bf16,
            scale: 128f32.powf(-0.5),
            shift: 0.0,
            stride: 7680,
            q_at: 0,
            k_at: 2560,
            v_at: 5120,
            out_stride: 2560,
            threads: 128 * cells,
            narrow: 32,
        }
    }

    #[test]
    fn a_walk_touches_every_token_of_every_window() {
        for cells in [1, 2] {
            for (down, across) in [(31, 31), (34, 40), (40, 34), (41, 97), (64, 64), (128, 33)] {
                let a = over(down, across, cells);
                let ([hd, ha], [wd, wa]) = (a.cells_held(), a.walk());
                for (length, held, walk, step) in [(down, hd, wd, 1), (across, ha, wa, cells)] {
                    for at in (0..held).step_by(step as usize) {
                        let first = Nearby::first(at, length, held, 31, walk);
                        assert!(first + walk <= held);
                        for query in (at * CELL..(at + step) * CELL).filter(|q| *q < length) {
                            let start = query.max(15).min(length - 16) - 15;
                            assert!(first * CELL <= start && start + 31 <= (first + walk) * CELL, "{down} x {across}, {cells}: {query}");
                        }
                    }
                }
                let order = a.order();
                assert_eq!(order.len() as u32, a.tokens());
                assert_eq!(order.iter().flatten().count() as u32, down * across);
            }
        }
        assert_eq!((over(128, 128, 2).tokens(), over(128, 128, 2).groups()), (128 * 128, [128, 20, 1]));
    }

    #[test]
    fn it_assembles() {
        let k = over(40, 34, 2).kernel();
        assert_eq!((k.words[0], k.buffers), (0x0723_0203, 4));
        assert!(k.needs.coop2 && k.needs.bf16);
    }
}
