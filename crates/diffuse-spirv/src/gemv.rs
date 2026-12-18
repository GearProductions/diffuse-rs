//! A product of a weight and one token's row: what a language model does for each token it writes. The weight is
//! read once and used once, so the kernel's speed is the memory's: each thread reads 16 bytes at a time (eight bf16
//! numbers), the threads of a subgroup side by side, and several rows' reads are in flight at once.

use crate::delta::transposed_sum;
use crate::{Elem, Kb, Kernel};

/// Threads of a workgroup: one subgroup.
const THREADS: u32 = 32;

/// `out[r] = W[r] · x` for the `n` rows of a bf16 weight of `k` columns (rows one after another, as files hold
/// them), `x` one row of `k` bf16 numbers. A workgroup makes `rows` outputs; each thread reads `ahead` times 16
/// bytes of each of them in turn. Buffers: the weight (its first row at number `w_at`), `x` (at `x_at`), the result
/// (at `out_at`, of `out`). With `plus` the result is added to what the buffer holds there (a residual stream). With
/// `pair`, row `r`'s product is `silu(W[r] · x) * (W[pair + r] · x)` (a gated MLP's two halves in one weight).
#[derive(Clone, Copy, Debug)]
pub struct Gemv {
    pub n: u32,
    pub k: u32,
    pub rows: u32,
    pub ahead: u32,
    pub w_at: u32,
    pub x_at: u32,
    pub out_at: u32,
    pub out: Elem,
    pub plus: bool,
    pub pair: Option<u32>,
}

impl Gemv {
    /// The usual shape: 4 rows a workgroup (2 for a gated pair), two reads ahead when `k` allows.
    pub fn new(n: u32, k: u32, out: Elem) -> Gemv {
        let ahead = if k.is_multiple_of(THREADS * 8 * 2) { 2 } else { 1 };
        Gemv { n, k, rows: 4, ahead, w_at: 0, x_at: 0, out_at: 0, out, plus: false, pair: None }
    }

    pub fn groups(&self) -> [u32; 3] {
        [self.n.div_ceil(self.rows), 1, 1]
    }

    /// The bytes of weight it reads.
    pub fn bytes(&self) -> f64 {
        self.n as f64 * self.k as f64 * 2.0 * if self.pair.is_some() { 2.0 } else { 1.0 }
    }

    pub fn kernel(&self) -> Kernel {
        let g = *self;
        let dots = if g.pair.is_some() { 2 } else { 1 };
        let count = g.rows * dots;
        assert!(count.is_power_of_two() && count <= THREADS, "rows (twice for a pair) are a power of two to 32");
        assert!(g.k.is_multiple_of(THREADS * 8 * g.ahead), "k is a multiple of 256 numbers a read ahead");
        assert!(g.w_at.is_multiple_of(8) && g.x_at.is_multiple_of(8), "the weight and x start on 16 bytes");
        let mut kb = Kb::new(THREADS);
        let w = kb.storage_quads(true);
        let x = kb.storage_quads(true);
        let out = kb.storage(g.out, !g.plus);
        let f32t = kb.ty(Elem::F32);
        let (group, me) = (kb.workgroup_id(0), kb.local_index());
        let rows = kb.cu(g.rows);
        let first = kb.mul(group, rows);
        let last = kb.cu(g.n - 1);
        // Each product's first quad: the rows past the last are the last again (computed, not written).
        let quads_a_row = kb.cu(g.k / 8);
        let w_base = kb.cu(g.w_at / 8);
        let mut bases = Vec::with_capacity(count as usize);
        for d in 0..dots {
            for j in 0..g.rows {
                let j = kb.cu(j);
                let r = kb.add(first, j);
                let r = kb.umin(r, last);
                let r = if d == 1 {
                    let pair = kb.cu(g.pair.unwrap());
                    kb.add(r, pair)
                } else {
                    r
                };
                let at = kb.mul(r, quads_a_row);
                bases.push(kb.add(at, w_base));
            }
        }
        let sums: Vec<crate::Var> = (0..count).map(|_| kb.var(f32t)).collect();
        let zero = kb.cf(0.0);
        for s in &sums {
            kb.set(*s, zero);
        }
        let x_base = kb.cu(g.x_at / 8);
        let (from, to, step) = (kb.cu(0), kb.cu(g.k / 8), kb.cu(THREADS * g.ahead));
        kb.for_range(from, to, step, |kb, c| {
            // Every read of the step first, then the arithmetic.
            let places: Vec<u32> = (0..g.ahead)
                .map(|a| {
                    let a = kb.cu(a * THREADS);
                    let q = kb.add(c, a);
                    kb.add(q, me)
                })
                .collect();
            let xs: Vec<[u32; 4]> = places
                .iter()
                .map(|q| {
                    let at = kb.add(x_base, *q);
                    kb.load_quad(x, at)
                })
                .collect();
            let ws: Vec<Vec<[u32; 4]>> = bases
                .iter()
                .map(|base| {
                    places
                        .iter()
                        .map(|q| {
                            let at = kb.add(*base, *q);
                            kb.load_quad(w, at)
                        })
                        .collect()
                })
                .collect();
            let xs: Vec<Vec<u32>> = xs
                .iter()
                .map(|quad| {
                    quad.iter()
                        .flat_map(|word| {
                            let (lo, hi) = kb.bf16_pair(*word);
                            [lo, hi]
                        })
                        .collect()
                })
                .collect();
            for (s, row) in sums.iter().zip(&ws) {
                let mut sum = kb.get(*s);
                for (quad, xv) in row.iter().zip(&xs) {
                    for (i, word) in quad.iter().enumerate() {
                        let (lo, hi) = kb.bf16_pair(*word);
                        let a = kb.fmul(lo, xv[2 * i]);
                        let b = kb.fmul(hi, xv[2 * i + 1]);
                        let ab = kb.fadd(a, b);
                        sum = kb.fadd(sum, ab);
                    }
                }
                kb.set(*s, sum);
            }
        });
        let values: Vec<u32> = sums.iter().map(|s| kb.get(*s)).collect();
        let sum = transposed_sum(&mut kb, me, values);
        // This thread's product, and whether it writes it: the first thread of each product's lanes.
        let span = THREADS / count;
        let span_u = kb.cu(span);
        let which = kb.udiv(me, span_u);
        let lane_in = kb.cu(span - 1);
        let lane_in = kb.band(me, lane_in);
        let zero_u = kb.cu(0);
        let leads = kb.ueq(lane_in, zero_u);
        let value = if g.pair.is_some() {
            // The up half's sum, from the lanes `rows` products further.
            let by = kb.cu(g.rows * span);
            let from = kb.add(me, by);
            let mask = kb.cu(THREADS - 1);
            let from = kb.band(from, mask);
            let up = kb.subgroup_from(sum, from);
            let gate = kb.silu(sum);
            kb.fmul(gate, up)
        } else {
            sum
        };
        let row = kb.add(first, which);
        let n = kb.cu(g.n);
        let inside = kb.ult(row, n);
        let ours = kb.ult(which, rows);
        let writes = kb.and(leads, inside);
        let writes = kb.and(writes, ours);
        let out_at = kb.cu(g.out_at);
        kb.if_(writes, |kb| {
            let at = kb.add(out_at, row);
            let value = if g.plus {
                let old = kb.load(out, at);
                kb.fadd(old, value)
            } else {
                value
            };
            kb.store(out, at, value);
        });
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_product_with_a_row_assembles() {
        for g in [
            Gemv::new(6144, 2048, Elem::Bf16),
            Gemv { plus: true, ..Gemv::new(2048, 6144, Elem::Bf16) },
            Gemv { rows: 2, pair: Some(6144), ..Gemv::new(6144, 2048, Elem::Bf16) },
            Gemv { rows: 1, ..Gemv::new(32801, 2048, Elem::F32) },
        ] {
            let k = g.kernel();
            assert_eq!(k.words[0], 0x0723_0203);
            assert_eq!(k.buffers, 3);
        }
        assert_eq!(Gemv::new(32801, 2048, Elem::F32).groups(), [8201, 1, 1]);
    }
}
