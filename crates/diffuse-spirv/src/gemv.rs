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
/// `pair`, row `r`'s product is `silu(W[r] · x) * (W[pair + r] · x)` (a gated MLP's two halves in one weight). With
/// `norm` (its epsilon), `x` is normed first, as a separate norm would write it: each number times the root mean
/// square's inverse times its weight (a fourth buffer, `k` f32 numbers from its start), rounded to bf16. Each
/// workgroup computes the root mean square itself, which costs less than a dispatch of its own.
///
/// With `int4` the weight is packed to 4 bits as ACE Music's runtime packs it (its `Int4Linear`): each row in
/// groups of 64 columns, a group's 32 bytes pairing column `b` (the low nibble of byte `b`) with column `b + 32`
/// (the high nibble), a nibble the number plus 8; each group's f32 scale in a last buffer (`n` rows of `k / 64`).
/// A group's products are summed, then scaled.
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
    pub norm: Option<f32>,
    pub int4: bool,
}

impl Gemv {
    /// The usual shape: 4 rows a workgroup (2 for a gated pair), two reads ahead when `k` allows.
    pub fn new(n: u32, k: u32, out: Elem) -> Gemv {
        let ahead = if k.is_multiple_of(THREADS * 8 * 2) { 2 } else { 1 };
        Gemv { n, k, rows: 4, ahead, w_at: 0, x_at: 0, out_at: 0, out, plus: false, pair: None, norm: None, int4: false }
    }

    pub fn groups(&self) -> [u32; 3] {
        [self.n.div_ceil(self.rows), 1, 1]
    }

    /// The 4-bit shape: as `new`, the reads ahead counted in 16 bytes of codes (32 numbers).
    pub fn int4(n: u32, k: u32, out: Elem) -> Gemv {
        let ahead = if k.is_multiple_of(THREADS * 32 * 2) { 2 } else { 1 };
        Gemv { ahead, int4: true, ..Gemv::new(n, k, out) }
    }

    /// The bytes of weight it reads (with a 4-bit weight's scales).
    pub fn bytes(&self) -> f64 {
        let per_row = if self.int4 { self.k as f64 / 2.0 + self.k as f64 / 64.0 * 4.0 } else { self.k as f64 * 2.0 };
        self.n as f64 * per_row * if self.pair.is_some() { 2.0 } else { 1.0 }
    }

    pub fn kernel(&self) -> Kernel {
        let g = *self;
        let dots = if g.pair.is_some() { 2 } else { 1 };
        let count = g.rows * dots;
        assert!(count.is_power_of_two() && count <= THREADS, "rows (twice for a pair) are a power of two to 32");
        let per_quad = if g.int4 { 32 } else { 8 };
        assert!(g.k.is_multiple_of(THREADS * per_quad * g.ahead), "k is a multiple of 32 quads of weight a read ahead");
        assert!(g.w_at.is_multiple_of(8) && g.x_at.is_multiple_of(8), "the weight and x start on 16 bytes");
        assert!(!g.int4 || g.w_at == 0, "a 4-bit weight starts its buffer");
        let mut kb = Kb::new(THREADS);
        let w = kb.storage_quads(true);
        let x = kb.storage_quads(true);
        let out = kb.storage(g.out, !g.plus);
        let scales = g.norm.map(|_| kb.storage_quads(true));
        let group_scales = g.int4.then(|| kb.storage(Elem::F32, true));
        let f32t = kb.ty(Elem::F32);
        let (group, me) = (kb.workgroup_id(0), kb.local_index());
        let x_base = kb.cu(g.x_at / 8);
        // The root mean square's inverse, every thread holding it.
        let inverse = g.norm.map(|eps| {
            let squares = kb.var(f32t);
            let zero = kb.cf(0.0);
            kb.set(squares, zero);
            let (from, to, step) = (kb.cu(0), kb.cu(g.k / 8), kb.cu(THREADS));
            kb.for_range(from, to, step, |kb, c| {
                let q = kb.add(c, me);
                let at = kb.add(x_base, q);
                let quad = kb.load_quad(x, at);
                let mut sum = kb.get(squares);
                for word in quad {
                    let (lo, hi) = kb.bf16_pair(word);
                    let a = kb.fmul(lo, lo);
                    let b = kb.fmul(hi, hi);
                    let ab = kb.fadd(a, b);
                    sum = kb.fadd(sum, ab);
                }
                kb.set(squares, sum);
            });
            let mine = kb.get(squares);
            let all = kb.subgroup_add(mine);
            let (count, eps) = (kb.cf(g.k as f32), kb.cf(eps));
            let mean = kb.fdiv(all, count);
            let mean = kb.fadd(mean, eps);
            kb.inv_sqrt(mean)
        });
        let rows = kb.cu(g.rows);
        let first = kb.mul(group, rows);
        let last = kb.cu(g.n - 1);
        // Each product's first quad (and with 4 bits its first scale): the rows past the last are the last again
        // (computed, not written).
        let quads_a_row = kb.cu(g.k / per_quad);
        let w_base = kb.cu(g.w_at / 8);
        let groups_a_row = kb.cu(g.k / 64);
        let mut scale_bases = Vec::with_capacity(count as usize);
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
                if g.int4 {
                    scale_bases.push(kb.mul(r, groups_a_row));
                }
            }
        }
        let sums: Vec<crate::Var> = (0..count).map(|_| kb.var(f32t)).collect();
        let zero = kb.cf(0.0);
        for s in &sums {
            kb.set(*s, zero);
        }
        let (from, to, step) = (kb.cu(0), kb.cu(g.k / per_quad), kb.cu(THREADS * g.ahead));
        if g.int4 {
            let group_scales = group_scales.expect("made for 4 bits");
            kb.for_range(from, to, step, |kb, c| {
                let places: Vec<u32> = (0..g.ahead)
                    .map(|a| {
                        let a = kb.cu(a * THREADS);
                        let q = kb.add(c, a);
                        kb.add(q, me)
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
                // A quad of codes is half a group: its group, and the two runs of 16 columns its nibbles hold.
                let one = kb.cu(1);
                let groups: Vec<u32> = places.iter().map(|q| kb.ushr(*q, one)).collect();
                let runs: Vec<[Vec<u32>; 2]> = places
                    .iter()
                    .zip(&groups)
                    .map(|(q, group)| {
                        let half = kb.band(*q, one);
                        let eight = kb.cu(8);
                        let two = kb.cu(2);
                        let first = kb.mul(*group, eight);
                        let by = kb.mul(half, two);
                        let low = kb.add(first, by);
                        [0u32, 4].map(|run| {
                            let mut values = Vec::with_capacity(16);
                            for part in 0..2 {
                                let at = kb.cu(run + part);
                                let xq = kb.add(low, at);
                                let at = kb.add(x_base, xq);
                                let quad = kb.load_quad(x, at);
                                let mut eight_values: Vec<u32> = quad
                                    .iter()
                                    .flat_map(|word| {
                                        let (lo, hi) = kb.bf16_pair(*word);
                                        [lo, hi]
                                    })
                                    .collect();
                                if let (Some(by), Some(scales)) = (inverse, scales) {
                                    let two = kb.cu(2);
                                    let at = kb.mul(xq, two);
                                    let next = kb.add(at, one);
                                    let mut words = kb.load_quad(scales, at).to_vec();
                                    words.extend(kb.load_quad(scales, next));
                                    eight_values = eight_values
                                        .into_iter()
                                        .zip(words)
                                        .map(|(v, w)| {
                                            let w = kb.as_float(w);
                                            let v = kb.fmul(v, by);
                                            let v = kb.fmul(v, w);
                                            kb.round_bf16(v)
                                        })
                                        .collect();
                                }
                                values.extend(eight_values);
                            }
                            values
                        })
                    })
                    .collect();
                // A nibble as a float less 8, exactly: the bits of 2^23 + nibble, less 2^23 + 8.
                let (mantissa, offset, nibble) = (kb.cu(0x4B00_0000), kb.cf(8_388_616.0), kb.cu(0xF));
                for ((s, row), scale_base) in sums.iter().zip(&ws).zip(&scale_bases) {
                    let mut sum = kb.get(*s);
                    for ((quad, run), group) in row.iter().zip(&runs).zip(&groups) {
                        let mut part = kb.cf(0.0);
                        for (i, word) in quad.iter().enumerate() {
                            for j in 0..4u32 {
                                for (r, values) in run.iter().enumerate() {
                                    let by = kb.cu(8 * j + 4 * r as u32);
                                    let code = kb.ushr(*word, by);
                                    let code = kb.band(code, nibble);
                                    let code = kb.bor(code, mantissa);
                                    let code = kb.as_float(code);
                                    let code = kb.fsub(code, offset);
                                    let product = kb.fmul(code, values[4 * i + j as usize]);
                                    part = kb.fadd(part, product);
                                }
                            }
                        }
                        let at = kb.add(*scale_base, *group);
                        let scale = kb.load(group_scales, at);
                        let scaled = kb.fmul(part, scale);
                        sum = kb.fadd(sum, scaled);
                    }
                    kb.set(*s, sum);
                }
            });
        }
        if !g.int4 {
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
                // The norm's weights of those numbers: two quads of f32 for each quad of x.
                let weights: Vec<Vec<u32>> = match scales {
                    Some(scales) => places
                        .iter()
                        .map(|q| {
                            let two = kb.cu(2);
                            let at = kb.mul(*q, two);
                            let one = kb.cu(1);
                            let next = kb.add(at, one);
                            let mut words = kb.load_quad(scales, at).to_vec();
                            words.extend(kb.load_quad(scales, next));
                            words.into_iter().map(|w| kb.as_float(w)).collect()
                        })
                        .collect(),
                    None => Vec::new(),
                };
                let xs: Vec<Vec<u32>> = xs
                    .iter()
                    .enumerate()
                    .map(|(p, quad)| {
                        let values: Vec<u32> = quad
                            .iter()
                            .flat_map(|word| {
                                let (lo, hi) = kb.bf16_pair(*word);
                                [lo, hi]
                            })
                            .collect();
                        match inverse {
                            Some(by) => values
                                .into_iter()
                                .enumerate()
                                .map(|(i, v)| {
                                    let v = kb.fmul(v, by);
                                    let v = kb.fmul(v, weights[p][i]);
                                    kb.round_bf16(v)
                                })
                                .collect(),
                            None => values,
                        }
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
        }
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

/// A weight of rows of `k` numbers packed to 4 bits as `Gemv::int4` reads it, as ACE Music's runtime packs it
/// (`Int4Linear._scales` and `_pack`): each group of 64 numbers scaled by its largest magnitude over 7 (at least
/// 1e-8 over 7), each number rounded to the nearest of -8 to 7 (ties to even) and stored plus 8. The codes (`k / 2`
/// bytes a row) and the scales (`k / 64` a row), on `threads` threads.
pub fn pack_int4(weights: &[f32], k: usize, threads: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(weights.len().is_multiple_of(k), "whole rows");
    pack_int4_with(weights.len() / k, k, threads, |r, row| row.copy_from_slice(&weights[r * k..][..k]))
}

/// The same of rows of bf16 numbers (as files hold them), each row its own slice of `2 k` bytes: what a model's
/// loader packs, without the whole weight in floats first.
pub fn pack_int4_bf16(rows: &[&[u8]], k: usize, threads: usize) -> (Vec<u8>, Vec<f32>) {
    pack_int4_with(rows.len(), k, threads, |r, row| {
        for (v, b) in row.iter_mut().zip(rows[r].as_chunks::<2>().0) {
            *v = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16);
        }
    })
}

/// The packing of `rows` rows, `row(r, numbers)` filling row `r`'s numbers.
fn pack_int4_with(rows: usize, k: usize, threads: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> (Vec<u8>, Vec<f32>) {
    assert!(k.is_multiple_of(64), "rows of a multiple of 64 numbers");
    let (mut codes, mut scales) = (vec![0u8; rows * k / 2], vec![0f32; rows * k / 64]);
    let per = rows.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (part, (c, sc)) in codes.chunks_mut(per * k / 2).zip(scales.chunks_mut(per * k / 64)).enumerate() {
            let row = &row;
            s.spawn(move || {
                let mut numbers = vec![0f32; k];
                for (i, (c, sc)) in c.chunks_mut(k / 2).zip(sc.chunks_mut(k / 64)).enumerate() {
                    row(part * per + i, &mut numbers);
                    for ((block, out), scale) in numbers.chunks(64).zip(c.chunks_mut(32)).zip(sc.iter_mut()) {
                        *scale = block.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-8) / 7.0;
                        let code = |v: f32| ((v / *scale).round_ties_even().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        for (b, byte) in out.iter_mut().enumerate() {
                            *byte = code(block[b]) | (code(block[b + 32]) << 4);
                        }
                    }
                }
            });
        }
    });
    (codes, scales)
}

/// A 4-bit weight (`pack_int4`'s layout) as bf16 rows again, each number `(code - 8) * scale` rounded: what ACE
/// Music's runtime multiplies a prompt's rows by. Buffers: the codes (from their start), the scales, the rows.
#[derive(Clone, Copy, Debug)]
pub struct Unpack4 {
    pub n: u32,
    pub k: u32,
}

impl Unpack4 {
    pub fn groups(&self) -> [u32; 3] {
        [(self.n * self.k / 32).div_ceil(THREADS), 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let u = *self;
        assert!(u.k.is_multiple_of(64), "rows of a multiple of 64 numbers");
        let mut kb = Kb::new(THREADS);
        let codes = kb.storage_quads(true);
        let scales = kb.storage(Elem::F32, true);
        let out = kb.storage_quads(false);
        let (group, me) = (kb.workgroup_id(0), kb.local_index());
        let threads = kb.cu(THREADS);
        let at = kb.mul(group, threads);
        let quad = kb.add(at, me);
        let all = kb.cu(u.n * u.k / 32);
        let inside = kb.ult(quad, all);
        kb.if_(inside, |kb| {
            let a_row = kb.cu(u.k / 32);
            let row = kb.udiv(quad, a_row);
            let first = kb.mul(row, a_row);
            let q = kb.sub(quad, first);
            let one = kb.cu(1);
            let g = kb.ushr(q, one);
            let half = kb.band(q, one);
            let groups = kb.cu(u.k / 64);
            let at = kb.mul(row, groups);
            let at = kb.add(at, g);
            let scale = kb.load(scales, at);
            let words = kb.load_quad(codes, quad);
            let (mantissa, offset, nibble) = (kb.cu(0x4B00_0000), kb.cf(8_388_616.0), kb.cu(0xF));
            // The 16 numbers of each run (low nibbles, high nibbles), in column order.
            let runs: [Vec<u32>; 2] = [0u32, 4].map(|shift| {
                let mut values = Vec::with_capacity(16);
                for word in words {
                    for j in 0..4u32 {
                        let by = kb.cu(8 * j + shift);
                        let code = kb.ushr(word, by);
                        let code = kb.band(code, nibble);
                        let code = kb.bor(code, mantissa);
                        let code = kb.as_float(code);
                        let code = kb.fsub(code, offset);
                        let v = kb.fmul(code, scale);
                        let v = kb.round_bf16(v);
                        values.push(kb.bits(v));
                    }
                }
                values
            });
            // Two bf16 numbers a word (the first in its low half), four words a quad.
            let (sixteen, eight, two) = (kb.cu(16), kb.cu(8), kb.cu(2));
            let quads_a_row = kb.cu(u.k / 8);
            let base = kb.mul(row, quads_a_row);
            let by = kb.mul(g, eight);
            let base = kb.add(base, by);
            let by = kb.mul(half, two);
            let base = kb.add(base, by);
            for (r, values) in runs.iter().enumerate() {
                for part in 0..2 {
                    let words: [u32; 4] = std::array::from_fn(|i| {
                        let low = kb.ushr(values[part * 8 + 2 * i], sixteen);
                        kb.bor(low, values[part * 8 + 2 * i + 1])
                    });
                    let by = kb.cu(4 * r as u32 + part as u32);
                    let at = kb.add(base, by);
                    kb.store_quad(out, at, words);
                }
            }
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
        let normed = Gemv { rows: 2, pair: Some(6144), norm: Some(1e-6), ..Gemv::new(6144, 2048, Elem::Bf16) };
        assert_eq!(normed.kernel().buffers, 4);
        for g in [Gemv::int4(8224, 2048, Elem::Bf16), Gemv { plus: true, ..Gemv::int4(2048, 6144, Elem::Bf16) }] {
            assert_eq!(g.kernel().buffers, 4);
        }
        let normed = Gemv { rows: 2, pair: Some(6144), norm: Some(1e-6), ..Gemv::int4(6144, 2048, Elem::Bf16) };
        assert_eq!(normed.kernel().buffers, 5);
        assert_eq!(Unpack4 { n: 12288, k: 2048 }.kernel().buffers, 3);
        // The makers' packing: a group's largest magnitude is 7, ties go to even, column b pairs with b + 32.
        let mut row: Vec<f32> = (0..64).map(|i| i as f32 / 63.0 - 0.5).collect();
        row[0] = 0.7;
        row[32] = 0.25;
        let (codes, scales) = pack_int4(&row, 64, 2);
        assert_eq!((codes.len(), scales.len(), scales[0]), (32, 1, 0.1));
        assert_eq!((codes[0] & 0xF, codes[0] >> 4), (15, 10));
        assert_eq!(pack_int4(&[0.0; 64], 64, 1).1[0], 1e-8 / 7.0);
        // From bf16 rows, the same.
        let rows: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0).collect();
        let bytes: Vec<u8> = rows.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let sliced: Vec<&[u8]> = bytes.chunks(128).collect();
        assert_eq!(pack_int4_bf16(&sliced, 64, 3), pack_int4(&rows, 64, 2));
        assert_eq!(Gemv::new(32801, 2048, Elem::F32).groups(), [8201, 1, 1]);
    }
}
