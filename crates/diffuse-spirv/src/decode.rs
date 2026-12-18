//! The kernels a language model needs to write its tokens one at a time, beside the products (`gemv`) and the
//! layers' own (`rows`, `delta`): the token's row of the table, its keys and values put in the cache, attention of
//! one query over the cache, and the boundary of a looped model.
//!
//! Where the token is and which it is are not built into the kernels: they read a small buffer of unsigned
//! integers, the token's id then its place (counted from the prompt's first token), so that one plan writes every
//! token of a stage.

use crate::delta::transposed_sum;
use crate::{Elem, Kb, Kernel};

/// Threads of a workgroup here: one subgroup.
const THREADS: u32 = 32;

/// Tokens' rows of a table: `tokens` rows of `width` numbers. Buffers: the table, the ids (unsigned integers: the
/// tokens' own, or with `step` the step's buffer, whose first number is the token), the rows.
#[derive(Clone, Copy, Debug)]
pub struct Embed {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub step: bool,
}

impl Embed {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(!n.step || n.tokens == 1, "a step is one token");
        let mut kb = Kb::new(THREADS);
        let table = kb.storage(n.elem, true);
        let ids = kb.storage(Elem::U32, true);
        let out = kb.storage(n.elem, false);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step) = (kb.cu(n.width), kb.cu(THREADS));
        let id = kb.load_u32(ids, token);
        let from = kb.mul(id, width);
        let to = kb.mul(token, width);
        kb.for_range(me, width, step, |kb, i| {
            let (a, b) = (kb.add(from, i), kb.add(to, i));
            let v = kb.load(table, a);
            kb.store(out, b, v);
        });
        kb.finish()
    }
}

/// Rows put in place: `tokens` rows of `width` numbers from `src_at` of rows of `src_stride` to rows of `width`,
/// the first at row 0 or, with `position`, at the step's place. Buffers: the rows, where they go, (the step's).
/// A token's keys and values into the cache.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub tokens: u32,
    pub width: u32,
    pub src_stride: u32,
    pub src_at: u32,
    pub elem: Elem,
    pub position: bool,
}

impl Place {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let src = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let step_buf = n.position.then(|| kb.storage(Elem::U32, true));
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, stride, at, step) = (kb.cu(n.width), kb.cu(n.src_stride), kb.cu(n.src_at), kb.cu(THREADS));
        let from = kb.mul(token, stride);
        let from = kb.add(from, at);
        let row = match step_buf {
            Some(s) => {
                let one = kb.cu(1);
                let place = kb.load_u32(s, one);
                kb.add(place, token)
            }
            None => token,
        };
        let to = kb.mul(row, width);
        kb.for_range(me, width, step, |kb, i| {
            let (a, b) = (kb.add(from, i), kb.add(to, i));
            let v = kb.load(src, a);
            kb.store(out, b, v);
        });
        kb.finish()
    }
}

/// One query of `heads` heads over the cache of keys and values (`kv_heads` heads, each read by
/// `heads / kv_heads` heads of queries), its keys up to the step's place, in pieces of `chunk` keys: a workgroup a
/// piece and a head of keys, its queries' heads together (the keys and values read once for them). A thread holds 8
/// numbers of each head. Each piece leaves its own softmax's largest score, its sum and its unscaled result, which
/// `AttendMerge` puts together. Buffers: the query (bf16: `heads` x `dim` at `q_at`), the cache (bf16: rows of
/// `kv_heads * dim` keys at `k_at`, then values at `v_at`, `row` numbers a row), the step's, the pieces (floats:
/// for each piece and head, the largest score, the sum, then `dim` numbers).
#[derive(Clone, Copy, Debug)]
pub struct AttendOne {
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub q_at: u32,
    pub row: u32,
    pub k_at: u32,
    pub v_at: u32,
    pub chunk: u32,
    /// The most pieces: the cache's rows over `chunk`.
    pub chunks: u32,
    pub scale: f32,
}

impl AttendOne {
    pub fn groups(&self) -> [u32; 3] {
        [self.chunks, self.kv_heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let group = n.heads / n.kv_heads;
        assert!(n.dim == THREADS * 8, "a head of 256: eight numbers a thread");
        assert!(group.is_power_of_two() && group <= 8 && n.heads.is_multiple_of(n.kv_heads), "heads of queries a key's");
        assert!(n.q_at.is_multiple_of(8) && n.k_at.is_multiple_of(8) && n.v_at.is_multiple_of(8) && n.row.is_multiple_of(8), "quads");
        let mut kb = Kb::new(THREADS);
        let q = kb.storage_quads(true);
        let cache = kb.storage_quads(true);
        let step_buf = kb.storage(Elem::U32, true);
        let out = kb.storage(Elem::F32, false);
        let f32t = kb.ty(Elem::F32);
        let (piece, kv, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let one = kb.cu(1);
        let place = kb.load_u32(step_buf, one);
        let length = kb.add(place, one);
        let chunk = kb.cu(n.chunk);
        let start = kb.mul(piece, chunk);
        let inside = kb.ult(start, length);
        kb.if_(inside, |kb| {
            let end = kb.add(start, chunk);
            let end = kb.umin(end, length);
            let scale = kb.cf(n.scale);
            // The queries' numbers of this thread, scaled: head h's `8 me` to `8 me + 7`.
            let first_head = kb.cu(group);
            let first_head = kb.mul(kv, first_head);
            let queries: Vec<Vec<u32>> = (0..group)
                .map(|h| {
                    let h = kb.cu(h);
                    let h = kb.add(first_head, h);
                    let a_head = kb.cu(n.dim / 8);
                    let at = kb.mul(h, a_head);
                    let q_at = kb.cu(n.q_at / 8);
                    let at = kb.add(at, q_at);
                    let at = kb.add(at, me);
                    let quad = kb.load_quad(q, at);
                    quad.iter()
                        .flat_map(|w| {
                            let (lo, hi) = kb.bf16_pair(*w);
                            [kb.fmul(lo, scale), kb.fmul(hi, scale)]
                        })
                        .collect()
                })
                .collect();
            let floor = kb.cf(-1e30);
            let (zero, onef) = (kb.cf(0.0), kb.cf(1.0));
            let best: Vec<crate::Var> = (0..group).map(|_| kb.var(f32t)).collect();
            let sums: Vec<crate::Var> = (0..group).map(|_| kb.var(f32t)).collect();
            let acc: Vec<Vec<crate::Var>> = (0..group).map(|_| (0..8).map(|_| kb.var(f32t)).collect()).collect();
            for h in 0..group as usize {
                kb.set(best[h], floor);
                kb.set(sums[h], zero);
                for a in &acc[h] {
                    kb.set(*a, zero);
                }
            }
            let row_quads = kb.cu(n.row / 8);
            let head_quads = kb.cu(n.dim / 8);
            let k_head = kb.mul(kv, head_quads);
            let (k_at, v_at) = (kb.cu(n.k_at / 8), kb.cu(n.v_at / 8));
            kb.for_range(start, end, one, |kb, key| {
                let at = kb.mul(key, row_quads);
                let at = kb.add(at, k_head);
                let at = kb.add(at, me);
                let (ka, va) = (kb.add(at, k_at), kb.add(at, v_at));
                let (kq, vq) = (kb.load_quad(cache, ka), kb.load_quad(cache, va));
                let unpack = |kb: &mut Kb, quad: [u32; 4]| -> Vec<u32> {
                    quad.iter()
                        .flat_map(|w| {
                            let (lo, hi) = kb.bf16_pair(*w);
                            [lo, hi]
                        })
                        .collect()
                };
                let (k, v) = (unpack(kb, kq), unpack(kb, vq));
                let partial: Vec<u32> = queries
                    .iter()
                    .map(|qh| {
                        let mut s = kb.cf(0.0);
                        for (a, b) in qh.iter().zip(&k) {
                            let p = kb.fmul(*a, *b);
                            s = kb.fadd(s, p);
                        }
                        s
                    })
                    .collect();
                // Each head's score: summed across the threads, then given to all of them.
                let score = transposed_sum(kb, me, partial);
                let span = THREADS / group;
                for h in 0..group as usize {
                    let holder = kb.cu(h as u32 * span);
                    let s = kb.subgroup_from(score, holder);
                    let old = kb.get(best[h]);
                    let new = kb.fmax(old, s);
                    let d = kb.fsub(old, new);
                    let fade = kb.exp(d);
                    let e = kb.fsub(s, new);
                    let p = kb.exp(e);
                    let l = kb.get(sums[h]);
                    let l = kb.fmul(l, fade);
                    let l = kb.fadd(l, p);
                    kb.set(sums[h], l);
                    kb.set(best[h], new);
                    for (a, vv) in acc[h].iter().zip(&v) {
                        let x = kb.get(*a);
                        let x = kb.fmul(x, fade);
                        let pv = kb.fmul(p, *vv);
                        let x = kb.fadd(x, pv);
                        kb.set(*a, x);
                    }
                }
            });
            let _ = onef;
            // The piece's numbers: for each head, the largest score, the sum, the result.
            let heads = kb.cu(n.heads);
            let size = kb.cu(n.dim + 2);
            let zero_u = kb.cu(0);
            let lead = kb.ueq(me, zero_u);
            for h in 0..group as usize {
                let hu = kb.cu(h as u32);
                let head = kb.add(first_head, hu);
                let at = kb.mul(piece, heads);
                let at = kb.add(at, head);
                let at = kb.mul(at, size);
                let (m, l) = (kb.get(best[h]), kb.get(sums[h]));
                kb.if_(lead, |kb| {
                    kb.store(out, at, m);
                    let at1 = kb.add(at, one);
                    kb.store(out, at1, l);
                });
                let eight = kb.cu(8);
                let mine = kb.mul(me, eight);
                let two = kb.cu(2);
                let base = kb.add(at, two);
                let base = kb.add(base, mine);
                for (i, a) in acc[h].iter().enumerate() {
                    let i = kb.cu(i as u32);
                    let at = kb.add(base, i);
                    let x = kb.get(*a);
                    kb.store(out, at, x);
                }
            }
        });
        kb.finish()
    }
}

/// The pieces of `AttendOne` put together: for each head, each piece's result scaled by how its largest score
/// stands to the largest of all, divided by the sum of all. Buffers: the pieces, the step's, the result (`heads`
/// x `dim` of `elem`).
#[derive(Clone, Copy, Debug)]
pub struct AttendMerge {
    pub heads: u32,
    pub dim: u32,
    pub chunk: u32,
    pub elem: Elem,
}

impl AttendMerge {
    pub fn groups(&self) -> [u32; 3] {
        [self.heads, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.dim.is_multiple_of(THREADS), "a head's numbers shared evenly");
        let per = n.dim / THREADS;
        let mut kb = Kb::new(THREADS);
        let pieces = kb.storage(Elem::F32, true);
        let step_buf = kb.storage(Elem::U32, true);
        let out = kb.storage(n.elem, false);
        let f32t = kb.ty(Elem::F32);
        let (head, me) = (kb.workgroup_id(0), kb.local_index());
        let one = kb.cu(1);
        let place = kb.load_u32(step_buf, one);
        let length = kb.add(place, one);
        let chunk = kb.cu(n.chunk);
        let count = kb.add(length, chunk);
        let count = kb.sub(count, one);
        let count = kb.udiv(count, chunk);
        let (heads, size) = (kb.cu(n.heads), kb.cu(n.dim + 2));
        let at_of = |kb: &mut Kb, c: u32| -> u32 {
            let at = kb.mul(c, heads);
            let at = kb.add(at, head);
            kb.mul(at, size)
        };
        let best = kb.var(f32t);
        let floor = kb.cf(-1e30);
        kb.set(best, floor);
        let zero_u = kb.cu(0);
        kb.for_range(zero_u, count, one, |kb, c| {
            let at = at_of(kb, c);
            let m = kb.load(pieces, at);
            let b = kb.get(best);
            let b = kb.fmax(b, m);
            kb.set(best, b);
        });
        let top = kb.get(best);
        let zero = kb.cf(0.0);
        let total = kb.var(f32t);
        kb.set(total, zero);
        let acc: Vec<crate::Var> = (0..per).map(|_| kb.var(f32t)).collect();
        for a in &acc {
            kb.set(*a, zero);
        }
        kb.for_range(zero_u, count, one, |kb, c| {
            let at = at_of(kb, c);
            let m = kb.load(pieces, at);
            let at1 = kb.add(at, one);
            let l = kb.load(pieces, at1);
            let d = kb.fsub(m, top);
            let w = kb.exp(d);
            let t = kb.get(total);
            let wl = kb.fmul(w, l);
            let t = kb.fadd(t, wl);
            kb.set(total, t);
            let two = kb.cu(2);
            let base = kb.add(at, two);
            for (i, a) in acc.iter().enumerate() {
                let i = kb.cu(i as u32 * THREADS);
                let i = kb.add(i, me);
                let i = kb.add(base, i);
                let x = kb.load(pieces, i);
                let x = kb.fmul(w, x);
                let y = kb.get(*a);
                let y = kb.fadd(y, x);
                kb.set(*a, y);
            }
        });
        let t = kb.get(total);
        let dim = kb.cu(n.dim);
        let base = kb.mul(head, dim);
        for (i, a) in acc.iter().enumerate() {
            let i = kb.cu(i as u32 * THREADS);
            let i = kb.add(i, me);
            let at = kb.add(base, i);
            let y = kb.get(*a);
            let y = kb.fdiv(y, t);
            kb.store(out, at, y);
        }
        kb.finish()
    }
}

/// The boundary in front of a looped model's repeated layers (ACE Music's "orthoinj"). A visit's layers start
/// from a state `s` and the write `w` (the stream before the loop, through a learnt product, times a learnt
/// scale): `r = s * decay`, less its part along `w`, plus `w`. The first visit's state is a learnt-free table's row
/// at the token's place, and it makes the write (its buffer holds the product, which becomes the write); the second's
/// is the stream the first left, and it reads the write. In bf16 where the makers' code rounds: `s * decay`, the
/// state less its part, the sum. Buffers: the stream (`tokens` x `width`, of `elem`, replaced), the write (the
/// same), the constants (floats: `width` decays, then `width` scales), and for the first visit the table (rows of
/// `width`, of `elem`) and, with `position`, the step's.
#[derive(Clone, Copy, Debug)]
pub struct Inject {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub first: bool,
    pub position: bool,
    pub eps: f32,
}

impl Inject {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.width.is_multiple_of(THREADS), "a row's numbers shared evenly");
        assert!(n.elem == Elem::Bf16, "the makers' rounding is bf16's");
        let per = n.width / THREADS;
        let mut kb = Kb::new(THREADS);
        let stream = kb.storage(n.elem, false);
        let write = kb.storage(n.elem, false);
        let consts = kb.storage(Elem::F32, true);
        let table = n.first.then(|| kb.storage(n.elem, true));
        let step_buf = (n.first && n.position).then(|| kb.storage(Elem::U32, true));
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let width = kb.cu(n.width);
        let row = kb.mul(token, width);
        let place = match step_buf {
            Some(s) => {
                let one = kb.cu(1);
                let p = kb.load_u32(s, one);
                kb.add(p, token)
            }
            None => token,
        };
        let table_row = kb.mul(place, width);
        let index: Vec<u32> = (0..per)
            .map(|i| {
                let i = kb.cu(i * THREADS);
                kb.add(i, me)
            })
            .collect();
        let mut rs = Vec::with_capacity(per as usize);
        let mut ws = Vec::with_capacity(per as usize);
        for i in &index {
            let at = kb.add(row, *i);
            let w = kb.load(write, at);
            let w = if n.first {
                let scale_at = kb.add(width, *i);
                let scale = kb.load(consts, scale_at);
                let w = kb.fmul(w, scale);
                let w = kb.round_bf16(w);
                kb.store(write, at, w);
                w
            } else {
                w
            };
            let s = match table {
                Some(t) => {
                    let tat = kb.add(table_row, *i);
                    kb.load(t, tat)
                }
                None => kb.load(stream, at),
            };
            let decay = kb.load(consts, *i);
            let r = kb.fmul(s, decay);
            rs.push(kb.round_bf16(r));
            ws.push(w);
        }
        let (mut rw, mut ww) = (kb.cf(0.0), kb.cf(0.0));
        for (r, w) in rs.iter().zip(&ws) {
            let a = kb.fmul(*r, *w);
            rw = kb.fadd(rw, a);
            let b = kb.fmul(*w, *w);
            ww = kb.fadd(ww, b);
        }
        let rw = kb.subgroup_add(rw);
        let ww = kb.subgroup_add(ww);
        let eps = kb.cf(n.eps);
        let ww = kb.fadd(ww, eps);
        let c = kb.fdiv(rw, ww);
        for ((r, w), i) in rs.iter().zip(&ws).zip(&index) {
            let cw = kb.fmul(c, *w);
            let r = kb.fsub(*r, cw);
            let r = kb.round_bf16(r);
            let v = kb.fadd(r, *w);
            let at = kb.add(row, *i);
            kb.store(stream, at, v);
        }
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_decoding_kernels_assemble() {
        let kernels = [
            Embed { tokens: 1, width: 2048, elem: Elem::Bf16, step: true }.kernel(),
            Place { tokens: 300, width: 1024, src_stride: 5120, src_at: 4096, elem: Elem::Bf16, position: false }.kernel(),
            Place { tokens: 1, width: 1024, src_stride: 5120, src_at: 4096, elem: Elem::Bf16, position: true }.kernel(),
            AttendOne { heads: 8, kv_heads: 2, dim: 256, q_at: 0, row: 1024, k_at: 0, v_at: 512, chunk: 64, chunks: 64, scale: 0.0625 }.kernel(),
            AttendMerge { heads: 8, dim: 256, chunk: 64, elem: Elem::Bf16 }.kernel(),
            Inject { tokens: 300, width: 2048, elem: Elem::Bf16, first: true, position: false, eps: 1e-6 }.kernel(),
            Inject { tokens: 1, width: 2048, elem: Elem::Bf16, first: true, position: true, eps: 1e-6 }.kernel(),
            Inject { tokens: 1, width: 2048, elem: Elem::Bf16, first: false, position: true, eps: 1e-6 }.kernel(),
        ];
        let buffers: Vec<u32> = kernels.iter().map(|k| k.buffers).collect();
        assert_eq!(buffers, [3, 2, 3, 4, 3, 4, 5, 3]);
    }
}
