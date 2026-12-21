//! Attention inside windows of a video (`diffuse_cuda::window`: what it computes, its table), and the small kernels
//! around it: queries and keys normed and turned by their places, channels spread into frames and pixels, noise, and
//! pixels as bytes. All of LTX-2.5's diffusion decoder.
//!
//! The attention's SPIR-V form, for the cards whose driver takes no PTX of matrix products (NVIDIA's before Ampere, and
//! others' with matrices of 16 x 16 a subgroup and functions of their elements): a subgroup holds a brick of queries,
//! 4 frames by `brick` rows by as many columns as leave their windows' union 16 keys wide. Such a run of 16 keys is a
//! tile of the keys' buffer read in one load, so only the queries go through shared memory. Each score outside its
//! query's own window gets no weight.

use crate::{CoopUse, Elem, Kb, Kernel, Layout, Ptx, Scope};
use diffuse_cuda::window::QT;

pub use diffuse_cuda::window::{DIM, HEAD, NONE, Window};

/// Threads of a workgroup here: a subgroup.
const THREADS: u32 = 32;
/// Keys of a run.
const RUN: u32 = 16;

/// An attention inside windows. The scores' scale and the base-2 logarithm of e are in the queries (`Turn::times`).
#[derive(Clone, Copy, Debug)]
pub struct WindowAttention {
    pub window: Window,
    /// Rows of queries of a subgroup's brick: 4 frames of so many rows of `17 - kw` columns, a multiple of 16 in all.
    pub brick: u32,
}

/// A group of the table: up to four query frames, each with the frame its result goes to, and the key frames with
/// which of the queries see them (bit `i` for query `i`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Group {
    pub queries: Vec<(u32, u32)>,
    pub keys: Vec<(u32, u32)>,
}

impl Group {
    /// The group's row, for a table of `entries` key frames at most.
    pub fn numbers(&self, entries: u32) -> Vec<u32> {
        assert!(self.queries.len() <= QT as usize && self.keys.len() <= entries as usize, "a group of the table: {self:?}");
        let mut row = vec![0u32; (HEAD + 2 * entries) as usize];
        row[..2 * QT as usize].fill(NONE);
        for (i, &(from, to)) in self.queries.iter().enumerate() {
            (row[i], row[QT as usize + i]) = (from, to);
        }
        row[2 * QT as usize] = self.keys.len() as u32;
        for (i, &(frame, seen)) in self.keys.iter().enumerate() {
            let at = HEAD as usize + 2 * i;
            (row[at], row[at + 1]) = (frame, seen);
        }
        row
    }
}

impl WindowAttention {
    fn across(&self) -> u32 {
        RUN + 1 - self.window.kw
    }

    pub fn groups(&self) -> [u32; 3] {
        let w = self.window;
        [w.groups * w.cols.div_ceil(self.across()), w.rows.div_ceil(self.brick), w.heads]
    }

    /// Buffers: the queries, the keys and values, the table, the results, then the shifts when `window.shifts`. The keys'
    /// buffer goes on for 16 rows past its last frame (read when a frame is narrower than a run; they must hold numbers).
    pub fn kernel(&self) -> Kernel {
        let p = self.window;
        let ptx = Ptx { text: p.ptx(), entry: "window".into(), groups: p.grid(), threads: p.threads(), shared: p.shared() };
        Kernel {
            ptx: Some(ptx),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            matrix: Some(Box::new(crate::Matrix::Window(*self))),
            ..self.spirv()
        }
    }

    fn spirv(&self) -> Kernel {
        let p = self.window;
        let (bh, bw) = (self.brick, self.across());
        let (area, queries) = (bh * bw, QT * bh * bw);
        assert!(queries.is_multiple_of(16) && p.q_stride.is_multiple_of(2) && p.out_stride.is_multiple_of(2), "a brick of whole tiles: {self:?}");
        let tiles = queries / 16;
        let (kh, kw) = if p.shifted { (p.kh.min(p.rows), p.kw.min(p.cols)) } else { (p.kh, p.kw) };
        let mut kb = Kb::new(THREADS);
        let q = kb.storage(Elem::U32, true);
        let kv = kb.storage(Elem::Bf16, true);
        let table = kb.storage(Elem::U32, true);
        let out = kb.storage(Elem::U32, false);
        let shifts = p.shifts.then(|| kb.storage(Elem::F32, true));
        let words = DIM / 2;
        let shared = kb.shared(queries * words);
        let s = Scope::Subgroup;
        let (t_q, t_k) = (kb.coop_ty(Elem::Bf16, 16, 16, CoopUse::A, s), kb.coop_ty(Elem::Bf16, 16, RUN, CoopUse::B, s));
        let (t_p, t_v) = (kb.coop_ty(Elem::Bf16, 16, RUN, CoopUse::A, s), kb.coop_ty(Elem::Bf16, RUN, 16, CoopUse::B, s));
        let t_s = kb.coop_ty(Elem::F32, 16, 16, CoopUse::Acc, s);
        let t_out = kb.coop_ty(Elem::Bf16, 16, 16, CoopUse::Acc, s);
        let (f32t, u32t) = (kb.ty(Elem::F32), kb.ty(Elem::U32));

        // Where the window of row (or column) `at` starts, of `len`: moved inward, or as it falls (then maybe under 0, as
        // unsigned numbers wrap: a key's distance from it is right all the same).
        let shifted = p.shifted;
        let start = move |kb: &mut Kb, at: u32, len: u32, k: u32, full: u32| {
            let half = kb.cu(full / 2);
            if !shifted {
                return kb.sub(at, half);
            }
            let under = kb.ult(at, half);
            let (from, none, most) = (kb.sub(at, half), kb.cu(0), kb.cu(len - k));
            let from = kb.uselect(under, none, from);
            kb.umin(from, most)
        };
        // A weight: `2^(score - shift)` for a key the query sees, else nothing. (Row, column, score, the tile's first
        // query, the frame's bits, the keys' row, their first column, the brick's first row and column; with shifts, the
        // group's four query frames and the head.)
        let mut params = vec![u32t, u32t, f32t, u32t, u32t, u32t, u32t, u32t, u32t];
        if p.shifts {
            params.extend([u32t; 5]);
        }
        let weight = kb.func(f32t, &params, move |kb, a| {
            let query = kb.add(a[3], a[0]);
            let (n_area, n_bw, one) = (kb.cu(area), kb.cu(bw), kb.cu(1));
            let (t, rest) = (kb.udiv(query, n_area), kb.umod(query, n_area));
            let (dh, dw) = (kb.udiv(rest, n_bw), kb.umod(rest, n_bw));
            let (h, w) = (kb.add(a[7], dh), kb.add(a[8], dw));
            let bit = kb.ushr(a[4], t);
            let bit = kb.band(bit, one);
            let in_time = kb.ueq(bit, one);
            let (n_kh, n_kw, n_cols) = (kb.cu(kh), kb.cu(kw), kb.cu(p.cols));
            let from = start(kb, h, p.rows, kh, p.kh);
            let away = kb.sub(a[5], from);
            let in_rows = kb.ult(away, n_kh);
            let col = kb.add(a[6], a[1]);
            let from = start(kb, w, p.cols, kw, p.kw);
            let away = kb.sub(col, from);
            let (in_cols, inside) = (kb.ult(away, n_kw), kb.ult(col, n_cols));
            let (seen, across) = (kb.and(in_time, in_rows), kb.and(in_cols, inside));
            let seen = kb.and(seen, across);
            let mut score = a[2];
            if let Some(shifts) = shifts {
                let mut frame = a[9];
                for (i, &f) in a[10..13].iter().enumerate() {
                    let i = kb.cu(i as u32 + 1);
                    let this = kb.ueq(t, i);
                    frame = kb.uselect(this, f, frame);
                }
                // (A query past the volume's end has any shift.)
                let (n_rows, last_h, last_w, heads) = (kb.cu(p.rows), kb.cu(p.rows - 1), kb.cu(p.cols - 1), kb.cu(p.heads));
                let (h, w) = (kb.umin(h, last_h), kb.umin(w, last_w));
                let at = kb.mul(frame, n_rows);
                let at = kb.add(at, h);
                let at = kb.mul(at, n_cols);
                let at = kb.add(at, w);
                let at = kb.mul(at, heads);
                let at = kb.add(at, a[13]);
                let by = kb.load(shifts, at);
                score = kb.fsub(score, by);
            }
            let (weight, zero) = (kb.exp2(score), kb.cf(0.0));
            let weight = kb.nearest(Elem::Bf16, weight);
            kb.fselect(seen, weight, zero)
        });
        let add = kb.func(f32t, &[f32t, f32t], |kb, a| kb.fadd(a[0], a[1]));
        // A result: a sum over its weights' (nothing over nothing is nothing).
        let mean = kb.func(f32t, &[u32t, u32t, f32t, f32t], |kb, a| {
            let least = kb.cf(f32::MIN_POSITIVE);
            let total = kb.fmax(a[3], least);
            let v = kb.fdiv(a[2], total);
            kb.nearest(Elem::Bf16, v)
        });

        let (wx, wy, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.workgroup_id(2), kb.local_index());
        let (n_groups, n_bh, n_bw) = (kb.cu(p.groups), kb.cu(bh), kb.cu(bw));
        let (group, across) = (kb.umod(wx, n_groups), kb.udiv(wx, n_groups));
        let (h0, w0) = (kb.mul(wy, n_bh), kb.mul(across, n_bw));
        let row = kb.cu(p.row());
        let row = kb.mul(group, row);
        let (zero, one, n_words) = (kb.cu(0), kb.cu(1), kb.cu(words));
        let (n_rows, n_cols, last_h, last_w) = (kb.cu(p.rows), kb.cu(p.cols), kb.cu(p.rows - 1), kb.cu(p.cols - 1));
        let table_at = |kb: &mut Kb, i: u32| {
            let i = kb.cu(i);
            let at = kb.add(row, i);
            kb.load_u32(table, at)
        };
        let none = kb.cu(NONE);
        // The queries' frames and their results', the volume's first for one that is none (read, never written).
        let (mut from, mut to, mut there) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..QT {
            let (f, t) = (table_at(&mut kb, i), table_at(&mut kb, QT + i));
            let some = kb.une(f, none);
            from.push(kb.uselect(some, f, zero));
            to.push(kb.uselect(some, t, zero));
            there.push(some);
        }
        let token = move |kb: &mut Kb, frame: u32, h: u32, w: u32| {
            let at = kb.mul(frame, n_rows);
            let at = kb.add(at, h);
            let at = kb.mul(at, n_cols);
            kb.add(at, w)
        };
        // A query's row and column, held to the volume, and whether it is in it.
        let place = |kb: &mut Kb, i: u32| {
            let (dh, dw) = (kb.cu(i / bw), kb.cu(i % bw));
            let (h, w) = (kb.add(h0, dh), kb.add(w0, dw));
            let (a, b) = (kb.ult(h, n_rows), kb.ult(w, n_cols));
            let inside = kb.and(a, b);
            (kb.umin(h, last_h), kb.umin(w, last_w), inside)
        };
        let head_words = kb.mul(head, n_words);
        for i in 0..queries {
            let (h, w, _) = place(&mut kb, i % area);
            let at = token(&mut kb, from[(i / area) as usize], h, w);
            let (stride, first, to) = (kb.cu(p.q_stride / 2), kb.cu(p.q_at / 2), kb.cu(i * words));
            let at = kb.mul(at, stride);
            let at = kb.add(at, first);
            let at = kb.add(at, head_words);
            let at = kb.add(at, me);
            let v = kb.load_u32(q, at);
            let to = kb.add(to, me);
            kb.store_shared(shared, to, v);
        }
        kb.barrier();
        let held: Vec<Vec<u32>> = (0..tiles)
            .map(|n| {
                (0..DIM / 16)
                    .map(|kk| {
                        let at = kb.cu(n * 16 * words + kk * 8);
                        kb.coop_load_shared(t_q, shared, at, n_words)
                    })
                    .collect()
            })
            .collect();
        let nothing = kb.coop_zero(t_s);
        // (Each tile's: its weights' sum, then its results' sums, 16 numbers of the head each.)
        let each = 1 + DIM as usize / 16;
        let sums: Vec<_> = (0..tiles as usize * each).map(|_| kb.var(t_s)).collect();
        for &v in &sums {
            kb.set(v, nothing);
        }
        // The keys' rows: the windows' union, from the first query's window; a run's first column, moved inward so that
        // the run stays inside the frame.
        let first_row = start(&mut kb, h0, p.rows, kh, p.kh);
        let half = kb.cu(p.kw / 2);
        let under = kb.ult(w0, half);
        let first_col = kb.sub(w0, half);
        let first_col = kb.uselect(under, zero, first_col);
        let most = kb.cu(p.cols.saturating_sub(RUN));
        let first_col = kb.umin(first_col, most);
        let count = table_at(&mut kb, 2 * QT);
        let (kv_stride, head_at) = (kb.cu(p.kv_stride), kb.cu(DIM));
        let head_at = kb.mul(head, head_at);
        let union = kb.cu(bh + p.kh - 1);
        let from_frames = from.clone();
        kb.for_range(zero, count, one, |kb, e| {
            let (two, first) = (kb.cu(2), kb.cu(HEAD));
            let at = kb.mul(e, two);
            let at = kb.add(at, first);
            let at = kb.add(at, row);
            let frame = kb.load_u32(table, at);
            let at = kb.add(at, one);
            let bits = kb.load_u32(table, at);
            kb.for_range(zero, union, one, |kb, r| {
                let key_row = kb.add(first_row, r);
                let inside = kb.ult(key_row, n_rows);
                kb.if_(inside, |kb| {
                    let at = token(kb, frame, key_row, first_col);
                    let at = kb.mul(at, kv_stride);
                    let at = kb.add(at, head_at);
                    let part = |kb: &mut Kb, first: u32, kk: u32| {
                        let first = kb.cu(first + kk * 16);
                        kb.add(at, first)
                    };
                    let keys: Vec<u32> = (0..DIM / 16)
                        .map(|kk| {
                            let at = part(kb, p.k_at, kk);
                            kb.coop_load(t_k, kv, at, kv_stride, Layout::ColumnMajor)
                        })
                        .collect();
                    let values: Vec<u32> = (0..DIM / 16)
                        .map(|kk| {
                            let at = part(kb, p.v_at, kk);
                            kb.coop_load(t_v, kv, at, kv_stride, Layout::RowMajor)
                        })
                        .collect();
                    for (n, mine) in sums.chunks(each).enumerate() {
                        let mut scores = nothing;
                        for (q, k) in held[n].iter().zip(&keys) {
                            scores = kb.coop_mul_add(t_s, *q, *k, scores);
                        }
                        let first = kb.cu(16 * n as u32);
                        let mut extras = vec![first, bits, key_row, first_col, h0, w0];
                        if p.shifts {
                            extras.extend(&from_frames);
                            extras.push(head);
                        }
                        let weights = kb.coop_map(t_s, scores, weight, &extras);
                        let total = kb.get(mine[0]);
                        let total = kb.coop_fadd(t_s, total, weights);
                        kb.set(mine[0], total);
                        let weights = kb.coop_to_operand(t_p, weights);
                        for (v, sum) in values.iter().zip(&mine[1..]) {
                            let so_far = kb.get(*sum);
                            let so_far = kb.coop_mul_add(t_s, weights, *v, so_far);
                            kb.set(*sum, so_far);
                        }
                    }
                });
            });
        });
        for (n, mine) in sums.chunks(each).enumerate() {
            let total = kb.get(mine[0]);
            let total = kb.coop_reduce_rows(t_s, total, add);
            for (kk, sum) in mine[1..].iter().enumerate() {
                let sum = kb.get(*sum);
                let result = kb.coop_map(t_s, sum, mean, &[total]);
                let result = kb.coop_convert(t_out, result);
                let at = kb.cu(n as u32 * 16 * words + kk as u32 * 8);
                kb.coop_store_shared(result, shared, at, n_words);
            }
        }
        kb.barrier();
        for i in 0..queries {
            let frame = (i / area) as usize;
            let (h, w, inside) = place(&mut kb, i % area);
            let write = kb.and(inside, there[frame]);
            let at = token(&mut kb, to[frame], h, w);
            kb.if_(write, |kb| {
                let (stride, first, held) = (kb.cu(p.out_stride / 2), kb.cu(p.out_at / 2), kb.cu(i * words));
                let at = kb.mul(at, stride);
                let at = kb.add(at, first);
                let at = kb.add(at, head_words);
                let at = kb.add(at, me);
                let held = kb.add(held, me);
                let v = kb.load_shared(shared, held);
                kb.store_u32(out, at, v);
            });
        }
        kb.finish()
    }
}

/// Queries or keys made ready for `WindowAttention`, in place: each head's `DIM` numbers divided by their root mean
/// square, multiplied by learnt weights and by `times`, then turned pair by pair (each number with its neighbour) by
/// the token's place: the first 16 numbers by its frame, the next 24 by its row, the last 24 by its column.
/// A workgroup a token, dispatched by column, row and frame. Buffers: the rows, the weights (`DIM`), the frames' turns
/// (8 pairs of cosine and sine a frame, floats), the rows' turns then the columns' (12 pairs each), and with `shift` the
/// queries' shifts (`heads` floats a token).
#[derive(Clone, Copy, Debug)]
pub struct Turn {
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
    pub heads: u32,
    pub stride: u32,
    pub at: u32,
    pub eps: f32,
    pub times: f32,
    /// Some(key, held): a query's scores are at most its length times `key`, the largest a key's can be; what of that
    /// bound passes `held` (in powers of two) is the query's shift.
    pub shift: Option<(f32, f32)>,
}

impl Turn {
    /// Pairs of a head's numbers turned by the frame, by the row and by the column.
    pub const PAIRS: [u32; 3] = [8, 12, 12];

    pub fn groups(&self) -> [u32; 3] {
        [self.cols, self.rows, self.frames]
    }

    pub fn kernel(&self) -> Kernel {
        let t = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(Elem::Bf16, false);
        let weights = kb.storage(Elem::Bf16, true);
        let (times, places) = (kb.storage(Elem::F32, true), kb.storage(Elem::F32, true));
        let shifts = t.shift.map(|b| (b, kb.storage(Elem::F32, false)));
        let (w, h, f, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.workgroup_id(2), kb.local_index());
        let (n_rows, n_cols, zero, one, two) = (kb.cu(t.rows), kb.cu(t.cols), kb.cu(0), kb.cu(1), kb.cu(2));
        let token = kb.mul(f, n_rows);
        let token = kb.add(token, h);
        let token = kb.mul(token, n_cols);
        let token = kb.add(token, w);
        // The thread's pair: where its cosine and sine are, of a frame's turns and of a row's or a column's. (Both are
        // read, and one kept: a thread turned by the frame reads a row's first.)
        let [pt, ph, pw] = Self::PAIRS;
        let (seven, first_h, first_w) = (kb.cu(pt - 1), kb.cu(pt), kb.cu(pt + ph));
        let (in_time, in_rows) = (kb.ult(me, first_h), kb.ult(me, first_w));
        let n = kb.cu(pt * 2);
        let at_t = kb.mul(f, n);
        let pair = kb.umin(me, seven);
        let pair = kb.mul(pair, two);
        let at_t = kb.add(at_t, pair);
        let (a_row, a_col, columns) = (kb.cu(ph * 2), kb.cu(pw * 2), kb.cu(t.rows * ph * 2));
        let row = kb.mul(h, a_row);
        let col = kb.mul(w, a_col);
        let col = kb.add(columns, col);
        let (of_row, of_col) = (kb.sub(me, first_h), kb.sub(me, first_w));
        let of_row = kb.uselect(in_time, zero, of_row);
        let (line, pair) = (kb.uselect(in_rows, row, col), kb.uselect(in_rows, of_row, of_col));
        let pair = kb.mul(pair, two);
        let line = kb.add(line, pair);
        let turn = |kb: &mut Kb, further: u32| {
            let by = kb.cu(further);
            let (a, b) = (kb.add(at_t, by), kb.add(line, by));
            let (a, b) = (kb.load(times, a), kb.load(places, b));
            kb.fselect(in_time, a, b)
        };
        let (c, s) = (turn(&mut kb, 0), turn(&mut kb, 1));
        let first = kb.mul(me, two);
        let second = kb.add(first, one);
        let (w0, w1) = (kb.load(weights, first), kb.load(weights, second));
        let stride = kb.cu(t.stride);
        let base = kb.mul(token, stride);
        let start = kb.cu(t.at);
        let base = kb.add(base, start);
        for head in 0..t.heads {
            let off = kb.cu(head * DIM);
            let row = kb.add(base, off);
            let (a0, a1) = (kb.add(row, first), kb.add(row, second));
            let (x0, x1) = (kb.load(x, a0), kb.load(x, a1));
            let (s0, s1) = (kb.fmul(x0, x0), kb.fmul(x1, x1));
            let mine = kb.fadd(s0, s1);
            let all = kb.subgroup_add(mine);
            let (count, eps, by) = (kb.cf(1.0 / DIM as f32), kb.cf(t.eps), kb.cf(t.times));
            let mean = kb.fmul(all, count);
            let mean = kb.fadd(mean, eps);
            let inverse = kb.inv_sqrt(mean);
            let by = kb.fmul(inverse, by);
            let (x0, x1) = (kb.fmul(x0, by), kb.fmul(x1, by));
            let (x0, x1) = (kb.fmul(x0, w0), kb.fmul(x1, w1));
            if let Some(((key, held), shifts)) = shifts {
                let (s0, s1) = (kb.fmul(x0, x0), kb.fmul(x1, x1));
                let mine = kb.fadd(s0, s1);
                let all = kb.subgroup_add(mine);
                let length = kb.sqrt(all);
                let (key, held, none) = (kb.cf(key), kb.cf(held), kb.cf(0.0));
                let bound = kb.fmul(length, key);
                let over = kb.fsub(bound, held);
                let over = kb.fmax(over, none);
                let chosen = kb.ueq(me, zero);
                let (heads, head) = (kb.cu(t.heads), kb.cu(head));
                let at = kb.mul(token, heads);
                let at = kb.add(at, head);
                kb.if_(chosen, |kb| kb.store(shifts, at, over));
            }
            let (a, b) = (kb.fmul(x0, c), kb.fmul(x1, s));
            let y0 = kb.fsub(a, b);
            let (a, b) = (kb.fmul(x0, s), kb.fmul(x1, c));
            let y1 = kb.fadd(a, b);
            kb.store(x, a0, y0);
            kb.store(x, a1, y1);
        }
        kb.finish()
    }

    /// The turns of places along one of the three axes (0 the frames, 1 the rows, 2 the columns): for each, its pairs of
    /// cosine and sine, the angles in floats as the makers compute them.
    pub fn turns(axis: usize, places: &[f32]) -> Vec<f32> {
        let numbers = 2 * Self::PAIRS[axis];
        let inverse: Vec<f32> = (0..Self::PAIRS[axis]).map(|i| (1.0 / 10000f64.powf((2 * i) as f64 / numbers as f64)) as f32).collect();
        places.iter().flat_map(|p| inverse.iter().flat_map(move |i| [(p * i).cos(), (p * i).sin()])).collect()
    }
}

/// A volume's tokens normed by their root mean square, times a factor a number, plus a shift a number with `shift`:
/// the opening of each half of a block. Dispatched by column, row and frame. Buffers: the tokens, the factors then the
/// shifts (floats, `width` of each), the result.
#[derive(Clone, Copy, Debug)]
pub struct Normed {
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
    pub width: u32,
    pub shift: bool,
    pub eps: f32,
}

impl Normed {
    pub fn groups(&self) -> [u32; 3] {
        [self.cols, self.rows, self.frames]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.width.is_multiple_of(THREADS), "a thread holds its share of a row: {n:?}");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(Elem::Bf16, true);
        let affine = kb.storage(Elem::F32, true);
        let out = kb.storage(Elem::Bf16, false);
        let (w, h, f, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.workgroup_id(2), kb.local_index());
        let (rows, cols, width) = (kb.cu(n.rows), kb.cu(n.cols), kb.cu(n.width));
        let token = kb.mul(f, rows);
        let token = kb.add(token, h);
        let token = kb.mul(token, cols);
        let token = kb.add(token, w);
        let base = kb.mul(token, width);
        // (All of a thread's reads are issued before the first is used.)
        let places: Vec<(u32, u32)> = (0..n.width / THREADS)
            .map(|i| {
                let i = kb.cu(i * THREADS);
                let mine = kb.add(me, i);
                (kb.add(base, mine), mine)
            })
            .collect();
        let values: Vec<u32> = places.iter().map(|(at, _)| kb.load(x, *at)).collect();
        let mut sum = kb.cf(0.0);
        for v in &values {
            let square = kb.fmul(*v, *v);
            sum = kb.fadd(sum, square);
        }
        let all = kb.subgroup_add(sum);
        let (count, eps) = (kb.cf(1.0 / n.width as f32), kb.cf(n.eps));
        let mean = kb.fmul(all, count);
        let mean = kb.fadd(mean, eps);
        let by = kb.inv_sqrt(mean);
        for (v, (at, mine)) in values.iter().zip(&places) {
            let factor = kb.load(affine, *mine);
            let v = kb.fmul(*v, by);
            let mut v = kb.fmul(v, factor);
            if n.shift {
                let of = kb.add(*mine, width);
                let shift = kb.load(affine, of);
                v = kb.fadd(v, shift);
            }
            kb.store(out, *at, v);
        }
        kb.finish()
    }
}

/// Channels spread into frames, rows and columns: a token's `time * space * space * channels` numbers, channel after
/// channel (of each, the frames, then the rows, then the columns), become as many tokens of `channels`, less the first
/// `dropped` frames. With `plus`, added to a start of the result's shape. With `planes` each source frame stands
/// alone: of its `time` frames the last is kept. Dispatched by source column, row and frame. Buffers: the wide tokens,
/// the start when `plus`, the result.
#[derive(Clone, Copy, Debug)]
pub struct Spread {
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
    pub channels: u32,
    pub time: u32,
    pub space: u32,
    pub dropped: u32,
    pub plus: bool,
    pub planes: bool,
}

impl Spread {
    pub fn groups(&self) -> [u32; 3] {
        [self.cols, self.rows, self.frames]
    }

    pub fn kernel(&self) -> Kernel {
        let d = *self;
        let mut kb = Kb::new(THREADS);
        let wide = kb.storage(Elem::Bf16, true);
        let start = d.plus.then(|| kb.storage(Elem::Bf16, true));
        let out = kb.storage(Elem::Bf16, false);
        let (w, h, f, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.workgroup_id(2), kb.local_index());
        let (rows, cols) = (kb.cu(d.rows), kb.cu(d.cols));
        let token = kb.mul(f, rows);
        let token = kb.add(token, h);
        let token = kb.mul(token, cols);
        let token = kb.add(token, w);
        let parts = d.time * d.space * d.space;
        let numbers = kb.cu(parts * d.channels);
        let base = kb.mul(token, numbers);
        let (n_parts, step, channels) = (kb.cu(parts), kb.cu(THREADS), kb.cu(d.channels));
        for i in 0..parts {
            let (t, y, x) = (i / (d.space * d.space), (i / d.space) % d.space, i % d.space);
            if d.planes && t + 1 != d.time {
                continue;
            }
            let (time, t, dropped) = if d.planes { (1, 0, 0) } else { (d.time, t, d.dropped) };
            let (time, n_t, dropped) = (kb.cu(time), kb.cu(t), kb.cu(dropped));
            let frame = kb.mul(f, time);
            let frame = kb.add(frame, n_t);
            let kept = kb.uge(frame, dropped);
            let frame = kb.sub(frame, dropped);
            let (n_rows, n_cols, space) = (kb.cu(d.rows * d.space), kb.cu(d.cols * d.space), kb.cu(d.space));
            let (y, x) = (kb.cu(y), kb.cu(x));
            let row = kb.mul(h, space);
            let row = kb.add(row, y);
            let col = kb.mul(w, space);
            let col = kb.add(col, x);
            let to = kb.mul(frame, n_rows);
            let to = kb.add(to, row);
            let to = kb.mul(to, n_cols);
            let to = kb.add(to, col);
            let to = kb.mul(to, channels);
            let part = kb.cu(i);
            kb.if_(kept, |kb| {
                kb.for_range(me, channels, step, |kb, c| {
                    let at = kb.mul(c, n_parts);
                    let at = kb.add(at, part);
                    let at = kb.add(at, base);
                    let v = kb.load(wide, at);
                    let to = kb.add(to, c);
                    let v = match start {
                        Some(start) => {
                            let s = kb.load(start, to);
                            kb.fadd(s, v)
                        }
                        None => v,
                    };
                    kb.store(out, to, v);
                });
            });
        }
        kb.finish()
    }
}

/// Gaussian noise for `frames x rows x cols` tokens of `width` numbers (a multiple of 4): bf16 of mean 0 and variance 1,
/// by Box and Muller's formula from a counter's hash (Philox, 4 x 32 bits, 10 rounds). A number depends on the seed and
/// on its token's place in the clip alone, so a tile of a clip gets the clip's own. Buffers: six unsigned integers (the
/// seed's two halves, the first token's frame, row and column in the clip, which noise of the seed this is), the noise.
#[derive(Clone, Copy, Debug)]
pub struct Noise {
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
    pub width: u32,
}

impl Noise {
    const THREADS: u32 = 256;

    pub fn groups(&self) -> [u32; 3] {
        assert!(self.width.is_multiple_of(4), "four numbers a hash");
        let all = (self.frames * self.rows * self.cols * self.width).div_ceil(4 * Self::THREADS);
        let fold = all.div_ceil(crate::gemm::MOST_GROUPS);
        [all.div_ceil(fold), fold, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let mut kb = Kb::new(Self::THREADS);
        let seed = kb.storage(Elem::U32, true);
        let out = kb.storage(Elem::Bf16, false);
        let (x, y, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (across, threads) = (kb.cu(self.groups()[0]), kb.cu(Self::THREADS));
        let at = kb.mul(y, across);
        let at = kb.add(at, x);
        let at = kb.mul(at, threads);
        let at = kb.add(at, me);
        let [mut k0, mut k1, frame, row, col, which] = [0, 1, 2, 3, 4, 5].map(|i| {
            let i = kb.cu(i);
            kb.load_u32(seed, i)
        });
        let (fours, cols, rows, high) = (kb.cu(self.width / 4), kb.cu(self.cols), kb.cu(self.rows), kb.cu(1 << 16));
        let (part, token) = (kb.umod(at, fours), kb.udiv(at, fours));
        let (x, token) = (kb.umod(token, cols), kb.udiv(token, cols));
        let (y, f) = (kb.umod(token, rows), kb.udiv(token, rows));
        let (x, y, f) = (kb.add(col, x), kb.add(row, y), kb.add(frame, f));
        let y = kb.mul(y, high);
        let mut c = [kb.add(y, x), f, part, which];
        let (w0, w1) = (kb.cu(0x9E37_79B9), kb.cu(0xBB67_AE85));
        for _ in 0..10 {
            let (h0, l0) = wide_product(&mut kb, c[0], 0xD251_1F53);
            let (h1, l1) = wide_product(&mut kb, c[2], 0xCD9E_8D57);
            let (a, b) = (kb.bxor(h1, c[1]), kb.bxor(h0, c[3]));
            c = [kb.bxor(a, k0), l1, kb.bxor(b, k1), l0];
            (k0, k1) = (kb.add(k0, w0), kb.add(k1, w1));
        }
        let (four, numbers) = (kb.cu(4), kb.cu(self.frames * self.rows * self.cols * self.width));
        let first = kb.mul(at, four);
        // A uniform number between 0 and 1, neither of them: 23 bits and a half more.
        let uniform = |kb: &mut Kb, bits: u32| {
            let nine = kb.cu(9);
            let v = kb.ushr(bits, nine);
            let v = kb.u2f(v);
            let (half, by) = (kb.cf(0.5), kb.cf(1.0 / 8_388_608.0));
            let v = kb.fadd(v, half);
            kb.fmul(v, by)
        };
        for pair in 0..2 {
            let (a, b) = (uniform(&mut kb, c[2 * pair]), uniform(&mut kb, c[2 * pair + 1]));
            let (l, minus, turn) = (kb.ln(a), kb.cf(-2.0), kb.cf(std::f32::consts::TAU));
            let r = kb.fmul(l, minus);
            let r = kb.sqrt(r);
            let angle = kb.fmul(b, turn);
            for (i, part) in [kb.cos(angle), kb.sin(angle)].into_iter().enumerate() {
                let i = kb.cu((2 * pair + i) as u32);
                let to = kb.add(first, i);
                let v = kb.fmul(r, part);
                let inside = kb.ult(to, numbers);
                kb.if_(inside, |kb| kb.store(out, to, v));
            }
        }
        kb.finish()
    }
}

/// The high and low halves of `a * by`, from products of 16 bits.
fn wide_product(kb: &mut Kb, a: u32, by: u32) -> (u32, u32) {
    let (sixteen, low) = (kb.cu(16), kb.cu(0xFFFF));
    let (a0, a1) = (kb.band(a, low), kb.ushr(a, sixteen));
    let (b0, b1, b) = (kb.cu(by & 0xFFFF), kb.cu(by >> 16), kb.cu(by));
    let (p00, p01, p10, p11) = (kb.mul(a0, b0), kb.mul(a0, b1), kb.mul(a1, b0), kb.mul(a1, b1));
    let top = kb.ushr(p00, sixteen);
    let (l01, l10) = (kb.band(p01, low), kb.band(p10, low));
    let mid = kb.add(top, l01);
    let mid = kb.add(mid, l10);
    let (h01, h10, carry) = (kb.ushr(p01, sixteen), kb.ushr(p10, sixteen), kb.ushr(mid, sixteen));
    let high = kb.add(p11, h01);
    let high = kb.add(high, h10);
    (kb.add(high, carry), kb.mul(a, b))
}

/// Frames of patches (4 x 4 pixels of 48 numbers: channel `colour * 16 + column * 4 + row`, -1 to 1) as frames of
/// bytes, red, green, blue: `(v + 1) / 2` rounded to bf16, held to 0 to 1, times 255, cut to a whole number, as the
/// makers make them. Buffers: the patches, the bytes (12 a patch's row of four pixels: three unsigned integers).
#[derive(Clone, Copy, Debug)]
pub struct PatchBytes {
    pub frames: u32,
    pub rows: u32,
    pub cols: u32,
}

impl PatchBytes {
    pub fn groups(&self) -> [u32; 3] {
        [self.cols, self.rows, self.frames]
    }

    pub fn kernel(&self) -> Kernel {
        let d = *self;
        let mut kb = Kb::new(THREADS);
        let patches = kb.storage(Elem::Bf16, true);
        let out = kb.storage(Elem::U32, false);
        let (w, h, f, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.workgroup_id(2), kb.local_index());
        let (rows, cols, twelve) = (kb.cu(d.rows), kb.cu(d.cols), kb.cu(12));
        let row = kb.mul(f, rows);
        let row = kb.add(row, h);
        let token = kb.mul(row, cols);
        let token = kb.add(token, w);
        let numbers = kb.cu(48);
        let base = kb.mul(token, numbers);
        // A thread a word: 4 rows of 3.
        let mine = kb.ult(me, twelve);
        kb.if_(mine, |kb| {
            let (three, four) = (kb.cu(3), kb.cu(4));
            let (y, word) = (kb.udiv(me, three), kb.umod(me, three));
            let first = kb.mul(word, four);
            let mut packed = kb.cu(0);
            for b in 0..4 {
                let n = kb.cu(b);
                let byte = kb.add(first, n);
                let (x, colour) = (kb.udiv(byte, three), kb.umod(byte, three));
                let (sixteen, by) = (kb.cu(16), kb.cu(8 * b));
                let at = kb.mul(colour, sixteen);
                let x = kb.mul(x, four);
                let at = kb.add(at, x);
                let at = kb.add(at, y);
                let at = kb.add(at, base);
                let (v, one, half, none, most) = (kb.load(patches, at), kb.cf(1.0), kb.cf(0.5), kb.cf(0.0), kb.cf(255.0));
                let v = kb.fadd(v, one);
                let v = kb.round_bf16(v);
                let v = kb.fmul(v, half);
                let v = kb.fmax(v, none);
                let over = kb.fgt(v, one);
                let v = kb.fselect(over, one, v);
                let v = kb.fmul(v, most);
                let v = kb.f2u(v);
                let v = kb.ushl(v, by);
                packed = kb.bor(packed, v);
            }
            // The frame's row of pixels `4 h + y`, `3 cols` words each.
            let line = kb.mul(row, four);
            let line = kb.add(line, y);
            let words = kb.mul(cols, three);
            let line = kb.mul(line, words);
            let across = kb.mul(w, three);
            let at = kb.add(line, across);
            let at = kb.add(at, word);
            kb.store_u32(out, at, packed);
        });
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decoder() -> WindowAttention {
        let window = Window {
            groups: 2,
            entries: 14,
            rows: 136,
            cols: 240,
            heads: 4,
            kh: 11,
            kw: 11,
            shifted: true,
            q_stride: 256,
            q_at: 0,
            kv_stride: 512,
            k_at: 0,
            v_at: 256,
            out_stride: 256,
            out_at: 0,
            shifts: false,
            warps: 16,
            stages: 1,
        };
        WindowAttention { window, brick: 2 }
    }

    #[test]
    fn a_subgroup_s_brick_leaves_a_run_of_sixteen_keys() {
        let a = decoder();
        // 4 frames x 2 rows x 6 columns, whose windows of 11 columns together are 16 wide.
        assert_eq!(a.groups(), [2 * 40, 68, 4]);
        let k = a.kernel();
        assert!(k.needs.coop && k.needs.coop2 && k.ptx.is_some() && k.buffers == 4);
        assert_eq!(WindowAttention { window: Window { shifts: true, ..a.window }, ..a }.kernel().buffers, 5);
    }

    #[test]
    fn a_group_of_the_table_says_which_queries_see_a_frame() {
        let g = Group { queries: vec![(8, 0), (9, 1)], keys: vec![(3, 0b01), (4, 0b11)] };
        assert_eq!(g.numbers(4), [8, 9, NONE, NONE, 0, 1, NONE, NONE, 2, 0, 0, 0, 3, 1, 4, 3, 0, 0, 0, 0]);
        assert_eq!(g.numbers(4).len() as u32, Window { entries: 4, ..decoder().window }.row());
    }

    #[test]
    fn a_place_turns_by_its_frequencies() {
        let t = Turn::turns(1, &[0.0, 2.0]);
        assert_eq!((t.len(), t[0], t[1], t[24], t[25]), (48, 1.0, 0.0, 2f32.cos(), 2f32.sin()));
        // The last of 12 pairs: 10000^(-22 / 24).
        assert!((t[47] - (2.0 * 10000f32.powf(-22.0 / 24.0)).sin()).abs() < 1e-7);
    }
}
