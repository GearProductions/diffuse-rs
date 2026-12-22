//! Attention that computes exactly only the blocks of keys that matter to a block of queries, and takes the others by
//! their mean: for long videos, where nearly all of an attention's weight is on a few places. A choice of the caller,
//! never the default: the result is near the whole attention's, not it.
//!
//! The method is Sol-Attn's (https://arxiv.org/abs/2607.24027), written from the paper, with the choice made before the
//! attention in passes of their own, whose cost is nothing at a video's sizes:
//!
//! 1. `pool`: queries, keys and values averaged over each block of `BLOCK` tokens.
//! 2. `score`: each block of queries' mean times each block of keys' mean, head by head.
//! 3. `choose`: a block of queries keeps the blocks of keys whose score is above its row's mean by `tau` standard
//!    deviations (about 10 % of them at 1.3, 16 % at 1), and its own.
//! 4. `attend`: the softmax over the keys of the kept blocks and, for each block not kept, one key: its mean, counted
//!    as many times as it has tokens (its score raised by the count's logarithm), with the mean of its values.
//!
//! The mean of a block is the better a stand-in the closer its tokens are to each other: a video's tokens are to come
//! in an order where `BLOCK` in a row are a compact piece of space and time (`compact`), which a transformer whose
//! tokens carry their places does not notice otherwise.

use crate::{CoopUse, Elem, Kb, Kernel, Layout, Scope};

/// Tokens of a block, of queries and of keys.
pub const BLOCK: u32 = 64;

/// A score no key can have (`attention::Attention`'s).
const NEVER: f32 = -1.0e30;

/// Threads of a workgroup.
const THREADS: u32 = 128;

/// An attention's sizes, its queries, keys and values in one buffer: a token's row is `stride` numbers, a head's `dim`
/// at `q_at + head * dim` of it and so on. The result is `tokens` rows of `out_stride` numbers, a head's `dim` at
/// `head * dim`. How many tokens count is read when the kernels run, from the first number of `counts`; rows after them
/// are seen by none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sparse {
    pub heads: u32,
    /// Rows of the buffers, a multiple of `BLOCK`.
    pub tokens: u32,
    pub dim: u32,
    pub elem: Elem,
    pub scale: f32,
    pub stride: u32,
    pub q_at: u32,
    pub k_at: u32,
    pub v_at: u32,
    pub out_stride: u32,
    /// Standard deviations over the mean score that a block of keys must reach to be computed exactly.
    pub tau: f32,
}

impl Sparse {
    /// The blocks of tokens, to a whole tile of the products.
    pub fn blocks(&self) -> u32 {
        (self.tokens / BLOCK).next_multiple_of(BLOCK)
    }

    /// Bytes of the means: a row a block, of a head's queries, keys and values after another, for every head.
    pub fn pooled_bytes(&self) -> u64 {
        self.blocks() as u64 * (3 * self.heads * self.dim) as u64 * self.elem.bytes() as u64
    }

    /// Words of a row of the map: a word a block of keys, then the row's count of kept blocks and the first of them. (To a
    /// multiple of 16 bytes.)
    pub fn map_stride(&self) -> u32 {
        self.blocks() + 4
    }

    /// Bytes of the map: for each head and block of queries, a row. First the scores (floats); then, of the same words,
    /// 0 for a block not kept, and for a kept one 1 and the next kept block's number (the last's: 1).
    pub fn map_bytes(&self) -> u64 {
        self.heads as u64 * self.blocks() as u64 * self.map_stride() as u64 * 4
    }

    fn check(&self) {
        assert!(self.tokens.is_multiple_of(BLOCK), "whole blocks of tokens");
        assert!(self.heads * self.dim <= self.stride && self.dim.is_multiple_of(BLOCK), "a head of whole tiles");
        assert!((3 * self.heads * self.dim).is_multiple_of(THREADS), "a whole number of workgroups a block");
    }

    pub fn pool_groups(&self) -> [u32; 3] {
        [self.blocks(), 3 * self.heads * self.dim / THREADS, 1]
    }

    /// Buffers: the queries, keys and values; the means; the counts. A block past the last token is zeros.
    pub fn pool(&self) -> Kernel {
        self.check();
        let a = *self;
        let mut kb = Kb::new(THREADS);
        let input = kb.storage(a.elem, true);
        let out = kb.storage(a.elem, false);
        let counts = kb.storage(Elem::U32, true);
        let (block, part, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let width = a.heads * a.dim;
        let (threads, size, stride, one, zero) = (kb.cu(THREADS), kb.cu(BLOCK), kb.cu(a.stride), kb.cu(1), kb.cu(0));
        let row = kb.cu(3 * width);
        // (Which of the three, and the number of it.)
        let at = kb.mul(part, threads);
        let at = kb.add(at, me);
        let w = kb.cu(width);
        let (which, number) = (kb.udiv(at, w), kb.umod(at, w));
        let (q_at, k_at, v_at) = (kb.cu(a.q_at), kb.cu(a.k_at), kb.cu(a.v_at));
        let is_q = kb.ueq(which, zero);
        let is_k = kb.ueq(which, one);
        let start = kb.uselect(is_k, k_at, v_at);
        let start = kb.uselect(is_q, q_at, start);
        let start = kb.add(start, number);
        let first = kb.mul(block, size);
        let tokens = tokens_from(&mut kb, counts, first, a.tokens);
        let f32t = kb.ty(Elem::F32);
        let sum = kb.var(f32t);
        let none = kb.cf(0.0);
        kb.set(sum, none);
        kb.for_range(zero, tokens, one, |kb, t| {
            let row = kb.add(first, t);
            let row = kb.mul(row, stride);
            let from = kb.add(row, start);
            let v = kb.load(input, from);
            let s = kb.get(sum);
            let s = kb.fadd(s, v);
            kb.set(sum, s);
        });
        let empty = kb.ueq(tokens, zero);
        let by = kb.uselect(empty, one, tokens);
        let by = kb.u2f(by);
        let s = kb.get(sum);
        let mean = kb.fdiv(s, by);
        let to = kb.mul(block, row);
        let to = kb.add(to, at);
        kb.store(out, to, mean);
        kb.finish()
    }

    pub fn score_groups(&self) -> [u32; 3] {
        [self.blocks() / BLOCK, self.heads, 1]
    }

    /// Buffers: the means; the map, as floats.
    pub fn score(&self) -> Kernel {
        self.check();
        let a = *self;
        let mut kb = Kb::new(THREADS);
        let means = kb.storage(a.elem, true);
        let map = kb.storage(Elem::F32, false);
        let w = Scope::Workgroup;
        let t_q = kb.coop_ty(a.elem, BLOCK, a.dim, CoopUse::A, w);
        let t_k = kb.coop_ty(a.elem, a.dim, BLOCK, CoopUse::B, w);
        let t_s = kb.coop_ty(Elem::F32, BLOCK, BLOCK, CoopUse::Acc, w);
        let (tile, head) = (kb.workgroup_id(0), kb.workgroup_id(1));
        let (size, dim, width) = (kb.cu(BLOCK), kb.cu(a.dim), a.heads * a.dim);
        let (stride, blocks, map_stride) = (kb.cu(3 * width), kb.cu(a.blocks()), kb.cu(self.map_stride()));
        let head_at = kb.mul(head, dim);
        let q0 = kb.mul(tile, size);
        let q_row = kb.mul(q0, stride);
        let q_row = kb.add(q_row, head_at);
        let queries = kb.coop_load(t_q, means, q_row, stride, Layout::RowMajor);
        let k_first = kb.cu(width);
        let k_first = kb.add(k_first, head_at);
        let rows = kb.mul(head, blocks);
        let rows = kb.add(rows, q0);
        let to = kb.mul(rows, map_stride);
        let none = kb.coop_zero(t_s);
        let zero = kb.cu(0);
        kb.for_range(zero, blocks, size, |kb, k0| {
            let at = kb.mul(k0, stride);
            let at = kb.add(at, k_first);
            let keys = kb.coop_load(t_k, means, at, stride, Layout::ColumnMajor);
            let scores = kb.coop_mul_add(t_s, queries, keys, none);
            let to = kb.add(to, k0);
            kb.coop_store(scores, map, to, map_stride, Layout::RowMajor);
        });
        let kernel = kb.finish();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let kernel = Kernel { matrix: Some(Box::new(crate::Matrix::SparseScores(a))), ..kernel };
        kernel
    }

    pub fn choose_groups(&self) -> [u32; 3] {
        [(self.heads * self.blocks()).div_ceil(THREADS), 1, 1]
    }

    /// Buffers: the map, as whole numbers; the counts. A thread takes a row.
    pub fn choose(&self) -> Kernel {
        self.check();
        let a = *self;
        let mut kb = Kb::new(THREADS);
        let map = kb.storage(Elem::U32, false);
        let counts = kb.storage(Elem::U32, true);
        let (group, me) = (kb.workgroup_id(0), kb.local_index());
        let (threads, zero, one) = (kb.cu(THREADS), kb.cu(0), kb.cu(1));
        let row = kb.mul(group, threads);
        let row = kb.add(row, me);
        let last = kb.cu(a.heads * a.blocks() - 1);
        let row = kb.umin(row, last);
        let (blocks, map_stride) = (kb.cu(a.blocks()), kb.cu(a.map_stride()));
        let own = kb.umod(row, blocks);
        let base = kb.mul(row, map_stride);
        // The blocks that hold a token.
        let n = kb.load_u32(counts, zero);
        let all = kb.cu(a.tokens);
        let n = kb.umin(n, all);
        let up = kb.cu(BLOCK - 1);
        let size = kb.cu(BLOCK);
        let n = kb.add(n, up);
        let n = kb.udiv(n, size);
        let f32t = kb.ty(Elem::F32);
        let (sum, squares) = (kb.var(f32t), kb.var(f32t));
        let none = kb.cf(0.0);
        kb.set(sum, none);
        kb.for_range(zero, n, one, |kb, j| {
            let at = kb.add(base, j);
            let s = kb.load_u32(map, at);
            let s = kb.as_float(s);
            let t = kb.get(sum);
            let t = kb.fadd(t, s);
            kb.set(sum, t);
        });
        // (`n` is 1 at least where it divides: a row is chosen from only if there are blocks.)
        let by = kb.ueq(n, zero);
        let by = kb.uselect(by, one, n);
        let by = kb.u2f(by);
        let s = kb.get(sum);
        let mean = kb.fdiv(s, by);
        kb.set(squares, none);
        kb.for_range(zero, n, one, |kb, j| {
            let at = kb.add(base, j);
            let s = kb.load_u32(map, at);
            let s = kb.as_float(s);
            let d = kb.fsub(s, mean);
            let d = kb.fmul(d, d);
            let t = kb.get(squares);
            let t = kb.fadd(t, d);
            kb.set(squares, t);
        });
        let s = kb.get(squares);
        let variance = kb.fdiv(s, by);
        // (The square root as `v / sqrt(v)`, of a number that is not 0.)
        let least = kb.cf(1e-30);
        let variance = kb.fmax(variance, least);
        let root = kb.inv_sqrt(variance);
        let deviation = kb.fmul(variance, root);
        let tau = kb.cf(a.tau);
        let above = kb.fmul(tau, deviation);
        let threshold = kb.fadd(mean, above);
        let u32t = kb.ty(Elem::U32);
        let (next, kept) = (kb.var(u32t), kb.var(u32t));
        kb.set(next, zero);
        kb.set(kept, zero);
        // From the last to the first, each kept block given the one kept after it.
        kb.for_range(zero, blocks, one, |kb, back| {
            let j = kb.sub(blocks, one);
            let j = kb.sub(j, back);
            let at = kb.add(base, j);
            let s = kb.load_u32(map, at);
            let s = kb.as_float(s);
            let high = kb.fgt(s, threshold);
            let mine = kb.ueq(j, own);
            let keep = kb.or(high, mine);
            let there = kb.ult(j, n);
            let keep = kb.and(keep, there);
            let after = kb.get(next);
            let word = kb.add(after, one);
            let word = kb.uselect(keep, word, zero);
            kb.store_u32(map, at, word);
            let now = kb.uselect(keep, j, after);
            kb.set(next, now);
            let count = kb.get(kept);
            let more = kb.add(count, one);
            let count = kb.uselect(keep, more, count);
            kb.set(kept, count);
        });
        let at = kb.add(base, blocks);
        let count = kb.get(kept);
        kb.store_u32(map, at, count);
        let at = kb.add(at, one);
        let first = kb.get(next);
        kb.store_u32(map, at, first);
        kb.finish()
    }

    pub fn attend_groups(&self) -> [u32; 3] {
        [self.tokens / BLOCK, self.heads, 1]
    }

    /// Buffers: the queries, keys and values; the means; the map, as whole numbers; the counts; the result.
    pub fn attend(&self) -> Kernel {
        self.check();
        let a = *self;
        let mut kb = Kb::new(THREADS);
        let input = kb.storage(a.elem, true);
        let means = kb.storage(a.elem, true);
        let map = kb.storage(Elem::U32, true);
        let counts = kb.storage(Elem::U32, true);
        let out = kb.storage(a.elem, false);
        let w = Scope::Workgroup;
        let t_q = kb.coop_ty(a.elem, BLOCK, a.dim, CoopUse::A, w);
        let t_k = kb.coop_ty(a.elem, a.dim, BLOCK, CoopUse::B, w);
        let t_s = kb.coop_ty(Elem::F32, BLOCK, BLOCK, CoopUse::Acc, w);
        let t_p = kb.coop_ty(a.elem, BLOCK, BLOCK, CoopUse::A, w);
        let t_v = kb.coop_ty(a.elem, BLOCK, a.dim, CoopUse::B, w);
        let t_o = kb.coop_ty(Elem::F32, BLOCK, a.dim, CoopUse::Acc, w);
        let t_out = kb.coop_ty(a.elem, BLOCK, a.dim, CoopUse::Acc, w);
        let (f32t, u32t) = (kb.ty(Elem::F32), kb.ty(Elem::U32));
        let f_max = kb.func(f32t, &[f32t, f32t], |kb, p| kb.fmax(p[0], p[1]));
        let f_add = kb.func(f32t, &[f32t, f32t], |kb, p| kb.fadd(p[0], p[1]));
        let f_max_el = kb.func(f32t, &[u32t, u32t, f32t, f32t], |kb, p| kb.fmax(p[2], p[3]));
        let f_exp_less = kb.func(f32t, &[u32t, u32t, f32t, f32t], |kb, p| {
            let d = kb.fsub(p[2], p[3]);
            kb.exp(d)
        });
        let elem = a.elem;
        let f_weight_less = kb.func(f32t, &[u32t, u32t, f32t, f32t], move |kb, p| {
            let d = kb.fsub(p[2], p[3]);
            let weight = kb.exp(d);
            kb.nearest(elem, weight)
        });
        let f_div = kb.func(f32t, &[u32t, u32t, f32t, f32t], move |kb, p| {
            let v = kb.fdiv(p[2], p[3]);
            kb.nearest(elem, v)
        });
        let scale = a.scale;
        // A key's score (row, column, score, the block's first key, the tokens).
        let f_score = kb.func(f32t, &[u32t, u32t, f32t, u32t, u32t], move |kb, p| {
            let key = kb.add(p[1], p[3]);
            let past = kb.uge(key, p[4]);
            let (never, by) = (kb.cf(NEVER), kb.cf(scale));
            let s = kb.fmul(p[2], by);
            kb.fselect(past, never, s)
        });
        // A block's, by its mean (row, column, score, the tile's first block, the tokens, the map's row): of a block not
        // kept, raised by the logarithm of its tokens.
        let f_mean = kb.func(f32t, &[u32t, u32t, f32t, u32t, u32t, u32t], move |kb, p| {
            let block = kb.add(p[1], p[3]);
            let (size, zero, one) = (kb.cu(BLOCK), kb.cu(0), kb.cu(1));
            let first = kb.mul(block, size);
            let past = kb.uge(first, p[4]);
            let left = kb.sub(p[4], first);
            let left = kb.umin(left, size);
            let left = kb.uselect(past, one, left);
            let left = kb.u2f(left);
            let raise = kb.ln(left);
            let at = kb.add(p[5], block);
            let word = kb.load_u32(map, at);
            let kept = kb.une(word, zero);
            let gone = kb.or(past, kept);
            let (never, by) = (kb.cf(NEVER), kb.cf(scale));
            let s = kb.fmul(p[2], by);
            let s = kb.fadd(s, raise);
            kb.fselect(gone, never, s)
        });

        let (block, head) = (kb.workgroup_id(0), kb.workgroup_id(1));
        let (size, dim, stride, zero, one) = (kb.cu(BLOCK), kb.cu(a.dim), kb.cu(a.stride), kb.cu(0), kb.cu(1));
        let width = a.heads * a.dim;
        let n = kb.load_u32(counts, zero);
        let all = kb.cu(a.tokens);
        let n = kb.umin(n, all);
        let head_at = kb.mul(head, dim);
        let q0 = kb.mul(block, size);
        let q_row = kb.mul(q0, stride);
        let q_first = kb.cu(a.q_at);
        let q_row = kb.add(q_row, q_first);
        let q_row = kb.add(q_row, head_at);
        let queries = kb.coop_load(t_q, input, q_row, stride, Layout::RowMajor);
        let (blocks, map_stride) = (kb.cu(a.blocks()), kb.cu(a.map_stride()));
        let row = kb.mul(head, blocks);
        let row = kb.add(row, block);
        let row = kb.mul(row, map_stride);

        let (largest, total, sums) = (kb.var(t_s), kb.var(t_s), kb.var(t_o));
        let (never, none) = (kb.cf(NEVER), kb.cf(0.0));
        let start = kb.coop_const(t_s, never);
        kb.set(largest, start);
        let start = kb.coop_const(t_s, none);
        kb.set(total, start);
        let start = kb.coop_const(t_o, none);
        kb.set(sums, start);
        // A tile of scores and its values into the sums (`attention::Attention`'s, unbounded).
        let take = move |kb: &mut Kb, scores: u32, values: u32| {
            let here = kb.coop_reduce_rows(t_s, scores, f_max);
            let before = kb.get(largest);
            let now = kb.coop_map(t_s, before, f_max_el, &[here]);
            kb.set(largest, now);
            let shrink = kb.coop_map(t_s, before, f_exp_less, &[now]);
            let weights = kb.coop_map(t_s, scores, f_weight_less, &[now]);
            let here = kb.coop_reduce_rows(t_s, weights, f_add);
            let t = kb.get(total);
            let t = kb.coop_fmul(t_s, t, shrink);
            let t = kb.coop_fadd(t_s, t, here);
            kb.set(total, t);
            let shrink = if a.dim == BLOCK { shrink } else { kb.coop_reduce_rows(t_o, shrink, f_max) };
            let s = kb.get(sums);
            let s = kb.coop_fmul(t_o, s, shrink);
            let weights = kb.coop_to_operand(t_p, weights);
            let s = kb.coop_mul_add(t_o, weights, values, s);
            kb.set(sums, s);
        };
        let no_scores = kb.coop_zero(t_s);
        // The kept blocks, one after another.
        let count_at = kb.add(row, blocks);
        let count = kb.load_u32(map, count_at);
        let first_at = kb.add(count_at, one);
        let first = kb.load_u32(map, first_at);
        let at = kb.var(u32t);
        kb.set(at, first);
        let (k_first, v_first) = (kb.cu(a.k_at), kb.cu(a.v_at));
        kb.for_range(zero, count, one, |kb, _| {
            let block = kb.get(at);
            let word = kb.add(row, block);
            let word = kb.load_u32(map, word);
            let next = kb.sub(word, one);
            kb.set(at, next);
            let k0 = kb.mul(block, size);
            let from = kb.mul(k0, stride);
            let from = kb.add(from, head_at);
            let (k_from, v_from) = (kb.add(from, k_first), kb.add(from, v_first));
            let keys = kb.coop_load(t_k, input, k_from, stride, Layout::ColumnMajor);
            let scores = kb.coop_mul_add(t_s, queries, keys, no_scores);
            let scores = kb.coop_map(t_s, scores, f_score, &[k0, n]);
            let values = kb.coop_load(t_v, input, v_from, stride, Layout::RowMajor);
            take(kb, scores, values);
        });
        // The others, by their means.
        let mean_stride = kb.cu(3 * width);
        let (k_first, v_first) = (kb.cu(width), kb.cu(2 * width));
        kb.for_range(zero, blocks, size, |kb, b0| {
            let from = kb.mul(b0, mean_stride);
            let from = kb.add(from, head_at);
            let (k_from, v_from) = (kb.add(from, k_first), kb.add(from, v_first));
            let keys = kb.coop_load(t_k, means, k_from, mean_stride, Layout::ColumnMajor);
            let scores = kb.coop_mul_add(t_s, queries, keys, no_scores);
            let scores = kb.coop_map(t_s, scores, f_mean, &[b0, n, row]);
            let values = kb.coop_load(t_v, means, v_from, mean_stride, Layout::RowMajor);
            take(kb, scores, values);
        });
        let t = kb.get(total);
        let t = if a.dim == BLOCK { t } else { kb.coop_reduce_rows(t_o, t, f_max) };
        let s = kb.get(sums);
        let s = kb.coop_map(t_o, s, f_div, &[t]);
        let s = if a.elem == Elem::F32 { s } else { kb.coop_convert(t_out, s) };
        let stride = kb.cu(a.out_stride);
        let to = kb.mul(q0, stride);
        let to = kb.add(to, head_at);
        kb.coop_store(s, out, to, stride, Layout::RowMajor);
        let kernel = kb.finish();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let kernel = Kernel { matrix: Some(Box::new(crate::Matrix::SparseAttention(a))), ..kernel };
        kernel
    }
}

/// The tokens of the block that starts at `first`: `BLOCK`, or what is left of the count.
fn tokens_from(kb: &mut Kb, counts: crate::Buf, first: u32, most: u32) -> u32 {
    let (zero, size, most) = (kb.cu(0), kb.cu(BLOCK), kb.cu(most));
    let n = kb.load_u32(counts, zero);
    let n = kb.umin(n, most);
    let past = kb.uge(first, n);
    let left = kb.sub(n, first);
    let left = kb.umin(left, size);
    kb.uselect(past, zero, left)
}

/// An order of tokens where each `BLOCK` in a row are near each other: the token at each place of the new order.
/// `places` are their coordinates on every axis, whose steps are taken as equally far (the ranks of the values).
/// The set is cut in two across its longest side, at a whole number of blocks, until a part is one block.
pub fn compact(places: &[[f32; 3]]) -> Vec<u32> {
    let mut ranks = vec![[0u32; 3]; places.len()];
    for axis in 0..3 {
        let mut values: Vec<f32> = places.iter().map(|p| p[axis]).collect();
        values.sort_by(f32::total_cmp);
        values.dedup();
        for (rank, p) in ranks.iter_mut().zip(places) {
            rank[axis] = values.partition_point(|v| *v < p[axis]) as u32;
        }
    }
    fn cut(order: &mut [u32], ranks: &[[u32; 3]]) {
        let of = |t: u32| ranks[t as usize];
        let blocks = order.len().div_ceil(BLOCK as usize);
        if blocks <= 1 {
            return order.sort_unstable();
        }
        let side = |axis: usize| {
            let (least, most) = order.iter().fold((u32::MAX, 0), |(a, b), &t| (a.min(of(t)[axis]), b.max(of(t)[axis])));
            most - least
        };
        // (The first of the longest: time before height before width.)
        let longest = (0..3).rev().max_by_key(|&axis| side(axis)).expect("three axes");
        let at = blocks.div_ceil(2) * BLOCK as usize;
        order.sort_unstable_by_key(|&t| (of(t)[longest], t));
        let (a, b) = order.split_at_mut(at);
        cut(a, ranks);
        cut(b, ranks);
    }
    let mut order: Vec<u32> = (0..places.len() as u32).collect();
    cut(&mut order, &ranks);
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compact_order_is_an_order_of_cubes() {
        let (f, h, w) = (16, 34, 60);
        let places: Vec<[f32; 3]> = (0..f * h * w).map(|t| [(t / (h * w)) as f32 / 25.0, (t / w % h) as f32 * 32.0, (t % w) as f32 * 32.0]).collect();
        let order = compact(&places);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert!(sorted.iter().enumerate().all(|(i, t)| i as u32 == *t), "every token once");
        // The mean squared distance of a block's tokens to its middle, in steps: 3.75 for a cube of 4 (1.25 an axis),
        // 341 for 64 in a row.
        let of = |t: u32| [(t / (h * w)) as f64, (t / w % h) as f64, (t % w) as f64];
        let spread = |order: &[u32]| {
            let mut sum = 0.0;
            for block in order.chunks(64) {
                for axis in 0..3 {
                    let v: Vec<f64> = block.iter().map(|t| of(*t)[axis]).collect();
                    let mean = v.iter().sum::<f64>() / v.len() as f64;
                    sum += v.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
                }
            }
            sum / order.len() as f64
        };
        let raster: Vec<u32> = (0..order.len() as u32).collect();
        assert!(spread(&order) < 5.5, "{}", spread(&order));
        assert!(spread(&raster) > 200.0);
        // Fewer than a block, and none.
        assert_eq!(compact(&places[..10]), (0..10).collect::<Vec<_>>());
        assert!(compact(&[]).is_empty());
    }

    #[test]
    fn its_kernels_assemble() {
        let s = Sparse {
            heads: 32,
            tokens: 32768,
            dim: 128,
            elem: Elem::Bf16,
            scale: 128f32.powf(-0.5),
            stride: 3 * 4096,
            q_at: 0,
            k_at: 4096,
            v_at: 8192,
            out_stride: 4096,
            tau: 1.3,
        };
        assert_eq!([s.pool(), s.score(), s.choose(), s.attend()].map(|k| k.buffers), [3, 2, 2, 5]);
        assert_eq!((s.blocks(), s.map_bytes()), (512, 32 * 512 * 516 * 4));
    }
}
