//! Attention in one kernel, on the matrix units from the scores to the result: `out = softmax(scale * Q Kt) V`,
//! head by head.
//!
//! A workgroup takes a block of queries of one head and walks the keys a block at a time. The scores of a block
//! (a product), their largest by row (a reduction), the weights (`exp` of the scores less the row's largest so
//! far, per element), the weights' sums by row (a reduction) and the weights times the values (a product) all stay
//! in cooperative matrices: nothing of size queries x keys is ever written to memory, and no thread loops over
//! numbers. The running largest score and the rescaling of what was summed before it grew are those of "flash"
//! attention (an online softmax), so one pass over the keys is enough.
//!
//! It needs NVIDIA's second cooperative matrix extension (matrices held by a workgroup, reductions, per-element
//! functions, sums converted to operands).

use crate::{CoopUse, Elem, Kb, Kernel, Layout, Scope};

/// A score no key can have: what a key past the end is given, and where the running largest starts. (Finite: an
/// infinity less an infinity is not a number.)
const NEVER: f32 = -1.0e30;

/// An attention's sizes. Queries, keys and values are read where the layer before wrote them: a token's row is
/// `stride` numbers, a head's `dim` queries at `q_at + head * dim` of it, its keys and values likewise at `k_at`
/// and `v_at` (of the same buffer or of three). The keys' and values' buffers go on for `slack()` rows past the
/// last token, to the end of the last block walked: read and never used, but they must hold numbers (no weight
/// times not-a-number is not a number). The result is `tokens` rows of `out_stride` numbers, a head's `dim` at
/// `out_offset + head * dim`.
#[derive(Clone, Copy, Debug)]
pub struct Attention {
    pub heads: u32,
    pub tokens: u32,
    /// Numbers a head: 128 in every model so far.
    pub dim: u32,
    /// The type of queries, keys, values and result. Sums are floats.
    pub elem: Elem,
    /// What the scores are multiplied by: `1 / sqrt(dim)`.
    pub scale: f32,
    pub stride: u32,
    pub q_at: u32,
    pub k_at: u32,
    pub v_at: u32,
    pub out_stride: u32,
    pub out_offset: u32,
    /// Threads of a workgroup, queries of a block, keys of a block.
    pub threads: u32,
    pub rows: u32,
    pub keys: u32,
    /// Columns of the matrices that hold one number a query (the largest score, the weights' sum): a row's number
    /// repeated so many times. As few as the driver's tiles allow; `keys` for as many as the scores.
    pub narrow: u32,
    /// True when the model bounds its scores (queries and keys normed: `|score| <= scale * |q| * |k|`) under 70,
    /// where `exp` of a score and the sums of 100 000 of them fit a float: the softmax then needs no largest score,
    /// and nothing summed is ever rescaled. The result is the same up to rounding.
    pub bounded: bool,
    /// Bounded scores' weights are `exp(score - shift)`: the same softmax (the shift cancels in the division), with
    /// the largest weight `exp(70)` for scores bounded at `70 + shift` (`SingleBlock::shift`).
    pub shift: f32,
    /// Queries read again at every block of keys, instead of once and held.
    pub reload: bool,
    /// Heads that share one head of keys and values (1: each its own): head `h` reads the keys and values of
    /// head `h / kv_group`.
    pub kv_group: u32,
    /// A query sees the keys up to its own token and none after (a language model's attention).
    pub causal: bool,
    /// The number of keys that count is read when the kernel runs, from the first number of a fifth buffer of
    /// unsigned integers: a prompt's length, padding after it. Keys at or past it are seen by no query.
    pub limit: bool,
    /// A head's numbers are `parts` times `dim` (1 in the transformers; 4 for a decoder's one head of 512): the
    /// scores are summed over the parts, and a workgroup computes one part of the result, so that every matrix
    /// keeps `dim` for a side whatever the head's width. The scores are then computed once a part.
    pub parts: u32,
    /// The walk over the keys is a whole number of so many blocks, the blocks past the last key seen by no query
    /// (1: only the blocks that hold keys). A driver unrolls a loop whose count it knows by eights, and what is
    /// left over costs far more than its share: on a Quadro RTX 6000 (driver 581.42) 68 blocks of 64 keys take
    /// twice the time of 72, and 65 blocks four times that of 64 (`docs/BENCH.md`). Not for a causal attention,
    /// whose walk stops at the query.
    pub walk: u32,
    /// Keys and values of their own number (0: `tokens`, the queries'): an attention of one set of tokens to
    /// another (a video's to its prompt's). Not with `causal`.
    pub kv_tokens: u32,
    /// The rows of the keys and values are this long (0: `stride`).
    pub kv_stride: u32,
    /// Queries and keys are signed bytes, each token's head with a scale of its own (`QkRope::codes`), and the
    /// scores are their products summed in 32-bit integers, times both scales: GeForce cards multiply bytes four
    /// times as fast as bf16 with float sums. The scales are two more buffers, last, of floats: the queries' and
    /// the keys', a token's head at `token * heads + head` (the keys' of their own `heads / kv_group` heads), the keys'
    /// going on for `slack()` tokens. The values stay `elem`. Not with `parts` or `kv_tokens`.
    pub int8: bool,
}

impl Attention {
    /// The workgroups to dispatch: along x the blocks of queries, along y the heads.
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens.div_ceil(self.rows), self.heads * self.parts, 1]
    }

    /// Rows past the last token that the walk reads of the keys' and values' buffers.
    pub fn slack(&self) -> u32 {
        let keys = self.keys_count();
        keys.next_multiple_of(self.walk * self.keys) - keys
    }

    /// The number of keys (and values).
    pub fn keys_count(&self) -> u32 {
        if self.kv_tokens == 0 { self.tokens } else { self.kv_tokens }
    }

    /// The kernel. Buffers: queries, keys, values, result.
    pub fn kernel(&self) -> Kernel {
        let a = *self;
        assert!(a.walk >= 1 && (a.walk == 1 || !a.causal), "a causal attention's walk stops at the query");
        assert!(a.tokens >= a.rows, "a block of queries must fit the tokens");
        assert!(a.parts >= 1 && (a.parts == 1 || a.reload), "a wide head's queries are read part by part");
        assert!(a.kv_tokens == 0 || !a.causal, "a causal attention's keys are its queries'");
        assert!(!a.int8 || (a.parts == 1 && a.kv_tokens == 0), "bytes of queries and keys are a token's own heads");
        let mut kb = Kb::new(a.threads);
        let qk_elem = if a.int8 { Elem::I8 } else { a.elem };
        let q = kb.storage(qk_elem, true);
        let k = kb.storage(qk_elem, true);
        let v = kb.storage(a.elem, true);
        let o = kb.storage(a.elem, false);
        let limits = a.limit.then(|| kb.storage(Elem::U32, true));
        let scales = a.int8.then(|| (kb.storage(Elem::F32, true), kb.storage(Elem::F32, true)));
        let w = Scope::Workgroup;
        let t_q = kb.coop_ty(qk_elem, a.rows, a.dim, CoopUse::A, w);
        let t_k = kb.coop_ty(qk_elem, a.dim, a.keys, CoopUse::B, w);
        // The scores as summed: in floats, or in integers.
        let t_raw = kb.coop_ty(if a.int8 { Elem::I32 } else { Elem::F32 }, a.rows, a.keys, CoopUse::Acc, w);
        // Scores, weights and what runs along with them: queries x keys, floats.
        let t_s = kb.coop_ty(Elem::F32, a.rows, a.keys, CoopUse::Acc, w);
        // One number a query.
        let t_n = kb.coop_ty(Elem::F32, a.rows, a.narrow, CoopUse::Acc, w);
        let t_p = kb.coop_ty(a.elem, a.rows, a.keys, CoopUse::A, w);
        let t_v = kb.coop_ty(a.elem, a.keys, a.dim, CoopUse::B, w);
        // The result's sums: queries x dim, floats.
        let t_o = kb.coop_ty(Elem::F32, a.rows, a.dim, CoopUse::Acc, w);
        let t_out = kb.coop_ty(a.elem, a.rows, a.dim, CoopUse::Acc, w);

        let (f32t, u32t) = (kb.ty(Elem::F32), kb.ty(Elem::U32));
        let f_max = kb.func(f32t, &[f32t, f32t], |kb, p| kb.fmax(p[0], p[1]));
        let f_add = kb.func(f32t, &[f32t, f32t], |kb, p| kb.fadd(p[0], p[1]));
        let f_max_el = kb.func(f32t, &[u32t, u32t, f32t, f32t], |kb, p| kb.fmax(p[2], p[3]));
        let f_exp_less = kb.func(f32t, &[u32t, u32t, f32t, f32t], |kb, p| {
            let d = kb.fsub(p[2], p[3]);
            kb.exp(d)
        });
        // The same as a weight: the nearest number the product's operand holds (`Kb::nearest`), so that the total
        // is of the weights the values are multiplied by.
        let elem = a.elem;
        let f_weight_less = kb.func(f32t, &[u32t, u32t, f32t, f32t], move |kb, p| {
            let d = kb.fsub(p[2], p[3]);
            let weight = kb.exp(d);
            kb.nearest(elem, weight)
        });
        // The result: a sum over its total, as the nearest number the result's buffer holds.
        let f_div = kb.func(f32t, &[u32t, u32t, f32t, f32t], move |kb, p| {
            let v = kb.fdiv(p[2], p[3]);
            kb.nearest(elem, v)
        });
        // Whether a query does not see a key: the key is past the last, or (causal) after the query's token.
        // (row, column, the block's first key, the block's first query, the number of keys).
        let (scale, causal) = (a.scale, a.causal);
        let unseen = move |kb: &mut Kb, p: &[u32]| {
            let key = kb.add(p[1], p[3]);
            let past = kb.uge(key, p[5]);
            if !causal {
                return past;
            }
            let query = kb.add(p[0], p[4]);
            let after = kb.ugt(key, query);
            kb.or(past, after)
        };
        // A score times the scale, and with bytes the query's and the key's: (row, column, score, first key,
        // first query, keys[, head]).
        let (heads, group) = (a.heads, a.kv_group);
        let scaled = move |kb: &mut Kb, p: &[u32]| {
            let by = kb.cf(scale);
            let by = match scales {
                Some((qs, ks)) => {
                    let q_heads = kb.cu(heads);
                    let (k_heads, k_head) = if group > 1 {
                        let by = kb.cu(group);
                        (kb.cu(heads / group), kb.udiv(p[6], by))
                    } else {
                        (q_heads, p[6])
                    };
                    let (query, key) = (kb.add(p[0], p[4]), kb.add(p[1], p[3]));
                    let (query, key) = (kb.mul(query, q_heads), kb.mul(key, k_heads));
                    let (query, key) = (kb.add(query, p[6]), kb.add(key, k_head));
                    let (sq, sk) = (kb.load(qs, query), kb.load(ks, key));
                    let s = kb.fmul(sq, sk);
                    kb.fmul(s, by)
                }
                None => by,
            };
            kb.fmul(p[2], by)
        };
        let mut score_params = vec![u32t, u32t, f32t, u32t, u32t, u32t];
        if a.int8 {
            score_params.push(u32t);
        }
        // A score scaled, or `NEVER` for a key not seen.
        let f_score = kb.func(f32t, &score_params, move |kb, p| {
            let unseen = unseen(kb, p);
            let never = kb.cf(NEVER);
            let scaled = scaled(kb, p);
            kb.fselect(unseen, never, scaled)
        });
        // The same for bounded scores, as a weight: `exp` of the score scaled, or nothing for a key not seen.
        let shift = a.shift;
        let f_weight = kb.func(f32t, &score_params, move |kb, p| {
            let unseen = unseen(kb, p);
            let zero = kb.cf(0.0);
            let scaled = scaled(kb, p);
            let scaled = if shift != 0.0 {
                let shift = kb.cf(shift);
                kb.fsub(scaled, shift)
            } else {
                scaled
            };
            let weight = kb.exp(scaled);
            let weight = kb.nearest(elem, weight);
            kb.fselect(unseen, zero, weight)
        });

        // The block of queries (the last one moved back to end at the last token) and the head.
        let (wx, head) = (kb.workgroup_id(0), kb.workgroup_id(1));
        let (rows, last) = (kb.cu(a.rows), kb.cu(a.tokens - a.rows));
        let q0 = kb.mul(wx, rows);
        let q0 = kb.umin(q0, last);
        let (n, dim) = (kb.cu(a.keys_count()), kb.cu(a.dim));
        // The keys that count: all, or as many as the fifth buffer says (never more than there are).
        let n = match limits {
            Some(limits) => {
                let zero = kb.cu(0);
                let said = kb.load_u32(limits, zero);
                kb.umin(said, n)
            }
            None => n,
        };
        // A causal block of queries stops at its last query's key: the blocks of keys after it are not walked.
        let walked = if a.causal {
            let end = kb.add(q0, rows);
            kb.umin(n, end)
        } else if a.walk > 1 {
            // (A count the driver knows, and a whole number of the blocks it unrolls by.)
            kb.cu(a.keys_count().next_multiple_of(a.walk * a.keys))
        } else {
            n
        };
        // (A wide head: the workgroup's part of it, and where the head starts.)
        let (real, head, part) = if a.parts > 1 {
            let parts = kb.cu(a.parts);
            let h = kb.udiv(head, parts);
            let before = kb.mul(h, parts);
            (h, before, Some(kb.sub(head, before)))
        } else {
            (head, head, None)
        };
        let (in_stride, head_off) = (kb.cu(a.stride), kb.mul(head, dim));
        let kv_stride = if a.kv_stride == 0 { in_stride } else { kb.cu(a.kv_stride) };
        // Where the head's keys and values are: its own, or those of its group (a group's heads `parts` wide).
        let kv_off = if a.kv_group > 1 {
            let group = kb.cu(a.kv_group);
            let shared = kb.udiv(real, group);
            let wide = kb.cu(a.parts * a.dim);
            kb.mul(shared, wide)
        } else {
            head_off
        };
        let (q_first, k_first, v_first) = (kb.cu(a.q_at), kb.cu(a.k_at), kb.cu(a.v_at));
        let q_at = kb.mul(q0, in_stride);
        let q_at = kb.add(q_at, q_first);
        let q_at = kb.add(q_at, head_off);
        let load_q = move |kb: &mut Kb, at: u32| kb.coop_load(t_q, q, at, in_stride, Layout::RowMajor);
        let held = if a.reload { None } else { Some(load_q(&mut kb, q_at)) };

        // A row's number spread over a matrix of other columns (every element of a row is that number already).
        let spread = move |kb: &mut Kb, to: u32, from: u32, m: u32| if to == from { m } else { kb.coop_reduce_rows(to, m, f_max) };
        let (never, zero) = (kb.cf(NEVER), kb.cf(0.0));
        let (largest, total, sums) = (kb.var(t_n), kb.var(t_n), kb.var(t_o));
        let init = kb.coop_const(t_n, never);
        kb.set(largest, init);
        let init = kb.coop_const(t_n, zero);
        kb.set(total, init);
        let init = kb.coop_const(t_o, zero);
        kb.set(sums, init);
        let no_scores = kb.coop_zero(t_raw);
        // (Number d of key c is at `c * stride + d`: the tile's columns are the keys.)
        let load_k = move |kb: &mut Kb, at: u32| kb.coop_load(t_k, k, at, kv_stride, Layout::ColumnMajor);
        let product = move |kb: &mut Kb, queries: u32, keys: u32, sums: u32| {
            if a.int8 { kb.coop_mul_add_signed(t_raw, queries, keys, sums) } else { kb.coop_mul_add(t_raw, queries, keys, sums) }
        };
        // The extras of the scores' functions: the first key, the first query, the keys that count[, the head].
        let head_id = head;

        let (from, step) = (kb.cu(0), kb.cu(a.keys));
        kb.for_range(from, walked, step, |kb, k0| {
            let row = kb.mul(k0, kv_stride);
            let row = kb.add(row, kv_off);
            let (k_at, v_at) = (kb.add(row, k_first), kb.add(row, v_first));
            let queries = held.unwrap_or_else(|| load_q(kb, q_at));
            let keys = load_k(kb, k_at);
            let mut scores = product(kb, queries, keys, no_scores);
            // (A wide head's other parts add to the scores.)
            for p in 1..a.parts {
                let further = kb.cu(p * a.dim);
                let (q_at, k_at) = (kb.add(q_at, further), kb.add(k_at, further));
                let queries = load_q(kb, q_at);
                let keys = load_k(kb, k_at);
                scores = product(kb, queries, keys, scores);
            }
            let scores = if a.int8 { kb.coop_from_ints(t_s, scores) } else { scores };
            let mut extras = vec![k0, q0, n];
            if a.int8 {
                extras.push(head_id);
            }
            // (The values and the result are the workgroup's part.)
            let v_at = match part {
                Some(part) => {
                    let further = kb.mul(part, dim);
                    kb.add(v_at, further)
                }
                None => v_at,
            };
            let mut s = kb.get(sums);
            let weights = if a.bounded {
                let weights = kb.coop_map(t_s, scores, f_weight, &extras);
                let block_total = kb.coop_reduce_rows(t_n, weights, f_add);
                let t = kb.get(total);
                let t = kb.coop_fadd(t_n, t, block_total);
                kb.set(total, t);
                weights
            } else {
                let scores = kb.coop_map(t_s, scores, f_score, &extras);
                let block_largest = kb.coop_reduce_rows(t_n, scores, f_max);
                let before = kb.get(largest);
                let now = kb.coop_map(t_n, before, f_max_el, &[block_largest]);
                kb.set(largest, now);
                // What was summed under a smaller largest score is scaled down to the new one.
                let shrink = kb.coop_map(t_n, before, f_exp_less, &[now]);
                let now_wide = spread(kb, t_s, t_n, now);
                let weights = kb.coop_map(t_s, scores, f_weight_less, &[now_wide]);
                let block_total = kb.coop_reduce_rows(t_n, weights, f_add);
                let t = kb.get(total);
                let t = kb.coop_fmul(t_n, t, shrink);
                let t = kb.coop_fadd(t_n, t, block_total);
                kb.set(total, t);
                let shrink = spread(kb, t_o, t_n, shrink);
                s = kb.coop_fmul(t_o, s, shrink);
                weights
            };
            let weights = kb.coop_to_operand(t_p, weights);
            let values = kb.coop_load(t_v, v, v_at, kv_stride, Layout::RowMajor);
            let s = kb.coop_mul_add(t_o, weights, values, s);
            kb.set(sums, s);
        });

        let t = kb.get(total);
        let t = spread(&mut kb, t_o, t_n, t);
        let s = kb.get(sums);
        let s = kb.coop_map(t_o, s, f_div, &[t]);
        let s = if a.elem == Elem::F32 { s } else { kb.coop_convert(t_out, s) };
        let stride = kb.cu(a.out_stride);
        let at = kb.mul(q0, stride);
        let off = kb.cu(a.out_offset);
        let at = kb.add(at, off);
        let head_off = kb.mul(head, dim);
        let at = kb.add(at, head_off);
        let at = match part {
            Some(part) => {
                let further = kb.mul(part, dim);
                kb.add(at, further)
            }
            None => at,
        };
        kb.coop_store(s, o, at, stride, Layout::RowMajor);
        let kernel = kb.finish();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let kernel = Kernel { matrix: Some(Box::new(crate::Matrix::Attention(*self))), ..kernel };
        kernel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_attention_assembles_with_its_helper_functions_before_main() {
        let a = Attention {
            heads: 24,
            tokens: 4608,
            dim: 128,
            elem: Elem::Bf16,
            scale: 128f32.powf(-0.5),
            stride: 27648,
            q_at: 0,
            k_at: 3072,
            v_at: 6144,
            out_stride: 12288,
            out_offset: 0,
            threads: 128,
            rows: 128,
            keys: 128,
            narrow: 32,
            bounded: false,
            shift: 0.0,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: false,
            parts: 1,
            walk: 1,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        };
        // A walk in eights of blocks reads to the end of the last eight.
        let eights = Attention { tokens: 4336, keys: 64, threads: 256, rows: 128, walk: 8, ..a };
        assert_eq!((a.slack(), eights.slack(), eights.kernel().buffers), (0, 272, 4));
        // A language model's: keys shared by four heads, causal, the prompt's length read when run.
        let lm = Attention {
            heads: 32,
            tokens: 512,
            stride: 6144,
            k_at: 4096,
            v_at: 5120,
            out_stride: 4096,
            threads: 256,
            keys: 64,
            kv_group: 4,
            causal: true,
            limit: true,
            parts: 1,
            ..a
        };
        assert_eq!((lm.kernel().buffers, Attention { bounded: true, ..lm }.kernel().buffers), (5, 5));
        for (bounded, reload) in [(false, false), (true, true)] {
            let k = Attention { bounded, reload, ..a }.kernel();
            assert_eq!(k.words[0], 0x0723_0203);
            assert_eq!(k.buffers, 4);
            assert!(k.needs.coop2 && k.needs.bf16);
        }
        assert_eq!(a.groups(), [36, 24, 1]);
        // Bytes of queries and keys: their scales are two more buffers, and their products sum in integers.
        for bounded in [false, true] {
            let k = Attention { int8: true, bounded, ..eights }.kernel();
            assert_eq!(k.buffers, 6);
            assert!(k.needs.coop2 && k.needs.bf16);
            // (Keys shared by four heads, a prompt's length read: a buffer more.)
            let shared = Attention { int8: true, bounded, kv_group: 4, limit: true, v_at: 3840, ..eights }.kernel();
            assert_eq!(shared.buffers, 7);
        }
    }
}
