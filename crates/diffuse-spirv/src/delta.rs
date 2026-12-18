//! The Gated DeltaNet of Qwen3.5's linear-attention layers (ACE Music's DiT and text encoders): a recurrence over
//! the tokens in place of attention, its state a `dim` x `dim` matrix a head.
//!
//! What the layer's first product made (queries, keys and values, `heads` x `dim` each, then the gates' two
//! numbers a head) goes through a short convolution along the tokens (4 taps, each channel its own, then SiLU);
//! queries and keys are each divided by their length, the queries also by `sqrt(dim)`. Then, token by token, the
//! state `S` (keys' numbers by values' numbers) forgets by `exp(g)`, is corrected toward the token's value along its
//! key by the rate `beta` (the delta rule), and is read by the query:
//!
//! ```text
//! S = exp(g) S;   S += k (beta (v - S^T k))^T;   o = S^T q
//! ```
//!
//! A column of `S` (one number of the values) evolves on its own: it reads the key, the query, `g` and `beta` of
//! the token and its own number of the value, nothing of the other columns. So the scan is `heads` x `dim`
//! independent recurrences of `dim` numbers each, a subgroup's threads holding one column (or a few) and summing
//! across themselves twice a token. That is the published recurrence exactly; PyTorch's reference computes the same
//! in chunks of 64 tokens.
//!
//! A DiT's layers alternate directions (bidirectional): a reversed layer is the same recurrence run from the last
//! token to the first, its convolution reading the tokens after each one instead of those before.

use crate::{Elem, Kb, Kernel};

/// Threads of a workgroup here: one subgroup, so that a sum over the workgroup is one instruction.
const THREADS: u32 = 32;

/// The convolution, the norms and the gates, a token and a head a workgroup. Buffers: what the product made
/// (`tokens` rows of `stride` numbers: queries at 0, keys at `heads * dim`, values at `2 * heads * dim`, the
/// `beta` gates' inputs at `b_at` and the decays' at `a_at`, a number a head); the convolution's taps (floats,
/// 4 a channel, the channels in that order); the decays' constants (floats: `-exp(A_log)` of each head, then
/// each head's `dt_bias`); the scan's input (floats, a token's heads one after another, a head's query, key and
/// value); the gates (floats, `g` then `beta` for each token's heads); and with `raw`, the queries as the
/// convolution left them, before their norm (`tokens` x `heads * dim`, of `elem`), for the refiner.
#[derive(Clone, Copy, Debug)]
pub struct DeltaPrep {
    pub tokens: u32,
    pub heads: u32,
    pub dim: u32,
    pub stride: u32,
    pub b_at: u32,
    pub a_at: u32,
    /// The type of what the product made (and of the raw queries).
    pub elem: Elem,
    /// The convolution reads each token and the 3 after it, for a layer run from the last token to the first.
    pub reverse: bool,
    pub raw: bool,
}

impl DeltaPrep {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, self.heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.dim.is_multiple_of(THREADS), "a head's numbers are shared evenly between the threads");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let taps = kb.storage(Elem::F32, true);
        let decays = kb.storage(Elem::F32, true);
        let scan = kb.storage(Elem::F32, false);
        let gates = kb.storage(Elem::F32, false);
        let raw = n.raw.then(|| kb.storage(n.elem, false));
        let (token, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (stride, dim, width) = (kb.cu(n.stride), kb.cu(n.dim), kb.cu(n.heads * n.dim));
        let in_head = kb.mul(head, dim);
        let per = n.dim / THREADS;
        // A channel's convolution at this token: its 4 taps over the tokens before it (or after it, reversed),
        // past either end zeros; then SiLU.
        let conv = |kb: &mut Kb, channel: u32| -> u32 {
            let (four, zero) = (kb.cu(4), kb.cf(0.0));
            let first_tap = kb.mul(channel, four);
            let mut sum = zero;
            for j in 0..4u32 {
                let (d, w) = (kb.cu(3 - j), kb.cu(j));
                let w = kb.add(first_tap, w);
                let w = kb.load(taps, w);
                let (row, seen) = if n.reverse {
                    let row = kb.add(token, d);
                    let tokens = kb.cu(n.tokens);
                    let seen = kb.ult(row, tokens);
                    let last = kb.cu(n.tokens - 1);
                    (kb.umin(row, last), seen)
                } else {
                    let back = kb.umin(token, d);
                    let row = kb.sub(token, back);
                    (row, kb.uge(token, d))
                };
                let at = kb.mul(row, stride);
                let at = kb.add(at, channel);
                let v = kb.load(x, at);
                let v = kb.fselect(seen, v, zero);
                let v = kb.fmul(w, v);
                sum = kb.fadd(sum, v);
            }
            kb.silu(sum)
        };
        // A token's three parts of a head, each its `per` numbers a thread: `me`, `me + 32`...
        let mut parts = Vec::new();
        for part in 0..3 {
            let start = kb.cu(part * n.heads * n.dim);
            let start = kb.add(start, in_head);
            let numbers: Vec<u32> = (0..per)
                .map(|i| {
                    let i = kb.cu(i * THREADS);
                    let i = kb.add(i, me);
                    let channel = kb.add(start, i);
                    conv(&mut kb, channel)
                })
                .collect();
            parts.push(numbers);
        }
        // Divided by their length: `x / sqrt(sum(x^2) + 1e-6)`, the queries by `sqrt(dim)` too.
        let eps = kb.cf(1e-6);
        let mut normed = Vec::new();
        for (part, by) in [(0, 1.0 / (n.dim as f32).sqrt()), (1, 1.0)] {
            let mut sum = kb.cf(0.0);
            for v in &parts[part] {
                let v2 = kb.fmul(*v, *v);
                sum = kb.fadd(sum, v2);
            }
            let all = kb.subgroup_add(sum);
            let all = kb.fadd(all, eps);
            let inv = kb.inv_sqrt(all);
            let by = kb.cf(by);
            let inv = kb.fmul(inv, by);
            normed.push(parts[part].iter().map(|v| kb.fmul(*v, inv)).collect::<Vec<_>>());
        }
        let row = kb.mul(token, width);
        let row = kb.add(row, in_head);
        let base = kb.cu(3);
        let base = kb.mul(row, base);
        for (part, numbers) in [&normed[0], &normed[1], &parts[2]].into_iter().enumerate() {
            for (i, v) in numbers.iter().enumerate() {
                let at = kb.cu(part as u32 * n.dim + i as u32 * THREADS);
                let at = kb.add(at, me);
                let at = kb.add(base, at);
                kb.store(scan, at, *v);
            }
        }
        if let Some(raw) = raw {
            for (i, v) in parts[0].iter().enumerate() {
                let at = kb.cu(i as u32 * THREADS);
                let at = kb.add(at, me);
                let at = kb.add(row, at);
                kb.store(raw, at, *v);
            }
        }
        // The gates: `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)` (softplus is `x` past 20, as
        // PyTorch's).
        let one = kb.cu(1);
        let first = kb.ult(me, one);
        kb.if_(first, |kb| {
            let at = kb.mul(token, stride);
            let (b_at, a_at) = (kb.cu(n.b_at), kb.cu(n.a_at));
            let (b, a) = (kb.add(at, b_at), kb.add(at, a_at));
            let (b, a) = (kb.add(b, head), kb.add(a, head));
            let (b, a) = (kb.load(x, b), kb.load(x, a));
            let beta = kb.sigmoid(b);
            let heads = kb.cu(n.heads);
            let bias_at = kb.add(heads, head);
            let (decay, bias) = (kb.load(decays, head), kb.load(decays, bias_at));
            let a = kb.fadd(a, bias);
            let e = kb.exp(a);
            let one_f = kb.cf(1.0);
            let e1 = kb.fadd(one_f, e);
            let soft = kb.ln(e1);
            let twenty = kb.cf(20.0);
            let big = kb.fgt(a, twenty);
            let soft = kb.fselect(big, a, soft);
            let g = kb.fmul(decay, soft);
            let heads2 = kb.cu(n.heads);
            let at = kb.mul(token, heads2);
            let at = kb.add(at, head);
            let two = kb.cu(2);
            let at = kb.mul(at, two);
            kb.store(gates, at, g);
            let at = kb.add(at, one);
            kb.store(gates, at, beta);
        });
        kb.finish()
    }
}

/// The recurrence. A workgroup (one subgroup) holds `columns` columns of one head's state, each thread `dim / 32`
/// of a column's numbers (`me`, `me + 32`...), and walks the tokens in order (or from the last). Buffers: the
/// scan's input and the gates as `DeltaPrep` wrote them; the result (floats, a token's heads one after another,
/// `dim` numbers each).
#[derive(Clone, Copy, Debug)]
pub struct DeltaScan {
    pub tokens: u32,
    pub heads: u32,
    pub dim: u32,
    pub columns: u32,
    pub reverse: bool,
}

impl DeltaScan {
    pub fn groups(&self) -> [u32; 3] {
        [self.dim / self.columns, self.heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.dim.is_multiple_of(THREADS) && n.dim.is_multiple_of(n.columns), "a head's columns are shared evenly");
        let mut kb = Kb::new(THREADS);
        let scan = kb.storage(Elem::F32, true);
        let gates = kb.storage(Elem::F32, true);
        let out = kb.storage(Elem::F32, false);
        let f32t = kb.ty(Elem::F32);
        let (block, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let per = (n.dim / THREADS) as usize;
        let cols = n.columns as usize;
        let state: Vec<Vec<crate::Var>> = (0..per).map(|_| (0..cols).map(|_| kb.var(f32t)).collect()).collect();
        let zero = kb.cf(0.0);
        for row in &state {
            for v in row {
                kb.set(*v, zero);
            }
        }
        let columns = kb.cu(n.columns);
        let first_column = kb.mul(block, columns);
        let (heads, dim3, dim, two, one) = (kb.cu(n.heads), kb.cu(3 * n.dim), kb.cu(n.dim), kb.cu(2), kb.cu(1));
        let lane_is_first = kb.ult(me, one);
        let (from, to) = (kb.cu(0), kb.cu(n.tokens));
        kb.for_range(from, to, one, |kb, s| {
            let token = if n.reverse {
                let last = kb.cu(n.tokens - 1);
                kb.sub(last, s)
            } else {
                s
            };
            let at = kb.mul(token, heads);
            let at = kb.add(at, head);
            let g_at = kb.mul(at, two);
            let beta_at = kb.add(g_at, one);
            let (g, beta) = (kb.load(gates, g_at), kb.load(gates, beta_at));
            let decay = kb.exp(g);
            let base = kb.mul(at, dim3);
            let (q, k): (Vec<u32>, Vec<u32>) = (0..per)
                .map(|i| {
                    let i = kb.cu(i as u32 * THREADS);
                    let i = kb.add(i, me);
                    let q_at = kb.add(base, i);
                    let k_at = kb.add(q_at, dim);
                    (kb.load(scan, q_at), kb.load(scan, k_at))
                })
                .unzip();
            let v_first = kb.add(base, dim);
            let v_first = kb.add(v_first, dim);
            let v_first = kb.add(v_first, first_column);
            let out_at = kb.mul(at, dim);
            let out_at = kb.add(out_at, first_column);
            let mut results = Vec::new();
            for (c, _) in state[0].iter().enumerate() {
                let c_u = kb.cu(c as u32);
                let v_at = kb.add(v_first, c_u);
                let v = kb.load(scan, v_at);
                // The state forgets, then is read along the key.
                let mut decayed = Vec::with_capacity(per);
                let mut read = kb.cf(0.0);
                for i in 0..per {
                    let s = kb.get(state[i][c]);
                    let s = kb.fmul(s, decay);
                    let sk = kb.fmul(s, k[i]);
                    read = kb.fadd(read, sk);
                    decayed.push(s);
                }
                let read = kb.subgroup_add(read);
                // The correction toward the value, along the key; then the query's reading.
                let delta = kb.fsub(v, read);
                let delta = kb.fmul(delta, beta);
                let mut o = kb.cf(0.0);
                for i in 0..per {
                    let kd = kb.fmul(k[i], delta);
                    let s = kb.fadd(decayed[i], kd);
                    kb.set(state[i][c], s);
                    let sq = kb.fmul(s, q[i]);
                    o = kb.fadd(o, sq);
                }
                results.push((c_u, kb.subgroup_add(o)));
            }
            kb.if_(lane_is_first, |kb| {
                for (c, o) in results {
                    let at = kb.add(out_at, c);
                    kb.store(out, at, o);
                }
            });
        });
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_delta_kernels_assemble() {
        let prep = DeltaPrep { tokens: 898, heads: 16, dim: 128, stride: 8224, b_at: 8192, a_at: 8208, elem: Elem::Bf16, reverse: false, raw: false };
        assert_eq!((prep.kernel().buffers, prep.groups()), (5, [898, 16, 1]));
        let reversed = DeltaPrep { reverse: true, raw: true, ..prep };
        assert_eq!(reversed.kernel().buffers, 6);
        let scan = DeltaScan { tokens: 898, heads: 16, dim: 128, columns: 2, reverse: true };
        let k = scan.kernel();
        assert!(k.needs.subgroup && k.buffers == 3);
        assert_eq!(scan.groups(), [64, 16, 1]);
    }
}
