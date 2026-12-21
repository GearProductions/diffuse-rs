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

/// What a layer keeps between calls when a language model writes its tokens one at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carry {
    /// Nothing: the tokens given are all there is.
    None,
    /// The prompt: start from nothing and keep the state reached after the last token (an extra buffer).
    Keep,
    /// One token after those kept (`tokens` is 1): start from the state kept, and keep the new one.
    Step,
}

/// The convolution, the norms and the gates, a token and a head a workgroup. Buffers: what the product made
/// (`tokens` rows of `stride` numbers: queries at 0, keys at `heads * dim`, values at `2 * heads * dim`, the
/// `beta` gates' inputs at `b_at` and the decays' at `a_at`, a number a head); the convolution's taps (floats,
/// 4 a channel, the channels in that order); the decays' constants (floats: `-exp(A_log)` of each head, then
/// each head's `dt_bias`); the scan's input (floats, a token's heads one after another, a head's query, key and
/// value); the gates (floats, `g` then `beta` for each token's heads); and with `raw`, the queries as the
/// convolution left them, before their norm (`tokens` x `heads * dim`, of `elem`), for the refiner.
///
/// With `share` over 1 a head's queries and keys serve `share` heads of values (Qwen3.5 9B: 16 heads of queries and
/// keys, 32 of values and of gates): the product's rows then hold `heads / share` heads of queries, as many of keys,
/// and `heads` of values, and the taps are of that many channels.
#[derive(Clone, Copy, Debug)]
pub struct DeltaPrep {
    pub tokens: u32,
    /// Heads of values, of gates and of the recurrence.
    pub heads: u32,
    pub share: u32,
    pub dim: u32,
    pub stride: u32,
    pub b_at: u32,
    pub a_at: u32,
    /// The type of what the product made (and of the raw queries).
    pub elem: Elem,
    /// The convolution reads each token and the 3 after it, for a layer run from the last token to the first.
    pub reverse: bool,
    pub raw: bool,
    /// The type of the scan's input: f16 halves what the scan reads (the reference holds them in bf16).
    pub input: Elem,
    /// The convolution's memory, an extra buffer last (of `elem`: the 3 rows before the next token of the
    /// queries', keys' and values' channels, the oldest first): kept after the prompt's last token, or read and
    /// moved on by one token.
    pub carry: Carry,
}

impl DeltaPrep {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, self.heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.dim.is_multiple_of(THREADS), "a head's numbers are shared evenly between the threads");
        assert!(n.share >= 1 && n.heads.is_multiple_of(n.share), "the heads of values share those of queries and keys evenly");
        assert!(n.share == 1 || (!n.raw && n.carry == Carry::None), "shared queries and keys are a text encoder's");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let taps = kb.storage(Elem::F32, true);
        let decays = kb.storage(Elem::F32, true);
        let scan = kb.storage(n.input, false);
        let gates = kb.storage(Elem::F32, false);
        let raw = n.raw.then(|| kb.storage(n.elem, false));
        assert!(n.carry != Carry::Step || n.tokens == 1, "a step is one token");
        assert!(n.carry == Carry::None || !n.reverse, "a language model's layers run forward");
        let memory = (n.carry != Carry::None).then(|| kb.storage(n.elem, false));
        let channels = kb.cu(3 * n.heads * n.dim);
        let (token, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (stride, dim, width) = (kb.cu(n.stride), kb.cu(n.dim), kb.cu(n.heads * n.dim));
        let in_head = kb.mul(head, dim);
        let per = n.dim / THREADS;
        // A channel's convolution at this token: its 4 taps over the tokens before it (or after it, reversed),
        // past either end zeros; then SiLU.
        // A step's moves of the memory, made once every channel has been read: a store before a later channel's
        // reads of the same buffer would hold those reads back, one channel's round trip to memory after another.
        let mut moves: Vec<(u32, u32)> = Vec::new();
        let mut conv = |kb: &mut Kb, channel: u32| -> u32 {
            let (four, zero) = (kb.cu(4), kb.cf(0.0));
            let first_tap = kb.mul(channel, four);
            let mut sum = zero;
            if let (Carry::Step, Some(memory)) = (n.carry, memory) {
                // The three tokens before from the memory, this one from the product; then the memory moves on.
                let mut rows: Vec<u32> = (0..3u32)
                    .map(|j| {
                        let r = kb.cu(j);
                        let at = kb.mul(r, channels);
                        let at = kb.add(at, channel);
                        kb.load(memory, at)
                    })
                    .collect();
                rows.push(kb.load(x, channel));
                for (j, v) in rows.iter().enumerate() {
                    let w = kb.cu(j as u32);
                    let w = kb.add(first_tap, w);
                    let w = kb.load(taps, w);
                    let v = kb.fmul(w, *v);
                    sum = kb.fadd(sum, v);
                }
                for j in 0..3u32 {
                    let r = kb.cu(j);
                    let at = kb.mul(r, channels);
                    let at = kb.add(at, channel);
                    moves.push((at, rows[j as usize + 1]));
                }
                return kb.silu(sum);
            }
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
                if let (3, Carry::Keep, Some(memory)) = (j, n.carry, memory) {
                    // The last three tokens' numbers are what the next token's convolution reads first.
                    let three = kb.cu(3);
                    let later = kb.add(token, three);
                    let tokens = kb.cu(n.tokens);
                    let kept = kb.uge(later, tokens);
                    kb.if_(kept, |kb| {
                        let r = kb.sub(later, tokens);
                        let at = kb.mul(r, channels);
                        let at = kb.add(at, channel);
                        kb.store(memory, at, v);
                    });
                    if n.tokens < 3 {
                        // Fewer tokens than the memory holds: the rows before the first are zeros.
                        let zero_u = kb.cu(0);
                        let first = kb.ueq(token, zero_u);
                        kb.if_(first, |kb| {
                            for r in 0..3 - n.tokens {
                                let r = kb.cu(r);
                                let at = kb.mul(r, channels);
                                let at = kb.add(at, channel);
                                kb.store(memory, at, zero);
                            }
                        });
                    }
                }
                let v = kb.fmul(w, v);
                sum = kb.fadd(sum, v);
            }
            kb.silu(sum)
        };
        // A token's three parts of a head, each its `per` numbers a thread: `me`, `me + 32`...
        let mut parts = Vec::new();
        let own = n.heads / n.share;
        let in_shared = if n.share == 1 {
            in_head
        } else {
            let share = kb.cu(n.share);
            let shared = kb.udiv(head, share);
            kb.mul(shared, dim)
        };
        for part in 0..3 {
            let start = kb.cu(part * own * n.dim);
            let start = kb.add(start, if part < 2 { in_shared } else { in_head });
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
        if let Some(memory) = memory {
            for (at, v) in moves {
                kb.store(memory, at, v);
            }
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

/// The recurrence. A workgroup (one subgroup) holds `columns` columns of one head's state (a power of two up to
/// 32), each thread `dim / 32` rows of each (`me`, `me + 32`...), and walks the tokens in order (or from the
/// last), `ahead` at a time: their queries, keys, values and gates are all read before the first of them is used.
///
/// A token's two readings of the state (along the key, by the query) are sums over the rows, so over the threads.
/// The columns' sums are made together (`transposed_sum`): each exchange between threads halves the numbers a
/// thread holds, until each thread holds one column's sum, the subgroup's `32 / columns` threads of a column
/// holding it alike. Fewer subgroups a head read each token's query and key (the subgroups of a head all read the
/// same), and the exchanges of the columns overlap. Buffers: the scan's input and the gates as `DeltaPrep` wrote
/// them; the result (floats, a token's heads one after another, `dim` numbers each).
#[derive(Clone, Copy, Debug)]
pub struct DeltaScan {
    pub tokens: u32,
    pub heads: u32,
    pub dim: u32,
    pub columns: u32,
    pub ahead: u32,
    pub reverse: bool,
    /// The type of the scan's input (`DeltaPrep::input`).
    pub input: Elem,
    /// The state, an extra buffer last (floats, a head's `dim` x `dim`, a value's number's column of the keys'
    /// numbers after another, so that a subgroup's reads of a column are side by side): kept after the last token,
    /// or read first and kept again.
    pub carry: Carry,
}

/// What a step reads of its token.
struct Token {
    decay: u32,
    beta: u32,
    q: Vec<u32>,
    k: Vec<u32>,
    /// The value's number of this thread's column.
    v: u32,
    out_at: u32,
}

/// The sums over the subgroup of `values` (a number a column, as many columns as a power of two up to 32):
/// thread `l` is given column `l / (32 / columns)`'s.
pub(crate) fn transposed_sum(kb: &mut Kb, me: u32, values: Vec<u32>) -> u32 {
    let mut v = values;
    let mut mask = THREADS / 2;
    let zero = kb.cu(0);
    while v.len() > 1 {
        let half = v.len() / 2;
        // A thread with the mask's bit keeps the upper half and gives its fellow the lower.
        let m = kb.cu(mask);
        let bit = kb.band(me, m);
        let upper = kb.une(bit, zero);
        v = (0..half)
            .map(|j| {
                let (lo, hi) = (v[j], v[j + half]);
                let give = kb.fselect(upper, lo, hi);
                let keep = kb.fselect(upper, hi, lo);
                let got = kb.subgroup_xor(give, mask);
                kb.fadd(keep, got)
            })
            .collect();
        mask /= 2;
    }
    let mut sum = v[0];
    while mask >= 1 {
        let got = kb.subgroup_xor(sum, mask);
        sum = kb.fadd(sum, got);
        mask /= 2;
    }
    sum
}

impl DeltaScan {
    pub fn groups(&self) -> [u32; 3] {
        [self.dim / self.columns, self.heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.dim.is_multiple_of(THREADS) && n.dim.is_multiple_of(n.columns), "a head's columns are shared evenly");
        assert!(n.columns.is_power_of_two() && n.columns <= THREADS && n.ahead >= 1, "columns a power of two to 32, a token at a time at least");
        let mut kb = Kb::new(THREADS);
        let scan = kb.storage(n.input, true);
        let gates = kb.storage(Elem::F32, true);
        let out = kb.storage(Elem::F32, false);
        let kept = (n.carry != Carry::None).then(|| kb.storage(Elem::F32, false));
        let f32t = kb.ty(Elem::F32);
        let (block, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let per = (n.dim / THREADS) as usize;
        let cols = n.columns as usize;
        let state: Vec<Vec<crate::Var>> = (0..per).map(|_| (0..cols).map(|_| kb.var(f32t)).collect()).collect();
        // Where this thread's numbers of the state are kept: row `me + 32 i`, column `block * columns + c`, a
        // column's rows side by side.
        let kept_at: Vec<Vec<u32>> = (0..per)
            .map(|i| {
                (0..cols)
                    .map(|c| {
                        let (dim, columns) = (kb.cu(n.dim), kb.cu(n.columns));
                        let row = kb.cu(i as u32 * THREADS);
                        let row = kb.add(row, me);
                        let column = kb.mul(block, columns);
                        let c = kb.cu(c as u32);
                        let column = kb.add(column, c);
                        let at = kb.mul(head, dim);
                        let at = kb.add(at, column);
                        let at = kb.mul(at, dim);
                        kb.add(at, row)
                    })
                    .collect()
            })
            .collect();
        let zero = kb.cf(0.0);
        for (row, places) in state.iter().zip(&kept_at) {
            for (v, at) in row.iter().zip(places) {
                let start = match (n.carry, kept) {
                    (Carry::Step, Some(kept)) => kb.load(kept, *at),
                    _ => zero,
                };
                kb.set(*v, start);
            }
        }
        // This thread's column (of the workgroup's), and whether it writes it.
        let lanes = THREADS / n.columns;
        let (lanes_u, zero_u) = (kb.cu(lanes), kb.cu(0));
        let mine = kb.udiv(me, lanes_u);
        let lane_in = kb.cu(lanes - 1);
        let lane_in = kb.band(me, lane_in);
        let writes = kb.ueq(lane_in, zero_u);
        let columns = kb.cu(n.columns);
        let first_column = kb.mul(block, columns);
        let my_column = kb.add(first_column, mine);
        let (heads, dim3, dim, two, one) = (kb.cu(n.heads), kb.cu(3 * n.dim), kb.cu(n.dim), kb.cu(2), kb.cu(1));
        // Where each column's sum is: its first thread.
        let holders: Vec<u32> = (0..n.columns).map(|c| kb.cu(c * lanes)).collect();
        let token_of = |kb: &mut Kb, s: u32| -> u32 {
            if n.reverse {
                let last = kb.cu(n.tokens - 1);
                kb.sub(last, s)
            } else {
                s
            }
        };
        let read = |kb: &mut Kb, token: u32| -> Token {
            let at = kb.mul(token, heads);
            let at = kb.add(at, head);
            let g_at = kb.mul(at, two);
            let beta_at = kb.add(g_at, one);
            let (g, beta) = (kb.load(gates, g_at), kb.load(gates, beta_at));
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
            let v_at = kb.add(base, dim);
            let v_at = kb.add(v_at, dim);
            let v_at = kb.add(v_at, my_column);
            let v = kb.load(scan, v_at);
            let out_at = kb.mul(at, dim);
            let out_at = kb.add(out_at, my_column);
            let decay = kb.exp(g);
            Token { decay, beta, q, k, v, out_at }
        };
        // A step: the state forgets, is read along the key, corrected toward the value along the key, and read by
        // the query. This thread's column's reading.
        let step = |kb: &mut Kb, t: &Token| -> u32 {
            let mut decayed = vec![Vec::with_capacity(cols); per];
            let mut sums = Vec::with_capacity(cols);
            for c in 0..cols {
                let mut sum = kb.cf(0.0);
                for i in 0..per {
                    let s = kb.get(state[i][c]);
                    let s = kb.fmul(s, t.decay);
                    let sk = kb.fmul(s, t.k[i]);
                    sum = kb.fadd(sum, sk);
                    decayed[i].push(s);
                }
                sums.push(sum);
            }
            let sum = transposed_sum(kb, me, sums);
            let delta = kb.fsub(t.v, sum);
            let delta = kb.fmul(delta, t.beta);
            let deltas: Vec<u32> = holders.iter().map(|h| kb.subgroup_from(delta, *h)).collect();
            let mut readings = Vec::with_capacity(cols);
            for (c, delta) in deltas.iter().enumerate() {
                let mut o = kb.cf(0.0);
                for i in 0..per {
                    let kd = kb.fmul(t.k[i], *delta);
                    let s = kb.fadd(decayed[i][c], kd);
                    kb.set(state[i][c], s);
                    let sq = kb.fmul(s, t.q[i]);
                    o = kb.fadd(o, sq);
                }
                readings.push(o);
            }
            transposed_sum(kb, me, readings)
        };
        let write = |kb: &mut Kb, done: Vec<(u32, u32)>| {
            kb.if_(writes, |kb| {
                for (at, o) in done {
                    kb.store(out, at, o);
                }
            });
        };
        let whole = n.tokens / n.ahead * n.ahead;
        let (from, to, ahead) = (kb.cu(0), kb.cu(whole), kb.cu(n.ahead));
        kb.for_range(from, to, ahead, |kb, s0| {
            let tokens: Vec<Token> = (0..n.ahead)
                .map(|j| {
                    let j = kb.cu(j);
                    let s = kb.add(s0, j);
                    let token = token_of(kb, s);
                    read(kb, token)
                })
                .collect();
            let done = tokens.iter().map(|t| (t.out_at, step(kb, t))).collect();
            write(kb, done);
        });
        let tokens: Vec<Token> = (whole..n.tokens)
            .map(|s| {
                let s = kb.cu(s);
                let token = token_of(&mut kb, s);
                read(&mut kb, token)
            })
            .collect();
        let done = tokens.iter().map(|t| (t.out_at, step(&mut kb, t))).collect();
        write(&mut kb, done);
        if let Some(kept) = kept {
            for (row, places) in state.iter().zip(&kept_at) {
                for (v, at) in row.iter().zip(places) {
                    let v = kb.get(*v);
                    kb.store(kept, *at, v);
                }
            }
        }
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_delta_kernels_assemble() {
        let prep = DeltaPrep {
            share: 1,
            tokens: 898,
            heads: 16,
            dim: 128,
            stride: 8224,
            b_at: 8192,
            a_at: 8208,
            elem: Elem::Bf16,
            reverse: false,
            raw: false,
            input: Elem::F16,
            carry: Carry::None,
        };
        assert_eq!((prep.kernel().buffers, prep.groups()), (5, [898, 16, 1]));
        let reversed = DeltaPrep { reverse: true, raw: true, ..prep };
        // Two heads of values a head of queries and keys (Qwen3.5 9B).
        let shared = DeltaPrep { share: 2, ..prep };
        assert_eq!((shared.kernel().buffers, shared.groups()), (5, prep.groups()));
        for carry in [Carry::Keep, Carry::Step] {
            let tokens = if carry == Carry::Step { 1 } else { 2 };
            assert_eq!(DeltaPrep { carry, tokens, ..prep }.kernel().buffers, 6);
            let scan = DeltaScan { tokens, heads: 16, dim: 128, columns: 4, ahead: 4, reverse: false, input: Elem::F16, carry };
            assert_eq!(scan.kernel().buffers, 4);
        }
        assert_eq!(reversed.kernel().buffers, 6);
        let scan = DeltaScan { tokens: 898, heads: 16, dim: 128, columns: 4, ahead: 4, reverse: true, input: Elem::F16, carry: Carry::None };
        let k = scan.kernel();
        assert!(k.needs.subgroup && k.buffers == 3);
        assert_eq!(scan.groups(), [32, 16, 1]);
    }
}
