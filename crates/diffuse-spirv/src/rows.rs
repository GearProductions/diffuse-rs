//! The kernels between the products, a token's row at a time: the norm with the timestep's shift and scale, the
//! norm and rotation of queries and keys, the gated activation. Plain arithmetic in floats, one rounding at the
//! store. They move memory and little else: what matters is that each reads and writes its numbers once.

use crate::{Elem, Kb, Kernel};

/// Threads of a workgroup here: one subgroup, so that a sum over the workgroup is one instruction.
const THREADS: u32 = 32;

/// LayerNorm without weights over each token's `width` numbers, then `(1 + scale) * x + shift`:
/// what opens every block. Buffers: the tokens, the shift and scale (`width` numbers each, in one buffer), the
/// result.
#[derive(Clone, Copy, Debug)]
pub struct Norm {
    pub tokens: u32,
    pub width: u32,
    /// The type of the tokens and of the result.
    pub elem: Elem,
    /// The type of the shift and scale, and where each starts in their buffer.
    pub mods: Elem,
    pub shift_at: u32,
    pub scale_at: u32,
    pub eps: f32,
}

impl Norm {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let mods = kb.storage(n.mods, true);
        let out = kb.storage(n.elem, false);
        let f32t = kb.ty(Elem::F32);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step) = (kb.cu(n.width), kb.cu(THREADS));
        let base = kb.mul(token, width);
        let count = kb.cf(n.width as f32);

        // The mean, then the spread about it (two passes: the squares less the mean's square would lose digits).
        let sum = kb.var(f32t);
        let zero = kb.cf(0.0);
        kb.set(sum, zero);
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let (v, s) = (kb.load(x, at), kb.get(sum));
            let s = kb.fadd(s, v);
            kb.set(sum, s);
        });
        let mine = kb.get(sum);
        let all = kb.subgroup_add(mine);
        let mean = kb.fdiv(all, count);
        kb.set(sum, zero);
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let v = kb.load(x, at);
            let d = kb.fsub(v, mean);
            let (d2, s) = (kb.fmul(d, d), kb.get(sum));
            let s = kb.fadd(s, d2);
            kb.set(sum, s);
        });
        let mine = kb.get(sum);
        let all = kb.subgroup_add(mine);
        let var = kb.fdiv(all, count);
        let eps = kb.cf(n.eps);
        let var = kb.fadd(var, eps);
        let by = kb.inv_sqrt(var);

        let (shift_at, scale_at, one) = (kb.cu(n.shift_at), kb.cu(n.scale_at), kb.cf(1.0));
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let v = kb.load(x, at);
            let v = kb.fsub(v, mean);
            let v = kb.fmul(v, by);
            let (sh, sc) = (kb.add(shift_at, i), kb.add(scale_at, i));
            let (sh, sc) = (kb.load(mods, sh), kb.load(mods, sc));
            let sc = kb.fadd(one, sc);
            let v = kb.fmul(v, sc);
            let v = kb.fadd(v, sh);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// A norm by the root mean square with a learnt weight: each token's `width` numbers divided by their root mean
/// square and multiplied by the weights (a language model's norm). Buffers: the tokens, the weights (`width`
/// numbers), the result.
#[derive(Clone, Copy, Debug)]
pub struct RmsNorm {
    pub tokens: u32,
    pub width: u32,
    /// The type of the tokens and of the result.
    pub elem: Elem,
    /// The type of the weights.
    pub weights: Elem,
    pub eps: f32,
}

impl RmsNorm {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        if n.width.is_multiple_of(THREADS) && n.width / THREADS <= HELD {
            return self.held();
        }
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let weights = kb.storage(n.weights, true);
        let out = kb.storage(n.elem, false);
        let f32t = kb.ty(Elem::F32);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step) = (kb.cu(n.width), kb.cu(THREADS));
        let base = kb.mul(token, width);
        let (count, eps, zero) = (kb.cf(n.width as f32), kb.cf(n.eps), kb.cf(0.0));
        let sum = kb.var(f32t);
        kb.set(sum, zero);
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let v = kb.load(x, at);
            let (v2, s) = (kb.fmul(v, v), kb.get(sum));
            let s = kb.fadd(s, v2);
            kb.set(sum, s);
        });
        let mine = kb.get(sum);
        let all = kb.subgroup_add(mine);
        let mean = kb.fdiv(all, count);
        let mean = kb.fadd(mean, eps);
        let by = kb.inv_sqrt(mean);
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let (v, w) = (kb.load(x, at), kb.load(weights, i));
            let v = kb.fmul(v, by);
            let v = kb.fmul(v, w);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// The most numbers a thread holds at once (a row of 2048 over 32 threads).
const HELD: u32 = 64;

impl RmsNorm {
    /// The kernel for a row a thread can hold whole: its numbers read once, all their reads issued before the
    /// first is used, and kept for the second pass.
    fn held(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let weights = kb.storage(n.weights, true);
        let out = kb.storage(n.elem, false);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let width = kb.cu(n.width);
        let base = kb.mul(token, width);
        let base = kb.add(base, me);
        let at: Vec<(u32, u32)> = (0..n.width / THREADS)
            .map(|i| {
                let i = kb.cu(i * THREADS);
                (kb.add(base, i), kb.add(me, i))
            })
            .collect();
        let values: Vec<u32> = at.iter().map(|(a, _)| kb.load(x, *a)).collect();
        let mut sum = kb.cf(0.0);
        for v in &values {
            let v2 = kb.fmul(*v, *v);
            sum = kb.fadd(sum, v2);
        }
        let all = kb.subgroup_add(sum);
        let (count, eps) = (kb.cf(n.width as f32), kb.cf(n.eps));
        let mean = kb.fdiv(all, count);
        let mean = kb.fadd(mean, eps);
        let by = kb.inv_sqrt(mean);
        for (v, (a, i)) in values.iter().zip(&at) {
            let w = kb.load(weights, *i);
            let v = kb.fmul(*v, by);
            let v = kb.fmul(v, w);
            kb.store(out, *a, v);
        }
        kb.finish()
    }
}

/// A norm by the root mean square with a learnt weight, times the timestep's `1 + scale`: what opens each half of
/// a Z-Image block. Buffers: the tokens, the weights (`width` numbers), the modulation (the scale at `scale_at`),
/// the result.
#[derive(Clone, Copy, Debug)]
pub struct RmsScale {
    pub tokens: u32,
    pub width: u32,
    /// The type of the tokens and of the result.
    pub elem: Elem,
    /// The type of the weights and of the modulation.
    pub weights: Elem,
    pub scale_at: u32,
    pub eps: f32,
}

impl RmsScale {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let weights = kb.storage(n.weights, true);
        let mods = kb.storage(n.weights, true);
        let out = kb.storage(n.elem, false);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step) = (kb.cu(n.width), kb.cu(THREADS));
        let base = kb.mul(token, width);
        let by = rms(&mut kb, x, base, width, step, me, n.width, n.eps);
        let (scale_at, one) = (kb.cu(n.scale_at), kb.cf(1.0));
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let (v, w) = (kb.load(x, at), kb.load(weights, i));
            let s = kb.add(scale_at, i);
            let s = kb.load(mods, s);
            let s = kb.fadd(one, s);
            let v = kb.fmul(v, by);
            let v = kb.fmul(v, w);
            let v = kb.fmul(v, s);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// What closes each half of a Z-Image block: `start + gate * w * y / rms(y)`, the layer's result `y` normed by
/// its root mean square with learnt weights, gated by `tanh` of the timestep's gate (or not gated, in a block
/// without modulation) and added to the block's stream. Buffers: the start, `y`, the weights (`width` numbers),
/// the modulation where there is a gate (the gate at `gate_at`), the result.
#[derive(Clone, Copy, Debug)]
pub struct NormGateAdd {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub weights: Elem,
    pub gate_at: Option<u32>,
    pub eps: f32,
}

impl NormGateAdd {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let start = kb.storage(n.elem, true);
        let y = kb.storage(n.elem, true);
        let weights = kb.storage(n.weights, true);
        let mods = n.gate_at.map(|_| kb.storage(n.weights, true));
        let out = kb.storage(n.elem, false);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step) = (kb.cu(n.width), kb.cu(THREADS));
        let base = kb.mul(token, width);
        let by = rms(&mut kb, y, base, width, step, me, n.width, n.eps);
        let gate_at = n.gate_at.map(|at| kb.cu(at));
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let (v, w, s) = (kb.load(y, at), kb.load(weights, i), kb.load(start, at));
            let v = kb.fmul(v, by);
            let v = kb.fmul(v, w);
            let v = match (mods, gate_at) {
                (Some(mods), Some(gate_at)) => {
                    let g = kb.add(gate_at, i);
                    let g = kb.load(mods, g);
                    let g = kb.tanh(g);
                    kb.fmul(v, g)
                }
                _ => v,
            };
            let v = kb.fadd(s, v);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// `1 / sqrt(mean(x^2) + eps)` over a token's row starting at `base`, summed by the workgroup's one subgroup.
#[allow(clippy::too_many_arguments)]
fn rms(kb: &mut Kb, x: crate::Buf, base: u32, width: u32, step: u32, me: u32, numbers: u32, eps: f32) -> u32 {
    let f32t = kb.ty(Elem::F32);
    let (count, eps, zero) = (kb.cf(numbers as f32), kb.cf(eps), kb.cf(0.0));
    let sum = kb.var(f32t);
    kb.set(sum, zero);
    kb.for_range(me, width, step, |kb, i| {
        let at = kb.add(base, i);
        let v = kb.load(x, at);
        let (v2, s) = (kb.fmul(v, v), kb.get(sum));
        let s = kb.fadd(s, v2);
        kb.set(sum, s);
    });
    let mine = kb.get(sum);
    let all = kb.subgroup_add(mine);
    let mean = kb.fdiv(all, count);
    let mean = kb.fadd(mean, eps);
    kb.inv_sqrt(mean)
}

/// Which of the two a `QkRope` kernel works on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Both,
    Queries,
    Keys,
}

/// Queries and keys made ready for attention, in place: each head's `dim` numbers divided by their root mean
/// square and multiplied by the head's learnt scale, then turned pair by pair by the token's position (RoPE).
///
/// A token's row is `stride` numbers; its queries start at `q_at` and its keys at `k_at`, `heads` x `dim` each.
/// Buffers: the rows; the queries' scale and the keys' (`dim` numbers each); the rotations, floats, a cosine and
/// a sine for every pair of every token (`tokens` x `dim / 2` x 2).
#[derive(Clone, Copy, Debug)]
pub struct QkRope {
    pub tokens: u32,
    pub heads: u32,
    pub dim: u32,
    pub stride: u32,
    pub q_at: u32,
    pub k_at: u32,
    pub elem: Elem,
    /// The type of the learnt scales.
    pub scales: Elem,
    pub eps: f32,
    /// How a head's numbers pair up for the rotation: false, each with its neighbour (numbers `2 p` and
    /// `2 p + 1`, FLUX's way); true, each of the first half with its fellow of the second (`p` and `p + dim / 2`,
    /// the language models' way).
    pub halves: bool,
    /// Queries, keys, or both: a model whose keys have fewer heads than its queries runs the kernel once for
    /// each, with each one's `heads`.
    pub side: Side,
    /// A head's first numbers that are turned (`dim` for all of them; Qwen3.5 turns a quarter): the rest are
    /// normed and scaled only, and the rotations' buffer holds `turned / 2` pairs a token.
    pub turned: u32,
    /// The tokens' places are not their rows: an extra buffer last (unsigned integers) holds the first token's
    /// place as its second number (a language model writing its tokens one at a time).
    pub position: bool,
}

impl QkRope {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, self.heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.dim.is_multiple_of(2 * THREADS), "a head's pairs are shared evenly between the threads");
        assert!(n.turned.is_multiple_of(2) && n.turned <= n.dim, "the turned numbers are pairs of the head's");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, false);
        let q_scale = kb.storage(n.scales, true);
        let k_scale = kb.storage(n.scales, true);
        let turns = kb.storage(Elem::F32, true);
        let step_buf = n.position.then(|| kb.storage(Elem::U32, true));
        let f32t = kb.ty(Elem::F32);
        let (token, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (stride, dim, two) = (kb.cu(n.stride), kb.cu(n.dim), kb.cu(2));
        let row = kb.mul(token, stride);
        let in_row = kb.mul(head, dim);
        // This thread's pairs: `me`, `me + 32`... of the head's `dim / 2`. A pair's two numbers are `first` and
        // `first + apart`.
        let (pairs, step) = (kb.cu(n.dim / 2), kb.cu(THREADS));
        let (spread, apart) = if n.halves { (kb.cu(1), kb.cu(n.dim / 2)) } else { (kb.cu(2), kb.cu(1)) };
        let (count, eps, zero, one) = (kb.cf(n.dim as f32), kb.cf(n.eps), kb.cf(0.0), kb.cu(1));
        // The turned pairs: of the first `turned` numbers, paired the same way.
        let (turned_pairs, turned_apart) = (kb.cu(n.turned / 2), if n.halves { kb.cu(n.turned / 2) } else { apart });
        let turned = kb.cu(n.turned);
        let place = match step_buf {
            Some(step) => {
                let one = kb.cu(1);
                let first = kb.load_u32(step, one);
                kb.add(first, token)
            }
            None => token,
        };
        let turn_row = kb.mul(place, turned);
        let sides = [(n.q_at, q_scale, Side::Keys), (n.k_at, k_scale, Side::Queries)];
        for (start, scale, _) in sides.into_iter().filter(|(_, _, other)| n.side != *other) {
            let start = kb.cu(start);
            let base = kb.add(row, start);
            let base = kb.add(base, in_row);
            let sum = kb.var(f32t);
            kb.set(sum, zero);
            kb.for_range(me, pairs, step, |kb, p| {
                let i = kb.mul(p, spread);
                let at = kb.add(base, i);
                let at1 = kb.add(at, apart);
                let (a, b) = (kb.load(x, at), kb.load(x, at1));
                let (a2, b2) = (kb.fmul(a, a), kb.fmul(b, b));
                let s = kb.get(sum);
                let s = kb.fadd(s, a2);
                let s = kb.fadd(s, b2);
                kb.set(sum, s);
            });
            let mine = kb.get(sum);
            let all = kb.subgroup_add(mine);
            let mean = kb.fdiv(all, count);
            let mean = kb.fadd(mean, eps);
            let by = kb.inv_sqrt(mean);
            kb.for_range(me, turned_pairs, step, |kb, p| {
                let i = kb.mul(p, spread);
                let i1 = kb.add(i, turned_apart);
                let (at, at1) = (kb.add(base, i), kb.add(base, i1));
                let (a, b) = (kb.load(x, at), kb.load(x, at1));
                let (sa, sb) = (kb.load(scale, i), kb.load(scale, i1));
                let (a, b) = (kb.fmul(a, by), kb.fmul(b, by));
                let (a, b) = (kb.fmul(a, sa), kb.fmul(b, sb));
                // (a, b) turned by the pair's angle: (a cos - b sin, a sin + b cos).
                let t = kb.mul(p, two);
                let t = kb.add(turn_row, t);
                let t1 = kb.add(t, one);
                let (cos, sin) = (kb.load(turns, t), kb.load(turns, t1));
                let (ac, bs, as_, bc) = (kb.fmul(a, cos), kb.fmul(b, sin), kb.fmul(a, sin), kb.fmul(b, cos));
                let (ra, rb) = (kb.fsub(ac, bs), kb.fadd(as_, bc));
                kb.store(x, at, ra);
                kb.store(x, at1, rb);
            });
            if n.turned < n.dim {
                let first = kb.add(turned, me);
                kb.for_range(first, dim, step, |kb, i| {
                    let at = kb.add(base, i);
                    let (v, s) = (kb.load(x, at), kb.load(scale, i));
                    let v = kb.fmul(v, by);
                    let v = kb.fmul(v, s);
                    kb.store(x, at, v);
                });
            }
        }
        kb.finish()
    }
}

/// The gated activation of the MLPs: `silu(a) * b`, `a` and `b` the two halves of what the layer before made.
///
/// A token's row of the input is `stride` numbers, its `a` start at `a_at` and its `b` right after them, `width`
/// each; the result goes to `out_at` of the token's row of `out_stride` numbers. Buffers: the input, the result.
#[derive(Clone, Copy, Debug)]
pub struct Gated {
    pub tokens: u32,
    pub width: u32,
    pub stride: u32,
    pub a_at: u32,
    pub out_stride: u32,
    pub out_at: u32,
    pub elem: Elem,
}

/// Numbers a thread of `Gated` takes, one after the other.
const RUN: u32 = 8;

impl Gated {
    pub fn groups(&self) -> [u32; 3] {
        [self.width.div_ceil(THREADS * RUN), self.tokens, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (chunk, token, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (per_group, run, width) = (kb.cu(THREADS * RUN), kb.cu(RUN), kb.cu(n.width));
        let first = kb.mul(chunk, per_group);
        let mine = kb.mul(me, run);
        let first = kb.add(first, mine);
        let end = kb.add(first, run);
        let end = kb.umin(end, width);
        let (stride, a_at, out_stride, out_at) = (kb.cu(n.stride), kb.cu(n.a_at), kb.cu(n.out_stride), kb.cu(n.out_at));
        let row = kb.mul(token, stride);
        let a_base = kb.add(row, a_at);
        let b_base = kb.add(a_base, width);
        let out_row = kb.mul(token, out_stride);
        let out_base = kb.add(out_row, out_at);
        let (one_u, one, zero) = (kb.cu(1), kb.cf(1.0), kb.cf(0.0));
        kb.for_range(first, end, one_u, |kb, i| {
            let (ia, ib, io) = (kb.add(a_base, i), kb.add(b_base, i), kb.add(out_base, i));
            let (a, b) = (kb.load(x, ia), kb.load(x, ib));
            // silu(a) = a / (1 + exp(-a)).
            let minus = kb.fsub(zero, a);
            let e = kb.exp(minus);
            let d = kb.fadd(one, e);
            let s = kb.fdiv(a, d);
            let v = kb.fmul(s, b);
            kb.store(out, io, v);
        });
        kb.finish()
    }
}

/// A step of a sampling, number by number. Guided, with two passes: `state += by * (without + guidance * (with -
/// without))`. With one pass (a model distilled to sample without guidance): `state += by * prediction`. The
/// state is kept in floats and written again as the next pass's input. `by` (the step in time, negative towards
/// the image) and `guidance` are the first two floats of a buffer read when the kernel runs, so that a
/// sampling's steps are one kernel bound to a step's row of that buffer.
///
/// Buffers: the predictions (`numbers` without the prompt, then `numbers` with it; or one pass's `numbers`), the
/// state (floats, read and written), the next input (`numbers`, of the predictions' type), the step's two floats.
#[derive(Clone, Copy, Debug)]
pub struct Guided {
    pub numbers: u32,
    pub elem: Elem,
    /// 2 for a guided step, 1 for a plain one.
    pub passes: u32,
}

impl Guided {
    pub fn groups(&self) -> [u32; 3] {
        [self.numbers.div_ceil(THREADS * RUN), 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.passes == 1 || n.passes == 2, "a step has one pass, or two for guidance");
        let mut kb = Kb::new(THREADS);
        let predictions = kb.storage(n.elem, true);
        let state = kb.storage(Elem::F32, false);
        let next = kb.storage(n.elem, false);
        let step = kb.storage(Elem::F32, true);
        let (chunk, me) = (kb.workgroup_id(0), kb.local_index());
        let (per_group, run, numbers) = (kb.cu(THREADS * RUN), kb.cu(RUN), kb.cu(n.numbers));
        let first = kb.mul(chunk, per_group);
        let mine = kb.mul(me, run);
        let first = kb.add(first, mine);
        let end = kb.add(first, run);
        let end = kb.umin(end, numbers);
        let (zero, one) = (kb.cu(0), kb.cu(1));
        let (by, guidance) = (kb.load(step, zero), kb.load(step, one));
        kb.for_range(first, end, one, |kb, i| {
            let (mut v, x) = (kb.load(predictions, i), kb.load(state, i));
            if n.passes == 2 {
                let with_at = kb.add(i, numbers);
                let with = kb.load(predictions, with_at);
                let d = kb.fsub(with, v);
                let d = kb.fmul(d, guidance);
                v = kb.fadd(v, d);
            }
            let v = kb.fmul(v, by);
            let x = kb.fadd(x, v);
            kb.store(state, i, x);
            kb.store(next, i, x);
        });
        kb.finish()
    }
}

/// What closes a block: `a + b`, number by number, over `tokens` rows of `width`. Buffers: `a`, `b`, the result.
#[derive(Clone, Copy, Debug)]
pub struct Add {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
}

impl Add {
    pub fn groups(&self) -> [u32; 3] {
        [self.width.div_ceil(THREADS * RUN), self.tokens, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let a = kb.storage(n.elem, true);
        let b = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (chunk, token, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (per_group, run, width, one) = (kb.cu(THREADS * RUN), kb.cu(RUN), kb.cu(n.width), kb.cu(1));
        let first = kb.mul(chunk, per_group);
        let mine = kb.mul(me, run);
        let first = kb.add(first, mine);
        let end = kb.add(first, run);
        let end = kb.umin(end, width);
        let row = kb.mul(token, width);
        kb.for_range(first, end, one, |kb, i| {
            let at = kb.add(row, i);
            let (x, y) = (kb.load(a, at), kb.load(b, at));
            let v = kb.fadd(x, y);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// What closes an attention whose layer has a bias (Kandinsky 5's): `x + gate * a`, rounded, then `+ bias`,
/// rounded again, as the reference rounds each sum. The gates are `width` numbers of their own type at `gate_at`
/// of their buffer, the bias `width` floats. Buffers: `x`, `a`, the gates, the bias, the result.
#[derive(Clone, Copy, Debug)]
pub struct GateAdd {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub gates: Elem,
    pub gate_at: u32,
}

impl GateAdd {
    pub fn groups(&self) -> [u32; 3] {
        [self.width.div_ceil(THREADS * RUN), self.tokens, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let a = kb.storage(n.elem, true);
        let gates = kb.storage(n.gates, true);
        let bias = kb.storage(Elem::F32, true);
        let out = kb.storage(n.elem, false);
        let (chunk, token, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (per_group, run, width, one) = (kb.cu(THREADS * RUN), kb.cu(RUN), kb.cu(n.width), kb.cu(1));
        let first = kb.mul(chunk, per_group);
        let mine = kb.mul(me, run);
        let first = kb.add(first, mine);
        let end = kb.add(first, run);
        let end = kb.umin(end, width);
        let (row, gate_at) = (kb.mul(token, width), kb.cu(n.gate_at));
        kb.for_range(first, end, one, |kb, i| {
            let at = kb.add(row, i);
            let g = kb.add(gate_at, i);
            let (v, y, g, b) = (kb.load(x, at), kb.load(a, at), kb.load(gates, g), kb.load(bias, i));
            let by = kb.fmul(g, y);
            let v = kb.fadd(v, by);
            let v = kb.nearest(n.elem, v);
            let v = kb.fadd(v, b);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// Rows copied as they are: `tokens` rows of `width` numbers. Buffers: the rows, where they go.
#[derive(Clone, Copy, Debug)]
pub struct Copy {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
}

impl Copy {
    pub fn groups(&self) -> [u32; 3] {
        [self.width.div_ceil(THREADS * RUN), self.tokens, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let from = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (chunk, token, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (per_group, run, width, one) = (kb.cu(THREADS * RUN), kb.cu(RUN), kb.cu(n.width), kb.cu(1));
        let first = kb.mul(chunk, per_group);
        let mine = kb.mul(me, run);
        let first = kb.add(first, mine);
        let end = kb.add(first, run);
        let end = kb.umin(end, width);
        let row = kb.mul(token, width);
        kb.for_range(first, end, one, |kb, i| {
            let at = kb.add(row, i);
            let v = kb.load(from, at);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// What closes a Gated DeltaNet (Qwen3.5's linear attention): each head's `dim` numbers of the recurrence's result
/// divided by their root mean square, multiplied by the learnt weights and gated by `silu(z)`, `z` from the layer's
/// first product. Buffers: the result (floats, a token's heads one after another), the product's rows (`z` at
/// `z_at` of rows of `z_stride`, `heads * dim` numbers), the weights (`dim`), what goes to the layer's last product
/// (`tokens` x `heads * dim`).
#[derive(Clone, Copy, Debug)]
pub struct GatedNorm {
    pub tokens: u32,
    pub heads: u32,
    pub dim: u32,
    pub z_stride: u32,
    pub z_at: u32,
    pub elem: Elem,
    pub weights: Elem,
    pub eps: f32,
}

impl GatedNorm {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, self.heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let o = kb.storage(Elem::F32, true);
        let z = kb.storage(n.elem, true);
        let weights = kb.storage(n.weights, true);
        let out = kb.storage(n.elem, false);
        let (token, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (dim, width, step) = (kb.cu(n.dim), kb.cu(n.heads * n.dim), kb.cu(THREADS));
        let row = kb.mul(token, width);
        let in_head = kb.mul(head, dim);
        let base = kb.add(row, in_head);
        let by = rms(&mut kb, o, base, dim, step, me, n.dim, n.eps);
        let (z_stride, z_at) = (kb.cu(n.z_stride), kb.cu(n.z_at));
        let z_row = kb.mul(token, z_stride);
        let z_base = kb.add(z_row, z_at);
        let z_base = kb.add(z_base, in_head);
        kb.for_range(me, dim, step, |kb, i| {
            let (at, z_at) = (kb.add(base, i), kb.add(z_base, i));
            let (v, w, g) = (kb.load(o, at), kb.load(weights, i), kb.load(z, z_at));
            let v = kb.fmul(v, by);
            let v = kb.fmul(v, w);
            let g = kb.silu(g);
            let v = kb.fmul(v, g);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// An attention's result gated, number by number: `x * sigmoid(gate)` (Qwen3.5's gated attention), the gates at
/// `gate_at` of rows of `stride`. Buffers: the result (`tokens` x `width`), the gates' rows, where it goes.
#[derive(Clone, Copy, Debug)]
pub struct SigmoidGate {
    pub tokens: u32,
    pub width: u32,
    pub stride: u32,
    pub gate_at: u32,
    pub elem: Elem,
}

impl SigmoidGate {
    pub fn groups(&self) -> [u32; 3] {
        [self.width.div_ceil(THREADS * RUN), self.tokens, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let gates = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (chunk, token, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (per_group, run, width, one) = (kb.cu(THREADS * RUN), kb.cu(RUN), kb.cu(n.width), kb.cu(1));
        let first = kb.mul(chunk, per_group);
        let mine = kb.mul(me, run);
        let first = kb.add(first, mine);
        let end = kb.add(first, run);
        let end = kb.umin(end, width);
        let row = kb.mul(token, width);
        let (stride, gate_at) = (kb.cu(n.stride), kb.cu(n.gate_at));
        let gate_row = kb.mul(token, stride);
        let gate_row = kb.add(gate_row, gate_at);
        kb.for_range(first, end, one, |kb, i| {
            let (at, g) = (kb.add(row, i), kb.add(gate_row, i));
            let (v, g) = (kb.load(x, at), kb.load(gates, g));
            let g = kb.sigmoid(g);
            let v = kb.fmul(v, g);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// ACE Music's refiner: in a DiT's last layers, each audio token's query (as the layer's mixer saw it) also reads
/// `keys` learnt rows, an attention of its own per head, and the result times a learnt scale is added to the
/// mixer's. Here that is added to the layer's stream instead, which the mixer's last product then adds to: the
/// same sum. Rows before `first` (the text and the time) are the stream as it is. Buffers: the queries (`heads` x
/// `dim` at `q_at` of rows of `q_stride`), the learnt keys and values (`keys` rows of `heads * dim` each), the
/// scale (one float), the stream, where it goes.
#[derive(Clone, Copy, Debug)]
pub struct Refine {
    pub tokens: u32,
    pub first: u32,
    pub heads: u32,
    pub dim: u32,
    pub q_stride: u32,
    pub q_at: u32,
    pub keys: u32,
    pub elem: Elem,
}

impl Refine {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, self.heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.dim.is_multiple_of(THREADS), "a head's numbers are shared evenly between the threads");
        let mut kb = Kb::new(THREADS);
        let q = kb.storage(n.elem, true);
        let keys = kb.storage(n.elem, true);
        let values = kb.storage(n.elem, true);
        let scale = kb.storage(Elem::F32, true);
        let stream = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (token, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (dim, width) = (kb.cu(n.dim), kb.cu(n.heads * n.dim));
        let in_head = kb.mul(head, dim);
        let per = n.dim / THREADS;
        let (q_stride, q_at) = (kb.cu(n.q_stride), kb.cu(n.q_at));
        let q_row = kb.mul(token, q_stride);
        let q_row = kb.add(q_row, q_at);
        let q_row = kb.add(q_row, in_head);
        let mine: Vec<u32> = (0..per)
            .map(|i| {
                let i = kb.cu(i * THREADS);
                kb.add(i, me)
            })
            .collect();
        let query: Vec<u32> = mine
            .iter()
            .map(|i| {
                let at = kb.add(q_row, *i);
                kb.load(q, at)
            })
            .collect();
        // The scores, their largest, the weights and their sum.
        let by = kb.cf(1.0 / (n.dim as f32).sqrt());
        let mut scores = Vec::new();
        for j in 0..n.keys {
            let row = kb.cu(j * n.heads * n.dim);
            let row = kb.add(row, in_head);
            let mut sum = kb.cf(0.0);
            for (i, v) in mine.iter().zip(&query) {
                let at = kb.add(row, *i);
                let k = kb.load(keys, at);
                let p = kb.fmul(*v, k);
                sum = kb.fadd(sum, p);
            }
            let all = kb.subgroup_add(sum);
            scores.push(kb.fmul(all, by));
        }
        let mut largest = scores[0];
        for s in &scores[1..] {
            largest = kb.fmax(largest, *s);
        }
        let mut total = kb.cf(0.0);
        let weights: Vec<u32> = scores
            .iter()
            .map(|s| {
                let d = kb.fsub(*s, largest);
                let w = kb.exp(d);
                total = kb.fadd(total, w);
                w
            })
            .collect();
        let zero = kb.cu(0);
        let s = kb.load(scale, zero);
        let s = kb.fdiv(s, total);
        let (tokens_first, row) = (kb.cu(n.first), kb.mul(token, width));
        let audio = kb.uge(token, tokens_first);
        let base = kb.add(row, in_head);
        for i in &mine {
            let mut u = kb.cf(0.0);
            for (j, w) in weights.iter().enumerate() {
                let at = kb.cu(j as u32 * n.heads * n.dim);
                let at = kb.add(at, in_head);
                let at = kb.add(at, *i);
                let v = kb.load(values, at);
                let p = kb.fmul(*w, v);
                u = kb.fadd(u, p);
            }
            let at = kb.add(base, *i);
            let x = kb.load(stream, at);
            let u = kb.fmul(u, s);
            let refined = kb.fadd(x, u);
            let v = kb.fselect(audio, refined, x);
            kb.store(out, at, v);
        }
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_row_kernels_assemble() {
        let norm = Norm { tokens: 4608, width: 3072, elem: Elem::Bf16, mods: Elem::F32, shift_at: 0, scale_at: 3072, eps: 1e-6 };
        let k = norm.kernel();
        assert!(k.needs.subgroup && k.needs.threads == 32 && k.buffers == 3);
        let qk = QkRope {
            tokens: 4608,
            heads: 24,
            dim: 128,
            stride: 27648,
            q_at: 0,
            k_at: 3072,
            elem: Elem::Bf16,
            scales: Elem::Bf16,
            eps: 1e-6,
            halves: false,
            side: Side::Both,
            turned: 128,
            position: false,
        };
        assert_eq!((qk.kernel().buffers, qk.groups()), (4, [4608, 24, 1]));
        let gated = Gated { tokens: 4608, width: 9216, stride: 27648, a_at: 9216, out_stride: 12288, out_at: 3072, elem: Elem::Bf16 };
        assert_eq!((gated.kernel().buffers, gated.groups()), (2, [36, 4608, 1]));
        let add = Add { tokens: 4608, width: 3072, elem: Elem::Bf16 };
        assert_eq!((add.kernel().buffers, add.groups()), (3, [12, 4608, 1]));
        let guided = Guided { numbers: 4096 * 128, elem: Elem::Bf16, passes: 2 };
        assert_eq!((guided.kernel().buffers, guided.groups()), (4, [2048, 1, 1]));
        let plain = Guided { passes: 1, ..guided };
        assert_eq!((plain.kernel().buffers, plain.groups()), (4, [2048, 1, 1]));
        assert!(plain.kernel().words.len() < guided.kernel().words.len());
        let scale = RmsScale { tokens: 4128, width: 3840, elem: Elem::Bf16, weights: Elem::Bf16, scale_at: 0, eps: 1e-5 };
        assert_eq!((scale.kernel().buffers, scale.groups()), (4, [4128, 1, 1]));
        let gated = NormGateAdd { tokens: 4128, width: 3840, elem: Elem::Bf16, weights: Elem::Bf16, gate_at: Some(3840), eps: 1e-5 };
        let plain = NormGateAdd { gate_at: None, ..gated };
        assert_eq!((gated.kernel().buffers, plain.kernel().buffers), (5, 4));
        let closing = GateAdd { tokens: 4096, width: 2560, elem: Elem::Bf16, gates: Elem::Bf16, gate_at: 5120 };
        assert_eq!((closing.kernel().buffers, closing.groups()), (5, [10, 4096, 1]));
        let gated = GatedNorm { tokens: 898, heads: 16, dim: 128, z_stride: 8224, z_at: 6144, elem: Elem::Bf16, weights: Elem::Bf16, eps: 1e-6 };
        assert_eq!((gated.kernel().buffers, gated.groups()), (4, [898, 16, 1]));
        let gate = SigmoidGate { tokens: 898, width: 2048, stride: 5120, gate_at: 2048, elem: Elem::Bf16 };
        assert_eq!((gate.kernel().buffers, gate.groups()), (3, [8, 898, 1]));
        let refine = Refine { tokens: 898, first: 130, heads: 8, dim: 256, q_stride: 5120, q_at: 0, keys: 16, elem: Elem::Bf16 };
        assert_eq!((refine.kernel().buffers, refine.groups()), (6, [898, 8, 1]));
        let copy = Copy { tokens: 128, width: 3840, elem: Elem::Bf16 };
        assert_eq!((copy.kernel().buffers, copy.groups()), (2, [15, 128, 1]));
    }
}
