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
        self.kernel_of(self.elem)
    }

    /// The kernel for tokens held in another type than the result's (a stream kept in floats).
    pub fn kernel_of(&self, tokens: Elem) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(tokens, true);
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
/// a Z-Image block; plus its shift in a MOSS-Image block. Buffers: the tokens, the weights (`width` numbers), the
/// modulation (the scale at `scale_at`, the shift, if there is one, at `shift_at`), the result.
#[derive(Clone, Copy, Debug)]
pub struct RmsScale {
    pub tokens: u32,
    pub width: u32,
    /// The type of the tokens and of the result.
    pub elem: Elem,
    /// The type of the weights and of the modulation.
    pub weights: Elem,
    pub scale_at: u32,
    pub shift_at: Option<u32>,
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
            let mut v = kb.fmul(v, s);
            if let Some(shift_at) = n.shift_at {
                let at = kb.cu(shift_at);
                let at = kb.add(at, i);
                let shift = kb.load(mods, at);
                v = kb.fadd(v, shift);
            }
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

/// What closes each half of a Gemma 4 layer ("sandwich" norms: a norm after the layer as well as before):
/// `start + w * y / rms(y)`, then, where the layer has one, the whole times its learnt scalar (rounded to the
/// stream's type in between, as the reference rounds the sum). Buffers: the start, `y`, the weights (`width`
/// numbers, then the scalar when `scalar`), the result; with `also`, a second place for the result, rows of
/// `also.0` numbers at `also.1` of each (a state the model's reader takes, laid beside the others).
#[derive(Clone, Copy, Debug)]
pub struct Sandwich {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub weights: Elem,
    pub eps: f32,
    pub scalar: bool,
    pub also: Option<(u32, u32)>,
}

impl Sandwich {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let start = kb.storage(n.elem, true);
        let y = kb.storage(n.elem, true);
        let weights = kb.storage(n.weights, true);
        let out = kb.storage(n.elem, false);
        let also = n.also.map(|_| kb.storage(n.elem, false));
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step) = (kb.cu(n.width), kb.cu(THREADS));
        let base = kb.mul(token, width);
        let by = rms(&mut kb, y, base, width, step, me, n.width, n.eps);
        let scalar = n.scalar.then(|| kb.load(weights, width));
        let also_base = n.also.map(|(stride, at)| {
            let (stride, at) = (kb.cu(stride), kb.cu(at));
            let row = kb.mul(token, stride);
            kb.add(row, at)
        });
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let (v, w, s) = (kb.load(y, at), kb.load(weights, i), kb.load(start, at));
            let v = kb.fmul(v, by);
            let v = kb.fmul(v, w);
            let mut v = kb.fadd(s, v);
            if let Some(scalar) = scalar {
                let summed = kb.nearest(n.elem, v);
                v = kb.fmul(summed, scalar);
            }
            kb.store(out, at, v);
            if let (Some(also), Some(also_base)) = (also, also_base) {
                let at = kb.add(also_base, i);
                kb.store(also, at, v);
            }
        });
        kb.finish()
    }
}

/// Each token's `width` numbers divided by their root mean square, times the learnt weights where there are any,
/// and times `times`, into rows of `out_stride` numbers at `out_at` of each (in place when the result is the
/// tokens' own buffer with `out_stride` = `width`). Buffers: the tokens, the weights when `weights`, the result.
#[derive(Clone, Copy, Debug)]
pub struct NormTo {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub weights: Option<Elem>,
    pub eps: f32,
    pub times: f32,
    pub out_stride: u32,
    pub out_at: u32,
}

impl NormTo {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let weights = n.weights.map(|elem| kb.storage(elem, true));
        let out = kb.storage(n.elem, false);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step) = (kb.cu(n.width), kb.cu(THREADS));
        let base = kb.mul(token, width);
        let by = rms(&mut kb, x, base, width, step, me, n.width, n.eps);
        let by = if n.times == 1.0 {
            by
        } else {
            let times = kb.cf(n.times);
            kb.fmul(by, times)
        };
        let (stride, out_at) = (kb.cu(n.out_stride), kb.cu(n.out_at));
        let row = kb.mul(token, stride);
        let out_base = kb.add(row, out_at);
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let v = kb.load(x, at);
            let mut v = kb.fmul(v, by);
            if let Some(weights) = weights {
                let w = kb.load(weights, i);
                v = kb.fmul(v, w);
            }
            let to = kb.add(out_base, i);
            kb.store(out, to, v);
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
    /// Each head divided by its root mean square and multiplied by its scale before it is turned; false, turned
    /// alone (a model without query and key norms: the scales' buffers are bound and not read).
    pub norm: bool,
    /// The tokens' places are not their rows: an extra buffer last (unsigned integers) holds the first token's
    /// place as its second number (a language model writing its tokens one at a time).
    pub position: bool,
    /// The queries and keys also written as signed bytes, each token's head with a scale of its own (its largest
    /// number over 127), for an attention that multiplies bytes (`Attention::int8`), and then not in `elem` (such an
    /// attention reads none of them). Three more buffers, last: the bytes, a byte at each number's own place, then
    /// the queries' scales and the keys', a float at `token * heads + head`. Every number of a head turned and normed.
    pub codes: bool,
}

/// Where a `QkRope` kernel counts its keys from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Origin {
    /// From zero, as they come.
    Zero,
    /// The kernel makes the origin: this token's keys, written as floats to a buffer of their own.
    Token(u32),
    /// From the origin a kernel before made.
    Taken,
}

impl QkRope {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, self.heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        self.kernel_from(Origin::Zero)
    }

    /// The keys of `token`, normed and turned as `kernel` makes them, written to one more buffer (floats, `heads` x
    /// `dim`) and not to the rows: the origin that `kernel_less_origin` counts every token's keys from. To run before
    /// it, in `heads` workgroups (`origin_groups`).
    pub fn origin_kernel(&self, token: u32) -> Kernel {
        self.kernel_from(Origin::Token(token))
    }

    pub fn origin_groups(&self) -> [u32; 3] {
        [1, self.heads, 1]
    }

    /// `kernel` for keys, each less the origin (one more buffer, last): a query's scores all move by the same number,
    /// which its softmax does not see. Where a key's number is large and nearly the same for every token, 16-bit
    /// floats round off what tells the tokens apart (at 600 they are 4 apart); less the origin, they keep it.
    pub fn kernel_less_origin(&self) -> Kernel {
        self.kernel_from(Origin::Taken)
    }

    fn kernel_from(&self, origin: Origin) -> Kernel {
        let n = *self;
        let whole = n.turned == n.dim && n.norm && !n.position && n.side == Side::Keys;
        assert!(origin == Origin::Zero || whole, "an origin is of keys alone, normed and turned whole");
        assert!(!n.codes || !matches!(origin, Origin::Token(_)), "an origin is made of floats");
        assert!(n.dim.is_multiple_of(2 * THREADS), "a head's pairs are shared evenly between the threads");
        assert!(n.turned.is_multiple_of(2) && n.turned <= n.dim, "the turned numbers are pairs of the head's");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, false);
        let q_scale = kb.storage(n.scales, true);
        let k_scale = kb.storage(n.scales, true);
        let turns = kb.storage(Elem::F32, true);
        let step_buf = n.position.then(|| kb.storage(Elem::U32, true));
        assert!(!n.codes || (n.turned == n.dim && n.norm), "bytes are of whole heads, normed and turned");
        let bytes = n.codes.then(|| (kb.storage(Elem::I8, false), kb.storage(Elem::F32, false), kb.storage(Elem::F32, false)));
        let origin_buf = (origin != Origin::Zero).then(|| kb.storage(Elem::F32, origin == Origin::Taken));
        let f32t = kb.ty(Elem::F32);
        let (token, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let token = if let Origin::Token(token) = origin { kb.cu(token) } else { token };
        let (stride, dim, two) = (kb.cu(n.stride), kb.cu(n.dim), kb.cu(2));
        let row = kb.mul(token, stride);
        let in_row = kb.mul(head, dim);
        // This thread's pairs: `me`, `me + 32`... of the head's `dim / 2`. A pair's two numbers are `first` and
        // `first + apart`.
        let (pairs, step) = (kb.cu(n.dim / 2), kb.cu(THREADS));
        let (spread, apart) = if n.halves { (kb.cu(1), kb.cu(n.dim / 2)) } else { (kb.cu(2), kb.cu(1)) };
        let (count, eps, zero, one) = (kb.cf(n.dim as f32), kb.cf(n.eps), kb.cf(0.0), kb.cu(1));
        let zero_u = kb.cu(0);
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
        let sides = [(n.q_at, q_scale, Side::Keys, 1), (n.k_at, k_scale, Side::Queries, 2)];
        for (start, scale, _, which) in sides.into_iter().filter(|(_, _, other, _)| n.side != *other) {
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
            // Pair `p` normed and turned: where its two numbers are, and what they become.
            let norm = n.norm;
            let turn = move |kb: &mut Kb, p: u32| {
                let i = kb.mul(p, spread);
                let i1 = kb.add(i, turned_apart);
                let (at, at1) = (kb.add(base, i), kb.add(base, i1));
                let (mut a, mut b) = (kb.load(x, at), kb.load(x, at1));
                if norm {
                    let (sa, sb) = (kb.load(scale, i), kb.load(scale, i1));
                    let (na, nb) = (kb.fmul(a, by), kb.fmul(b, by));
                    (a, b) = (kb.fmul(na, sa), kb.fmul(nb, sb));
                }
                // (a, b) turned by the pair's angle: (a cos - b sin, a sin + b cos).
                let t = kb.mul(p, two);
                let t = kb.add(turn_row, t);
                let t1 = kb.add(t, one);
                let (cos, sin) = (kb.load(turns, t), kb.load(turns, t1));
                let (ac, bs, as_, bc) = (kb.fmul(a, cos), kb.fmul(b, sin), kb.fmul(a, sin), kb.fmul(b, cos));
                let (ra, rb) = (kb.fsub(ac, bs), kb.fadd(as_, bc));
                match origin_buf {
                    Some(from) if origin == Origin::Taken => {
                        let (at_a, at_b) = (kb.add(in_row, i), kb.add(in_row, i1));
                        let (oa, ob) = (kb.load(from, at_a), kb.load(from, at_b));
                        (at, at1, kb.fsub(ra, oa), kb.fsub(rb, ob))
                    }
                    _ => (at, at1, ra, rb),
                }
            };
            // (With bytes, the numbers are not written: their largest size is found, then each is turned again.)
            let largest = kb.var(f32t);
            kb.set(largest, zero);
            kb.for_range(me, turned_pairs, step, |kb, p| {
                let (at, at1, ra, rb) = turn(kb, p);
                if bytes.is_some() {
                    let (sa, sb) = (kb.fabs(ra), kb.fabs(rb));
                    let m = kb.get(largest);
                    let m = kb.fmax(m, sa);
                    let m = kb.fmax(m, sb);
                    kb.set(largest, m);
                } else if let (Some(to), Origin::Token(_)) = (origin_buf, origin) {
                    let i = kb.mul(p, spread);
                    let i = kb.add(in_row, i);
                    let i1 = kb.add(i, turned_apart);
                    kb.store(to, i, ra);
                    kb.store(to, i1, rb);
                } else {
                    kb.store(x, at, ra);
                    kb.store(x, at1, rb);
                }
            });
            if let Some((codes, q_scales, k_scales)) = bytes {
                // The head's largest over 127 is its scale (one, for a head of zeros); its numbers over the scale,
                // rounded, are its bytes.
                let mine = kb.get(largest);
                let all = kb.subgroup_max(mine);
                let (tiny, steps) = (kb.cf(1e-30), kb.cf(127.0));
                let all = kb.fmax(all, tiny);
                let scale = kb.fdiv(all, steps);
                let inv = kb.fdiv(steps, all);
                kb.for_range(me, turned_pairs, step, |kb, p| {
                    let (at, at1, ra, rb) = turn(kb, p);
                    let (a, b) = (kb.fmul(ra, inv), kb.fmul(rb, inv));
                    kb.store_byte(codes, at, a);
                    kb.store_byte(codes, at1, b);
                });
                let first = kb.ueq(me, zero_u);
                let heads = kb.cu(n.heads);
                let place = kb.mul(token, heads);
                let place = kb.add(place, head);
                let out = if which == 1 { q_scales } else { k_scales };
                kb.if_(first, |kb| kb.store(out, place, scale));
            }
            if n.turned < n.dim && n.norm {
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
        self.kernel_of(self.elem)
    }

    /// The kernel for an `a` of another type than the stream's.
    pub fn kernel_of(&self, added: Elem) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let a = kb.storage(added, true);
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
        self.kernel_of(self.elem)
    }

    /// The kernel for rows of another type than what they are written in.
    pub fn kernel_of(&self, rows: Elem) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let from = kb.storage(rows, true);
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

/// What a `Modulate` norms its rows by first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormBy {
    /// Nothing: the rows as they are.
    None,
    /// The root mean square, no weights.
    Rms,
    /// The mean taken away, then the standard deviation (a layer norm without weights).
    Layer,
}

/// A row normed (without weights) and modulated by a timestep's vectors, as LTX's blocks take their inputs:
/// `norm(x) * (1 + scale) + shift`, each step rounded to the rows' type as the reference rounds it. Buffers: the
/// rows, the scale (`width` numbers), the shift, the result.
#[derive(Clone, Copy, Debug)]
pub struct Modulate {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub norm: NormBy,
    pub eps: f32,
    /// One more buffer, the last: each token's level (an integer), its scale and shift that many times this number of
    /// numbers further (tokens at timesteps of their own: a reference's, a kept frame's).
    pub levels: Option<u32>,
}

impl Modulate {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let scale = kb.storage(n.elem, true);
        let shift = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let levels = n.levels.map(|apart| (kb.storage(Elem::U32, true), apart));
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step) = (kb.cu(n.width), kb.cu(THREADS));
        let base = kb.mul(token, width);
        let vectors = levels.map(|(levels, apart)| {
            let (level, apart) = (kb.load_u32(levels, token), kb.cu(apart));
            kb.mul(level, apart)
        });
        let f32t = kb.ty(Elem::F32);
        let (zero, one, count, eps) = (kb.cf(0.0), kb.cf(1.0), kb.cf(n.width as f32), kb.cf(n.eps));
        // The mean (a layer norm), then the root mean square about it.
        let mean = if n.norm == NormBy::Layer {
            let sum = kb.var(f32t);
            kb.set(sum, zero);
            kb.for_range(me, width, step, |kb, i| {
                let at = kb.add(base, i);
                let v = kb.load(x, at);
                let s = kb.get(sum);
                let s = kb.fadd(s, v);
                kb.set(sum, s);
            });
            let mine = kb.get(sum);
            let all = kb.subgroup_add(mine);
            kb.fdiv(all, count)
        } else {
            zero
        };
        let by = if n.norm == NormBy::None {
            one
        } else {
            let sum = kb.var(f32t);
            kb.set(sum, zero);
            kb.for_range(me, width, step, |kb, i| {
                let at = kb.add(base, i);
                let v = kb.load(x, at);
                let v = kb.fsub(v, mean);
                let v2 = kb.fmul(v, v);
                let s = kb.get(sum);
                let s = kb.fadd(s, v2);
                kb.set(sum, s);
            });
            let mine = kb.get(sum);
            let all = kb.subgroup_add(mine);
            let var = kb.fdiv(all, count);
            let var = kb.fadd(var, eps);
            kb.inv_sqrt(var)
        };
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let v = kb.load(x, at);
            let v = if n.norm == NormBy::None {
                v
            } else {
                let centred = kb.fsub(v, mean);
                let normed = kb.fmul(centred, by);
                kb.round_bf16(normed)
            };
            let i = vectors.map_or(i, |first| kb.add(first, i));
            let (sc, sh) = (kb.load(scale, i), kb.load(shift, i));
            let times = kb.fadd(one, sc);
            let times = kb.round_bf16(times);
            let v = kb.fmul(v, times);
            let v = kb.round_bf16(v);
            let v = kb.fadd(v, sh);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// A row normed by its root mean square and modulated: `norm(x) * times + shift`, rounded once. The factor is whole
/// (a learnt weight times `1 + scale`, multiplied before: Krea 2's norms have both), not a scale one is added to.
/// Buffers: the rows, the factors (`width` numbers), the shifts, the result.
#[derive(Clone, Copy, Debug)]
pub struct RmsModulate {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub eps: f32,
}

impl RmsModulate {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let times = kb.storage(n.elem, true);
        let shift = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step) = (kb.cu(n.width), kb.cu(THREADS));
        let base = kb.mul(token, width);
        let by = rms(&mut kb, x, base, width, step, me, n.width, n.eps);
        kb.for_range(me, width, step, |kb, i| {
            let at = kb.add(base, i);
            let (v, t, s) = (kb.load(x, at), kb.load(times, i), kb.load(shift, i));
            let v = kb.fmul(v, by);
            let v = kb.fmul(v, t);
            let v = kb.fadd(v, s);
            kb.store(out, at, v);
        });
        kb.finish()
    }
}

/// An attention inside small sets of rows: row `r` sees the `set` rows of its own set (`r / set`) and no other
/// (Krea 2's prompt tokens, each its text encoder's 12 states). Queries, keys and values are read of the same rows of
/// `stride` numbers, `heads` x `dim` each. Buffers: the rows, the result (`rows` x `heads * dim`).
#[derive(Clone, Copy, Debug)]
pub struct SetAttention {
    pub rows: u32,
    pub set: u32,
    pub heads: u32,
    pub dim: u32,
    pub stride: u32,
    pub q_at: u32,
    pub k_at: u32,
    pub v_at: u32,
    pub elem: Elem,
}

impl SetAttention {
    pub fn groups(&self) -> [u32; 3] {
        [self.rows, self.heads, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.dim.is_multiple_of(THREADS), "a head's numbers are shared evenly between the threads");
        assert!(n.rows.is_multiple_of(n.set), "whole sets");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (row, head, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (dim, stride, set, width) = (kb.cu(n.dim), kb.cu(n.stride), kb.cu(n.set), kb.cu(n.heads * n.dim));
        let in_head = kb.mul(head, dim);
        // This thread's numbers of a head.
        let mine: Vec<u32> = (0..n.dim / THREADS)
            .map(|i| {
                let i = kb.cu(i * THREADS);
                let i = kb.add(i, me);
                kb.add(in_head, i)
            })
            .collect();
        let load = |kb: &mut Kb, row: u32, at: u32| -> Vec<u32> {
            let start = kb.mul(row, stride);
            let at = kb.cu(at);
            let start = kb.add(start, at);
            mine.iter()
                .map(|i| {
                    let at = kb.add(start, *i);
                    kb.load(x, at)
                })
                .collect()
        };
        let query = load(&mut kb, row, n.q_at);
        let first = kb.udiv(row, set);
        let first = kb.mul(first, set);
        let rows: Vec<u32> = (0..n.set)
            .map(|j| {
                let j = kb.cu(j);
                kb.add(first, j)
            })
            .collect();
        let by = kb.cf(1.0 / (n.dim as f32).sqrt());
        let mut scores = Vec::new();
        for r in &rows {
            let key = load(&mut kb, *r, n.k_at);
            let mut sum = kb.cf(0.0);
            for (q, k) in query.iter().zip(&key) {
                let p = kb.fmul(*q, *k);
                sum = kb.fadd(sum, p);
            }
            let all = kb.subgroup_add(sum);
            scores.push(kb.fmul(all, by));
        }
        let largest = scores[1..].iter().fold(scores[0], |m, s| kb.fmax(m, *s));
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
        let mut sums = vec![kb.cf(0.0); mine.len()];
        for (r, w) in rows.iter().zip(&weights) {
            let value = load(&mut kb, *r, n.v_at);
            for (sum, v) in sums.iter_mut().zip(&value) {
                let p = kb.fmul(*v, *w);
                *sum = kb.fadd(*sum, p);
            }
        }
        let out_row = kb.mul(row, width);
        for (i, sum) in mine.iter().zip(&sums) {
            let v = kb.fdiv(*sum, total);
            let at = kb.add(out_row, *i);
            kb.store(out, at, v);
        }
        kb.finish()
    }
}

/// Each set of `set` rows added up into one, every row times a weight of its own (Krea 2's `projector`: a prompt
/// token's 12 states into one). Buffers: the rows (`sets * set` x `width`), the weights (`set` floats), the result
/// (`sets` x `width`).
#[derive(Clone, Copy, Debug)]
pub struct SetSum {
    pub sets: u32,
    pub set: u32,
    pub width: u32,
    pub elem: Elem,
}

impl SetSum {
    pub fn groups(&self) -> [u32; 3] {
        [self.width.div_ceil(THREADS * RUN), self.sets, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, true);
        let weights = kb.storage(Elem::F32, true);
        let out = kb.storage(n.elem, false);
        let (chunk, token, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.local_index());
        let (per_group, run, width, one) = (kb.cu(THREADS * RUN), kb.cu(RUN), kb.cu(n.width), kb.cu(1));
        let first = kb.mul(chunk, per_group);
        let mine = kb.mul(me, run);
        let first = kb.add(first, mine);
        let end = kb.add(first, run);
        let end = kb.umin(end, width);
        let set_numbers = kb.cu(n.set * n.width);
        let (from, to) = (kb.mul(token, set_numbers), kb.mul(token, width));
        let by: Vec<u32> = (0..n.set)
            .map(|j| {
                let j = kb.cu(j);
                kb.load(weights, j)
            })
            .collect();
        kb.for_range(first, end, one, |kb, i| {
            let mut sum = kb.cf(0.0);
            for (j, w) in by.iter().enumerate() {
                let row = kb.cu(j as u32 * n.width);
                let at = kb.add(from, row);
                let at = kb.add(at, i);
                let v = kb.load(x, at);
                let p = kb.fmul(v, *w);
                sum = kb.fadd(sum, p);
            }
            let at = kb.add(to, i);
            kb.store(out, at, sum);
        });
        kb.finish()
    }
}

/// A timestep's modulation added to each block's learnt table, for every step of a sampling at once: for step `s`
/// and table `b`, `round(round(table[b]) + vectors[s])` (the tables are floats, rounded to the vectors' type first as
/// the reference casts them). Buffers: the tables (`tables` x `width` floats), the vectors (`steps` rows of
/// `stride` numbers, these from `at`), the results (`steps` x `tables` x `width`).
#[derive(Clone, Copy, Debug)]
pub struct AdaRows {
    pub tables: u32,
    pub steps: u32,
    pub width: u32,
    pub stride: u32,
    pub at: u32,
    pub elem: Elem,
}

impl AdaRows {
    pub fn groups(&self) -> [u32; 3] {
        [self.width.div_ceil(THREADS * RUN), self.tables, self.steps]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let tables = kb.storage(Elem::F32, true);
        let vectors = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (chunk, table, step, me) = (kb.workgroup_id(0), kb.workgroup_id(1), kb.workgroup_id(2), kb.local_index());
        let (per_group, run, width, one) = (kb.cu(THREADS * RUN), kb.cu(RUN), kb.cu(n.width), kb.cu(1));
        let first = kb.mul(chunk, per_group);
        let mine = kb.mul(me, run);
        let first = kb.add(first, mine);
        let end = kb.add(first, run);
        let end = kb.umin(end, width);
        let table_row = kb.mul(table, width);
        let (stride, at) = (kb.cu(n.stride), kb.cu(n.at));
        let vector_row = kb.mul(step, stride);
        let vector_row = kb.add(vector_row, at);
        let tables_n = kb.cu(n.tables);
        let out_row = kb.mul(step, tables_n);
        let out_row = kb.add(out_row, table);
        let out_row = kb.mul(out_row, width);
        kb.for_range(first, end, one, |kb, i| {
            let (ta, va, oa) = (kb.add(table_row, i), kb.add(vector_row, i), kb.add(out_row, i));
            let t = kb.load(tables, ta);
            let t = kb.round_bf16(t);
            let v = kb.load(vectors, va);
            let v = kb.fadd(t, v);
            kb.store(out, oa, v);
        });
        kb.finish()
    }
}

/// LTX's queries or keys made ready for attention, in place: a token's `width` numbers (all its heads at once)
/// divided by their root mean square and multiplied by learnt weights, then, with `turns`, each head turned by its
/// own angles (LTX's "split" RoPE: a head's first half paired with its second, each pair of each head at its own
/// frequency). Buffers: the rows (`stride` numbers a token, these from `at`), the weights (`width`), the turns when
/// `turns` (floats: for each token, `width / 2` pairs of cosine and sine, head after head).
#[derive(Clone, Copy, Debug)]
pub struct NormRope {
    pub tokens: u32,
    pub width: u32,
    pub dim: u32,
    pub stride: u32,
    pub at: u32,
    pub elem: Elem,
    pub weights: Elem,
    pub eps: f32,
    pub turns: bool,
}

impl NormRope {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        assert!(n.width.is_multiple_of(n.dim) && n.dim.is_multiple_of(2), "whole heads of pairs");
        let mut kb = Kb::new(THREADS);
        let x = kb.storage(n.elem, false);
        let weights = kb.storage(n.weights, true);
        let turns = n.turns.then(|| kb.storage(Elem::F32, true));
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (stride, at, width, step) = (kb.cu(n.stride), kb.cu(n.at), kb.cu(n.width), kb.cu(THREADS));
        let row = kb.mul(token, stride);
        let base = kb.add(row, at);
        let by = rms(&mut kb, x, base, width, step, me, n.width, n.eps);
        match turns {
            None => kb.for_range(me, width, step, |kb, i| {
                let at = kb.add(base, i);
                let (v, w) = (kb.load(x, at), kb.load(weights, i));
                let v = kb.fmul(v, by);
                let v = kb.fmul(v, w);
                kb.store(x, at, v);
            }),
            Some(turns) => {
                let (pairs, half, two, one) = (kb.cu(n.width / 2), kb.cu(n.dim / 2), kb.cu(2), kb.cu(1));
                let turn_row = kb.mul(token, width);
                kb.for_range(me, pairs, step, |kb, g| {
                    // Pair `g` is number `j` of head `h`'s first half, with its fellow in the second.
                    let h = kb.udiv(g, half);
                    let h_half = kb.mul(h, half);
                    let j = kb.sub(g, h_half);
                    let h_start = kb.mul(h_half, two);
                    let i0 = kb.add(h_start, j);
                    let i1 = kb.add(i0, half);
                    let (at0, at1) = (kb.add(base, i0), kb.add(base, i1));
                    let (a, b) = (kb.load(x, at0), kb.load(x, at1));
                    let (wa, wb) = (kb.load(weights, i0), kb.load(weights, i1));
                    let (a, b) = (kb.fmul(a, by), kb.fmul(b, by));
                    let (a, b) = (kb.fmul(a, wa), kb.fmul(b, wb));
                    let t = kb.mul(g, two);
                    let t = kb.add(turn_row, t);
                    let t1 = kb.add(t, one);
                    let (cos, sin) = (kb.load(turns, t), kb.load(turns, t1));
                    let (ac, bs, as_, bc) = (kb.fmul(a, cos), kb.fmul(b, sin), kb.fmul(a, sin), kb.fmul(b, cos));
                    let (ra, rb) = (kb.fsub(ac, bs), kb.fadd(as_, bc));
                    kb.store(x, at0, ra);
                    kb.store(x, at1, rb);
                });
            }
        }
        kb.finish()
    }
}

/// LTX's gated attention: each head's result times `2 sigmoid(logit)`, the head's logit the product of the
/// attention's input row with the head's row of the gates' weights, plus the head's bias (each rounded to the
/// rows' type as the reference rounds them). In place on the results. Buffers: the attention's input (`width`
/// numbers a token), the gates' weights (`heads` x `width`), their bias (`heads`), the results (`heads` x `dim` a
/// token).
#[derive(Clone, Copy, Debug)]
pub struct HeadGates {
    pub tokens: u32,
    pub width: u32,
    pub heads: u32,
    pub dim: u32,
    pub elem: Elem,
}

impl HeadGates {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let input = kb.storage(n.elem, true);
        let weights = kb.storage(n.elem, true);
        let bias = kb.storage(n.elem, true);
        let out = kb.storage(n.elem, false);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, dim, heads, step, one) = (kb.cu(n.width), kb.cu(n.dim), kb.cu(n.heads), kb.cu(THREADS), kb.cu(1));
        let zero_u = kb.cu(0);
        let row = kb.mul(token, width);
        let out_width = kb.cu(n.heads * n.dim);
        let out_row = kb.mul(token, out_width);
        let f32t = kb.ty(Elem::F32);
        let (zero, two) = (kb.cf(0.0), kb.cf(2.0));
        kb.for_range(zero_u, heads, one, |kb, h| {
            let sum = kb.var(f32t);
            kb.set(sum, zero);
            let w_row = kb.mul(h, width);
            kb.for_range(me, width, step, |kb, i| {
                let (xa, wa) = (kb.add(row, i), kb.add(w_row, i));
                let (v, w) = (kb.load(input, xa), kb.load(weights, wa));
                let p = kb.fmul(v, w);
                let s = kb.get(sum);
                let s = kb.fadd(s, p);
                kb.set(sum, s);
            });
            let mine = kb.get(sum);
            let all = kb.subgroup_add(mine);
            let b = kb.load(bias, h);
            let logit = kb.fadd(all, b);
            let logit = kb.round_bf16(logit);
            let gate = kb.sigmoid(logit);
            let gate = kb.round_bf16(gate);
            let gate = kb.fmul(gate, two);
            let head_start = kb.mul(h, dim);
            let head_start = kb.add(out_row, head_start);
            kb.for_range(me, dim, step, |kb, j| {
                let at = kb.add(head_start, j);
                let v = kb.load(out, at);
                let v = kb.fmul(v, gate);
                kb.store(out, at, v);
            });
        });
        kb.finish()
    }
}

/// LTX's connectors' padding: every row from the prompt's length on replaced by a learnt register, row `p` by
/// register `p % registers`. Buffers: the registers (`registers` x `width`), the prompt's length (the first of
/// unsigned integers), the rows.
#[derive(Clone, Copy, Debug)]
pub struct Registers {
    pub tokens: u32,
    pub width: u32,
    pub registers: u32,
    pub elem: Elem,
}

impl Registers {
    pub fn groups(&self) -> [u32; 3] {
        [self.tokens, 1, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let registers = kb.storage(n.elem, true);
        let length = kb.storage(Elem::U32, true);
        let out = kb.storage(n.elem, false);
        let (token, me) = (kb.workgroup_id(0), kb.local_index());
        let (width, step, count, zero) = (kb.cu(n.width), kb.cu(THREADS), kb.cu(n.registers), kb.cu(0));
        let prompt = kb.load_u32(length, zero);
        let padding = kb.uge(token, prompt);
        kb.if_(padding, |kb| {
            let which = kb.udiv(token, count);
            let which = kb.mul(which, count);
            let which = kb.sub(token, which);
            let (from, to) = (kb.mul(which, width), kb.mul(token, width));
            kb.for_range(me, width, step, |kb, i| {
                let (a, b) = (kb.add(from, i), kb.add(to, i));
                let v = kb.load(registers, a);
                kb.store(out, b, v);
            });
        });
        kb.finish()
    }
}

/// Rows copied into rows of another length: `tokens` rows of `width` numbers, each to `out_at` of a row of
/// `out_stride` (a state laid beside others). Buffers: the rows, where they go.
#[derive(Clone, Copy, Debug)]
pub struct CopyTo {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub out_stride: u32,
    pub out_at: u32,
}

impl CopyTo {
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
        let (stride, out_at) = (kb.cu(n.out_stride), kb.cu(n.out_at));
        let out_row = kb.mul(token, stride);
        let out_row = kb.add(out_row, out_at);
        kb.for_range(first, end, one, |kb, i| {
            let at = kb.add(row, i);
            let v = kb.load(from, at);
            let to = kb.add(out_row, i);
            kb.store(out, to, v);
        });
        kb.finish()
    }
}

/// Some columns of rows on their own: `tokens` rows of `width` numbers, each from `at` of a row of `stride` (a layer's
/// values, from the rows that hold its queries, keys and values). Buffers: the rows, where they go.
#[derive(Clone, Copy, Debug)]
pub struct CopyFrom {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
    pub stride: u32,
    pub at: u32,
}

impl CopyFrom {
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
        let (stride, at) = (kb.cu(n.stride), kb.cu(n.at));
        let from_row = kb.mul(token, stride);
        let from_row = kb.add(from_row, at);
        let row = kb.mul(token, width);
        kb.for_range(first, end, one, |kb, i| {
            let i_from = kb.add(from_row, i);
            let v = kb.load(from, i_from);
            let to = kb.add(row, i);
            kb.store(out, to, v);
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

/// MOSS-Image's gated activation (`Kb::situ`), number by number, of two layers' results. Buffers: the hidden
/// numbers (`tokens` x `width`), their gates (the same), the result.
#[derive(Clone, Copy, Debug)]
pub struct Situ {
    pub tokens: u32,
    pub width: u32,
    pub elem: Elem,
}

impl Situ {
    pub fn groups(&self) -> [u32; 3] {
        [self.width.div_ceil(THREADS * RUN), self.tokens, 1]
    }

    pub fn kernel(&self) -> Kernel {
        let n = *self;
        let mut kb = Kb::new(THREADS);
        let hidden = kb.storage(n.elem, true);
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
        kb.for_range(first, end, one, |kb, i| {
            let at = kb.add(row, i);
            let (h, g) = (kb.load(hidden, at), kb.load(gates, at));
            let v = kb.situ(h, g);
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
            norm: true,
            position: false,
            codes: false,
        };
        assert_eq!((qk.kernel().buffers, qk.groups()), (4, [4608, 24, 1]));
        // With bytes: the bytes and the two sides' scales, written; the numbers no longer are.
        let bytes = QkRope { codes: true, ..qk }.kernel();
        assert_eq!(bytes.buffers, 7);
        assert!(bytes.words.len() > qk.kernel().words.len());
        let gated = Gated { tokens: 4608, width: 9216, stride: 27648, a_at: 9216, out_stride: 12288, out_at: 3072, elem: Elem::Bf16 };
        assert_eq!((gated.kernel().buffers, gated.groups()), (2, [36, 4608, 1]));
        let add = Add { tokens: 4608, width: 3072, elem: Elem::Bf16 };
        assert_eq!((add.kernel().buffers, add.groups()), (3, [12, 4608, 1]));
        let guided = Guided { numbers: 4096 * 128, elem: Elem::Bf16, passes: 2 };
        assert_eq!((guided.kernel().buffers, guided.groups()), (4, [2048, 1, 1]));
        let plain = Guided { passes: 1, ..guided };
        assert_eq!((plain.kernel().buffers, plain.groups()), (4, [2048, 1, 1]));
        assert!(plain.kernel().words.len() < guided.kernel().words.len());
        let scale = RmsScale { tokens: 4128, width: 3840, elem: Elem::Bf16, weights: Elem::Bf16, scale_at: 0, shift_at: None, eps: 1e-5 };
        assert_eq!((scale.kernel().buffers, scale.groups()), (4, [4128, 1, 1]));
        let shifted = RmsScale { shift_at: Some(3840), ..scale };
        assert!(shifted.kernel().buffers == 4 && shifted.kernel().words.len() > scale.kernel().words.len());
        let situ = Situ { tokens: 128, width: 8192, elem: Elem::Bf16 };
        assert_eq!((situ.kernel().buffers, situ.groups()), (3, [32, 128, 1]));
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
