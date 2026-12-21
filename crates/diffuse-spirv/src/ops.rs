//! More of the builder: float arithmetic, helper functions, and what NVIDIA's second cooperative matrix extension
//! adds (reductions along rows, functions applied per element, conversions between uses).

use super::{Helper, Kb};
use crate::Elem;
use rspirv::dr::{InsertPoint, Instruction, Operand};
use rspirv::spirv::{Capability, CooperativeMatrixReduce, Decoration, GroupOperation, Op, Word};

impl Kb {
    fn f32(&mut self) -> Word {
        self.ty(Elem::F32)
    }

    pub fn fadd(&mut self, a: Word, b: Word) -> Word {
        let t = self.f32();
        self.b.f_add(t, None, a, b).unwrap()
    }
    pub fn fsub(&mut self, a: Word, b: Word) -> Word {
        let t = self.f32();
        self.b.f_sub(t, None, a, b).unwrap()
    }
    pub fn fmul(&mut self, a: Word, b: Word) -> Word {
        let t = self.f32();
        self.b.f_mul(t, None, a, b).unwrap()
    }
    pub fn fdiv(&mut self, a: Word, b: Word) -> Word {
        let t = self.f32();
        self.b.f_div(t, None, a, b).unwrap()
    }
    /// `a * b + c`, rounded once (GLSL.std.450 Fma).
    pub fn fma(&mut self, a: Word, b: Word, c: Word) -> Word {
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 50, [Operand::IdRef(a), Operand::IdRef(b), Operand::IdRef(c)]).unwrap()
    }
    /// `a / b` to the nearest float, as a processor divides: a card's own division may be off in its last bits. (What
    /// is left of `a` after the quotient is exact, and its share of `b` is added to it.)
    pub fn fdiv_nearest(&mut self, a: Word, b: Word) -> Word {
        let q = self.fdiv(a, b);
        let none = self.cf(0.0);
        let minus = self.fsub(none, q);
        let left = self.fma(minus, b, a);
        let more = self.fdiv(left, b);
        let sum = self.fadd(q, more);
        // (Each as it is written: a driver may otherwise take what is left, `a - a / b * b`, to be nothing.)
        for id in [q, minus, left, more, sum] {
            self.b.decorate(id, Decoration::NoContraction, []);
        }
        sum
    }
    pub fn fmax(&mut self, a: Word, b: Word) -> Word {
        // GLSL.std.450 FMax.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 40, [Operand::IdRef(a), Operand::IdRef(b)]).unwrap()
    }
    pub fn exp(&mut self, a: Word) -> Word {
        // GLSL.std.450 Exp.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 27, [Operand::IdRef(a)]).unwrap()
    }
    /// `2^a`.
    pub fn exp2(&mut self, a: Word) -> Word {
        // GLSL.std.450 Exp2.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 29, [Operand::IdRef(a)]).unwrap()
    }
    pub fn cos(&mut self, a: Word) -> Word {
        // GLSL.std.450 Cos.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 14, [Operand::IdRef(a)]).unwrap()
    }
    pub fn sqrt(&mut self, a: Word) -> Word {
        // GLSL.std.450 Sqrt.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 31, [Operand::IdRef(a)]).unwrap()
    }
    pub fn sin(&mut self, a: Word) -> Word {
        // GLSL.std.450 Sin.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 13, [Operand::IdRef(a)]).unwrap()
    }
    /// The natural logarithm.
    pub fn ln(&mut self, a: Word) -> Word {
        // GLSL.std.450 Log.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 28, [Operand::IdRef(a)]).unwrap()
    }
    /// `1 / (1 + exp(-a))`.
    pub fn sigmoid(&mut self, a: Word) -> Word {
        let (zero, one) = (self.cf(0.0), self.cf(1.0));
        let minus = self.fsub(zero, a);
        let e = self.exp(minus);
        let d = self.fadd(one, e);
        self.fdiv(one, d)
    }
    /// `a * sigmoid(a)`.
    pub fn silu(&mut self, a: Word) -> Word {
        let s = self.sigmoid(a);
        self.fmul(a, s)
    }
    /// `tanh`, as `1 - 2 / (exp(2a) + 1)`: exact enough for a gate, and 1 or -1 where `exp` overflows or
    /// vanishes (never not-a-number).
    pub fn tanh(&mut self, a: Word) -> Word {
        let two = self.cf(2.0);
        let one = self.cf(1.0);
        let twice = self.fmul(a, two);
        let e = self.exp(twice);
        let e1 = self.fadd(e, one);
        let part = self.fdiv(two, e1);
        self.fsub(one, part)
    }
    /// MOSS-Image's activation of a gated MLP, both sides softly capped:
    /// `25 tanh(hidden / 25) * 4 tanh(gate / 4) * sigmoid(gate)`.
    pub fn situ(&mut self, hidden: Word, gate: Word) -> Word {
        let (cap, by) = (self.cf(25.0), self.cf(1.0 / 25.0));
        let h = self.fmul(hidden, by);
        let h = self.tanh(h);
        let h = self.fmul(h, cap);
        let (cap, by) = (self.cf(4.0), self.cf(0.25));
        let g = self.fmul(gate, by);
        let g = self.tanh(g);
        let g = self.fmul(g, cap);
        let s = self.sigmoid(gate);
        let g = self.fmul(g, s);
        self.fmul(h, g)
    }
    pub fn fabs(&mut self, a: Word) -> Word {
        // GLSL.std.450 FAbs.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 4, [Operand::IdRef(a)]).unwrap()
    }
    pub fn fsign(&mut self, a: Word) -> Word {
        // GLSL.std.450 FSign: -1, 0 or 1.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 6, [Operand::IdRef(a)]).unwrap()
    }
    /// The error function, which SPIR-V does not have: Abramowitz and Stegun's 7.1.26, within 1.5e-7 of it
    /// everywhere (a bf16 result is 4e-3 apart at 1).
    pub fn erf(&mut self, a: Word) -> Word {
        let x = self.fabs(a);
        let (one, p) = (self.cf(1.0), self.cf(0.327_591_1));
        let px = self.fmul(p, x);
        let d = self.fadd(one, px);
        let t = self.fdiv(one, d);
        let mut poly = self.cf(1.061_405_4);
        for c in [-1.453_152_1, 1.421_413_8, -0.284_496_74, 0.254_829_6] {
            let c = self.cf(c);
            let v = self.fmul(poly, t);
            poly = self.fadd(v, c);
        }
        let poly = self.fmul(poly, t);
        let (zero, xx) = (self.cf(0.0), self.fmul(x, x));
        let minus = self.fsub(zero, xx);
        let e = self.exp(minus);
        let tail = self.fmul(poly, e);
        let y = self.fsub(one, tail);
        let sign = self.fsign(a);
        self.fmul(sign, y)
    }
    /// GELU as PyTorch's default computes it, with the error function: `x / 2 * (1 + erf(x / sqrt 2))`.
    pub fn gelu(&mut self, a: Word) -> Word {
        let r = self.cf(std::f32::consts::FRAC_1_SQRT_2);
        let scaled = self.fmul(a, r);
        let e = self.erf(scaled);
        let (one, half) = (self.cf(1.0), self.cf(0.5));
        let e1 = self.fadd(one, e);
        let h = self.fmul(a, half);
        self.fmul(h, e1)
    }
    /// GELU by its tanh approximation (PyTorch's `approximate="tanh"`, Gemma's and LTX's):
    /// `x / 2 * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 x^3)))`.
    pub fn gelu_tanh(&mut self, a: Word) -> Word {
        let (k, c) = (self.cf((2.0 / std::f32::consts::PI).sqrt()), self.cf(0.044715));
        let a2 = self.fmul(a, a);
        let a3 = self.fmul(a2, a);
        let cube = self.fmul(a3, c);
        let inner = self.fadd(a, cube);
        let inner = self.fmul(inner, k);
        let t = self.tanh(inner);
        let (one, half) = (self.cf(1.0), self.cf(0.5));
        let t1 = self.fadd(one, t);
        let h = self.fmul(a, half);
        self.fmul(h, t1)
    }
    /// `a > b`, floats (false if either is not a number).
    pub fn fgt(&mut self, a: Word, b: Word) -> Word {
        let t = self.t_bool;
        self.b.f_ord_greater_than(t, None, a, b).unwrap()
    }
    pub fn uge(&mut self, a: Word, b: Word) -> Word {
        self.b.u_greater_than_equal(self.t_bool, None, a, b).unwrap()
    }
    pub fn ugt(&mut self, a: Word, b: Word) -> Word {
        self.b.u_greater_than(self.t_bool, None, a, b).unwrap()
    }
    /// Both truths.
    pub fn and(&mut self, a: Word, b: Word) -> Word {
        self.b.logical_and(self.t_bool, None, a, b).unwrap()
    }
    /// One truth or the other.
    pub fn or(&mut self, a: Word, b: Word) -> Word {
        self.b.logical_or(self.t_bool, None, a, b).unwrap()
    }
    pub fn udiv(&mut self, a: Word, b: Word) -> Word {
        let t = self.ty(Elem::U32);
        self.b.u_div(t, None, a, b).unwrap()
    }
    pub fn umod(&mut self, a: Word, b: Word) -> Word {
        let t = self.ty(Elem::U32);
        self.b.u_mod(t, None, a, b).unwrap()
    }
    /// One number of a buffer of unsigned integers, as it is.
    pub fn load_u32(&mut self, buf: crate::Buf, index: Word) -> Word {
        assert!(buf.elem == Elem::U32, "the buffer holds unsigned integers");
        let t = self.ty(Elem::U32);
        let ptr = self.at(buf, index);
        self.b.load(t, None, ptr, None, []).unwrap()
    }
    /// One number written to a buffer of unsigned integers.
    pub fn store_u32(&mut self, buf: crate::Buf, index: Word, value: Word) {
        assert!(buf.elem == Elem::U32, "the buffer holds unsigned integers");
        let ptr = self.at(buf, index);
        self.b.store(ptr, value, None, []).unwrap();
    }
    /// Sixteen bytes of a buffer of quads (`storage_quads`) at `index` (counted in quads), as four unsigned integers.
    pub fn load_quad(&mut self, buf: crate::Buf, index: Word) -> [Word; 4] {
        let t = self.b.type_vector(self.t_u32, 4);
        let ptr = self.at(buf, index);
        let v = self.b.load(t, None, ptr, None, []).unwrap();
        [0, 1, 2, 3].map(|i| self.b.composite_extract(self.t_u32, None, v, [i]).unwrap())
    }
    /// The two bf16 numbers of an unsigned integer (the first in its low half, as memory holds them), as floats.
    pub fn bf16_pair(&mut self, word: Word) -> (Word, Word) {
        let f = self.f32();
        let (sixteen, high) = (self.cu(16), self.cu(0xFFFF_0000));
        let low = self.b.shift_left_logical(self.t_u32, None, word, sixteen).unwrap();
        let top = self.b.bitwise_and(self.t_u32, None, word, high).unwrap();
        (self.b.bitcast(f, None, low).unwrap(), self.b.bitcast(f, None, top).unwrap())
    }
    /// An unsigned integer's bits as a float.
    pub fn as_float(&mut self, word: Word) -> Word {
        let f = self.f32();
        self.b.bitcast(f, None, word).unwrap()
    }
    /// `if cond { a } else { b }`, floats.
    pub fn fselect(&mut self, cond: Word, a: Word, b: Word) -> Word {
        let t = self.f32();
        self.b.select(t, None, cond, a, b).unwrap()
    }

    /// `if cond { a } else { b }`, unsigned integers.
    pub fn uselect(&mut self, cond: Word, a: Word, b: Word) -> Word {
        let t = self.t_u32;
        self.b.select(t, None, cond, a, b).unwrap()
    }

    pub fn inv_sqrt(&mut self, a: Word) -> Word {
        // GLSL.std.450 InverseSqrt.
        let t = self.f32();
        self.b.ext_inst(t, None, self.glsl, 32, [Operand::IdRef(a)]).unwrap()
    }
    /// An unsigned integer as a float.
    pub fn u2f(&mut self, a: Word) -> Word {
        let t = self.f32();
        self.b.convert_u_to_f(t, None, a).unwrap()
    }

    /// One number of a buffer, as a float whatever the buffer holds.
    /// (A buffer of whole numbers is read by `load_u32`: as floats, the driver refuses the kernel.)
    pub fn load(&mut self, buf: crate::Buf, index: Word) -> Word {
        assert!(buf.elem != crate::Elem::U32, "whole numbers are read by load_u32");
        let (t, f) = (self.ty(buf.elem), self.f32());
        let ptr = self.at(buf, index);
        let v = self.b.load(t, None, ptr, None, []).unwrap();
        if buf.elem == Elem::F32 { v } else { self.b.f_convert(f, None, v).unwrap() }
    }
    /// A float written to a buffer, rounded to the nearest number the buffer holds.
    pub fn store(&mut self, buf: crate::Buf, index: Word, value: Word) {
        let t = self.ty(buf.elem);
        let ptr = self.at(buf, index);
        let value = self.nearest(buf.elem, value);
        let v = if buf.elem == Elem::F32 { value } else { self.b.f_convert(t, None, value).unwrap() };
        self.b.store(ptr, v, None, []).unwrap();
    }

    /// The kernel's setting `ROUNDS`: whether it rounds to bf16 itself.
    fn rounds(&mut self) -> Word {
        if let Some(rounds) = self.rounds {
            return rounds;
        }
        let rounds = self.b.spec_constant_true(self.t_bool);
        self.b.decorate(rounds, Decoration::SpecId, [Operand::LiteralBit32(crate::ROUNDS)]);
        self.needs.rounds = true;
        self.rounds = Some(rounds);
        rounds
    }

    /// The float nearest to `value` among those a bf16 holds (a tie goes to the even one), still as a float: its
    /// conversion to bf16 is then exact, however the driver's own conversion rounds. Drivers differ: a Quadro RTX
    /// 6000 on 581.42 cuts toward zero, whatever rounding the kernel asks for, where an RTX PRO 6000 Blackwell on
    /// 621.61 gives the nearest; and a model's stream written 54 times loses 7 % when cut (`docs/BENCH.md`). The
    /// device turns this off (`ROUNDS`) where it has measured that the conversion alone gives the nearest.
    /// An f16 is rounded so always (`nearest_f16`): the measurement is of bf16. Other types are left to the
    /// conversion.
    pub fn nearest(&mut self, to: Elem, value: Word) -> Word {
        if to == Elem::F16 {
            return self.nearest_f16(value);
        }
        if to != Elem::Bf16 {
            return value;
        }
        let ours = self.rounds();
        self.bf16_rounded(value, Some(ours))
    }

    /// The float nearest to `value` among those a bf16 holds, always: a number the reference rounds to bf16
    /// in the middle of a computation, kept as a float (`nearest` leaves the rounding to a conversion that the device
    /// may have measured as the nearest; here there is no conversion).
    pub fn round_bf16(&mut self, value: Word) -> Word {
        self.bf16_rounded(value, None)
    }

    fn bf16_rounded(&mut self, value: Word, ours: Option<Word>) -> Word {
        // A bf16 is the upper half of a float's bits. Adding just under half of the lowest bit kept, plus that
        // bit itself, carries into the kept bits exactly when the nearest is the next one up; the carry may run
        // into the exponent, which is the next power of two (or infinity), as it should.
        let (u, f, b) = (self.t_u32, self.f32(), self.t_bool);
        let (sixteen, one, under_half, kept) = (self.cu(16), self.cu(1), self.cu(0x7FFF), self.cu(0xFFFF_0000));
        let bits = self.b.bitcast(u, None, value).unwrap();
        let lowest = self.b.shift_right_logical(u, None, bits, sixteen).unwrap();
        let odd = self.b.bitwise_and(u, None, lowest, one).unwrap();
        let up = self.b.i_add(u, None, bits, under_half).unwrap();
        let up = self.b.i_add(u, None, up, odd).unwrap();
        let rounded = self.b.bitwise_and(u, None, up, kept).unwrap();
        let rounded = self.b.bitcast(f, None, rounded).unwrap();
        // (Not a number stays what it was: the carry could turn its bits into a number's.)
        let nan = self.b.is_nan(b, None, value).unwrap();
        let number = self.b.logical_not(b, None, nan).unwrap();
        let rounds = match ours {
            Some(ours) => self.b.logical_and(b, None, ours, number).unwrap(),
            None => number,
        };
        self.b.select(f, None, rounds, rounded, value).unwrap()
    }

    /// The float nearest to `value` among those an f16 holds (a tie to the even one). An f16 keeps 10 of a float's
    /// 23 bits of mantissa: as for a bf16, just under half of the lowest bit kept and that bit are added and the 13
    /// bits below cut. Under 2^-14 an f16 is subnormal, its numbers 2^-24 apart: `value` is rounded to the nearest
    /// such. The Quadro RTX 6000's conversion (581.42) cuts toward zero, which put ACE Music's decoder 4 times
    /// further from f32 than PyTorch's f16 (`docs/BENCH.md`).
    pub fn nearest_f16(&mut self, value: Word) -> Word {
        let (u, f, b) = (self.t_u32, self.f32(), self.t_bool);
        let (thirteen, one, under_half, kept) = (self.cu(13), self.cu(1), self.cu(0x0FFF), self.cu(0xFFFF_E000));
        let bits = self.b.bitcast(u, None, value).unwrap();
        let lowest = self.b.shift_right_logical(u, None, bits, thirteen).unwrap();
        let odd = self.b.bitwise_and(u, None, lowest, one).unwrap();
        let up = self.b.i_add(u, None, bits, under_half).unwrap();
        let up = self.b.i_add(u, None, up, odd).unwrap();
        let rounded = self.b.bitwise_and(u, None, up, kept).unwrap();
        let rounded = self.b.bitcast(f, None, rounded).unwrap();
        // (Subnormal: a multiple of 2^-24, by GLSL.std.450 RoundEven.)
        let (scale, unscale, smallest) = (self.cf(16_777_216.0), self.cf(5.960_464_5e-8), self.cf(6.103_515_6e-5));
        let size = self.fabs(value);
        let small = self.b.f_ord_less_than(b, None, size, smallest).unwrap();
        let scaled = self.fmul(value, scale);
        let even = self.b.ext_inst(f, None, self.glsl, 2, [Operand::IdRef(scaled)]).unwrap();
        let sub = self.fmul(even, unscale);
        let rounded = self.b.select(f, None, small, sub, rounded).unwrap();
        let nan = self.b.is_nan(b, None, value).unwrap();
        self.b.select(f, None, nan, value, rounded).unwrap()
    }

    /// The sum of `a` over the threads of the subgroup, given to each of them. The kernel's workgroup must be one
    /// subgroup (`Kb::new` with the subgroup's size), which the device checks.
    pub fn subgroup_add(&mut self, a: Word) -> Word {
        self.cap(Capability::GroupNonUniform);
        self.cap(Capability::GroupNonUniformArithmetic);
        self.needs.subgroup = true;
        let (t, scope) = (self.f32(), self.cu(3));
        self.b.group_non_uniform_f_add(t, None, scope, GroupOperation::Reduce, a, None).unwrap()
    }

    /// The largest of `a` over the subgroup's threads.
    pub fn subgroup_max(&mut self, a: Word) -> Word {
        self.cap(Capability::GroupNonUniform);
        self.cap(Capability::GroupNonUniformArithmetic);
        self.needs.subgroup = true;
        let (t, scope) = (self.f32(), self.cu(3));
        self.b.group_non_uniform_f_max(t, None, scope, GroupOperation::Reduce, a, None).unwrap()
    }

    /// `a` of the thread whose place in the subgroup is this one's with the bits of `mask` flipped.
    pub fn subgroup_xor(&mut self, a: Word, mask: u32) -> Word {
        self.cap(Capability::GroupNonUniform);
        self.cap(Capability::GroupNonUniformShuffle);
        self.needs.subgroup = true;
        let (t, scope, mask) = (self.f32(), self.cu(3), self.cu(mask));
        self.b.group_non_uniform_shuffle_xor(t, None, scope, a, mask).unwrap()
    }

    /// `a` of the thread at place `lane` of the subgroup.
    pub fn subgroup_from(&mut self, a: Word, lane: Word) -> Word {
        self.cap(Capability::GroupNonUniform);
        self.cap(Capability::GroupNonUniformShuffle);
        self.needs.subgroup = true;
        let (t, scope) = (self.f32(), self.cu(3));
        self.b.group_non_uniform_shuffle(t, None, scope, a, lane).unwrap()
    }

    /// Bitwise and, unsigned.
    pub fn band(&mut self, a: Word, b: Word) -> Word {
        self.b.bitwise_and(self.t_u32, None, a, b).unwrap()
    }
    /// `a >> by`, unsigned.
    pub fn ushr(&mut self, a: Word, by: Word) -> Word {
        self.b.shift_right_logical(self.t_u32, None, a, by).unwrap()
    }
    /// `a << by`.
    pub fn ushl(&mut self, a: Word, by: Word) -> Word {
        self.b.shift_left_logical(self.t_u32, None, a, by).unwrap()
    }
    /// `a | b`.
    pub fn bor(&mut self, a: Word, b: Word) -> Word {
        self.b.bitwise_or(self.t_u32, None, a, b).unwrap()
    }
    /// `a ^ b`, unsigned.
    pub fn bxor(&mut self, a: Word, b: Word) -> Word {
        self.b.bitwise_xor(self.t_u32, None, a, b).unwrap()
    }
    /// A float that is not negative as an unsigned integer, its fraction cut.
    pub fn f2u(&mut self, a: Word) -> Word {
        self.b.convert_f_to_u(self.t_u32, None, a).unwrap()
    }
    /// A float's bits as an unsigned integer.
    pub fn bits(&mut self, value: Word) -> Word {
        self.b.bitcast(self.t_u32, None, value).unwrap()
    }
    /// A float written to a buffer of signed bytes: the nearest whole number (a tie to the even one), within
    /// -127 and 127.
    pub fn store_byte(&mut self, buf: crate::Buf, index: Word, value: Word) {
        assert!(buf.elem == Elem::I8, "the buffer holds signed bytes");
        let f = self.f32();
        // GLSL.std.450 RoundEven, FMin, FClamp's two ends by FMax.
        let r = self.b.ext_inst(f, None, self.glsl, 2, [Operand::IdRef(value)]).unwrap();
        let (low, high) = (self.cf(-127.0), self.cf(127.0));
        let r = self.fmax(r, low);
        let r = self.b.ext_inst(f, None, self.glsl, 37, [Operand::IdRef(r), Operand::IdRef(high)]).unwrap();
        let t = self.ty(Elem::I8);
        let v = self.b.convert_f_to_s(t, None, r).unwrap();
        let ptr = self.at(buf, index);
        self.b.store(ptr, v, None, []).unwrap();
    }
    /// Sixteen bytes written to a buffer of quads (`storage_quads`) at `index` (counted in quads).
    pub fn store_quad(&mut self, buf: crate::Buf, index: Word, words: [Word; 4]) {
        let t = self.b.type_vector(self.t_u32, 4);
        let v = self.b.composite_construct(t, None, words).unwrap();
        let ptr = self.at(buf, index);
        self.b.store(ptr, v, None, []).unwrap();
    }
    /// `a != b`, unsigned.
    pub fn une(&mut self, a: Word, b: Word) -> Word {
        self.b.i_not_equal(self.t_bool, None, a, b).unwrap()
    }
    /// `a == b`, unsigned.
    pub fn ueq(&mut self, a: Word, b: Word) -> Word {
        self.b.i_equal(self.t_bool, None, a, b).unwrap()
    }

    /// A function beside `main`, of result type `ret` and parameter types `params`: `body` is given the parameters
    /// and returns the result. It may use arithmetic and constants, not variables, loops or cooperative matrices
    /// (the driver calls it once per element, in any order).
    pub fn func(&mut self, ret: Word, params: &[Word], body: impl FnOnce(&mut Kb, &[Word]) -> Word + 'static) -> Word {
        let id = self.b.id();
        self.helpers.push(Helper { id, ret, params: params.to_vec(), body: Box::new(body) });
        id
    }

    fn coop2(&mut self, c: Capability) {
        self.cap(c);
        self.ext("SPV_NV_cooperative_matrix2");
        self.needs.coop2 = true;
    }

    /// A cooperative matrix with every element `value` (a constant of the matrix's number type).
    pub fn coop_const(&mut self, coop_ty: Word, value: Word) -> Word {
        self.b.constant_composite(coop_ty, [value])
    }

    /// Element by element, two matrices of one type.
    pub fn coop_fadd(&mut self, coop_ty: Word, a: Word, b: Word) -> Word {
        self.b.f_add(coop_ty, None, a, b).unwrap()
    }
    pub fn coop_fmul(&mut self, coop_ty: Word, a: Word, b: Word) -> Word {
        self.b.f_mul(coop_ty, None, a, b).unwrap()
    }
    /// Every element times one number.
    pub fn coop_scale(&mut self, coop_ty: Word, m: Word, by: Word) -> Word {
        self.b.matrix_times_scalar(coop_ty, None, m, by).unwrap()
    }

    /// Each row of `m` combined by `combine` (a function of two numbers, such as a sum or a maximum) into one
    /// number, which fills that row of the result. The result has `m`'s rows and may have other columns.
    pub fn coop_reduce_rows(&mut self, result_ty: Word, m: Word, combine: Word) -> Word {
        self.coop2(Capability::CooperativeMatrixReductionsNV);
        self.b.cooperative_matrix_reduce_nv(result_ty, None, m, CooperativeMatrixReduce::ROW, combine).unwrap()
    }

    /// `func(row, column, element, extras...)` for every element of `m`. An extra that is a matrix of `m`'s type
    /// gives its element at the same place; any other is passed as it is.
    pub fn coop_map(&mut self, coop_ty: Word, m: Word, func: Word, extras: &[Word]) -> Word {
        self.coop2(Capability::CooperativeMatrixPerElementOperationsNV);
        let id = self.b.id();
        let mut operands = vec![Operand::IdRef(m), Operand::IdRef(func)];
        operands.extend(extras.iter().map(|&e| Operand::IdRef(e)));
        // (The bindings have no builder for this instruction.)
        self.b.insert_into_block(InsertPoint::End, Instruction::new(Op::CooperativeMatrixPerElementOpNV, Some(coop_ty), Some(id), operands)).unwrap();
        id
    }

    /// Every element of a matrix of floats as the nearest number `to` holds (`nearest`), before the matrix is
    /// converted to that type. A kernel whose sums already go through a function of its own rounds there instead.
    pub fn coop_nearest(&mut self, coop_ty: Word, m: Word, to: Elem) -> Word {
        if to != Elem::Bf16 && to != Elem::F16 {
            return m;
        }
        let func = match self.nearest_fn.iter().find(|(e, _)| *e == to) {
            Some((_, func)) => *func,
            None => {
                let (f, u) = (self.f32(), self.t_u32);
                let func = self.func(f, &[u, u, f], move |kb, p| kb.nearest(to, p[2]));
                self.nearest_fn.push((to, func));
                func
            }
        };
        self.coop_map(coop_ty, m, func, &[])
    }

    /// Sums turned into an operand of a product: converted number by number to the operand's type (`to_ty`, of use
    /// A or B, same sides). The sums are those the operand's type holds already (`nearest`).
    pub fn coop_to_operand(&mut self, to_ty: Word, m: Word) -> Word {
        self.coop2(Capability::CooperativeMatrixConversionsNV);
        self.b.f_convert(to_ty, None, m).unwrap()
    }
}
