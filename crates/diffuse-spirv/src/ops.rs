//! More of the builder: float arithmetic, helper functions, and what NVIDIA's second cooperative matrix extension
//! adds (reductions along rows, functions applied per element, conversions between uses).

use super::{Helper, Kb};
use crate::Elem;
use rspirv::dr::{InsertPoint, Instruction, Operand};
use rspirv::spirv::{Capability, CooperativeMatrixReduce, GroupOperation, Op, Word};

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
    /// One number of a buffer of unsigned integers, as it is.
    pub fn load_u32(&mut self, buf: crate::Buf, index: Word) -> Word {
        assert!(buf.elem == Elem::U32, "the buffer holds unsigned integers");
        let t = self.ty(Elem::U32);
        let ptr = self.at(buf, index);
        self.b.load(t, None, ptr, None, []).unwrap()
    }
    /// `if cond { a } else { b }`, floats.
    pub fn fselect(&mut self, cond: Word, a: Word, b: Word) -> Word {
        let t = self.f32();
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
    pub fn load(&mut self, buf: crate::Buf, index: Word) -> Word {
        let (t, f) = (self.ty(buf.elem), self.f32());
        let ptr = self.at(buf, index);
        let v = self.b.load(t, None, ptr, None, []).unwrap();
        if buf.elem == Elem::F32 { v } else { self.b.f_convert(f, None, v).unwrap() }
    }
    /// A float written to a buffer, rounded to what the buffer holds.
    pub fn store(&mut self, buf: crate::Buf, index: Word, value: Word) {
        let t = self.ty(buf.elem);
        let ptr = self.at(buf, index);
        let v = if buf.elem == Elem::F32 { value } else { self.b.f_convert(t, None, value).unwrap() };
        self.b.store(ptr, v, None, []).unwrap();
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

    /// Sums turned into an operand of a product: converted number by number to the operand's type (`to_ty`, of use
    /// A or B, same sides).
    pub fn coop_to_operand(&mut self, to_ty: Word, m: Word) -> Word {
        self.coop2(Capability::CooperativeMatrixConversionsNV);
        self.b.f_convert(to_ty, None, m).unwrap()
    }
}
