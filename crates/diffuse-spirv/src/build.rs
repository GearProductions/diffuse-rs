//! A small builder over `rspirv`: values are ids, the caller knows their types, and control flow is structured
//! (a counted loop, an `if`). Every variable of the function is hoisted to its first block when the kernel is
//! finished, as SPIR-V wants.

use crate::{Kernel, Needs};
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{
    AddressingModel, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FPEncoding, FunctionControl, LoopControl, MemoryAccess,
    MemoryModel, Op, SelectionControl, StorageClass, TensorAddressingOperands, Word,
};
use std::collections::HashMap;

/// A number type as it sits in a buffer or in a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    F32,
    /// IEEE half.
    F16,
    /// "Brain" float: a float's sign, exponent and first 7 bits of mantissa.
    Bf16,
    /// 8-bit float, 4 bits of exponent and 3 of mantissa: the "fp8" of scaled 8-bit weight files.
    F8E4M3,
    /// A signed byte: an 8-bit weight's code, widened to a float in the matrix units (`Gemm`'s 8-bit weights).
    I8,
    U32,
    I32,
}

impl Elem {
    /// Bytes of one number.
    pub fn bytes(self) -> u32 {
        match self {
            Elem::F32 | Elem::U32 | Elem::I32 => 4,
            Elem::F16 | Elem::Bf16 => 2,
            Elem::F8E4M3 | Elem::I8 => 1,
        }
    }
    pub fn is_float(self) -> bool {
        !matches!(self, Elem::U32 | Elem::I32 | Elem::I8)
    }
}

/// What a cooperative matrix is for in a product: the driver lays its numbers out across the subgroup accordingly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoopUse {
    A = 0,
    B = 1,
    Acc = 2,
}

/// Who holds a cooperative matrix: the 32 threads of a subgroup, or every thread of the workgroup (NVIDIA's second
/// extension, which then cuts the matrix into the units' tiles itself).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    Workgroup = 2,
    Subgroup = 3,
}

/// How a matrix lies in memory. With a stride `s`, element (row, column) is at `row * s + column` when row-major and
/// at `column * s + row` when column-major.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    RowMajor = 0,
    ColumnMajor = 1,
}

/// A storage buffer of the kernel: one array of `elem`.
#[derive(Clone, Copy, Debug)]
pub struct Buf {
    var: Word,
    pub elem: Elem,
    /// An array of four unsigned integers at a time (16 bytes, `storage_quads`), read whole by `load_quad`.
    quads: bool,
}

/// Memory the threads of a workgroup share: one array of unsigned integers.
#[derive(Clone, Copy, Debug)]
pub struct Shared {
    var: Word,
}

/// A variable of the function.
#[derive(Clone, Copy, Debug)]
pub struct Var {
    ptr: Word,
    ty: Word,
}

/// The builder of one compute kernel.
pub struct Kb {
    b: Builder,
    main: Word,
    glsl: Word,
    interface: Vec<Word>,
    vars: Vec<Instruction>,
    buffers: u32,
    needs: Needs,
    elems: HashMap<Elem, Word>,
    consts: HashMap<(Word, u32), Word>,
    caps: Vec<Capability>,
    exts: Vec<&'static str>,
    t_bool: Word,
    t_u32: Word,
    wg_id: Option<Word>,
    local_id: Option<Word>,
    helpers: Vec<Helper>,
    /// The function that rounds one element of a matrix (`coop_nearest`), once a kernel has asked for it.
    nearest_fn: Vec<(Elem, Word)>,
    /// The setting `ROUNDS`, once the kernel rounds anything.
    rounds: Option<Word>,
}

/// A function of the kernel beside `main` (what a reduction or a per-element operation calls), written out when
/// the kernel is finished: its id, result type, parameter types and body.
struct Helper {
    id: Word,
    ret: Word,
    params: Vec<Word>,
    body: Body,
}

/// A helper's body: given the builder and the parameters, it returns the result.
type Body = Box<dyn FnOnce(&mut Kb, &[Word]) -> Word>;

#[path = "ops.rs"]
mod ops;

impl Kb {
    /// A kernel whose workgroups are `local` threads on a line. Cooperative matrices are held by a subgroup, so a
    /// kernel that uses them takes the subgroup's size (32 on NVIDIA) or a multiple of it.
    pub fn new(local: u32) -> Kb {
        let mut b = Builder::new();
        b.set_version(1, 6);
        b.memory_model(AddressingModel::Logical, MemoryModel::Vulkan);
        let glsl = b.ext_inst_import("GLSL.std.450");
        let t_void = b.type_void();
        let t_bool = b.type_bool();
        let t_u32 = b.type_int(32, 0);
        let t_fn = b.type_function(t_void, []);
        let main = b.begin_function(t_void, None, FunctionControl::NONE, t_fn).unwrap();
        b.begin_block(None).unwrap();
        b.execution_mode(main, ExecutionMode::LocalSize, [local, 1, 1]);
        let mut kb = Kb {
            b,
            main,
            glsl,
            interface: Vec::new(),
            vars: Vec::new(),
            buffers: 0,
            needs: Needs { threads: local, ..Needs::default() },
            elems: HashMap::new(),
            consts: HashMap::new(),
            caps: Vec::new(),
            exts: Vec::new(),
            t_bool,
            t_u32,
            wg_id: None,
            local_id: None,
            helpers: Vec::new(),
            nearest_fn: Vec::new(),
            rounds: None,
        };
        kb.cap(Capability::Shader);
        kb.cap(Capability::VulkanMemoryModel);
        kb.elems.insert(Elem::U32, t_u32);
        kb
    }

    fn cap(&mut self, c: Capability) {
        if !self.caps.contains(&c) {
            self.caps.push(c);
        }
    }

    fn ext(&mut self, e: &'static str) {
        if !self.exts.contains(&e) {
            self.exts.push(e);
        }
    }

    /// The type of a number.
    pub fn ty(&mut self, e: Elem) -> Word {
        if let Some(&t) = self.elems.get(&e) {
            return t;
        }
        let t = match e {
            Elem::U32 => self.t_u32,
            Elem::I32 => self.b.type_int(32, 1),
            Elem::I8 => {
                self.cap(Capability::Int8);
                self.b.type_int(8, 1)
            }
            Elem::F32 => self.b.type_float(32, None),
            Elem::F16 => {
                self.cap(Capability::Float16);
                self.b.type_float(16, None)
            }
            Elem::Bf16 => {
                self.cap(Capability::BFloat16TypeKHR);
                self.ext("SPV_KHR_bfloat16");
                self.needs.bf16 = true;
                self.b.type_float(16, Some(FPEncoding::BFloat16KHR))
            }
            Elem::F8E4M3 => {
                self.cap(Capability::Float8EXT);
                self.ext("SPV_EXT_float8");
                self.needs.f8 = true;
                self.b.type_float(8, Some(FPEncoding::Float8E4M3EXT))
            }
        };
        self.elems.insert(e, t);
        t
    }

    /// The next storage buffer (set 0, bindings in the order of the calls): an array of `elem`.
    pub fn storage(&mut self, elem: Elem, read_only: bool) -> Buf {
        self.storage_of(elem, read_only, false)
    }

    /// A buffer read 16 bytes at a time, as four unsigned integers (`load_quad`): the widest load, for the kernels
    /// whose speed is the memory's (a weight's bf16 numbers, eight a load).
    pub fn storage_quads(&mut self, read_only: bool) -> Buf {
        self.storage_of(Elem::U32, read_only, true)
    }

    fn storage_of(&mut self, elem: Elem, read_only: bool, quads: bool) -> Buf {
        let t = if quads { self.b.type_vector(self.t_u32, 4) } else { self.ty(elem) };
        match elem.bytes() {
            2 => self.cap(Capability::StorageBuffer16BitAccess),
            1 => self.cap(Capability::StorageBuffer8BitAccess),
            _ => {}
        }
        // (An array type of its own for each buffer: decorations are per type, and two buffers of one type would
        // decorate it twice.)
        let arr = self.b.id();
        self.b.type_runtime_array_id(Some(arr), t);
        self.b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(if quads { 16 } else { elem.bytes() })]);
        let st = self.b.id();
        self.b.type_struct_id(Some(st), [arr]);
        self.b.decorate(st, Decoration::Block, []);
        self.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let ptr = self.b.type_pointer(None, StorageClass::StorageBuffer, st);
        let var = self.b.id();
        // (A module-level variable: written into the globals whatever block is open.)
        self.b.module_mut().types_global_values.push(Instruction::new(
            Op::Variable,
            Some(ptr),
            Some(var),
            vec![Operand::StorageClass(StorageClass::StorageBuffer)],
        ));
        self.b.decorate(var, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        self.b.decorate(var, Decoration::Binding, [Operand::LiteralBit32(self.buffers)]);
        if read_only {
            self.b.decorate(var, Decoration::NonWritable, []);
        }
        self.buffers += 1;
        self.interface.push(var);
        Buf { var, elem, quads }
    }

    fn builtin(&mut self, which: BuiltIn, vector: bool) -> Word {
        let t = if vector { self.b.type_vector(self.t_u32, 3) } else { self.t_u32 };
        let ptr = self.b.type_pointer(None, StorageClass::Input, t);
        let var = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(
            Op::Variable,
            Some(ptr),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Input)],
        ));
        self.b.decorate(var, Decoration::BuiltIn, [Operand::BuiltIn(which)]);
        self.interface.push(var);
        self.b.load(t, None, var, None, []).unwrap()
    }

    /// One coordinate (0, 1 or 2) of the workgroup's place in the dispatch.
    pub fn workgroup_id(&mut self, axis: u32) -> Word {
        let v = match self.wg_id {
            Some(v) => v,
            None => {
                let v = self.builtin(BuiltIn::WorkgroupId, true);
                self.wg_id = Some(v);
                v
            }
        };
        self.b.composite_extract(self.t_u32, None, v, [axis]).unwrap()
    }

    /// The thread's place in its workgroup.
    pub fn local_index(&mut self) -> Word {
        match self.local_id {
            Some(v) => v,
            None => {
                let v = self.builtin(BuiltIn::LocalInvocationIndex, false);
                self.local_id = Some(v);
                v
            }
        }
    }

    /// An unsigned constant.
    pub fn cu(&mut self, v: u32) -> Word {
        let t = self.t_u32;
        self.const_bits(t, v)
    }

    /// A float constant.
    pub fn cf(&mut self, v: f32) -> Word {
        let t = self.ty(Elem::F32);
        self.const_bits(t, v.to_bits())
    }

    fn const_bits(&mut self, ty: Word, bits: u32) -> Word {
        if let Some(&c) = self.consts.get(&(ty, bits)) {
            return c;
        }
        let c = self.b.constant_bit32(ty, bits);
        self.consts.insert((ty, bits), c);
        c
    }

    pub fn add(&mut self, a: Word, b: Word) -> Word {
        self.b.i_add(self.t_u32, None, a, b).unwrap()
    }
    pub fn sub(&mut self, a: Word, b: Word) -> Word {
        self.b.i_sub(self.t_u32, None, a, b).unwrap()
    }
    pub fn mul(&mut self, a: Word, b: Word) -> Word {
        self.b.i_mul(self.t_u32, None, a, b).unwrap()
    }
    pub fn umin(&mut self, a: Word, b: Word) -> Word {
        // GLSL.std.450 UMin.
        self.b.ext_inst(self.t_u32, None, self.glsl, 38, [Operand::IdRef(a), Operand::IdRef(b)]).unwrap()
    }
    pub fn ult(&mut self, a: Word, b: Word) -> Word {
        self.b.u_less_than(self.t_bool, None, a, b).unwrap()
    }

    /// A variable of the function, of type `ty`, undefined until set.
    pub fn var(&mut self, ty: Word) -> Var {
        let ptr_ty = self.b.type_pointer(None, StorageClass::Function, ty);
        let ptr = self.b.id();
        self.vars.push(Instruction::new(Op::Variable, Some(ptr_ty), Some(ptr), vec![Operand::StorageClass(StorageClass::Function)]));
        Var { ptr, ty }
    }
    pub fn get(&mut self, v: Var) -> Word {
        self.b.load(v.ty, None, v.ptr, None, []).unwrap()
    }
    pub fn set(&mut self, v: Var, value: Word) {
        self.b.store(v.ptr, value, None, []).unwrap();
    }

    /// `for i in (start..end).step_by(step)`, with unsigned ids for the three.
    pub fn for_range(&mut self, start: Word, end: Word, step: Word, body: impl FnOnce(&mut Kb, Word)) {
        self.for_range_with(start, end, step, LoopControl::NONE, body)
    }

    /// The same, with a hint to the driver on unrolling the loop.
    pub fn for_range_with(&mut self, start: Word, end: Word, step: Word, control: LoopControl, body: impl FnOnce(&mut Kb, Word)) {
        let i = self.var(self.t_u32);
        self.set(i, start);
        let (head, test, inside, next, out) = (self.b.id(), self.b.id(), self.b.id(), self.b.id(), self.b.id());
        self.b.branch(head).unwrap();
        self.b.begin_block(Some(head)).unwrap();
        self.b.loop_merge(out, next, control, []).unwrap();
        self.b.branch(test).unwrap();
        self.b.begin_block(Some(test)).unwrap();
        let at = self.get(i);
        let go = self.ult(at, end);
        self.b.branch_conditional(go, inside, out, []).unwrap();
        self.b.begin_block(Some(inside)).unwrap();
        body(self, at);
        self.b.branch(next).unwrap();
        self.b.begin_block(Some(next)).unwrap();
        let at = self.get(i);
        let then = self.add(at, step);
        self.set(i, then);
        self.b.branch(head).unwrap();
        self.b.begin_block(Some(out)).unwrap();
    }

    /// `if cond { then }`.
    pub fn if_(&mut self, cond: Word, then: impl FnOnce(&mut Kb)) {
        let (yes, out) = (self.b.id(), self.b.id());
        self.b.selection_merge(out, SelectionControl::NONE).unwrap();
        self.b.branch_conditional(cond, yes, out, []).unwrap();
        self.b.begin_block(Some(yes)).unwrap();
        then(self);
        self.b.branch(out).unwrap();
        self.b.begin_block(Some(out)).unwrap();
    }

    /// `if cond { return }`: the thread ends here. Only where the whole workgroup decides alike, as its barriers
    /// wait for every thread of it.
    pub fn return_if(&mut self, cond: Word) {
        let (yes, out) = (self.b.id(), self.b.id());
        self.b.selection_merge(out, SelectionControl::NONE).unwrap();
        self.b.branch_conditional(cond, yes, out, []).unwrap();
        self.b.begin_block(Some(yes)).unwrap();
        self.b.ret().unwrap();
        self.b.begin_block(Some(out)).unwrap();
    }

    /// A pointer to element `index` of a buffer.
    pub fn at(&mut self, buf: Buf, index: Word) -> Word {
        let t = if buf.quads { self.b.type_vector(self.t_u32, 4) } else { self.ty(buf.elem) };
        let ptr = self.b.type_pointer(None, StorageClass::StorageBuffer, t);
        let zero = self.cu(0);
        self.b.access_chain(ptr, None, buf.var, [zero, index]).unwrap()
    }

    /// Memory the workgroup's threads share, of `words` unsigned integers, holding nothing at first. What a thread
    /// writes the others read after a `barrier`.
    pub fn shared(&mut self, words: u32) -> Shared {
        let len = self.cu(words);
        let array = self.b.type_array(self.t_u32, len);
        let ptr = self.b.type_pointer(None, StorageClass::Workgroup, array);
        let var = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(
            Op::Variable,
            Some(ptr),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Workgroup)],
        ));
        self.interface.push(var);
        Shared { var }
    }

    fn at_shared(&mut self, shared: Shared, index: Word) -> Word {
        let ptr = self.b.type_pointer(None, StorageClass::Workgroup, self.t_u32);
        self.b.access_chain(ptr, None, shared.var, [index]).unwrap()
    }

    pub fn load_shared(&mut self, shared: Shared, index: Word) -> Word {
        let ptr = self.at_shared(shared, index);
        self.b.load(self.t_u32, None, ptr, Some(MemoryAccess::NON_PRIVATE_POINTER), []).unwrap()
    }

    pub fn store_shared(&mut self, shared: Shared, index: Word, value: Word) {
        let ptr = self.at_shared(shared, index);
        self.b.store(ptr, value, Some(MemoryAccess::NON_PRIVATE_POINTER), []).unwrap();
    }

    /// Every thread of the workgroup waits here for the others, and then sees what they wrote to shared memory.
    pub fn barrier(&mut self) {
        // (Scope: the workgroup. Acquire and release, of workgroup memory, made available and visible.)
        let (scope, semantics) = (self.cu(2), self.cu(0x8 | 0x100 | 0x2000 | 0x4000));
        self.b.control_barrier(scope, scope, semantics).unwrap();
    }

    /// A cooperative matrix read from shared memory, row after row, its first number at the word `index` and each row
    /// `stride` words further (two 16-bit numbers a word).
    pub fn coop_load_shared(&mut self, coop_ty: Word, shared: Shared, index: Word, stride: Word) -> Word {
        let ptr = self.at_shared(shared, index);
        let l = self.cu(Layout::RowMajor as u32);
        self.b.cooperative_matrix_load_khr(coop_ty, None, ptr, l, Some(stride), Some(MemoryAccess::NON_PRIVATE_POINTER), []).unwrap()
    }

    pub fn coop_store_shared(&mut self, m: Word, shared: Shared, index: Word, stride: Word) {
        let ptr = self.at_shared(shared, index);
        let l = self.cu(Layout::RowMajor as u32);
        self.b.cooperative_matrix_store_khr(ptr, m, l, Some(stride), Some(MemoryAccess::NON_PRIVATE_POINTER), []).unwrap();
    }

    /// The type of a `rows` x `cols` cooperative matrix of `elem`.
    pub fn coop_ty(&mut self, elem: Elem, rows: u32, cols: u32, usage: CoopUse, scope: Scope) -> Word {
        if scope == Scope::Workgroup {
            self.needs.coop2 = true;
        }
        self.cap(Capability::CooperativeMatrixKHR);
        self.ext("SPV_KHR_cooperative_matrix");
        self.needs.coop = true;
        match elem {
            Elem::Bf16 => self.cap(Capability::BFloat16CooperativeMatrixKHR),
            Elem::F8E4M3 => self.cap(Capability::Float8CooperativeMatrixEXT),
            _ => {}
        }
        let t = self.ty(elem);
        let (scope, r, c, u) = (self.cu(scope as u32), self.cu(rows), self.cu(cols), self.cu(usage as u32));
        self.b.type_cooperative_matrix_khr(t, scope, r, c, u)
    }

    /// A cooperative matrix of zeros.
    pub fn coop_zero(&mut self, coop_ty: Word) -> Word {
        self.b.constant_null(coop_ty)
    }

    /// A cooperative matrix read from a buffer: its first number at `index`, `stride` numbers from one row to the
    /// next (or one column to the next, column-major).
    pub fn coop_load(&mut self, coop_ty: Word, buf: Buf, index: Word, stride: Word, layout: Layout) -> Word {
        let ptr = self.at(buf, index);
        let l = self.cu(layout as u32);
        self.b.cooperative_matrix_load_khr(coop_ty, None, ptr, l, Some(stride), None, []).unwrap()
    }

    pub fn coop_store(&mut self, m: Word, buf: Buf, index: Word, stride: Word, layout: Layout) {
        let ptr = self.at(buf, index);
        let l = self.cu(layout as u32);
        self.b.cooperative_matrix_store_khr(ptr, m, l, Some(stride), None, []).unwrap();
    }

    /// A buffer's numbers as a matrix of `rows` x `cols`, row after row, for `coop_load_tensor` (NVIDIA's tensor
    /// addressing): the layout's type and the layout.
    pub fn tensor_layout(&mut self, rows: u32, cols: u32) -> (Word, Word) {
        self.cap(Capability::TensorAddressingNV);
        self.cap(Capability::CooperativeMatrixTensorAddressingNV);
        self.ext("SPV_NV_tensor_addressing");
        self.ext("SPV_NV_cooperative_matrix2");
        self.needs.coop2 = true;
        // (Two dimensions, no clamping: every tile read is inside the matrix.)
        let (two, clamp) = (self.cu(2), self.cu(0));
        let ty = self.b.type_tensor_layout_nv(two, clamp);
        let made = self.b.create_tensor_layout_nv(ty, None).unwrap();
        let (r, c) = (self.cu(rows), self.cu(cols));
        (ty, self.b.tensor_layout_set_dimension_nv(ty, None, made, [r, c]).unwrap())
    }

    /// A cooperative matrix read through a tensor layout (`tensor_layout`): the block of `span` rows and columns from
    /// row `at[0]`, column `at[1]`, or that block's transpose (a block of a weight's rows read as a product's `B`).
    pub fn coop_load_tensor(&mut self, coop_ty: Word, buf: Buf, layout: (Word, Word), at: [Word; 2], span: [u32; 2], transpose: bool) -> Word {
        let (s0, s1) = (self.cu(span[0]), self.cu(span[1]));
        let slice = self.b.tensor_layout_slice_nv(layout.0, None, layout.1, [at[0], s0, at[1], s1]).unwrap();
        let zero = self.cu(0);
        let ptr = self.at(buf, zero);
        let object = self.b.constant_null(coop_ty);
        if transpose {
            let (two, no, one) = (self.cu(2), self.b.constant_false(self.t_bool), self.cu(1));
            let view_ty = self.b.type_tensor_view_nv(two, no, [one, zero]);
            let view = self.b.create_tensor_view_nv(view_ty, None).unwrap();
            self.b
                .cooperative_matrix_load_tensor_nv(
                    coop_ty,
                    None,
                    ptr,
                    object,
                    slice,
                    MemoryAccess::NONE,
                    TensorAddressingOperands::TENSOR_VIEW,
                    [Operand::IdRef(view)],
                )
                .unwrap()
        } else {
            self.b
                .cooperative_matrix_load_tensor_nv(coop_ty, None, ptr, object, slice, MemoryAccess::NONE, TensorAddressingOperands::NONE, [])
                .unwrap()
        }
    }

    /// `a * b + c` on the matrix units.
    pub fn coop_mul_add(&mut self, acc_ty: Word, a: Word, b: Word, c: Word) -> Word {
        self.b.cooperative_matrix_mul_add_khr(acc_ty, None, a, b, c, None).unwrap()
    }

    /// `a * b + c` on the matrix units, of signed integers (bytes multiplied, 32-bit integers summed).
    pub fn coop_mul_add_signed(&mut self, acc_ty: Word, a: Word, b: Word, c: Word) -> Word {
        use rspirv::spirv::CooperativeMatrixOperands as O;
        let signed = O::MATRIX_A_SIGNED_COMPONENTS_KHR
            | O::MATRIX_B_SIGNED_COMPONENTS_KHR
            | O::MATRIX_C_SIGNED_COMPONENTS_KHR
            | O::MATRIX_RESULT_SIGNED_COMPONENTS_KHR;
        self.b.cooperative_matrix_mul_add_khr(acc_ty, None, a, b, c, Some(signed)).unwrap()
    }

    /// A cooperative matrix converted number by number to another float type (same size and use).
    pub fn coop_convert(&mut self, to_ty: Word, m: Word) -> Word {
        self.b.f_convert(to_ty, None, m).unwrap()
    }

    /// A cooperative matrix of signed integers as one of floats of the same shape and use (each number exactly,
    /// while it fits the float's mantissa: a byte's always does).
    pub fn coop_from_ints(&mut self, to_ty: Word, m: Word) -> Word {
        self.b.convert_s_to_f(to_ty, None, m).unwrap()
    }

    /// Ends the kernel.
    pub fn finish(mut self) -> Kernel {
        self.b.ret().unwrap();
        self.b.end_function().unwrap();
        // The helper functions, after `main` in the building and before it in the module (a function is defined
        // before it is named by an instruction).
        let helpers = std::mem::take(&mut self.helpers);
        let count = helpers.len();
        for h in helpers {
            let fn_ty = self.b.type_function(h.ret, h.params.clone());
            self.b.begin_function(h.ret, Some(h.id), FunctionControl::NONE, fn_ty).unwrap();
            let params: Vec<Word> = h.params.iter().map(|&t| self.b.function_parameter(t).unwrap()).collect();
            self.b.begin_block(None).unwrap();
            let result = (h.body)(&mut self, &params);
            self.b.ret_value(result).unwrap();
            self.b.end_function().unwrap();
        }
        assert!(self.helpers.is_empty(), "a helper function cannot declare another");
        let (main, interface) = (self.main, std::mem::take(&mut self.interface));
        self.b.entry_point(ExecutionModel::GLCompute, main, "main", interface);
        for c in std::mem::take(&mut self.caps) {
            self.b.capability(c);
        }
        for e in std::mem::take(&mut self.exts) {
            self.b.extension(e);
        }
        let vars = std::mem::take(&mut self.vars);
        let (buffers, needs) = (self.buffers, self.needs);
        let mut module = self.b.module();
        let first = &mut module.functions[0].blocks[0].instructions;
        first.splice(0..0, vars);
        module.functions.rotate_left(1);
        debug_assert_eq!(module.functions.len(), count + 1);
        use rspirv::binary::Assemble;
        Kernel {
            words: module.assemble(),
            buffers,
            needs,
            ptx: None,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            matrix: None,
        }
    }
}
