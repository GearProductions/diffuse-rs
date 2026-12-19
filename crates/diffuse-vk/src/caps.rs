/// A number type of the matrix units, as the driver names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Number {
    F16,
    F32,
    Bf16,
    F8E4M3,
    F8E5M2,
    I8,
    U8,
    I32,
    U32,
    /// A type this engine has no use for yet, by the driver's number.
    Other(i32),
}

impl Number {
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    pub(crate) fn from_raw(v: i32) -> Number {
        match v {
            0 => Number::F16,
            1 => Number::F32,
            3 => Number::I8,
            5 => Number::I32,
            7 => Number::U8,
            9 => Number::U32,
            1000141000 => Number::Bf16,
            1000491002 => Number::F8E4M3,
            1000491003 => Number::F8E5M2,
            v => Number::Other(v),
        }
    }
}

/// One product the matrix units do: `m` x `k` of `a` times `k` x `n` of `b`, added to `m` x `n` of `c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopKind {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: Number,
    pub b: Number,
    pub c: Number,
    pub result: Number,
    /// Held by a subgroup; otherwise by the whole workgroup.
    pub subgroup: bool,
}

/// A product of matrices of sizes chosen by the kernel (NVIDIA's second extension): any multiples of the three
/// granularities, up to `Caps::coop_max_side`. Held by the workgroup, which then has `threads` threads, the driver
/// staging the loads through the workgroup's shared memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlexKind {
    pub m_step: u32,
    pub n_step: u32,
    pub k_step: u32,
    pub a: Number,
    pub b: Number,
    pub c: Number,
    pub result: Number,
    pub subgroup: bool,
    /// The workgroup's size these matrices ask for (0 for a subgroup's).
    pub threads: u32,
}

/// What of NVIDIA's second cooperative matrix extension the driver offers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Coop2 {
    pub workgroup_scope: bool,
    pub flexible: bool,
    pub reductions: bool,
    pub conversions: bool,
    pub per_element: bool,
    pub tensor_addressing: bool,
    pub block_loads: bool,
}

/// What the device offers.
#[derive(Clone, Debug, Default)]
pub struct Caps {
    pub name: String,
    pub driver: String,
    /// The queue family the engine's work is sent to, in words.
    pub queue: String,
    /// Bytes of the card's own memory.
    pub vram: u64,
    pub discrete: bool,
    pub subgroup: u32,
    pub f16: bool,
    pub storage16: bool,
    pub storage8: bool,
    /// Cooperative matrices at all.
    pub coop: bool,
    pub coop_bf16: bool,
    pub coop_f8: bool,
    /// Every product the driver lists.
    pub coop_kinds: Vec<CoopKind>,
    pub coop2: Coop2,
    /// Products of matrices of chosen sizes.
    pub flex_kinds: Vec<FlexKind>,
    /// The longest side of such a matrix, the largest workgroup that may hold one, and the shared memory the driver
    /// keeps for itself when one does.
    pub coop_max_side: u32,
    pub coop_max_threads: u32,
    pub coop_reserved_shared: u32,
    /// The largest range one binding of a storage buffer may cover.
    pub max_binding: u64,
    /// The most workgroups one dispatch may have along x, y and z.
    pub max_groups: [u32; 3],
    /// A binding may start at any multiple of this many bytes of its buffer.
    pub offset_align: u64,
    /// Whether the driver's own conversion of a float to bf16 gives the nearest bf16, for a number alone and for
    /// a product's results: measured when the device is opened (`Gpu::driver_rounds`). Where it does not, or
    /// where there is no bf16 to measure, the kernels round before they convert.
    pub bf16_nearest: bool,
    /// Whether a product's walk over its inner numbers runs faster rolled when it is not whole eights of blocks
    /// (`diffuse_spirv::gemm::rolled`): measured when the device is opened (`Gpu::rolled_walks`).
    pub rolled_walks: bool,
    /// Whether kernels written for NVIDIA's CUDA (PTX) run in the device's own command buffers, on its buffers'
    /// addresses (`VK_NV_cuda_kernel_launch` and buffer device addresses).
    pub cuda: bool,
}

impl Caps {
    /// Whether the matrix units multiply 16 x 16 tiles of `a` by `b` into `c`.
    pub fn multiplies(&self, a: Number, b: Number, c: Number) -> bool {
        self.coop_kinds.iter().any(|k| k.subgroup && k.m == 16 && k.n == 16 && k.k == 16 && k.a == a && k.b == b && k.c == c && k.result == c)
    }
}
