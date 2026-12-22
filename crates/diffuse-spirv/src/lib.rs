//! The kernels of diffuse-rs, written out as SPIR-V from Rust.
//!
//! No shading language sits in between: a kernel is built instruction by instruction, with its sizes written in as
//! constants, and handed to the driver as it is. That is what lets a kernel use the matrix units (the tensor cores)
//! with every number type the driver offers, the 16-bit "brain" floats and the 8-bit floats included, which no
//! shading language front end written in Rust emits today.

pub mod attention;
mod build;
pub mod decode;
pub mod delta;
pub mod gemm;
pub mod gemv;
pub mod image;
pub mod line;
pub mod nearby;
pub mod plan;
pub mod rows;
pub mod sparse;
pub mod video;
pub mod window;

pub use build::{Buf, CoopUse, Elem, Kb, Layout, Scope, Shared, Var};

/// A kernel ready for the driver.
#[derive(Clone, Debug)]
pub struct Kernel {
    /// The SPIR-V module. Its entry point is `main`.
    pub words: Vec<u32>,
    /// How many storage buffers it binds (set 0, bindings 0 to this, in order).
    pub buffers: u32,
    /// What it asks of the device.
    pub needs: Needs,
    /// The same work written for NVIDIA's CUDA, faster there: a device that runs CUDA kernels takes it in place of
    /// the SPIR-V, with the same buffers.
    pub ptx: Option<Ptx>,
    /// Retain the matrix operation on Apple. The Metal driver has its own tiling.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub matrix: Option<Box<Matrix>>,
}

/// A kernel in PTX, the form NVIDIA's driver compiles for its cards. It takes the card's address of each buffer the
/// SPIR-V binds, in the same order, from where the binding starts. A kernel with no SPIR-V (`words` empty) runs only
/// where its PTX does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ptx {
    pub text: String,
    /// The kernel's name in the module.
    pub entry: String,
    /// Its blocks, threads a block, and bytes of shared memory a block.
    pub groups: [u32; 3],
    pub threads: u32,
    pub shared: u32,
}

/// What a kernel asks of the device, for the device to refuse it by name instead of by a crash in the driver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    pub coop: bool,
    pub bf16: bool,
    pub f8: bool,
    /// Matrices held by a workgroup, of chosen sides (NVIDIA's second cooperative matrix extension).
    pub coop2: bool,
    /// Sums over a subgroup: the kernel's workgroup must be exactly one subgroup.
    pub subgroup: bool,
    /// Threads of a workgroup.
    pub threads: u32,
    /// The kernel writes bf16 and can round to it itself: it has the setting `ROUNDS`.
    pub rounds: bool,
}

/// The number of a kernel's one setting given when a device takes it (a specialization constant, true or false):
/// whether the kernel rounds a float to the nearest bf16 itself before converting it. True unless told: a device
/// says false where it has measured that its driver's conversion gives the nearest already.
pub const ROUNDS: u32 = 0;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[derive(Clone, Debug)]
pub enum Matrix {
    Product(gemm::Gemm),
    /// The second operand is affine Q4 with a scale and bias per 64 values.
    Affine4(gemm::Gemm),
    Attention(attention::Attention),
    Window(window::WindowAttention),
    Nearby(nearby::Nearby),
    SparseScores(sparse::Sparse),
    SparseAttention(sparse::Sparse),
}
