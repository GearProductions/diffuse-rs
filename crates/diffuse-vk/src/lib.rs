//! The Vulkan device of diffuse-rs.
//!
//! Vulkan is loaded from the display driver at run time: there is nothing to install. The device is opened with
//! what the kernels use and nothing else (no bounds-checked buffer access, which costs on every read), and says what
//! its matrix units multiply, so that a kernel is chosen for the card and not hoped to run on it.

mod cuda;
mod device;
mod fitting;
mod plan;
mod rounding;
mod run;

pub use cuda::{CudaKernel, CudaLaunch};
pub use device::{Caps, Coop2, CoopKind, FlexKind, Gpu, Number};
pub use plan::Loaded;
pub use run::{Buffer, Pipeline, Repeated, Step};
