//! GPU devices for diffuse-rs. Apple Silicon uses Metal 4 on macOS. Other targets use Vulkan.
//!
//! Vulkan is loaded from the display driver at run time: there is nothing to install. The device is opened with
//! what the kernels use and nothing else (no bounds-checked buffer access, which costs on every read), and says what
//! its matrix units multiply, so that a kernel is chosen for the card and not hoped to run on it.

mod caps;
mod plan;
mod stop;
pub use caps::{Caps, Coop2, CoopKind, FlexKind, Number};
pub use plan::{Loaded, block_calls};
pub use stop::{Cancelled, Stop};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use metal::{Buffer, Gpu, Pipeline, Repeated, Step};

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod cuda;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod device;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod fitting;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod rounding;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod run;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub use cuda::{CudaKernel, CudaLaunch};
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub use device::Gpu;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub use run::{Buffer, Pipeline, Repeated, Step};
