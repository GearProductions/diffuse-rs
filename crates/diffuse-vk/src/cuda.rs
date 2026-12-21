//! Kernels written for NVIDIA's CUDA (PTX), run in the device's own command buffers (`VK_NV_cuda_kernel_launch`):
//! they read and write the device's buffers by address, between its other kernels, in the same submission. The
//! driver compiles the PTX; nothing of CUDA's toolkit is needed.

use crate::{Buffer, Gpu};
use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use std::ffi::{CString, c_void};
use std::time::Duration;

/// A CUDA kernel the driver compiled: its module and its entry.
pub struct CudaKernel {
    module: vk::CudaModuleNV,
    function: vk::CudaFunctionNV,
}

/// One launch of a CUDA kernel: its blocks, threads, dynamic shared memory and 64-bit parameters (addresses from
/// `Gpu::address`, or numbers).
pub struct CudaLaunch<'a> {
    pub kernel: &'a CudaKernel,
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub shared: u32,
    pub params: &'a [u64],
}

impl Gpu {
    fn cuda_device(&self) -> Result<&ash::nv::cuda_kernel_launch::Device> {
        self.cuda.as_ref().ok_or_else(|| anyhow!("{}: the driver does not run CUDA kernels in Vulkan (VK_NV_cuda_kernel_launch)", self.caps.name))
    }

    /// Hands PTX to the driver and takes its kernel `entry`.
    pub fn cuda_kernel(&self, ptx: &str, entry: &str) -> Result<CudaKernel> {
        let cuda = self.cuda_device()?;
        // The driver reads PTX as a string that ends in a zero.
        let text = CString::new(ptx).context("PTX with a zero byte inside")?;
        let name = CString::new(entry)?;
        unsafe {
            let bytes = text.as_bytes_with_nul();
            let module = cuda
                .create_cuda_module(&vk::CudaModuleCreateInfoNV { data_size: bytes.len(), p_data: bytes.as_ptr().cast(), ..Default::default() }, None)
                .map_err(|e| anyhow!("the driver refused the PTX: {e}"))?;
            match cuda.create_cuda_function(&vk::CudaFunctionCreateInfoNV { module, p_name: name.as_ptr(), ..Default::default() }, None) {
                Ok(function) => Ok(CudaKernel { module, function }),
                Err(e) => {
                    cuda.destroy_cuda_module(module, None);
                    bail!("the PTX has no kernel {entry}: {e}")
                }
            }
        }
    }

    pub fn free_cuda_kernel(&self, k: CudaKernel) {
        if let Some(cuda) = &self.cuda {
            unsafe {
                cuda.destroy_cuda_function(k.function, None);
                cuda.destroy_cuda_module(k.module, None);
            }
        }
    }

    /// Where a buffer lies in the card's address space, for a CUDA kernel to read it.
    pub fn address(&self, b: &Buffer) -> Result<u64> {
        if !self.caps.cuda {
            bail!("{}: buffers have no addresses for CUDA kernels on this device", self.caps.name);
        }
        Ok(unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buffer)) })
    }

    /// A barrier on either side of a CUDA kernel: what was written before it, all that comes after may read and
    /// write. Of every stage, as a CUDA launch is not said to be a compute shader's.
    pub(crate) unsafe fn cuda_barrier(&self, cmd: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Records a CUDA kernel's launch. A barrier must follow (`cuda_barrier`) before what it wrote is read. The device
    /// runs CUDA kernels (the kernel was made by it).
    pub(crate) unsafe fn record_cuda(&self, cmd: vk::CommandBuffer, l: &CudaLaunch) {
        let cuda = self.cuda.as_ref().expect("a CUDA kernel comes from a device that runs them");
        // The driver is handed a pointer to each parameter.
        let params: Vec<*const c_void> = l.params.iter().map(|p| (p as *const u64).cast()).collect();
        let info = vk::CudaLaunchInfoNV {
            function: l.kernel.function,
            grid_dim_x: l.groups[0],
            grid_dim_y: l.groups[1],
            grid_dim_z: l.groups[2],
            block_dim_x: l.threads[0],
            block_dim_y: l.threads[1],
            block_dim_z: l.threads[2],
            shared_mem_bytes: l.shared,
            param_count: params.len(),
            p_params: params.as_ptr(),
            ..Default::default()
        };
        unsafe {
            cuda.cmd_cuda_launch_kernel(cmd, &info);
        }
    }

    /// Runs a CUDA kernel's launch `times` over, as one submission, and waits.
    pub fn run_cuda(&self, l: &CudaLaunch, times: u32) -> Result<Duration> {
        self.cuda_device()?;
        unsafe {
            self.submit(|cmd| {
                for _ in 0..times {
                    self.record_cuda(cmd, l);
                    self.cuda_barrier(cmd);
                }
            })
        }
    }
}
