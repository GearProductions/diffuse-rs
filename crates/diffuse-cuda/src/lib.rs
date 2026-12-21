//! The CUDA device of diffuse-rs: NVIDIA's driver interface (`nvcuda`, shipped with the display driver), loaded at
//! run time, and kernels written as PTX text from Rust, which the driver compiles for its card. No toolkit, no
//! compiler outside the binary.
//!
//! Where Vulkan reaches the matrix units only through what the driver does with a whole tile (NVIDIA's cooperative
//! matrices), PTX says each instruction: the staged loads into shared memory, the fragments' loads and the units'
//! products. That is how cuBLAS's products are built, and what this crate is for: the products (and later the
//! attention) of NVIDIA's cards at the speed the hardware allows, beside the Vulkan device's other kernels.

pub mod gemm;
pub mod pack;
pub mod window;

use anyhow::{Context, Result, bail, ensure};
use std::ffi::{CStr, CString, c_char, c_void};
use std::time::Duration;

type Res = i32;
type Device = i32;
type Ctx = *mut c_void;
type ModuleH = *mut c_void;
type FunctionH = *mut c_void;
type Stream = *mut c_void;
type Event = *mut c_void;
/// An address in the card's memory.
pub type Ptr = u64;

/// The driver's functions this crate calls.
struct Api {
    init: unsafe extern "system" fn(u32) -> Res,
    device_get: unsafe extern "system" fn(*mut Device, i32) -> Res,
    device_get_attribute: unsafe extern "system" fn(*mut i32, i32, Device) -> Res,
    device_get_name: unsafe extern "system" fn(*mut c_char, i32, Device) -> Res,
    primary_ctx_retain: unsafe extern "system" fn(*mut Ctx, Device) -> Res,
    ctx_set_current: unsafe extern "system" fn(Ctx) -> Res,
    ctx_synchronize: unsafe extern "system" fn() -> Res,
    module_load_data_ex: unsafe extern "system" fn(*mut ModuleH, *const c_void, u32, *mut i32, *mut *mut c_void) -> Res,
    module_unload: unsafe extern "system" fn(ModuleH) -> Res,
    module_get_function: unsafe extern "system" fn(*mut FunctionH, ModuleH, *const c_char) -> Res,
    func_set_attribute: unsafe extern "system" fn(FunctionH, i32, i32) -> Res,
    func_get_attribute: unsafe extern "system" fn(*mut i32, i32, FunctionH) -> Res,
    #[allow(clippy::type_complexity)]
    launch_kernel: unsafe extern "system" fn(FunctionH, u32, u32, u32, u32, u32, u32, u32, Stream, *mut *mut c_void, *mut *mut c_void) -> Res,
    mem_alloc: unsafe extern "system" fn(*mut Ptr, usize) -> Res,
    mem_free: unsafe extern "system" fn(Ptr) -> Res,
    memcpy_htod: unsafe extern "system" fn(Ptr, *const c_void, usize) -> Res,
    memcpy_dtoh: unsafe extern "system" fn(*mut c_void, Ptr, usize) -> Res,
    event_create: unsafe extern "system" fn(*mut Event, u32) -> Res,
    event_record: unsafe extern "system" fn(Event, Stream) -> Res,
    event_synchronize: unsafe extern "system" fn(Event) -> Res,
    event_elapsed_time: unsafe extern "system" fn(*mut f32, Event, Event) -> Res,
    event_destroy: unsafe extern "system" fn(Event) -> Res,
    get_error_name: unsafe extern "system" fn(Res, *mut *const c_char) -> Res,
}

/// The card, through the driver's CUDA interface: its primary context, current on the thread that opened it.
pub struct Cuda {
    api: Api,
    _lib: libloading::Library,
    /// The card's name.
    pub name: String,
    /// Its compute capability: 75 for Turing, 80 and 86 for Ampere, 89 for Ada, 120 for Blackwell's workstation cards.
    pub sm: u32,
    /// Its multiprocessors.
    pub processors: u32,
}

/// A kernel compiled by the driver from PTX.
pub struct Kernel {
    module: ModuleH,
    function: FunctionH,
    /// Registers a thread uses, and bytes it spills to memory, as the driver compiled it.
    pub registers: i32,
    pub spilled: i32,
}

/// Memory on the card.
pub struct Buffer {
    pub ptr: Ptr,
    pub bytes: usize,
}

impl Cuda {
    /// The first NVIDIA card, through the driver's library (`nvcuda.dll`, `libcuda.so.1`).
    pub fn open() -> Result<Cuda> {
        let name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
        // SAFETY: the library is NVIDIA's driver, whose loading runs no code of ours.
        let lib = unsafe { libloading::Library::new(name) }.with_context(|| format!("NVIDIA's driver library ({name}) is not on this machine"))?;
        macro_rules! sym {
            ($name:literal) => {
                // SAFETY: each symbol is the driver's function of that name, with the signature its header gives.
                *unsafe { lib.get(concat!($name, "\0").as_bytes()) }.with_context(|| format!("the driver has no {}", $name))?
            };
        }
        let api = Api {
            init: sym!("cuInit"),
            device_get: sym!("cuDeviceGet"),
            device_get_attribute: sym!("cuDeviceGetAttribute"),
            device_get_name: sym!("cuDeviceGetName"),
            primary_ctx_retain: sym!("cuDevicePrimaryCtxRetain"),
            ctx_set_current: sym!("cuCtxSetCurrent"),
            ctx_synchronize: sym!("cuCtxSynchronize"),
            module_load_data_ex: sym!("cuModuleLoadDataEx"),
            module_unload: sym!("cuModuleUnload"),
            module_get_function: sym!("cuModuleGetFunction"),
            func_set_attribute: sym!("cuFuncSetAttribute"),
            func_get_attribute: sym!("cuFuncGetAttribute"),
            launch_kernel: sym!("cuLaunchKernel"),
            mem_alloc: sym!("cuMemAlloc_v2"),
            mem_free: sym!("cuMemFree_v2"),
            memcpy_htod: sym!("cuMemcpyHtoD_v2"),
            memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
            event_create: sym!("cuEventCreate"),
            event_record: sym!("cuEventRecord"),
            event_synchronize: sym!("cuEventSynchronize"),
            event_elapsed_time: sym!("cuEventElapsedTime"),
            event_destroy: sym!("cuEventDestroy_v2"),
            get_error_name: sym!("cuGetErrorName"),
        };
        let mut cuda = Cuda { api, _lib: lib, name: String::new(), sm: 0, processors: 0 };
        // SAFETY: the driver's calls, with out-pointers to locals.
        unsafe {
            cuda.check((cuda.api.init)(0), "cuInit")?;
            let mut device = 0;
            cuda.check((cuda.api.device_get)(&mut device, 0), "cuDeviceGet")?;
            let mut name = [0 as c_char; 256];
            cuda.check((cuda.api.device_get_name)(name.as_mut_ptr(), 256, device), "cuDeviceGetName")?;
            cuda.name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let attribute = |a: i32| -> Result<i32> {
                let mut v = 0;
                cuda.check((cuda.api.device_get_attribute)(&mut v, a, device), "cuDeviceGetAttribute")?;
                Ok(v)
            };
            // (CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, _MINOR, _MULTIPROCESSOR_COUNT.)
            let (major, minor, processors) = (attribute(75)?, attribute(76)?, attribute(16)?);
            cuda.sm = (major * 10 + minor) as u32;
            cuda.processors = processors as u32;
            let mut ctx = std::ptr::null_mut();
            cuda.check((cuda.api.primary_ctx_retain)(&mut ctx, device), "cuDevicePrimaryCtxRetain")?;
            cuda.check((cuda.api.ctx_set_current)(ctx), "cuCtxSetCurrent")?;
        }
        Ok(cuda)
    }

    fn check(&self, r: Res, what: &str) -> Result<()> {
        if r == 0 {
            return Ok(());
        }
        let mut name: *const c_char = std::ptr::null();
        // SAFETY: the driver's own name for its error, a static string.
        let text = unsafe {
            if (self.api.get_error_name)(r, &mut name) == 0 && !name.is_null() {
                CStr::from_ptr(name).to_string_lossy().into_owned()
            } else {
                format!("error {r}")
            }
        };
        bail!("{what}: {text}")
    }

    /// Compiles a PTX module and takes its kernel `entry`, letting it use `shared` bytes of shared memory a block.
    pub fn kernel(&self, ptx: &str, entry: &str, shared: u32) -> Result<Kernel> {
        let text = CString::new(ptx)?;
        let mut log = vec![0u8; 16384];
        // (CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: the compiler's complaints, if any.)
        let mut options = [5i32, 6];
        let mut values = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
        let mut module = std::ptr::null_mut();
        // SAFETY: the text is a C string; the log buffer outlives the call and its size is given.
        let r = unsafe { (self.api.module_load_data_ex)(&mut module, text.as_ptr() as *const c_void, 2, options.as_mut_ptr(), values.as_mut_ptr()) };
        if r != 0 {
            let said = String::from_utf8_lossy(&log[..log.iter().position(|&b| b == 0).unwrap_or(0)]).into_owned();
            self.check(r, "the driver's compiler").with_context(|| said)?;
        }
        let entry = CString::new(entry)?;
        let mut function = std::ptr::null_mut();
        // SAFETY: a module just loaded; out-pointers to locals.
        unsafe {
            self.check((self.api.module_get_function)(&mut function, module, entry.as_ptr()), "cuModuleGetFunction")?;
            // (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES.)
            if shared > 48 << 10 {
                self.check((self.api.func_set_attribute)(function, 8, shared as i32), "shared memory beyond 48 KB")?;
            }
            let (mut registers, mut spilled) = (0, 0);
            // (CU_FUNC_ATTRIBUTE_NUM_REGS, _LOCAL_SIZE_BYTES.)
            self.check((self.api.func_get_attribute)(&mut registers, 4, function), "cuFuncGetAttribute")?;
            self.check((self.api.func_get_attribute)(&mut spilled, 3, function), "cuFuncGetAttribute")?;
            Ok(Kernel { module, function, registers, spilled })
        }
    }

    pub fn free_kernel(&self, k: Kernel) {
        // SAFETY: the module was loaded by `kernel` and is not used after.
        unsafe { (self.api.module_unload)(k.module) };
    }

    pub fn buffer(&self, bytes: usize) -> Result<Buffer> {
        let mut ptr = 0;
        // SAFETY: an out-pointer to a local.
        self.check(unsafe { (self.api.mem_alloc)(&mut ptr, bytes.max(1)) }, "cuMemAlloc")?;
        Ok(Buffer { ptr, bytes })
    }

    pub fn free(&self, b: Buffer) {
        // SAFETY: the memory was allocated by `buffer` and is not used after.
        unsafe { (self.api.mem_free)(b.ptr) };
    }

    pub fn upload(&self, b: &Buffer, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len() <= b.bytes, "more bytes than the buffer holds");
        // SAFETY: the source slice is valid for its length, the buffer as long.
        self.check(unsafe { (self.api.memcpy_htod)(b.ptr, bytes.as_ptr() as *const c_void, bytes.len()) }, "cuMemcpyHtoD")
    }

    pub fn download(&self, b: &Buffer) -> Result<Vec<u8>> {
        let mut out = vec![0u8; b.bytes];
        // SAFETY: the destination holds the buffer's bytes.
        self.check(unsafe { (self.api.memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, b.ptr, b.bytes) }, "cuMemcpyDtoH")?;
        Ok(out)
    }

    /// Launches a kernel on the default stream: `groups` blocks of `threads`, `shared` bytes of shared memory a block,
    /// its parameters the card addresses given (each a `.param .u64`).
    pub fn launch(&self, k: &Kernel, groups: [u32; 3], threads: u32, shared: u32, params: &[Ptr]) -> Result<()> {
        let mut values: Vec<Ptr> = params.to_vec();
        let mut pointers: Vec<*mut c_void> = values.iter_mut().map(|v| v as *mut Ptr as *mut c_void).collect();
        // SAFETY: each parameter pointer points at a u64 alive for the call; the driver copies them.
        let r = unsafe {
            (self.api.launch_kernel)(
                k.function,
                groups[0],
                groups[1],
                groups[2],
                threads,
                1,
                1,
                shared,
                std::ptr::null_mut(),
                pointers.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.check(r, "cuLaunchKernel")
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: no arguments.
        self.check(unsafe { (self.api.ctx_synchronize)() }, "cuCtxSynchronize")
    }

    /// The card's own time of `work` (launches on the default stream), between two events.
    pub fn time(&self, work: impl FnOnce() -> Result<()>) -> Result<Duration> {
        let (mut start, mut end) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: events created, recorded on the default stream, waited for and destroyed here.
        unsafe {
            self.check((self.api.event_create)(&mut start, 0), "cuEventCreate")?;
            self.check((self.api.event_create)(&mut end, 0), "cuEventCreate")?;
            self.check((self.api.event_record)(start, std::ptr::null_mut()), "cuEventRecord")?;
            let done = work();
            self.check((self.api.event_record)(end, std::ptr::null_mut()), "cuEventRecord")?;
            self.check((self.api.event_synchronize)(end), "cuEventSynchronize")?;
            let mut ms = 0f32;
            self.check((self.api.event_elapsed_time)(&mut ms, start, end), "cuEventElapsedTime")?;
            (self.api.event_destroy)(start);
            (self.api.event_destroy)(end);
            done?;
            Ok(Duration::from_secs_f64(ms as f64 / 1e3))
        }
    }
}
