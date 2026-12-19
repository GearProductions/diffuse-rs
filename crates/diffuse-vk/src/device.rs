//! Opening the GPU and reading what it can do.

use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use std::ffi::{CStr, c_void};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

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
    fn from_raw(v: i32) -> Number {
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

// Two feature structures newer than the bindings (`VK_KHR_shader_bfloat16`, `VK_EXT_shader_float8`).
#[repr(C)]
struct Bf16Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    ty: vk::Bool32,
    dot: vk::Bool32,
    coop: vk::Bool32,
}
#[repr(C)]
struct F8Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    ty: vk::Bool32,
    coop: vk::Bool32,
}
#[repr(C)]
struct Coop2Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    workgroup_scope: vk::Bool32,
    flexible: vk::Bool32,
    reductions: vk::Bool32,
    conversions: vk::Bool32,
    per_element: vk::Bool32,
    tensor_addressing: vk::Bool32,
    block_loads: vk::Bool32,
}
#[repr(C)]
struct Coop2Props {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    max_threads: u32,
    max_side: u32,
    reserved_shared: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct FlexProps {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    m: u32,
    n: u32,
    k: u32,
    a: i32,
    b: i32,
    c: i32,
    result: i32,
    saturating: vk::Bool32,
    scope: i32,
    threads: u32,
}
type FlexFn = unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut FlexProps) -> vk::Result;
const COOP2_STYPE: i32 = 1000593000;
const FLEX_STYPE: i32 = 1000593001;
const COOP2_PROPS_STYPE: i32 = 1000593002;
const EXT_COOP2: &CStr = c"VK_NV_cooperative_matrix2";

/// A loader manifest naming NVIDIA's Vulkan driver by its EGL library, written to the temporary folder, if that
/// library is on this machine: what a Linux machine without a display needs (see `Gpu::open`).
fn nvidia_egl_icd() -> Option<PathBuf> {
    const DIRS: [&str; 5] = ["/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/local/nvidia/lib64"];
    let lib = DIRS.iter().map(|d| PathBuf::from(d).join("libEGL_nvidia.so.0")).find(|p| p.exists())?;
    let json = format!("{{\"file_format_version\":\"1.0.1\",\"ICD\":{{\"library_path\":{:?},\"api_version\":\"1.3.0\"}}}}\n", lib.to_str()?);
    let file = std::env::temp_dir().join("diffuse-rs-nvidia-egl-icd.json");
    // Written beside and renamed, so a second process never reads half a file.
    let part = file.with_extension(format!("{}.part", std::process::id()));
    std::fs::write(&part, json).ok()?;
    std::fs::rename(&part, &file).ok()?;
    Some(file)
}
const BF16_STYPE: i32 = 1000141000;
const F8_STYPE: i32 = 1000567000;
const EXT_BF16: &CStr = c"VK_KHR_shader_bfloat16";
const EXT_F8: &CStr = c"VK_EXT_shader_float8";

/// An open GPU: one device, one queue.
pub struct Gpu {
    pub caps: Caps,
    pub(crate) _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) pdev: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) push: ash::khr::push_descriptor::Device,
    /// CUDA kernels in the device's command buffers, where `caps.cuda`.
    pub(crate) cuda: Option<ash::nv::cuda_kernel_launch::Device>,
    /// Whether kernels' CUDA forms are taken in place of their SPIR-V: where the device runs CUDA kernels, until
    /// the driver refuses one. (A way to look, not a setting: DIFFUSE_PTX=0 keeps to the SPIR-V.)
    pub(crate) use_ptx: std::sync::atomic::AtomicBool,
    pub(crate) queue: vk::Queue,
    pub(crate) pool: vk::CommandPool,
    pub(crate) mem_props: vk::PhysicalDeviceMemoryProperties,
    /// What the driver made of the kernels it compiled, kept from a run to the next in `kernels_file`.
    pub(crate) kernels: vk::PipelineCache,
    kernels_file: Option<PathBuf>,
    /// How many bytes of it the file held when it was read: more now means kernels worth keeping.
    kernels_kept: usize,
    /// Held while commands are recorded and run: the command pool and the queue take one thread at a time.
    pub(crate) busy: Mutex<()>,
    /// Whether the driver says how much of the card's memory this process holds (`VK_EXT_memory_budget`).
    budget: bool,
    /// The most dispatches in one submission (0: a whole run), from the variable DIFFUSE_SUBMIT. A way to look,
    /// not a setting: with 1, each dispatch is timed alone and `take_slow` names the ones that stalled.
    pub(crate) per_submit: usize,
    /// Whether the kernels round to bf16 themselves (their setting `diffuse_spirv::ROUNDS`): where the driver's
    /// conversion does not give the nearest.
    pub(crate) kernels_round: bool,
    pub(crate) slow: std::sync::Mutex<Vec<(usize, std::time::Duration)>>,
    /// Bytes of the card's own memory in this device's buffers now, and the most there has been at once.
    pub(crate) held: AtomicU64,
    pub(crate) most: AtomicU64,
}

/// The folder for what is kept between runs: `DIFFUSE_CACHE`, else the user's cache folder.
fn cache_folder() -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("DIFFUSE_CACHE")
        .or_else(|| var("LOCALAPPDATA").map(|p| p.join("diffuse-rs")))
        .or_else(|| var("XDG_CACHE_HOME").map(|p| p.join("diffuse-rs")))
        .or_else(|| var("HOME").map(|p| p.join(".cache").join("diffuse-rs")))
}

impl Gpu {
    /// Opens the GPU with the most memory of its own (a discrete card before an integrated one). `DIFFUSE_GPU` picks
    /// another by its place in the driver's list.
    pub fn open() -> Result<Gpu> {
        unsafe { Gpu::open_inner() }
    }

    unsafe fn open_inner() -> Result<Gpu> {
        unsafe {
            let entry = ash::Entry::load().context(if cfg!(windows) {
                "no Vulkan on this machine (vulkan-1.dll comes with the display driver)"
            } else {
                "no Vulkan loader on this machine (libvulkan.so.1: the libvulkan1 package)"
            })?;
            let app = vk::ApplicationInfo::default().application_name(c"diffuse-rs").api_version(vk::API_VERSION_1_3);
            let mut instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
            let mut pdevs = instance.enumerate_physical_devices()?;
            let on_cpu = |instance: &ash::Instance, p: vk::PhysicalDevice| {
                instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::CPU
            };
            // On Linux without a display (a container, a rented GPU), NVIDIA's Vulkan driver as installed
            // (libGLX_nvidia) gives the loader no instance, so only Mesa's CPU device is left. The same driver
            // answers through its EGL library: point the loader at it and ask again. The loader reads the
            // variable when an instance is made; this runs as the device opens, before the engine's threads.
            if cfg!(target_os = "linux")
                && pdevs.iter().all(|&p| on_cpu(&instance, p))
                && std::env::var_os("VK_ICD_FILENAMES").is_none()
                && std::env::var_os("VK_DRIVER_FILES").is_none()
                && let Some(icd) = nvidia_egl_icd()
            {
                instance.destroy_instance(None);
                std::env::set_var("VK_DRIVER_FILES", &icd);
                std::env::set_var("VK_ICD_FILENAMES", &icd);
                instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
                pdevs = instance.enumerate_physical_devices()?;
            }
            let own_memory = |p: vk::PhysicalDevice| {
                let m = instance.get_physical_device_memory_properties(p);
                m.memory_heaps[..m.memory_heap_count as usize]
                    .iter()
                    .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .map(|h| h.size)
                    .max()
                    .unwrap_or(0)
            };
            let pdev = match std::env::var("DIFFUSE_GPU").ok().and_then(|s| s.parse::<usize>().ok()) {
                Some(i) => *pdevs.get(i).ok_or_else(|| anyhow!("DIFFUSE_GPU={i}, but the driver lists {} devices", pdevs.len()))?,
                None => *pdevs
                    .iter()
                    .max_by_key(|&&p| {
                        let discrete = instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                        (discrete, own_memory(p))
                    })
                    .ok_or_else(|| anyhow!("the driver lists no device"))?,
            };
            let props = instance.get_physical_device_properties(pdev);
            if props.device_type == vk::PhysicalDeviceType::CPU && std::env::var_os("DIFFUSE_GPU").is_none() {
                let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
                bail!(
                    "the only Vulkan device is {name}, which runs on the CPU. On Linux, NVIDIA's Vulkan driver needs its \
                     graphics libraries (libGLX_nvidia or libEGL_nvidia; in a container, NVIDIA_DRIVER_CAPABILITIES=all). \
                     DIFFUSE_GPU=0 runs on that device anyway."
                );
            }
            if vk::api_version_minor(props.api_version) < 3 && vk::api_version_major(props.api_version) == 1 {
                bail!("the device speaks Vulkan 1.{}, the engine needs 1.3: update the display driver", vk::api_version_minor(props.api_version));
            }
            let exts = instance.enumerate_device_extension_properties(pdev)?;
            let has = |name: &CStr| exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name));

            // What the device supports, of what the kernels may use.
            let mut have11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut have12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut have13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut have_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut have_bf16 =
                Bf16Features { s_type: vk::StructureType::from_raw(BF16_STYPE), p_next: std::ptr::null_mut(), ty: 0, dot: 0, coop: 0 };
            let mut have_f8 = F8Features { s_type: vk::StructureType::from_raw(F8_STYPE), p_next: std::ptr::null_mut(), ty: 0, coop: 0 };
            let mut have = vk::PhysicalDeviceFeatures2::default().push_next(&mut have11).push_next(&mut have12).push_next(&mut have13);
            if has(ash::khr::cooperative_matrix::NAME) {
                have = have.push_next(&mut have_coop);
            }
            // (The two structures the bindings do not know are linked in by hand, at the head of the chain.)
            if has(EXT_BF16) {
                have_bf16.p_next = have.p_next;
                have.p_next = (&raw mut have_bf16).cast();
            }
            if has(EXT_F8) {
                have_f8.p_next = have.p_next;
                have.p_next = (&raw mut have_f8).cast();
            }
            let mut have_coop2: Coop2Features = std::mem::zeroed();
            have_coop2.s_type = vk::StructureType::from_raw(COOP2_STYPE);
            if has(EXT_COOP2) {
                have_coop2.p_next = have.p_next;
                have.p_next = (&raw mut have_coop2).cast();
            }
            instance.get_physical_device_features2(pdev, &mut have);
            let have_core = have.features;

            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup).push_next(&mut driver);
            let mut coop2_props: Coop2Props = std::mem::zeroed();
            coop2_props.s_type = vk::StructureType::from_raw(COOP2_PROPS_STYPE);
            if has(EXT_COOP2) {
                coop2_props.p_next = props2.p_next;
                props2.p_next = (&raw mut coop2_props).cast();
            }
            instance.get_physical_device_properties2(pdev, &mut props2);

            let coop = have_coop.cooperative_matrix == vk::TRUE;
            let mut coop_kinds = Vec::new();
            if coop {
                let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
                for k in cm.get_physical_device_cooperative_matrix_properties(pdev)? {
                    coop_kinds.push(CoopKind {
                        m: k.m_size,
                        n: k.n_size,
                        k: k.k_size,
                        a: Number::from_raw(k.a_type.as_raw()),
                        b: Number::from_raw(k.b_type.as_raw()),
                        c: Number::from_raw(k.c_type.as_raw()),
                        result: Number::from_raw(k.result_type.as_raw()),
                        subgroup: k.scope == vk::ScopeKHR::SUBGROUP,
                    });
                }
            }
            let coop2 = Coop2 {
                workgroup_scope: have_coop2.workgroup_scope == vk::TRUE,
                flexible: have_coop2.flexible == vk::TRUE,
                reductions: have_coop2.reductions == vk::TRUE,
                conversions: have_coop2.conversions == vk::TRUE,
                per_element: have_coop2.per_element == vk::TRUE,
                tensor_addressing: have_coop2.tensor_addressing == vk::TRUE,
                block_loads: have_coop2.block_loads == vk::TRUE,
            };
            let mut flex_kinds = Vec::new();
            if coop && coop2.flexible {
                // (A function newer than the bindings: asked of the loader by name.)
                let f =
                    entry.get_instance_proc_addr(instance.handle(), c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV".as_ptr());
                if let Some(f) = f {
                    let f: FlexFn = std::mem::transmute(f);
                    let mut count = 0u32;
                    if f(pdev, &mut count, std::ptr::null_mut()) == vk::Result::SUCCESS && count > 0 {
                        let mut blank: FlexProps = std::mem::zeroed();
                        blank.s_type = vk::StructureType::from_raw(FLEX_STYPE);
                        let mut list = vec![blank; count as usize];
                        let r = f(pdev, &mut count, list.as_mut_ptr());
                        if r == vk::Result::SUCCESS || r == vk::Result::INCOMPLETE {
                            for k in &list[..count as usize] {
                                flex_kinds.push(FlexKind {
                                    m_step: k.m,
                                    n_step: k.n,
                                    k_step: k.k,
                                    a: Number::from_raw(k.a),
                                    b: Number::from_raw(k.b),
                                    c: Number::from_raw(k.c),
                                    result: Number::from_raw(k.result),
                                    subgroup: k.scope == vk::ScopeKHR::SUBGROUP.as_raw(),
                                    threads: k.threads,
                                });
                            }
                        }
                    }
                }
            }
            let mut caps = Caps {
                queue: String::new(),
                name: props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
                driver: driver.driver_info_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
                vram: own_memory(pdev),
                discrete: props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                subgroup: subgroup.subgroup_size,
                f16: have12.shader_float16 == vk::TRUE,
                storage16: have11.storage_buffer16_bit_access == vk::TRUE,
                storage8: have12.storage_buffer8_bit_access == vk::TRUE,
                coop,
                coop_bf16: coop && have_bf16.ty == vk::TRUE && have_bf16.coop == vk::TRUE,
                coop_f8: coop && have_f8.ty == vk::TRUE && have_f8.coop == vk::TRUE,
                coop_kinds,
                coop2,
                flex_kinds,
                coop_max_side: coop2_props.max_side,
                coop_max_threads: coop2_props.max_threads,
                coop_reserved_shared: coop2_props.reserved_shared,
                max_binding: props.limits.max_storage_buffer_range as u64,
                max_groups: props.limits.max_compute_work_group_count,
                offset_align: props.limits.min_storage_buffer_offset_alignment.max(1),
                bf16_nearest: false,
                rolled_walks: false,
                cuda: has(ash::nv::cuda_kernel_launch::NAME) && have12.buffer_device_address == vk::TRUE,
            };
            if !has(ash::khr::push_descriptor::NAME) {
                bail!("{}: the driver lacks VK_KHR_push_descriptor", caps.name);
            }

            // The device: what was found above, asked for by name.
            let families = instance.get_physical_device_queue_family_properties(pdev);
            // The first family that computes. (NVIDIA has one that computes and does not draw; work sent there
            // ran at the same speed on the same engine as Windows counts them: docs/BENCH.md, 17 December.)
            let family = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or_else(|| anyhow!("{}: no compute queue", caps.name))? as u32;
            let draws = families[family as usize].queue_flags.contains(vk::QueueFlags::GRAPHICS);
            caps.queue = format!("family {family} of {} ({})", families.len(), if draws { "it draws too" } else { "computing only" });
            let core = vk::PhysicalDeviceFeatures::default()
                .shader_int16(have_core.shader_int16 == vk::TRUE)
                .shader_int64(have_core.shader_int64 == vk::TRUE);
            let mut want11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(caps.storage16)
                .uniform_and_storage_buffer16_bit_access(have11.uniform_and_storage_buffer16_bit_access == vk::TRUE);
            let mut want12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(caps.f16)
                .shader_int8(have12.shader_int8 == vk::TRUE)
                .storage_buffer8_bit_access(caps.storage8)
                .uniform_and_storage_buffer8_bit_access(have12.uniform_and_storage_buffer8_bit_access == vk::TRUE)
                .vulkan_memory_model(have12.vulkan_memory_model == vk::TRUE)
                .timeline_semaphore(have12.timeline_semaphore == vk::TRUE)
                .host_query_reset(have12.host_query_reset == vk::TRUE)
                .buffer_device_address(caps.cuda);
            let mut want13 = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(have13.synchronization2 == vk::TRUE)
                .subgroup_size_control(have13.subgroup_size_control == vk::TRUE)
                .compute_full_subgroups(have13.compute_full_subgroups == vk::TRUE)
                .maintenance4(have13.maintenance4 == vk::TRUE);
            let mut want_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut want_bf16 =
                Bf16Features { s_type: vk::StructureType::from_raw(BF16_STYPE), p_next: std::ptr::null_mut(), ty: 1, dot: 0, coop: 1 };
            let mut want_f8 = F8Features { s_type: vk::StructureType::from_raw(F8_STYPE), p_next: std::ptr::null_mut(), ty: 1, coop: 1 };
            let mut want = vk::PhysicalDeviceFeatures2::default().features(core).push_next(&mut want11).push_next(&mut want12).push_next(&mut want13);
            let mut ext_names = vec![ash::khr::push_descriptor::NAME.as_ptr()];
            let budget = has(ash::ext::memory_budget::NAME);
            if budget {
                ext_names.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            if caps.coop {
                want = want.push_next(&mut want_coop);
                ext_names.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            }
            if caps.coop_bf16 {
                want_bf16.p_next = want.p_next;
                want.p_next = (&raw mut want_bf16).cast();
                ext_names.push(EXT_BF16.as_ptr());
            }
            if caps.coop_f8 {
                want_f8.p_next = want.p_next;
                want.p_next = (&raw mut want_f8).cast();
                ext_names.push(EXT_F8.as_ptr());
            }
            let mut want_coop2 = Coop2Features { p_next: std::ptr::null_mut(), ..have_coop2 };
            if caps.coop && has(EXT_COOP2) {
                want_coop2.p_next = want.p_next;
                want.p_next = (&raw mut want_coop2).cast();
                ext_names.push(EXT_COOP2.as_ptr());
            }
            if caps.cuda {
                ext_names.push(ash::nv::cuda_kernel_launch::NAME.as_ptr());
            }
            let priorities = [1.0f32];
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
            let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&ext_names).push_next(&mut want);
            let device = instance.create_device(pdev, &info, None).with_context(|| format!("{}: the device did not open", caps.name))?;
            let queue = device.get_device_queue(family, 0);
            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let push = ash::khr::push_descriptor::Device::new(&instance, &device);
            let cuda = caps.cuda.then(|| ash::nv::cuda_kernel_launch::Device::new(&instance, &device));
            let mem_props = instance.get_physical_device_memory_properties(pdev);
            // Compiled kernels are kept in a file by card and driver; the driver checks what it is handed, and a
            // file it does not take is as good as none.
            let kernels_file =
                cache_folder().map(|f| f.join(format!("kernels-{:04x}-{:04x}-{:08x}.bin", props.vendor_id, props.device_id, props.driver_version)));
            let kept = kernels_file.as_ref().and_then(|f| std::fs::read(f).ok()).unwrap_or_default();
            let kernels = match device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&kept), None) {
                Ok(cache) => cache,
                Err(_) => device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)?,
            };
            let kernels_kept = device.get_pipeline_cache_data(kernels).map(|d| d.len()).unwrap_or(0);
            let mut gpu = Gpu {
                caps,
                _entry: entry,
                instance,
                pdev,
                device,
                push,
                cuda,
                use_ptx: std::sync::atomic::AtomicBool::new(std::env::var("DIFFUSE_PTX").as_deref() != Ok("0")),
                queue,
                pool,
                mem_props,
                kernels,
                kernels_file,
                kernels_kept,
                busy: Mutex::new(()),
                budget,
                per_submit: std::env::var("DIFFUSE_SUBMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
                slow: Default::default(),
                held: AtomicU64::new(0),
                most: AtomicU64::new(0),
                kernels_round: false,
            };
            // How the driver rounds is measured with the kernels' own rounding off, then decides it. (A way to
            // look, not a setting: DIFFUSE_ROUND=kernel or =driver says who rounds whatever was measured.)
            gpu.caps.bf16_nearest = gpu.driver_rounds()?;
            gpu.kernels_round = match std::env::var("DIFFUSE_ROUND").as_deref() {
                Ok("kernel") => true,
                Ok("driver") => false,
                _ => !gpu.caps.bf16_nearest,
            };
            // Whether the products' walks that are not whole eights of blocks stay rolled. (A way to look, not a
            // setting: DIFFUSE_ROLLED=1 or =0 says it whatever is measured.)
            gpu.caps.rolled_walks = match std::env::var("DIFFUSE_ROLLED").as_deref() {
                Ok("1") => true,
                Ok("0") => false,
                _ => gpu.rolled_walks()?,
            };
            diffuse_spirv::gemm::set_rolled(gpu.caps.rolled_walks);
            Ok(gpu)
        }
    }
}

impl Gpu {
    /// Bytes of the card's own memory this process holds, as the driver counts them: every allocation, the
    /// driver's own for the device included. `None` where the driver does not say (`VK_EXT_memory_budget`).
    pub fn on_card(&self) -> Option<u64> {
        Some(self.heaps()?.iter().filter(|heap| heap.0).map(|heap| heap.1).sum())
    }

    /// Each of the device's memory heaps as the driver counts it: whether it is the card's own, and the bytes of
    /// it this process holds. `None` where the driver does not say (`VK_EXT_memory_budget`).
    pub fn heaps(&self) -> Option<Vec<(bool, u64)>> {
        if !self.budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut props) };
        let heaps = props.memory_properties.memory_heaps;
        let count = props.memory_properties.memory_heap_count as usize;
        Some((0..count).map(|i| (heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL), budget.heap_usage[i])).collect())
    }

    /// Bytes of the card's own memory in the buffers this device holds now, and the most it has held at once:
    /// what the engine asked for, staging areas included where the driver keeps them on the card.
    pub fn held(&self) -> (u64, u64) {
        (self.held.load(Ordering::Relaxed), self.most.load(Ordering::Relaxed))
    }

    /// Writes what the driver made of the kernels compiled so far to the cache file, if there is more than the
    /// file held: the next run compiles them in a fraction of the time. Without a cache folder, nothing is kept.
    pub fn keep_kernels(&self) -> Result<()> {
        let Some(file) = &self.kernels_file else { return Ok(()) };
        let data = unsafe { self.device.get_pipeline_cache_data(self.kernels)? };
        if data.len() <= self.kernels_kept {
            return Ok(());
        }
        let folder = file.parent().context("the kernels' file has no folder")?;
        std::fs::create_dir_all(folder)?;
        // Written beside, then renamed: a run stopped half-way leaves the old file whole.
        let beside = file.with_extension(format!("{}.new", std::process::id()));
        std::fs::write(&beside, &data)?;
        std::fs::rename(&beside, file).with_context(|| format!("keeping the compiled kernels in {}", file.display()))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline_cache(self.kernels, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
