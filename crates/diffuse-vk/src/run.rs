//! Buffers, pipelines, and runs of recorded steps.

use crate::Gpu;
use anyhow::{Context, Result, anyhow, bail, ensure};
use ash::vk;
use diffuse_spirv::Kernel;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// A buffer in the card's own memory.
pub struct Buffer {
    pub(crate) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    /// Bytes of the card's own memory it takes: none when it lies in the machine's.
    card: u64,
    /// Its first byte's address on the card, for CUDA kernels (0 where they do not run).
    pub(crate) address: u64,
}

/// A kernel compiled by the driver.
pub struct Pipeline {
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    buffers: u32,
    /// In place of the pipeline: the kernel's CUDA form, compiled from its PTX, its blocks, threads and shared
    /// memory.
    pub(crate) cuda: Option<(crate::CudaKernel, [u32; 3], u32, u32)>,
}

/// A stretch of a streamed run (`Gpu::run_streamed`): some of its steps, and the copies onto the card they need
/// first, into slot 0 or 1 (each copy a whole buffer in the machine's memory into a buffer of the slot).
pub struct Segment<'a> {
    pub steps: std::ops::Range<usize>,
    pub copies: Option<(usize, Vec<(&'a Buffer, &'a Buffer)>)>,
}

/// One dispatch of a run: a kernel, the buffers it binds in order, and its workgroups.
pub struct Step<'a> {
    pub pipeline: &'a Pipeline,
    pub buffers: &'a [&'a Buffer],
    pub groups: [u32; 3],
    /// Where in each buffer its binding starts, in bytes: a kernel given some rows of a buffer sees them as its
    /// first. Empty for the start of every buffer; else one for each buffer, multiples of `Caps::offset_align`.
    pub offsets: &'a [u64],
    /// Whether the next dispatch may run at the same time: neither writes what the other reads or writes.
    pub beside: bool,
}

impl Gpu {
    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(flags))
            .ok_or_else(|| anyhow!("no memory of the kind asked (flags {:#x})", flags.as_raw()))
    }

    /// The same, of the machine's memory (a heap not the card's own) where the driver offers it there.
    fn host_memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        let machine = |i: u32| {
            let heap = self.mem_props.memory_types[i as usize].heap_index as usize;
            !self.mem_props.memory_heaps[heap].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        };
        (0..self.mem_props.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(flags) && machine(i))
            .map_or_else(|| self.memory_type(bits, flags), Ok)
    }

    unsafe fn raw_buffer(&self, size: u64, usage: vk::BufferUsageFlags, flags: vk::MemoryPropertyFlags) -> Result<Buffer> {
        unsafe { self.raw_buffer_of(size, usage, flags, false, false) }
    }

    /// A buffer; `machine`: in the machine's memory; `shared`: used by the copy engines' queue too (`Gpu::copier`).
    unsafe fn raw_buffer_of(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: vk::MemoryPropertyFlags,
        machine: bool,
        shared: bool,
    ) -> Result<Buffer> {
        unsafe {
            // A buffer kernels read is given an address too where CUDA kernels may read it (`Gpu::address`).
            let addressed = self.caps.cuda && usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER);
            let usage = if addressed { usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS } else { usage };
            let families = match self.copier {
                Some((_, copying, _)) if shared => vec![self.family, copying],
                _ => Vec::new(),
            };
            let mut info = vk::BufferCreateInfo::default().size(size.max(4)).usage(usage);
            if !families.is_empty() {
                info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families);
            }
            let buffer = self.device.create_buffer(&info, None)?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let kind = if machine { self.host_memory_type(req.memory_type_bits, flags)? } else { self.memory_type(req.memory_type_bits, flags)? };
            let mut addresses = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind);
            if addressed {
                alloc = alloc.push_next(&mut addresses);
            }
            let memory = self.device.allocate_memory(&alloc, None).with_context(|| format!("{} MB of GPU memory", size >> 20))?;
            self.device.bind_buffer_memory(buffer, memory, 0)?;
            // Counted when the memory is the card's own (a staging area is, on a driver that maps the card's).
            let heap = self.mem_props.memory_heaps[self.mem_props.memory_types[kind as usize].heap_index as usize];
            let card = if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) { req.size } else { 0 };
            let now = self.held.fetch_add(card, Ordering::Relaxed) + card;
            self.most.fetch_max(now, Ordering::Relaxed);
            let address = if addressed { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) } else { 0 };
            Ok(Buffer { buffer, memory, size, card, address })
        }
    }

    /// A buffer of `size` bytes in the card's memory, for kernels to read and write.
    pub fn buffer(&self, size: u64) -> Result<Buffer> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        unsafe { self.raw_buffer(size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL) }
    }

    /// A buffer of `size` bytes in the machine's memory, which the card reads and writes across its bus: kernels
    /// may fill it (as the plan's weights are filled), and `run_streamed` copies it onto the card.
    pub fn host_buffer(&self, size: u64) -> Result<Buffer> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        unsafe { self.raw_buffer_of(size, usage, flags, true, true) }
    }

    /// A buffer on the card that the copy engines' queue writes too: a slot of `run_streamed`.
    pub fn slot_buffer(&self, size: u64) -> Result<Buffer> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        unsafe { self.raw_buffer_of(size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false, true) }
    }

    /// Whether `run_streamed` copies on the copy engines while the kernels run (else between them).
    pub fn copies_beside(&self) -> bool {
        self.copier.is_some()
    }

    /// Runs steps in stretches, copying before each stretch that asks it the buffers it names from the machine's
    /// memory into a slot, and waits. With a copy engines' queue the copies run beside the kernels: a slot's copy
    /// starts as soon as the stretch that last read that slot is done, so a stretch's weights arrive while the
    /// stretches before it compute (timeline semaphores order them). Without one, each copy runs before its stretch.
    pub fn run_streamed(&self, steps: &[Step], segments: &[Segment]) -> Result<Duration> {
        self.stop.check()?;
        self.check(steps)?;
        let all: Vec<&Step> = steps.iter().collect();
        let region = |from: &Buffer, to: &Buffer| [vk::BufferCopy::default().size(from.size.min(to.size))];
        let Some((copy_queue, _, copy_pool)) = self.copier else {
            return unsafe {
                self.submit(|cmd| {
                    for segment in segments {
                        if let Some((_, copies)) = &segment.copies {
                            // (What read the slot is done, the copy is done, before the stretch reads it.)
                            self.after_before(cmd);
                            for (from, to) in copies {
                                self.device.cmd_copy_buffer(cmd, from.buffer, to.buffer, &region(from, to));
                            }
                            self.after_before(cmd);
                        }
                        self.record(cmd, &all[segment.steps.clone()]);
                    }
                })
            };
        };
        let _one_at_a_time = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let timeline = |_: ()| {
                let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
                self.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None)
            };
            let (copied, done) = (timeline(())?, timeline(())?);
            let mut made: Vec<(vk::CommandPool, vk::CommandBuffer)> = Vec::new();
            let started = Instant::now();
            let ran = (|| -> Result<u64> {
                let command = |pool: vk::CommandPool, made: &mut Vec<(vk::CommandPool, vk::CommandBuffer)>| -> Result<vk::CommandBuffer> {
                    let info =
                        vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
                    let cmd = self.device.allocate_command_buffers(&info)?[0];
                    made.push((pool, cmd));
                    self.device
                        .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                    Ok(cmd)
                };
                let submit =
                    |queue: vk::Queue, cmd: vk::CommandBuffer, wait: Option<(vk::Semaphore, u64)>, signal: (vk::Semaphore, u64)| -> Result<()> {
                        let (waits, wait_values) = match wait {
                            Some((s, v)) => (vec![s], vec![v]),
                            None => (Vec::new(), Vec::new()),
                        };
                        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
                        let (signals, signal_values) = ([signal.0], [signal.1]);
                        let mut values =
                            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
                        let cmds = [cmd];
                        let info = vk::SubmitInfo::default()
                            .command_buffers(&cmds)
                            .wait_semaphores(&waits)
                            .wait_dst_stage_mask(&stages)
                            .signal_semaphores(&signals)
                            .push_next(&mut values);
                        self.device.queue_submit(queue, &[info], vk::Fence::null())?;
                        Ok(())
                    };
                // The copies in order, each with the stretch that last read its slot before it (its slot's previous
                // copy's stretch): it is sent once that stretch is.
                let copying: Vec<usize> = (0..segments.len()).filter(|&i| segments[i].copies.is_some()).collect();
                let slot = |i: usize| segments[i].copies.as_ref().map_or(0, |c| c.0);
                let mut free_after = [0u64; 2]; // the `done` value after which each slot may be written
                let mut last_reader: [Option<usize>; 2] = [None, None];
                let mut sent_up_to = 0usize; // stretches sent
                let mut copy_value = vec![0u64; segments.len()];
                let (mut next_copy, mut copies_sent, mut done_value) = (0usize, 0u64, 0u64);
                for (i, segment) in segments.iter().enumerate() {
                    // Every copy whose slot's last reader is sent goes now, ahead of the stretches that need it.
                    while next_copy < copying.len() {
                        let c = copying[next_copy];
                        let s = slot(c);
                        if last_reader[s].is_some_and(|r| r >= sent_up_to) {
                            break;
                        }
                        let cmd = command(copy_pool, &mut made)?;
                        for (from, to) in &segments[c].copies.as_ref().expect("a copying stretch").1 {
                            self.device.cmd_copy_buffer(cmd, from.buffer, to.buffer, &region(from, to));
                        }
                        self.device.end_command_buffer(cmd)?;
                        copies_sent += 1;
                        submit(copy_queue, cmd, (free_after[s] > 0).then_some((done, free_after[s])), (copied, copies_sent))?;
                        copy_value[c] = copies_sent;
                        last_reader[s] = Some(c);
                        next_copy += 1;
                    }
                    let cmd = command(self.pool, &mut made)?;
                    self.after_before(cmd);
                    self.record(cmd, &all[segment.steps.clone()]);
                    if i + 1 == segments.len() {
                        let to_host =
                            [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::ALL_COMMANDS,
                            vk::PipelineStageFlags::HOST,
                            vk::DependencyFlags::empty(),
                            &to_host,
                            &[],
                            &[],
                        );
                    }
                    self.device.end_command_buffer(cmd)?;
                    done_value += 1;
                    let wait = segment.copies.as_ref().map(|_| (copied, copy_value[i]));
                    submit(self.queue, cmd, wait, (done, done_value))?;
                    if let Some((s, _)) = &segment.copies {
                        free_after[*s] = done_value;
                    }
                    sent_up_to = i + 1;
                }
                Ok(done_value)
            })();
            // Waited for whatever was sent, even after a failure, before the command buffers go.
            let last = *ran.as_ref().unwrap_or(&0);
            let waited = if last > 0 {
                let (semaphores, values) = ([done], [last]);
                self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values), u64::MAX)
            } else {
                Ok(())
            };
            let took = started.elapsed();
            if ran.is_err() || waited.is_err() {
                let _ = self.device.device_wait_idle();
            }
            for (pool, cmd) in made {
                self.device.free_command_buffers(pool, &[cmd]);
            }
            self.device.destroy_semaphore(copied, None);
            self.device.destroy_semaphore(done, None);
            ran?;
            waited.context("the GPU did not finish the run (a kernel the driver rejected resets the device)")?;
            Ok(took)
        }
    }

    /// Frees a buffer.
    pub fn free(&self, b: Buffer) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
        self.held.fetch_sub(b.card, Ordering::Relaxed);
    }

    /// Runs commands on the queue and waits for them.
    pub(crate) unsafe fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<Duration> {
        let _one_at_a_time = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let cmd = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            // What the submissions before this one wrote (a copy into a buffer, a kernel's results), made visible to
            // what this one reads and writes. Waiting for a submission's fence lets the CPU go on; it does not make
            // the card's later reads see its writes. Without it a kernel could read a buffer as it was before the
            // copy that refilled it (found on LTX-2.5: a product added in place to its stream gave another result
            // nearly every run, its start read as the run before had left it).
            self.after_before(cmd);
            record(cmd);
            // And its writes made visible to the CPU, which reads a copy's staging memory once the fence is done.
            let to_host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &to_host,
                &[],
                &[],
            );
            self.device.end_command_buffer(cmd)?;
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmds = [cmd];
            let start = Instant::now();
            self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
            let waited = self.device.wait_for_fences(&[fence], true, u64::MAX);
            let took = start.elapsed();
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.pool, &cmds);
            waited.context("the GPU did not finish the run (a kernel the driver rejected resets the device)")?;
            Ok(took)
        }
    }

    /// Records, first in a command buffer, a barrier after every submission before it: what they wrote is visible
    /// to what this one reads and writes.
    unsafe fn after_before(&self, cmd: vk::CommandBuffer) {
        let everything = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &everything,
                &[],
                &[],
            );
        }
    }

    /// Sets the bytes of each buffer from a place (a multiple of 4) to its end to 0, in one submission: a buffer's
    /// memory comes holding whatever was there.
    pub fn clear(&self, from: &[(&Buffer, u64)]) -> Result<()> {
        if from.is_empty() {
            return Ok(());
        }
        unsafe {
            self.submit(|cmd| {
                for (b, at) in from {
                    self.device.cmd_fill_buffer(cmd, b.buffer, *at, vk::WHOLE_SIZE, 0);
                }
            })?;
        }
        Ok(())
    }

    /// Writes bytes into a buffer, from `offset`.
    pub fn upload(&self, to: &Buffer, offset: u64, bytes: &[u8]) -> Result<()> {
        self.stop.check()?;
        if offset + bytes.len() as u64 > to.size {
            bail!("{} bytes at {offset} do not fit a buffer of {}", bytes.len(), to.size);
        }
        unsafe {
            let stage = self.raw_buffer(
                bytes.len() as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let at = self.device.map_memory(stage.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast::<u8>(), bytes.len());
            self.device.unmap_memory(stage.memory);
            let region = [vk::BufferCopy::default().dst_offset(offset).size(bytes.len() as u64)];
            self.submit(|cmd| self.device.cmd_copy_buffer(cmd, stage.buffer, to.buffer, &region))?;
            self.free(stage);
        }
        Ok(())
    }

    /// Fills buffers whole through one staging area, a batch of them at a time: `write` is handed each batch as
    /// (the buffer's place in `to`, its bytes to fill) and fills them however it likes, on several threads or
    /// straight from a file; the card then copies the batch. `stage` is the staging area's size, raised to the
    /// largest buffer's.
    pub fn fill_through(&self, to: &[&Buffer], stage: u64, mut write: impl FnMut(&mut [(usize, &mut [u8])]) -> Result<()>) -> Result<()> {
        let Some(largest) = to.iter().map(|b| b.size).max() else { return Ok(()) };
        let size = stage.max(largest);
        unsafe {
            let staging = self.raw_buffer(
                size,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let filled = (|| -> Result<()> {
                let at = self.device.map_memory(staging.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?.cast::<u8>();
                let mut next = 0;
                while next < to.len() {
                    // As many buffers as fit, each starting at a multiple of 4096 bytes: a file read past the
                    // system's cache wants its destination so.
                    let (mut batch, mut regions, mut used) = (Vec::new(), Vec::new(), 0u64);
                    while next < to.len() && used + to[next].size <= size {
                        batch.push((next, std::slice::from_raw_parts_mut(at.add(used as usize), to[next].size as usize)));
                        regions.push((next, vk::BufferCopy::default().src_offset(used).size(to[next].size)));
                        used = (used + to[next].size).next_multiple_of(4096);
                        next += 1;
                    }
                    self.stop.check()?;
                    write(&mut batch)?;
                    drop(batch);
                    self.submit(|cmd| {
                        for (i, region) in &regions {
                            self.device.cmd_copy_buffer(cmd, staging.buffer, to[*i].buffer, std::slice::from_ref(region));
                        }
                    })?;
                }
                Ok(())
            })();
            self.free(staging);
            filled
        }
    }

    /// Fills one buffer `count` times through one staging area, mapped once: `write(i, bytes)` fills the staging
    /// area the i-th time, the card copies it into `to`, then `after(i)` runs (a kernel that reads `to` before it is
    /// filled again). A staging area made for each fill costs more than the copy (80 fills of 170 MB: 3.8 s).
    pub fn refill(
        &self,
        to: &Buffer,
        count: usize,
        mut write: impl FnMut(usize, &mut [u8]) -> Result<()>,
        mut after: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        unsafe {
            let staging = self.raw_buffer(
                to.size,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let filled = (|| -> Result<()> {
                let at = self.device.map_memory(staging.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?.cast::<u8>();
                let bytes = std::slice::from_raw_parts_mut(at, to.size as usize);
                let region = [vk::BufferCopy::default().size(to.size)];
                for i in 0..count {
                    self.stop.check()?;
                    write(i, bytes)?;
                    self.submit(|cmd| self.device.cmd_copy_buffer(cmd, staging.buffer, to.buffer, &region))?;
                    after(i)?;
                }
                Ok(())
            })();
            self.free(staging);
            filled
        }
    }

    /// Reads `len` bytes of a buffer, from `offset`.
    pub fn download(&self, from: &Buffer, offset: u64, len: u64) -> Result<Vec<u8>> {
        if offset + len > from.size {
            bail!("{len} bytes at {offset} are past a buffer of {}", from.size);
        }
        unsafe {
            // Memory the CPU's cache holds, where the driver offers it: the plain kind is written-combined (or the
            // card's own, mapped), which the CPU reads a few times slower (a 1024 x 1024 picture's 33 MB: 170 ms
            // on a Quadro RTX 6000's driver).
            let (visible, cached) =
                (vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::HOST_CACHED);
            let stage = self
                .raw_buffer(len, vk::BufferUsageFlags::TRANSFER_DST, visible | cached)
                .or_else(|_| self.raw_buffer(len, vk::BufferUsageFlags::TRANSFER_DST, visible))?;
            let region = [vk::BufferCopy::default().src_offset(offset).size(len)];
            self.submit(|cmd| self.device.cmd_copy_buffer(cmd, from.buffer, stage.buffer, &region))?;
            let at = self.device.map_memory(stage.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            let mut out = vec![0u8; len as usize];
            std::ptr::copy_nonoverlapping(at.cast::<u8>(), out.as_mut_ptr(), len as usize);
            self.device.unmap_memory(stage.memory);
            self.free(stage);
            Ok(out)
        }
    }

    /// Hands a kernel to the driver. A kernel that needs what the device lacks is refused here, by name.
    pub fn pipeline(&self, kernel: &Kernel) -> Result<Pipeline> {
        let c = &self.caps;
        if kernel.needs.coop && !c.coop {
            bail!("{}: this kernel uses the matrix units, which the device does not offer", c.name);
        }
        if kernel.needs.bf16 && !c.coop_bf16 {
            bail!("{}: this kernel multiplies bf16 on the matrix units, which the driver does not offer", c.name);
        }
        if kernel.needs.f8 && !c.coop_f8 {
            bail!("{}: this kernel multiplies 8-bit floats on the matrix units, which the driver does not offer", c.name);
        }
        if kernel.needs.coop2 && !(c.coop2.workgroup_scope && c.coop2.flexible) {
            bail!("{}: this kernel holds its matrices by workgroup, which the driver does not offer", c.name);
        }
        if kernel.needs.subgroup && kernel.needs.threads != c.subgroup {
            bail!("{}: this kernel sums over a subgroup of {} threads, and the device's are of {}", c.name, kernel.needs.threads, c.subgroup);
        }
        // The kernel's CUDA form where the device runs it and the driver takes it; else the SPIR-V.
        if let Some(ptx) = kernel.ptx.as_ref().filter(|_| self.caps.cuda && self.use_ptx.load(Ordering::Relaxed)) {
            match self.cuda_kernel(&ptx.text, &ptx.entry) {
                Ok(k) => {
                    return Ok(Pipeline {
                        module: vk::ShaderModule::null(),
                        set_layout: vk::DescriptorSetLayout::null(),
                        layout: vk::PipelineLayout::null(),
                        pipeline: vk::Pipeline::null(),
                        buffers: kernel.buffers,
                        cuda: Some((k, ptx.groups, ptx.threads, ptx.shared)),
                    });
                }
                // (A card older than the PTX's: none of it will be taken.)
                Err(_) if !kernel.words.is_empty() => self.use_ptx.store(false, Ordering::Relaxed),
                Err(e) => bail!(
                    "{}: this kernel is written for newer NVIDIA cards (8-bit integers from Ampere on, 8-bit floats from Ada on), and the driver refused it: {e}",
                    c.name
                ),
            }
        }
        if kernel.words.is_empty() {
            bail!(
                "{}: this kernel runs only on NVIDIA's cards (8-bit integers from Ampere on, 8-bit floats from Ada on), in a driver that runs CUDA kernels in Vulkan",
                c.name
            );
        }
        unsafe {
            let module = self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&kernel.words), None)?;
            let bindings: Vec<_> = (0..kernel.buffers)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&bindings),
                None,
            )?;
            let sets = [set_layout];
            let layout = self.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None)?;
            let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            // A kernel that writes bf16 is told whether to round itself or to leave it to the driver's conversion.
            let rounds = [vk::Bool32::from(self.kernels_round)];
            let entry = [vk::SpecializationMapEntry { constant_id: diffuse_spirv::ROUNDS, offset: 0, size: 4 }];
            let setting = vk::SpecializationInfo::default().map_entries(&entry).data(bytemuck::cast_slice(&rounds));
            if kernel.needs.rounds {
                stage = stage.specialization_info(&setting);
            }
            if kernel.needs.subgroup {
                // The workgroup is then one whole subgroup, never two halves.
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
            let pipeline = self.device.create_compute_pipelines(self.kernels, &info, None).map_err(|(_, e)| {
                // `DIFFUSE_REFUSED=<folder>` keeps a refused kernel there, for a validator or a driver's bug report.
                let kept = std::env::var_os("DIFFUSE_REFUSED").and_then(|folder| {
                    let path = std::path::Path::new(&folder)
                        .join(format!("refused-{:08x}.spv", kernel.words.iter().fold(0u32, |h, w| h.rotate_left(5) ^ w)));
                    std::fs::write(&path, bytemuck::cast_slice::<u32, u8>(&kernel.words)).ok().map(|_| path)
                });
                match kept {
                    Some(path) => anyhow!("the driver refused the kernel: {e} (kept in {})", path.display()),
                    None => anyhow!("the driver refused the kernel: {e}"),
                }
            })?[0];
            Ok(Pipeline { module, set_layout, layout, pipeline, buffers: kernel.buffers, cuda: None })
        }
    }

    /// Hands several kernels to the driver at once, each on a thread of its own: the driver takes seconds over a
    /// kernel of matrix products, and compiles as many at a time as it is given.
    pub fn pipelines(&self, kernels: &[Kernel]) -> Result<Vec<Pipeline>> {
        let made: Vec<Result<Pipeline>> = std::thread::scope(|threads| {
            let started: Vec<_> = kernels.iter().map(|k| threads.spawn(move || self.pipeline(k))).collect();
            started.into_iter().map(|t| t.join().unwrap_or_else(|_| Err(anyhow!("compiling a kernel panicked")))).collect()
        });
        if made.iter().all(|p| p.is_ok()) {
            return Ok(made.into_iter().flatten().collect());
        }
        // One refused: the others are freed, and the first refusal is the answer.
        let mut refusal = None;
        for p in made {
            match p {
                Ok(p) => self.free_pipeline(p),
                Err(e) => refusal = refusal.or(Some(e)),
            }
        }
        Err(refusal.expect("one was refused"))
    }

    pub fn free_pipeline(&self, p: Pipeline) {
        if let Some((k, ..)) = p.cuda {
            self.free_cuda_kernel(k);
            return;
        }
        unsafe {
            self.device.destroy_pipeline(p.pipeline, None);
            self.device.destroy_pipeline_layout(p.layout, None);
            self.device.destroy_descriptor_set_layout(p.set_layout, None);
            self.device.destroy_shader_module(p.module, None);
        }
    }

    /// Runs the steps in order, `times` over, as one submission, and waits. The time is the whole submission's, by
    /// the clock of this machine.
    pub fn run(&self, steps: &[Step], times: u32) -> Result<Duration> {
        self.stop.check()?;
        self.check(steps)?;
        self.run_checked(steps, times)
    }

    /// Each step given as many buffers as its kernel reads, each binding starting where the device allows.
    fn check(&self, steps: &[Step]) -> Result<()> {
        for s in steps {
            if s.buffers.len() as u32 != s.pipeline.buffers {
                bail!("a kernel of {} buffers was given {}", s.pipeline.buffers, s.buffers.len());
            }
            if !s.offsets.is_empty() && s.offsets.len() != s.buffers.len() {
                bail!("{} buffers were given {} places to start", s.buffers.len(), s.offsets.len());
            }
            for (at, b) in s.offsets.iter().zip(s.buffers) {
                if !at.is_multiple_of(self.caps.offset_align) || *at >= b.size.max(1) {
                    bail!("a binding cannot start at byte {at} of a buffer of {} (bindings start every {} bytes)", b.size, self.caps.offset_align);
                }
            }
        }
        Ok(())
    }

    /// Runs steps `times` over (see `check`).
    fn run_checked(&self, steps: &[Step], times: u32) -> Result<Duration> {
        // The whole run is one submission, unless DIFFUSE_SUBMIT=n cuts it into submissions of n dispatches to
        // time them apart (cutting changes neither the usual speed nor the stalls: docs/BENCH.md, 17 December).
        let all: Vec<&Step> = (0..times).flat_map(|_| steps.iter()).collect();
        let most = if self.per_submit == 0 { all.len().max(1) } else { self.per_submit };
        let mut took = Duration::ZERO;
        for (part, some) in all.chunks(most).enumerate() {
            let one = self.run_part(some)?;
            // (Cut, a submission that took 30 ms or more is kept, by where in the run it starts.)
            if self.per_submit != 0 && one >= Duration::from_millis(30) {
                self.slow.lock().unwrap_or_else(|e| e.into_inner()).push((part * most, one));
            }
            took += one;
        }
        Ok(took)
    }

    /// With runs cut by DIFFUSE_SUBMIT, the submissions that took 30 ms or more since this was last asked: the
    /// dispatch each started at, counted from its run's first, and its time.
    pub fn take_slow(&self) -> Vec<(usize, Duration)> {
        std::mem::take(&mut *self.slow.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Some dispatches as one submission.
    fn run_part(&self, steps: &[&Step]) -> Result<Duration> {
        unsafe { self.submit(|cmd| self.record(cmd, steps)) }
    }

    /// Records dispatches into a command buffer, each followed by a barrier: what a step wrote, the next may read. Not
    /// between two that may run at the same time (`Step::beside`), if both are of one kind (a barrier is of the kinds on its
    /// two sides).
    pub(crate) unsafe fn record(&self, cmd: vk::CommandBuffer, steps: &[&Step]) {
        unsafe {
            for (i, s) in steps.iter().enumerate() {
                let beside = s.beside && steps.get(i + 1).is_some_and(|next| next.pipeline.cuda.is_some() == s.pipeline.cuda.is_some());
                if let Some((kernel, groups, threads, shared)) = &s.pipeline.cuda {
                    let params: Vec<u64> =
                        s.buffers.iter().enumerate().map(|(b, buffer)| buffer.address + s.offsets.get(b).copied().unwrap_or(0)).collect();
                    self.record_cuda(
                        cmd,
                        &crate::CudaLaunch { kernel, groups: *groups, threads: [*threads, 1, 1], shared: *shared, params: &params },
                    );
                    if !beside {
                        self.cuda_barrier(cmd);
                    }
                    continue;
                }
                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, s.pipeline.pipeline);
                let infos: Vec<_> = s
                    .buffers
                    .iter()
                    .enumerate()
                    .map(|(i, b)| {
                        let at = s.offsets.get(i).copied().unwrap_or(0);
                        [vk::DescriptorBufferInfo::default().buffer(b.buffer).offset(at).range(vk::WHOLE_SIZE)]
                    })
                    .collect();
                let writes: Vec<_> = infos
                    .iter()
                    .enumerate()
                    .map(|(i, info)| {
                        vk::WriteDescriptorSet::default().dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(info)
                    })
                    .collect();
                self.push.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, s.pipeline.layout, 0, &writes);
                self.device.cmd_dispatch(cmd, s.groups[0], s.groups[1], s.groups[2]);
                if beside {
                    continue;
                }
                // (Before a CUDA kernel, the barrier of one.)
                if steps.get(i + 1).is_some_and(|next| next.pipeline.cuda.is_some()) {
                    self.cuda_barrier(cmd);
                    continue;
                }
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            }
        }
    }

    /// Dispatches recorded once and run many times, each run given a few bytes and handing a buffer back (a
    /// language model's step: the token in, the scores out). The bytes in and out pass through memory the CPU
    /// keeps mapped, copied in the same submission as the dispatches: a run is one submission and one wait,
    /// nothing allocated.
    pub fn repeated(&self, steps: &[Step], input: &Buffer, output: &Buffer) -> Result<Repeated<'_>> {
        self.check(steps)?;
        unsafe {
            let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let into = self.raw_buffer(input.size, vk::BufferUsageFlags::TRANSFER_SRC, visible)?;
            let from = match self
                .raw_buffer(output.size, vk::BufferUsageFlags::TRANSFER_DST, visible | vk::MemoryPropertyFlags::HOST_CACHED)
                .or_else(|_| self.raw_buffer(output.size, vk::BufferUsageFlags::TRANSFER_DST, visible))
            {
                Ok(b) => b,
                Err(e) => {
                    self.free(into);
                    return Err(e);
                }
            };
            let mut repeated = Repeated {
                gpu: self,
                cmd: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                into_at: std::ptr::null_mut(),
                from_at: std::ptr::null(),
                sizes: (into.size, from.size),
                mapped: Vec::new(),
                into: Some(into),
                from: Some(from),
            };
            for (b, at) in [(&repeated.into, 0), (&repeated.from, 1)] {
                let b = b.as_ref().expect("made above");
                let p = self.device.map_memory(b.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?.cast::<u8>();
                repeated.mapped.push(b.memory);
                if at == 0 {
                    repeated.into_at = p;
                } else {
                    repeated.from_at = p;
                }
            }
            let (into_buffer, from_buffer) = (repeated.into.as_ref().expect("made").buffer, repeated.from.as_ref().expect("made").buffer);
            let _one_at_a_time = self.busy.lock().unwrap_or_else(|e| e.into_inner());
            repeated.fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmd = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
            repeated.cmd = cmd;
            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            self.after_before(cmd);
            let copy = |size| [vk::BufferCopy::default().size(size)];
            self.device.cmd_copy_buffer(cmd, into_buffer, input.buffer, &copy(input.size));
            let barrier = |src, dst| [vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst)];
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier(vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE),
                &[],
                &[],
            );
            let all: Vec<&Step> = steps.iter().collect();
            self.record(cmd, &all);
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &barrier(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::TRANSFER_READ),
                &[],
                &[],
            );
            self.device.cmd_copy_buffer(cmd, output.buffer, from_buffer, &copy(output.size));
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &barrier(vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ),
                &[],
                &[],
            );
            self.device.end_command_buffer(cmd)?;
            Ok(repeated)
        }
    }

    /// The device's raw handle, for what this crate does not wrap yet.
    pub fn physical(&self) -> vk::PhysicalDevice {
        self.pdev
    }
}

/// Dispatches recorded once, run as often as wanted (`Gpu::repeated`).
pub struct Repeated<'a> {
    gpu: &'a Gpu,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// The mapped memory the input is written to and the output read from, and their sizes.
    into_at: *mut u8,
    from_at: *const u8,
    sizes: (u64, u64),
    mapped: Vec<vk::DeviceMemory>,
    into: Option<Buffer>,
    from: Option<Buffer>,
}

impl Repeated<'_> {
    /// One run: `input` (the input buffer's bytes, whole) in, the output buffer's bytes back.
    pub fn run(&mut self, input: &[u8]) -> Result<&[u8]> {
        self.gpu.stop.check()?;
        ensure!(input.len() as u64 == self.sizes.0, "the run takes {} bytes, it was given {}", self.sizes.0, input.len());
        let gpu = self.gpu;
        let _one_at_a_time = gpu.busy.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            std::ptr::copy_nonoverlapping(input.as_ptr(), self.into_at, input.len());
            let cmds = [self.cmd];
            gpu.device.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.fence)?;
            let waited = gpu.device.wait_for_fences(&[self.fence], true, u64::MAX);
            gpu.device.reset_fences(&[self.fence])?;
            waited.context("the GPU did not finish the run (a kernel the driver rejected resets the device)")?;
            Ok(std::slice::from_raw_parts(self.from_at, self.sizes.1 as usize))
        }
    }
}

impl Drop for Repeated<'_> {
    fn drop(&mut self) {
        let gpu = self.gpu;
        {
            let _one_at_a_time = gpu.busy.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                if self.cmd != vk::CommandBuffer::null() {
                    gpu.device.free_command_buffers(gpu.pool, &[self.cmd]);
                }
                if self.fence != vk::Fence::null() {
                    gpu.device.destroy_fence(self.fence, None);
                }
                for memory in &self.mapped {
                    gpu.device.unmap_memory(*memory);
                }
            }
        }
        for b in [self.into.take(), self.from.take()].into_iter().flatten() {
            gpu.free(b);
        }
    }
}
