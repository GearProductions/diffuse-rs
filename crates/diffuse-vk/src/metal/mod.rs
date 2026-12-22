//! Native Apple Silicon device. Plan loading, shifts and replanning live in plan.rs
//! and are shared with Vulkan. Metal compiles the generated source at runtime.
mod matrix;
mod scalar;

use crate::Caps;
use anyhow::{Context, Result, anyhow, ensure};
use diffuse_spirv::{Kernel, Matrix};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

type Object<T> = Retained<ProtocolObject<T>>;

pub struct Gpu {
    pub caps: Caps,
    /// Set from any thread to stop the work this device is given (`Stop`).
    pub stop: crate::Stop,
    held: Arc<AtomicU64>,
    peak: AtomicU64,
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
}

#[derive(Clone)]
pub struct Buffer {
    pub size: u64,
    // The writer can call back into the device. Exclude all other accesses to
    // this allocation until its mutable byte slice has gone out of scope.
    raw: Arc<Mutex<Allocation>>,
}
impl Buffer {
    fn lock(&self) -> Result<MutexGuard<'_, Allocation>> {
        self.raw.try_lock().map_err(|_| anyhow!("Metal buffer is busy"))
    }
    fn write(&self, f: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<()> {
        let raw = self.lock()?;
        // SAFETY: shared storage is CPU-visible, all submissions wait before
        // returning, and the exclusive borrow covers the whole callback.
        f(unsafe { std::slice::from_raw_parts_mut(raw.0.contents().cast().as_ptr(), raw.0.length()) })
    }
}
#[derive(Clone)]
pub struct Pipeline {
    state: Object<dyn MTLComputePipelineState>,
    grid: Option<[u32; 3]>,
    threads: u32,
    bindings: usize,
}
pub struct Step<'a> {
    pub pipeline: &'a Pipeline,
    pub buffers: &'a [&'a Buffer],
    pub groups: [u32; 3],
    pub offsets: &'a [u64],
    /// Whether the next dispatch may run at the same time: neither writes what the other reads or writes.
    pub beside: bool,
}

struct Shader {
    source: String,
    grid: Option<[u32; 3]>,
    threads: u32,
}

impl Gpu {
    pub fn open() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("no Metal GPU")?;
        ensure!(device.supportsFamily(MTLGPUFamily::Metal4), "requires Metal 4");
        device.setShouldMaximizeConcurrentCompilation(true);
        let queue = device.newCommandQueue().context("no Metal command queue")?;
        let caps = Caps {
            name: device.name().to_string(),
            driver: "Metal 4".into(),
            queue: "compute".into(),
            vram: device.recommendedMaxWorkingSetSize(),
            subgroup: 32,
            f16: true,
            storage16: true,
            storage8: true,
            coop: true,
            coop_bf16: true,
            bf16_nearest: true,
            max_binding: device.maxBufferLength() as u64,
            max_groups: [u32::MAX; 3],
            offset_align: 4,
            ..Default::default()
        };
        Ok(Self { device, queue, caps, stop: Default::default(), held: Arc::default(), peak: AtomicU64::default() })
    }
    pub fn on_card(&self) -> Option<u64> {
        Some(self.device.currentAllocatedSize() as u64)
    }
    /// Live and peak buffer bytes for this Gpu. Metal's device-wide count
    /// includes driver allocations that can survive a cancelled run.
    pub fn held(&self) -> (u64, u64) {
        (self.held.load(Ordering::Relaxed), self.peak.load(Ordering::Relaxed))
    }
    pub fn heaps(&self) -> Option<Vec<(bool, u64)>> {
        None
    }
    pub fn room(&self) -> Option<u64> {
        // Metal reports our allocations, not the memory used by other apps.
        Some(self.device.recommendedMaxWorkingSetSize().saturating_sub(self.device.currentAllocatedSize() as u64))
    }
    pub fn take_slow(&self) -> Vec<(usize, Duration)> {
        Vec::new()
    }
    /// The machine's memory is the card's: a buffer as any other (`Gpu::load_streamed` loads the plan whole here).
    pub fn host_buffer(&self, size: u64) -> Result<Buffer> {
        self.buffer(size)
    }
    pub fn slot_buffer(&self, size: u64) -> Result<Buffer> {
        self.buffer(size)
    }
    pub fn buffer(&self, size: u64) -> Result<Buffer> {
        ensure!(size > 0 && size <= self.caps.max_binding, "invalid Metal allocation of {size} bytes");
        let raw = self.device.newBufferWithLength_options(size as usize, MTLResourceOptions::StorageModeShared).context("Metal allocation failed")?;
        let held = self.held.fetch_add(size, Ordering::Relaxed) + size;
        self.peak.fetch_max(held, Ordering::Relaxed);
        Ok(Buffer { raw: Arc::new(Mutex::new(Allocation(raw, self.held.clone()))), size })
    }
    pub fn upload(&self, to: &Buffer, offset: u64, bytes: &[u8]) -> Result<()> {
        self.stop.check()?;
        ensure!(offset <= to.size && bytes.len() as u64 <= to.size - offset, "upload out of bounds");
        to.write(|slice| {
            slice[offset as usize..][..bytes.len()].copy_from_slice(bytes);
            Ok(())
        })
    }
    pub fn download(&self, from: &Buffer, offset: u64, len: u64) -> Result<Vec<u8>> {
        let raw = from.lock()?;
        let size = raw.0.length() as u64;
        ensure!(offset <= size && len <= size - offset, "download out of bounds");
        // SAFETY: as for Buffer::write, a synchronous read within the allocation.
        Ok(unsafe { std::slice::from_raw_parts(raw.0.contents().cast::<u8>().as_ptr().add(offset as usize), len as usize) }.to_vec())
    }
    pub fn clear(&self, from: &[(&Buffer, u64)]) -> Result<()> {
        for &(b, at) in from {
            b.write(|slice| {
                slice.get_mut(at as usize..).context("clear out of bounds")?.fill(0);
                Ok(())
            })?;
        }
        Ok(())
    }
    pub fn fill_through(&self, to: &[&Buffer], stage: u64, mut write: impl FnMut(&mut [(usize, &mut [u8])]) -> Result<()>) -> Result<()> {
        let mut i = 0;
        while i < to.len() {
            self.stop.check()?;
            let first = i;
            let mut size = 0;
            let mut guards = Vec::new();
            while i < to.len() && (i == first || size + to[i].size <= stage) {
                guards.push(to[i].lock()?);
                size += to[i].size;
                i += 1;
            }
            // SAFETY: each distinct buffer is exclusively borrowed for this batch.
            let mut batch: Vec<_> = guards
                .iter_mut()
                .enumerate()
                .map(|(j, b)| (first + j, unsafe { std::slice::from_raw_parts_mut(b.0.contents().cast().as_ptr(), b.0.length()) }))
                .collect();
            write(&mut batch)?;
        }
        Ok(())
    }
    pub fn refill(
        &self,
        to: &Buffer,
        count: usize,
        mut write: impl FnMut(usize, &mut [u8]) -> Result<()>,
        mut after: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        for i in 0..count {
            self.stop.check()?;
            to.write(|bytes| write(i, bytes))?;
            after(i)?;
        }
        Ok(())
    }
    pub fn free(&self, _b: Buffer) {}
    pub fn free_pipeline(&self, _p: Pipeline) {}
    pub fn keep_kernels(&self) -> Result<()> {
        Ok(())
    }

    pub fn pipeline(&self, k: &Kernel) -> Result<Pipeline> {
        self.stop.check()?;
        let shader = match k.matrix.as_deref() {
            Some(Matrix::Product(g)) => matrix::product(*g, false)?,
            Some(Matrix::Affine4(g)) => matrix::product(*g, true)?,
            Some(Matrix::Attention(a)) => matrix::attention(*a)?,
            Some(Matrix::Window(w)) => matrix::window(w.window)?,
            Some(Matrix::Nearby(a)) => matrix::nearby(*a)?,
            Some(Matrix::SparseScores(a)) => matrix::sparse_scores(*a)?,
            Some(Matrix::SparseAttention(a)) => matrix::sparse_attention(*a)?,
            None => scalar::translate(k)?,
        };
        autoreleasepool(|_| {
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
            let lib = self.device.newLibraryWithSource_options_error(&NSString::from_str(&shader.source), Some(&opts)).map_err(|e| anyhow!("{e}"))?;
            let fun = lib.newFunctionWithName(&NSString::from_str("compute")).context("missing Metal function")?;
            let state = self.device.newComputePipelineStateWithFunction_error(&fun).map_err(|e| anyhow!("{e}"))?;
            ensure!(
                state.threadExecutionWidth() == 32 && state.maxTotalThreadsPerThreadgroup() >= shader.threads as usize,
                "unsupported Metal threadgroup"
            );
            Ok(Pipeline { state, grid: shader.grid, threads: shader.threads, bindings: k.buffers as usize })
        })
    }
    pub fn pipelines(&self, kernels: &[Kernel]) -> Result<Vec<Pipeline>> {
        // Each shader is independent. A small pool overlaps driver work,
        // especially for the audio decoder's many distinct kernels. Preserve
        // the plan's indices even when expensive kernels finish last.
        let mut results: Vec<_> = (0..kernels.len()).map(|_| None).collect();
        let jobs = Mutex::new(kernels.iter().zip(&mut results).enumerate());
        let workers = std::thread::available_parallelism().map_or(1, usize::from).min(6).min(kernels.len());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let job = jobs.lock().expect("pipeline queue").next();
                        let Some((i, (k, slot))) = job else { break };
                        *slot = Some(self.pipeline(k).with_context(|| format!("Metal kernel {i}")));
                    }
                });
            }
        });
        results.into_iter().map(|p| p.expect("compiled kernel")).collect()
    }

    pub fn run(&self, steps: &[Step], times: u32) -> Result<Duration> {
        let mut total = Duration::ZERO;
        for _ in 0..times {
            for chunk in steps.chunks(64) {
                self.stop.check()?;
                total += autoreleasepool(|_| -> Result<Duration> {
                    let mut locked = std::collections::HashMap::new();
                    for b in chunk.iter().flat_map(|s| s.buffers) {
                        if let std::collections::hash_map::Entry::Vacant(slot) = locked.entry(Arc::as_ptr(&b.raw)) {
                            slot.insert(b.lock()?);
                        }
                    }
                    let cmd = self.queue.commandBuffer().context("Metal command buffer")?;
                    // A chain of beside flags marks independent dispatches. A
                    // command buffer boundary already waits for the previous one.
                    let concurrent = chunk.windows(2).any(|pair| pair[0].beside);
                    let enc =
                        if concurrent { cmd.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent) } else { cmd.computeCommandEncoder() }
                            .context("Metal encoder")?;
                    for (i, step) in chunk.iter().enumerate() {
                        if concurrent && i > 0 && !chunk[i - 1].beside {
                            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                        }
                        let p = step.pipeline;
                        ensure!(
                            step.buffers.len() == p.bindings && (step.offsets.is_empty() || step.offsets.len() == p.bindings),
                            "wrong Metal binding count"
                        );
                        enc.setComputePipelineState(&p.state);
                        for (i, b) in step.buffers.iter().enumerate() {
                            let at = step.offsets.get(i).copied().unwrap_or(0);
                            ensure!(at < b.size && at % 4 == 0, "bad Metal buffer offset {at} of {}", b.size);
                            let raw = &locked[&Arc::as_ptr(&b.raw)];
                            // SAFETY: buffers remain alive until completion, the
                            // generated kernels and plan use the same binding order.
                            unsafe { enc.setBuffer_offset_atIndex(Some(&raw.0), at as usize, i) };
                        }
                        let [x, y, z] = p.grid.unwrap_or(step.groups);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: x as usize, height: y as usize, depth: z as usize },
                            MTLSize { width: p.threads as usize, height: 1, depth: 1 },
                        );
                    }
                    enc.endEncoding();
                    cmd.commit();
                    cmd.waitUntilCompleted();
                    if let Some(err) = cmd.error() {
                        return Err(anyhow!("Metal command failed: {err}"));
                    }
                    Ok(Duration::from_secs_f64(cmd.GPUEndTime() - cmd.GPUStartTime()))
                })?;
            }
        }
        Ok(total)
    }
}
type Recorded = (Pipeline, Vec<Buffer>, [u32; 3], Vec<u64>, bool);
pub struct Repeated<'a> {
    gpu: &'a Gpu,
    calls: Vec<Recorded>,
    input: Buffer,
    output: Buffer,
    bytes: Vec<u8>,
}
impl Gpu {
    pub fn repeated<'a>(&'a self, steps: &[Step<'_>], input: &Buffer, output: &Buffer) -> Result<Repeated<'a>> {
        let calls = steps
            .iter()
            .map(|s| (s.pipeline.clone(), s.buffers.iter().copied().cloned().collect(), s.groups, s.offsets.to_vec(), s.beside))
            .collect();
        Ok(Repeated { gpu: self, calls, input: input.clone(), output: output.clone(), bytes: Vec::new() })
    }
}
impl Repeated<'_> {
    pub fn run(&mut self, input: &[u8]) -> Result<&[u8]> {
        let buffers: Vec<Vec<_>> = self.calls.iter().map(|call| call.1.iter().collect()).collect();
        let steps: Vec<_> = self
            .calls
            .iter()
            .zip(&buffers)
            .map(|((pipeline, _, groups, offsets, beside), buffers)| Step { pipeline, buffers, groups: *groups, offsets, beside: *beside })
            .collect();
        self.gpu.upload(&self.input, 0, input)?;
        self.gpu.run(&steps, 1)?;
        self.bytes = self.gpu.download(&self.output, 0, self.output.size)?;
        Ok(&self.bytes)
    }
}

// SAFETY: Metal resources may be retained and released on any thread. Access
// to their contents, including during GPU execution, is serialized by raw.
struct Allocation(Object<dyn MTLBuffer>, Arc<AtomicU64>);
unsafe impl Send for Allocation {}
impl Drop for Allocation {
    fn drop(&mut self) {
        self.1.fetch_sub(self.0.length() as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_bf16(gpu: &Gpu, seed: &mut u32, n: u32) -> Result<(Vec<half::bf16>, Buffer)> {
        let x: Vec<_> = (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                half::bf16::from_f32(*seed as f32 / 2147483648. - 1.)
            })
            .collect();
        let b = gpu.buffer(2 * u64::from(n))?;
        gpu.upload(&b, 0, bytemuck::cast_slice(&x))?;
        Ok((x, b))
    }

    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn buffer_lifetime() -> Result<()> {
        let gpu = Gpu::open()?;
        let a = gpu.buffer(123)?;
        let alias = a.clone();
        let b = gpu.buffer(512)?;
        drop(a);
        assert_eq!(gpu.held(), (635, 635));
        drop(alias);
        assert_eq!(gpu.held(), (512, 635));
        drop(b);
        assert_eq!(gpu.held(), (0, 635));
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn attention() -> Result<()> {
        use diffuse_spirv::attention::Attention;
        use half::bf16;
        let gpu = Gpu::open()?;
        let (tokens, dim) = (128, 128);
        let base = Attention {
            heads: 1,
            tokens,
            dim,
            elem: Elem::Bf16,
            scale: 0.08838835,
            stride: dim,
            q_at: 0,
            k_at: 0,
            v_at: 0,
            out_stride: dim,
            out_offset: 0,
            threads: 128,
            rows: 128,
            keys: 128,
            narrow: 32,
            bounded: false,
            shift: 0.,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: true,
            parts: 1,
            walk: 1,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        };
        for att in [
            base,
            Attention { causal: true, ..base },
            Attention { tokens: 129, causal: true, limit: false, ..base },
            Attention { tokens: 145, kv_tokens: 117, heads: 4, kv_group: 2, stride: 512, kv_stride: 256, out_stride: 512, ..base },
            Attention { tokens: 143, parts: 4, reload: true, scale: 0.04419417, stride: 512, out_stride: 512, limit: false, ..base },
        ] {
            let count = att.tokens * att.stride;
            let kv = (att.keys_count() + att.slack()) * if att.kv_stride == 0 { att.stride } else { att.kv_stride };
            let mut seed = 17u32;
            let mut values = |n| random_bf16(&gpu, &mut seed, n);
            let ((q, qb), (k, kb), (v, vb)) = (values(count)?, values(kv)?, values(kv)?);
            let out = gpu.buffer(2 * (count + 32 * att.out_stride) as u64)?;
            gpu.upload(&out, 0, &vec![0xff; out.size as usize])?;
            let valid = gpu.buffer(4)?;
            gpu.upload(&valid, 0, &101u32.to_le_bytes())?;
            let buffers = [&qb, &kb, &vb, &out, &valid];
            let p = gpu.pipeline(&att.kernel())?;
            gpu.run(&[Step { pipeline: &p, buffers: &buffers[..4 + usize::from(att.limit)], groups: att.groups(), offsets: &[], beside: false }], 1)?;
            let bytes = gpu.download(&out, 0, out.size)?;
            assert!(bytes[2 * count as usize..].iter().all(|b| *b == 0xff));
            let d = (dim * att.parts) as usize;
            let mut max = 0f32;
            for row in 0..att.tokens {
                let end = if att.limit { 101 } else { att.keys_count() };
                let end = if att.causal { end.min(row + 1) } else { end };
                for h in 0..att.heads {
                    let at = (row * att.heads + h) as usize * d;
                    let key = |s: u32| ((s * att.heads + h) / att.kv_group) as usize * d;
                    let weights: Vec<_> =
                        (0..end).map(|s| ((0..d).map(|j| q[at + j].to_f32() * k[key(s) + j].to_f32()).sum::<f32>() * att.scale).exp()).collect();
                    let sum = weights.iter().sum::<f32>();
                    for j in 0..d {
                        let expected = (0..end).map(|s| weights[s as usize] * v[key(s) + j].to_f32()).sum::<f32>() / sum;
                        let i = 2 * (at + j);
                        let actual = bf16::from_le_bytes([bytes[i], bytes[i + 1]]).to_f32();
                        assert!(actual.is_finite());
                        max = max.max((expected - actual).abs());
                    }
                }
            }
            eprintln!("{} tokens, causal {}, max {max}", att.tokens, att.causal);
            assert!(max < 0.005, "{att:?}");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn nearby() -> Result<()> {
        use diffuse_spirv::nearby::Nearby;
        use half::bf16;
        let gpu = Gpu::open()?;
        let a = Nearby {
            heads: 2,
            dim: 128,
            down: 37,
            across: 51,
            window: 31,
            cells: 2,
            elem: Elem::Bf16,
            scale: 0.08838835,
            shift: 3.,
            stride: 768,
            q_at: 0,
            k_at: 256,
            v_at: 512,
            out_stride: 256,
            threads: 256,
            narrow: 32,
        };
        let (qkv, x) = random_bf16(&gpu, &mut 17, a.tokens() * a.stride)?;
        let out = gpu.buffer(2 * u64::from(a.tokens() * a.out_stride))?;
        let p = gpu.pipeline(&a.kernel())?;
        gpu.run(&[Step { pipeline: &p, buffers: &[&x, &x, &x, &out], groups: a.groups(), offsets: &[], beside: false }], 1)?;
        let bytes = gpu.download(&out, 0, out.size)?;
        let order = a.order();
        // Compare both heads, including corners, cell boundaries and interior windows.
        let mut max = 0f32;
        for (row, pixel) in order.iter().enumerate() {
            let Some((y, x)) = *pixel else { continue };
            if ![0, 7, 8, 17, a.down - 1].contains(&y) || ![0, 15, 16, 25, a.across - 1].contains(&x) {
                continue;
            }
            let top = y.saturating_sub(a.window / 2).min(a.down - a.window);
            let left = x.saturating_sub(a.window / 2).min(a.across - a.window);
            for h in 0..a.heads {
                let read = |r: usize, at: u32, j: u32| qkv[r * a.stride as usize + (h * a.dim + at + j) as usize].to_f32();
                let mut sum = 0.;
                let mut weighted = vec![0.; a.dim as usize];
                for (s, key) in order.iter().enumerate() {
                    let Some((ky, kx)) = *key else { continue };
                    if !(top..top + a.window).contains(&ky) || !(left..left + a.window).contains(&kx) {
                        continue;
                    }
                    let score = (0..a.dim).map(|j| read(row, a.q_at, j) * read(s, a.k_at, j)).sum::<f32>();
                    let w = (score * a.scale).exp();
                    sum += w;
                    for j in 0..a.dim {
                        weighted[j as usize] += w * read(s, a.v_at, j);
                    }
                }
                for (j, w) in weighted.into_iter().enumerate() {
                    let i = 2 * (row * a.out_stride as usize + (h * a.dim) as usize + j);
                    let actual = bf16::from_le_bytes([bytes[i], bytes[i + 1]]).to_f32();
                    assert!(actual.is_finite());
                    max = max.max((actual - w / sum).abs());
                }
            }
        }
        eprintln!("window attention max {max}");
        assert!(max < 0.005);
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn attention_timing() -> Result<()> {
        let gpu = Gpu::open()?;
        let (tokens, dim, heads) = (1536, 128, 24);
        let att = diffuse_spirv::attention::Attention {
            heads,
            tokens,
            dim,
            elem: Elem::Bf16,
            scale: 0.08838835,
            stride: dim * heads * 3,
            q_at: 0,
            k_at: dim * heads,
            v_at: dim * heads * 2,
            out_stride: dim * heads,
            out_offset: 0,
            threads: 128,
            rows: 128,
            keys: 128,
            narrow: 32,
            bounded: false,
            shift: 0.,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: false,
            parts: 1,
            walk: 1,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        };
        let count = (tokens * dim * heads) as u64;
        let x = gpu.buffer(6 * count)?;
        let out = gpu.buffer(2 * count)?;
        let p = gpu.pipeline(&att.kernel())?;
        let steps = [Step { pipeline: &p, buffers: &[&x, &x, &x, &out], groups: att.groups(), offsets: &[], beside: false }];
        let ones = half::bf16::ONE.to_le_bytes();
        gpu.upload(&x, 0, &ones.repeat(3 * count as usize))?;
        let start = std::time::Instant::now();
        while start.elapsed().as_secs_f32() < 1.5 {
            gpu.run(&steps, 1)?;
        }
        let mut times = (0..9).map(|_| gpu.run(&steps, 1)).collect::<Result<Vec<_>>>()?;
        times.sort();
        assert!(gpu.download(&out, 0, out.size)?.as_chunks::<2>().0.iter().all(|v| *v == ones));
        eprintln!("attention {:.2} ms", times[4].as_secs_f64() * 1000.);
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn projection() -> Result<()> {
        let gpu = Gpu::open()?;
        let (m, n, k) = (4608, 9216, 3072);
        let g = Gemm::new(m, n, k, Elem::Bf16, Tiling::workgroup(128, 128, 128, 32));
        let p = gpu.pipeline(&g.kernel())?;
        let a = gpu.buffer((2 * m * k) as u64)?;
        let b = gpu.buffer((2 * n * k) as u64)?;
        let c = gpu.buffer((2 * m * n) as u64)?;
        for buf in [&a, &b] {
            gpu.upload(buf, 0, &half::bf16::ONE.to_le_bytes().repeat(buf.size as usize / 2))?;
        }
        let steps = [Step { pipeline: &p, buffers: &[&a, &b, &c], groups: g.groups(), offsets: &[], beside: false }];
        let start = std::time::Instant::now();
        while start.elapsed().as_secs_f32() < 1.5 {
            gpu.run(&steps, 1)?;
        }
        let mut times = (0..9).map(|_| gpu.run(&steps, 1)).collect::<Result<Vec<_>>>()?;
        times.sort();
        let expected = half::bf16::from_f32(k as f32).to_le_bytes();
        assert!(gpu.download(&c, 0, c.size)?.as_chunks::<2>().0.iter().all(|v| *v == expected));
        let sec = times[4].as_secs_f64();
        eprintln!("projection {:.2} ms {:.2} TFLOPS", sec * 1000., 2. * m as f64 * n as f64 * k as f64 / sec / 1e12);
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn gemma_projection() -> Result<()> {
        use half::bf16;
        let gpu = Gpu::open()?;
        let (m, n, k) = (128, 128, 188160);
        let g = Gemm { scales: true, bias: true, ..Gemm::new(m, n, k, Elem::Bf16, Tiling::workgroup(128, 128, 128, 64)) };
        let p = gpu.pipeline(&g.kernel())?;
        let a = gpu.buffer((2 * m * k) as u64)?;
        let b = gpu.buffer((2 * n * k) as u64)?;
        let c = gpu.buffer((2 * m * n) as u64)?;
        let scales = gpu.buffer((4 * n) as u64)?;
        let bias = gpu.buffer((2 * n) as u64)?;
        // Nonzeros on either side of the 16-bit index boundary.
        for (buf, rows) in [(&a, m), (&b, n)] {
            gpu.clear(&[(buf, 0)])?;
            for i in 0..rows {
                for at in [0, 65535, 65536, k - 1] {
                    gpu.upload(buf, 2 * (i * k + at) as u64, &bf16::from_f32(i as f32).to_le_bytes())?;
                }
            }
        }
        gpu.upload(&scales, 0, &0.5f32.to_le_bytes().repeat(n as usize))?;
        gpu.upload(&bias, 0, &bf16::ONE.to_le_bytes().repeat(n as usize))?;
        gpu.run(&[Step { pipeline: &p, buffers: &[&a, &b, &c, &bias, &scales], groups: g.groups(), offsets: &[], beside: false }], 1)?;
        for (i, x) in gpu.download(&c, 0, c.size)?.as_chunks::<2>().0.iter().enumerate() {
            let (r, c) = (i / n as usize, i % n as usize);
            assert_eq!(bf16::from_le_bytes(*x), bf16::from_f32((2 * r * c + 1) as f32), "row {r}, column {c}");
        }
        Ok(())
    }
    use diffuse_spirv::{
        Elem,
        gemm::{Gemm, Tiling},
    };
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn independent_dispatches_then_a_shared_read() -> Result<()> {
        let gpu = Gpu::open()?;
        let add = diffuse_spirv::rows::Add { tokens: 128, width: 512, elem: Elem::Bf16 };
        let pipeline = &gpu.pipeline(&add.kernel())?;
        let groups = add.groups();
        let size = u64::from(add.tokens * add.width) * 2;
        let (a, b, c, d, e) = (gpu.buffer(size)?, gpu.buffer(size)?, gpu.buffer(size)?, gpu.buffer(size)?, gpu.buffer(size)?);
        let steps = [
            Step { pipeline, groups, buffers: &[&a, &a, &b], offsets: &[], beside: false },
            Step { pipeline, groups, buffers: &[&a, &b, &c], offsets: &[], beside: true },
            Step { pipeline, groups, buffers: &[&b, &b, &d], offsets: &[], beside: false },
            Step { pipeline, groups, buffers: &[&c, &d, &e], offsets: &[], beside: false },
        ];
        let mut repeated = gpu.repeated(&steps, &a, &e)?;
        let filled = |value| half::bf16::from_f32(value).to_le_bytes().repeat(size as usize / 2);
        for x in [1., -2., 3., 0.] {
            assert_eq!(repeated.run(&filled(x))?, filled(7. * x));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn diffusion_window() -> Result<()> {
        use diffuse_spirv::window::{DIM, Group, Window, WindowAttention};
        use half::bf16;
        // The 2 x 2 queries see up to 12 columns together. A 12-wide
        // product compiled on the M5 but gave the wrong softmax.
        let w = Window {
            groups: 1,
            entries: 2,
            rows: 13,
            cols: 17,
            heads: 1,
            kh: 11,
            kw: 11,
            shifted: true,
            q_stride: DIM,
            q_at: 0,
            kv_stride: 2 * DIM,
            k_at: 0,
            v_at: DIM,
            out_stride: DIM,
            out_at: 0,
            shifts: false,
            warps: 16,
            stages: 1,
        };
        let a = WindowAttention { window: w, brick: 2 };
        let gpu = Gpu::open()?;
        let n = w.rows * w.cols;
        let (q, qb) = random_bf16(&gpu, &mut 19, n * DIM)?;
        let (kv, kvb) = random_bf16(&gpu, &mut 73, (n + 16) * 2 * DIM)?;
        let table = Group { queries: vec![(0, 0)], keys: vec![(0, 1)] }.numbers(w.entries);
        let tb = gpu.buffer(table.len() as u64 * 4)?;
        gpu.upload(&tb, 0, bytemuck::cast_slice(&table))?;
        let out = gpu.buffer(qb.size)?;
        let p = gpu.pipeline(&a.kernel())?;
        gpu.run(&[Step { pipeline: &p, groups: a.groups(), buffers: &[&qb, &kvb, &tb, &out], offsets: &[], beside: false }], 1)?;
        let bytes = gpu.download(&out, 0, out.size)?;
        for (x, y) in [(0u32, 0u32), (7, 6), (16, 12)] {
            let at = ((y * w.cols + x) * DIM) as usize;
            let (left, top) = (x.saturating_sub(5).min(w.cols - 11), y.saturating_sub(5).min(w.rows - 11));
            let mut sum = 0.;
            let mut result = [0.; DIM as usize];
            for v in top..top + 11 {
                for u in left..left + 11 {
                    let k = ((v * w.cols + u) * 2 * DIM) as usize;
                    let weight = (0..DIM as usize).map(|d| q[at + d].to_f32() * kv[k + d].to_f32()).sum::<f32>().exp2();
                    sum += weight;
                    for (d, r) in result.iter_mut().enumerate() {
                        *r += weight * kv[k + DIM as usize + d].to_f32();
                    }
                }
            }
            for (d, r) in result.iter().enumerate() {
                let i = 2 * (at + d);
                let actual = bf16::from_le_bytes([bytes[i], bytes[i + 1]]).to_f32();
                assert!((actual - r / sum).abs() < 0.01, "({x},{y}) channel {d}");
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn addition() -> Result<()> {
        let gpu = Gpu::open()?;
        let add = diffuse_spirv::rows::Add { tokens: 4, width: 128, elem: Elem::Bf16 };
        let p = gpu.pipeline(&add.kernel())?;
        let a = gpu.buffer(1024)?;
        let b = gpu.buffer(1024)?;
        gpu.upload(&a, 0, &half::bf16::ONE.to_le_bytes().repeat(512))?;
        gpu.run(&[Step { pipeline: &p, buffers: &[&a, &a, &b], groups: add.groups(), offsets: &[], beside: false }], 1)?;
        assert_eq!(gpu.download(&b, 0, b.size)?, half::bf16::from_f32(2.).to_le_bytes().repeat(512));
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn saturated_gelu() -> Result<()> {
        // Gemma 4 produces large gates. Fast tanh may overflow on their cubes.
        let gpu = Gpu::open()?;
        let (m, n, k) = (128, 128, 128);
        let g = Gemm { pair: n, tanh: true, ..Gemm::new(m, n, k, Elem::Bf16, Tiling::workgroup(128, 128, 128, 32)) };
        let p = gpu.pipeline(&g.kernel())?;
        let a = gpu.buffer((2 * m * k) as u64)?;
        let b = gpu.buffer((4 * n * k) as u64)?;
        let c = gpu.buffer((2 * m * n) as u64)?;
        let repeated = |x: f32| half::bf16::from_f32(x).to_le_bytes().repeat((n * k) as usize);
        gpu.upload(&a, 0, &repeated(1.))?;
        for gate in [-1., 1.] {
            gpu.upload(&b, 0, &[repeated(gate), repeated(1.)].concat())?;
            gpu.run(&[Step { pipeline: &p, buffers: &[&a, &b, &c], groups: g.groups(), offsets: &[], beside: false }], 1)?;
            let expected = gate.max(0.) * (k * k) as f32;
            for x in gpu.download(&c, 0, c.size)?.as_chunks::<2>().0 {
                assert_eq!(half::bf16::from_le_bytes(*x).to_f32(), expected);
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn product() -> Result<()> {
        let gpu = Gpu::open()?;
        // The last threadgroup has just one active SIMD row.
        let (m, n, k) = (160, 256, 256);
        let g = Gemm::new(m, n, k, Elem::Bf16, Tiling::workgroup(128, 128, 128, 32));
        let p = gpu.pipeline(&g.kernel())?;
        let a = gpu.buffer((2 * m * k) as u64)?;
        let b = gpu.buffer((2 * n * k) as u64)?;
        let c = gpu.buffer((2 * m * n) as u64)?;
        let to = |x: usize| half::bf16::from_f32(x as f32).to_le_bytes();
        gpu.upload(&a, 0, &(0..m * k).flat_map(|i| to((i / k) as usize)).collect::<Vec<_>>())?;
        gpu.upload(&b, 0, &(0..n * k).flat_map(|i| to((i / k) as usize)).collect::<Vec<_>>())?;
        gpu.run(&[Step { pipeline: &p, buffers: &[&a, &b, &c], groups: g.groups(), offsets: &[], beside: false }], 1)?;
        for (i, x) in gpu.download(&c, 0, c.size)?.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(*x, to(i / n as usize * (i % n as usize) * k as usize), "element {i}");
        }
        Ok(())
    }
}
