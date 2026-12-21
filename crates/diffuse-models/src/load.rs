//! A plan's weights, from a model's file to the card.

use crate::flux2::to_bf16;
use anyhow::{Context, Result, ensure};
use diffuse_spirv::plan::Kind;
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::{Dtype, ReadOptions, ReadReport, WeightFile};
use std::time::{Duration, Instant};

/// What loading a plan's weights did.
#[derive(Clone, Copy, Debug, Default)]
pub struct WeightsLoaded {
    pub bytes: u64,
    /// The whole of it, and the part spent reading the file.
    pub took: Duration,
    pub reading: Duration,
    /// True when every byte came through the system's file cache.
    pub cached: bool,
}

/// Fills every weight buffer of a plan from the file: each buffer is one tensor of its name, or several one
/// after another, or several side by side (a row of each in turn). `threads` read the file straight into memory
/// the card copies from, half a gigabyte at a time. A tensor that is missing or not the size the model expects is
/// said before anything is read. Tensors in f32 whose buffer is of halves are rounded to bf16 on the way.
pub fn weights(gpu: &Gpu, loaded: &Loaded, file: &WeightFile, threads: usize) -> Result<WeightsLoaded> {
    weights_from(gpu, loaded, std::slice::from_ref(file), threads)
}

/// The same from a model split over several files (shards): each tensor is read from the file that holds it.
pub fn weights_from(gpu: &Gpu, loaded: &Loaded, files: &[WeightFile], threads: usize) -> Result<WeightsLoaded> {
    let start = Instant::now();
    let spaces: Vec<_> = loaded.plan.buffers.iter().filter(|b| b.kind == Kind::Weight).collect();
    // For each buffer, where each of its tensors is (the file, the place in it) and how long it is.
    let mut places: Vec<Vec<(usize, u64, usize)>> = Vec::with_capacity(spaces.len());
    // (For each buffer, whether its tensors are floats and it is of halves.)
    let mut narrowed: Vec<bool> = Vec::with_capacity(spaces.len());
    for space in &spaces {
        let (mut parts, mut floats) = (Vec::new(), true);
        for name in space.tensors() {
            let found = files.iter().enumerate().find_map(|(f, file)| file.get(name).map(|tensor| (f, tensor)));
            let (f, tensor) = found.with_context(|| match files {
                [file] => format!("{}: the file has no tensor named {name}", file.path().display()),
                _ => format!("none of the model's {} files has a tensor named {name}", files.len()),
            })?;
            parts.push((f, tensor.offset, tensor.len as usize));
            floats &= tensor.dtype == Dtype::F32;
        }
        let all: usize = parts.iter().map(|(_, _, len)| len).sum();
        let narrow = floats && all as u64 == 2 * space.bytes;
        ensure!(narrow || all as u64 == space.bytes, "{} holds {all} bytes in the file, the model expects {}", space.name, space.bytes);
        narrowed.push(narrow);
        // Side by side: the pieces in the buffer's order are each part's first row, then each part's second.
        if space.rows != 0 {
            let rows = space.rows as usize;
            ensure!(parts.iter().all(|(_, _, len)| len % rows == 0), "{}: a part is not {rows} rows", space.name);
            parts = (0..rows).flat_map(|r| parts.iter().map(move |(f, offset, len)| (*f, offset + (r * (len / rows)) as u64, len / rows))).collect();
        }
        places.push(parts);
    }
    let names: Vec<&str> = spaces.iter().map(|b| b.name.as_str()).collect();
    let (mut report, mut reading) = (ReadReport::default(), Duration::ZERO);
    gpu.fill_many(loaded, &names, 512 << 20, |batch| {
        let begun = Instant::now();
        let mut jobs: Vec<Vec<(u64, &mut [u8])>> = files.iter().map(|_| Vec::new()).collect();
        let mut floats: Vec<Vec<u8>> = batch.iter().map(|(i, bytes)| if narrowed[*i] { vec![0u8; 2 * bytes.len()] } else { Vec::new() }).collect();
        for ((i, bytes), floats) in batch.iter_mut().zip(&mut floats) {
            let mut rest = if narrowed[*i] { &mut floats[..] } else { &mut **bytes };
            for (f, offset, len) in &places[*i] {
                let (part, after) = rest.split_at_mut(*len);
                jobs[*f].push((*offset, part));
                rest = after;
            }
        }
        for (file, jobs) in files.iter().zip(jobs) {
            if !jobs.is_empty() {
                report += file.read_many(jobs, &ReadOptions { threads, ..ReadOptions::default() })?;
            }
        }
        for ((_, bytes), floats) in batch.iter_mut().zip(&floats).filter(|(_, floats)| !floats.is_empty()) {
            let share = (bytes.len() / 2).div_ceil(threads.max(1)).max(1 << 16);
            std::thread::scope(|scope| {
                for (to, from) in bytes.chunks_mut(2 * share).zip(floats.chunks(4 * share)) {
                    scope.spawn(move || {
                        for (to, from) in to.as_chunks_mut::<2>().0.iter_mut().zip(from.as_chunks::<4>().0) {
                            *to = to_bf16(f32::from_le_bytes(*from)).to_le_bytes();
                        }
                    });
                }
            });
        }
        reading += begun.elapsed();
        Ok(())
    })?;
    Ok(WeightsLoaded { bytes: report.total(), took: start.elapsed(), reading, cached: report.cached == report.total() })
}

/// A model's weights at `path`: the file, or every `.safetensors` file of the folder (its shards), in order.
pub fn opened(path: &std::path::Path) -> Result<Vec<WeightFile>> {
    if !path.is_dir() {
        return Ok(vec![WeightFile::open(path)?]);
    }
    let mut shards: Vec<std::path::PathBuf> =
        std::fs::read_dir(path)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "safetensors")).collect();
    shards.sort();
    ensure!(!shards.is_empty(), "{} holds no .safetensors file", path.display());
    shards.iter().map(WeightFile::open).collect()
}

/// The time the 8-bit weights took: reading their bf16 rows (on a thread of its own, beside the rest), packing
/// them, sending them to the card.
#[derive(Clone, Copy, Debug, Default)]
pub struct Packed {
    pub reading: Duration,
    pub packing: Duration,
    pub sending: Duration,
}

/// Fills every 8-bit product of a plan (its `{name}.codes` and `{name}.scales` inputs, whose `parts` name the
/// tensors one after another) from the model's bf16 files: each tensor's rows packed with a scale for each `group`
/// numbers (`gemm::pack_int8`). A thread reads the next product's rows while this one is packed and sent. Returns
/// the bytes sent and the time each part took.
pub fn packed(gpu: &Gpu, loaded: &Loaded, files: &[WeightFile], group: u32, threads: usize) -> Result<(u64, Packed)> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return packed_by(gpu, loaded, files, threads, |rows, k| diffuse_spirv::gemm::pack_int8(rows, k, group as usize, threads));
    }
    packed_on_card(gpu, loaded, files, threads, |_, n, k| {
        let p = diffuse_spirv::gemm::Pack8 { n, k, group };
        ensure!(group > 0 && k.is_multiple_of(group), "rows of {k} numbers in groups of {group}");
        Ok((p.kernel(), p.groups(), k / group))
    })
}

/// The same with each row packed to 8 bits (`eight`: 8-bit floats or integers; floats for a buffer whose name ends
/// in `.f8.codes`, as `flux2::product` names them) and a scale, for products of 8-bit numbers: on the card, by the kernel that packs a product's input (`gemm::PackF8`, as `gemm::pack_fp8` packs on the
/// CPU, 10 times slower). Each tensor's bf16 rows are sent to a buffer of their own and packed from there into the
/// plan's (`Eight::pack`).
pub fn packed_f8(gpu: &Gpu, loaded: &Loaded, files: &[WeightFile], eight: crate::flux2::Eight, threads: usize) -> Result<(u64, Packed)> {
    packed_on_card(gpu, loaded, files, threads, |name, n, k| {
        let p = if name.ends_with(".f8") { crate::flux2::Eight::Floats } else { eight }.pack(n, k);
        Ok((p.kernel(), p.groups(), 1))
    })
}

/// Fills every 8-bit product of a plan, each tensor's bf16 rows sent to a buffer of their own and packed from there by
/// the kernel of `pack` (a product's name, the tensor's rows and their numbers: the kernel, its workgroups, how many
/// scales a row has), which binds the rows, the codes and the scales.
fn packed_on_card(
    gpu: &Gpu,
    loaded: &Loaded,
    files: &[WeightFile],
    threads: usize,
    pack: impl Fn(&str, u32, u32) -> Result<(diffuse_spirv::Kernel, [u32; 3], u32)>,
) -> Result<(u64, Packed)> {
    let quantized: Vec<(String, Vec<String>, bool)> = loaded
        .plan
        .buffers
        .iter()
        .filter(|b| b.kind == Kind::Input && b.name.ends_with(".codes"))
        .map(|b| (b.name.trim_end_matches(".codes").to_string(), b.parts.clone(), b.rows != 0))
        .collect();
    let find = |name: &str| -> Result<&diffuse_weights::TensorInfo> {
        files.iter().find_map(|f| f.get(name)).with_context(|| format!("the model has no tensor named {name}"))
    };
    // What is packed at once, a tensor or several side by side (a row of each in turn): its buffer's name, its file, the
    // tensors, its rows and their width, where its codes and scales go.
    let (mut parts_at, mut kernels, mut bytes) = (Vec::new(), Vec::new(), 0u64);
    for (name, parts, beside) in &quantized {
        let (mut code_at, mut scale_at) = (0u64, 0u64);
        for parts in parts.chunks(if *beside { parts.len() } else { 1 }) {
            let tensors = parts.iter().map(|part| find(part)).collect::<Result<Vec<_>>>()?;
            let width = |t: &diffuse_weights::TensorInfo| t.shape.last().copied().unwrap_or(0);
            let n = tensors[0].len / (2 * width(tensors[0])).max(1);
            ensure!(n > 0 && tensors.iter().all(|t| t.len == n * 2 * width(t)), "{} is not rows of bf16", parts[0]);
            let k: u64 = tensors.iter().map(|t| width(t)).sum();
            let file = files.iter().find(|f| parts.iter().all(|part| f.get(part).is_some()));
            let file = file.with_context(|| format!("{}'s tensors are in several files", parts[0]))?;
            let (kernel, groups, scales) = pack(name, n as u32, k as u32)?;
            let kernel = match kernels.iter().position(|made: &diffuse_spirv::Kernel| made.words == kernel.words && made.ptx == kernel.ptx) {
                Some(i) => i,
                None => {
                    kernels.push(kernel);
                    kernels.len() - 1
                }
            };
            parts_at.push((name.as_str(), file, tensors, n, kernel, groups, code_at, scale_at));
            let scales = n * scales as u64 * 4;
            bytes += n * k + scales;
            (code_at, scale_at) = (code_at + n * k, scale_at + scales);
        }
    }
    let Some(largest) = parts_at.iter().map(|(_, _, tensors, ..)| tensors.iter().map(|t| t.len).sum()).max() else {
        return Ok((0, Packed::default()));
    };
    let rows = gpu.buffer(largest)?;
    let pipelines = gpu.pipelines(&kernels)?;
    let mut packed = Packed::default();
    let begun = Instant::now();
    // Each tensor's rows read from the file straight into the memory the card copies from, then packed on the card.
    let done = gpu.refill(
        &rows,
        parts_at.len(),
        |i, to| {
            let (_, file, tensors, n, ..) = &parts_at[i];
            let started = Instant::now();
            // (One tensor in one piece; several, a row of each in turn.)
            let turns = if tensors.len() == 1 { 1 } else { *n };
            let (mut rest, mut jobs) = (to, Vec::with_capacity(turns as usize * tensors.len()));
            for turn in 0..turns {
                for t in tensors {
                    let (part, after) = rest.split_at_mut((t.len / turns) as usize);
                    jobs.push((t.offset + turn * (t.len / turns), part));
                    rest = after;
                }
            }
            file.read_many(jobs, &ReadOptions { threads, ..ReadOptions::default() })?;
            packed.reading += started.elapsed();
            Ok(())
        },
        |i| {
            let started = Instant::now();
            let &(name, _, _, _, kernel, groups, code_at, scale_at) = &parts_at[i];
            let (codes, scales) = (loaded.buffer(&format!("{name}.codes"))?, loaded.buffer(&format!("{name}.scales"))?);
            let step = diffuse_vk::Step {
                pipeline: &pipelines[kernel],
                buffers: &[&rows, codes, scales],
                groups,
                offsets: &[0, code_at, scale_at],
                beside: false,
            };
            gpu.run(&[step], 1)?;
            packed.packing += started.elapsed();
            Ok(())
        },
    );
    packed.sending = begun.elapsed().saturating_sub(packed.reading + packed.packing);
    for p in pipelines {
        gpu.free_pipeline(p);
    }
    gpu.free(rows);
    done.map(|_| (bytes, packed))
}

/// The same, each tensor's bf16 rows of `k` numbers packed by `pack` into codes and scales.
fn packed_by(
    gpu: &Gpu,
    loaded: &Loaded,
    files: &[WeightFile],
    threads: usize,
    pack: impl Fn(&[u8], usize) -> (Vec<u8>, Vec<f32>),
) -> Result<(u64, Packed)> {
    let quantized: Vec<(String, Vec<String>)> = loaded
        .plan
        .buffers
        .iter()
        .filter(|b| b.kind == Kind::Input && b.name.ends_with(".codes"))
        .map(|b| (b.name.trim_end_matches(".codes").to_string(), b.parts.clone()))
        .collect();
    let find = |name: &str| -> Result<(&WeightFile, &diffuse_weights::TensorInfo)> {
        files.iter().find_map(|f| f.get(name).map(|t| (f, t))).with_context(|| format!("the model has no tensor named {name}"))
    };
    let (mut reading, mut packing, mut sending, mut bytes) = (Duration::ZERO, Duration::ZERO, Duration::ZERO, 0u64);
    std::thread::scope(|scope| -> Result<()> {
        // A tensor's rows read, and where each part's rows start and end in them.
        type Rows = (Vec<u8>, Vec<(usize, usize)>);
        type Read = Result<(Vec<u8>, Vec<(usize, usize)>, Duration)>;
        let (tx, rx) = std::sync::mpsc::sync_channel::<Read>(1);
        let read = &quantized;
        scope.spawn(move || {
            for (_, parts) in read {
                let begun = Instant::now();
                let result = (|| -> Result<Rows> {
                    let tensors: Vec<_> = parts.iter().map(|p| find(p)).collect::<Result<_>>()?;
                    let mut rows = vec![0u8; tensors.iter().map(|(_, t)| t.len as usize).sum()];
                    let mut rest = &mut rows[..];
                    let mut jobs: Vec<Vec<(u64, &mut [u8])>> = files.iter().map(|_| Vec::new()).collect();
                    for (file, t) in &tensors {
                        let (part, after) = rest.split_at_mut(t.len as usize);
                        let f = files.iter().position(|x| std::ptr::eq(x, *file)).unwrap_or(0);
                        jobs[f].push((t.offset, part));
                        rest = after;
                    }
                    for (file, jobs) in files.iter().zip(jobs) {
                        if !jobs.is_empty() {
                            file.read_many(jobs, &ReadOptions { threads, ..ReadOptions::default() })?;
                        }
                    }
                    // (Each tensor's length and its rows' width.)
                    Ok((rows, tensors.iter().map(|(_, t)| (t.len as usize, t.shape.last().copied().unwrap_or(0) as usize)).collect()))
                })();
                let failed = result.is_err();
                if tx.send(result.map(|(rows, widths)| (rows, widths, begun.elapsed()))).is_err() || failed {
                    return;
                }
            }
        });
        for (name, parts) in &quantized {
            let (rows, widths, took) = rx.recv().context("the weights' reader stopped")??;
            reading += took;
            let begun = Instant::now();
            let (mut codes, mut scales) = (Vec::new(), Vec::new());
            let mut at = 0;
            for (part, (len, k)) in parts.iter().zip(widths) {
                ensure!(k > 0, "{part} has no rows");
                let (c, s) = pack(&rows[at..at + len], k);
                at += len;
                codes.extend(c);
                scales.extend(s);
            }
            let scales: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            packing += begun.elapsed();
            let begun = Instant::now();
            gpu.fill(loaded, &format!("{name}.codes"), &codes)?;
            gpu.fill(loaded, &format!("{name}.scales"), &scales)?;
            sending += begun.elapsed();
            bytes += (codes.len() + scales.len()) as u64;
        }
        Ok(())
    })?;
    Ok((bytes, Packed { reading, packing, sending }))
}

impl std::fmt::Display for WeightsLoaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (took, how) = (self.took.as_secs_f64(), if self.cached { "through" } else { "past" });
        write!(
            f,
            "{took:.2} s ({:.1} GB/s; {:.2} s of it reading the file {how} the system's cache)",
            self.bytes as f64 / took / 1e9,
            self.reading.as_secs_f64()
        )
    }
}
