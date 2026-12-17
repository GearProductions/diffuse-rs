//! What the matrix units multiply on this card, by number type and by how many tiles a subgroup holds:
//! `cargo run --release -p diffuse-vk --example gemm_bench -- [--m 4096] [--n 3072] [--k 3072] [--reps 20] [--only f16]`.
//!
//! A product of the size of a transformer layer's (tokens x width, times width x outputs), checked on a sample of
//! its results against the same sums made on the CPU in doubles. It loads the GPU fully for a few seconds: not for a
//! machine whose GPU drives a display that must stay up.

use anyhow::Result;
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{Gemm, Tiling};
use diffuse_vk::{Gpu, Number, Step};

/// A small generator of its own (xorshift), so that runs compare.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in -1 to 1.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// An 8-bit float (4 bits of exponent, 3 of mantissa) as a double.
fn e4m3(b: u8) -> f64 {
    let (s, e, m) = (if b & 0x80 != 0 { -1.0 } else { 1.0 }, ((b >> 3) & 15) as i32, (b & 7) as f64);
    if e == 0 { s * m / 8.0 * 2f64.powi(-6) } else { s * (1.0 + m / 8.0) * 2f64.powi(e - 7) }
}

/// `count` numbers of a type as bytes for the GPU, and as doubles for the check.
fn fill(elem: Elem, count: usize, rng: &mut Rng) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(count * elem.bytes() as usize);
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        match elem {
            Elem::F16 => {
                let h = half::f16::from_f32(rng.unit());
                bytes.extend_from_slice(&h.to_bits().to_le_bytes());
                values.push(h.to_f64());
            }
            Elem::Bf16 => {
                let h = half::bf16::from_f32(rng.unit());
                bytes.extend_from_slice(&h.to_bits().to_le_bytes());
                values.push(h.to_f64());
            }
            Elem::F8E4M3 => {
                // An exponent of 3 to 6 (1/16 to just under 1), any mantissa, either sign.
                let r = rng.next();
                let b = (((r >> 8) & 1) << 7) as u8 | ((3 + ((r >> 16) & 3)) << 3) as u8 | ((r >> 24) & 7) as u8;
                bytes.push(b);
                values.push(e4m3(b));
            }
            Elem::F32 => {
                let v = rng.unit();
                bytes.extend_from_slice(&v.to_le_bytes());
                values.push(v as f64);
            }
            Elem::U32 | Elem::I32 => unreachable!(),
        }
    }
    (bytes, values)
}

fn read(elem: Elem, bytes: &[u8], at: usize) -> f64 {
    match elem {
        Elem::F16 => half::f16::from_bits(u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]])).to_f64(),
        Elem::Bf16 => half::bf16::from_bits(u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]])).to_f64(),
        Elem::F32 => f32::from_le_bytes(bytes[4 * at..4 * at + 4].try_into().unwrap()) as f64,
        Elem::F8E4M3 => e4m3(bytes[at]),
        Elem::U32 | Elem::I32 => unreachable!(),
    }
}

fn elem(n: Number) -> Option<Elem> {
    Some(match n {
        Number::F16 => Elem::F16,
        Number::F32 => Elem::F32,
        Number::Bf16 => Elem::Bf16,
        Number::F8E4M3 => Elem::F8E4M3,
        _ => return None,
    })
}

fn arg(name: &str, default: u32) -> u32 {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Result<()> {
    let (m, n, k, reps) = (arg("--m", 4096), arg("--n", 3072), arg("--k", 3072), arg("--reps", 20));
    let args: Vec<String> = std::env::args().collect();
    let only = args.iter().position(|a| a == "--only").and_then(|i| args.get(i + 1)).cloned();
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    println!("{m} x {k} times {k} x {n}: {:.1} GFLOP a product, {reps} products a run", 2.0 * m as f64 * n as f64 * k as f64 / 1e9);

    // The float products of 16 x 16 x 16 the driver lists, each once.
    let mut kinds: Vec<(Elem, Elem, Elem, u32)> = Vec::new();
    for c in &gpu.caps.coop_kinds {
        if !(c.subgroup && c.m == 16 && c.n == 16 && c.c == c.result && k % c.k == 0) {
            continue;
        }
        if let (Some(a), Some(b), Some(acc)) = (elem(c.a), elem(c.b), elem(c.c))
            && !kinds.contains(&(a, b, acc, c.k))
        {
            kinds.push((a, b, acc, c.k));
        }
    }
    if kinds.is_empty() {
        println!("the driver lists no float product of 16 x 16 tiles: nothing to measure");
        return Ok(());
    }
    println!("{:<28} {:<20} {:>8} {:>7}   error against doubles (rms, worst; the results' rms)", "A * W + sums", "tiles", "ms", "TFLOPS");
    // `--workgroup` leaves the subgroup's tilings out; `--tile threads,rows,cols,depth` runs one workgroup tiling.
    let by_workgroup_only = args.iter().any(|a| a == "--workgroup");
    let sides: Vec<u32> = args
        .iter()
        .position(|a| a == "--tile")
        .and_then(|i| args.get(i + 1))
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_default();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for (ea, ew, eacc, kt) in kinds {
        let label = format!("{ea:?} * {ew:?} + {eacc:?}");
        if let Some(o) = &only
            && !label.to_lowercase().contains(&o.to_lowercase())
        {
            continue;
        }
        let (a_bytes, a_vals) = fill(ea, (m * k) as usize, &mut rng);
        let (w_bytes, w_vals) = fill(ew, (n * k) as usize, &mut rng);
        // The results are written in the type of the sums when it is a float or a half, in halves otherwise.
        // `--out bf16` writes them as a model's next layer reads them.
        let eout = if matches!(eacc, Elem::F32 | Elem::F16) { eacc } else { Elem::F16 };
        let eout = if args.iter().any(|a| a == "bf16") && args.iter().any(|a| a == "--out") && ea == Elem::Bf16 { Elem::Bf16 } else { eout };
        let (a, w, c) = (gpu.buffer(a_bytes.len() as u64)?, gpu.buffer(w_bytes.len() as u64)?, gpu.buffer((m * n * eout.bytes()) as u64)?);
        gpu.upload(&a, 0, &a_bytes)?;
        gpu.upload(&w, 0, &w_bytes)?;
        // By subgroup: so many tiles of 16 x 16. By workgroup (where the driver offers it): one tile of chosen sides.
        let mut tilings: Vec<(String, Tiling)> = Vec::new();
        if !by_workgroup_only && sides.is_empty() {
            for (tm, tn) in [(1, 1), (2, 2), (2, 4), (4, 4), (4, 8)] {
                tilings.push((format!("{tm} x {tn}"), Tiling::subgroup(tm, tn, kt)));
            }
        }
        // `--tile threads,rows,cols,depth,tm,tn`: a workgroup holding `tm` x `tn` such tiles, which share their loads.
        if let [threads, rows, cols, depth, tm, tn] = sides[..] {
            tilings.push((
                format!("{threads}: {tm} x {tn} of {rows} x {cols} x {depth}"),
                Tiling { tm, tn, ..Tiling::workgroup(threads, rows, cols, depth) },
            ));
        }
        if gpu.caps.coop2.workgroup_scope && gpu.caps.coop2.flexible {
            for threads in [64, 128, 256] {
                for (rows, cols) in [(64, 64), (128, 64), (64, 128), (128, 128), (256, 128), (128, 256), (256, 256)] {
                    for depth in [kt, 2 * kt, 4 * kt, 8 * kt] {
                        // Past these two bounds the tile no longer fits: a thread's registers hold its share of the
                        // sums (128 numbers at most, measured), the workgroup's shared memory its share of the staged
                        // loads (256 bytes). Beyond them the kernels run 5 to 30 times slower, and two lost the device.
                        let fits = rows * cols / threads <= 128 && (rows + cols) * depth * ea.bytes() / threads <= 256;
                        if k % depth == 0 && (sides == [threads, rows, cols, depth] || (sides.is_empty() && fits)) {
                            tilings.push((format!("{threads}: {rows} x {cols} x {depth}"), Tiling::workgroup(threads, rows, cols, depth)));
                        }
                    }
                }
            }
        }
        // `--panel a,b,...`: each tiling again with its outputs computed in panels of so many blocks (0: the whole
        // width); `--cached`: as `Gemm::cached` chooses.
        let cached = args.iter().any(|a| a == "--cached");
        let panels: Vec<u32> = args
            .iter()
            .position(|a| a == "--panel")
            .and_then(|i| args.get(i + 1))
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|| vec![0]);
        let tilings: Vec<(String, Tiling, u32)> = tilings
            .into_iter()
            .flat_map(|(name, t)| {
                panels.iter().map(move |&p| (if p == 0 { name.clone() } else { format!("{name}, panels of {p}") }, t, p)).collect::<Vec<_>>()
            })
            .collect();
        for (name, tiling, panel) in tilings {
            let g = Gemm { a: ea, w: ew, acc: eacc, out: eout, panel, ..Gemm::new(m, n, k, ea, tiling) };
            let g = if cached { g.cached() } else { g };
            let pipeline = match gpu.pipeline(&g.kernel()) {
                Ok(p) => p,
                Err(e) => {
                    println!("{label:<28} {name:<20} {e}");
                    continue;
                }
            };
            let steps = [Step { pipeline: &pipeline, buffers: &[&a, &w, &c], groups: g.groups(), offsets: &[] }];
            gpu.run(&steps, 1)?;
            let took = gpu.run(&steps, reps)?;
            let fresh = took.as_secs_f64() * 1e3 / reps as f64;
            // One tiling asked for is timed settled as well: the median of five runs after 1.5 s of the same work.
            let ms = if sides.is_empty() {
                fresh
            } else {
                let start = std::time::Instant::now();
                while start.elapsed().as_secs_f64() < 1.5 {
                    gpu.run(&steps, reps)?;
                }
                let mut times = Vec::new();
                for _ in 0..5 {
                    times.push(gpu.run(&steps, reps)?.as_secs_f64() * 1e3 / reps as f64);
                }
                times.sort_by(f64::total_cmp);
                times[2]
            };
            let tflops = 2.0 * m as f64 * n as f64 * k as f64 / (ms * 1e-3) / 1e12;

            // A sample of the results against the CPU's: the four corners, then places at random.
            let got = gpu.download(&c, 0, c.size)?;
            let (mut sq, mut worst, mut ref_sq) = (0.0f64, 0.0f64, 0.0f64);
            let samples = 400;
            for s in 0..samples {
                let (row, col) = match s {
                    0 => (0, 0),
                    1 => (0, n - 1),
                    2 => (m - 1, 0),
                    3 => (m - 1, n - 1),
                    _ => ((rng.next() % m as u64) as u32, (rng.next() % n as u64) as u32),
                };
                let (ar, wr) = ((row * k) as usize, (col * k) as usize);
                let want: f64 = (0..k as usize).map(|q| a_vals[ar + q] * w_vals[wr + q]).sum();
                let have = read(eout, &got, (row * n + col) as usize);
                let d = (have - want).abs();
                sq += d * d;
                ref_sq += want * want;
                worst = worst.max(d);
            }
            let (rms, ref_rms) = ((sq / samples as f64).sqrt(), (ref_sq / samples as f64).sqrt());
            use std::io::Write;
            std::io::stdout().flush().ok();
            let verdict = if rms.is_finite() && rms < 0.05 * ref_rms { "" } else { "   WRONG" };
            let settled = if sides.is_empty() { String::new() } else { format!(" (fresh {fresh:.3} ms)") };
            println!("{label:<28} {name:<34} {ms:>8.3} {tflops:>7.1}   {rms:.4}, {worst:.4}; {ref_rms:.2}{verdict}{settled}");
            gpu.free_pipeline(pipeline);
        }
        gpu.free(a);
        gpu.free(w);
        gpu.free(c);
    }
    Ok(())
}
