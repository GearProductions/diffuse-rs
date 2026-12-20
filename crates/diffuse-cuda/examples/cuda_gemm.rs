//! The PTX product (`diffuse_cuda::gemm`) on this card, timed and checked:
//! `cargo run --release -p diffuse-cuda --example cuda_gemm -- [--m 4608] [--n 9216] [--k 3072] [--reps 20]
//! [--tile 128,256,2,4,4,8] [--f8] [--half] [--i8]` (rows and outputs of a block, its warps along each, its stages,
//! blocks of rows in a group; 8-bit floats; 16-bit sums, of f16 numbers without `--f8`; 8-bit integers).
//!
//! Timed by the card's events: the median of five runs of `reps` products after 1.5 s of the same work (settled, as
//! `gemm_bench` times), then a sample of 400 results against the same sums made on the CPU in doubles. It loads the
//! GPU fully for a few seconds: not for a machine whose GPU drives a display that must stay up.

use anyhow::Result;
use diffuse_cuda::Cuda;
use diffuse_cuda::gemm::Product;

fn arg(name: &str, default: u32) -> u32 {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Result<()> {
    let (m, n, k, reps) = (arg("--m", 4608), arg("--n", 9216), arg("--k", 3072), arg("--reps", 20));
    let args: Vec<String> = std::env::args().collect();
    let int8 = args.iter().any(|a| a == "--i8");
    let (f8, half) = (int8 || args.iter().any(|a| a == "--f8"), args.iter().any(|a| a == "--half"));
    let mut p = Product { f8, half, int8, ..Product::new(m, n, k) };
    if let Some(t) = args.iter().position(|a| a == "--tile").and_then(|i| args.get(i + 1)) {
        let v: Vec<u32> = t.split(',').filter_map(|x| x.parse().ok()).collect();
        if let [bm, bn, warps_m, warps_n, stages, group] = v[..] {
            p = Product { bm, bn, warps_m, warps_n, stages, group, ..p };
        }
    }
    let cuda = Cuda::open()?;
    println!("{} (sm_{}, {} multiprocessors)", cuda.name, cuda.sm, cuda.processors);
    let kernel = cuda.kernel(&p.ptx(), "product", p.shared())?;
    println!(
        "{m} x {k} times {k} x {n} ({}, sums in {}), blocks of {} x {}, {} warps, {} stages: {} registers a thread, {} bytes spilled",
        if int8 {
            "s8"
        } else if f8 {
            "e4m3"
        } else if half {
            "f16"
        } else {
            "bf16"
        },
        if int8 {
            "s32"
        } else if half {
            "f16"
        } else {
            "f32"
        },
        p.bm,
        p.bn,
        p.warps_m * p.warps_n,
        p.stages,
        kernel.registers,
        kernel.spilled
    );
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    // Numbers uniform in -1 to 1 in the operands' type: bf16, f16, or e4m3 (the nearest of its values, 1.875 the largest
    // under 2), and what each is exactly.
    let e4m3 = |b: u8| -> f64 {
        let (e, m) = (i32::from((b >> 3) & 15), f64::from(b & 7));
        let v = if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) };
        if b & 0x80 != 0 { -v } else { v }
    };
    let mut numbers = |count: usize| -> (Vec<u8>, Vec<f64>) {
        if int8 {
            // Integers uniform in -127 to 127, as numbers packed to 8-bit integers spread.
            let v: Vec<i8> = (0..count).map(|_| (unit() * 127.0).round() as i8).collect();
            (v.iter().map(|&x| x as u8).collect(), v.iter().map(|&x| f64::from(x)).collect())
        } else if f8 {
            // The positive values under 2 in order (bytes in order are values in order), the nearest found by halves.
            let table: Vec<(f64, u8)> = (0..0x40u8).map(|b| (e4m3(b), b)).collect();
            let v: Vec<u8> = (0..count)
                .map(|_| {
                    let x = f64::from(unit());
                    let at = table.partition_point(|&(t, _)| t < x.abs()).min(table.len() - 1);
                    let near = if at > 0 && x.abs() - table[at - 1].0 < table[at].0 - x.abs() { at - 1 } else { at };
                    table[near].1 | if x < 0.0 { 0x80 } else { 0 }
                })
                .collect();
            let exact = v.iter().map(|&b| e4m3(b)).collect();
            (v, exact)
        } else if half {
            let v: Vec<half::f16> = (0..count).map(|_| half::f16::from_f32(unit())).collect();
            (v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect(), v.iter().map(|x| x.to_f64()).collect())
        } else {
            let v: Vec<half::bf16> = (0..count).map(|_| half::bf16::from_f32(unit())).collect();
            (v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect(), v.iter().map(|x| x.to_f64()).collect())
        }
    };
    let (a_bytes, a) = numbers((m * k) as usize);
    let (w_bytes, w) = numbers((n * k) as usize);
    let (ba, bw, bc) = (cuda.buffer(a_bytes.len())?, cuda.buffer(w_bytes.len())?, cuda.buffer((m * n * 2) as usize)?);
    cuda.upload(&ba, &a_bytes)?;
    cuda.upload(&bw, &w_bytes)?;
    let run = |times: u32| {
        cuda.time(|| {
            for _ in 0..times {
                cuda.launch(&kernel, p.groups(), p.threads(), p.shared(), &[ba.ptr, bw.ptr, bc.ptr])?;
            }
            Ok(())
        })
    };
    let fresh = run(reps)?.as_secs_f64() * 1e3 / reps as f64;
    let start = std::time::Instant::now();
    while start.elapsed().as_secs_f64() < 1.5 {
        run(reps)?;
    }
    let mut times: Vec<f64> = (0..5).map(|_| run(reps).map(|d| d.as_secs_f64() * 1e3 / reps as f64)).collect::<Result<_>>()?;
    times.sort_by(f64::total_cmp);
    let ms = times[2];
    let tflops = 2.0 * m as f64 * n as f64 * k as f64 / (ms * 1e-3) / 1e12;
    let got = cuda.download(&bc)?;
    let (mut sq, mut worst, mut ref_sq) = (0f64, 0f64, 0f64);
    let mut pick = 0x2545_F491_4F6C_DD1Du64;
    for s in 0..400u32 {
        pick ^= pick << 13;
        pick ^= pick >> 7;
        pick ^= pick << 17;
        let (row, col) = match s {
            0 => (0, 0),
            1 => (0, n - 1),
            2 => (m - 1, 0),
            3 => (m - 1, n - 1),
            _ => ((pick % m as u64) as u32, ((pick >> 32) % n as u64) as u32),
        };
        let want: f64 = (0..k as usize).map(|q| a[(row * k) as usize + q] * w[(col * k) as usize + q]).sum();
        let at = 2 * (row * n + col) as usize;
        let have = half::bf16::from_bits(u16::from_le_bytes([got[at], got[at + 1]])).to_f64();
        sq += (have - want).powi(2);
        ref_sq += want * want;
        worst = worst.max((have - want).abs());
    }
    let (rms, ref_rms) = ((sq / 400.0).sqrt(), (ref_sq / 400.0).sqrt());
    let verdict = if rms.is_finite() && rms < 0.05 * ref_rms { "" } else { "   WRONG" };
    println!(
        "{ms:.3} ms a product settled ({fresh:.3} fresh), {tflops:.1} TFLOPS; error {rms:.4} (worst {worst:.4}) of results of rms {ref_rms:.2}{verdict}"
    );
    cuda.free(ba);
    cuda.free(bw);
    cuda.free(bc);
    cuda.free_kernel(kernel);
    Ok(())
}
