//! The PTX product (`diffuse_cuda::gemm`) run by the Vulkan device (`Gpu::run_cuda`) on its own buffers, timed
//! and checked as `cuda_gemm` times it through CUDA:
//! `cargo run --release -p diffuse-vk --example vk_cuda_gemm -- [--m 4608] [--n 9216] [--k 3072] [--reps 20]
//! [--tile 128,256,2,4,4,8] [--pair | --gated | --start] [--bias] [--scales] [--gelu | --silu] [--tanh] [--f8]` (`--pair`:
//! the MLP's gated pair, `n` outputs of `2n` rows of weights; `--gated`: the sums gated and added to a start;
//! `--start`: added to it; a bias, a scale a row of weights, the activations: as `diffuse_spirv::gemm::Gemm` has
//! them; `--f8`: `A` and `W` in 8-bit floats with a scale a row each, `pack_fp8`) (rows and outputs of a block, its warps along each, its stages, blocks of rows in a group).
//!
//! Timed by this machine's clock around each submission: the median of five runs of `reps` products after 1.5 s of the same work (settled, as
//! `gemm_bench` times), then a sample of 400 results against the same sums made on the CPU in doubles. It loads the
//! GPU fully for a few seconds: not for a machine whose GPU drives a display that must stay up.

use anyhow::Result;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
use diffuse_cuda::gemm::Product;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
use diffuse_vk::{CudaLaunch, Gpu};

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn arg(name: &str, default: u32) -> u32 {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<()> {
    let (m, n, k, reps) = (arg("--m", 4608), arg("--n", 9216), arg("--k", 3072), arg("--reps", 20));
    let args: Vec<String> = std::env::args().collect();
    let mut p = Product::new(m, n, k);
    if let Some(t) = args.iter().position(|a| a == "--tile").and_then(|i| args.get(i + 1)) {
        let v: Vec<u32> = t.split(',').filter_map(|x| x.parse().ok()).collect();
        if let [bm, bn, warps_m, warps_n, stages, group] = v[..] {
            p = Product { bm, bn, warps_m, warps_n, stages, group, ..p };
        }
    }
    let flag = |name: &str| args.iter().any(|a| a == name);
    let (pair, gated) = (flag("--pair"), flag("--gated"));
    if pair {
        p.pair = n;
    }
    if gated {
        p.gated = Some(n);
    }
    (p.start, p.bias, p.scales, p.gelu, p.silu, p.tanh) =
        (flag("--start"), flag("--bias"), flag("--scales"), flag("--gelu"), flag("--silu"), flag("--tanh"));
    let f8 = flag("--f8");
    if f8 {
        (p.f8, p.scales, p.row_scales) = (true, true, true);
    }
    anyhow::ensure!(p.fits(), "the PTX product has no such ends: {p:?}");
    let gpu = Gpu::open()?;
    println!("{} ({}), CUDA kernels in Vulkan: {}", gpu.caps.name, gpu.caps.driver, gpu.caps.cuda);
    let kernel = gpu.cuda_kernel(&p.ptx(), "product")?;
    println!("{m} x {k} times {k} x {n}, blocks of {} x {}, {} warps, {} stages", p.bm, p.bn, p.warps_m * p.warps_n, p.stages);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let mut numbers = |count: usize| -> (Vec<u8>, Vec<f64>) {
        let v: Vec<half::bf16> = (0..count).map(|_| half::bf16::from_f32(unit())).collect();
        (v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect(), v.iter().map(|x| x.to_f64()).collect())
    };
    let (mut a_bytes, mut a) = numbers((m * k) as usize);
    let (mut w_bytes, mut w) = numbers((n * k) as usize * if pair { 2 } else { 1 });
    // In 8-bit floats: the codes, and the sums checked are of the numbers the codes are (times the scales).
    let (exact_a, exact_w) = (a.clone(), w.clone());
    let (mut row_scales, mut f8_scales) = (vec![1f32; m as usize], Vec::new());
    if f8 {
        let decode = |codes: &[u8]| codes.iter().map(|&c| diffuse_spirv::gemm::e4m3(c) as f64).collect::<Vec<f64>>();
        let (codes, scales) = diffuse_spirv::gemm::pack_fp8(&a_bytes, k as usize, 8);
        (a, a_bytes, row_scales) = (decode(&codes), codes, scales);
        let (codes, scales) = diffuse_spirv::gemm::pack_fp8(&w_bytes, k as usize, 8);
        (w, w_bytes, f8_scales) = (decode(&codes), codes, scales);
    }
    // A start for a gated product, and gates (the first `n` numbers not used: the gates start at `n`).
    let (start_bytes, starts) = numbers((m * n) as usize);
    let (gate_bytes, gates) = numbers(2 * n as usize);
    let (bias_bytes, bias) = numbers(n as usize);
    // Scales a row of weights, around 1 (an 8-bit weight's are small; any float serves the check).
    let scales: Vec<f32> = if f8 { f8_scales } else { (0..2 * n).map(|i| 0.5 + (i % 7) as f32 / 7.0).collect() };
    let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (ba, bw, bc) = (gpu.buffer(a_bytes.len() as u64)?, gpu.buffer(w_bytes.len() as u64)?, gpu.buffer((m * n * 2) as u64)?);
    gpu.upload(&ba, 0, &a_bytes)?;
    gpu.upload(&bw, 0, &w_bytes)?;
    let (bs, bg) = (gpu.buffer(start_bytes.len() as u64)?, gpu.buffer(gate_bytes.len() as u64)?);
    gpu.upload(&bs, 0, &start_bytes)?;
    gpu.upload(&bg, 0, &gate_bytes)?;
    let (bb, bsc) = (gpu.buffer(bias_bytes.len() as u64)?, gpu.buffer(scale_bytes.len() as u64)?);
    gpu.upload(&bb, 0, &bias_bytes)?;
    gpu.upload(&bsc, 0, &scale_bytes)?;
    let mut params = vec![gpu.address(&ba)?, gpu.address(&bw)?, gpu.address(&bc)?];
    if gated || p.start {
        params.push(gpu.address(&bs)?);
    }
    if gated {
        params.push(gpu.address(&bg)?);
    }
    if p.bias {
        params.push(gpu.address(&bb)?);
    }
    if p.scales {
        params.push(gpu.address(&bsc)?);
    }
    let row_bytes: Vec<u8> = row_scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let brs = gpu.buffer(row_bytes.len() as u64)?;
    gpu.upload(&brs, 0, &row_bytes)?;
    if p.row_scales {
        params.push(gpu.address(&brs)?);
    }
    let launch = CudaLaunch { kernel: &kernel, groups: p.groups(), threads: [p.threads(), 1, 1], shared: p.shared(), params: &params };
    let run = |times: u32| gpu.run_cuda(&launch, times);
    let fresh = run(reps)?.as_secs_f64() * 1e3 / reps as f64;
    let start = std::time::Instant::now();
    while start.elapsed().as_secs_f64() < 1.5 {
        run(reps)?;
    }
    let mut times: Vec<f64> = (0..5).map(|_| run(reps).map(|d| d.as_secs_f64() * 1e3 / reps as f64)).collect::<Result<_>>()?;
    times.sort_by(f64::total_cmp);
    let ms = times[2];
    let tflops = 2.0 * m as f64 * n as f64 * k as f64 * if pair { 2.0 } else { 1.0 } / (ms * 1e-3) / 1e12;
    let got = gpu.download(&bc, 0, (m * n * 2) as u64)?;
    let (mut sq, mut worst, mut ref_sq, mut from_bf16) = (0f64, 0f64, 0f64, 0f64);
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
        let dot = |o: u32| -> f64 { (0..k as usize).map(|q| a[(row * k) as usize + q] * w[(o * k) as usize + q]).sum() };
        // As the Vulkan product: scales, the pair, GELU, the start, the bias, and an activation after a bias of the
        // result rounded to bf16.
        let scaled = |o: u32| dot(o) * if p.scales { scales[o as usize] as f64 } else { 1.0 } * row_scales[row as usize] as f64;
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let gelu_tanh = |x: f64| 0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh());
        let gelu = |x: f64| if p.tanh { gelu_tanh(x) } else { 0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2)) };
        let mut want = scaled(col);
        if pair {
            want = if p.tanh { gelu_tanh(want) } else { silu(want) } * scaled(col + n);
        }
        if p.gelu && !p.bias {
            want = gelu(want);
        }
        let start = starts[(row * n + col) as usize];
        if gated {
            want = start + gates[(n + col) as usize] * want;
        } else if p.start {
            want += start;
        }
        if p.bias {
            want += bias[col as usize];
            let rounded = half::bf16::from_f64(want).to_f64();
            if p.silu {
                want = silu(rounded);
            } else if p.gelu {
                want = gelu(rounded);
            }
        }
        let at = 2 * (row * n + col) as usize;
        let have = half::bf16::from_bits(u16::from_le_bytes([got[at], got[at + 1]])).to_f64();
        sq += (have - want).powi(2);
        // (In 8-bit floats, how far a plain product is from the one of the bf16 numbers the codes were made from.)
        let exact: f64 = (0..k as usize).map(|q| exact_a[(row * k) as usize + q] * exact_w[(col * k) as usize + q]).sum();
        from_bf16 += (have - exact).powi(2);
        ref_sq += want * want;
        worst = worst.max((have - want).abs());
    }
    let (rms, ref_rms) = ((sq / 400.0).sqrt(), (ref_sq / 400.0).sqrt());
    let verdict = if rms.is_finite() && rms < 0.05 * ref_rms { "" } else { "   WRONG" };
    let packed = if f8 { format!("; from the bf16 numbers' product {:.4}", (from_bf16 / 400.0).sqrt()) } else { String::new() };
    println!(
        "{ms:.3} ms a product settled ({fresh:.3} fresh), {tflops:.1} TFLOPS; error {rms:.4} (worst {worst:.4}) of results of rms {ref_rms:.2}{packed}{verdict}"
    );
    gpu.free(ba);
    gpu.free(bw);
    gpu.free(bc);
    gpu.free(bs);
    gpu.free(bg);
    gpu.free(bb);
    gpu.free(brs);
    gpu.free(bsc);
    gpu.free_cuda_kernel(kernel);
    Ok(())
}

/// The error function in doubles, for the check: its Taylor series below 3, its complementary function's
/// continued fraction from there.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn erf(x: f64) -> f64 {
    let a = x.abs();
    let v = if a < 3.0 {
        // The Taylor series: erf a = 2 / sqrt(pi) * sum of (-1)^i a^(2i+1) / (i! (2i+1)).
        let (mut term, mut sum, mut i) = (a, a, 0.0);
        while term.abs() > 1e-17 * sum.abs() {
            i += 1.0;
            term *= -a * a / i;
            sum += term / (2.0 * i + 1.0);
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        // erfc a = exp(-a^2) / sqrt(pi) * 1 / (a + 1/2 / (a + 1 / (a + 3/2 / (a + ...)))).
        let mut f = a;
        for i in (1..60).rev() {
            f = a + i as f64 / 2.0 / f;
        }
        1.0 - (-a * a).exp() / std::f64::consts::PI.sqrt() / f
    };
    v.copysign(x)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<()> {
    anyhow::bail!("this example requires NVIDIA Vulkan and CUDA")
}
