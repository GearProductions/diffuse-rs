//! Attention inside windows (`diffuse_spirv::window`), timed and checked:
//! `cargo run --release -p diffuse-vk --example window_bench -- [--frames 8] [--rows 136] [--cols 240] [--heads 4]
//! [--window 11,11,11] [--cut] [--shifts] [--brick 2] [--warps 16] [--stages 1] [--reps 10]` (`DIFFUSE_PTX=0` for the
//! SPIR-V form where the card runs the PTX).
//!
//! Queries of `--frames` frames in the middle of a volume that holds their windows, as LTX-2.5's diffusion decoder
//! walks a clip; random numbers, the scores bounded as the model's are. A sample of the results is compared with the
//! softmax made on the CPU in doubles. It loads the GPU fully for a few seconds: not for a machine whose GPU drives a
//! display that must stay up.

use anyhow::Result;
use diffuse_spirv::window::{Group, Window, WindowAttention};
use diffuse_vk::{Gpu, Step};

fn text(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn arg(name: &str, default: u32) -> u32 {
    text(name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Result<()> {
    let (frames, rows, cols, heads, reps) = (arg("--frames", 8), arg("--rows", 136), arg("--cols", 240), arg("--heads", 4), arg("--reps", 10));
    let window: Vec<u32> = text("--window").unwrap_or("11,11,11".into()).split(',').filter_map(|v| v.parse().ok()).collect();
    let [kt, kh, kw] = window[..] else { anyhow::bail!("--window takes frames, rows and columns") };
    let flag = |name: &str| std::env::args().any(|a| a == name);
    let (cut, with_shifts) = (flag("--cut"), flag("--shifts"));
    let d = heads * 64;
    let volume = frames + kt - 1;
    let entries = (4 + kt - 1).next_multiple_of(2);
    let groups: Vec<Group> = (0..frames)
        .step_by(4)
        .map(|f| {
            let queries: Vec<u32> = (f..(f + 4).min(frames)).collect();
            let keys = (0..volume)
                .filter_map(|k| {
                    let seen: u32 = queries.iter().enumerate().filter(|(_, q)| (**q..**q + kt).contains(&k)).map(|(i, _)| 1 << i).sum();
                    (seen != 0).then_some((k, seen))
                })
                .collect();
            Group { queries: queries.iter().map(|&q| (q, q)).collect(), keys }
        })
        .collect();
    let table: Vec<u8> = groups.iter().flat_map(|g| g.numbers(entries)).flat_map(u32::to_le_bytes).collect();
    let window = Window {
        groups: groups.len() as u32,
        entries,
        rows,
        cols,
        heads,
        kh,
        kw,
        shifted: !cut,
        q_stride: d,
        q_at: 0,
        kv_stride: 2 * d,
        k_at: 0,
        v_at: d,
        out_stride: d,
        out_at: 0,
        shifts: with_shifts,
        warps: arg("--warps", 16),
        stages: arg("--stages", 1),
    };
    let attention = WindowAttention { window, brick: arg("--brick", 2) };

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    // (Scores of a few units: a query's numbers are under 1, 64 of them, a key's too.)
    let mut numbers = |count: usize| -> Vec<half::bf16> { (0..count).map(|_| half::bf16::from_f32(unit() * 1.5)).collect() };
    let tokens = (rows * cols) as usize;
    let q = numbers(frames as usize * tokens * d as usize);
    let mut kv = numbers((volume as usize * tokens + 16) * 2 * d as usize);
    let end = volume as usize * tokens * 2 * d as usize;
    kv[end..].fill(half::bf16::ZERO);
    let shifts: Vec<f32> = (0..frames as usize * tokens * heads as usize).map(|i| (i % 5) as f32).collect();

    let gpu = Gpu::open()?;
    println!("{} ({}), CUDA kernels in Vulkan: {}", gpu.caps.name, gpu.caps.driver, gpu.caps.cuda);
    let bytes = |v: &[half::bf16]| v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect::<Vec<u8>>();
    let shift_bytes: Vec<u8> = shifts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_bytes = (frames * rows * cols * d * 2) as u64;
    let mut buffers = Vec::new();
    for data in [&bytes(&q), &bytes(&kv), &table] {
        let b = gpu.buffer(data.len() as u64)?;
        gpu.upload(&b, 0, data)?;
        buffers.push(b);
    }
    buffers.push(gpu.buffer(out_bytes)?);
    if with_shifts {
        let b = gpu.buffer(shift_bytes.len() as u64)?;
        gpu.upload(&b, 0, &shift_bytes)?;
        buffers.push(b);
    }
    let start = std::time::Instant::now();
    let pipeline = gpu.pipeline(&attention.kernel())?;
    println!("compiled in {:.1} s", start.elapsed().as_secs_f64());
    let bound: Vec<_> = buffers.iter().collect();
    let offsets = vec![0u64; bound.len()];
    let step = [Step { pipeline: &pipeline, buffers: &bound, groups: attention.groups(), offsets: &offsets, beside: false }];
    gpu.run(&step, 1)?;
    let begun = std::time::Instant::now();
    while begun.elapsed().as_secs_f64() < 1.0 {
        gpu.run(&step, reps)?;
    }
    let mut times: Vec<f64> = (0..5).map(|_| gpu.run(&step, reps).map(|t| t.as_secs_f64() / reps as f64)).collect::<Result<_>>()?;
    times.sort_by(f64::total_cmp);
    let flops = window.flops(frames, kt);
    println!(
        "{frames} x {rows} x {cols} queries, {heads} heads, windows of {kt} x {kh} x {kw}: {:.2} ms, {:.1} TFLOPS of the windows' own",
        times[2] * 1e3,
        flops / times[2] / 1e12
    );

    let out = gpu.download(&buffers[3], 0, out_bytes)?;
    let value = |v: &[half::bf16], at: usize| v[at].to_f64();
    let from = |i: u32, len: u32, k: u32| -> i64 {
        if cut { i as i64 - (k / 2) as i64 } else { (i as i64 - (k / 2) as i64).clamp(0, (len - k.min(len)) as i64) }
    };
    let (mut off, mut size, mut worst) = (0f64, 0f64, 0f64);
    let mut places: Vec<(u32, u32, u32)> = vec![(0, 0, 0), (frames - 1, rows - 1, cols - 1), (0, rows - 1, 0), (1 % frames, 5 % rows, cols - 1)];
    places.extend((0..60u32).map(|i| (i % frames, (i * 37) % rows, (i * 61) % cols)));
    for (n, &(f, r, c)) in places.iter().enumerate() {
        let h = n % heads as usize;
        let token = ((f * rows + r) * cols + c) as usize;
        let (r0, c0) = (from(r, rows, kh), from(c, cols, kw));
        let (mut total, mut sums) = (0f64, vec![0f64; 64]);
        for kf in f..f + kt {
            for kr in (r0..r0 + kh as i64).filter(|v| (0..rows as i64).contains(v)) {
                for kc in (c0..c0 + kw as i64).filter(|v| (0..cols as i64).contains(v)) {
                    let key = ((kf as usize * rows as usize + kr as usize) * cols as usize + kc as usize) * 2 * d as usize + h * 64;
                    let score: f64 = (0..64).map(|i| value(&q, token * d as usize + h * 64 + i) * value(&kv, key + i)).sum();
                    let weight = score.exp2();
                    total += weight;
                    for (i, s) in sums.iter_mut().enumerate() {
                        *s += weight * value(&kv, key + d as usize + i);
                    }
                }
            }
        }
        for (i, s) in sums.iter().enumerate() {
            let at = 2 * (token * d as usize + h * 64 + i);
            let ours = half::bf16::from_bits(u16::from_le_bytes([out[at], out[at + 1]])).to_f64();
            let theirs = s / total;
            off += (ours - theirs).powi(2);
            size += theirs.powi(2);
            worst = worst.max((ours - theirs).abs());
        }
    }
    println!("against the CPU's: {:.5} of rms, at most {worst:.5} off", (off / size).sqrt());
    anyhow::ensure!((off / size).sqrt() < 0.02, "the results are not the CPU's");
    Ok(())
}
