//! One whole block of a transformer, kernel after kernel in one submission, timed and checked:
//! `cargo run --release -p diffuse-vk --example block_bench -- [--tokens 4608] [--reps 20] [--bounded]`.
//!
//! The block is the single-stream block of FLUX.2 Klein (width 3072, 24 heads of 128) with random weights: the
//! norm with the timestep's shift and scale, the first layer (3072 to 27648: queries, keys, values and the MLP's
//! two halves), queries and keys normed and turned, attention, the gated activation, the second layer (12288 to
//! 3072) and the sum with the block's input. Six kernels do it: the first layer is two products, one for the
//! queries, keys and values and one that makes the MLP's gated pairs without writing its two halves; the second
//! layer's sums start from the block's input. With 512 tokens or fewer, rows of the result are compared with the
//! same block computed on the CPU in doubles, rounded to bf16 where the reference implementation rounds. It
//! loads the GPU fully for a few seconds: not for a machine whose GPU drives a display that must stay up.

use anyhow::{Result, ensure};
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Tiling};
use diffuse_spirv::rows::{Norm, QkRope};
use diffuse_spirv::{Elem, Kernel};
use diffuse_vk::{Gpu, Step};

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

/// A number as a bf16 holds it.
fn r(v: f64) -> f64 {
    half::bf16::from_f32(v as f32).to_f64()
}

/// `count` numbers in -`size` to `size`, as a bf16 holds them.
fn numbers(count: usize, size: f32, rng: &mut Rng) -> Vec<f32> {
    (0..count).map(|_| half::bf16::from_f32(size * rng.unit()).to_f32()).collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `a` (rows of `k`) times the rows `outs` of `w` (rows of `k`), rounded to bf16 or not, on every core.
fn linear(a: &[f64], w: &[f32], k: usize, outs: std::ops::Range<usize>, round: bool) -> Vec<f64> {
    let n = outs.len();
    let mut c = vec![0.0f64; a.len() / k * n];
    let threads = std::thread::available_parallelism().map_or(8, |p| p.get());
    let rows_each = (a.len() / k).div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk, rows) in c.chunks_mut(rows_each * n).zip(a.chunks(rows_each * k)) {
            let outs = outs.clone();
            scope.spawn(move || {
                for (c_row, a_row) in chunk.chunks_mut(n).zip(rows.chunks(k)) {
                    for (c, o) in c_row.iter_mut().zip(outs.clone()) {
                        let sum = a_row.iter().zip(&w[o * k..(o + 1) * k]).map(|(x, y)| x * *y as f64).sum();
                        *c = if round { r(sum) } else { sum };
                    }
                }
            });
        }
    });
    c
}

fn arg(name: &str, default: u32) -> u32 {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Result<()> {
    let (tokens, reps) = (arg("--tokens", 4608), arg("--reps", 20));
    let bounded = std::env::args().any(|a| a == "--bounded");
    let (width, heads, dim) = (3072u32, 24u32, 128u32);
    let (wide, joined) = (9 * width, 4 * width);
    let (t, w, d) = (tokens as usize, width as usize, dim as usize);
    let (block_rows, block_keys) = (128u32, 64u32);
    ensure!(tokens.is_multiple_of(128), "the tokens are taken 128 at a time here");
    let bf = Elem::Bf16;

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let x = numbers(t * w, 3.0, &mut rng);
    let mods: Vec<f32> = (0..2 * w).map(|_| 0.5 * rng.unit()).collect();
    let w1 = numbers(wide as usize * w, 0.03, &mut rng);
    let w2 = numbers(w * joined as usize, 0.02, &mut rng);
    let scales = numbers(2 * d, 1.5, &mut rng);
    let turns: Vec<f32> = (0..t * d / 2).map(|_| (3.0 * rng.unit()).sin_cos()).flat_map(|(sin, cos)| [cos, sin]).collect();
    // No score can pass this: queries and keys are normed, then multiplied by their scales.
    let largest = |s: &[f32]| s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let bound = (dim as f32).sqrt() * largest(&scales[..d]) * largest(&scales[d..]);
    ensure!(!bounded || bound < 70.0, "the scores may reach {bound}: too large for the bounded softmax");

    let norm = Norm { tokens, width, elem: bf, mods: Elem::F32, shift_at: 0, scale_at: width, eps: 1e-6 };
    let tiling = Tiling::workgroup(128, 128, 128, 64);
    let qkv = 3 * width;
    let first = Gemm::new(tokens, qkv, width, bf, tiling);
    let qk = QkRope { tokens, heads, dim, stride: qkv, q_at: 0, k_at: width, elem: bf, scales: bf, eps: 1e-6 };
    let attention = Attention {
        heads,
        tokens,
        dim,
        elem: bf,
        scale: 1.0 / (dim as f32).sqrt(),
        stride: qkv,
        q_at: 0,
        k_at: width,
        v_at: 2 * width,
        out_stride: joined,
        out_offset: 0,
        threads: 256,
        rows: block_rows,
        keys: block_keys,
        narrow: 32,
        bounded,
        reload: false,
    };
    // The MLP's two halves are 9216 outputs each, a pair 9216 rows apart in the weights; two tiles of sums a pair.
    let pairs =
        Gemm { w_at: qkv, gate: qkv, out_stride: joined, out_at: width, ..Gemm::new(tokens, qkv, width, bf, Tiling::workgroup(128, 128, 64, 64)) };
    let pairs = pairs.cached();
    let second = Gemm { plus: true, ..Gemm::new(tokens, width, joined, bf, tiling) };
    let kernels: [(&str, Kernel, [u32; 3]); 6] = [
        ("norm, shift and scale", norm.kernel(), norm.groups()),
        ("first layer: queries, keys, values", first.kernel(), first.groups()),
        ("queries and keys, norm and RoPE", qk.kernel(), qk.groups()),
        ("attention", attention.kernel(), attention.groups()),
        ("first layer: the MLP, gated", pairs.kernel(), pairs.groups()),
        ("second layer, plus the input", second.kernel(), second.groups()),
    ];

    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let flop = 2.0 * t as f64 * w as f64 * (wide + joined) as f64 + 4.0 * heads as f64 * (t * t * d) as f64;
    println!("{tokens} tokens of {width}, {heads} heads: {:.0} GFLOP of products a block; scores under {bound:.1}", flop / 1e9);
    let buffer = |bytes: &[u8]| -> Result<_> {
        let b = gpu.buffer(bytes.len() as u64)?;
        gpu.upload(&b, 0, bytes)?;
        Ok(b)
    };
    let (b_x, b_mods, b_w1, b_w2) = (buffer(&bf16_bytes(&x))?, buffer(&f32_bytes(&mods))?, buffer(&bf16_bytes(&w1))?, buffer(&bf16_bytes(&w2))?);
    let (b_qs, b_ks, b_turns) = (buffer(&bf16_bytes(&scales[..d]))?, buffer(&bf16_bytes(&scales[d..]))?, buffer(&f32_bytes(&turns))?);
    let (b_xn, b_out) = (gpu.buffer((t * w * 2) as u64)?, gpu.buffer((t * w * 2) as u64)?);
    let (b_y1, b_j) = (gpu.buffer((t * qkv as usize * 2) as u64)?, gpu.buffer((t * joined as usize * 2) as u64)?);
    let pipelines = kernels.iter().map(|(_, k, _)| gpu.pipeline(k)).collect::<Result<Vec<_>>>()?;
    // What the block holds in the card's memory: its weights, and what it writes on the way to its result.
    let mb = |buffers: &[&diffuse_vk::Buffer]| buffers.iter().map(|b| b.size).sum::<u64>() as f64 / (1 << 20) as f64;
    println!(
        "memory: {:.0} MB of weights, {:.0} MB of input, {:.0} MB written (the result among it)",
        mb(&[&b_mods, &b_w1, &b_w2, &b_qs, &b_ks, &b_turns]),
        mb(&[&b_x]),
        mb(&[&b_xn, &b_y1, &b_j, &b_out])
    );
    let bindings: [&[&_]; 6] = [
        &[&b_x, &b_mods, &b_xn],
        &[&b_xn, &b_w1, &b_y1],
        &[&b_y1, &b_qs, &b_ks, &b_turns],
        &[&b_y1, &b_y1, &b_y1, &b_j],
        &[&b_xn, &b_w1, &b_j],
        &[&b_j, &b_w2, &b_out, &b_x],
    ];
    let steps: Vec<Step> = (0..6).map(|i| Step { pipeline: &pipelines[i], buffers: bindings[i], groups: kernels[i].2 }).collect();

    // The card runs faster for a moment after resting, then settles at its power limit: a time is taken fresh
    // (the first run) and settled (the median of five runs after a second and a half of the same work).
    let run = |steps: &[Step]| -> Result<f64> { Ok(gpu.run(steps, reps)?.as_secs_f64() * 1e3 / reps as f64) };
    let settled = |steps: &[Step]| -> Result<f64> {
        let start = std::time::Instant::now();
        while start.elapsed().as_secs_f64() < 1.5 {
            run(steps)?;
        }
        let mut all = (0..5).map(|_| run(steps)).collect::<Result<Vec<f64>>>()?;
        all.sort_by(f64::total_cmp);
        Ok(all[2])
    };
    gpu.run(&steps, 1)?;
    let fresh = run(&steps)?;
    let block = settled(&steps)?;
    println!("{:<34} {block:>8.3} ms settled ({:.0} TFLOPS), {fresh:.3} ms fresh", "the block", flop / (block * 1e-3) / 1e12);
    // What each kernel adds to the kernels before it, settled: the least of five runs, because a chain cut short
    // after some kernels runs many times slower for a few runs on driver 621.61 (the whole block never did).
    let least = |steps: &[Step]| -> Result<f64> {
        settled(steps)?;
        Ok((0..5).map(|_| run(steps)).collect::<Result<Vec<f64>>>()?.into_iter().fold(f64::MAX, f64::min))
    };
    let mut before = 0.0;
    for i in 0..steps.len() {
        let chain = least(&steps[..=i])?;
        println!("  {:<32} {:>8.3} ms", kernels[i].0, chain - before);
        before = chain;
    }

    if tokens <= 512 {
        gpu.run(&steps, 1)?;
        let got = gpu.download(&b_out, 0, b_out.size)?;
        let have = |at: usize| half::bf16::from_bits(u16::from_le_bytes([got[2 * at], got[2 * at + 1]])).to_f64();
        // The same block on the CPU, for every token up to the keys and values and for a few tokens after that.
        let mut xn = vec![0.0f64; t * w];
        for (row, out) in x.chunks(w).zip(xn.chunks_mut(w)) {
            let mean = row.iter().map(|v| *v as f64).sum::<f64>() / w as f64;
            let var = row.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / w as f64;
            for i in 0..w {
                out[i] = r((row[i] as f64 - mean) / (var + 1e-6).sqrt() * (1.0 + mods[w + i] as f64) + mods[i] as f64);
            }
        }
        // A head's numbers normed, scaled and turned by its token's angles.
        let ready = |v: &mut [f64], token: usize, which: usize| {
            for head in v.chunks_mut(d) {
                let by = 1.0 / (head.iter().map(|a| a * a).sum::<f64>() / d as f64 + 1e-6).sqrt();
                for p in 0..d / 2 {
                    let (a, b) = (head[2 * p] * by * scales[which * d + 2 * p] as f64, head[2 * p + 1] * by * scales[which * d + 2 * p + 1] as f64);
                    let (cos, sin) = (turns[token * d + 2 * p] as f64, turns[token * d + 2 * p + 1] as f64);
                    (head[2 * p], head[2 * p + 1]) = (r(a * cos - b * sin), r(a * sin + b * cos));
                }
            }
        };
        let mut keys_values = linear(&xn, &w1, w, w..3 * w, true);
        for (token, row) in keys_values.chunks_mut(2 * w).enumerate() {
            ready(&mut row[..w], token, 1);
        }
        // Two references. The kernels round the MLP's pairs and the block's result once each; the reference
        // implementation also rounds the MLP's two halves and the second layer's result on the way.
        let (mut sq, mut ref_sq, mut worst, mut sq_often) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let sampled = [0, 1, t / 2 + 7, t - 1];
        for token in sampled {
            let mut queries = linear(&xn[token * w..(token + 1) * w], &w1, w, 0..w, true);
            ready(&mut queries, token, 0);
            let mlp = linear(&xn[token * w..(token + 1) * w], &w1, w, 3 * w..9 * w, false);
            let mut join = vec![0.0f64; 4 * w];
            for head in 0..heads as usize {
                let q = &queries[head * d..(head + 1) * d];
                let key = |j: usize| &keys_values[j * 2 * w + head * d..][..d];
                let scores: Vec<f64> = (0..t).map(|j| q.iter().zip(key(j)).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt()).collect();
                let top = scores.iter().cloned().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                for i in 0..d {
                    join[head * d + i] = r((0..t).map(|j| weights[j] * keys_values[j * 2 * w + w + head * d + i]).sum::<f64>() / total);
                }
            }
            let mut join_often = join.clone();
            for i in 0..3 * w {
                let (a, b) = (mlp[i], mlp[3 * w + i]);
                join[w + i] = r(a / (1.0 + (-a).exp()) * b);
                let (a, b) = (r(a), r(b));
                join_often[w + i] = r(r(a / (1.0 + (-a).exp())) * b);
            }
            let y2 = linear(&join, &w2, 4 * w, 0..w, false);
            let y2_often = linear(&join_often, &w2, 4 * w, 0..w, true);
            for i in 0..w {
                let want = r(x[token * w + i] as f64 + y2[i]);
                let diff = (have(token * w + i) - want).abs();
                sq += diff * diff;
                ref_sq += want * want;
                worst = worst.max(diff);
                sq_often += (have(token * w + i) - r(x[token * w + i] as f64 + y2_often[i])).powi(2);
            }
        }
        let n = (sampled.len() * w) as f64;
        let (rms, ref_rms) = ((sq / n).sqrt(), (ref_sq / n).sqrt());
        let verdict = if rms.is_finite() && rms < 0.02 * ref_rms { "right" } else { "WRONG" };
        println!("against the CPU in doubles, {} rows: error {rms:.5} (worst {worst:.5}) of results of rms {ref_rms:.3}: {verdict}", sampled.len());
        println!("against the CPU rounding as often as the reference implementation: error {:.5}", (sq_often / n).sqrt());
    }
    for p in pipelines {
        gpu.free_pipeline(p);
    }
    for b in [b_x, b_mods, b_w1, b_w2, b_qs, b_ks, b_turns, b_xn, b_out, b_y1, b_j] {
        gpu.free(b);
    }
    Ok(())
}
