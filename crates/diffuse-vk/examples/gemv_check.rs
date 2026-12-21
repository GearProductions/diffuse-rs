//! The product of a weight and one row (`gemv::Gemv`), timed and checked against the CPU at the sizes of ACE
//! Music's language model (width 2048, MLP 6144, the music part of its vocabulary 32801 rows, all of it 280845):
//! `cargo run --release -p diffuse-vk --example gemv_check -- [--reps 200]`. Each line: the time a product, the
//! weight's bytes a second, the error against the CPU in doubles (rms, worst; the results' rms).

use anyhow::Result;
use diffuse_spirv::Elem;
use diffuse_spirv::gemv::{Gemv, Unpack4, pack_int4};
use diffuse_vk::{Gpu, Step};

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

fn bf16s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes()).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let reps: u32 = args.iter().position(|a| a == "--reps").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(200);
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let mut rng = Rng(7);
    let cases = [
        ("GDN projection 8224 x 2048", Gemv::new(8224, 2048, Elem::Bf16)),
        ("GDN projection, 2 rows a group", Gemv { rows: 2, ..Gemv::new(8224, 2048, Elem::Bf16) }),
        ("GDN projection, 8 rows a group", Gemv { rows: 8, ..Gemv::new(8224, 2048, Elem::Bf16) }),
        ("GDN projection, 1 read ahead", Gemv { ahead: 1, ..Gemv::new(8224, 2048, Elem::Bf16) }),
        ("GDN projection, 4 reads ahead", Gemv { ahead: 4, ..Gemv::new(8224, 2048, Elem::Bf16) }),
        ("out projection 2048 x 2048, added", Gemv { plus: true, ..Gemv::new(2048, 2048, Elem::Bf16) }),
        ("out projection, 2 rows a group", Gemv { plus: true, rows: 2, ..Gemv::new(2048, 2048, Elem::Bf16) }),
        ("out projection, 1 row a group", Gemv { plus: true, rows: 1, ..Gemv::new(2048, 2048, Elem::Bf16) }),
        ("out projection, 2 rows, 4 ahead", Gemv { plus: true, rows: 2, ahead: 4, ..Gemv::new(2048, 2048, Elem::Bf16) }),
        ("MLP gated pair 2 x 6144 x 2048", Gemv { rows: 2, pair: Some(6144), ..Gemv::new(6144, 2048, Elem::Bf16) }),
        ("MLP gated pair, 4 rows a group", Gemv { rows: 4, pair: Some(6144), ..Gemv::new(6144, 2048, Elem::Bf16) }),
        ("MLP down 2048 x 6144, added", Gemv { plus: true, ..Gemv::new(2048, 6144, Elem::Bf16) }),
        ("MLP down, 3 reads ahead", Gemv { plus: true, ahead: 3, ..Gemv::new(2048, 6144, Elem::Bf16) }),
        ("MLP down, 2 rows a group", Gemv { plus: true, rows: 2, ..Gemv::new(2048, 6144, Elem::Bf16) }),
        ("MLP down, 1 row a group", Gemv { plus: true, rows: 1, ..Gemv::new(2048, 6144, Elem::Bf16) }),
        ("MLP down, 2 rows, 3 ahead", Gemv { plus: true, rows: 2, ahead: 3, ..Gemv::new(2048, 6144, Elem::Bf16) }),
        ("MLP down, 1 row, 6 ahead", Gemv { plus: true, rows: 1, ahead: 6, ..Gemv::new(2048, 6144, Elem::Bf16) }),
        ("music head 32801 x 2048, f32", Gemv::new(32801, 2048, Elem::F32)),
        ("whole head 280845 x 2048, f32", Gemv::new(280845, 2048, Elem::F32)),
        ("4-bit GDN projection 8224 x 2048", Gemv::int4(8224, 2048, Elem::Bf16)),
        ("4-bit GDN projection, 2 rows", Gemv { rows: 2, ..Gemv::int4(8224, 2048, Elem::Bf16) }),
        ("4-bit GDN projection, 8 rows", Gemv { rows: 8, ..Gemv::int4(8224, 2048, Elem::Bf16) }),
        ("4-bit GDN projection, 1 ahead", Gemv { ahead: 1, ..Gemv::int4(8224, 2048, Elem::Bf16) }),
        ("4-bit MLP pair 2 x 6144 x 2048", Gemv { rows: 2, pair: Some(6144), ..Gemv::int4(6144, 2048, Elem::Bf16) }),
        ("4-bit MLP pair, 4 rows", Gemv { rows: 4, pair: Some(6144), ..Gemv::int4(6144, 2048, Elem::Bf16) }),
        ("4-bit MLP pair, 1 row", Gemv { rows: 1, pair: Some(6144), ..Gemv::int4(6144, 2048, Elem::Bf16) }),
        ("4-bit MLP down 2048 x 6144, added", Gemv { plus: true, ..Gemv::int4(2048, 6144, Elem::Bf16) }),
        ("4-bit MLP down, 2 rows", Gemv { plus: true, rows: 2, ..Gemv::int4(2048, 6144, Elem::Bf16) }),
        ("4-bit MLP down, 3 ahead", Gemv { plus: true, ahead: 3, ..Gemv::int4(2048, 6144, Elem::Bf16) }),
        ("4-bit out 2048 x 2048, added", Gemv { plus: true, ..Gemv::int4(2048, 2048, Elem::Bf16) }),
        ("4-bit out, 2 rows", Gemv { plus: true, rows: 2, ..Gemv::int4(2048, 2048, Elem::Bf16) }),
        ("4-bit attention out 2048 x 4096", Gemv { plus: true, ..Gemv::int4(2048, 4096, Elem::Bf16) }),
        ("4-bit GDN projection, normed", Gemv { rows: 2, norm: Some(1e-6), ..Gemv::int4(8224, 2048, Elem::Bf16) }),
        ("4-bit GDN projection, normed, 8 rows", Gemv { rows: 8, norm: Some(1e-6), ..Gemv::int4(8224, 2048, Elem::Bf16) }),
        ("4-bit GDN projection, normed, 16 rows", Gemv { rows: 16, norm: Some(1e-6), ..Gemv::int4(8224, 2048, Elem::Bf16) }),
        ("4-bit MLP pair, normed", Gemv { rows: 1, pair: Some(6144), norm: Some(1e-6), ..Gemv::int4(6144, 2048, Elem::Bf16) }),
        ("4-bit MLP pair, normed, 4 rows", Gemv { rows: 4, pair: Some(6144), norm: Some(1e-6), ..Gemv::int4(6144, 2048, Elem::Bf16) }),
        ("4-bit MLP pair, normed, 8 rows", Gemv { rows: 8, pair: Some(6144), norm: Some(1e-6), ..Gemv::int4(6144, 2048, Elem::Bf16) }),
        ("4-bit MLP pair, normed, 16 rows", Gemv { rows: 16, pair: Some(6144), norm: Some(1e-6), ..Gemv::int4(6144, 2048, Elem::Bf16) }),
    ];
    println!("{:<36} {:>8} {:>8}   error", "", "ms", "GB/s");
    for (name, g) in cases {
        let rows = (g.n + g.pair.map_or(0, |_| g.n)) as usize;
        let k = g.k as usize;
        let weights: Vec<f32> = (0..rows * k).map(|_| rng.unit() * 0.05).collect();
        let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
        // A norm's weights, and x as the norm makes it: each number times the root mean square's inverse and its
        // weight, rounded.
        let norm_weights: Vec<f32> = (0..k).map(|_| 1.0 + rng.unit() * 0.5).collect();
        let normed: Vec<f32> = match g.norm {
            Some(eps) => {
                let round = |v: f32| half::bf16::from_f32(v).to_f32();
                let mean = x.iter().map(|v| round(*v) * round(*v)).sum::<f32>() / k as f32;
                let by = 1.0 / (mean + eps).sqrt();
                x.iter().zip(&norm_weights).map(|(v, w)| round(round(*v) * by * w)).collect()
            }
            None => x.clone(),
        };
        let nb = gpu.buffer(k as u64 * 4)?;
        gpu.upload(&nb, 0, &norm_weights.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let old: Vec<f32> = (0..g.n as usize).map(|_| rng.unit()).collect();
        // A 4-bit weight: its codes, and its scales in a buffer of their own; the product's reference uses the
        // numbers the codes stand for.
        let packed = g.int4.then(|| pack_int4(&weights, k, 8));
        let weights: Vec<f32> = match &packed {
            Some((codes, scales)) => (0..rows * k)
                .map(|i| {
                    let (r, c) = (i / k, i % k);
                    let (group, at) = (c / 64, c % 64);
                    let byte = codes[r * k / 2 + group * 32 + at % 32];
                    let code = if at < 32 { byte & 0xF } else { byte >> 4 };
                    (code as f32 - 8.0) * scales[r * k / 64 + group]
                })
                .collect(),
            None => weights,
        };
        let wb = gpu.buffer(if g.int4 { rows as u64 * k as u64 / 2 } else { rows as u64 * k as u64 * 2 })?;
        let xb = gpu.buffer(k as u64 * 2)?;
        let ob = gpu.buffer(g.n as u64 * g.out.bytes() as u64)?;
        let sb = gpu.buffer((rows * k / 64 * 4).max(4) as u64)?;
        match &packed {
            Some((codes, scales)) => {
                gpu.upload(&wb, 0, codes)?;
                gpu.upload(&sb, 0, &scales.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            }
            None => gpu.upload(&wb, 0, &bf16s(&weights))?,
        }
        gpu.upload(&xb, 0, &bf16s(&x))?;
        let old_bytes = if g.out == Elem::F32 { old.iter().flat_map(|v| v.to_le_bytes()).collect() } else { bf16s(&old) };
        gpu.upload(&ob, 0, &old_bytes)?;
        let pipeline = gpu.pipeline(&g.kernel())?;
        let mut bound: Vec<&diffuse_vk::Buffer> = vec![&wb, &xb, &ob];
        if g.norm.is_some() {
            bound.push(&nb);
        }
        if g.int4 {
            bound.push(&sb);
        }
        let steps = [Step { pipeline: &pipeline, buffers: &bound, groups: g.groups(), offsets: &[], beside: false }];
        gpu.run(&steps, 1)?;
        let got = gpu.download(&ob, 0, g.n as u64 * g.out.bytes() as u64)?;
        let value = |i: usize| -> f64 {
            if g.out == Elem::F32 {
                f32::from_le_bytes(got[4 * i..4 * i + 4].try_into().unwrap()) as f64
            } else {
                half::bf16::from_bits(u16::from_le_bytes([got[2 * i], got[2 * i + 1]])).to_f64()
            }
        };
        let round = |v: f32| half::bf16::from_f32(v).to_f32() as f64;
        let weight = |i: usize| if g.int4 { weights[i] as f64 } else { round(weights[i]) };
        let dot = |r: usize| -> f64 { (0..k).map(|c| weight(r * k + c) * round(normed[c])).sum() };
        let (mut sq, mut ref_sq, mut worst) = (0f64, 0f64, 0f64);
        let checked: Vec<usize> = (0..g.n as usize).step_by((g.n as usize / 997).max(1)).chain([g.n as usize - 1]).collect();
        for &r in &checked {
            let mut want = dot(r);
            if let Some(pair) = g.pair {
                let up = dot(pair as usize + r);
                want = want / (1.0 + (-want).exp()) * up;
            }
            if g.plus {
                want += if g.out == Elem::F32 { old[r] as f64 } else { round(old[r]) };
            }
            let d = (value(r) - want).abs();
            sq += d * d;
            ref_sq += want * want;
            worst = worst.max(d);
        }
        let n = checked.len() as f64;
        let (rms, ref_rms) = ((sq / n).sqrt(), (ref_sq / n).sqrt());
        // Settled: a second of the same work first.
        let once = gpu.run(&steps, 20)?.as_secs_f64() / 20.0;
        let warm = ((1.5 / once) as u32).clamp(1, 20000);
        gpu.run(&steps, warm)?;
        let ms = gpu.run(&steps, reps)?.as_secs_f64() * 1e3 / reps as f64;
        let verdict = if rms.is_finite() && rms < 0.006 * ref_rms { "" } else { "   WRONG" };
        println!("{name:<36} {ms:>8.4} {:>8.0}   {rms:.2e}, {worst:.2e}; {ref_rms:.3}{verdict}", g.bytes() / (ms * 1e-3) / 1e9);
        gpu.free_pipeline(pipeline);
        for b in [wb, xb, ob, sb, nb] {
            gpu.free(b);
        }
    }

    // A 4-bit weight unpacked to bf16 rows: each number its code less 8 times its scale, rounded, exactly.
    let unpack = Unpack4 { n: 12288, k: 2048 };
    let (rows, k) = (unpack.n as usize, unpack.k as usize);
    let weights: Vec<f32> = (0..rows * k).map(|_| rng.unit() * 0.05).collect();
    let (codes, scales) = pack_int4(&weights, k, 8);
    let (cb, sb, ob) = (gpu.buffer(codes.len() as u64)?, gpu.buffer(scales.len() as u64 * 4)?, gpu.buffer(rows as u64 * k as u64 * 2)?);
    gpu.upload(&cb, 0, &codes)?;
    gpu.upload(&sb, 0, &scales.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    let pipeline = gpu.pipeline(&unpack.kernel())?;
    let bound = [&cb, &sb, &ob];
    let steps = [Step { pipeline: &pipeline, buffers: &bound, groups: unpack.groups(), offsets: &[], beside: false }];
    gpu.run(&steps, 1)?;
    let got = gpu.download(&ob, 0, rows as u64 * k as u64 * 2)?;
    let wrong = (0..rows * k)
        .filter(|i| {
            let (r, c) = (i / k, i % k);
            let (group, at) = (c / 64, c % 64);
            let byte = codes[r * k / 2 + group * 32 + at % 32];
            let code = if at < 32 { byte & 0xF } else { byte >> 4 };
            let want = half::bf16::from_f32((code as f32 - 8.0) * scales[r * k / 64 + group]).to_bits();
            u16::from_le_bytes([got[2 * i], got[2 * i + 1]]) != want
        })
        .count();
    let ms = gpu.run(&steps, 50)?.as_secs_f64() * 1e3 / 50.0;
    println!("4-bit {rows} x {k} unpacked to bf16: {wrong} numbers of {} wrong; {ms:.3} ms", rows * k);
    gpu.free_pipeline(pipeline);
    for b in [cb, sb, ob] {
        gpu.free(b);
    }
    Ok(())
}
