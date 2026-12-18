//! The product of a weight and one row (`gemv::Gemv`), timed and checked against the CPU at the sizes of ACE
//! Music's language model (width 2048, MLP 6144, the music part of its vocabulary 32801 rows, all of it 280845):
//! `cargo run --release -p diffuse-vk --example gemv_check -- [--reps 200]`. Each line: the time a product, the
//! weight's bytes a second, the error against the CPU in doubles (rms, worst; the results' rms).

use anyhow::Result;
use diffuse_spirv::Elem;
use diffuse_spirv::gemv::Gemv;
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
        ("MLP gated pair 2 x 6144 x 2048", Gemv { rows: 2, pair: Some(6144), ..Gemv::new(6144, 2048, Elem::Bf16) }),
        ("MLP gated pair, 4 rows a group", Gemv { rows: 4, pair: Some(6144), ..Gemv::new(6144, 2048, Elem::Bf16) }),
        ("MLP down 2048 x 6144, added", Gemv { plus: true, ..Gemv::new(2048, 6144, Elem::Bf16) }),
        ("MLP down, 3 reads ahead", Gemv { plus: true, ahead: 3, ..Gemv::new(2048, 6144, Elem::Bf16) }),
        ("music head 32801 x 2048, f32", Gemv::new(32801, 2048, Elem::F32)),
        ("whole head 280845 x 2048, f32", Gemv::new(280845, 2048, Elem::F32)),
    ];
    println!("{:<36} {:>8} {:>8}   error", "", "ms", "GB/s");
    for (name, g) in cases {
        let rows = (g.n + g.pair.map_or(0, |_| g.n)) as usize;
        let k = g.k as usize;
        let weights: Vec<f32> = (0..rows * k).map(|_| rng.unit() * 0.05).collect();
        let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
        let old: Vec<f32> = (0..g.n as usize).map(|_| rng.unit()).collect();
        let (wb, xb) = (gpu.buffer(rows as u64 * k as u64 * 2)?, gpu.buffer(k as u64 * 2)?);
        let ob = gpu.buffer(g.n as u64 * g.out.bytes() as u64)?;
        gpu.upload(&wb, 0, &bf16s(&weights))?;
        gpu.upload(&xb, 0, &bf16s(&x))?;
        let old_bytes = if g.out == Elem::F32 { old.iter().flat_map(|v| v.to_le_bytes()).collect() } else { bf16s(&old) };
        gpu.upload(&ob, 0, &old_bytes)?;
        let pipeline = gpu.pipeline(&g.kernel())?;
        let steps = [Step { pipeline: &pipeline, buffers: &[&wb, &xb, &ob], groups: g.groups(), offsets: &[] }];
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
        let dot = |r: usize| -> f64 { (0..k).map(|c| round(weights[r * k + c]) * round(x[c])).sum() };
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
        for b in [wb, xb, ob] {
            gpu.free(b);
        }
    }
    Ok(())
}
