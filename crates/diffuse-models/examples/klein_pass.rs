//! One whole pass of FLUX.2 Klein 4B's transformer, from the model's own weight file, against the reference
//! implementation: `cargo run --release -p diffuse-models --example klein_pass -- <weights.safetensors>
//! <reference.safetensors> [--reps 3] [--threads 8] [--direct]`.
//!
//! The reference file is written by the published model's code under PyTorch (`scripts/reference/klein_pass.py`):
//! seeded latents and prompt states, the tokens' places, a timestep, the predicted velocity in bf16 as the
//! reference computes it, and the same pass in f32. This loads the model on the card, runs the pass, and says how
//! far each result is from the f32 one, then times it. It loads the GPU for several seconds and holds 8 GB of
//! its memory: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::{Klein, SingleBlock, from_bf16};
use diffuse_spirv::plan::Kind;
use diffuse_vk::Gpu;
use diffuse_weights::{ReadOptions, ReadReport, WeightFile};

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The root mean square of `a - b`, and the largest difference.
fn apart(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut sq, mut worst) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64 - *y as f64).abs();
        sq += d * d;
        worst = worst.max(d);
    }
    ((sq / a.len() as f64).sqrt(), worst)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let number =
        |name: &str, default: u32| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default);
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 2, "give the model's weight file, then the reference file");
    let reps = number("--reps", 3);
    // `--direct` reads the weights past the system's file cache (for a file read for the first time).
    let weights = if args.iter().any(|a| a == "--direct") { WeightFile::open_unbuffered(paths[0])? } else { WeightFile::open(paths[0])? };
    let threads = number("--threads", 8) as usize;
    let reference = WeightFile::open(paths[1])?;

    // The reference's inputs say how many tokens.
    let (x, ctx) =
        (reference.get("x").context("the reference file has no latents")?, reference.get("ctx").context("the reference file has no prompt states")?);
    ensure!(
        x.shape.len() == 2 && x.shape[1] == Klein::LATENT as u64 && ctx.shape.len() == 2 && ctx.shape[1] == Klein::CONTEXT as u64,
        "the reference's inputs are not Klein's"
    );
    let (img, txt) = (x.shape[0] as u32, ctx.shape[0] as u32);

    // Every attention's scores stay under a bound its learnt scales give: under 70, the softmax needs no largest score.
    let mut bound = 0f32;
    for (queries, keys) in Klein::attention_scales() {
        let all =
            |names: &[String]| -> Result<Vec<f32>> { Ok(names.iter().map(|n| weights.bytes(n).map(bf16s)).collect::<Result<Vec<_>>>()?.concat()) };
        bound = bound.max(SingleBlock::klein(128, false).score_bound(&all(&queries)?, &all(&keys)?));
    }
    let model = Klein { txt, img, bounded: bound < SingleBlock::BOUNDED_UNDER };
    let plan = model.plan();
    let flops = plan.flops();
    let (held, written, given) = (plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output), plan.bytes(Kind::Input));

    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    println!("FLUX.2 Klein 4B, {txt} text + {img} image tokens: {:.1} TFLOP of products a pass; scores under {bound:.1}", flops / 1e12);
    println!("{} kernels compiled for {} runs a pass", plan.kernels.len(), plan.calls.len());
    println!("memory: {} MB of weights, {} MB of inputs, {} MB written (the result among it)", held >> 20, given >> 20, written >> 20);
    let loaded = gpu.load(plan)?;
    println!("buffers: {:.2} s; kernels: {:.2} s", loaded.allocating.as_secs_f64(), loaded.compiling.as_secs_f64());

    let result = (|| -> Result<()> {
        let loading = std::time::Instant::now();
        // The weights go from the file to memory the card copies from, read by several threads, half a gigabyte
        // at a time.
        let names: Vec<&str> = loaded.plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.name.as_str()).collect();
        let mut places = Vec::with_capacity(names.len());
        for (name, space) in names.iter().zip(loaded.plan.buffers.iter().filter(|b| b.kind == Kind::Weight)) {
            let tensor = weights.get(name).with_context(|| format!("the weight file has no {name}"))?;
            ensure!(tensor.len == space.bytes, "{name} holds {} bytes in the file, the model expects {}", tensor.len, space.bytes);
            places.push(tensor.offset);
        }
        let (mut report, mut reading) = (ReadReport::default(), 0.0);
        gpu.fill_many(&loaded, &names, 512 << 20, |batch| {
            let start = std::time::Instant::now();
            let jobs = batch.iter_mut().map(|(i, bytes)| (places[*i], &mut **bytes)).collect();
            report += weights.read_many(jobs, &ReadOptions { threads, ..ReadOptions::default() })?;
            reading += start.elapsed().as_secs_f64();
            Ok(())
        })?;
        let took = loading.elapsed().as_secs_f64();
        let how = if report.cached == report.total() { "through the system's cache" } else { "past the system's cache" };
        println!(
            "weights to the card: {took:.2} s ({:.1} GB/s; {reading:.2} s of it reading the file {how} by {threads} threads)",
            report.total() as f64 / took / 1e9
        );
        let timestep = f32s(reference.bytes("timestep")?)[0];
        let vec = Klein::vec(timestep, weights.bytes("time_in.in_layer.weight")?, weights.bytes("time_in.out_layer.weight")?);
        let places: Vec<[f32; 4]> = f32s(reference.bytes("places")?).as_chunks::<4>().0.to_vec();
        ensure!(places.len() == (txt + img) as usize, "the reference has {} places for {} tokens", places.len(), txt + img);
        let turns: Vec<u8> = Klein::turns(&places).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&loaded, "latents", reference.bytes("x")?)?;
        gpu.fill(&loaded, "context", reference.bytes("ctx")?)?;
        gpu.fill(&loaded, "vec", &vec)?;
        gpu.fill(&loaded, "turns", &turns)?;

        let all = 0..loaded.plan.calls.len();
        gpu.run_plan(&loaded, all.clone(), 1)?;
        let ours = bf16s(&gpu.read(&loaded, "prediction")?);
        let theirs = bf16s(reference.bytes("out")?);
        let exact = f32s(reference.bytes("exact")?);
        ensure!(ours.len() == exact.len() && theirs.len() == exact.len(), "the reference's results are not the pass's size");
        let size = (exact.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
        let ((us, us_worst), (them, them_worst), (between, _)) = (apart(&ours, &exact), apart(&theirs, &exact), apart(&ours, &theirs));
        // The timestep's vector is computed here on the CPU: how far from the reference's, before its `silu`.
        let their_vec: Vec<f32> = bf16s(reference.bytes("vec")?).iter().map(|v| v / (1.0 + (-v).exp())).collect();
        let (vec_apart, _) = apart(&bf16s(&vec)[..their_vec.len()], &their_vec);
        println!("the timestep's vector against the reference's: {vec_apart:.5}");
        println!("the predicted velocity, of rms {size:.4}, against the same pass in f32:");
        println!("  diffuse-rs      error {us:.5} (worst {us_worst:.4})");
        println!("  PyTorch, bf16   error {them:.5} (worst {them_worst:.4})");
        println!("  diffuse-rs against PyTorch: {between:.5}");
        println!("{}", if us.is_finite() && us < 0.05 * size && us <= 1.5 * them { "right" } else { "WRONG" });

        // Settled: the median of five runs after two seconds of the same work.
        let run = |calls: std::ops::Range<usize>| -> Result<f64> { Ok(gpu.run_plan(&loaded, calls, reps)?.as_secs_f64() * 1e3 / reps as f64) };
        let start = std::time::Instant::now();
        while start.elapsed().as_secs_f64() < 2.0 {
            run(all.clone())?;
        }
        let mut times = (0..5).map(|_| run(all.clone())).collect::<Result<Vec<f64>>>()?;
        times.sort_by(f64::total_cmp);
        println!("the pass: {:.2} ms settled ({:.0} TFLOPS)", times[2], flops / (times[2] * 1e-3) / 1e12);
        // Its parts, each run alone (the least of three): they overwrite the tokens, which no longer matters.
        let double = 6 + 15 * Klein::DOUBLE as usize;
        for (name, calls) in [
            ("modulations and embeddings", 0..6),
            ("two-stream blocks", 6..double),
            ("single-stream blocks", double..all.end - 2),
            ("last layer", all.end - 2..all.end),
        ] {
            let count = calls.len();
            let mut least = f64::INFINITY;
            for _ in 0..3 {
                least = least.min(run(calls.clone())?);
            }
            println!("  {name:<28}{least:>8.2} ms in {count} runs");
        }
        Ok(())
    })();
    gpu.unload(loaded);
    result
}
