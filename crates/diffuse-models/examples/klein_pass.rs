//! One whole pass of FLUX.2 Klein 4B's transformer, from the model's own weight file, against the reference
//! implementation: `cargo run --release -p diffuse-models --example klein_pass -- <weights.safetensors>
//! <reference.safetensors> [--reps 3] [--threads 8] [--direct] [--kinds] [--f8] [--i8] [--int8-scores]` (`--kinds`:
//! every call timed alone, by kind; `--f8`: the blocks' large products in 8-bit floats, on NVIDIA's cards from Ada
//! on; `--i8`: in 8-bit integers, from Ampere on, and the attentions' scores too; `--int8-scores`: the scores alone).
//!
//! The reference file is written by the published model's code under PyTorch (`scripts/reference/klein_pass.py`):
//! seeded latents and prompt states, the tokens' places, a timestep, the predicted velocity in bf16 as the
//! reference computes it, and the same pass in f32. This loads the model on the card, runs the pass, and says how
//! far each result is from the f32 one, then times it. It loads the GPU for several seconds and holds 8 GB of
//! its memory: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::{Klein, Products, SingleBlock, from_bf16};
use diffuse_models::load;
use diffuse_spirv::plan::Kind;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;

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
    let flag = |name: &str| args.iter().any(|a| a == name);
    let kinds = flag("--kinds");
    let products = if flag("--i8") {
        Products::I8
    } else if flag("--f8") {
        Products::F8
    } else {
        Products::Bf16
    };
    let (f8, eight) = (products.f8(), products.eight());
    // `--int8-scores`: the attentions' scores from queries and keys in bytes, as `--i8` has them.
    let int8_scores = products.int8_scores() || flag("--int8-scores");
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
    let model = Klein { txt, img, refs: 0, batch: 1, bounded: bound < SingleBlock::BOUNDED_UNDER, sampling: None, f8, eight, int8_scores };
    // Opened first: the products' walks are written for this card as the plan is made (`Gpu::rolled_walks`).
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let plan = model.plan();
    let flops = plan.flops();
    let (held, written, given) = (plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output), plan.bytes(Kind::Input));

    println!("FLUX.2 Klein 4B, {txt} text + {img} image tokens: {:.1} TFLOP of products a pass; scores under {bound:.1}", flops / 1e12);
    println!("{} kernels compiled for {} runs a pass", plan.kernels.len(), plan.calls.len());
    println!("memory: {} MB of weights, {} MB of inputs, {} MB written (the result among it)", held >> 20, given >> 20, written >> 20);
    let loaded = gpu.load(plan)?;
    println!("buffers: {:.2} s; kernels: {:.2} s", loaded.allocating.as_secs_f64(), loaded.compiling.as_secs_f64());

    let result = (|| -> Result<()> {
        println!("weights to the card: {}", load::weights(&gpu, &loaded, &weights, threads)?);
        if f8 {
            let (bytes, packed) = load::packed_f8(&gpu, &loaded, std::slice::from_ref(&weights), eight, threads)?;
            println!(
                "8-bit weights: {} MB, read {:.2} s, packed {:.2} s, sent {:.2} s",
                bytes >> 20,
                packed.reading.as_secs_f64(),
                packed.packing.as_secs_f64(),
                packed.sending.as_secs_f64()
            );
        }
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
        // (8-bit floats are approximate: their error is said, not judged against bf16's.)
        if f8 {
            println!("8-bit floats: {:.1} times bf16's error", us / them);
        } else {
            println!("{}", if us.is_finite() && us < 0.05 * size && us <= 1.5 * them { "right" } else { "WRONG" });
        }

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
        if kinds {
            // Every call alone (the least of three), summed by kind: where a pass's time goes. A call alone pays its
            // own dispatch and barrier, so the sum is a little more than the pass.
            let mut sums: std::collections::BTreeMap<String, (f64, f64, usize)> = Default::default();
            for i in all.clone() {
                let call = &loaded.plan.calls[i];
                let mut least = f64::INFINITY;
                for _ in 0..3 {
                    least = least.min(run(i..i + 1)?);
                }
                // The kind: what the label says after the block's name, without the pass's number.
                let what = call.label.rsplit(": ").next().unwrap_or(&call.label).split(", pass").next().unwrap_or("").to_string();
                let kind = if call.label.ends_with(": attention") || what.starts_with("attention,") || what == "attention" {
                    "attention".to_string()
                } else if call.flops > 0.0 {
                    format!("product: {what}")
                } else {
                    format!("other: {what}")
                };
                let entry = sums.entry(kind).or_default();
                *entry = (entry.0 + least, entry.1 + call.flops, entry.2 + 1);
            }
            let total: f64 = sums.values().map(|v| v.0).sum();
            println!("every call alone, by kind ({total:.2} ms in all):");
            let mut rows: Vec<_> = sums.into_iter().collect();
            rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            for (kind, (ms, flops, count)) in rows {
                let rate = if flops > 0.0 { format!("{:.0} TFLOPS", flops / (ms * 1e-3) / 1e12) } else { String::new() };
                println!("  {kind:<52}{ms:>8.2} ms {:>5.1} % in {count:>3} calls {rate}", 100.0 * ms / total);
            }
        }
        Ok(())
    })();
    gpu.unload(loaded);
    result
}
