//! One whole pass of FLUX 3 Image Klein's transformer, or a whole sampling where the reference file holds one, from
//! a weight file in the published layout, against the reference implementation: `cargo run --release -p diffuse-models --example klein3_pass --
//! <weights.safetensors> <reference.safetensors> [--reps 3] [--threads 8] [--parts]`.
//!
//! The reference file is written by the published model's code under PyTorch (`scripts/reference/klein3_pass.py`):
//! seeded latents and prompt states, a timestep (and where the step lands, for a model distilled to jump), the
//! predicted velocity in bf16 as the reference computes it, and the same pass in f32; or, written by its `sample`,
//! the noise, the schedule and the final latents of the published sampling loop in bf16 and in f32. This loads the model on the
//! card, runs the pass, says how far each result is from the f32 one, then times it. It loads the GPU for several
//! seconds and holds 11 GB of its memory: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::{self, SingleBlock, from_bf16, to_bf16};
use diffuse_models::flux3::{Klein3, Times};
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
fn apart_of(a: &[f32], b: &[f32]) -> (f64, f64) {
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
    let (reps, threads) = (number("--reps", 3), number("--threads", 8) as usize);
    let (weights, reference) = (WeightFile::open(paths[0])?, WeightFile::open(paths[1])?);
    let meta = |name: &str| -> Result<u32> {
        Ok(reference.metadata().get(name).with_context(|| format!("the reference file does not say its {name}"))?.parse()?)
    };
    let (side, txt, passes) = (meta("side")?, meta("txt")?, meta("passes")?);
    let img = side * side;
    // A sampling's schedule, where the reference file holds one.
    let schedule: Vec<f64> = match reference.get("schedule") {
        Some(_) => reference.bytes("schedule")?.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect(),
        None => Vec::new(),
    };
    let steps = schedule.len().saturating_sub(1) as u32;

    // Every attention's scores stay under a bound its learnt scales give: under 70, the softmax needs no largest score.
    let mut bound = 0f32;
    for block in Klein3::blocks() {
        let (_, _, scales) = Klein3::block_weights(&block);
        let (queries, keys) = (bf16s(weights.bytes(&scales[0])?), bf16s(weights.bytes(&scales[1])?));
        bound = bound.max(SingleBlock::klein(128, false).score_bound(&queries, &keys));
    }
    let model = Klein3 { txt, img, batch: passes, bounded: bound < SingleBlock::BOUNDED_UNDER, sampling: (steps > 0).then_some(steps) };
    // Opened first: the products' walks are written for this card as the plan is made (`Gpu::rolled_walks`).
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let plan = model.plan();
    let flops = plan.flops();
    let (held, written, given) = (plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output), plan.bytes(Kind::Input));

    println!(
        "FLUX 3 Image Klein, {passes} passes of {txt} text + {img} image tokens: {:.1} TFLOP of products; scores under {bound:.1}",
        flops / 1e12
    );
    println!("{} kernels compiled for {} runs", plan.kernels.len(), plan.calls.len());
    println!("memory: {} MB of weights, {} MB of inputs, {} MB written (the result among it)", held >> 20, given >> 20, written >> 20);
    let loaded = gpu.load(plan)?;
    println!("buffers: {:.2} s; kernels: {:.2} s", loaded.allocating.as_secs_f64(), loaded.compiling.as_secs_f64());

    let result = (|| -> Result<()> {
        println!("weights to the card: {}", load::weights(&gpu, &loaded, &weights, threads)?);
        let layers = |name: &str| -> Result<[&[u8]; 2]> {
            Ok([weights.bytes(&format!("{name}.in_layer.weight"))?, weights.bytes(&format!("{name}.out_layer.weight"))?])
        };
        let jump = if weights.get("ref_time_in.in_layer.weight").is_some() { Some(layers("ref_time_in")?) } else { None };
        let times = Times::new(layers("time_in")?, jump);
        println!("{}", if times.jumps() { "a model distilled to jump: its steps say where they land" } else { "a base model" });
        let turns: Vec<u8> = Klein3::turns(&Klein3::places(side, side, txt)).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&loaded, "context", reference.bytes("ctx")?)?;
        gpu.fill(&loaded, "turns", &turns)?;
        let all = 0..loaded.plan.calls.len();

        // A sampling: every step's vectors and its row given once, then the plan run once a step.
        if steps > 0 {
            let number = |name: &str| -> Result<f64> { Ok(reference.metadata().get(name).with_context(|| format!("no {name}"))?.parse()?) };
            let (guidance, alpha) = (number("guidance")? as f32, number("alpha")?);
            let own = Klein3::schedule(steps, alpha);
            let apart = schedule.iter().zip(&own).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            println!(
                "{steps} steps at alpha {alpha}, guidance {guidance}: the engine's schedule is within {apart:.1e} of the reference's (used here)"
            );
            let vecs: Vec<u8> = schedule.windows(2).flat_map(|pair| times.vec(pair[0] as f32, pair[1] as f32)).collect();
            gpu.fill(&loaded, "vec", &vecs)?;
            gpu.fill(&loaded, "steps", &flux2::Klein::steps(&schedule, guidance))?;
            let noise = f32s(reference.bytes("x")?);
            let sample = || -> Result<(Vec<f32>, f64)> {
                gpu.fill(&loaded, "state", &noise.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                gpu.fill(&loaded, "latents", &noise.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
                let start = std::time::Instant::now();
                for step in 0..steps as u64 {
                    let shifts = [("vec", step * Klein3::VEC_STEP), ("steps", step * Klein3::STEP_ROW)];
                    gpu.run_plan_shifted(&loaded, all.clone(), 1, &shifts)?;
                }
                Ok((f32s(&gpu.read(&loaded, "state")?), start.elapsed().as_secs_f64()))
            };
            let (ours, first) = sample()?;
            let (again, second) = sample()?;
            let (theirs, exact) = (f32s(reference.bytes("out")?), f32s(reference.bytes("exact")?));
            ensure!(ours.len() == exact.len() && theirs.len() == exact.len(), "the reference's latents are not the sampling's size");
            let size = (exact.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
            let ((us, _), (them, _), (between, _)) = (apart_of(&ours, &exact), apart_of(&theirs, &exact), apart_of(&ours, &theirs));
            println!(
                "the sampling: {first:.2} s, {:.1} ms a step; a second: {second:.2} s, {:.1} ms a step",
                first * 1e3 / steps as f64,
                second * 1e3 / steps as f64
            );
            println!("the final latents, of rms {size:.4}, against the same sampling in f32:");
            println!("  diffuse-rs      error {us:.5}");
            println!("  PyTorch, bf16   error {them:.5}");
            println!(
                "  diffuse-rs against PyTorch: {between:.5}; the second sampling's latents are {}",
                if ours == again { "the same" } else { "others" }
            );
            println!("{}", if us.is_finite() && us < 0.5 * size && us <= 1.25 * them && ours == again { "right" } else { "WRONG" });
            return Ok(());
        }

        let (timestep, lands) = (f32s(reference.bytes("timestep")?)[0], f32s(reference.bytes("lands")?)[0]);
        gpu.fill(&loaded, "latents", reference.bytes("x")?)?;
        gpu.fill(&loaded, "vec", &times.vec(timestep, lands))?;

        gpu.run_plan(&loaded, all.clone(), 1)?;
        let ours = bf16s(&gpu.read(&loaded, "prediction")?);
        let theirs = bf16s(reference.bytes("out")?);
        let exact = f32s(reference.bytes("exact")?);
        ensure!(ours.len() == exact.len() && theirs.len() == exact.len(), "the reference's results are not the pass's size");
        let size = (exact.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
        let ((us, us_worst), (them, them_worst), (between, _)) = (apart_of(&ours, &exact), apart_of(&theirs, &exact), apart_of(&ours, &theirs));
        println!("the predicted velocity, of rms {size:.4}, against the same pass in f32:");
        println!("  diffuse-rs      error {us:.5} (worst {us_worst:.4})");
        println!("  PyTorch, bf16   error {them:.5} (worst {them_worst:.4})");
        println!("  diffuse-rs against PyTorch: {between:.5}");
        println!("{}", if us.is_finite() && us < 0.05 * size && us <= 1.5 * them { "right" } else { "WRONG" });

        // Settled: the median of five runs after two seconds of the same work.
        let run = || -> Result<f64> { Ok(gpu.run_plan(&loaded, all.clone(), reps)?.as_secs_f64() * 1e3 / reps as f64) };
        let start = std::time::Instant::now();
        while start.elapsed().as_secs_f64() < 2.0 {
            run()?;
        }
        let mut times = (0..5).map(|_| run()).collect::<Result<Vec<f64>>>()?;
        times.sort_by(f64::total_cmp);
        println!("the pass: {:.2} ms settled ({:.0} TFLOPS)", times[2], flops / (times[2] * 1e-3) / 1e12);

        // Where the time goes: every run alone (the least of three), summed over the runs of the same kernel at
        // the same size. The runs alone add up to more than the pass: each is a submission of its own.
        if args.iter().any(|a| a == "--parts") {
            let mut sums: Vec<(String, f64, f64, u32)> = Vec::new();
            for i in all.clone() {
                let call = &loaded.plan.calls[i];
                let mut least = f64::MAX;
                for _ in 0..3 {
                    least = least.min(gpu.run_plan(&loaded, i..i + 1, reps)?.as_secs_f64() * 1e3 / reps as f64);
                }
                let name: String = call.label.chars().filter(|c| !c.is_ascii_digit()).collect();
                let key = format!("{} {:?}", name.trim_start_matches([' ', ':']), call.groups);
                match sums.iter_mut().find(|s| s.0 == key) {
                    Some(sum) => (sum.1, sum.2, sum.3) = (sum.1 + least, sum.2 + call.flops, sum.3 + 1),
                    None => sums.push((key, least, call.flops, 1)),
                }
            }
            sums.sort_by(|a, b| b.1.total_cmp(&a.1));
            println!("every run alone, {:.1} ms in all:", sums.iter().map(|s| s.1).sum::<f64>());
            for (key, ms, flops, runs) in sums.iter().filter(|s| s.1 >= 0.5) {
                println!("  {ms:>8.2} ms {:>4.0} TFLOPS {runs:>3} runs  {key}", flops / (ms * 1e-3) / 1e12);
            }
        }
        Ok(())
    })();
    gpu.unload(loaded);
    result
}
