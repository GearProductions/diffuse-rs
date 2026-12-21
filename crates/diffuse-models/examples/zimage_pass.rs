//! Z-Image's transformer on the card against diffusers' own: a guided pass (the empty prompt's and a prompt's), or
//! a whole guided sampling, as the reference file holds:
//! `cargo run --release -p diffuse-models --example zimage_pass -- <transformer shards...> <reference.safetensors>
//! [--reps 3] [--threads 8] [--i8 | --f8]` (`--i8`: the blocks' large products and the attentions' scores in 8-bit
//! integers, from Ampere on, `--bf16-scores` keeping the scores in bf16; `--f8`: the products in 8-bit floats, from Ada
//! on; their error is said, and judged against 8 times bf16's).
//!
//! The reference file is written by `scripts/reference/zimage_ref.py`: the latents, the two prompts' states, and
//! the result in bf16 as diffusers computes it and in f32. The weight files are the transformer's shards (the
//! reference file is the last file given). It holds 12 GB of the card's memory and loads it for seconds: not for a
//! machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::{Products, SingleBlock, from_bf16, to_bf16};
use diffuse_models::load;
use diffuse_models::zimage::{TimeEmbed, ZImage};
use diffuse_spirv::plan::Kind;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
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

fn rms(a: &[f32]) -> f64 {
    (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let number =
        |name: &str, default: u32| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default);
    let (reps, threads) = (number("--reps", 3), number("--threads", 8) as usize);
    let flag = |name: &str| args.iter().any(|a| a == name);
    let products = if flag("--i8") {
        Products::I8
    } else if flag("--f8") {
        Products::F8
    } else {
        Products::Bf16
    };
    let mut paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() >= 2, "give the transformer's weight files, then the reference file");
    let reference = WeightFile::open(paths.pop().unwrap())?;
    let files = paths.iter().map(WeightFile::open).collect::<Result<Vec<_>>>()?;
    let tensor = |name: &str| -> Result<&[u8]> {
        files.iter().find_map(|f| f.get(name).map(|_| f.bytes(name))).with_context(|| format!("no weight file has {name}"))?
    };
    let meta = |name: &str| -> Result<String> {
        Ok(reference.metadata().get(name).with_context(|| format!("the reference does not say its {name}"))?.clone())
    };
    let side: u32 = meta("side")?.parse()?;
    let prompts: Vec<u32> = meta("prompts")?.split(',').map(|v| v.parse()).collect::<Result<_, _>>()?;
    let sampling = meta("mode")? == "sample";
    let sigmas: Vec<f64> = if sampling { f32s(reference.bytes("sigmas")?).into_iter().map(f64::from).collect() } else { Vec::new() };
    let steps = sigmas.len().saturating_sub(1) as u32;
    let (rows, cols) = (side / 2, side / 2);

    // Every attention's scores stay under a bound its learnt scales give: under 70, the softmax needs no largest score.
    let mut bound = 0f32;
    for (block, _) in ZImage::blocks() {
        let (q, k) = (bf16s(tensor(&format!("{block}.attention.norm_q.weight"))?), bf16s(tensor(&format!("{block}.attention.norm_k.weight"))?));
        bound = bound.max(SingleBlock::klein(128, false).score_bound(&q, &k));
    }
    // Opened first: the products' walks are written for this card as the plan is made (`Gpu::rolled_walks`), and
    // whether it has 8-bit floats says how the MLP's second layer is held with integer products.
    let gpu = Gpu::open()?;
    let z = ZImage {
        control: None,
        prompts: [prompts[0], prompts[1]],
        img: rows * cols,
        batch: 2,
        bounded: bound < SingleBlock::BOUNDED_UNDER,
        sampling: sampling.then_some(steps),
        products,
        int8_scores: products.int8_scores() && !flag("--bf16-scores"),
        second_layer: products.outliers(gpu.caps.coop_f8),
    };
    println!("{} (driver {}; uneven walks rolled: {})", gpu.caps.name, gpu.caps.driver, gpu.caps.rolled_walks);
    let plan = z.plan();
    let flops = plan.flops();
    let prompt_calls = ZImage::prompt_calls(&plan);
    let held = plan.bytes(Kind::Weight) + if products.f8() { plan.bytes(Kind::Input) } else { 0 };
    let written = plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output);

    println!(
        "Z-Image, 2 passes of {} image tokens and prompts of {} and {} tokens: {:.1} TFLOP of products a step; scores under {bound:.1}",
        z.img,
        prompts[0],
        prompts[1],
        flops / 1e12
    );
    println!("{} kernels compiled for {} runs ({prompt_calls} of them once a prompt)", plan.kernels.len(), plan.calls.len());
    println!(
        "products: {products:?} (the MLP's second layer {:?}), scores from bytes: {}; memory: {} MB of weights, {} MB written",
        z.second_layer,
        z.int8_scores,
        held >> 20,
        written >> 20
    );
    let loaded = gpu.load(plan)?;
    println!("buffers: {:.2} s; kernels: {:.2} s", loaded.allocating.as_secs_f64(), loaded.compiling.as_secs_f64());

    let result = (|| -> Result<()> {
        println!("weights to the card: {}", load::weights_from(&gpu, &loaded, &files, threads)?);
        if products.f8() {
            let (bytes, packed) = load::packed_f8(&gpu, &loaded, &files, products.eight(), threads)?;
            println!("8-bit weights: {} MB packed on the card ({packed:?})", bytes >> 20);
        }
        let time = TimeEmbed::new(
            [tensor("t_embedder.mlp.0.weight")?, tensor("t_embedder.mlp.0.bias")?],
            [tensor("t_embedder.mlp.2.weight")?, tensor("t_embedder.mlp.2.bias")?],
        );
        let (turns, prompt_turns) = z.turns(rows, cols);
        let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        gpu.fill(&loaded, "turns", &floats(&turns))?;
        gpu.fill(&loaded, "prompt.turns", &floats(&prompt_turns))?;
        gpu.fill(&loaded, "limits", &z.limits())?;
        gpu.fill(&loaded, "pads", &z.pads(tensor("cap_pad_token")?))?;
        gpu.fill(&loaded, "context", &z.context(&[reference.bytes("cap.0")?, reference.bytes("cap.1")?]))?;
        let x = ZImage::pack(&f32s(reference.bytes("x")?), side, side);
        let bf = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| to_bf16(*x).to_le_bytes()).collect() };
        gpu.fill(&loaded, "latents", &bf(&x))?;
        let calls = loaded.plan.calls.len();

        if sampling {
            let guidance: f32 = meta("guidance")?.parse()?;
            let own = ZImage::schedule(steps, 6.0);
            let off = sigmas.iter().zip(&own).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            println!("{steps} steps guided at {guidance}: the engine's schedule is within {off:.1e} of the reference's (used here)");
            let vecs: Vec<u8> = sigmas[..steps as usize].iter().flat_map(|s| time.vec(*s as f32)).collect();
            gpu.fill(&loaded, "vec", &vecs)?;
            gpu.fill(&loaded, "steps", &ZImage::steps(&sigmas, guidance))?;
            let sample = || -> Result<(Vec<f32>, f64)> {
                gpu.fill(&loaded, "state", &floats(&x))?;
                gpu.fill(&loaded, "latents", &bf(&x))?;
                let start = std::time::Instant::now();
                gpu.run_plan(&loaded, 0..prompt_calls, 1)?;
                for step in 0..steps as u64 {
                    let shifts = [("vec", step * ZImage::VEC_STEP), ("steps", step * ZImage::STEP_ROW)];
                    gpu.run_plan_shifted(&loaded, prompt_calls..calls, 1, &shifts)?;
                }
                Ok((ZImage::unpack(&f32s(&gpu.read(&loaded, "state")?), side, side), start.elapsed().as_secs_f64()))
            };
            let (ours, first) = sample()?;
            let (again, second) = sample()?;
            let (theirs, exact) = (f32s(reference.bytes("out")?), f32s(reference.bytes("exact")?));
            let ((us, _), (them, _), (between, _)) = (apart(&ours, &exact), apart(&theirs, &exact), apart(&ours, &theirs));
            println!("the sampling: {first:.2} s, {:.1} ms a step; a second: {second:.2} s", first * 1e3 / steps as f64);
            println!("the final latents, of rms {:.4}, against the same sampling in f32:", rms(&exact));
            println!("  diffuse-rs      error {us:.5}");
            println!("  PyTorch, bf16   error {them:.5}");
            println!(
                "  diffuse-rs against PyTorch: {between:.5}; the second sampling's latents are {}",
                if ours == again { "the same" } else { "others" }
            );
            if products.f8() {
                println!("8 bits: {:.1} times bf16's error", us / them);
                println!("{}", if us.is_finite() && us <= 2.0 * them && ours == again { "right" } else { "WRONG" });
            } else {
                println!("{}", if us.is_finite() && us <= 1.25 * them && ours == again { "right" } else { "WRONG" });
            }
            return Ok(());
        }

        let sigma = f32s(reference.bytes("sigma")?)[0];
        gpu.fill(&loaded, "vec", &time.vec(sigma))?;
        gpu.run_plan(&loaded, 0..calls, 1)?;
        let prediction = bf16s(&gpu.read(&loaded, "prediction")?);
        let per = (z.img * ZImage::LATENT) as usize;
        let (mut ours, mut theirs, mut exact) = (Vec::new(), Vec::new(), Vec::new());
        for s in 0..2 {
            ours.extend(ZImage::unpack(&prediction[s * per..(s + 1) * per], side, side));
            theirs.extend(f32s(reference.bytes(&format!("out.{s}"))?));
            exact.extend(f32s(reference.bytes(&format!("exact.{s}"))?));
        }
        let ((us, us_worst), (them, them_worst), (between, _)) = (apart(&ours, &exact), apart(&theirs, &exact), apart(&ours, &theirs));
        let size = rms(&exact);
        println!("the predicted velocities of both passes, of rms {size:.4}, against the same in f32:");
        println!("  diffuse-rs      error {us:.5} (worst {us_worst:.4})");
        println!("  PyTorch, bf16   error {them:.5} (worst {them_worst:.4})");
        println!("  diffuse-rs against PyTorch: {between:.5}");
        // (8 bits are approximate: measured 4 to 6 times bf16's error on this pass, 11 with the MLP's second layer in
        // integers; past 8 times, something is wrong.)
        if products.f8() {
            println!("8 bits: {:.1} times bf16's error", us / them);
            println!("{}", if us.is_finite() && us <= 8.0 * them { "right" } else { "WRONG" });
        } else {
            println!("{}", if us.is_finite() && us < 0.05 * size && us <= 1.5 * them { "right" } else { "WRONG" });
        }

        // Settled: the median of five runs of the step's calls after two seconds of the same work.
        let run = || -> Result<f64> { Ok(gpu.run_plan(&loaded, prompt_calls..calls, reps)?.as_secs_f64() * 1e3 / reps as f64) };
        let start = std::time::Instant::now();
        while start.elapsed().as_secs_f64() < 2.0 {
            run()?;
        }
        let mut times = (0..5).map(|_| run()).collect::<Result<Vec<f64>>>()?;
        times.sort_by(f64::total_cmp);
        println!("a guided pass (the prompts' path apart): {:.2} ms settled ({:.0} TFLOPS)", times[2], flops / (times[2] * 1e-3) / 1e12);
        let prompt = gpu.run_plan(&loaded, 0..prompt_calls, 1)?.as_secs_f64() * 1e3;
        println!("the prompts' path, once a prompt: {prompt:.2} ms");

        // `--parts`: every run alone (the least of three), summed over the runs of the same kernel at the same size.
        if args.iter().any(|a| a == "--parts") {
            let mut sums: Vec<(String, f64, f64, u32)> = Vec::new();
            for i in prompt_calls..calls {
                let call = &loaded.plan.calls[i];
                let mut least = f64::MAX;
                for _ in 0..3 {
                    least = least.min(gpu.run_plan(&loaded, i..i + 1, reps)?.as_secs_f64() * 1e3 / reps as f64);
                }
                let name: String = call.label.chars().filter(|c| !c.is_ascii_digit()).collect();
                let name = name.trim_start_matches(|c: char| c.is_alphabetic() && c != ':' || c == '_' || c == '.');
                let key = format!("{} {:?}", name.trim_start_matches([' ', ':', '.']), call.groups);
                match sums.iter_mut().find(|s| s.0 == key) {
                    Some(sum) => (sum.1, sum.2, sum.3) = (sum.1 + least, sum.2 + call.flops, sum.3 + 1),
                    None => sums.push((key, least, call.flops, 1)),
                }
            }
            sums.sort_by(|a, b| b.1.total_cmp(&a.1));
            println!("every run alone, {:.1} ms in all:", sums.iter().map(|s| s.1).sum::<f64>());
            for (key, ms, flops, runs) in sums.iter().filter(|s| s.1 >= 1.0) {
                println!("  {ms:>8.2} ms {:>4.0} TFLOPS {runs:>3} runs  {key}", flops / (ms * 1e-3) / 1e12);
            }
        }
        Ok(())
    })();
    gpu.unload(loaded);
    result
}
