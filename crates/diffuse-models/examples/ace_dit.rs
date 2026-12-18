//! ACE Music V1 Flash's DiT and text encoders on the card against the makers' code ("ACE Music",
//! https://acemusic.ai): `cargo run --release -p diffuse-models --example ace_dit -- <dit/weights.safetensors>
//! <reference.safetensors> [--threads 8] [--parts] [--no-window]`.
//!
//! The reference file is written by `scripts/reference/ace_dit_ref.py`: a condition's token ids, the two text
//! encoders' states, one pass of the DiT at t = 0.6 and a whole window sampled (32 passes), each in bf16 (as the
//! makers run it on a GPU) and in f32. Both sides are judged against f32: the encoders from the same ids, the pass
//! from the reference's bf16 states (so that it is the DiT's error alone), the window from ours and the
//! reference's noise. Then a pass is timed settled; `--parts` times each kind of run alone.
//! It loads the GPU fully for seconds: not for a machine whose GPU drives a display.

use anyhow::{Result, ensure};
use diffuse_models::ace_dit::{self, AceDit, AceText, Encoder, Tower};
use diffuse_models::flux2::to_bf16;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)).collect()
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
    let threads = args.iter().position(|a| a == "--threads").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(8usize);
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 2, "give the DiT's weights, then the reference file");
    let (file, reference) = (WeightFile::open(paths[0])?, WeightFile::open(paths[1])?);
    let get = |name: &str| -> Result<Vec<f32>> { Ok(f32s(reference.bytes(name)?)) };
    let ids =
        |name: &str| -> Result<Vec<u32>> { Ok(reference.bytes(name)?.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b) as u32).collect()) };
    let tokens = ids("tokens")?;
    let frames = tokens.len() as u32;

    let gpu = Gpu::open()?;
    println!("{} (driver {}; uneven walks rolled: {})", gpu.caps.name, gpu.caps.driver, gpu.caps.rolled_walks);
    let mut right = true;
    let mut judge = |part: &str, ours: &[f32], theirs: &[f32], exact: &[f32]| {
        let ((us, us_worst), (them, them_worst), (between, _)) = (apart(ours, exact), apart(theirs, exact), apart(ours, theirs));
        let ok = us.is_finite() && us <= 1.5 * them.max(1e-6 * rms(exact));
        right &= ok;
        println!(
            "{part}, of rms {:.4}, against f32: diffuse-rs {us:.6} (worst {us_worst:.4}), PyTorch bf16 {them:.6} (worst {them_worst:.4}); apart {between:.6}{}",
            rms(exact),
            if ok { "" } else { "  <- WRONG" }
        );
    };

    // The text encoders, from the reference's ids.
    let mut states = Vec::new();
    for (encoder, name) in [(Encoder::Prompt, "prompt"), (Encoder::Lyric, "lyric")] {
        let ids = ids(&format!("ids.{name}"))?;
        let text = AceText { encoder, tokens: ids.len() as u32 };
        let begun = Instant::now();
        let loaded = text.load(&gpu, &file, threads)?;
        let ready = begun.elapsed();
        gpu.fill(&loaded, "embeddings", &text.embeddings(&file, &ids)?)?;
        let rows = ace_dit::text_rows(text.tokens);
        gpu.fill(&loaded, "turns", &Tower::turns(rows).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        let calls = 0..loaded.plan.calls.len();
        let took = gpu.run_plan(&loaded, calls.clone(), 1)?;
        let out = gpu.read(&loaded, "states")?;
        let ours = bf16s(&out[..ids.len() * 2048]);
        judge(&format!("the {name} encoder's states ({} tokens)", ids.len()), &ours, &get(&format!("{name}.bf16"))?, &get(&format!("{name}.f32"))?);
        println!("  ready in {:.2} s; run in {:.1} ms", ready.as_secs_f64(), took.as_secs_f64() * 1e3);
        states.push((ids.len() as u32, out));
        gpu.unload(loaded);
    }

    // The DiT: one pass from the reference's bf16 states.
    let dit = AceDit { prompt: states[0].0, lyric: states[1].0, frames };
    let begun = Instant::now();
    let loaded = dit.load(&gpu, &file, threads)?;
    let flops: f64 = loaded.plan.calls[AceDit::PREP..].iter().map(|c| c.flops).sum();
    println!(
        "the DiT, {} tokens ({} frames): ready in {:.2} s ({:.2} s compiling); {:.2} TFLOP a pass",
        dit.tokens(),
        frames,
        begun.elapsed().as_secs_f64(),
        loaded.compiling.as_secs_f64(),
        flops / 1e12
    );
    let given = |name: &str, n: u32| -> Result<Vec<u8>> {
        let mut bytes: Vec<u8> = get(name)?.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect();
        bytes.resize((ace_dit::text_rows(n) * 1024 * 2) as usize, 0);
        Ok(bytes)
    };
    let window = |prompt: &[u8], lyric: &[u8]| -> Result<()> {
        gpu.fill(&loaded, "prompt", prompt)?;
        gpu.fill(&loaded, "lyric", lyric)?;
        let rows = dit.tokens().next_multiple_of(128);
        gpu.fill(&loaded, "turns", &Tower::turns(rows).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        gpu.fill(&loaded, "silence", &dit.silence(&file)?)?;
        gpu.fill(&loaded, "music", &ace_dit::rows_of(&file, "model.embeddings.ace_music_token_embed.weight", &tokens)?)?;
        gpu.fill(&loaded, "tail", &dit.tail(&file, 0)?)?;
        gpu.run_plan(&loaded, 0..AceDit::PREP, 1)?;
        Ok(())
    };
    window(&given("prompt.bf16", dit.prompt)?, &given("lyric.bf16", dit.lyric)?)?;
    let value: Vec<u8> = get("value")?.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect();
    gpu.fill(&loaded, "value", &value)?;
    gpu.fill(&loaded, "time", &AceDit::time(&file, 0.6)?)?;
    let pass = AceDit::PREP..loaded.plan.calls.len();
    gpu.run_plan(&loaded, pass.clone(), 1)?;
    let velocity = f32s(&gpu.read(&loaded, "velocity")?);
    judge("a pass at t = 0.6", &velocity, &get("pass.bf16")?, &get("pass.f32")?);

    // Settled: 2 s of passes, then the median of five.
    let begun = Instant::now();
    while begun.elapsed().as_secs_f64() < 2.0 {
        gpu.run_plan(&loaded, pass.clone(), 1)?;
    }
    let mut times: Vec<f64> = (0..5).map(|_| gpu.run_plan(&loaded, pass.clone(), 1).map(|d| d.as_secs_f64() * 1e3)).collect::<Result<_>>()?;
    times.sort_by(f64::total_cmp);
    println!("a pass, settled: {:.1} ms on the card ({:.0} TFLOPS)", times[2], flops / (times[2] * 1e-3) / 1e12);

    // The request's texts and their tokens, made here, against the makers'.
    {
        let condition = ace_dit::Condition {
            caption: "An upbeat synth-pop song with bright female vocals, punchy drums and a warm analog bass line.".into(),
            lyrics: "[verse]\nCity lights are calling out my name\nEvery corner hums a different flame\n\n[chorus]\nWe run, we run into the night\nHolding on, holding on so tight".into(),
            seconds: 30.0,
            bpm: Some("120".into()),
            time_signature: Some("4".into()),
            key: Some("C major".into()),
            language: Some("en".into()),
        };
        let folder = std::path::Path::new(paths[0].as_str()).parent().unwrap().join("tokenizer");
        let tokenizer =
            diffuse_text::Tokenizer::from_files(&folder.join("vocab.json"), &folder.join("merges.txt"), &folder.join("tokenizer_config.json"))?;
        let (prompt, lyric) = condition.texts();
        for (name, text, limit) in [("prompt", prompt, 512), ("lyric", lyric, 2048)] {
            let mut ours = tokenizer.encode(&text);
            ours.truncate(limit);
            let theirs: Vec<u32> =
                reference.bytes(&format!("ids.{name}"))?.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as u32).collect();
            println!(
                "the {name}'s tokens: {} here, {} the makers'; {}",
                ours.len(),
                theirs.len(),
                if ours == theirs { "the same" } else { "DIFFERENT" }
            );
            anyhow::ensure!(ours == theirs, "the {name}'s tokens are not the makers': {ours:?} against {theirs:?}");
        }
    }
    // The makers' seeded noise, made here, against theirs.
    {
        let theirs = get("noise")?;
        let ours = ace_dit::seeded_noise(768, 5);
        let ours = &ours[..theirs.len()];
        let worst = ours.iter().zip(&theirs).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let same = ours.iter().zip(&theirs).filter(|(a, b)| a == b).count();
        println!("the seeded noise: {same} of {} numbers the same as the makers', the worst {worst:.2e} apart", theirs.len());
        anyhow::ensure!(worst < 1e-4, "the seeded noise is not the makers'");
    }
    // A whole window from our own states and the reference's noise.
    if !args.iter().any(|a| a == "--no-window") {
        let begun = Instant::now();
        let ours = |i: usize| -> Vec<u8> {
            let (n, bytes) = &states[i];
            let mut b = bytes[..(*n as usize * 2048)].to_vec();
            b.resize((ace_dit::text_rows(*n) * 1024 * 2) as usize, 0);
            b
        };
        window(&ours(0), &ours(1))?;
        let passes = ace_dit::midpoint_passes(16);
        let time_rows: Vec<Vec<u8>> = passes.iter().map(|t| AceDit::time(&file, *t)).collect::<Result<_>>()?;
        let prepared = begun.elapsed();
        let begun = Instant::now();
        let sampled = ace_dit::sample(&gpu, &loaded, &get("noise")?, 16, &time_rows)?;
        let took = begun.elapsed();
        judge("a window of 32 passes", &sampled, &get("window.bf16")?, &get("window.f32")?);
        println!("  the window sampled in {:.0} ms (its rows prepared in {:.0} ms)", took.as_secs_f64() * 1e3, prepared.as_secs_f64() * 1e3);
    }
    println!("{}", if right { "right" } else { "WRONG" });

    if args.iter().any(|a| a == "--parts") {
        let mut sums: Vec<(String, f64, f64, u32)> = Vec::new();
        for i in pass {
            let call = &loaded.plan.calls[i];
            let mut least = f64::MAX;
            for _ in 0..3 {
                least = least.min(gpu.run_plan(&loaded, i..i + 1, 3)?.as_secs_f64() * 1e3 / 3.0);
            }
            let key = call.label.split(": ").nth(1).unwrap_or(&call.label).to_string();
            let key = format!("{key} {:?}", call.groups);
            match sums.iter_mut().find(|s| s.0 == key) {
                Some(sum) => (sum.1, sum.2, sum.3) = (sum.1 + least, sum.2 + call.flops, sum.3 + 1),
                None => sums.push((key, least, call.flops, 1)),
            }
        }
        sums.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("runs alone, {:.1} ms in all:", sums.iter().map(|s| s.1).sum::<f64>());
        for (key, ms, flops, runs) in sums.iter().filter(|s| s.1 >= 0.2) {
            println!("  {ms:>8.2} ms {:>4.0} TFLOPS {runs:>3} runs  {key}", flops / (ms * 1e-3) / 1e12);
        }
    }
    Ok(())
}
