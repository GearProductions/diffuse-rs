//! ACE Music V1 Flash's language model on the card, checked against the makers' own code
//! (`scripts/reference/ace_lm_ref.py`):
//! `cargo run --release -p diffuse-models --example ace_lm -- <lm folder> <ref.safetensors> [--threads 8]`.
//!
//! The loop's table and the prompts' tokens against the makers'; then the music stage's prompt and the reference's
//! music tokens fed one at a time, the logits after the prompt and after every 16th token judged against the
//! makers' in f32 (right if no further than 1.5 times their bf16 run's distance), over the rows the music stage
//! scores. Then a token's step timed settled, and music tokens drawn as the makers draw them, timed with the CPU's
//! part.

use anyhow::{Result, ensure};
use diffuse_models::ace_lm::{self, AceLm, Head, Rng, Sampling, ids};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let threads = args.iter().position(|a| a == "--threads").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(8usize);
    let folder = Path::new(&args[1]);
    let reference = WeightFile::open(&args[2])?;
    let ids_of =
        |name: &str| -> Result<Vec<u32>> { Ok(reference.bytes(name)?.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as u32).collect()) };
    let floats = |bytes: &[u8]| -> Vec<f32> { bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };

    // The loop's table, made here, against the makers'.
    let theirs: Vec<u16> = reference.bytes("table")?.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let start = Instant::now();
    let ours = ace_lm::loop_table((theirs.len() / ace_lm::WIDTH as usize) as u32);
    let same = ours.iter().zip(&theirs).filter(|(a, b)| a == b).count();
    println!("the loop's table: {same} of {} numbers the same as the makers' ({:.2} s)", theirs.len(), start.elapsed().as_secs_f64());
    ensure!(same as f64 >= 0.999 * theirs.len() as f64, "the loop's table is not the makers'");

    // The prompts' tokens.
    let tokenizer = diffuse_text::Tokenizer::from_tokenizer_json(&folder.join("tokenizer.json"))?;
    let caption = "An upbeat synth-pop song with bright female vocals, punchy drums and a warm analog bass line.";
    let lyrics = "[verse]\nCity lights are calling out my name\nEvery corner hums a different flame\n\n[chorus]\nWe run, we run into the night\nHolding on, holding on so tight";
    let chat = ace_lm::chat(&ace_lm::user_prompt(caption, lyrics), false);
    let plan = reference.metadata().get("plan").cloned().unwrap_or_default();
    for (name, text) in [("plan", chat.clone()), ("music", format!("{chat}{plan}\n\n"))] {
        let (ours, theirs) = (tokenizer.encode(&text), ids_of(&format!("ids.{name}_prefix"))?);
        println!(
            "the {name} stage's prompt: {} tokens here, {} the makers'; {}",
            ours.len(),
            theirs.len(),
            if ours == theirs { "the same" } else { "DIFFERENT" }
        );
        ensure!(ours == theirs, "the {name} stage's prompt is not the makers'");
    }

    // The music stage, teacher forced.
    let gpu = Gpu::open()?;
    let file = WeightFile::open(folder.join("model.safetensors"))?;
    let loop_file = WeightFile::open(folder.join("loop").join("weights.safetensors"))?;
    let prompt = ids_of("ids.music_prefix")?;
    let music = ids_of("ids.music")?;
    let lm = AceLm { prompt: prompt.len() as u32, limit: music.len() as u32 + 1, head: Head::Music };
    let start = Instant::now();
    let loaded = lm.load(&gpu, &file, &loop_file, threads)?;
    let (_, prompt_calls) = lm.plan();
    let calls = loaded.plan.calls.len();
    println!(
        "ready in {:.2} s ({:.2} s compiling); a prompt of {} tokens, {} music tokens",
        start.elapsed().as_secs_f64(),
        loaded.compiling.as_secs_f64(),
        prompt.len(),
        music.len()
    );
    let (vocab, first, rows) = (ids::VOCAB as usize, Head::Music.first() as usize, Head::Music.rows() as usize);
    let (bf16, f32_) = (floats(reference.bytes("logits.bf16")?), floats(reference.bytes("logits.f32")?));
    let places = bf16.len() / vocab;
    let (mut ours_sq, mut theirs_sq, mut ref_sq, mut agree, mut worst) = (0f64, 0f64, 0f64, 0, 0f64);
    let mut judge = |place: usize, logits: &[f32]| {
        let (b, f) = (&bf16[place * vocab + first..][..rows], &f32_[place * vocab + first..][..rows]);
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        if argmax(logits) == argmax(f) {
            agree += 1;
        }
        for i in 0..rows {
            let d = (logits[i] - f[i]) as f64;
            ours_sq += d * d;
            worst = worst.max(d.abs());
            theirs_sq += ((b[i] - f[i]) as f64).powi(2);
            ref_sq += (f[i] as f64).powi(2);
        }
    };
    lm.start(&gpu, &loaded, &prompt)?;
    let start = Instant::now();
    gpu.run_plan(&loaded, 0..prompt_calls, 1)?;
    let prompt_ms = start.elapsed().as_secs_f64() * 1e3;
    judge(0, &floats(&gpu.read(&loaded, "logits")?));
    let feed = |i: usize, id: u32| -> Result<()> {
        let step: Vec<u8> = [id, prompt.len() as u32 + i as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&loaded, "step", &step)
    };
    for (i, id) in music.iter().enumerate() {
        feed(i, *id)?;
        gpu.run_plan(&loaded, prompt_calls..calls, 1)?;
        if (i + 1) % 16 == 0 && (i + 1) / 16 < places {
            judge((i + 1) / 16, &floats(&gpu.read(&loaded, "logits")?));
        }
    }
    let n = (places * rows) as f64;
    let (ours, theirs, size) = ((ours_sq / n).sqrt(), (theirs_sq / n).sqrt(), (ref_sq / n).sqrt());
    println!(
        "the logits at {places} places, of rms {size:.4}, against f32: diffuse-rs {ours:.5} (worst {worst:.3}), PyTorch bf16 {theirs:.5}; the likeliest token the same as f32's at {agree} of {places}"
    );
    let right = ours.is_finite() && ours <= 1.5 * theirs;
    println!("the prompt ran in {prompt_ms:.1} ms (fresh, its first run)");

    // A step, settled: the same token at the same place, over and over.
    feed(0, music[0])?;
    let warm = Instant::now();
    while warm.elapsed().as_secs_f64() < 1.5 {
        gpu.run_plan(&loaded, prompt_calls..calls, 10)?;
    }
    let mut times: Vec<f64> =
        (0..5).map(|_| gpu.run_plan(&loaded, prompt_calls..calls, 20).map(|d| d.as_secs_f64() * 1e3 / 20.0)).collect::<Result<_>>()?;
    times.sort_by(f64::total_cmp);
    let weights: f64 = loaded.plan.calls[prompt_calls..].iter().map(|c| c.flops).sum();
    println!("a step, settled: {:.2} ms on the card ({:.0} GB/s of weights read)", times[2], weights / (times[2] * 1e-3) / 1e9);

    if args.iter().any(|a| a == "--parts") {
        let mut sums: Vec<(String, f64, f64, u32)> = Vec::new();
        for i in prompt_calls..calls {
            let call = &loaded.plan.calls[i];
            let mut least = f64::MAX;
            for _ in 0..3 {
                least = least.min(gpu.run_plan(&loaded, i..i + 1, 20)?.as_secs_f64() * 1e3 / 20.0);
            }
            let key = call.label.split(": ").nth(1).unwrap_or(&call.label).to_string();
            let key = format!("{key} {:?}", call.groups);
            match sums.iter_mut().find(|s| s.0 == key) {
                Some(sum) => (sum.1, sum.2, sum.3) = (sum.1 + least, sum.2 + call.flops, sum.3 + 1),
                None => sums.push((key, least, call.flops, 1)),
            }
        }
        sums.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("a step's runs alone, {:.2} ms in all:", sums.iter().map(|s| s.1).sum::<f64>());
        for (key, ms, bytes, runs) in &sums {
            println!("  {ms:>8.3} ms {:>5.0} GB/s {runs:>3} runs  {key}", bytes / (ms * 1e-3) / 1e9);
        }
    }

    // Music tokens drawn as the makers draw them, the CPU's part included.
    lm.start(&gpu, &loaded, &prompt)?;
    let start = Instant::now();
    gpu.run_plan(&loaded, 0..prompt_calls, 1)?;
    let mut rng = Rng::new(5);
    let mut history = Vec::new();
    let allowed = |id: u32| id >= ids::MUSIC || id == ids::END_OF_TEXT || id == ids::IM_END;
    let first_token = start.elapsed().as_secs_f64();
    for i in 0..music.len() {
        let logits = floats(&gpu.read(&loaded, "logits")?);
        let id = ace_lm::pick(&logits, Head::Music.first(), allowed, &history, Sampling::MUSIC, &mut rng);
        history.push(id);
        if id < ids::MUSIC || i + 1 == music.len() {
            break;
        }
        feed(i, id)?;
        gpu.run_plan(&loaded, prompt_calls..calls, 1)?;
    }
    let all = start.elapsed().as_secs_f64();
    let made = history.len();
    let per = (all - first_token) / (made.max(2) - 1) as f64;
    println!(
        "{made} music tokens drawn in {all:.2} s: the prompt {:.0} ms, then {:.2} ms a token ({:.0} a second, {:.1} times as fast as the song plays); the first codes {:?}",
        first_token * 1e3,
        per * 1e3,
        1.0 / per,
        1.0 / per / 25.0,
        history.iter().take(8).map(|id| id.saturating_sub(ids::MUSIC)).collect::<Vec<_>>()
    );
    gpu.unload(loaded);
    println!("{}", if right { "right" } else { "WRONG" });
    ensure!(right, "the logits are further from f32 than PyTorch's bf16");
    Ok(())
}
