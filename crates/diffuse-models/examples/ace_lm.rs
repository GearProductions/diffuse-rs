//! ACE Music V1 Flash's language model on the card, checked against the makers' own code
//! (`scripts/reference/ace_lm_ref.py`):
//! `cargo run --release -p diffuse-models --example ace_lm -- <lm folder> <ref.safetensors> [--threads 8] [--bits 4
//! --theirs <nanovllm.safetensors>]`.
//!
//! The loop's table and the prompts' tokens against the makers'; then the music stage's prompt and the reference's
//! music tokens fed one at a time, the logits after the prompt and after every 16th token judged against the
//! makers' in f32 (right if no further than 1.5 times their bf16 run's distance), over the rows the music stage
//! scores. Then a token's step timed settled, and music tokens drawn as the makers draw them, timed with the CPU's
//! part. With `--bits 4` the layers' weights are packed to 4 bits as the makers' runtime packs them, and the bar is
//! their own 4-bit run's distance from f32 (`scripts/reference/ace_lm_nanovllm.py`, its logits given as `--theirs`).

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
    let bits = args.iter().position(|a| a == "--bits").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(16u32);
    let their_run = args.iter().position(|a| a == "--theirs").and_then(|i| args.get(i + 1)).map(WeightFile::open).transpose()?;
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
    let lm = AceLm { prompt: prompt.len() as u32, limit: music.len() as u32 + 1, head: Head::Music, bits };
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
    // The makers' run at these bits: the music tokens' logits at the first places.
    let theirs_packed = their_run.as_ref().map(|f| f.bytes("logits").map(floats)).transpose()?;
    let codes = ids::MUSIC_CODES as usize;
    let music_at = (ids::MUSIC - Head::Music.first()) as usize;
    let (mut packed_sq, mut packed_ref_sq, mut packed_between, mut packed_places) = (0f64, 0f64, 0f64, 0usize);
    let (mut ours_sq, mut theirs_sq, mut ref_sq, mut agree, mut worst) = (0f64, 0f64, 0f64, 0, 0f64);
    let mut judge = |place: usize, logits: &[f32]| {
        if let Some(t) = &theirs_packed
            && (place + 1) * codes <= t.len()
        {
            let (t, f) = (&t[place * codes..][..codes], &f32_[place * vocab + ids::MUSIC as usize..][..codes]);
            for i in 0..codes {
                packed_sq += ((logits[music_at + i] - f[i]) as f64).powi(2);
                packed_ref_sq += ((t[i] - f[i]) as f64).powi(2);
                packed_between += ((logits[music_at + i] - t[i]) as f64).powi(2);
            }
            packed_places += 1;
        }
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
    let mut right = ours.is_finite() && ours <= 1.5 * theirs;
    if bits != 16 {
        // A 4-bit model is judged against the makers' 4-bit run: as far from f32 as theirs, and near it.
        ensure!(packed_places > 0, "a {bits}-bit run is judged against the makers' own: --theirs <nanovllm.safetensors>");
        let n = (packed_places * codes) as f64;
        let (ours, theirs, between) = ((packed_sq / n).sqrt(), (packed_ref_sq / n).sqrt(), (packed_between / n).sqrt());
        println!(
            "at {bits} bits, the music tokens' logits at {packed_places} places against f32: diffuse-rs {ours:.5}, the makers' runtime {theirs:.5}; diffuse-rs off the makers' by {between:.5}"
        );
        right = ours.is_finite() && ours <= 1.5 * theirs;
    }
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
    let settled = times[2];
    println!("a step, settled: {:.2} ms on the card ({:.0} GB/s of weights read)", times[2], weights / (times[2] * 1e-3) / 1e9);

    // What each kind of call costs among the others: the step settled without the calls whose label holds it.
    if let Some(kinds) = args.iter().position(|a| a == "--without").and_then(|i| args.get(i + 1)) {
        for kind in kinds.split(',') {
            let listed: Vec<usize> = (prompt_calls..calls).filter(|&i| !loaded.plan.calls[i].label.contains(kind)).collect();
            gpu.run_listed(&loaded, &listed, 200)?;
            let mut times: Vec<f64> =
                (0..5).map(|_| gpu.run_listed(&loaded, &listed, 20).map(|d| d.as_secs_f64() * 1e3 / 20.0)).collect::<Result<_>>()?;
            times.sort_by(f64::total_cmp);
            let gone = calls - prompt_calls - listed.len();
            println!("without the {gone} calls \"{kind}\": {:.2} ms ({:.3} ms less)", times[2], settled - times[2]);
        }
    }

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
    let mut logits = floats(&gpu.read(&loaded, "logits")?);
    let first_token = start.elapsed().as_secs_f64();
    // A token's step recorded once: the token in and the scores out in the same submission.
    let mut step = gpu.repeat_plan(&loaded, prompt_calls..calls, "step", "logits")?;
    let mut picking = 0.0;
    for i in 0..music.len() {
        let begun = Instant::now();
        let id = ace_lm::pick(&logits, Head::Music.first(), allowed, &history, Sampling::MUSIC, &mut rng);
        picking += begun.elapsed().as_secs_f64();
        history.push(id);
        if id < ids::MUSIC || i + 1 == music.len() {
            break;
        }
        let bytes: Vec<u8> = [id, prompt.len() as u32 + i as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        logits = floats(step.run(&bytes)?);
    }
    drop(step);
    let all = start.elapsed().as_secs_f64();
    println!("the CPU's draws: {:.3} ms a token", picking * 1e3 / history.len() as f64);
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

    // The plan's stage: its whole text head and its draws, from the plan's prompt.
    let plan_prompt = ids_of("ids.plan_prefix")?;
    let text = AceLm { prompt: plan_prompt.len() as u32, limit: 129, head: Head::Text, bits };
    let loaded = text.replan(&gpu, loaded)?;
    let (_, prompt_calls) = text.plan();
    let calls = loaded.plan.calls.len();
    text.start(&gpu, &loaded, &plan_prompt)?;
    gpu.run_plan(&loaded, 0..prompt_calls, 1)?;
    let mut logits = floats(&gpu.read(&loaded, "logits")?);
    let feed: Vec<u8> = [ids::THINK, plan_prompt.len() as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
    gpu.fill(&loaded, "step", &feed)?;
    gpu.run_plan(&loaded, prompt_calls..calls, 100)?;
    let mut times: Vec<f64> =
        (0..5).map(|_| gpu.run_plan(&loaded, prompt_calls..calls, 20).map(|d| d.as_secs_f64() * 1e3 / 20.0)).collect::<Result<_>>()?;
    times.sort_by(f64::total_cmp);
    let mut step = gpu.repeat_plan(&loaded, prompt_calls..calls, "step", "logits")?;
    let (mut picking, mut history) = (0.0, Vec::new());
    let begun = Instant::now();
    for i in 0..128u32 {
        let at = Instant::now();
        let id = ace_lm::pick(&logits, 0, |id| id < ids::MUSIC, &history, Sampling::PLAN, &mut rng);
        picking += at.elapsed().as_secs_f64();
        history.push(id);
        let bytes: Vec<u8> = [id, plan_prompt.len() as u32 + i].iter().flat_map(|v| v.to_le_bytes()).collect();
        logits = floats(step.run(&bytes)?);
    }
    drop(step);
    println!(
        "the plan's stage: a step settled {:.2} ms on the card; 128 tokens drawn at {:.2} ms a token, the CPU's draws {:.3} ms of it",
        times[2],
        begun.elapsed().as_secs_f64() * 1e3 / 128.0,
        picking * 1e3 / 128.0
    );
    gpu.unload(loaded);
    println!("{}", if right { "right" } else { "WRONG" });
    ensure!(right, "the logits are further from f32 than PyTorch's bf16");
    Ok(())
}
