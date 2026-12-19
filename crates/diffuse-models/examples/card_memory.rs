//! What the driver counts of the card's memory for this process while FLUX.2 Klein's transformer is loaded,
//! idle and sampling: the engine's own buffers are one number, the driver's count another, and this shows
//! when they part. `card_memory <transformer.safetensors> [--steps 36] [--rounds 2] [--guided 1] [--idle 8] [--threads 8]`.
//! The text is all zeros (no text encoder is loaded): the latents mean nothing, the memory is what is read.
//! `card_memory <text encoder.safetensors> --text 10` reads a prompt's states over and over for 10 seconds
//! instead, with the text encoder alone on the card.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use diffuse_models::flux2::Klein;
use diffuse_models::klein;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let number = |name: &str, or: u32| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(or);
    let file = WeightFile::open(args.get(1).context("give the transformer's file")?)?;
    let (steps, guided, idle, threads) = (number("--steps", 36), number("--guided", 0) == 1, number("--idle", 8), number("--threads", 8) as usize);
    let gpu = Gpu::open()?;
    println!("{} (driver {}), queue {}", gpu.caps.name, gpu.caps.driver, gpu.caps.queue);
    let start = Instant::now();
    let counted = |when: &str| {
        let heaps = gpu.heaps().unwrap_or_default();
        let said: Vec<String> =
            heaps.iter().map(|(card, bytes)| format!("{} MB {}", bytes >> 20, if *card { "of the card" } else { "of the host" })).collect();
        println!(
            "{:6.2} s  {when}: {} MB in the engine's buffers; by the driver's count {}",
            start.elapsed().as_secs_f64(),
            gpu.held().0 >> 20,
            said.join(", ")
        );
        heaps
    };
    // Idle, the count is read every half second and said when it changes.
    let wait = |what: &str| {
        let mut last = counted(what);
        for _ in 0..idle * 2 {
            std::thread::sleep(Duration::from_millis(500));
            if gpu.heaps().unwrap_or_default() != last {
                last = counted("  idle, changed");
            }
        }
    };
    counted("the device open");
    let text = number("--text", 0);
    if text > 0 {
        let encoder = klein::TextEncoder::load(&gpu, &file, threads)?;
        wait("the text encoder loaded");
        let (mut last, mut runs, reading) = (gpu.heaps().unwrap_or_default(), 0, Instant::now());
        while reading.elapsed() < Duration::from_secs(text as u64) {
            encoder.states(&["a red fox asleep on a mossy stone wall"])?;
            runs += 1;
            if gpu.heaps().unwrap_or_default() != last {
                last = counted(&format!("  after {runs} prompts, changed"));
            }
        }
        wait(&format!("after {runs} prompts in {text} s"));
    } else {
        let side = 64;
        let model = klein::Transformer::load(&gpu, &file, side, side, steps, guided, diffuse_models::flux2::Products::Bf16, threads)?;
        wait("the transformer loaded");
        let passes = if guided { 2 } else { 1 };
        let context = vec![0u8; (passes * klein::TEXT * Klein::CONTEXT * 2) as usize];
        let noise = klein::noise(1, (side * side * Klein::LATENT) as usize);
        for round in 1..=number("--rounds", 2) {
            let sampled = model.sample(&context, &noise, &Klein::schedule(steps, side * side), guided.then_some(4.0))?;
            println!(
                "          sampling {round}: {steps} steps in {:.2} s; {}",
                sampled.took.as_secs_f64(),
                sampled.held_changes().unwrap_or_default()
            );
            println!("          {}", sampled.slow_steps());
            for (at, took) in gpu.take_slow() {
                println!("            {:.0} ms: {}", took.as_secs_f64() * 1e3, model.call(at));
            }
            wait(&format!("after sampling {round}"));
        }
    }
    wait("the transformer freed");
    Ok(())
}
