//! A LoRA merged into a model's weights against the same merge by another program.
//!
//!   lora_check <the model's file or folder> <lora.safetensors[:strength]>[,<another>...] <reference.safetensors>
//!
//! The reference holds the merged weights in f32 under the model's own names (`scripts/reference/lora_ref.py`): each is
//! compared with what the engine reads (which may merge layers the reference's program does not know). An error is a
//! share of what the LoRA adds: most of it is bf16's rounding, which the reference's merge pays too when it runs. Nothing runs on the card.

use anyhow::{Context, Result, ensure};
use diffuse_models::lora::{Lora, merge};
use diffuse_weights::{WeightFile, to_floats};
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() == 3, "lora_check <model> <lora[:strength],...> <reference>");
    let loras: Vec<Lora> = args[1].split(',').map(Lora::parse).collect();
    let mut files = diffuse_models::load::opened(Path::new(&args[0]))?;
    let plain = diffuse_models::load::opened(Path::new(&args[0]))?;
    let begun = std::time::Instant::now();
    for (lora, merged) in loras.iter().zip(merge(&mut files, &loras)?) {
        println!(
            "{} at {}: {} layers merged, {} unknown {:?}",
            lora.path.display(),
            lora.strength,
            merged.layers,
            merged.unknown.len(),
            merged.unknown.first()
        );
    }
    let changed: usize = files.iter().map(WeightFile::patched).sum();
    let reference = WeightFile::open(&args[2])?;
    println!("{changed} of the model's weights changed here, {} in the reference; read in {:.2} s", reference.len(), begun.elapsed().as_secs_f64());
    let begun = std::time::Instant::now();
    // A weight's distance from the reference's, what the LoRA adds to it, and what rounding the reference costs: squared.
    let compare = |name: &str| -> Result<[f64; 3]> {
        let at = files.iter().position(|f| f.get(name).is_some()).with_context(|| format!("the model has no {name}"))?;
        let numbers = |f: &WeightFile| -> Result<Vec<f32>> { to_floats(&f.get(name).expect("found").dtype, f.bytes(name)?) };
        let (ours, before, theirs) = (numbers(&files[at])?, numbers(&plain[at])?, numbers(&reference)?);
        ensure!(ours.len() == theirs.len(), "{name}: {} numbers, {} in the reference", ours.len(), theirs.len());
        let square = |v: f32| (v as f64).powi(2);
        let mut sums = [0f64; 3];
        for ((o, p), r) in ours.iter().zip(&before).zip(&theirs) {
            for (s, d) in sums.iter_mut().zip([o - r, r - p, half::bf16::from_f32(*r).to_f32() - r]) {
                *s += square(d);
            }
        }
        Ok(sums)
    };
    let names: Vec<&str> = reference.tensors().map(|t| t.name.as_str()).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let sums: Vec<(usize, Result<[f64; 3]>)> = std::thread::scope(|scope| {
        let work = || {
            let mut done = Vec::new();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(name) = names.get(i) else { return done };
                done.push((i, compare(name)));
            }
        };
        let workers: Vec<_> = (0..12).map(|_| scope.spawn(work)).collect();
        workers.into_iter().flat_map(|w| w.join().expect("a comparison")).collect()
    });
    let (mut apart, mut added, mut rounding, mut worst) = (0f64, 0f64, 0f64, (0f64, ""));
    for (i, sum) in sums {
        let [a, b, r] = sum?;
        (apart, added, rounding) = (apart + a, added + b, rounding + r);
        let share = (a / b.max(1e-30)).sqrt();
        if share > worst.0 {
            worst = (share, names[i]);
        }
    }
    println!("compared in {:.2} s", begun.elapsed().as_secs_f64());
    let of = |v: f64| (v / added).sqrt();
    println!("diffuse-rs   error {:.6} of what is added (worst {:.4} in {})", of(apart), worst.0, worst.1);
    println!("bf16's own rounding of the reference: {:.6}", of(rounding));
    if changed < reference.len() || of(apart) > 1.05 * of(rounding) + 1e-6 {
        println!("WRONG: not the reference's merge");
        std::process::exit(1);
    }
    Ok(())
}
