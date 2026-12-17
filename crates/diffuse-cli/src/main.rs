//! `diffuse`, the command.
//!
//!   diffuse image "a prompt" -o picture.png [--models <folder>] [--size 1024x1024] [--steps 50] [--guidance 4]
//!                 [--seed 1] [--threads 8]
//!   diffuse models [--models <folder>]     which of a model's files are in the folder
//!   diffuse gpu                            the card the engine would run on
//!
//! The models' files are looked for by name under `--models` (or the `DIFFUSE_MODELS` variable), in the folder
//! and the folders inside it: a ComfyUI `models` folder is laid out right.

use anyhow::{Context, Result, bail, ensure};
use diffuse_models::flux2::Klein;
use diffuse_models::klein;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The files FLUX.2 Klein 4B (base) is made of: what each is, and its name as its makers ship it.
const KLEIN: [(&str, &str); 3] =
    [("text encoder", "qwen_3_4b.safetensors"), ("transformer", "flux-2-klein-base-4b.safetensors"), ("autoencoder", "flux2-vae.safetensors")];

const USAGE: &str = "diffuse image \"a prompt\" -o picture.png [--models <folder>] [--size 1024x1024] [--steps 50] [--guidance 4] [--seed 1]
diffuse models [--models <folder>]
diffuse gpu";

/// The file of that name in `folder` or in a folder inside it (four deep at most), the first found.
fn find(folder: &Path, name: &str, depth: u32) -> Option<PathBuf> {
    let here = folder.join(name);
    if here.is_file() {
        return Some(here);
    }
    if depth == 0 {
        return None;
    }
    let mut inside: Vec<PathBuf> = std::fs::read_dir(folder).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()).collect();
    inside.sort();
    inside.iter().find_map(|sub| find(sub, name, depth - 1))
}

/// A command's words: the ones that are not options, and each option's value.
struct Words {
    plain: Vec<String>,
    options: Vec<(String, String)>,
}

impl Words {
    fn read(args: &[String]) -> Result<Words> {
        let (mut plain, mut options, mut i) = (Vec::new(), Vec::new(), 0);
        while i < args.len() {
            if args[i].starts_with('-') && args[i].len() > 1 {
                let value = args.get(i + 1).with_context(|| format!("{} needs a value", args[i]))?;
                options.push((args[i].clone(), value.clone()));
                i += 2;
            } else {
                plain.push(args[i].clone());
                i += 1;
            }
        }
        Ok(Words { plain, options })
    }
    fn option(&self, names: &[&str]) -> Option<&str> {
        self.options.iter().find(|(name, _)| names.contains(&name.as_str())).map(|(_, value)| value.as_str())
    }
    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T> {
        match self.option(&[name]) {
            Some(value) => value.parse().ok().with_context(|| format!("{name} {value} is not a number")),
            None => Ok(default),
        }
    }
    /// Refuses an option the command does not know, by name.
    fn only(&self, known: &[&str]) -> Result<()> {
        match self.options.iter().find(|(name, _)| !known.contains(&name.as_str())) {
            Some((name, _)) => bail!("{name} is not an option of this command\n{USAGE}"),
            None => Ok(()),
        }
    }
    fn models(&self) -> Result<PathBuf> {
        let folder = self.option(&["--models"]).map(PathBuf::from).or_else(|| std::env::var_os("DIFFUSE_MODELS").map(PathBuf::from));
        let folder = folder.context("say where the models' files are: --models <folder>, or the DIFFUSE_MODELS variable")?;
        ensure!(folder.is_dir(), "{} is not a folder", folder.display());
        Ok(folder)
    }
}

/// `1024x768` as (width, height).
fn size(text: &str) -> Result<(u32, u32)> {
    let sides = text.split_once(['x', 'X']).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
    let (width, height): (u32, u32) = sides.with_context(|| format!("a size is written 1024x768, not {text}"))?;
    ensure!(width > 0 && height > 0 && width.is_multiple_of(16) && height.is_multiple_of(16), "the sides are multiples of 16: {text} is not");
    ensure!(
        (width / 16 * (height / 16)).is_multiple_of(128),
        "{text} is {} tokens: a multiple of 128 for now (1024x1024, 1024x768, 768x768, 512x512)",
        width / 16 * (height / 16)
    );
    Ok((width, height))
}

fn image(words: &Words) -> Result<()> {
    words.only(&["-o", "--out", "--models", "--size", "--steps", "--guidance", "--seed", "--threads"])?;
    ensure!(words.plain.len() == 2, "one prompt, in quotes\n{USAGE}");
    let (prompt, out) = (&words.plain[1], words.option(&["-o", "--out"]).context("say where to write the picture: -o picture.png")?);
    let (width, height) = size(words.option(&["--size"]).unwrap_or("1024x1024"))?;
    let (steps, threads): (u32, usize) = (words.number("--steps", 50)?, words.number("--threads", 8)?);
    let (guidance, seed): (f32, u64) = (words.number("--guidance", 4.0)?, words.number("--seed", 1)?);
    ensure!(steps >= 1, "at least one step");
    let folder = words.models()?;
    let mut files = Vec::new();
    for (what, name) in KLEIN {
        let path = find(&folder, name, 4).with_context(|| format!("the {what}'s file, {name}, is not under {}", folder.display()))?;
        files.push(WeightFile::open(&path)?);
    }
    // (The picture's file is opened before anything is computed: a path that cannot be written is said now.)
    let file = std::fs::File::create(out).with_context(|| format!("{out} cannot be written"))?;

    let (start, gpu, (rows, cols)) = (Instant::now(), Gpu::open()?, (height / 16, width / 16));
    eprintln!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let (context, ..) = klein::states(&gpu, &files[0], &["", prompt], threads)?;
    eprintln!("the prompt read: {:.1} s", start.elapsed().as_secs_f64());
    let noise = klein::noise(seed, (rows * cols * Klein::LATENT) as usize);
    let sampled = klein::sample(&gpu, &files[1], &context, &noise, rows, cols, &Klein::schedule(steps, rows * cols), guidance, threads)?;
    eprintln!("{steps} steps: {:.1} s", sampled.took.as_secs_f64());
    let decoded = klein::decode(&gpu, &files[2], &sampled.latents, rows, cols)?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), decoded.width, decoded.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&decoded.rgb)?;
    eprintln!("{out}: {} x {}, {:.1} s in all", decoded.width, decoded.height, start.elapsed().as_secs_f64());
    Ok(())
}

fn models(words: &Words) -> Result<()> {
    words.only(&["--models"])?;
    let folder = words.models()?;
    println!("FLUX.2 Klein 4B (base), under {}:", folder.display());
    for (what, name) in KLEIN {
        match find(&folder, name, 4) {
            Some(path) => println!("  {what:<13} {}", path.display()),
            None => println!("  {what:<13} missing: {name}"),
        }
    }
    Ok(())
}

fn gpu(words: &Words) -> Result<()> {
    words.only(&[])?;
    let gpu = Gpu::open()?;
    let c = &gpu.caps;
    println!("{} (driver {}), {:.1} GB of its own", c.name, c.driver, c.vram as f64 / (1u64 << 30) as f64);
    println!("matrix units: {}; bf16 on them: {}", if c.coop { "yes" } else { "no" }, if c.coop_bf16 { "yes" } else { "no" });
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words = Words::read(&args)?;
    match words.plain.first().map(String::as_str) {
        Some("image") => image(&words),
        Some("models") => models(&words),
        Some("gpu") => gpu(&words),
        _ => bail!("{USAGE}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_s_words_and_options() {
        let args: Vec<String> = ["image", "a fox", "-o", "fox.png", "--steps", "20"].map(String::from).to_vec();
        let words = Words::read(&args).unwrap();
        assert_eq!((words.plain.len(), words.option(&["-o", "--out"]), words.number("--steps", 50u32).unwrap()), (2, Some("fox.png"), 20));
        assert_eq!(words.number("--seed", 1u64).unwrap(), 1);
        assert!(words.only(&["-o", "--steps"]).is_ok() && words.only(&["-o"]).is_err());
        assert!(Words::read(&["image".to_string(), "--steps".to_string()]).is_err());
        assert!(words.number::<u32>("-o", 1).is_err());
    }

    #[test]
    fn sizes_are_read_and_refused_by_reason() {
        assert_eq!((size("1024x768").unwrap(), size("512X512").unwrap()), ((1024, 768), (512, 512)));
        for wrong in ["1024", "1000x1000", "1280x720", "0x16", "axb"] {
            assert!(size(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_model_s_file_is_found_in_a_folder_inside() {
        let root = std::env::temp_dir().join(format!("diffuse-cli-test-{}", std::process::id()));
        let inside = root.join("vae").join("deeper");
        std::fs::create_dir_all(&inside).unwrap();
        std::fs::write(inside.join("flux2-vae.safetensors"), b"x").unwrap();
        assert_eq!(find(&root, "flux2-vae.safetensors", 4), Some(inside.join("flux2-vae.safetensors")));
        assert_eq!((find(&root, "flux2-vae.safetensors", 1), find(&root, "missing.safetensors", 4)), (None, None));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
