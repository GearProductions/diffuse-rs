//! `diffuse`, the command.
//!
//!   diffuse image "a prompt" -o picture.png [--models <folder>] [--model klein|klein-base|z-image|ideogram]
//!                 [--size 1024x1024] [--steps 4] [--guidance 4] [--distill 2|4] [--seed 1] [--count 1]
//!                 [--products bf16|i8|f8] [--threads 8]
//!
//! `--products i8` (FLUX.2 Klein, Z-Image and Ideogram, on NVIDIA's cards from Ampere on) runs the transformer's large products in 8-bit
//! integers, a scale for each row of weights and each token, and its attentions' scores too (queries and keys in
//! bytes, a scale for each token's head): faster (GeForce cards multiply them four times as fast as bf16) and half the
//! weights' memory, and approximate (a pass is some times further from the reference than in bf16; docs/BENCH.md says
//! how far). `--products f8` does the same in 8-bit floats, from Ada on: no faster on workstation
//! cards, half as fast on GeForce cards, and a little further from the reference.
//!
//! Ideogram 4.6 dev (`--model ideogram`) is its makers' folder, `Ideogram-4.6-dev`, as published; its weights are
//! under the Ideogram Non-Commercial Model Agreement (NOTICE). The prompt is read as written: the makers' "magic
//! prompt", which rewrites it as a JSON caption first, is not run.
//!
//! `--reference` (Klein) shows the model pictures to make the image from; `--image` begins the sampling from one,
//! `--strength` of the way to noise, and `--mask` (white: made anew) keeps the rest of it; `--control` (Z-Image)
//! makes the image follow a pose, a depth map or edges.
//!
//! With `--count 4` the pictures are of seeds 1 to 4, written as picture-1.png to picture-4.png: each model is
//! loaded once for all of them.
//!   diffuse upscale picture.png -o larger.png [--model 4b|flash] [--scale 4] [--creativity 4] [--models <folder>] [--threads 8]
//!                                          a picture 1, 2 or 4 times larger (Kandinsky ImageSR 2.0; 1 corrects it)
//!   diffuse music "a caption" -o song.wav [--lyrics lyrics.txt] [--seconds 60] [--bpm 120] [--key "C major"]
//!                 [--time-signature 4] [--language en] [--seed 1] [--lm-bits 4|16] [--models <folder>] [--threads 8]
//!                                          a song with ACE Music V1 Flash ("ACE Music", https://acemusic.ai):
//!                                          its folder, ACE-Music-V1-Flash, as published; its language model's
//!                                          weights at 4 bits as its makers' runtime runs it, or at 16 as published
//!   diffuse video "a prompt" -o clip.avi [--size 768x512] [--frames 121] [--fps 24] [--seed 1] [--group 128]
//!                 [--tile 768x512] [--tile-overlap 384x256] [--tile-frames 49] [--frame-overlap 24]
//!                 [--lora ic-lora.safetensors] [--lora-strength 1] [--guide clip.mp4] [--guide-strength 1]
//!                 [--stages 2|1] [--stage1-steps 8] [--stage2-steps 3] [--models <folder>] [--threads 8]
//!                                          a clip and its sound with LTX-2.5 (distilled, two stages): its
//!                                          published files (`Lightricks/LTX-2.5`), under the LTX-2 Community
//!                                          License. An AVI is written here (uncompressed); an MP4, MOV, MKV or
//!                                          WebM by ffmpeg, when it is on the PATH. `--tile` samples the
//!                                          second stage in windows of so many pixels, `--tile-frames` both
//!                                          stages in windows of so many frames, fused at every step.
//!                                          `--lora` adds a LoRA of the transformer; with `--guide`, an IC-LoRA
//!                                          makes the clip from that video (read by ffmpeg, scaled to cover the
//!                                          size and cropped), seen by the first stage and, when the windows
//!                                          split the picture, by the second; `--stages 1` samples once at the
//!                                          size, from noise (Refine-Details' recipe)
//!   diffuse hdr clip.mp4 -o clip_hdr.mp4 [--input-colorspace srgb_gamma|srgb] [--exr-colorspace acescg|acescct|
//!                 srgb_linear] [--exr-depth 16|32] [--frames 385] [--seed 10] [--group 128] [--tile 1024x576]
//!                 [--tile-overlap 512x288] [--tile-frames 49] [--frame-overlap 24] [--models <folder>] [--threads 8]
//!                                          an SDR video's HDR with LTX-2.5's SDR-to-HDR IC-LoRA
//!                                          (`Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR`, the LTX-2 Community
//!                                          License), as its makers' pipeline makes it without its seam keyframes:
//!                                          a BT.2020 HLG master (10-bit HEVC, by ffmpeg) and its EXR frames beside
//!                                          it (`clip_hdr_acescg_exr/`, half floats as the makers write, or 32-bit
//!                                          floats with `--exr-depth 32`). The
//!                                          source is read by ffmpeg at its size (padded to multiples of 32 and to
//!                                          8k+1 frames, as the makers pad it, and cropped back); `--tile` and
//!                                          `--tile-frames` sample it in windows fused at every step
//!   diffuse models [--models <folder>]     which of each model's files are in the folder
//!   diffuse gpu                            the card the engine would run on
//!
//! The models' files are looked for by name under `--models` (or the `DIFFUSE_MODELS` variable: one folder, or
//! several written as a `PATH` is), in each folder and the folders inside it: a ComfyUI `models` folder is laid
//! out right. A model published as a folder of folders (Z-Image: `Z-Image/transformer`, its weights in shards) is
//! looked for by its folder's name the same way. Without `--model`, the first model whose files are all there is
//! the one run.

use anyhow::{Context, Result, bail, ensure};
use diffuse_models::flux2::{Klein, Products};
use diffuse_models::flux2_vae::Latents;
use diffuse_models::ideogram;
use diffuse_models::ideogram_pipeline;
use diffuse_models::inputs::{self, Picture};
use diffuse_models::kandinsky_flash;
use diffuse_models::kandinsky_sr::KandinskySr;
use diffuse_models::kandinsky_sr_pipeline::Upscaler;
use diffuse_models::klein;
use diffuse_models::lora::{self, Lora};
use diffuse_models::qwen3::Qwen3;
use diffuse_models::sampler::{self, Kept, Sampler};
use diffuse_models::zimage_pipeline;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::path::{Path, PathBuf};

mod avi;
use std::time::Instant;

/// A model the command runs: its name here and its makers', its files (what each is, and its name as its
/// makers ship it: a file, or a folder of a file's shards), and its makers' sampling: the steps, and the guidance,
/// which a model distilled to sample without one does not take.
struct Model {
    name: &'static str,
    title: &'static str,
    family: Family,
    files: [(&'static str, &'static str); 3],
    steps: u32,
    guidance: Option<f32>,
}

/// Which pipeline runs a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Klein,
    ZImage,
    Ideogram,
}

/// The fastest first: it is the one run when no `--model` is given and its files are there.
const MODELS: [Model; 4] = [
    Model {
        name: "klein",
        title: "FLUX.2 Klein 4B",
        family: Family::Klein,
        files: [("text encoder", "qwen_3_4b.safetensors"), ("transformer", "flux-2-klein-4b.safetensors"), ("autoencoder", "flux2-vae.safetensors")],
        steps: 4,
        guidance: None,
    },
    Model {
        name: "klein-base",
        title: "FLUX.2 Klein 4B (base)",
        family: Family::Klein,
        files: [
            ("text encoder", "qwen_3_4b.safetensors"),
            ("transformer", "flux-2-klein-base-4b.safetensors"),
            ("autoencoder", "flux2-vae.safetensors"),
        ],
        steps: 50,
        guidance: Some(4.0),
    },
    // (Tongyi-MAI/Z-Image as published; its text encoder is Qwen3-4B, the same file as Klein's.)
    Model {
        name: "z-image",
        title: "Z-Image",
        family: Family::ZImage,
        files: [
            ("text encoder", "qwen_3_4b.safetensors"),
            ("transformer", "Z-Image/transformer"),
            ("autoencoder", "Z-Image/vae/diffusion_pytorch_model.safetensors"),
        ],
        steps: zimage_pipeline::STEPS,
        guidance: Some(zimage_pipeline::GUIDANCE),
    },
    // (ideogram-ai/Ideogram-4.6-dev as published: its text encoder is Qwen3-VL-8B's text tower, its autoencoder
    // FLUX.2's.)
    Model {
        name: "ideogram",
        title: "Ideogram 4.6 dev",
        family: Family::Ideogram,
        files: [
            ("text encoder", "Ideogram-4.6-dev/text_encoder/model.safetensors"),
            ("transformer", "Ideogram-4.6-dev/transformer"),
            ("autoencoder", "Ideogram-4.6-dev/vae/diffusion_pytorch_model.safetensors"),
        ],
        steps: ideogram::STEPS,
        guidance: None,
    },
];

/// LTX-2.5's files (Lightricks/LTX-2.5 as published), in the order `ltx_pipeline::make` takes them.
const LTX: [(&str, &str); 5] = [
    ("text encoder", "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"),
    ("transformer", "ltx-2.5-22b-distilled-transformer-bf16.safetensors"),
    ("upsampler", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
    ("video vae", "ltx-2.5-video-vae-conv-bf16.safetensors"),
    ("audio vae", "ltx-2.5-audio-vae-bf16.safetensors"),
];

/// The HDR pipeline's files: LTX-2.5's transformer and video autoencoder, the SDR-to-HDR IC-LoRA and its context
/// (Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR as published).
const HDR: [(&str, &str); 4] = [
    ("transformer", "ltx-2.5-22b-distilled-transformer-bf16.safetensors"),
    ("video vae", "ltx-2.5-video-vae-conv-bf16.safetensors"),
    ("IC-LoRA", "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors"),
    ("its context", "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors"),
];

/// The upscaler's files (kandinskylab/Kandinsky-ImageSR-2.0 as published).
const UPSCALER: [(&str, &str); 2] = [
    ("transformer", "Kandinsky-ImageSR-2.0/transformer/diffusion_pytorch_model.safetensors"),
    ("autoencoder", "Kandinsky-ImageSR-2.0/vae/diffusion_pytorch_model.safetensors"),
];

/// The small one's (kandinskylab/Kandinsky-ImageSR-2.0-Flash as published); its autoencoder is the same file.
const FLASH: [(&str, &str); 2] = [
    ("transformer", "Kandinsky-ImageSR-2.0-Flash/transformer/diffusion_pytorch_model.safetensors"),
    ("autoencoder", "Kandinsky-ImageSR-2.0-Flash/vae/diffusion_pytorch_model.safetensors"),
];

const USAGE: &str = "diffuse image \"a prompt\" -o picture.png [--models <folder>] [--model klein|klein-base|z-image|ideogram] [--size 1024x1024] [--steps 4] [--guidance 4] [--distill 2|4] [--seed 1] [--count 1] [--products bf16|i8|f8]
              [--lora style.safetensors[:0.8]]... [--sampler euler|euler-ancestral|lcm|er-sde|res-2s|res-2m]
              [--reference picture.png]... [--image picture.png [--strength 0.6] [--mask mask.png]]
              [--control pose.png [--control-strength 1] [--control-model <file>]]
diffuse upscale picture.png -o larger.png [--model 4b|flash] [--scale 4] [--creativity 4] [--models <folder>]
diffuse edit picture.png \"an instruction\" -o edited.png [--model 2511|2509] [--negative \" \"] [--steps 40] [--cfg 4] [--size 1024x1024] [--seed 1]
             [--lora turbo.safetensors[:1]]... [--shift 3] [--sampler euler|...] [--group 128|32] [--models <folder>]
             [--reference another.png]... [--mask mask.png]
diffuse music \"a caption\" -o song.wav [--lyrics lyrics.txt|\"the lyrics\"] [--seconds 60] [--bpm 120] [--key \"C major\"] [--time-signature 4] [--language en] [--seed 1] [--lm-bits 4|16] [--models <folder>]
diffuse video \"a prompt\" -o clip.avi|clip.mp4 [--size 768x512] [--frames 121] [--fps 24] [--seed 1] [--group 128|32] [--models <folder>]
              [--tile 768x512] [--tile-overlap 384x256] [--tile-frames 49] [--frame-overlap 24]
              [--lora ic-lora.safetensors] [--lora-strength 1] [--guide clip.mp4] [--guide-strength 1] [--stages 2|1] [--stage1-steps 8] [--stage2-steps 3]
diffuse hdr clip.mp4 -o clip_hdr.mp4 [--input-colorspace srgb_gamma|srgb] [--exr-colorspace acescg|acescct|srgb_linear] [--exr-depth 16|32] [--frames 385] [--seed 10]
            [--group 128|32] [--tile 1024x576] [--tile-overlap 512x288] [--tile-frames 49] [--frame-overlap 24] [--models <folder>]
diffuse models [--models <folder>]
diffuse gpu

Music by ACE Music V1 Flash: \"ACE Music\", https://acemusic.ai (the ACE Music v1 Flash Community License Agreement).
Ideogram 4.6 dev's weights are under the Ideogram Non-Commercial Model Agreement, Copyright (c) Ideogram, Inc.
LTX-2.5's weights are under the LTX-2 Community License (Lightricks): free under US$10M of yearly revenue.";

impl Model {
    /// Its files under `folders`, in the order of `files`, or what is missing of them.
    fn found(&self, folders: &[PathBuf]) -> std::result::Result<Vec<PathBuf>, String> {
        let paths: Vec<Option<PathBuf>> = self.files.iter().map(|(_, name)| find_in(folders, name)).collect();
        let missing: Vec<String> =
            self.files.iter().zip(&paths).filter(|(_, path)| path.is_none()).map(|((what, name), _)| format!("the {what}'s file, {name}")).collect();
        if missing.is_empty() { Ok(paths.into_iter().flatten().collect()) } else { Err(missing.join("; ")) }
    }

    /// The model of that name, or, with no name, the first whose files are all under `folders`.
    fn chosen(name: Option<&str>, folders: &[PathBuf]) -> Result<(&'static Model, Vec<PathBuf>)> {
        let names = || MODELS.iter().map(|m| m.name).collect::<Vec<_>>().join(", ");
        match name {
            Some(name) => {
                let model = MODELS.iter().find(|m| m.name == name).with_context(|| format!("{name} is not a model: {}", names()))?;
                let paths = model
                    .found(folders)
                    .map_err(|missing| anyhow::anyhow!("{} is not whole under {}: missing {missing}", model.title, shown(folders)))?;
                Ok((model, paths))
            }
            None => {
                let whole = MODELS.iter().find_map(|m| m.found(folders).ok().map(|paths| (m, paths)));
                whole.with_context(|| format!("no model ({}) is whole under {}: diffuse models says what is missing", names(), shown(folders)))
            }
        }
    }
}

/// The file of that name under the first of `folders` that holds it.
fn find_in(folders: &[PathBuf], name: &str) -> Option<PathBuf> {
    folders.iter().find_map(|folder| find(folder, name, 4))
}

fn shown(folders: &[PathBuf]) -> String {
    folders.iter().map(|f| f.display().to_string()).collect::<Vec<_>>().join(", ")
}

/// The file (or the folder, for a name of several parts) of that name in `folder` or in a folder inside it (so
/// many deep at most), the first found.
fn find(folder: &Path, name: &str, depth: u32) -> Option<PathBuf> {
    let here = folder.join(name);
    if here.is_file() || (name.contains('/') && here.is_dir()) {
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
    /// The LoRAs asked for (`--lora path[:strength]`, as many times as wanted), each a file that is there.
    fn loras(&self) -> Result<Vec<Lora>> {
        let loras: Vec<Lora> = self.options.iter().filter(|(name, _)| name == "--lora").map(|(_, value)| Lora::parse(value)).collect();
        for lora in &loras {
            ensure!(lora.path.is_file(), "the LoRA {} is not a file", lora.path.display());
        }
        Ok(loras)
    }
    /// The pictures given by an option that may be given several times.
    fn pictures(&self, name: &str) -> Result<Vec<Picture>> {
        self.options.iter().filter(|(n, _)| n == name).map(|(_, path)| read_picture(path)).collect()
    }
    fn sampler(&self) -> Result<Sampler> {
        self.option(&["--sampler"]).map_or(Ok(Sampler::Euler), Sampler::named)
    }
    /// Refuses an option the command does not know, by name.
    fn only(&self, known: &[&str]) -> Result<()> {
        match self.options.iter().find(|(name, _)| !known.contains(&name.as_str())) {
            Some((name, _)) => bail!("{name} is not an option of this command\n{USAGE}"),
            None => Ok(()),
        }
    }
    /// The folders the models' files are looked for in: one, or several written as a `PATH` is.
    fn models(&self) -> Result<Vec<PathBuf>> {
        let written = self.option(&["--models"]).map(std::ffi::OsString::from).or_else(|| std::env::var_os("DIFFUSE_MODELS"));
        let written = written.context("say where the models' files are: --models <folder>, or the DIFFUSE_MODELS variable")?;
        let folders: Vec<PathBuf> = std::env::split_paths(&written).filter(|f| !f.as_os_str().is_empty()).collect();
        ensure!(!folders.is_empty(), "say where the models' files are: --models <folder>");
        for folder in &folders {
            ensure!(folder.is_dir(), "{} is not a folder", folder.display());
        }
        Ok(folders)
    }
}

/// `1024x768` as (width, height).
fn size(text: &str) -> Result<(u32, u32)> {
    let sides = text.split_once(['x', 'X']).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
    let (width, height): (u32, u32) = sides.with_context(|| format!("a size is written 1024x768, not {text}"))?;
    ensure!(width > 0 && height > 0 && width.is_multiple_of(16) && height.is_multiple_of(16), "the sides are multiples of 16: {text} is not");
    ensure!(width / 16 * (height / 16) >= 128, "{text} is too small: a picture is at least 128 squares of 16 pixels (256x128)");
    Ok((width, height))
}

/// Where each of `count` pictures is written: `out` itself for one, `out` with the picture's number before its
/// extension for several (picture-1.png, picture-2.png).
fn numbered(out: &str, count: u32) -> Vec<PathBuf> {
    let path = Path::new(out);
    if count == 1 {
        return vec![path.to_path_buf()];
    }
    let (stem, extension) = (path.file_stem().unwrap_or_default().to_string_lossy(), path.extension().map(|e| e.to_string_lossy()));
    let name = |i: u32| extension.as_ref().map_or(format!("{stem}-{i}"), |e| format!("{stem}-{i}.{e}"));
    (1..=count).map(|i| path.with_file_name(name(i))).collect()
}

fn image(words: &Words) -> Result<()> {
    words.only(&[
        "-o",
        "--out",
        "--models",
        "--model",
        "--size",
        "--steps",
        "--guidance",
        "--seed",
        "--count",
        "--products",
        "--threads",
        "--distill",
        "--lora",
        "--sampler",
        "--image",
        "--strength",
        "--mask",
        "--reference",
        "--control",
        "--control-strength",
        "--control-model",
    ])?;
    ensure!(words.plain.len() == 2, "one prompt, in quotes\n{USAGE}");
    let (prompt, out) = (&words.plain[1], words.option(&["-o", "--out"]).context("say where to write the picture: -o picture.png")?);
    let (model, paths) = Model::chosen(words.option(&["--model"]), &words.models()?)?;
    let given = Given::read(words, model.family)?;
    let (width, height) = match words.option(&["--size"]) {
        Some(text) => size(text)?,
        None => given.size(if model.family == Family::ZImage { 32 } else { 1 }),
    };
    let distill = words.option(&["--distill"]);
    let adapter = if let Some(mode) = distill {
        ensure!(model.family == Family::ZImage && matches!(mode, "2" | "4"), "--distill 2 or 4 requires --model z-image");
        ensure!(words.option(&["--guidance", "--steps"]).is_none(), "--distill sets guidance and steps");
        let name = format!("Z-Image-Fun-Lora-Distill-{mode}-Steps-2603-ComfyUI.safetensors");
        eprintln!("Approximate Z-Image, {mode}-step distillation adapter without guidance");
        Some(WeightFile::open(find_in(&words.models()?, &name).with_context(|| format!("missing {name}"))?)?)
    } else {
        None
    };
    let (steps, threads, seed): (u32, usize, u64) = (
        if let Some(mode) = distill { mode.parse()? } else { words.number("--steps", model.steps)? },
        words.number("--threads", 8)?,
        words.number("--seed", 1)?,
    );
    let sampler = words.sampler()?;
    let count: u32 = words.number("--count", 1)?;
    ensure!(steps >= 1 && count >= 1, "at least one step and one picture");
    let products = match words.option(&["--products"]).unwrap_or("bf16") {
        "bf16" => Products::Bf16,
        "i8" => Products::I8,
        "f8" => Products::F8,
        other => bail!("--products is bf16, i8 or f8, not {other}"),
    };
    let f8 = products.f8();
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    ensure!(!f8, "8-bit image products require NVIDIA kernels. Use --products bf16 on Apple Silicon.");
    ensure!(
        !f8 || model.name.starts_with("klein") || matches!(model.family, Family::ZImage | Family::Ideogram),
        "8-bit products are for FLUX.2 Klein, Z-Image and Ideogram"
    );
    let guidance = match model.guidance {
        Some(theirs) => Some(words.number("--guidance", theirs)?),
        None => {
            ensure!(words.option(&["--guidance"]).is_none(), "{} samples without guidance: --guidance is for klein-base and z-image", model.title);
            None
        }
    };
    let mut files = paths.iter().map(|path| opened(path)).collect::<Result<Vec<_>>>()?;
    let loras = words.loras()?;
    ensure!(loras.is_empty() || adapter.is_none(), "--distill is a LoRA of its own: give it as one of the --lora instead");
    said(&loras, &lora::merge(&mut files[1], &loras)?);
    // (The pictures' files are opened before anything is computed: a path that cannot be written is said now.)
    let outs = numbered(out, count).iter().map(|path| Output::begin(path)).collect::<Result<Vec<_>>>()?;

    let (rows, cols) = (height / 16, width / 16);
    if model.family == Family::ZImage {
        ensure!((rows * cols).is_multiple_of(32), "Z-Image's pictures are a multiple of 32 squares of 16 pixels: {width}x{height} is not");
    }
    if model.family == Family::Ideogram {
        ideogram_pipeline::check_size(width, height)?;
    }
    let (start, gpu) = (Instant::now(), Gpu::open()?);
    let by = if sampler == Sampler::Euler { String::new() } else { format!(" by {}", sampler.name()) };
    eprintln!("{}{by}, on {} (driver {})", model.title, gpu.caps.name, gpu.caps.driver);
    let how = Sampling { steps, sampler, seed, threads, products };
    let from = given.encoded(&gpu, &mut files, model.family, (width, height))?;
    if model.family == Family::Ideogram {
        return ideogram(&gpu, &files, prompt, (rows, cols), how, &from, outs, start);
    }
    if model.family == Family::ZImage {
        return z_image(&gpu, &files, adapter.as_ref(), prompt, (rows, cols), guidance.unwrap_or(zimage_pipeline::GUIDANCE), how, &from, outs, start);
    }
    // A guided step's two passes: the empty prompt's states first, then the prompt's.
    let prompts: &[&str] = if guidance.is_some() { &["", prompt] } else { &[prompt] };
    // Each model is on the card once for all the pictures, and freed before the next is loaded: the most held at
    // once is the transformer.
    let context = {
        let encoder = klein::TextEncoder::load(&gpu, &files[0][0], threads)?;
        if encoder.parts() > 1 {
            eprintln!("Qwen3 loaded in {} parts per prompt", encoder.parts());
        }
        encoder.states(prompts)?
    };
    eprintln!("the prompt read: {:.1} s", start.elapsed().as_secs_f64());
    let mut latents = Vec::new();
    {
        let (file, calls, grids) = (&files[1][0], sampler.calls(steps), &from.references.1);
        let transformer = klein::Transformer::with_references(&gpu, file, rows, cols, grids, calls, guidance.is_some(), products, threads)?;
        if !grids.is_empty() {
            transformer.references(&from.references.0)?;
        }
        let schedule = from.levels(steps, |steps| Klein::schedule(steps, rows * cols))?;
        for picture in 0..count as u64 {
            let noise = klein::noise(seed + picture, (rows * cols * Klein::LATENT) as usize);
            let sampled = match sampler {
                Sampler::Euler if from.picture.is_none() => transformer.sample(&context, &noise, &schedule, guidance)?,
                _ => {
                    let (x, kept) = from.begun(schedule[0], &noise);
                    transformer.walk(&context, &x, &sampler.moves(&schedule), guidance, kept.as_ref(), how.fresh(picture, noise.len()))?
                }
            };
            eprintln!("seed {}: {steps} steps in {:.2} s", seed + picture, sampled.took.as_secs_f64());
            latents.push(sampled.latents);
        }
    }
    let decoder = klein::Decoder::load(&gpu, &files[2][0], rows, cols)?;
    for (latents, out) in latents.iter().zip(outs) {
        written(from.finished(decoder.decode(latents)?), out)?;
    }
    eprintln!("{:.1} s in all", start.elapsed().as_secs_f64());
    Ok(())
}

/// The pictures a picture is asked to be made from, as they are given.
struct Given {
    /// What a sampling begins from, how far (1: from noise alone), and where it is made anew.
    image: Option<(Picture, f64, Option<Picture>)>,
    references: Vec<Picture>,
    /// A control picture, or none for a control that inpaints alone, its model's file, and how much it counts.
    control: Option<(Option<Picture>, PathBuf, f32)>,
}

impl Given {
    fn read(words: &Words, family: Family) -> Result<Given> {
        let mask = words.option(&["--mask"]).map(read_picture).transpose()?;
        let strength: f64 = words.number("--strength", if mask.is_some() { 1.0 } else { 0.6 })?;
        ensure!(strength > 0.0 && strength <= 1.0, "--strength is over 0 and up to 1, not {strength}");
        let image = words.option(&["--image"]).map(read_picture).transpose()?;
        ensure!(image.is_some() || (mask.is_none() && words.option(&["--strength"]).is_none()), "--mask and --strength go with --image");
        if let (Some(image), Some(mask)) = (&image, &mask) {
            let sizes = (image.width, image.height, mask.width, mask.height);
            ensure!((sizes.0, sizes.1) == (sizes.2, sizes.3), "the mask is {} x {}, the picture {} x {}", sizes.2, sizes.3, sizes.0, sizes.1);
        }
        let references = words.pictures("--reference")?;
        ensure!(references.is_empty() || family == Family::Klein, "--reference is for klein and klein-base (and `diffuse edit`)");
        ensure!(references.len() <= 4, "Klein is made from at most 4 references");
        let (control, model) = (words.option(&["--control"]).map(read_picture).transpose()?, words.option(&["--control-model"]));
        let control = if control.is_some() || (model.is_some() && mask.is_some()) {
            ensure!(family == Family::ZImage, "--control and --control-model are for z-image");
            let name = model.unwrap_or(CONTROL);
            let file = if Path::new(name).is_file() { Some(PathBuf::from(name)) } else { find_in(&words.models()?, name) };
            let file = file.with_context(|| format!("missing {name} (alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1)"))?;
            Some((control, file, words.number("--control-strength", 1.0)?))
        } else {
            ensure!(model.is_none(), "--control-model needs a control picture (--control) or a --mask to inpaint");
            ensure!(words.option(&["--control-strength"]).is_none(), "--control gives the control picture");
            None
        };
        Ok(Given { image: image.map(|image| (image, strength, mask)), references, control })
    }

    /// The size of what is made when none is asked for: the picture's it is made from, 1024 x 1024 without one.
    fn size(&self, squares: u32) -> (u32, u32) {
        let first = self.image.as_ref().map(|i| &i.0).or(self.control.as_ref().and_then(|c| c.0.as_ref())).or(self.references.first());
        first.map_or((1024, 1024), |picture| picture.size(squares))
    }

    /// The pictures as the model's sampling takes them, by its autoencoder, on the card only here. A control's file becomes
    /// one of the transformer's.
    fn encoded(self, gpu: &Gpu, files: &mut [Vec<WeightFile>], family: Family, (width, height): (u32, u32)) -> Result<From> {
        let latents = if family == Family::ZImage { Latents::Flux1 } else { Latents::Flux2 };
        let load = |width, height| inputs::Encoder::load(gpu, &files[2][0], latents, width, height);
        let mut from = From { picture: None, references: (Vec::new(), Vec::new()), control: None };
        for picture in &self.references {
            let picture = picture.reference()?;
            from.references.0.extend(load(picture.width, picture.height)?.klein(&picture)?);
            from.references.1.push((picture.height / 16, picture.width / 16));
        }
        if self.image.is_none() && self.control.is_none() {
            return Ok(from);
        }
        let encoder = load(width, height)?;
        if let Some((image, strength, mask)) = self.image {
            let fitted = image.covering(width, height);
            let latents = match family {
                Family::Klein => encoder.klein(&fitted)?,
                Family::ZImage => encoder.z_image(&fitted)?,
                Family::Ideogram => encoder.ideogram(&fitted)?,
            };
            let pixels = mask.map(|mask| mask.covering(width, height).mask());
            let mask = pixels.as_ref().map(|m| if family == Family::ZImage { inputs::channel_mask(m, width) } else { inputs::token_mask(m, width) });
            from.picture = Some(Begun { fitted, strength, latents, pixels, mask });
        }
        if let Some((control, path, strength)) = self.control {
            let file = zimage_pipeline::control(WeightFile::open(&path)?, strength)?;
            let inpaint = from.picture.as_ref().and_then(|p| Some((&p.fitted, p.pixels.as_deref()?)));
            from.control = Some(encoder.z_image_control(&file, control.map(|c| c.covering(width, height)).as_ref(), inpaint)?);
            files[1].push(file);
        }
        Ok(from)
    }
}

/// The control of Z-Image used unless another is named.
const CONTROL: &str = "Z-Image-Fun-Controlnet-Union-2.1.safetensors";

/// A picture a sampling begins from: fitted to the size, its latents laid out as the noise, and where it is made anew, by
/// pixels and laid out as the latents.
struct Begun {
    fitted: Picture,
    strength: f64,
    latents: Vec<f32>,
    pixels: Option<Vec<f32>>,
    mask: Option<Vec<f32>>,
}

/// What the samplings take of the pictures given.
struct From {
    picture: Option<Begun>,
    /// The references' tokens, and the rows and columns of each.
    references: (Vec<f32>, Vec<(u32, u32)>),
    control: Option<Vec<u8>>,
}

impl From {
    fn levels(&self, steps: u32, schedule: impl Fn(u32) -> Vec<f64>) -> Result<Vec<f64>> {
        sampler::levels(steps, self.picture.as_ref().map_or(1.0, |p| p.strength), schedule)
    }

    /// What a sampling begins with at its first level from a noise, and what it keeps of the picture.
    fn begun(&self, level: f64, noise: &[f32]) -> (Vec<f32>, Option<Kept>) {
        let Some(picture) = &self.picture else { return (noise.to_vec(), None) };
        let kept = |mask: &Vec<f32>| Kept { latents: picture.latents.clone(), noise: noise.to_vec(), mask: mask.clone() };
        (sampler::begun(level, noise, &picture.latents), picture.mask.as_ref().map(kept))
    }

    /// The decoded picture, the given one's own pixels where the mask keeps them.
    fn finished(&self, mut decoded: klein::Decoded) -> klein::Decoded {
        if let Some((picture, mask)) = self.picture.as_ref().and_then(|p| Some((&p.fitted, p.pixels.as_ref()?))) {
            picture.under(&mut decoded.rgb, mask);
        }
        decoded
    }
}

/// How the pictures are sampled: the steps, by what sampler, from which seed on, on how many threads, in what kind
/// of products.
#[derive(Clone, Copy)]
struct Sampling {
    steps: u32,
    sampler: Sampler,
    seed: u64,
    threads: usize,
    products: Products,
}

impl Sampling {
    /// The fresh noises of the picture of that number, `count` numbers a call.
    fn fresh(self, picture: u64, count: usize) -> impl FnMut(usize) -> Vec<f32> {
        move |call| sampler::fresh(self.seed + picture, call, count)
    }
}

/// What each LoRA changed, and what of it the model has no layer for.
fn said(loras: &[Lora], merged: &[lora::Merged]) {
    for (lora, merged) in loras.iter().zip(merged) {
        eprintln!("the LoRA {} at {}: {} layers", lora.path.display(), lora.strength, merged.layers);
        if let [first, ..] = &merged.unknown[..] {
            eprintln!("  {} of its layers are not in this model and do nothing ({first}...)", merged.unknown.len());
        }
    }
}

/// A model's file, or each of its shards in a folder (in the order of their names).
fn opened(path: &Path) -> Result<Vec<WeightFile>> {
    diffuse_models::load::opened(path)
}

/// A file the command writes: opened beside its path (`<path>.partial`) before anything is computed, so that a
/// path that cannot be written is said at once, and renamed over the path when it is whole. Dropped unfinished
/// (an error on the way), the partial file is removed and whatever the path held is left as it was.
struct Output {
    file: Option<std::fs::File>,
    partial: Option<PathBuf>,
    path: PathBuf,
}

impl Output {
    fn begin(path: &Path) -> Result<Output> {
        let partial = PathBuf::from(format!("{}.partial", path.display()));
        let file = std::fs::File::create(&partial).with_context(|| format!("{} cannot be written", path.display()))?;
        Ok(Output { file: Some(file), partial: Some(partial), path: path.to_path_buf() })
    }

    /// The partial file renamed over the path.
    fn done(mut self) -> Result<()> {
        drop(self.file.take());
        let partial = self.partial.take().expect("an output is done once");
        std::fs::rename(&partial, &self.path).with_context(|| format!("{} cannot be written", self.path.display()))
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        drop(self.file.take());
        if let Some(partial) = self.partial.take() {
            let _ = std::fs::remove_file(partial);
        }
    }
}

/// That a path can be written, said before anything is computed, without touching what it holds now (the
/// command writes beside it and renames).
fn writable(out: &str) -> Result<()> {
    let probe = PathBuf::from(format!("{out}.partial"));
    std::fs::File::create(&probe).with_context(|| format!("{out} cannot be written"))?;
    std::fs::remove_file(&probe).with_context(|| format!("{out} cannot be written"))
}

/// A picture written as a PNG.
fn written(decoded: klein::Decoded, mut out: Output) -> Result<()> {
    let file = out.file.take().expect("an output's file is written once");
    let mut sink = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(&mut sink, decoded.width, decoded.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&decoded.rgb)?;
    std::io::Write::flush(&mut sink).with_context(|| format!("{} cannot be written", out.path.display()))?;
    drop(sink);
    eprintln!("{}: {} x {}", out.path.display(), decoded.width, decoded.height);
    out.done()
}

/// Z-Image's pictures: the prompt's states and the empty prompt's, the guided samplings, the decodings. Each model
/// is on the card once for all the pictures, and freed before the next is loaded.
#[allow(clippy::too_many_arguments)]
fn z_image(
    gpu: &Gpu,
    files: &[Vec<WeightFile>],
    adapter: Option<&WeightFile>,
    prompt: &str,
    (rows, cols): (u32, u32),
    guidance: f32,
    how: Sampling,
    from: &From,
    outs: Vec<Output>,
    start: Instant,
) -> Result<()> {
    let Sampling { steps, sampler, seed, threads, products } = how;
    let (empty, states) = {
        let encoder = klein::TextEncoder::load_z_image(gpu, &files[0][0], threads, prompt)?;
        if encoder.parts() > 1 {
            eprintln!("Qwen3 loaded in {} parts per prompt", encoder.parts());
        }
        (if adapter.is_some() { vec![] } else { encoder.z_image("")? }, encoder.z_image(prompt)?)
    };
    let tokens = |states: &[u8]| (states.len() / (2 * Qwen3::WIDTH as usize)) as u32;
    eprintln!("the prompt read ({} tokens): {:.1} s", tokens(&states), start.elapsed().as_secs_f64());
    let mut latents = Vec::new();
    {
        let transformer = zimage_pipeline::Transformer::with_adapter(
            gpu,
            &files[1],
            rows,
            cols,
            [tokens(&empty), tokens(&states)],
            sampler.calls(steps),
            threads,
            adapter,
            products,
        )?;
        eprintln!("the transformer ready: {:.1} s", transformer.loading.ready.as_secs_f64());
        if let Some(control) = &from.control {
            transformer.controlled(control)?;
        }
        for picture in 0..outs.len() as u64 {
            let noise = klein::noise(seed + picture, (16 * 4 * rows * cols) as usize);
            let sampled = match sampler {
                Sampler::Euler if from.picture.is_none() => transformer.sample([&empty, &states], &noise, guidance)?,
                _ => {
                    let levels = from.levels(steps, |steps| transformer.schedule(steps))?;
                    let (x, kept) = from.begun(levels[0], &noise);
                    transformer.walk([&empty, &states], &x, &sampler.moves(&levels), guidance, kept.as_ref(), how.fresh(picture, noise.len()))?
                }
            };
            let kind = if adapter.is_some() { "distilled" } else { "guided" };
            eprintln!("seed {}: {steps} {kind} steps in {:.2} s ({})", seed + picture, sampled.took.as_secs_f64(), sampled.slow_steps());
            latents.push(sampled.latents);
        }
    }
    let decoder = zimage_pipeline::Decoder::load(gpu, &files[2][0], rows, cols)?;
    for (latents, out) in latents.iter().zip(outs) {
        written(from.finished(decoder.decode(latents)?), out)?;
    }
    eprintln!("{:.1} s in all", start.elapsed().as_secs_f64());
    Ok(())
}

/// Ideogram's pictures: the prompt's states, the samplings, the decodings. Each model is on the card once for all
/// the pictures, and freed before the next is loaded: the text encoder and the transformer are never there together.
#[allow(clippy::too_many_arguments)]
fn ideogram(
    gpu: &Gpu,
    files: &[Vec<WeightFile>],
    prompt: &str,
    (rows, cols): (u32, u32),
    how: Sampling,
    from: &From,
    outs: Vec<Output>,
    start: Instant,
) -> Result<()> {
    let Sampling { steps, sampler, seed, threads, products } = how;
    let ids = ideogram_pipeline::ids(prompt)?;
    let encoder = ideogram_pipeline::TextEncoder::load(gpu, &files[0][0], ids.len() as u32, threads)?;
    let states = encoder.states(&ids)?;
    let parts = match encoder.parts() {
        1 => String::new(),
        n => format!(", the encoder in {n} parts"),
    };
    drop(encoder);
    eprintln!("the prompt read ({} tokens{parts}): {:.1} s", ids.len(), start.elapsed().as_secs_f64());
    let mut latents = Vec::new();
    {
        let transformer =
            ideogram_pipeline::Transformer::load(gpu, &files[1], rows, cols, ids.len() as u32, sampler.calls(steps), products, threads)?;
        eprintln!("the transformer ready: {:.1} s", transformer.loading.ready.as_secs_f64());
        for picture in 0..outs.len() as u64 {
            let noise = klein::noise(seed + picture, (rows * cols * ideogram::Ideogram::LATENT) as usize);
            let sampled = match sampler {
                Sampler::Euler if from.picture.is_none() => transformer.sample(&states, &noise)?,
                _ => {
                    let levels = from.levels(steps, |steps| transformer.schedule(steps))?;
                    let (x, kept) = from.begun(levels[0], &noise);
                    transformer.walk(&states, &x, &sampler.moves(&levels), kept.as_ref(), how.fresh(picture, noise.len()))?
                }
            };
            eprintln!("seed {}: {steps} steps in {:.2} s ({})", seed + picture, sampled.took.as_secs_f64(), sampled.slow_steps());
            latents.push(sampled.latents);
        }
    }
    let decoder = ideogram_pipeline::Decoder::load(gpu, &files[2][0], rows, cols)?;
    for (latents, out) in latents.iter().zip(outs) {
        written(from.finished(decoder.decode(latents)?), out)?;
    }
    eprintln!("{:.1} s in all", start.elapsed().as_secs_f64());
    Ok(())
}

/// A PNG as three bytes a pixel (red, green, blue): grey is made colour, a palette looked up, 16 bits cut to 8, and
/// an alpha channel dropped (as the reference's `convert("RGB")`). Its colour profile, if it has one, is not applied.
fn read_picture(path: &str) -> Result<Picture> {
    let (rgb, width, height) = picture(Path::new(path))?;
    Picture::new(rgb, width, height)
}

/// The same as its bytes, width and height.
fn picture(path: &Path) -> Result<(Vec<u8>, u32, u32)> {
    let file = std::fs::File::open(path).with_context(|| format!("{} cannot be read", path.display()))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().with_context(|| format!("{} is not a PNG", path.display()))?;
    let mut bytes = vec![0u8; reader.output_buffer_size().context("a picture too large to hold")?];
    let info = reader.next_frame(&mut bytes)?;
    let channels = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        other => bail!("{}: {other:?} pictures are not read", path.display()),
    };
    let pixels = (info.width * info.height) as usize;
    let rgb = (0..pixels * 3)
        .map(|i| {
            let (pixel, c) = (i / 3, i % 3);
            bytes[pixel * channels + if channels < 3 { 0 } else { c }]
        })
        .collect();
    Ok((rgb, info.width, info.height))
}

fn upscale(words: &Words) -> Result<()> {
    words.only(&["-o", "--out", "--model", "--models", "--scale", "--creativity", "--threads"])?;
    ensure!(words.plain.len() == 2, "one picture to upscale\n{USAGE}");
    let out = words.option(&["-o", "--out"]).context("say where to write the picture: -o larger.png")?;
    let (factor, level, threads): (u32, u32, usize) = (words.number("--scale", 4)?, words.number("--creativity", 4)?, words.number("--threads", 8)?);
    let t =
        KandinskySr::creativity(factor, level).with_context(|| format!("--scale is 1, 2 or 4 and --creativity 0 to 8, not {factor} and {level}"))?;
    let folders = words.models()?;
    let flash = match words.option(&["--model"]) {
        None | Some("4b") => false,
        Some("flash") => true,
        Some(name) => bail!("--model is 4b or flash, not {name}"),
    };
    let found = |(what, name): &(&str, &str)| {
        // (Flash's autoencoder is the 4B model's, byte for byte.)
        let same = (flash && *what == "autoencoder").then(|| find_in(&folders, UPSCALER[1].1)).flatten();
        find_in(&folders, name).or(same).with_context(|| format!("the upscaler's {what} is not under {}: {name}", shown(&folders)))
    };
    let paths = if flash { &FLASH } else { &UPSCALER }.iter().map(found).collect::<Result<Vec<_>>>()?;
    let (rgb, width, height) = picture(Path::new(&words.plain[1]))?;
    let file = Output::begin(Path::new(out))?;
    let (model, vae) = (WeightFile::open(&paths[0])?, WeightFile::open(&paths[1])?);
    let (start, gpu) = (Instant::now(), Gpu::open()?);
    eprintln!(
        "Kandinsky ImageSR 2.0{}, x{factor} at creativity {level} (t = {t}), on {} (driver {})",
        if flash { " Flash" } else { "" },
        gpu.caps.name,
        gpu.caps.driver
    );
    let ready = |loading: &klein::Loading| eprintln!("ready: {:.1} s", loading.ready.as_secs_f64());
    let up = if flash {
        let upscaler = kandinsky_flash::Upscaler::load(&gpu, &model, &vae, t, (width * factor, height * factor), threads)?;
        ready(&upscaler.loading);
        upscaler.upscale(&rgb, width, height, factor)?
    } else {
        let upscaler = Upscaler::load(&gpu, &model, &vae, t, threads)?;
        ready(&upscaler.loading);
        upscaler.upscale(&rgb, width, height, factor)?
    };
    let p = up.on_card;
    eprintln!(
        "{width} x {height} to {} x {}: {} tiles in {:.1} s (on the card: encoder {:.1} s, transformer {:.1} s, decoder {:.1} s)",
        up.width,
        up.height,
        up.tiles,
        up.took.as_secs_f64(),
        p.encoder.as_secs_f64(),
        p.transformer.as_secs_f64(),
        p.decoder.as_secs_f64()
    );
    let decoded = klein::Decoded { width: up.width, height: up.height, rgb: up.rgb, numbers: Vec::new(), took: up.took };
    written(decoded, file)?;
    eprintln!("{:.1} s in all", start.elapsed().as_secs_f64());
    Ok(())
}

/// Qwen-Image-Edit's folders as Qwen publishes them; 2509's needs its transformer alone (its text encoder and
/// autoencoder are 2511's, byte for byte).
const QWEN_EDIT: [&str; 2] = ["Qwen-Image-Edit-2511", "Qwen-Image-Edit-2509"];

/// The edit model's folder (for its text encoder, tokenizer and autoencoder) and its transformer's folder.
fn qwen_edit_folders(folders: &[PathBuf], which: &str) -> Result<(PathBuf, PathBuf)> {
    let base = find_in(folders, &format!("{}/text_encoder", QWEN_EDIT[0]))
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .with_context(|| format!("{} is not under {}", QWEN_EDIT[0], shown(folders)))?;
    let name = QWEN_EDIT.iter().find(|n| n.ends_with(which)).with_context(|| format!("--model is 2511 or 2509, not {which}"))?;
    let transformer =
        find_in(folders, &format!("{name}/transformer")).with_context(|| format!("{name}'s transformer is not under {}", shown(folders)))?;
    Ok((base, transformer))
}

fn edit(words: &Words) -> Result<()> {
    words.only(&[
        "-o",
        "--out",
        "--model",
        "--negative",
        "--steps",
        "--cfg",
        "--size",
        "--seed",
        "--group",
        "--models",
        "--threads",
        "--lora",
        "--shift",
        "--sampler",
        "--reference",
        "--mask",
    ])?;
    ensure!(words.plain.len() == 3, "a picture and an instruction\n{USAGE}");
    let out = words.option(&["-o", "--out"]).context("say where to write the picture: -o edited.png")?;
    let (steps, cfg, seed, group, threads): (u32, f32, u64, u32, usize) = (
        words.number("--steps", 40)?,
        words.number("--cfg", 4.0)?,
        words.number("--seed", 1)?,
        words.number("--group", 128)?,
        words.number("--threads", 8)?,
    );
    let sampler = words.sampler()?;
    let most = if sampler == Sampler::Res2s { 60 } else { 120 };
    ensure!((1..=most).contains(&steps), "--steps is 1 to {most}");
    let (size, loras) = (words.option(&["--size"]).map(size).transpose()?, words.loras()?);
    let folders = words.models()?;
    let which = words.option(&["--model"]).unwrap_or("2511");
    let (folder, transformer) = qwen_edit_folders(&folders, which)?;
    let (rgb, width, height) = picture(Path::new(&words.plain[1]))?;
    let more = words.pictures("--reference")?;
    ensure!(more.len() <= 2, "an edit reads at most 3 pictures: the one edited and two --reference");
    let mask = words.option(&["--mask"]).map(read_picture).transpose()?;
    if let Some(mask) = &mask {
        ensure!((mask.width, mask.height) == (width, height), "the mask is {} x {}, the picture {width} x {height}", mask.width, mask.height);
        ensure!(size.is_none(), "a mask keeps the picture's size: not with --size");
    }
    let mask = mask.map(|mask| mask.mask());
    let file = Output::begin(Path::new(out))?;
    let (start, gpu) = (Instant::now(), Gpu::open()?);
    eprintln!("Qwen-Image-Edit-{which}, {steps} steps, true CFG {cfg}, on {} (driver {})", gpu.caps.name, gpu.caps.driver);
    let request = diffuse_models::qwen_image_pipeline::EditRequest {
        picture: &rgb,
        height,
        width,
        more: &more,
        mask: mask.as_deref(),
        prompt: &words.plain[2],
        negative: words.option(&["--negative"]).unwrap_or(" "),
        steps,
        cfg,
        seed,
        size,
        group,
        noise: None,
        contexts: None,
        loras: &loras,
        shift: words.option(&["--shift"]).map(|_| words.number("--shift", 0f64)).transpose()?,
        sampler,
    };
    let edited = diffuse_models::qwen_image_pipeline::edit(&gpu, &folder, &transformer, &request, threads)?;
    said(&loras, &edited.merged);
    for (stage, took) in &edited.stages {
        eprintln!("  {stage}: {:.1} s", took.as_secs_f64());
    }
    let decoded = klein::Decoded { width: edited.width, height: edited.height, rgb: edited.rgb, numbers: Vec::new(), took: start.elapsed() };
    written(decoded, file)?;
    eprintln!("{width} x {height} to {} x {}: {:.1} s in all", edited.width, edited.height, start.elapsed().as_secs_f64());
    Ok(())
}

/// The folder of ACE Music V1 Flash as its makers publish it.
const ACE_MUSIC: &str = "ACE-Music-V1-Flash";

/// ACE Music V1 Flash's folder: the one named so that holds its language model's.
fn ace_music_folder(folders: &[PathBuf]) -> Option<PathBuf> {
    find_in(folders, &format!("{ACE_MUSIC}/lm")).and_then(|lm| lm.parent().map(Path::to_path_buf))
}

fn music(words: &Words) -> Result<()> {
    words.only(&[
        "-o",
        "--out",
        "--lyrics",
        "--seconds",
        "--bpm",
        "--key",
        "--time-signature",
        "--language",
        "--seed",
        "--lm-bits",
        "--models",
        "--threads",
        "--keep",
    ])?;
    ensure!(words.plain.len() == 2, "one caption, in quotes\n{USAGE}");
    let out = words.option(&["-o", "--out"]).context("say where to write the song: -o song.wav")?;
    let lyrics = match words.option(&["--lyrics"]) {
        Some(l) if Path::new(l).is_file() => std::fs::read_to_string(l).with_context(|| format!("{l} cannot be read"))?,
        Some(l) => l.replace("\\n", "\n"),
        None => String::new(),
    };
    let seconds = words.option(&["--seconds"]).map(|s| s.parse::<f32>().with_context(|| format!("--seconds is a number, not {s}"))).transpose()?;
    let bpm = words.option(&["--bpm"]).map(|s| s.parse::<u32>().with_context(|| format!("--bpm is a whole number, not {s}"))).transpose()?;
    // Without --seed, one of the clock's: written out, so that the song can be made again.
    let clock = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64 % (1 << 32)).unwrap_or(1);
    let seed: u64 = words.number("--seed", clock)?;
    let threads: usize = words.number("--threads", 8)?;
    // The language model's weights: 4 bits as its makers' runtime packs them by default, or 16 as published.
    let lm_bits: u32 = words.number("--lm-bits", diffuse_models::ace_music::LM_BITS)?;
    ensure!(lm_bits == 4 || lm_bits == 16, "--lm-bits is 4 or 16, not {lm_bits}");
    let folders = words.models()?;
    let folder = ace_music_folder(&folders).with_context(|| format!("ACE Music V1 Flash's folder ({ACE_MUSIC}) is not under {}", shown(&folders)))?;
    let request = diffuse_models::ace_music::Request {
        caption: words.plain[1].clone(),
        lyrics,
        seconds,
        bpm,
        key: words.option(&["--key"]).map(str::to_string),
        time_signature: words.option(&["--time-signature"]).map(str::to_string),
        language: words.option(&["--language"]).map(str::to_string),
        seed,
        lm_bits,
    };
    writable(out)?;
    let gpu = Gpu::open()?;
    eprintln!(
        "ACE Music V1 Flash (\"ACE Music\", https://acemusic.ai), seed {seed}, its language model at {lm_bits} bits, on {} (driver {})",
        gpu.caps.name, gpu.caps.driver
    );
    let song = diffuse_models::ace_music::make(&gpu, &folder, &request, threads, &mut |line| eprintln!("{line}"))?;
    let (bytes, gain) = diffuse_models::ace_music::master(&song.samples, threads);
    if let Some(keep) = words.option(&["--keep"]) {
        kept(Path::new(keep), &song, seed)?;
    }
    let partial = PathBuf::from(format!("{out}.partial"));
    std::fs::write(&partial, bytes).with_context(|| format!("{} cannot be written", partial.display()))?;
    std::fs::rename(&partial, out).with_context(|| format!("{out} cannot be written"))?;
    eprintln!(
        "{out}: {:.1} s of 48 kHz stereo, 24-bit, at -16 LUFS (a gain of {:.2} dB)",
        song.samples.len() as f64 / 2.0 / 48_000.0,
        20.0 * gain.log10()
    );
    Ok(())
}

/// What a song was made of, for checking it against its makers' pipeline: `song.txt` (the seed, the plan, the
/// condition, the windows and the codes), `song.f32` (the samples before the master) and each window's latents.
fn kept(folder: &Path, song: &diffuse_models::ace_music::Song, seed: u64) -> Result<()> {
    std::fs::create_dir_all(folder).with_context(|| format!("{} cannot be made", folder.display()))?;
    let c = &song.condition;
    let mut text = format!("seed {seed}\n");
    for (key, value) in [("bpm", &c.bpm), ("keyscale", &c.key), ("timesignature", &c.time_signature), ("language", &c.language)] {
        text += &format!("{key} {}\n", value.as_deref().unwrap_or(""));
    }
    text += &format!("duration {}\n", c.seconds);
    text += &format!("windows {}\n", song.windows.iter().map(|w| format!("{}-{}", w.start, w.end)).collect::<Vec<_>>().join(" "));
    text += &format!("codes {}\n", song.codes.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    text += &format!("caption {}\n", c.caption.replace('\n', " "));
    std::fs::write(folder.join("song.txt"), text)?;
    std::fs::write(folder.join("plan.txt"), &song.plan)?;
    std::fs::write(folder.join("lyrics.txt"), &c.lyrics)?;
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    std::fs::write(folder.join("song.f32"), floats(&song.samples))?;
    for (i, w) in song.windows.iter().enumerate() {
        std::fs::write(folder.join(format!("window{i}.f32")), floats(&w.latents))?;
    }
    Ok(())
}

fn video_files(folders: &[PathBuf]) -> [(&'static str, &'static str); 5] {
    let mut files = LTX;
    if find_in(folders, LTX[1].1).is_none() && find_in(folders, "ltx-2.5-distilled-q4.safetensors").is_some() {
        files[0].1 = "gemma4-12b-ltx-q4.safetensors";
        files[1].1 = "ltx-2.5-distilled-q4.safetensors";
    }
    files
}

fn video(words: &Words) -> Result<()> {
    words.only(&[
        "-o",
        "--out",
        "--size",
        "--frames",
        "--fps",
        "--seed",
        "--group",
        "--tile",
        "--tile-overlap",
        "--tile-frames",
        "--frame-overlap",
        "--lora",
        "--lora-strength",
        "--guide",
        "--guide-strength",
        "--stages",
        "--stage1-steps",
        "--stage2-steps",
        "--models",
        "--threads",
    ])?;
    ensure!(words.plain.len() == 2, "one prompt, in quotes\n{USAGE}");
    let out = words.option(&["-o", "--out"]).context("say where to write the clip: -o clip.avi")?;
    let extension = Path::new(out).extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
    ensure!(
        ["avi", "mp4", "mov", "mkv", "webm"].contains(&extension.as_str()),
        "a clip is written as .avi (here) or .mp4, .mov, .mkv, .webm (by ffmpeg): not {out}"
    );
    let encoded = extension != "avi";
    if encoded {
        let found =
            std::process::Command::new("ffmpeg").arg("-version").stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
        ensure!(found.is_ok_and(|s| s.success()), "ffmpeg makes a .{extension} and is not on the PATH: write -o clip.avi, or install ffmpeg");
    }
    let sides = |name: &str| -> Result<Option<(u32, u32)>> {
        words
            .option(&[name])
            .map(|text| {
                let sides = text.split_once(['x', 'X']).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
                sides.with_context(|| format!("{name} is written 768x512, not {text}"))
            })
            .transpose()
    };
    let (width, height) = sides("--size")?.unwrap_or((768, 512));
    // The sampling in windows: `--tile` of the video's pixels (the second stage's), `--tile-frames` of its frames
    // (both stages'), each sharing half by default.
    let (tile_width, tile_height) = sides("--tile")?.unwrap_or((0, 0));
    let tile_frames: u32 = words.number("--tile-frames", 0)?;
    let mut tiling = diffuse_models::ltx_pipeline::Tiling::new(tile_width, tile_height, tile_frames);
    if let Some((x, y)) = sides("--tile-overlap")? {
        tiling.overlap[..2].copy_from_slice(&[x, y]);
    }
    tiling.overlap[2] = words.number("--frame-overlap", tiling.overlap[2])?;
    let clock = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64 % (1 << 32)).unwrap_or(1);
    let stages: u32 = words.number("--stages", 2)?;
    ensure!(stages == 1 || stages == 2, "--stages is 1 or 2, not {stages}");
    let lora = match words.option(&["--lora"]) {
        Some(path) => {
            ensure!(Path::new(path).is_file(), "the LoRA {path} is not a file");
            Some((PathBuf::from(path), words.number("--lora-strength", 1.0f32)?))
        }
        None => None,
    };
    let frames: u32 = words.number("--frames", 121)?;
    let guide = match words.option(&["--guide"]) {
        Some(path) => {
            ensure!(lora.is_some(), "a guide video goes with the IC-LoRA trained on it: --lora");
            let full = guide_frames(path, width, height, frames)?;
            // (The first stage of two runs at half the size, and sees the guide there.)
            let half = if stages == 2 { Some(guide_frames(path, width / 2, height / 2, frames)?) } else { None };
            Some(diffuse_models::ltx_pipeline::Guide { frames: full, half, strength: words.number("--guide-strength", 1.0f32)? })
        }
        None => None,
    };
    let request = diffuse_models::ltx_pipeline::Request {
        prompt: words.plain[1].clone(),
        width,
        height,
        frames,
        fps: words.number("--fps", 24.0)?,
        seed: words.number("--seed", clock)?,
        group: words.number("--group", diffuse_models::ltx_transformer::Transformer::GROUP)?,
        tiling,
        lora,
        guide,
        one_stage: stages == 1,
    };
    ensure!([32, 64, 128].contains(&request.group), "--group is 32, 64 or 128, not {}", request.group);
    let threads: usize = words.number("--threads", 8)?;
    let folders = words.models()?;
    let mut files = Vec::new();
    for (what, name) in video_files(&folders) {
        let path = find_in(&folders, name).with_context(|| format!("LTX-2.5's {what} ({name}) is not under {}", shown(&folders)))?;
        files.push(WeightFile::open(&path).with_context(|| format!("{} cannot be read", path.display()))?);
    }
    if files[1].metadata().contains_key("diffuse.quantization") {
        ensure!(words.option(&["--group"]).is_none(), "--group is for packing BF16 weights only");
        eprintln!("Approximate LTX-2.5 with prepacked 4-bit affine weights, groups of 64");
    }
    let files: [WeightFile; 5] = files.try_into().map_err(|_| anyhow::anyhow!("five files"))?;
    writable(out)?;
    let gpu = Gpu::open()?;
    eprintln!(
        "LTX-2.5 distilled (the LTX-2 Community License), {}x{}, {} frames at {} a second, seed {}, on {} (driver {})",
        request.width, request.height, request.frames, request.fps, request.seed, gpu.caps.name, gpu.caps.driver
    );
    if let Some((path, strength)) = &request.lora {
        let guided =
            request.guide.as_ref().map_or(String::new(), |g| format!(", guided by {} at {}", words.option(&["--guide"]).unwrap_or(""), g.strength));
        eprintln!("with the LoRA {} at {strength}{guided}", path.display());
    }
    let start = Instant::now();
    let steps = [words.number("--stage1-steps", 8usize)?, words.number("--stage2-steps", 3usize)?];
    let clip = diffuse_models::ltx_pipeline::make_with_steps(&gpu, &files, &request, threads, steps, &mut |line| eprintln!("{line}"))?;
    let bytes = avi::avi(&clip.frames, clip.width, clip.height, clip.count, clip.fps, &clip.sound, 48_000);
    // Written beside the clip, then renamed (or encoded) over it.
    let partial = PathBuf::from(format!("{out}.partial.avi"));
    std::fs::write(&partial, bytes).with_context(|| format!("{} cannot be written", partial.display()))?;
    if encoded {
        let encoding = PathBuf::from(format!("{out}.partial.{extension}"));
        let codecs: &[&str] = match extension.as_str() {
            "webm" => &["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-c:a", "libopus", "-b:a", "192k"],
            _ => &["-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"],
        };
        let status = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-i"])
            .arg(&partial)
            .args(codecs)
            .arg(&encoding)
            .status()
            .context("ffmpeg did not start")?;
        ensure!(status.success(), "ffmpeg could not make {out}: the uncompressed clip is kept, {}", partial.display());
        std::fs::rename(&encoding, out).with_context(|| format!("{out} cannot be written"))?;
        std::fs::remove_file(&partial).ok();
    } else {
        std::fs::rename(&partial, out).with_context(|| format!("{out} cannot be written"))?;
    }
    eprintln!("{out}: {} frames of {}x{} and 48 kHz stereo sound, in {:.1} s", clip.count, clip.width, clip.height, start.elapsed().as_secs_f64());
    Ok(())
}

/// A video's size, frames a second and frames (`ffprobe`; the frames counted if the container does not say).
fn probed(path: &str) -> Result<(u32, u32, f32, Option<u32>)> {
    ensure!(Path::new(path).is_file(), "{path} is not a file");
    let output = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "default=noprint_wrappers=1",
            path,
        ])
        .output()
        .context("ffprobe reads the source and is not on the PATH")?;
    ensure!(output.status.success(), "ffprobe could not read {path}");
    let text = String::from_utf8_lossy(&output.stdout);
    let field = |name: &str| text.lines().find_map(|l| l.strip_prefix(&format!("{name}=")).map(str::trim));
    let width: u32 = field("width").and_then(|v| v.parse().ok()).with_context(|| format!("{path} has no video"))?;
    let height: u32 = field("height").and_then(|v| v.parse().ok()).with_context(|| format!("{path} has no video"))?;
    let fps = field("r_frame_rate")
        .and_then(|v| match v.split_once('/') {
            Some((n, d)) => Some(n.parse::<f64>().ok()? / d.parse::<f64>().ok()?),
            None => v.parse().ok(),
        })
        .filter(|f| f.is_finite() && *f > 0.0)
        .with_context(|| format!("{path}: no frame rate"))?;
    Ok((width, height, fps as f32, field("nb_frames").and_then(|v| v.parse().ok())))
}

/// `diffuse hdr`: the makers' SDR-to-HDR IC-LoRA pipeline (without its seam keyframes).
fn hdr(words: &Words) -> Result<()> {
    use diffuse_models::hdr::{Exr, Source};
    words.only(&[
        "-o",
        "--out",
        "--input-colorspace",
        "--exr-colorspace",
        "--exr-depth",
        "--frames",
        "--seed",
        "--group",
        "--tile",
        "--tile-overlap",
        "--tile-frames",
        "--frame-overlap",
        "--models",
        "--threads",
    ])?;
    ensure!(words.plain.len() == 2, "one source video\n{USAGE}");
    let input = words.plain[1].as_str();
    let out = words.option(&["-o", "--out"]).context("say where to write the HLG master: -o clip_hdr.mp4")?;
    ensure!(
        out.to_ascii_lowercase().ends_with(".mp4") || out.to_ascii_lowercase().ends_with(".mov"),
        "the HLG master is an .mp4 or a .mov: not {out}"
    );
    let space = match words.option(&["--input-colorspace"]).unwrap_or("srgb_gamma") {
        "srgb_gamma" => Source::SrgbGamma,
        "srgb" => Source::SrgbLinear,
        other => bail!("--input-colorspace is srgb_gamma (display-referred SDR) or srgb (linear Rec.709), not {other}"),
    };
    let exr = match words.option(&["--exr-colorspace"]).unwrap_or("acescg") {
        "acescg" => Exr::Acescg,
        "acescct" => Exr::Acescct,
        "srgb_linear" => Exr::SrgbLinear,
        other => bail!("--exr-colorspace is acescg, acescct or srgb_linear, not {other}"),
    };
    let depth: u32 = words.number("--exr-depth", 16)?;
    ensure!(depth == 16 || depth == 32, "--exr-depth is 16 (half floats) or 32, not {depth}");
    let half = depth == 16;
    let sides = |name: &str| -> Result<Option<(u32, u32)>> {
        words
            .option(&[name])
            .map(|text| {
                let sides = text.split_once(['x', 'X']).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
                sides.with_context(|| format!("{name} is written 1024x576, not {text}"))
            })
            .transpose()
    };
    let (tile_width, tile_height) = sides("--tile")?.unwrap_or((0, 0));
    let mut tiling = diffuse_models::ltx_pipeline::Tiling::new(tile_width, tile_height, words.number("--tile-frames", 0)?);
    if let Some((x, y)) = sides("--tile-overlap")? {
        tiling.overlap[..2].copy_from_slice(&[x, y]);
    }
    tiling.overlap[2] = words.number("--frame-overlap", tiling.overlap[2])?;
    let threads: usize = words.number("--threads", 8)?;
    let folders = words.models()?;
    let mut paths = Vec::new();
    for (what, name) in HDR {
        paths.push(find_in(&folders, name).with_context(|| format!("the HDR pipeline's {what} ({name}) is not under {}", shown(&folders)))?);
    }

    // The source at its size, padded as the makers pad it (`align_resolution` with reflection to multiples of 32,
    // `round_up_frames_to_grid` with the last frame again), cropped back after.
    let (width, height, fps, count) = probed(input)?;
    ensure!(width.is_multiple_of(2) && height.is_multiple_of(2), "{input} is {width}x{height}: the HLG master's 4:2:0 takes even sides");
    let cap: u32 = words.number("--frames", count.unwrap_or(u32::MAX))?;
    let output = std::process::Command::new("ffmpeg")
        .args(["-loglevel", "error", "-i", input, "-frames:v", &cap.to_string(), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stderr(std::process::Stdio::inherit())
        .output()
        .context("ffmpeg reads the source and is not on the PATH")?;
    ensure!(output.status.success(), "ffmpeg could not read {input}");
    let frame = (width * height * 3) as usize;
    let real = (output.stdout.len() / frame) as u32;
    ensure!(real >= 1, "{input} has no frames");
    let (gen_w, gen_h, gen_f) = (width.next_multiple_of(32), height.next_multiple_of(32), (real - 1).next_multiple_of(8) + 1);
    ensure!(gen_h - height < height && gen_w - width < width, "{input} is too small to pad to multiples of 32");
    let mut source = Vec::with_capacity((gen_w * gen_h * 3 * gen_f) as usize);
    for t in 0..gen_f {
        let f = &output.stdout[(t.min(real - 1) as usize) * frame..][..frame];
        // (Reflection past the bottom and right edges, the edge itself not repeated: torch's `reflect`.)
        let reflect = |i: u32, n: u32| if i < n { i } else { 2 * (n - 1) - i };
        for y in 0..gen_h {
            let row = reflect(y, height) as usize;
            for x in 0..gen_w {
                let at = (row * width as usize + reflect(x, width) as usize) * 3;
                source.extend_from_slice(&f[at..at + 3]);
            }
        }
    }
    drop(output);
    let request = diffuse_models::ltx_pipeline::HdrRequest {
        source,
        space,
        width: gen_w,
        height: gen_h,
        frames: gen_f,
        fps,
        seed: words.number("--seed", 10)?,
        group: words.number("--group", diffuse_models::ltx_transformer::Transformer::GROUP)?,
        tiling,
        lora: paths[2].clone(),
        embedding: paths[3].clone(),
    };
    ensure!([32, 64, 128].contains(&request.group), "--group is 32, 64 or 128, not {}", request.group);
    let files = [WeightFile::open(&paths[0])?, WeightFile::open(&paths[1])?];

    // The EXR frames in a folder beside the master, written to a temporary one renamed when every frame is there;
    // the master through ffmpeg (libx265, 10-bit, BT.2020 HLG, the makers' settings), written beside and renamed.
    let out_path = Path::new(out);
    let stem = out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("hdr");
    let folder = out_path.with_file_name(format!("{stem}_{}_exr", exr.label()));
    let staging = out_path.with_file_name(format!(".{stem}_{}_exr.partial", exr.label()));
    if staging.exists() {
        std::fs::remove_dir_all(&staging).with_context(|| format!("{} cannot be emptied", staging.display()))?;
    }
    std::fs::create_dir_all(&staging).with_context(|| format!("{} cannot be made", staging.display()))?;
    let partial = out_path.with_file_name(format!("{stem}.partial.{}", out_path.extension().and_then(|e| e.to_str()).unwrap_or("mp4")));
    // (The makers' x265 settings, its own log quiet: what it prints is not ffmpeg's to silence.)
    let x265 = "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited:repeat-headers=1:info=0:log-level=error";
    let mut encoder = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p10le",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &fps.to_string(),
            "-i",
            "-",
        ])
        .args(["-c:v", "libx265", "-crf", "12", "-preset", "ultrafast", "-x265-params", x265, "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"])
        .args([
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "arib-std-b67",
            "-colorspace",
            "bt2020nc",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
        ])
        .arg(&partial)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .context("ffmpeg writes the HLG master and is not on the PATH")?;
    let mut pipe = encoder.stdin.take().context("ffmpeg's input")?;

    let gpu = Gpu::open()?;
    eprintln!(
        "LTX-2.5 SDR-to-HDR (the LTX-2 Community License), {width}x{height} ({gen_w}x{gen_h} made), {real} frames ({gen_f} made) at {fps}, seed {}, on {} (driver {})",
        request.seed, gpu.caps.name, gpu.caps.driver
    );
    let start = Instant::now();
    let (w, h) = (width as usize, height as usize);
    let written = std::thread::scope(|scope| -> Result<u32> {
        // The frames go to a thread that writes them while the next are decoded.
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Vec<f32>)>(4);
        let staging = &staging;
        let writer = scope.spawn(move || -> Result<u32> {
            use std::io::Write as _;
            let mut n = 0;
            for (t, codes) in rx {
                let pixels: Vec<f32> = codes.as_chunks::<3>().0.iter().flat_map(|p| exr.pixel(*p)).collect();
                diffuse_models::hdr::write_exr(&staging.join(format!("frame_{t:05}.exr")), &pixels, w, h, exr, half)?;
                let (y, u, v) = diffuse_models::hdr::hlg_planes(&codes, w, h);
                let mut bytes = Vec::with_capacity((y.len() + u.len() + v.len()) * 2);
                for plane in [&y, &u, &v] {
                    bytes.extend(plane.iter().flat_map(|c| c.to_le_bytes()));
                }
                pipe.write_all(&bytes).context("ffmpeg stopped taking the master's frames")?;
                n += 1;
            }
            Ok(n)
        });
        let made = diffuse_models::ltx_pipeline::make_hdr(&gpu, &files, &request, threads, &mut |line| eprintln!("{line}"), &mut |t, codes| {
            if t >= real as usize {
                return Ok(());
            }
            // (Cropped back to the source's size.)
            let mut cropped = Vec::with_capacity(w * h * 3);
            for row in codes.chunks(gen_w as usize * 3).take(h) {
                cropped.extend_from_slice(&row[..w * 3]);
            }
            tx.send((t, cropped)).map_err(|_| anyhow::anyhow!("the frames' writer stopped"))
        });
        drop(tx);
        let n = writer.join().map_err(|_| anyhow::anyhow!("the frames' writer failed"))??;
        made?;
        Ok(n)
    });
    let written = match written {
        Ok(n) => n,
        Err(e) => {
            encoder.kill().ok();
            return Err(e);
        }
    };
    let status = encoder.wait().context("ffmpeg did not finish")?;
    ensure!(status.success() && written == real, "ffmpeg could not make {out}");
    std::fs::rename(&partial, out_path).with_context(|| format!("{out} cannot be written"))?;
    if folder.exists() {
        let old = out_path.with_file_name(format!(".{stem}_{}_exr.previous", exr.label()));
        std::fs::rename(&folder, &old).with_context(|| format!("{} cannot be replaced", folder.display()))?;
        std::fs::rename(&staging, &folder)?;
        std::fs::remove_dir_all(&old).ok();
    } else {
        std::fs::rename(&staging, &folder).with_context(|| format!("{} cannot be written", folder.display()))?;
    }
    eprintln!("{out} and {}: {real} frames of {width}x{height}, in {:.1} s", folder.display(), start.elapsed().as_secs_f64());
    Ok(())
}

/// A guide video's first `frames` frames as RGB bytes of `width x height`, read by ffmpeg as the makers prepare one
/// (`resize_and_center_crop`): scaled to cover the size (lanczos, as Refine-Details' card asks), then its middle.
fn guide_frames(path: &str, width: u32, height: u32, frames: u32) -> Result<Vec<u8>> {
    ensure!(Path::new(path).is_file(), "the guide {path} is not a file");
    let scale = format!("scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}");
    let output = std::process::Command::new("ffmpeg")
        .args(["-loglevel", "error", "-i", path, "-frames:v", &frames.to_string(), "-vf", &scale, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stderr(std::process::Stdio::inherit())
        .output()
        .context("ffmpeg reads the guide video and is not on the PATH")?;
    ensure!(output.status.success(), "ffmpeg could not read {path}");
    let got = output.stdout.len() / (width * height * 3) as usize;
    ensure!(got >= frames as usize, "{path} has {got} frames, the clip {frames}");
    Ok(output.stdout)
}

fn models(words: &Words) -> Result<()> {
    words.only(&["--models"])?;
    let folders = words.models()?;
    println!("under {}:", shown(&folders));
    for model in &MODELS {
        let sampling = model.guidance.map_or("no guidance".to_string(), |g| format!("guidance {g}"));
        println!("{} ({}): {} steps, {sampling}", model.name, model.title, model.steps);
        for (what, name) in model.files {
            match find_in(&folders, name) {
                Some(path) => println!("  {what:<13} {}", path.display()),
                None => println!("  {what:<13} missing: {name}"),
            }
        }
    }
    match ace_music_folder(&folders) {
        Some(path) => println!("music (ACE Music V1 Flash, \"ACE Music\", https://acemusic.ai): {}", path.display()),
        None => println!("music (ACE Music V1 Flash, \"ACE Music\", https://acemusic.ai): missing: {ACE_MUSIC}"),
    }
    println!("video (LTX-2.5 distilled, the LTX-2 Community License)");
    for (what, name) in video_files(&folders) {
        match find_in(&folders, name) {
            Some(path) => println!("  {what:<13} {}", path.display()),
            None => println!("  {what:<13} missing: {name}"),
        }
    }
    println!("hdr (LTX-2.5 SDR-to-HDR IC-LoRA, the LTX-2 Community License)");
    for (what, name) in HDR {
        match find_in(&folders, name) {
            Some(path) => println!("  {what:<13} {}", path.display()),
            None => println!("  {what:<13} missing: {name}"),
        }
    }
    println!("edit (Qwen-Image-Edit 2511 and 2509, Apache-2.0)");
    for name in QWEN_EDIT {
        match find_in(&folders, &format!("{name}/transformer")) {
            Some(path) => println!("  {name:<21} {}", path.display()),
            None => println!("  {name:<21} missing: {name}/transformer"),
        }
    }
    println!("upscale (Kandinsky ImageSR 2.0): x1, x2 or x4, creativity 0 to 8");
    for (what, name) in UPSCALER {
        match find_in(&folders, name) {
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
    let memory = if cfg!(all(target_os = "macos", target_arch = "aarch64")) { "GiB recommended working set" } else { "GB of its own" };
    println!("{} (driver {}), {:.1} {memory}", c.name, c.driver, c.vram as f64 / (1u64 << 30) as f64);
    println!("matrix units: {}; bf16 on them: {}", if c.coop { "yes" } else { "no" }, if c.coop_bf16 { "yes" } else { "no" });
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words = Words::read(&args)?;
    match words.plain.first().map(String::as_str) {
        Some("image") => image(&words),
        Some("upscale") => upscale(&words),
        Some("edit") => edit(&words),
        Some("music") => music(&words),
        Some("video") => video(&words),
        Some("hdr") => hdr(&words),
        Some("--version" | "version") => {
            println!(
                "diffuse {}\nMusic by ACE Music V1 Flash: \"ACE Music\", https://acemusic.ai\nIdeogram 4.6 dev's weights: the Ideogram Non-Commercial Model Agreement, Copyright (c) Ideogram, Inc.\nLTX-2.5's weights: the LTX-2 Community License, Lightricks Ltd.",
                env!("CARGO_PKG_VERSION")
            );
            Ok(())
        }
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
    fn several_pictures_are_numbered() {
        assert_eq!(numbered("out/fox.png", 1), [PathBuf::from("out/fox.png")]);
        assert_eq!(numbered("out/fox.png", 2), [Path::new("out").join("fox-1.png"), Path::new("out").join("fox-2.png")]);
        assert_eq!(numbered("fox", 2)[1], PathBuf::from("fox-2"));
        assert_eq!(numbered("a.b.png", 3)[2], PathBuf::from("a.b-3.png"));
    }

    #[test]
    fn sizes_are_read_and_refused_by_reason() {
        assert_eq!((size("1024x768").unwrap(), size("512X512").unwrap()), ((1024, 768), (512, 512)));
        assert_eq!((size("1280x720").unwrap(), size("256x128").unwrap()), ((1280, 720), (256, 128)));
        for wrong in ["1024", "1000x1000", "128x128", "0x16", "axb"] {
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
        // No model is whole yet, and each says what it misses.
        let (other, folders) = (root.join("vae"), [root.clone()]);
        assert!(Model::chosen(None, &folders).is_err() && Model::chosen(Some("nothing"), &folders).is_err());
        let missing = MODELS[1].found(&folders).unwrap_err();
        assert!(
            missing.contains("qwen_3_4b.safetensors") && missing.contains("flux-2-klein-base-4b.safetensors") && !missing.contains("vae"),
            "{missing}"
        );
        // With the base model's files only, it is the one chosen; with the distilled one's too, that one.
        for name in ["qwen_3_4b.safetensors", "flux-2-klein-base-4b.safetensors"] {
            std::fs::write(root.join(name), b"x").unwrap();
        }
        assert_eq!(Model::chosen(None, &folders).unwrap().0.name, "klein-base");
        assert!(Model::chosen(Some("klein"), &folders).is_err());
        // A file is taken from the first folder that holds it; a folder without it is passed over.
        assert_eq!(find_in(&[other.clone(), root.clone()], "qwen_3_4b.safetensors"), Some(root.join("qwen_3_4b.safetensors")));
        assert_eq!(find_in(&[other.clone(), root.clone()], "flux2-vae.safetensors"), Some(inside.join("flux2-vae.safetensors")));
        std::fs::write(root.join("flux-2-klein-4b.safetensors"), b"x").unwrap();
        let (model, paths) = Model::chosen(None, &folders).unwrap();
        assert_eq!((model.name, paths.len(), model.guidance), ("klein", 3, None));
        assert_eq!(Model::chosen(Some("klein-base"), &folders).unwrap().0.steps, 50);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
