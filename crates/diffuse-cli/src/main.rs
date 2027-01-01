//! `diffuse`, the command.
//!
//!   diffuse image "a prompt" -o picture.png [--models <folder>] [--model klein|klein-base|z-image|ideogram|krea2-turbo|krea2|flux3|flux3-base|moss|moss-base]
//!                 [--also-prompt "another prompt"]... [--size 1024x1024] [--steps 4] [--guidance 4] [--distill 2|4] [--seed 1] [--count 1]
//!                 [--products bf16|i8|f8] [--negative "a prompt"] [--sigmas 1,0.91] [--cache [0.1]] [--threads 8]
//!
//! `--products i8` (FLUX.2 Klein, Z-Image, Ideogram, Krea 2, FLUX 3 Klein and MOSS-Image, on NVIDIA's cards from Ampere on) runs the transformer's large products in 8-bit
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
//! Krea 2 (`--model krea2-turbo`, 8 steps, or `--model krea2`, the Raw model's 52 guided steps) is ComfyUI's files of it
//! (`Comfy-Org/Krea-2`). Krea 2 is licensed under the Krea 2 Community License Agreement. For more information, visit
//! https://krea.ai/krea-2-licensing. Commercial use is free only for a company (with its affiliates) whose yearly
//! revenue is under US$1M; whoever runs it must have content filters in place, or review what it makes, against
//! unlawful and prohibited pictures (this command has none of its own), say that a picture is made by AI where the law
//! asks for it, and follow Krea's Acceptable Use Policy (NOTICE).
//!
//! FLUX 3 Image Klein (`--model flux3`, the distilled model's 16 steps, or `--model flux3-base`, 50 guided steps) is its
//! makers' files for ComfyUI (`black-forest-labs/flux-3-image-klein-comfy`). It is made for prompts that describe the whole
//! picture; its makers' prompt upsampler, which writes such a caption from a short one, is not run. Its weights are under the
//! FLUX Kommunity License: free for non-commercial use, and for commercial use only by those whose yearly revenue, with
//! their affiliates', is under US$5M; they must have content filters in place, or review what it makes before it is
//! shown, against unlawful and infringing content (this command has none of its own), and say that a picture is made by AI
//! where the law asks for it. No military, surveillance or biometric use, and neither the model nor its pictures may be
//! used to improve another model that does what it does (NOTICE).
//!
//! `--cache` skips the steps expected to change little (`step_cache`), in samplings of 12 steps or more: faster, and a
//! picture near the whole sampling's, not the same. A larger number skips more.
//!
//! `--reference` (Klein) shows the model pictures to make the image from; `--image` begins the sampling from one,
//! `--strength` of the way to noise, and `--mask` (white: made anew) keeps the rest of it; `--control` (Z-Image)
//! makes the image follow a pose, a depth map or edges.
//!
//! MOSS-Image (`--model moss`, the instruction-tuned one, or `moss-base`) is ComfyUI's files or its makers' folders. Its
//! few-step LoRAs are given with `--lora`, `--guidance 1` (no second pass) and their steps; `--sigmas` gives the noise
//! levels instead of the makers' schedule, for a LoRA trained at its own (the 2-step one: `--sigmas 1,0.91`).
//! `--negative` is the prompt the guidance leads away from.
//!
//! With `--also-prompt` Klein repeats the same seeds for another prompt, still loading each model once.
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
//!                 [--lora file.safetensors[:STRENGTH]]... [--guide clip.mp4] [--guide-strength 1]
//!                 [--image picture.png@FRAME[:STRENGTH][:replace|:guide]]... [--image-crf 18]
//!                 [--dev plain|fine] [--steps 30] [--guidance 3] [--sound-guidance 7] [--negative "what to avoid"] [--cache [0.1]]
//!                 [--chunk 97] [--carry 25] [--extend clip.mp4] [--sound voice.wav]
//!                 [--retake clip.mp4 --from 1.5 --to 3 [--keep picture|sound]] [--dfr 1|2|4]
//!                 [--decoder conv|diffusion] [--stages 2|1|3] [--stage1-steps 8] [--stage2-steps 3] [--models <folder>] [--threads 8]
//!                                          a clip and its sound with LTX-2.5 (distilled, two stages): its
//!                                          published files (`Lightricks/LTX-2.5`), under the LTX-2 Community
//!                                          License. An AVI is written here (uncompressed); an MP4, MOV, MKV or
//!                                          WebM by ffmpeg, when it is on the PATH. `--tile` samples the
//!                                          second stage in windows of so many pixels, `--tile-frames` both
//!                                          stages in windows of so many frames, fused at every step.
//!                                          `--lora` adds LoRAs, as many as wanted; with `--guide`, the first is
//!                                          an IC-LoRA that makes the clip from that video (read by ffmpeg, scaled to cover the
//!                                          size and cropped), seen by the first stage and, when the windows
//!                                          split the picture, by the second; `--stages 1` samples once at the
//!                                          size, from noise (Refine-Details' recipe). `--image` makes it
//!                                          from pictures, as many as wanted: one at frame 0 is its first
//!                                          frame, one at any other frame (`@60`), time (`@2.5s`) or its end
//!                                          (`@last`) guides it there, one before its start (`@-1s`) is a
//!                                          reference it follows without showing it. `--chunk` makes a long
//!                                          clip in chunks of so many frames, each going on from the last
//!                                          `--carry` of the one before; `--extend` goes on from an existing
//!                                          clip (`--frames`: how many are added); `--sound` makes the clip go
//!                                          with a sound; `--retake` makes a part of an existing clip again,
//!                                          its pictures, its sound (`--keep` the other as it is) or both.
//!                                          `--dfr` is the makers' slower way for more detail (DFR), at so many
//!                                          times the frames a second; with `--stages 3`, its last pass doubles
//!                                          the size. `--decoder diffusion` decodes the pictures with the makers'
//!                                          diffusion decoder, which sees DFR's keyframes
//!                                          `--sparse 1` spares the attention of the full-size stages, for large
//!                                          and long clips: faster, and another clip
//!   diffuse sound "a prompt" -o sound.wav [--seconds 5] [--seed 1] [--lora file.safetensors[:STRENGTH]]...
//!                 [--group 128] [--models <folder>] [--threads 8]
//!                                          a sound without a video, with LTX-2.5's audio half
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
//!   diffuse models [--models <folder>] [--format text|json]
//!                                          which of each model's files are in the folder (json: for a program)
//!   diffuse gpu                            the card the engine would run on
//!   diffuse worker [--keep 8]              commands read as lines of JSON on its input, one after another, the
//!                                          card opened once and models kept on it between them (`worker.rs`)
//!
//! The models' files are looked for by name under `--models` (or the `DIFFUSE_MODELS` variable: one folder, or
//! several written as a `PATH` is), in each folder and the folders inside it: a ComfyUI `models` folder is laid
//! out right. A model published as a folder of folders (Z-Image: `Z-Image/transformer`, its weights in shards) is
//! looked for by its folder's name the same way. Without `--model`, the first model whose files are all there is
//! the one run.

use anyhow::{Context, Result, bail, ensure};
use diffuse_models::flux2::{Klein, Products};
use diffuse_models::flux2_vae::Latents;
use diffuse_models::flux3::{self, Klein3};
use diffuse_models::flux3_pipeline;
use diffuse_models::ideogram;
use diffuse_models::ideogram_pipeline;
use diffuse_models::inputs::{self, Picture};
use diffuse_models::kandinsky_flash;
use diffuse_models::kandinsky_sr::KandinskySr;
use diffuse_models::kandinsky_sr_pipeline::Upscaler;
use diffuse_models::klein;
use diffuse_models::krea2;
use diffuse_models::krea2_pipeline;
use diffuse_models::lora::{self, Lora};
use diffuse_models::ltx_dfr::{self, Dfr};
use diffuse_models::ltx_pipeline::{LoraWeights, Retake, Stereo, Taken};
use diffuse_models::moss::Moss;
use diffuse_models::moss_pipeline;
use diffuse_models::progress::Watch;
use diffuse_models::qwen3::Qwen3;
use diffuse_models::sampler::{self, Kept, Move, Sampler};
use diffuse_models::step_cache::StepCache;
use diffuse_models::zimage_pipeline;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use serde_json::{Value, json};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

mod avi;
mod worker;
use std::time::Instant;
use worker::Resident;

/// A model the command runs: its name here and its makers', its files (what each is, and its name as its
/// makers ship it: a file, or a folder of a file's shards; other names it goes by after a `|`), and its makers' sampling: the steps, and the guidance,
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
    Krea2(krea2_pipeline::Variant),
    Flux3,
    Moss,
}

/// The fastest first: it is the one run when no `--model` is given and its files are there.
const MODELS: [Model; 10] = [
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
    // (Comfy-Org/Krea-2 as published: Qwen3-VL-4B, the transformer, Qwen-Image's autoencoder.)
    Model {
        name: "krea2-turbo",
        title: "Krea 2 Turbo",
        family: Family::Krea2(krea2_pipeline::Variant::Turbo),
        files: [
            ("text encoder", "qwen3vl_4b_bf16.safetensors"),
            ("transformer", "krea2_turbo_bf16.safetensors"),
            ("autoencoder", "qwen_image_vae.safetensors"),
        ],
        steps: krea2::TURBO_STEPS,
        guidance: None,
    },
    Model {
        name: "krea2",
        title: "Krea 2 Raw",
        family: Family::Krea2(krea2_pipeline::Variant::Raw),
        files: [
            ("text encoder", "qwen3vl_4b_bf16.safetensors"),
            ("transformer", "krea2_raw_bf16.safetensors"),
            ("autoencoder", "qwen_image_vae.safetensors"),
        ],
        steps: krea2::RAW_STEPS,
        guidance: Some(krea2::RAW_GUIDANCE),
    },
    // (black-forest-labs/flux-3-image-klein-comfy as published: Qwen3-VL-4B, the same tensors as Krea 2's, and FLUX.2's
    // autoencoder.)
    Model {
        name: "flux3",
        title: "FLUX 3 Image Klein",
        family: Family::Flux3,
        files: [
            ("text encoder", "qwen3vl_4b_bf16.safetensors"),
            ("transformer", "flux3-image-klein-bf16.safetensors"),
            ("autoencoder", "flux2-vae.safetensors"),
        ],
        steps: flux3::STEPS,
        guidance: None,
    },
    Model {
        name: "flux3-base",
        title: "FLUX 3 Image Klein (base)",
        family: Family::Flux3,
        files: [
            ("text encoder", "qwen3vl_4b_bf16.safetensors"),
            ("transformer", "flux3-image-klein-base-bf16.safetensors"),
            ("autoencoder", "flux2-vae.safetensors"),
        ],
        steps: flux3::BASE_STEPS,
        guidance: Some(flux3::BASE_GUIDANCE),
    },
    // (OpenMOSS-Team/MOSS-Image-SFT and -Base, as ComfyUI's files or their makers' folders: their text encoder is
    // Qwen3.5 9B's text tower, their autoencoder FLUX.2's with its small decoder.)
    Model {
        name: "moss",
        title: "MOSS-Image (SFT)",
        family: Family::Moss,
        files: [
            ("text encoder", "qwen3.5_9b_bf16.safetensors|MOSS-Image-SFT/text_encoder|MOSS-Image-Base/text_encoder"),
            ("transformer", "moss_image_sft_bf16.safetensors|MOSS-Image-SFT/transformer"),
            ("autoencoder", MOSS_VAE),
        ],
        steps: Moss::STEPS,
        guidance: Some(Moss::GUIDANCE),
    },
    Model {
        name: "moss-base",
        title: "MOSS-Image (base)",
        family: Family::Moss,
        files: [
            ("text encoder", "qwen3.5_9b_bf16.safetensors|MOSS-Image-Base/text_encoder|MOSS-Image-SFT/text_encoder"),
            ("transformer", "moss_image_base_bf16.safetensors|MOSS-Image-Base/transformer"),
            ("autoencoder", MOSS_VAE),
        ],
        steps: Moss::STEPS,
        guidance: Some(Moss::GUIDANCE),
    },
];

const MOSS_VAE: &str =
    "flux2-vae_small.safetensors|MOSS-Image-SFT/vae/diffusion_pytorch_model.safetensors|MOSS-Image-Base/vae/diffusion_pytorch_model.safetensors";

/// LTX-2.5's files (Lightricks/LTX-2.5 as published), in the order `ltx_pipeline::make` takes them.
const LTX: [(&str, &str); 5] = [
    ("text encoder", "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"),
    ("transformer", "ltx-2.5-22b-distilled-transformer-bf16.safetensors"),
    ("upsampler", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
    ("video vae", "ltx-2.5-video-vae-conv-bf16.safetensors"),
    ("audio vae", "ltx-2.5-audio-vae-bf16.safetensors"),
];

/// The diffusion decoder's file (`--decoder diffusion`): the video autoencoder's other decoder.
const LTX_DIFFUSION: (&str, &str) = ("diffusion decoder", "ltx-2.5-video-vae-bf16.safetensors");

/// What the dev model has of its own (`--dev`): its transformer, and the LoRA that makes the second stage distilled.
const LTX_DEV: [(&str, &str); 2] =
    [("dev transformer", "ltx-2.5-22b-dev-transformer-bf16.safetensors"), ("distilled LoRA", "ltx-2.5-22b-distilled-lora-450-bf16.safetensors")];

/// What DFR has of its own (`--dfr`): the LoRA of its second stage and its last pass, and the upscaler of its rounds.
const LTX_DFR: [(&str, &str); 2] = [
    ("detailing LoRA", "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors"),
    ("temporal upscaler", "ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors"),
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

const USAGE: &str = "diffuse image \"a prompt\" -o picture.png [--also-prompt \"another prompt\"]... [--models <folder>] [--model klein|klein-base|z-image|ideogram|krea2-turbo|krea2|flux3|flux3-base|moss|moss-base] [--size 1024x1024] [--steps 4] [--guidance 4] [--distill 2|4] [--seed 1] [--count 1] [--products bf16|i8|f8]
              [--lora style.safetensors[:0.8]]... [--sampler euler|euler-ancestral|lcm|er-sde|res-2s|res-2m] [--negative \"a prompt\"] [--sigmas 1,0.91] [--cache [0.1]]
              [--reference picture.png]... [--image picture.png [--strength 0.6] [--mask mask.png]]
              [--control pose.png [--control-strength 1] [--control-model <file>]]
diffuse upscale picture.png -o larger.png [--model 4b|flash] [--scale 4] [--creativity 4] [--models <folder>]
diffuse edit picture.png \"an instruction\" -o edited.png [--model 2511|2509] [--negative \" \"] [--steps 40] [--cfg 4] [--size 1024x1024] [--seed 1]
             [--lora turbo.safetensors[:1]]... [--shift 3] [--sampler euler|...] [--cache [0.1]] [--group 128|32] [--models <folder>]
             [--reference another.png]... [--mask mask.png]
diffuse edit picture.png [more.png]... \"an instruction\" -o edited.png --model flux3|flux3-base [--steps 16] [--guidance 4] [--size 1024x1024] [--seed 1] [--count 1]
             [--products bf16|i8|f8] [--lora style.safetensors[:1]]... [--sampler euler|...] [--mask mask.png] [--cache [0.1]] [--models <folder>]
diffuse music \"a caption\" -o song.wav [--lyrics lyrics.txt|\"the lyrics\"] [--seconds 60] [--bpm 120] [--key \"C major\"] [--time-signature 4] [--language en] [--seed 1] [--lm-bits 4|16] [--models <folder>]
diffuse video \"a prompt\" -o clip.avi|clip.mp4 [--size 768x512] [--frames 121] [--fps 24] [--seed 1] [--group 128|32] [--models <folder>]
              [--tile 768x512] [--tile-overlap 384x256] [--tile-frames 49] [--frame-overlap 24]
              [--lora file.safetensors[:STRENGTH]]... [--guide clip.mp4] [--guide-strength 1]
              [--image picture.png@FRAME[:STRENGTH][:replace|:guide]]... [--image-crf 18] [--stages 2|1] [--stage1-steps 8] [--stage2-steps 3]
              [--dev plain|fine] [--steps 30] [--guidance 3] [--sound-guidance 7] [--negative \"what to avoid\"] [--cache [0.1]]
              [--chunk 97] [--carry 25] [--extend clip.mp4] [--sound voice.wav] [--retake clip.mp4 --from 1.5 --to 3 [--keep picture|sound]]
              [--dfr 1|2|4 [--stages 2|3]] [--decoder conv|diffusion] [--sparse 1]
diffuse sound \"a prompt\" -o sound.wav [--seconds 5] [--seed 1] [--lora file.safetensors[:STRENGTH]]... [--group 128|32] [--models <folder>]
diffuse hdr clip.mp4 -o clip_hdr.mp4 [--input-colorspace srgb_gamma|srgb] [--exr-colorspace acescg|acescct|srgb_linear] [--exr-depth 16|32] [--frames 385] [--seed 10]
            [--group 128|32] [--tile 1024x576] [--tile-overlap 512x288] [--tile-frames 49] [--frame-overlap 24] [--models <folder>]
diffuse models [--models <folder>] [--format text|json]
diffuse gpu
diffuse worker [--keep 8]   (reads {\"id\": 1, \"args\": [\"image\", ...]} a line on its input; models stay loaded between them)

Music by ACE Music V1 Flash: \"ACE Music\", https://acemusic.ai (the ACE Music v1 Flash Community License Agreement).
Ideogram 4.6 dev's weights are under the Ideogram Non-Commercial Model Agreement, Copyright (c) Ideogram, Inc.
Krea 2 is licensed under the Krea 2 Community License Agreement. For more information, visit https://krea.ai/krea-2-licensing.
  Commercial use only under US$1M of yearly revenue (the whole company's); you must filter or review what it makes for unlawful
  and prohibited content (this command does not), say that pictures are made by AI where the law asks, and follow Krea's
  Acceptable Use Policy.
FLUX 3 Image Klein's weights are licensed by Black Forest Labs Inc. under the FLUX Kommunity License. Copyright Black Forest Labs Inc.
  Commercial use only under US$5M of yearly revenue (with affiliates), and then you must filter or review what it makes for
  unlawful and infringing content (this command does not) and say that pictures are made by AI where the law asks. No
  military, surveillance or biometric use; neither the model nor its pictures may improve another model of its kind.
LTX-2.5's weights are under the LTX-2 Community License (Lightricks): free under US$10M of yearly revenue.";

impl Model {
    /// Its files under `folders`, in the order of `files`, or what is missing of them.
    fn found(&self, folders: &[PathBuf]) -> std::result::Result<Vec<PathBuf>, String> {
        let paths: Vec<Option<PathBuf>> = self.files.iter().map(|(_, name)| find_in(folders, name)).collect();
        let missing: Vec<String> = self
            .files
            .iter()
            .zip(&paths)
            .filter(|(_, path)| path.is_none())
            .map(|((what, name), _)| format!("the {what}'s file, {}", either(name)))
            .collect();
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

/// The file of that name under the first of `folders` that holds it: of the first of its names, where it has several
/// (`a|b`), that is there.
fn find_in(folders: &[PathBuf], name: &str) -> Option<PathBuf> {
    name.split('|').find_map(|name| folders.iter().find_map(|folder| find(folder, name, 4)))
}

/// A file's names as they are said.
fn either(name: &str) -> String {
    name.replace('|', " or ")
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
        if let [flag] = args
            && matches!(flag.as_str(), "--version" | "--help" | "-h")
        {
            return Ok(Self { plain: vec![flag.clone()], options: Vec::new() });
        }
        let (mut plain, mut options, mut i) = (Vec::new(), Vec::new(), 0);
        while i < args.len() {
            // (The one option whose value may be left out: what follows it is one when it is a number.)
            if args[i] == CACHE && args.get(i + 1).is_none_or(|value| value.parse::<f64>().is_err()) {
                options.push((args[i].clone(), StepCache::THRESHOLD.to_string()));
                i += 1;
            } else if args[i].starts_with('-') && args[i].len() > 1 {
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
    /// The threshold steps are skipped at (`--cache`), if any may be, for a sampling of so many steps.
    fn cache(&self, sampler: Sampler, steps: u32) -> Result<Option<f64>> {
        let Some(threshold) = self.option(&[CACHE]) else { return Ok(None) };
        let threshold: f64 = threshold.parse().ok().with_context(|| format!("{CACHE} {threshold} is not a number"))?;
        // (Refused here, before anything is read or loaded, by the calls alone.)
        let levels: Vec<f64> = (0..=steps.max(1)).rev().map(|i| i as f64 / steps.max(1) as f64).collect();
        StepCache::of(threshold, &sampler.moves(&levels))?;
        Ok(Some(threshold))
    }
    /// `--products`: how the transformer's large products multiply.
    fn products(&self) -> Result<Products> {
        let products = match self.option(&["--products"]).unwrap_or("bf16") {
            "bf16" => Products::Bf16,
            "i8" => Products::I8,
            "f8" => Products::F8,
            other => bail!("--products is bf16, i8 or f8, not {other}"),
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        ensure!(!products.f8(), "8-bit image products require NVIDIA kernels. Use --products bf16 on Apple Silicon.");
        Ok(products)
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

/// `1,0.91` as a sampling's noise levels: from 1 down, the last step's end (0) added where it is not said.
fn sigmas(text: &str) -> Result<Vec<f32>> {
    let mut sigmas: Vec<f32> = text
        .split(',')
        .map(|s| s.trim().parse().ok().with_context(|| format!("noise levels are written 1,0.91, not {text}")))
        .collect::<Result<_>>()?;
    if sigmas.last() != Some(&0.0) {
        sigmas.push(0.0);
    }
    ensure!(sigmas.len() >= 2 && sigmas[0] <= 1.0 && sigmas.windows(2).all(|p| p[0] > p[1]), "noise levels fall from 1 at most to 0: {text} do not");
    Ok(sigmas)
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

/// Variants share a size and sampling settings. Keep the existing seeds for every prompt, so
/// adding a prompt does not change any earlier picture. The output number is one-based.
struct ImageList<'a> {
    prompts: Vec<&'a str>,
    count: u32,
}

impl<'a> ImageList<'a> {
    fn new(words: &'a Words, family: Family, count: u32, seed: u64, size: (u32, u32)) -> Result<Self> {
        ensure!(count > 0 && seed.checked_add(u64::from(count) - 1).is_some(), "choose a positive --count and a seed range that fits in u64");
        let mut prompts = vec![words.plain[1].as_str()];
        prompts.extend(words.options.iter().filter(|(k, _)| k == "--also-prompt").map(|(_, v)| v.as_str()));
        if prompts.len() > 1 {
            ensure!(family == Family::Klein, "--also-prompt is for klein and klein-base");
            // At most 16 guided contexts of 15 MiB and 256 MiB of sampled latents before decoding.
            ensure!(prompts.len() <= 16, "give up to 16 prompts in one call");
            ensure!(count <= 64 / prompts.len() as u32, "reduce --count to request at most 64 pictures across prompts");
            let pixels = u64::from(size.0) * u64::from(size.1);
            ensure!(
                pixels <= (128 << 20) / prompts.len() as u64 / u64::from(count),
                "reduce --size, --count or the number of prompts to fit 256 MiB of latents"
            );
        }
        Ok(Self { prompts, count })
    }

    fn total(&self) -> u32 {
        self.count * self.prompts.len() as u32
    }

    fn picture(&self, index: u32) -> (usize, u64) {
        ((index / self.count) as usize, u64::from(index % self.count))
    }
}

fn image(words: &Words, mut resident: Option<&mut Resident>) -> Result<()> {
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
        "--also-prompt",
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
        "--negative",
        "--sigmas",
        CACHE,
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
    let list = ImageList::new(words, model.family, count, seed, (width, height))?;
    let products = words.products()?;
    let f8 = products.f8();
    ensure!(
        !f8 || model.name.starts_with("klein")
            || matches!(model.family, Family::ZImage | Family::Ideogram | Family::Krea2(_) | Family::Flux3 | Family::Moss),
        "8-bit products are for FLUX.2 Klein, Z-Image, Ideogram, Krea 2, FLUX 3 Klein and MOSS-Image"
    );
    let guidance = match model.guidance {
        Some(theirs) => Some(words.number("--guidance", theirs)?),
        None => {
            ensure!(
                words.option(&["--guidance"]).is_none(),
                "{} samples without guidance: --guidance is for klein-base, z-image, krea2, flux3-base and moss",
                model.title
            );
            None
        }
    };
    ensure!(
        model.family == Family::Moss || words.option(&["--negative", "--sigmas"]).is_none(),
        "--negative and --sigmas are for moss and moss-base"
    );
    let sigmas = words.option(&["--sigmas"]).map(sigmas).transpose()?;
    ensure!(sigmas.is_none() || words.option(&["--steps"]).is_none(), "--sigmas gives a noise level a step: --steps is not given with it");
    ensure!(sigmas.is_none() || words.option(&["--strength"]).is_none(), "--sigmas says where the sampling begins: --strength is not given with it");
    let anew = sigmas.as_ref().is_some_and(|s| s[0] >= 1.0) && words.option(&["--image"]).is_some() && words.option(&["--mask"]).is_none();
    ensure!(!anew, "--sigmas from 1 leaves nothing of --image: begin lower (--sigmas 0.8,0.5), or give a --mask");
    let cache = words.cache(sampler, sigmas.as_ref().map_or(steps, |s| s.len() as u32 - 1))?;
    let mut files = paths.iter().map(|path| opened(path)).collect::<Result<Vec<_>>>()?;
    let loras = words.loras()?;
    ensure!(loras.is_empty() || adapter.is_none(), "--distill is a LoRA of its own: give it as one of the --lora instead");
    said(&loras, &lora::merge(&mut files[1], &loras)?);
    // (The pictures' files are opened before anything is computed: a path that cannot be written is said now.)
    let outs = numbered(out, list.total()).iter().map(|path| Output::begin(path)).collect::<Result<Vec<_>>>()?;

    let (rows, cols) = (height / 16, width / 16);
    if model.family == Family::ZImage {
        ensure!((rows * cols).is_multiple_of(32), "Z-Image's pictures are a multiple of 32 squares of 16 pixels: {width}x{height} is not");
    }
    if model.family == Family::Ideogram {
        ideogram_pipeline::check_size(width, height)?;
    }
    let start = Instant::now();
    let own_gpu;
    let gpu: &Gpu = match resident.as_deref_mut() {
        // (Only Klein's models are kept: the others have the card to themselves.)
        Some(resident) => {
            if model.family != Family::Klein {
                resident.clear();
            }
            resident.gpu
        }
        None => {
            own_gpu = Gpu::open()?;
            &own_gpu
        }
    };
    let by = if sampler == Sampler::Euler { String::new() } else { format!(" by {}", sampler.name()) };
    eprintln!("{}{by}, on {} (driver {})", model.title, gpu.caps.name, gpu.caps.driver);
    let how = Sampling { steps, sampler, seed, threads, products, cache };
    let from = given.encoded(gpu, &mut files, model.family, (width, height))?;
    if model.family == Family::Ideogram {
        return ideogram(gpu, &files, prompt, (rows, cols), how, &from, outs, start);
    }
    if let Family::Krea2(kind) = model.family {
        return krea2(gpu, &files, kind, prompt, (rows, cols), guidance, how, &from, outs, start);
    }
    if model.family == Family::Flux3 {
        return flux3(gpu, &files, prompt, &[], Some((rows, cols)), guidance, how, from, outs, start);
    }
    if model.family == Family::Moss {
        let floats = |sigmas: Vec<f32>| -> Vec<f64> { sigmas.iter().map(|s| *s as f64).collect() };
        let schedule = match sigmas {
            Some(sigmas) => floats(sigmas),
            None => from.levels(steps, |steps| floats(Moss::schedule(steps, Moss::SHIFT)))?,
        };
        let prompts = [words.option(&["--negative"]).unwrap_or(""), prompt];
        let guidance = guidance.filter(|g| *g != 1.0);
        return moss(gpu, &files, prompts, (rows, cols), schedule, guidance, how, &from, outs, start);
    }
    if model.family == Family::ZImage {
        return z_image(gpu, &files, adapter.as_ref(), prompt, (rows, cols), guidance.unwrap_or(zimage_pipeline::GUIDANCE), how, &from, outs, start);
    }
    // Keep prompt states on the host. Alone, the encoder is released before the transformer loads; a worker keeps
    // each on the card while there is room.
    let contexts = {
        let own_encoder;
        let encoder: &klein::TextEncoder = match resident.as_deref_mut() {
            Some(resident) => {
                let file = &resident.files(&paths[0])?[0];
                let key = format!("Qwen3 for Klein, {}", paths[0].display());
                resident.model(key, |encoder: &klein::TextEncoder| encoder.parts() == 1, |gpu| klein::TextEncoder::load(gpu, file, threads))?
            }
            None => {
                own_encoder = klein::TextEncoder::load(gpu, &files[0][0], threads)?;
                &own_encoder
            }
        };
        if encoder.parts() > 1 {
            eprintln!("Qwen3 loaded in {} parts per prompt", encoder.parts());
        }
        // The empty guidance pass is shared. Each sampling sees the same sequence of states as a single call.
        let empty = if guidance.is_some() { encoder.states(&[""])? } else { Vec::new() };
        let mut contexts = Vec::new();
        for prompt in &list.prompts {
            let states = encoder.states(&[prompt])?;
            contexts.push(if empty.is_empty() { states } else { [empty.as_slice(), states.as_slice()].concat() });
        }
        contexts
    };
    eprintln!("{} prompt(s) read: {:.1} s", list.prompts.len(), start.elapsed().as_secs_f64());
    let mut latents = Vec::new();
    {
        let (file, calls, grids) = (&files[1][0], sampler.calls(steps), &from.references.1);
        let guided = guidance.is_some();
        let load = |gpu| klein::Transformer::with_references(gpu, file, rows, cols, grids, calls, guided, products, threads);
        let own_transformer;
        // (Merged with LoRAs, the transformer is this request's alone.)
        let transformer: &klein::Transformer = match (resident.as_deref_mut(), loras.is_empty()) {
            (Some(resident), true) => {
                let key = format!("{} at {width}x{height}, {calls} calls, guided {guided}, {products:?}, references {grids:?}", paths[1].display());
                resident.model(key, |_| true, load)?
            }
            (Some(resident), false) => {
                own_transformer = resident.loaded(|_| true, load)?;
                &own_transformer
            }
            (None, _) => {
                own_transformer = klein::Transformer::with_references(gpu, file, rows, cols, grids, calls, guided, products, threads)?;
                &own_transformer
            }
        };
        if !grids.is_empty() {
            transformer.references(&from.references.0)?;
        }
        let schedule = from.levels(steps, |steps| Klein::schedule(steps, rows * cols))?;
        for index in 0..list.total() {
            let (variant, picture) = list.picture(index);
            if list.prompts.len() > 1 && picture == 0 {
                eprintln!("prompt {} of {}", variant + 1, list.prompts.len());
            }
            let context = &contexts[variant];
            let noise = klein::noise(seed + picture, (rows * cols * Klein::LATENT) as usize);
            let moves = sampler.moves(&schedule);
            let mut cache = how.cache(&moves)?;
            let sampled = if how.plain(&from) {
                transformer.sample(context, &noise, &schedule, guidance)?
            } else {
                let (x, kept) = from.begun(schedule[0], &noise);
                transformer.walk(context, &x, &moves, guidance, kept.as_ref(), cache.as_mut(), how.fresh(picture, noise.len()))?
            };
            eprintln!("seed {}: {steps} steps in {:.2} s{}", seed + picture, sampled.took.as_secs_f64(), skipped(&cache));
            latents.push(sampled.latents);
        }
    }
    let own_decoder;
    let decoder: &klein::Decoder = match resident {
        Some(resident) => {
            let key = format!("{} at {width}x{height}", paths[2].display());
            resident.model(key, |_| true, |gpu| klein::Decoder::load(gpu, &files[2][0], rows, cols))?
        }
        None => {
            own_decoder = klein::Decoder::load(gpu, &files[2][0], rows, cols)?;
            &own_decoder
        }
    };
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
        if let Some((image, strength, mask)) = self.image {
            let fitted = image.covering(width, height);
            let latents = match family {
                Family::Klein | Family::Flux3 | Family::Moss => load(width, height)?.klein(&fitted)?,
                Family::ZImage => load(width, height)?.z_image(&fitted)?,
                Family::Ideogram => load(width, height)?.ideogram(&fitted)?,
                Family::Krea2(_) => krea2_pipeline::encoded(gpu, &files[2][0], &fitted)?,
            };
            let pixels = mask.map(|mask| mask.covering(width, height).mask());
            let laid_out = match family {
                Family::ZImage => inputs::channel_mask,
                Family::Krea2(_) => inputs::krea2_mask,
                _ => inputs::token_mask,
            };
            let mask = pixels.as_ref().map(|m| laid_out(m, width));
            from.picture = Some(Begun { fitted, strength, latents, pixels, mask });
        }
        if let Some((control, path, strength)) = self.control {
            let encoder = load(width, height)?;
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
    /// The threshold steps are skipped at, if any may be.
    cache: Option<f64>,
}

/// The option for it.
const CACHE: &str = "--cache";

impl Sampling {
    /// Whether the model's own loop, all of it on the card, makes the sampling: Euler's steps from noise, none skipped.
    fn plain(self, from: &From) -> bool {
        self.sampler == Sampler::Euler && from.picture.is_none() && self.cache.is_none()
    }

    fn cache(self, moves: &[Move]) -> Result<Option<StepCache>> {
        self.cache.map(|threshold| StepCache::of(threshold, moves)).transpose()
    }

    /// The fresh noises of the picture of that number, `count` numbers a call.
    fn fresh(self, picture: u64, count: usize) -> impl FnMut(usize) -> Vec<f32> {
        move |call| sampler::fresh(self.seed + picture, call, count)
    }
}

/// How many of a sampling's steps were skipped, for its line of text.
fn skipped(cache: &Option<StepCache>) -> String {
    cache.as_ref().map_or(String::new(), |cache| format!(", {} of the model's {} calls skipped", cache.skipped().len(), cache.calls()))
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

/// The dev model's way as the options have it: `how` is plain or fine.
fn dev_of(words: &Words, how: &str, retaken: bool) -> Result<diffuse_models::ltx_pipeline::Dev> {
    use diffuse_models::ltx_pipeline::Dev;
    let fine = match how {
        "plain" => false,
        "fine" => true,
        other => bail!("--dev is plain or fine, not {other}"),
    };
    ensure!(!fine || !retaken, "--retake with the dev model is --dev plain");
    let mut guidance = Dev::guidance(fine);
    guidance[0].prompt = words.number("--guidance", guidance[0].prompt)?;
    guidance[1].prompt = words.number("--sound-guidance", guidance[1].prompt)?;
    ensure!(guidance.iter().all(|g| (1.0..=30.0).contains(&g.prompt)), "a guidance is from 1 (none) to 30");
    let negative = words.option(&["--negative"]).unwrap_or(Dev::NEGATIVE).to_string();
    let steps = words.number("--steps", Dev::steps(fine))?;
    ensure!(!fine || words.option(&[CACHE]).is_none(), "{CACHE} goes with --dev plain: --dev fine draws fresh noise at every step");
    Ok(Dev { negative, guidance, steps, fine, cache: words.cache(Sampler::Euler, steps as u32)?, refiner: None })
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
    let Sampling { steps, sampler, seed, threads, products, .. } = how;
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
            let levels = from.levels(steps, |steps| transformer.schedule(steps))?;
            let moves = sampler.moves(&levels);
            let mut cache = how.cache(&moves)?;
            let sampled = if how.plain(from) {
                transformer.sample([&empty, &states], &noise, guidance)?
            } else {
                let (x, kept) = from.begun(levels[0], &noise);
                let fresh = how.fresh(picture, noise.len());
                transformer.walk([&empty, &states], &x, &moves, guidance, kept.as_ref(), cache.as_mut(), fresh)?
            };
            let kind = if adapter.is_some() { "distilled" } else { "guided" };
            let (took, slow) = (sampled.took.as_secs_f64(), sampled.slow_steps());
            eprintln!("seed {}: {steps} {kind} steps in {took:.2} s ({slow}){}", seed + picture, skipped(&cache));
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

#[allow(clippy::too_many_arguments)]
fn moss(
    gpu: &Gpu,
    files: &[Vec<WeightFile>],
    prompts: [&str; 2],
    (rows, cols): (u32, u32),
    schedule: Vec<f64>,
    guidance: Option<f32>,
    how: Sampling,
    from: &From,
    outs: Vec<Output>,
    start: Instant,
) -> Result<()> {
    let Sampling { seed, threads, products, .. } = how;
    // (Without guidance the negative prompt is not read.)
    let ids = moss_pipeline::ids(if guidance.is_some() { &prompts } else { &prompts[1..] })?;
    let states = {
        let longest = ids.iter().map(Vec::len).max().unwrap_or(0);
        let encoder = moss_pipeline::TextEncoder::load(gpu, &files[0], longest, threads)?;
        if encoder.parts() > 1 {
            eprintln!("Qwen3.5 loaded in {} parts per prompt", encoder.parts());
        }
        ids.iter().map(|ids| encoder.states(ids)).collect::<Result<Vec<_>>>()?
    };
    let states: Vec<&[u8]> = states.iter().map(Vec::as_slice).collect();
    let tokens = |i: usize| ids[i].len() as u32;
    let prompt = tokens(ids.len() - 1);
    eprintln!("the prompt read ({prompt} tokens): {:.1} s", start.elapsed().as_secs_f64());
    let steps = schedule.len() - 1;
    let moves = how.sampler.moves(&schedule);
    let sigmas = sampler::called(&moves, &schedule).iter().map(|s| *s as f32).collect();
    let mut latents = Vec::new();
    {
        let negative = guidance.map(|_| tokens(0));
        let layout = moss_pipeline::Layout { rows, cols, negative, prompt, sigmas, skipped: Some(Moss::SKIPPED), products };
        let transformer = moss_pipeline::Transformer::load(gpu, &files[1], layout, threads)?;
        if let (blocks @ 1.., bytes) = transformer.streamed() {
            eprintln!("{blocks} of the transformer's blocks ({:.1} GB) stay in the machine's memory", bytes as f64 / 1e9);
        }
        eprintln!("the transformer ready: {:.1} s", transformer.loading.ready.as_secs_f64());
        for picture in 0..outs.len() as u64 {
            let noise = klein::noise(seed + picture, (rows * cols * Moss::LATENT) as usize);
            let (mut cache, guided) = (how.cache(&moves)?, guidance.unwrap_or(1.0));
            let sampled = if how.plain(from) {
                transformer.sample(&states, &noise, guided)?
            } else {
                let (x, kept) = from.begun(schedule[0], &noise);
                transformer.walk(&states, &x, &moves, guided, kept.as_ref(), cache.as_mut(), how.fresh(picture, noise.len()))?
            };
            let kind = if guidance.is_some() { "guided " } else { "" };
            let (took, slow) = (sampled.took.as_secs_f64(), sampled.slow_steps());
            eprintln!("seed {}: {steps} {kind}steps in {took:.2} s ({slow}){}", seed + picture, skipped(&cache));
            latents.push(sampled.latents);
        }
    }
    let decoder = klein::Decoder::load(gpu, &files[2][0], rows, cols)?;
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
    let Sampling { steps, sampler, seed, threads, products, .. } = how;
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
            let levels = from.levels(steps, |steps| transformer.schedule(steps))?;
            let moves = sampler.moves(&levels);
            let mut cache = how.cache(&moves)?;
            let sampled = if how.plain(from) {
                transformer.sample(&states, &noise)?
            } else {
                let (x, kept) = from.begun(levels[0], &noise);
                transformer.walk(&states, &x, &moves, kept.as_ref(), cache.as_mut(), how.fresh(picture, noise.len()))?
            };
            let (took, slow) = (sampled.took.as_secs_f64(), sampled.slow_steps());
            eprintln!("seed {}: {steps} steps in {took:.2} s ({slow}){}", seed + picture, skipped(&cache));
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

/// Krea 2's pictures: the prompt's states (and the empty prompt's, for a guided sampling), the samplings, the
/// decodings.
#[allow(clippy::too_many_arguments)]
fn krea2(
    gpu: &Gpu,
    files: &[Vec<WeightFile>],
    kind: krea2_pipeline::Variant,
    prompt: &str,
    (rows, cols): (u32, u32),
    guidance: Option<f32>,
    how: Sampling,
    from: &From,
    outs: Vec<Output>,
    start: Instant,
) -> Result<()> {
    let Sampling { steps, seed, threads, products, .. } = how;
    // A guided step's two passes: the empty prompt's first, then the prompt's.
    let prompts: &[&str] = if guidance.is_some() { &["", prompt] } else { &[prompt] };
    let ids = prompts.iter().map(|prompt| krea2_pipeline::ids(prompt)).collect::<Result<Vec<_>>>()?;
    let encoder = krea2_pipeline::text_encoder(gpu, &files[0][0], ids.iter().map(Vec::len).max().unwrap_or(0), threads)?;
    let states = ids.iter().map(|ids| krea2_pipeline::states(&encoder, ids)).collect::<Result<Vec<_>>>()?;
    let parts = match encoder.parts() {
        1 => String::new(),
        n => format!(", the encoder in {n} parts"),
    };
    drop(encoder);
    let tokens: Vec<u32> = states.iter().map(|states| krea2_pipeline::tokens(states)).collect();
    eprintln!("the prompt read ({} tokens{parts}): {:.1} s", tokens[tokens.len() - 1], start.elapsed().as_secs_f64());
    let mut latents = Vec::new();
    {
        let schedule = from.levels(steps, |steps| kind.times(steps, rows * cols).iter().map(|t| *t as f64).collect())?;
        let moves = how.sampler.moves(&schedule);
        let times: Vec<f32> = sampler::called(&moves, &schedule).iter().map(|t| *t as f32).collect();
        let transformer = krea2_pipeline::Transformer::load(gpu, &files[1], rows, cols, &tokens, &times, products, threads)?;
        let (blocks, bytes) = transformer.streamed();
        if blocks > 0 {
            eprintln!("{blocks} of the transformer's blocks, {:.1} GB, streamed from the machine's memory", bytes as f64 / 1e9);
        }
        eprintln!("the transformer ready: {:.1} s", transformer.loading.ready.as_secs_f64());
        for picture in 0..outs.len() as u64 {
            let noise = klein::noise(seed + picture, (rows * cols * krea2::Krea2::LATENT) as usize);
            let (mut cache, guided) = (how.cache(&moves)?, guidance.unwrap_or(0.0));
            let sampled = if how.plain(from) {
                transformer.sample(&states, &noise, guided)?
            } else {
                let (x, kept) = from.begun(schedule[0], &noise);
                transformer.walk(&states, &x, &moves, guided, kept.as_ref(), cache.as_mut(), how.fresh(picture, noise.len()))?
            };
            let (took, slow) = (sampled.took.as_secs_f64(), sampled.slow_steps());
            eprintln!("seed {}: {steps} steps in {took:.2} s ({slow}){}", seed + picture, skipped(&cache));
            latents.push(sampled.latents);
        }
    }
    let decoder = krea2_pipeline::Decoder::load(gpu, &files[2][0], rows, cols)?;
    for (latents, out) in latents.iter().zip(outs) {
        written(from.finished(decoder.decode(latents)?), out)?;
    }
    eprintln!("{:.1} s in all", start.elapsed().as_secs_f64());
    Ok(())
}

/// FLUX 3 Klein's pictures of a prompt, or of an instruction and the pictures it is about (`given`): of `size` (rows and
/// columns of tokens), or where it is not said, of the first picture's, cut back to it if it was padded. `from`: what the
/// sampling begins from and keeps, if anything.
#[allow(clippy::too_many_arguments)]
fn flux3(
    gpu: &Gpu,
    files: &[Vec<WeightFile>],
    prompt: &str,
    given: &[Picture],
    size: Option<(u32, u32)>,
    guidance: Option<f32>,
    how: Sampling,
    from: From,
    outs: Vec<Output>,
    start: Instant,
) -> Result<()> {
    let (token, Sampling { steps, sampler, seed, threads, products, .. }) = (flux3_pipeline::TOKEN, how);
    let (references, inside) = flux3_pipeline::prepared(given)?;
    let sizes: Vec<(u32, u32)> = references.iter().map(|r| (r.height / token, r.width / token)).collect();
    let (rows, cols) = size.or(sizes.first().copied()).context("no size, and no picture to take it from")?;
    let inside = inside.filter(|_| size.is_none());
    let jumps = files[1].iter().any(|f| f.get("ref_time_in.in_layer.weight").is_some());
    // A guided step's two passes: the empty prompt's first, then the prompt's. (Guided by 1, the prompt's is the step.)
    let guidance = guidance.filter(|g| *g != 1.0 && !jumps);
    let prompts: &[&str] = if guidance.is_some() { &["", prompt] } else { &[prompt] };
    let ids = prompts.iter().map(|prompt| flux3_pipeline::ids(prompt)).collect::<Result<Vec<_>>>()?;
    let encoder = flux3_pipeline::text_encoder(gpu, &files[0][0], ids.iter().map(Vec::len).max().unwrap_or(0), threads)?;
    let contexts = ids.iter().map(|ids| flux3_pipeline::context(&encoder, ids)).collect::<Result<Vec<_>>>()?;
    let parts = match encoder.parts() {
        1 => String::new(),
        n => format!(", the encoder in {n} parts"),
    };
    drop(encoder);
    eprintln!("the prompt read ({} tokens{parts}): {:.1} s", ids[ids.len() - 1].len(), start.elapsed().as_secs_f64());
    let refs = if references.is_empty() {
        Vec::new()
    } else {
        let (refs, took) = flux3_pipeline::encoded(gpu, &files[2][0], &references)?;
        let pictures: Vec<String> = references.iter().map(|r| format!("{} x {}", r.width, r.height)).collect();
        eprintln!("the pictures read ({}): {:.1} s", pictures.join(", "), took.as_secs_f64());
        refs
    };
    let mut latents = Vec::new();
    {
        let tokens: Vec<u32> = contexts.iter().map(|context| flux3_pipeline::tokens(context)).collect();
        let sizes = flux3_pipeline::Sizes { picture: (rows, cols), refs: &sizes, prompts: &tokens };
        let schedule = from.levels(steps, |steps| Klein3::schedule(steps, flux3::ALPHA))?;
        let moves = sampler.moves(&schedule);
        let levels = sampler::called(&moves, &schedule);
        let transformer = flux3_pipeline::Transformer::load(gpu, &files[1], sizes, &levels, products, threads)?;
        let (blocks, bytes) = transformer.streamed();
        if blocks > 0 {
            eprintln!("{blocks} of the transformer's blocks, {:.1} GB, streamed from the machine's memory", bytes as f64 / 1e9);
        }
        eprintln!("the transformer ready: {:.1} s", transformer.loading.ready.as_secs_f64());
        for picture in 0..outs.len() as u64 {
            let noise = klein::noise(seed + picture, (rows * cols * Klein3::LATENT) as usize);
            let (mut cache, guided) = (how.cache(&moves)?, guidance.unwrap_or(1.0));
            let sampled = if how.plain(&from) {
                transformer.sample(&contexts, &refs, &noise, guided)?
            } else {
                let (x, kept) = from.begun(schedule[0], &noise);
                transformer.walk(&contexts, &refs, &x, &moves, guided, kept.as_ref(), cache.as_mut(), how.fresh(picture, noise.len()))?
            };
            let (took, slow) = (sampled.took.as_secs_f64(), sampled.slow_steps());
            eprintln!("seed {}: {steps} steps in {took:.2} s ({slow}){}", seed + picture, skipped(&cache));
            latents.push(sampled.latents);
        }
    }
    let decoder = klein::Decoder::load(gpu, &files[2][0], rows, cols)?;
    for (latents, out) in latents.iter().zip(outs) {
        let mut decoded = from.finished(decoder.decode(latents)?);
        if let Some(inside) = inside {
            let cut = flux3_pipeline::cut(&Picture { rgb: decoded.rgb, width: decoded.width, height: decoded.height }, inside);
            (decoded.rgb, decoded.width, decoded.height, decoded.numbers) = (cut.rgb, cut.width, cut.height, Vec::new());
        }
        written(decoded, out)?;
    }
    eprintln!("{:.1} s in all", start.elapsed().as_secs_f64());
    Ok(())
}

/// `diffuse edit` with FLUX 3 Klein: one picture or several, then the instruction.
fn flux3_edit(words: &Words, model: &str) -> Result<()> {
    words.only(&[
        "-o",
        "--out",
        "--model",
        "--steps",
        "--guidance",
        "--size",
        "--seed",
        "--count",
        "--products",
        "--models",
        "--threads",
        "--lora",
        "--sampler",
        "--mask",
        CACHE,
    ])?;
    ensure!(words.plain.len() >= 3, "a picture or several, then an instruction\n{USAGE}");
    let out = words.option(&["-o", "--out"]).context("say where to write the picture: -o edited.png")?;
    let (model, paths) = Model::chosen(Some(model), &words.models()?)?;
    let (steps, seed, count, threads): (u32, u64, u32, usize) =
        (words.number("--steps", model.steps)?, words.number("--seed", 1)?, words.number("--count", 1)?, words.number("--threads", 8)?);
    ensure!(steps >= 1 && count >= 1, "at least one step and one picture");
    ensure!(model.guidance.is_some() || words.option(&["--guidance"]).is_none(), "{} samples without guidance", model.title);
    let guidance = model.guidance.map(|theirs| words.number("--guidance", theirs)).transpose()?;
    let (size, products) = (words.option(&["--size"]).map(size).transpose()?, words.products()?);
    let size = size.map(|(width, height)| (height / flux3_pipeline::TOKEN, width / flux3_pipeline::TOKEN));
    let (pictures, prompt) = (&words.plain[1..words.plain.len() - 1], &words.plain[words.plain.len() - 1]);
    let pictures = pictures.iter().map(|path| read_picture(path));
    let pictures = pictures.collect::<Result<Vec<_>>>()?;
    let (sampler, mask) = (words.sampler()?, words.option(&["--mask"]).map(read_picture).transpose()?);
    let cache = words.cache(sampler, steps)?;
    if let Some(mask) = &mask {
        let of = (pictures[0].width, pictures[0].height);
        ensure!((mask.width, mask.height) == of, "the mask is {} x {}, the picture {} x {}", mask.width, mask.height, of.0, of.1);
        ensure!(size.is_none(), "a mask keeps the picture's size: not with --size");
    }
    let mut files = paths.iter().map(|path| opened(path)).collect::<Result<Vec<_>>>()?;
    let loras = words.loras()?;
    said(&loras, &lora::merge(&mut files[1], &loras)?);
    let outs = numbered(out, count).iter().map(|path| Output::begin(path)).collect::<Result<Vec<_>>>()?;
    let (start, gpu) = (Instant::now(), Gpu::open()?);
    let by = if sampler == Sampler::Euler { String::new() } else { format!(" by {}", sampler.name()) };
    eprintln!("{}{by}, on {} (driver {})", model.title, gpu.caps.name, gpu.caps.driver);
    // (The mask is laid over the picture's reference as that is prepared: the result is made from noise and keeps the rest.)
    let mut from = From { picture: None, references: (Vec::new(), Vec::new()), control: None };
    if let Some(mask) = mask {
        let first = |one: &Picture| -> Result<Picture> {
            let all: Vec<Picture> = std::iter::once(one).chain(&pictures[1..]).cloned().collect();
            Ok(flux3_pipeline::prepared(&all)?.0.swap_remove(0))
        };
        let (fitted, pixels) = (first(&pictures[0])?, first(&mask)?.mask());
        let (latents, _) = flux3_pipeline::encoded(&gpu, &files[2][0], std::slice::from_ref(&fitted))?;
        let mask = Some(inputs::token_mask(&pixels, fitted.width));
        from.picture = Some(Begun { fitted, strength: 1.0, latents, pixels: Some(pixels), mask });
    }
    let how = Sampling { steps, sampler, seed, threads, products, cache };
    flux3(&gpu, &files, prompt, &pictures, size, guidance, how, from, outs, start)
}

/// A PNG or a JPEG as three bytes a pixel (red, green, blue): grey is made colour, a palette looked up, 16 bits cut
/// to 8, and an alpha channel dropped (as the reference's `convert("RGB")`). Its colour profile, if it has one, is
/// not applied.
fn read_picture(path: &str) -> Result<Picture> {
    let (rgb, width, height) = picture(Path::new(path))?;
    Picture::new(rgb, width, height)
}

/// The same as its bytes, width and height.
fn picture(path: &Path) -> Result<(Vec<u8>, u32, u32)> {
    let file = std::fs::read(path).with_context(|| format!("{} cannot be read", path.display()))?;
    if file.starts_with(&[0xff, 0xd8]) {
        let options =
            zune_jpeg::zune_core::options::DecoderOptions::default().jpeg_set_out_colorspace(zune_jpeg::zune_core::colorspace::ColorSpace::RGB);
        let mut decoder = zune_jpeg::JpegDecoder::new_with_options(zune_jpeg::zune_core::bytestream::ZCursor::new(&file), options);
        let rgb = decoder.decode().map_err(|e| anyhow::anyhow!("{}: {e:?}", path.display()))?;
        let (width, height) = decoder.dimensions().context("a JPEG's size")?;
        ensure!(rgb.len() == width * height * 3, "{}: {} bytes of a {width}x{height} JPEG", path.display(), rgb.len());
        return Ok((rgb, width as u32, height as u32));
    }
    let mut decoder = png::Decoder::new(std::io::Cursor::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().with_context(|| format!("{} is not a PNG or a JPEG", path.display()))?;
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

/// A picture through H.264 at a quality `crf` and back (ffmpeg's libx264), as LTX's makers prepare one: the model was
/// trained on frames of videos, and moves a picture as clean as a photograph less. `None` without ffmpeg.
fn recompressed(rgb: &[u8], width: u32, height: u32, crf: u32) -> Result<Option<(Vec<u8>, u32, u32)>> {
    use std::process::{Command, Stdio};
    // (Its video has even sides: the last odd row or column is left out.)
    let (even_w, even_h) = (width / 2 * 2, height / 2 * 2);
    let run = |args: &[&str], input: &[u8]| -> Result<Option<Vec<u8>>> {
        let started = Command::new("ffmpeg").args(["-loglevel", "error"]).args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn();
        let mut child = match started {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            started => started.context("ffmpeg did not start")?,
        };
        let mut stdin = child.stdin.take().context("ffmpeg's input")?;
        // (Written beside the reading, or both ends could wait on a full pipe.)
        let output = std::thread::scope(|scope| {
            scope.spawn(move || std::io::Write::write_all(&mut stdin, input));
            child.wait_with_output()
        })?;
        ensure!(output.status.success(), "ffmpeg could not compress a picture of {width}x{height}");
        Ok(Some(output.stdout))
    };
    let (size, crop, crf) = (format!("{width}x{height}"), format!("crop={even_w}:{even_h}:0:0"), crf.to_string());
    #[rustfmt::skip]
    let encode = [
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &size, "-r", "1", "-i", "-", "-vf", &crop, "-c:v", "libx264", "-crf", &crf,
        "-preset", "veryfast", "-pix_fmt", "yuv420p", "-f", "h264", "-",
    ];
    let Some(video) = run(&encode, rgb)? else { return Ok(None) };
    let decoded = run(&["-f", "h264", "-i", "-", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], &video)?.unwrap_or_default();
    ensure!(decoded.len() == (even_w * even_h * 3) as usize, "ffmpeg gave {} bytes of a {even_w}x{even_h} picture", decoded.len());
    Ok(Some((decoded, even_w, even_h)))
}

/// Where a picture goes in a clip, from `--image`'s words.
#[derive(Debug, PartialEq)]
struct Placed {
    path: PathBuf,
    frame: i32,
    strength: f32,
    /// In place of the frame, else a guide.
    place: bool,
}

/// `picture.png[@FRAME[:STRENGTH][:replace|:guide]]`: a frame of the clip (`0`), or a time (`-1.0s`), or `last`; before
/// the clip's start when negative. Without a frame, the clip's first. Frame 0 is held in place unless said
/// otherwise, any other a guide.
fn placed(text: &str, frames: u32, fps: f32) -> Result<Placed> {
    // (A path may hold an `@` of its own: only what reads as a frame after the last one is one.)
    let frame_of = |word: &str| -> Option<i32> {
        match word.strip_suffix('s') {
            _ if word == "last" => Some(frames as i32 - 1),
            Some(seconds) => seconds.parse::<f32>().ok().filter(|s| s.is_finite()).map(|s| (s * fps).round() as i32),
            None => word.parse().ok(),
        }
    };
    let split = text.rsplit_once('@').and_then(|(path, at)| {
        let mut words = at.split(':');
        Some((path, frame_of(words.next()?)?, words.collect::<Vec<_>>()))
    });
    let (path, frame, rest) = split.unwrap_or((text, 0, Vec::new()));
    let (mut strength, mut place) = (1.0f32, frame == 0);
    for word in rest {
        match word {
            "replace" => place = true,
            "guide" => place = false,
            _ => strength = word.parse().ok().with_context(|| format!("--image {text}: {word} is not a strength, \"replace\" or \"guide\""))?,
        }
    }
    ensure!((0.0..=1.0).contains(&strength), "--image {text}: a strength is from 0 to 1");
    Ok(Placed { path: PathBuf::from(path), frame, strength, place })
}

fn upscaler_file(folders: &[PathBuf], name: &str) -> Option<PathBuf> {
    // Flash's autoencoder is the 4B model's, byte for byte.
    find_in(folders, name).or_else(|| if name == FLASH[1].1 { find_in(folders, UPSCALER[1].1) } else { None })
}

fn upscale(words: &Words, mut resident: Option<&mut Resident>) -> Result<()> {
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
        upscaler_file(&folders, name).with_context(|| format!("the upscaler's {what} is not under {}: {name}", shown(&folders)))
    };
    let paths = if flash { &FLASH } else { &UPSCALER }.iter().map(found).collect::<Result<Vec<_>>>()?;
    let (rgb, width, height) = picture(Path::new(&words.plain[1]))?;
    let file = Output::begin(Path::new(out))?;
    let (model, vae) = (WeightFile::open(&paths[0])?, WeightFile::open(&paths[1])?);
    let start = Instant::now();
    let own_gpu;
    let gpu: &Gpu = match resident.as_deref_mut() {
        Some(resident) => resident.gpu,
        None => {
            own_gpu = Gpu::open()?;
            &own_gpu
        }
    };
    eprintln!(
        "Kandinsky ImageSR 2.0{}, x{factor} at creativity {level} (t = {t}), on {} (driver {})",
        if flash { " Flash" } else { "" },
        gpu.caps.name,
        gpu.caps.driver
    );
    // (A worker says when the upscaler was on the card already, in place of its loading time again.)
    let ready = |loading: &klein::Loading, reused: bool| {
        if !reused {
            eprintln!("ready: {:.1} s", loading.ready.as_secs_f64())
        }
    };
    let up = if flash {
        let size = (width * factor, height * factor);
        let key = format!("{} at t = {t} to {}x{}", paths[0].display(), size.0, size.1);
        let reused = resident.as_ref().is_some_and(|r| r.has(&key));
        let own;
        let upscaler: &kandinsky_flash::Upscaler = match resident.as_deref_mut() {
            Some(resident) => resident.model(key, |_| true, |gpu| kandinsky_flash::Upscaler::load(gpu, &model, &vae, t, size, threads))?,
            None => {
                own = kandinsky_flash::Upscaler::load(gpu, &model, &vae, t, size, threads)?;
                &own
            }
        };
        ready(&upscaler.loading, reused);
        upscaler.upscale(&rgb, width, height, factor)?
    } else {
        let key = format!("{} at t = {t}", paths[0].display());
        let reused = resident.as_ref().is_some_and(|r| r.has(&key));
        let own;
        let upscaler: &Upscaler = match resident {
            Some(resident) => resident.model(key, |_| true, |gpu| Upscaler::load(gpu, &model, &vae, t, threads))?,
            None => {
                own = Upscaler::load(gpu, &model, &vae, t, threads)?;
                &own
            }
        };
        ready(&upscaler.loading, reused);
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
    let name = QWEN_EDIT.iter().find(|n| n.ends_with(which)).with_context(|| format!("--model is 2511, 2509, flux3 or flux3-base, not {which}"))?;
    let transformer =
        find_in(folders, &format!("{name}/transformer")).with_context(|| format!("{name}'s transformer is not under {}", shown(folders)))?;
    Ok((base, transformer))
}

fn edit(words: &Words) -> Result<()> {
    if let Some(model @ ("flux3" | "flux3-base")) = words.option(&["--model"]) {
        return flux3_edit(words, model);
    }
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
        CACHE,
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
    let cache = words.cache(sampler, steps)?;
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
        cache,
    };
    let edited = diffuse_models::qwen_image_pipeline::edit(&gpu, &folder, &transformer, &request, threads)?;
    said(&loras, &edited.merged);
    for (stage, took) in &edited.stages {
        eprintln!("  {stage}: {:.1} s", took.as_secs_f64());
    }
    if cache.is_some() {
        eprintln!("  {} of the steps' calls of the model skipped", edited.skipped.len());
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

fn check_ltx_packing(words: &Words, transformer: &WeightFile) -> Result<()> {
    if transformer.metadata().contains_key("diffuse.quantization") {
        ensure!(words.option(&["--group"]).is_none(), "--group is for packing BF16 weights only");
        eprintln!("Approximate LTX-2.5 with prepacked 4-bit affine weights, groups of 64");
    }
    Ok(())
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
        "--guide",
        "--guide-strength",
        "--image",
        "--image-crf",
        "--stages",
        "--stage1-steps",
        "--stage2-steps",
        "--chunk",
        "--carry",
        "--dev",
        "--sparse",
        "--negative",
        "--steps",
        "--guidance",
        "--sound-guidance",
        CACHE,
        "--dfr",
        "--decoder",
        "--extend",
        "--sound",
        "--retake",
        "--from",
        "--to",
        "--keep",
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
    let [extended, retaken, heard] = ["--extend", "--retake", "--sound"].map(|name| words.option(&[name]));
    ensure!([extended, retaken].iter().flatten().count() < 2, "--extend goes on from a clip and --retake makes a part of one again: one of them");
    ensure!(retaken.is_none() || heard.is_none(), "--retake keeps or makes the clip's own sound: without --sound");
    for name in ["--from", "--to", "--keep"] {
        ensure!(retaken.is_some() || words.option(&[name]).is_none(), "{name} goes with --retake");
    }
    let stages: u32 = words.number("--stages", if retaken.is_some() { 1 } else { 2 })?;
    let dfr: Option<u32> = words.option(&["--dfr"]).map(str::parse).transpose().context("--dfr is 1, 2 or 4")?;
    if let Some(times) = dfr {
        ensure!([1, 2, 4].contains(&times), "--dfr is how many times the frames a second: 1, 2 or 4, not {times}");
        ensure!(stages == 2 || stages == 3, "--dfr is made in 2 stages, or in 3 with a last one at twice the size");
        let not = ["--tile", "--tile-frames", "--guide", "--chunk", "--extend", "--retake", "--sound", "--dev", "--stage1-steps", "--stage2-steps"];
        for name in not {
            ensure!(words.option(&[name]).is_none(), "--dfr goes without {name}");
        }
    } else {
        ensure!(stages == 1 || stages == 2, "--stages is 1 or 2 (3 with --dfr), not {stages}");
    }
    ensure!(retaken.is_none() || stages == 1, "--retake is made in one stage");
    let diffusion = match words.option(&["--decoder"]) {
        None | Some("conv") => false,
        Some("diffusion") => true,
        Some(other) => anyhow::bail!("--decoder is conv or diffusion, not {other}"),
    };
    // (An existing clip's size and rate are what goes on from it, or is made again in it, has.)
    let existing = extended.or(retaken).map(|path| probed(path).map(|p| (path, p))).transpose()?;
    let own = existing.map(|(_, (w, h, ..))| {
        let cell = if stages == 1 { 32 } else { 64 };
        (w / cell * cell, h / cell * cell)
    });
    let (width, height) = sides("--size")?.or(own).unwrap_or((768, 512));
    ensure!(width > 0 && height > 0, "a clip of at least 128 x 128");
    let fps: f32 = words.number("--fps", existing.map_or(24.0, |(_, (_, _, fps, _))| fps))?;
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
    // (With a guide, the first LoRA is the IC-LoRA made for it, on where the guide is seen; the others, or all, are
    // merged into the weights.)
    let mut loras = words.loras()?;
    let carry: u32 = words.number("--carry", 25)?;
    // The existing clip's frames and sound, and the sound to go with, all of them.
    let clip = existing.map(|(path, _)| Ok::<_, anyhow::Error>((every_frame(path, width, height)?, sound_of(path)?))).transpose()?;
    let count = clip.as_ref().map_or(0, |(frames, _)| frames.len() / (width * height * 3) as usize) as u32;
    let heard = heard.map(|path| sound_of(path)?.with_context(|| format!("{path} has no sound"))).transpose()?;
    // (A length a clip can have, at most so many frames.)
    let whole = |frames: u32| frames.saturating_sub(1) / 8 * 8 + 1;
    let frames: u32 = match (extended, retaken, &heard) {
        (Some(path), ..) => {
            let added: u32 = words.number("--frames", 96)?;
            ensure!(added > 0 && added.is_multiple_of(8), "--frames is how many are added to the clip, a multiple of 8: {added} is not");
            ensure!(carry % 8 == 1 && carry >= 17, "--carry is 17 frames or more, one more than a multiple of 8: {carry} is not");
            ensure!(count >= carry, "{path} has {count} frames: fewer than the {carry} that what is added goes on from (--carry)");
            carry + added
        }
        (_, Some(path), _) => {
            ensure!(words.option(&["--frames"]).is_none(), "a retake is as long as its clip: without --frames");
            ensure!(count >= 9, "{path} has {count} frames: too few");
            whole(count)
        }
        (.., Some(sound)) => words.number("--frames", whole((sound[0].len() as f64 / 48_000.0 * fps as f64) as u32).max(9))?,
        _ => words.number("--frames", 121)?,
    };
    if retaken.is_some() && frames < count {
        eprintln!("the clip's last {} frames are left out: its length is one more than a multiple of 8", count - frames);
    }
    // (What comes before what is made: the clip's frames but those it goes on from.)
    let kept = if extended.is_some() { count - carry } else { 0 };
    let samples = |frames: u32| (frames as f64 / fps as f64 * 48_000.0).round_ties_even() as usize;
    let cut = |sound: &Stereo, from: u32, to: u32| {
        [0, 1].map(|side| {
            let mut part: Vec<f32> = sound[side].iter().skip(samples(from)).take(samples(to) - samples(from)).copied().collect();
            part.resize(samples(to) - samples(from), 0.0);
            part
        })
    };
    let bytes = |frames: u32| frames as usize * (width * height * 3) as usize;
    let taken = |from: u32, to: u32| {
        clip.as_ref().map(|(all, sound)| Taken { frames: all[bytes(from)..bytes(to)].to_vec(), sound: sound.as_ref().map(|s| cut(s, from, to)) })
    };
    let before = if extended.is_some() { taken(kept, count) } else { None };
    let retake = match retaken {
        Some(_) => {
            let (from, to) = (words.number("--from", 0.0f32)?, words.number("--to", f32::MAX)?);
            let (video, sound) = match words.option(&["--keep"]) {
                None => (true, true),
                Some("sound") => (true, false),
                Some("picture" | "pictures") => (false, true),
                Some(other) => bail!("--keep is picture or sound, not {other}"),
            };
            taken(0, frames).map(|source| Retake { source, span: [from, to], video, sound })
        }
        None => None,
    };
    let guide = match words.option(&["--guide"]) {
        Some(path) => {
            ensure!(existing.is_none(), "--extend and --retake go without --guide");
            ensure!(!loras.is_empty(), "a guide video goes with the IC-LoRA trained on it: --lora");
            let Lora { path: lora, strength } = loras.remove(0);
            let lora = LoraWeights::open(&lora, strength)?;
            let (w, h) = (width / lora.smaller, height / lora.smaller);
            let full = guide_frames(path, w, h, frames)?;
            // (The first stage of two runs at half the size, and sees the guide there.)
            let half = if stages == 2 { Some(guide_frames(path, w / 2, h / 2, frames)?) } else { None };
            Some(diffuse_models::ltx_pipeline::Guide {
                lora,
                frames: full.into(),
                half: half.map(Into::into),
                strength: words.number("--guide-strength", 1.0f32)?,
            })
        }
        None => None,
    };
    let crf: u32 = words.number("--image-crf", 18)?;
    let mut images = Vec::new();
    for (_, text) in words.options.iter().filter(|(name, _)| name == "--image") {
        // (In a clip that goes on from another, counted from the first frame added.)
        let first = before.as_ref().map_or(0, |_| carry);
        let Placed { path, frame, strength, place } = placed(text, frames - first, fps)?;
        let frame = frame + first as i32;
        let (mut rgb, mut width, mut height) = picture(&path)?;
        if crf != 0 {
            match recompressed(&rgb, width, height, crf)? {
                Some(compressed) => (rgb, width, height) = compressed,
                None => eprintln!("ffmpeg is not on the PATH: the pictures are used as they are, not compressed as the model's makers do"),
            }
        }
        images.push(diffuse_models::ltx_pipeline::Still { rgb, width, height, frame, place, strength });
    }
    // The dev model, guided (`--dev`): its own first stage, and the distilled LoRA in the second's.
    let dev = words.option(&["--dev"]).map(|how| dev_of(words, how, retaken.is_some())).transpose()?;
    for name in ["--negative", "--steps", "--guidance", "--sound-guidance", CACHE] {
        ensure!(dev.is_some() || words.option(&[name]).is_none(), "{name} goes with --dev: the distilled model is not guided");
    }
    ensure!(
        dev.is_none() || ["--stage1-steps", "--stage2-steps"].iter().all(|name| words.option(&[name]).is_none()),
        "--stage1-steps and --stage2-steps are the distilled model's: --steps is the dev model's"
    );
    let sparse: Option<f32> = words.option(&["--sparse"]).map(str::parse).transpose().context("--sparse is a number: 1, 1.3")?;
    ensure!(sparse.is_none_or(|tau| (0.0..=3.0).contains(&tau)), "--sparse is from 0 (half of the blocks attended to) to 3 (few): 1.3 is a tenth");
    let mut request = diffuse_models::ltx_pipeline::Request {
        prompt: words.plain[1].clone(),
        width,
        height,
        frames,
        fps,
        seed: words.number("--seed", clock)?,
        group: words.number("--group", diffuse_models::ltx_transformer::Transformer::GROUP)?,
        tiling,
        guide,
        images,
        one_stage: stages == 1,
        chunk: words.number("--chunk", 0)?,
        carry,
        before,
        retake,
        heard,
        dev,
        diffusion: None,
        sparse,
    };
    ensure!([32, 64, 128].contains(&request.group), "--group is 32, 64 or 128, not {}", request.group);
    let threads: usize = words.number("--threads", 8)?;
    let folders = words.models()?;
    let mut files = Vec::new();
    let mut names = video_files(&folders);
    if request.dev.is_some() {
        (names[0], names[1]) = (LTX[0], LTX_DEV[0]);
    }
    for (what, name) in names {
        let path = find_in(&folders, name).with_context(|| format!("LTX-2.5's {what} ({name}) is not under {}", shown(&folders)))?;
        files.push(WeightFile::open(&path).with_context(|| format!("{} cannot be read", path.display()))?);
    }
    if diffusion {
        let (what, name) = LTX_DIFFUSION;
        let path = find_in(&folders, name).with_context(|| format!("LTX-2.5's {what} ({name}) is not under {}", shown(&folders)))?;
        request.diffusion = Some(WeightFile::open(&path).with_context(|| format!("{} cannot be read", path.display()))?);
    }
    check_ltx_packing(words, &files[1])?;
    // (The dev model's second stage: the same file again, with the distilled LoRA too. The makers' best way has a
    // quarter of it in the first stage and a half in the second.)
    if let Some(dev) = request.dev.as_mut().filter(|d| !request.one_stage || d.fine) {
        let (what, name) = LTX_DEV[1];
        let path = find_in(&folders, name).with_context(|| format!("LTX-2.5's {what} ({name}) is not under {}", shown(&folders)))?;
        let with = |strength: f32| [loras.clone(), vec![Lora { path: path.clone(), strength }]].concat();
        if !request.one_stage {
            let mut refiner = [WeightFile::open(files[1].path())?];
            lora::merge(&mut refiner, &with(if dev.fine { 0.5 } else { 1.0 }))?;
            let [refiner] = refiner;
            dev.refiner = Some(refiner);
        }
        if dev.fine {
            loras = with(0.25);
        }
    }
    let more = match dfr {
        Some(times) => {
            let open = |(what, name): (&str, &str)| {
                find_in(&folders, name).with_context(|| format!("LTX-2.5's {what} ({name}) is not under {}", shown(&folders)))
            };
            let temporal = if times > 1 { Some(WeightFile::open(&open(LTX_DFR[1])?)?) } else { None };
            Some((LoraWeights::open(&open(LTX_DFR[0])?, ltx_dfr::DETAILING)?, temporal))
        }
        None => None,
    };
    said(&loras, &lora::merge(&mut files[1..2], &loras)?);
    let files: [WeightFile; 5] = files.try_into().map_err(|_| anyhow::anyhow!("five files"))?;
    writable(out)?;
    let gpu = Gpu::open()?;
    eprintln!(
        "LTX-2.5 {} (the LTX-2 Community License), {}x{}, {} frames at {} a second, seed {}, on {} (driver {})",
        request.dev.as_ref().map_or("distilled".to_string(), |d| format!("dev, {} {}steps", d.steps, if d.fine { "second-order " } else { "" })),
        request.width,
        request.height,
        request.frames,
        request.fps,
        request.seed,
        gpu.caps.name,
        gpu.caps.driver
    );
    if let Some(guide) = &request.guide {
        let (path, smaller) = (guide.lora.file.path().display(), guide.lora.smaller);
        let size = if smaller > 1 { format!(", {smaller} times smaller") } else { String::new() };
        let name = words.option(&["--guide"]).unwrap_or("");
        eprintln!("with the IC-LoRA {path} at {}, guided by {name} at {}{size}", guide.lora.strength, guide.strength);
    }
    for image in &request.images {
        let how = if image.place { "in place of" } else { "as a guide at" };
        eprintln!("with a picture of {}x{} {how} frame {}, strength {}", image.width, image.height, image.frame, image.strength);
    }
    if let Some(retake) = &request.retake {
        let what = if !retake.video {
            "sound"
        } else if !retake.sound {
            "pictures"
        } else {
            "pictures and sound"
        };
        let to = retake.span[1].min(frames as f32 / fps);
        eprintln!("the {what} of {} made again from {} s to {to:.2} s", retaken.unwrap_or(""), retake.span[0]);
    }
    if let Some(path) = extended {
        eprintln!("going on from {path}: {} frames added to its {count}", frames - carry);
    }
    if let Some(path) = words.option(&["--sound"]) {
        eprintln!("made to go with {path}");
    }
    let chunks = request.chunks()?.len();
    if chunks > 1 {
        eprintln!("in {chunks} chunks of at most {} frames, sharing {carry}", request.chunk);
    }
    let start = Instant::now();
    let steps = [words.number("--stage1-steps", 8usize)?, words.number("--stage2-steps", 3usize)?];
    let mut log = |line| eprintln!("{line}");
    let mut made = match (dfr, &more) {
        (Some(times), Some((detail, temporal))) => {
            let request = Dfr {
                prompt: request.prompt,
                width,
                height,
                frames,
                fps,
                seed: request.seed,
                group: request.group,
                images: request.images,
                rounds: times.ilog2(),
                larger: stages == 3,
                diffusion: request.diffusion,
                sparse: request.sparse,
            };
            let (count, rate) = request.result();
            eprintln!("by DFR: {count} frames at {rate} a second");
            ltx_dfr::make(&gpu, &files, temporal.as_ref(), detail, &request, threads, &mut Watch::text(&mut log))?
        }
        _ => diffuse_models::ltx_pipeline::make_with_steps(&gpu, &files, &request, threads, steps, &mut Watch::text(&mut log))?,
    };
    // (The existing clip's own frames and sound, up to those it went on from.)
    if let (Some((mut all, sound)), true) = (clip, kept > 0) {
        all.truncate(bytes(kept));
        all.append(&mut made.frames);
        let mut start = cut(&sound.unwrap_or_default(), 0, kept);
        start.iter_mut().zip(&mut made.sound).for_each(|(all, new)| all.append(new));
        (made.frames, made.sound, made.count) = (all, start, kept + made.count);
    }
    let clip = made;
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
        let made = diffuse_models::ltx_pipeline::make_hdr(
            &gpu,
            &files,
            &request,
            threads,
            &mut Watch::text(&mut |line| eprintln!("{line}")),
            &mut |t, codes| {
                if t >= real as usize {
                    return Ok(());
                }
                // (Cropped back to the source's size.)
                let mut cropped = Vec::with_capacity(w * h * 3);
                for row in codes.chunks(gen_w as usize * 3).take(h) {
                    cropped.extend_from_slice(&row[..w * 3]);
                }
                tx.send((t, cropped)).map_err(|_| anyhow::anyhow!("the frames' writer stopped"))
            },
        );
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
    let read = read_frames(path, width, height, Some(frames))?;
    let got = read.len() / (width * height * 3) as usize;
    ensure!(got >= frames as usize, "{path} has {got} frames, the clip {frames}");
    Ok(read)
}

/// All of a video's frames, the same way.
fn every_frame(path: &str, width: u32, height: u32) -> Result<Vec<u8>> {
    read_frames(path, width, height, None)
}

fn read_frames(path: &str, width: u32, height: u32, frames: Option<u32>) -> Result<Vec<u8>> {
    ensure!(Path::new(path).is_file(), "{path} is not a file");
    let scale = format!("scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}");
    let mut command = std::process::Command::new("ffmpeg");
    command.args(["-loglevel", "error", "-i", path]);
    if let Some(frames) = frames {
        command.args(["-frames:v", &frames.to_string()]);
    }
    let output = command
        .args(["-vf", &scale, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stderr(std::process::Stdio::inherit())
        .output()
        .context("ffmpeg reads the video and is not on the PATH")?;
    ensure!(output.status.success(), "ffmpeg could not read {path}");
    Ok(output.stdout)
}

/// A file's sound, left and right at 48 kHz (one side twice if it has one), read by ffmpeg; none if it has none.
fn sound_of(path: &str) -> Result<Option<Stereo>> {
    ensure!(Path::new(path).is_file(), "{path} is not a file");
    let streams = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", path])
        .output()
        .context("ffprobe reads the sound and is not on the PATH")?;
    ensure!(streams.status.success(), "ffprobe could not read {path}");
    if streams.stdout.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    let output = std::process::Command::new("ffmpeg")
        .args(["-loglevel", "error", "-i", path, "-map", "0:a:0", "-ac", "2", "-ar", "48000", "-f", "f32le", "-"])
        .stderr(std::process::Stdio::inherit())
        .output()
        .context("ffmpeg reads the sound and is not on the PATH")?;
    ensure!(output.status.success(), "ffmpeg could not read the sound of {path}");
    let mut sound = Stereo::default();
    for both in output.stdout.as_chunks::<8>().0 {
        let [a, b, c, d, e, f, g, h] = *both;
        sound[0].push(f32::from_le_bytes([a, b, c, d]));
        sound[1].push(f32::from_le_bytes([e, f, g, h]));
    }
    Ok((!sound[0].is_empty()).then_some(sound))
}

/// `diffuse sound`: a sound without a video.
fn sound(words: &Words) -> Result<()> {
    words.only(&["-o", "--out", "--seconds", "--seed", "--lora", "--group", "--models", "--threads"])?;
    ensure!(words.plain.len() == 2, "one prompt, in quotes\n{USAGE}");
    let out = words.option(&["-o", "--out"]).context("say where to write the sound: -o sound.wav")?;
    let clock = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64 % (1 << 32)).unwrap_or(1);
    let request = diffuse_models::ltx_pipeline::SoundRequest {
        prompt: words.plain[1].clone(),
        seconds: words.number("--seconds", 5.0)?,
        seed: words.number("--seed", clock)?,
        group: words.number("--group", diffuse_models::ltx_transformer::Transformer::GROUP)?,
    };
    ensure!([32, 64, 128].contains(&request.group), "--group is 32, 64 or 128, not {}", request.group);
    let threads: usize = words.number("--threads", 8)?;
    let (folders, loras) = (words.models()?, words.loras()?);
    let all = video_files(&folders);
    let mut files = Vec::new();
    for (what, name) in [all[0], all[1], all[4]] {
        let path = find_in(&folders, name).with_context(|| format!("LTX-2.5's {what} ({name}) is not under {}", shown(&folders)))?;
        files.push(WeightFile::open(&path).with_context(|| format!("{} cannot be read", path.display()))?);
    }
    check_ltx_packing(words, &files[1])?;
    said(&loras, &lora::merge(&mut files[1..2], &loras)?);
    let files: [WeightFile; 3] = files.try_into().map_err(|_| anyhow::anyhow!("three files"))?;
    writable(out)?;
    let gpu = Gpu::open()?;
    eprintln!(
        "LTX-2.5 distilled, its sound alone (the LTX-2 Community License), {} s, seed {}, on {} (driver {})",
        request.seconds, request.seed, gpu.caps.name, gpu.caps.driver
    );
    let start = Instant::now();
    let sound = diffuse_models::ltx_pipeline::make_sound(&gpu, &files, &request, threads, &mut Watch::text(&mut |line| eprintln!("{line}")))?;
    let partial = PathBuf::from(format!("{out}.partial"));
    std::fs::write(&partial, wav(&sound)).with_context(|| format!("{} cannot be written", partial.display()))?;
    std::fs::rename(&partial, out).with_context(|| format!("{out} cannot be written"))?;
    eprintln!("{out}: {:.2} s of 48 kHz stereo, 24-bit, in {:.1} s", sound[0].len() as f64 / 48_000.0, start.elapsed().as_secs_f64());
    Ok(())
}

/// A WAV file of a sound, 48 kHz, 24 bits.
fn wav(sound: &Stereo) -> Vec<u8> {
    let bytes = sound[0].len() as u32 * 6;
    let mut out = Vec::with_capacity(44 + bytes as usize);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend([1u16, 2].map(u16::to_le_bytes).as_flattened());
    out.extend([48_000u32, 288_000].map(u32::to_le_bytes).as_flattened());
    out.extend([6u16, 24].map(u16::to_le_bytes).as_flattened());
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    for (l, r) in sound[0].iter().zip(&sound[1]) {
        for v in [l, r] {
            out.extend(&((v.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32).to_le_bytes()[..3]);
        }
    }
    out
}

fn models(words: &Words, out: &mut dyn Write) -> Result<()> {
    words.only(&["--models", "--format"])?;
    let folders = words.models()?;
    match words.option(&["--format"]) {
        None | Some("text") => {}
        Some("json") => {
            let mut all = catalogue(&folders);
            all["folders"] = serde_json::json!(folders.iter().map(|f| f.display().to_string()).collect::<Vec<_>>());
            writeln!(out, "{all}")?;
            return Ok(());
        }
        Some(other) => bail!("--format is text or json, not {other}"),
    }
    writeln!(out, "under {}:", shown(&folders))?;
    for model in &MODELS {
        let sampling = model.guidance.map_or("no guidance".to_string(), |g| format!("guidance {g}"));
        writeln!(out, "{} ({}): {} steps, {sampling}", model.name, model.title, model.steps)?;
        for (what, name) in model.files {
            match find_in(&folders, name) {
                Some(path) => writeln!(out, "  {what:<13} {}", path.display())?,
                None => writeln!(out, "  {what:<13} missing: {}", either(name))?,
            }
        }
    }
    match ace_music_folder(&folders) {
        Some(path) => writeln!(out, "music (ACE Music V1 Flash, \"ACE Music\", https://acemusic.ai): {}", path.display())?,
        None => writeln!(out, "music (ACE Music V1 Flash, \"ACE Music\", https://acemusic.ai): missing: {ACE_MUSIC}")?,
    }
    writeln!(out, "video (LTX-2.5 distilled, the LTX-2 Community License)")?;
    for (what, name) in video_files(&folders) {
        match find_in(&folders, name) {
            Some(path) => writeln!(out, "  {what:<13} {}", path.display())?,
            None => writeln!(out, "  {what:<13} missing: {name}")?,
        }
    }
    writeln!(out, "hdr (LTX-2.5 SDR-to-HDR IC-LoRA, the LTX-2 Community License)")?;
    for (what, name) in HDR {
        match find_in(&folders, name) {
            Some(path) => writeln!(out, "  {what:<13} {}", path.display())?,
            None => writeln!(out, "  {what:<13} missing: {name}")?,
        }
    }
    writeln!(out, "edit (Qwen-Image-Edit 2511 and 2509, Apache-2.0; or FLUX 3 Image Klein above)")?;
    for name in QWEN_EDIT {
        match find_in(&folders, &format!("{name}/transformer")) {
            Some(path) => writeln!(out, "  {name:<21} {}", path.display())?,
            None => writeln!(out, "  {name:<21} missing: {name}/transformer")?,
        }
    }
    for (variant, files) in [("", UPSCALER), (" Flash", FLASH)] {
        writeln!(out, "upscale (Kandinsky ImageSR 2.0{variant}): x1, x2 or x4, creativity 0 to 8")?;
        for (what, name) in files {
            match upscaler_file(&folders, name) {
                Some(path) => writeln!(out, "  {what:<13} {}", path.display())?,
                None => writeln!(out, "  {what:<13} missing: {name}")?,
            }
        }
    }
    Ok(())
}

/// Which of every command's models are whole under `folders`, and what each misses (`diffuse models --format json`, what a
/// program reads: each command's models by name, their title, `whole`, the files `missing`, and their sampling's defaults).
fn catalogue(folders: &[PathBuf]) -> Value {
    let missing = |files: &[(&str, &str)]| -> Vec<String> {
        files.iter().filter(|(_, name)| find_in(folders, name).is_none()).map(|(what, name)| format!("{what}: {}", either(name))).collect()
    };
    let entry = |name: &str, title: &str, missing: Vec<String>, extra: Value| {
        let mut value = json!({ "name": name, "title": title, "whole": missing.is_empty(), "missing": missing });
        if let (Some(value), Some(extra)) = (value.as_object_mut(), extra.as_object()) {
            value.extend(extra.clone());
        }
        value
    };
    let image: Vec<Value> = MODELS
        .iter()
        .map(|m| entry(m.name, m.title, missing(&m.files), json!({ "steps": m.steps, "guidance": m.guidance, "family": format!("{:?}", m.family) })))
        .collect();
    let flux3: Vec<Value> = MODELS
        .iter()
        .filter(|m| m.name.starts_with("flux3"))
        .map(|m| entry(m.name, &format!("{} (edit)", m.title), missing(&m.files), json!({ "steps": m.steps, "guidance": m.guidance })))
        .collect();
    let mut edit: Vec<Value> = QWEN_EDIT
        .iter()
        .map(|name| {
            let lacks = if find_in(folders, &format!("{name}/transformer")).is_some() { vec![] } else { vec![format!("{name}/transformer")] };
            entry(name.trim_start_matches("Qwen-Image-Edit-"), name, lacks, json!({ "steps": 40, "cfg": 4 }))
        })
        .collect();
    edit.extend(flux3);
    let upscale: Vec<Value> = [("4b", "Kandinsky ImageSR 2.0", UPSCALER), ("flash", "Kandinsky ImageSR 2.0 Flash", FLASH)]
        .into_iter()
        .map(|(name, title, files)| {
            let lacks = files.iter().filter(|(_, f)| upscaler_file(folders, f).is_none()).map(|(what, f)| format!("{what}: {f}")).collect();
            entry(name, title, lacks, json!({}))
        })
        .collect();
    let ltx = video_files(folders);
    let video = entry(
        "ltx-2.5",
        "LTX-2.5 distilled",
        missing(&ltx),
        json!({
            "dev": missing(&LTX_DEV).is_empty(),
            "dfr": missing(&LTX_DFR).is_empty(),
            "diffusion": missing(&[LTX_DIFFUSION]).is_empty(),
        }),
    );
    let sound = entry("ltx-2.5", "LTX-2.5's sound", missing(&[ltx[0], ltx[1], ltx[4]]), json!({}));
    let music = entry(
        "ace-music",
        "ACE Music V1 Flash",
        if ace_music_folder(folders).is_some() { vec![] } else { vec![format!("{ACE_MUSIC}/lm")] },
        json!({}),
    );
    let hdr = entry("ltx-2.5-hdr", "LTX-2.5 SDR-to-HDR", missing(&HDR), json!({}));
    json!({
        "image": image,
        "edit": edit,
        "upscale": upscale,
        "video": [video],
        "sound": [sound],
        "music": [music],
        "hdr": [hdr],
    })
}

fn gpu(words: &Words, out: &mut dyn Write) -> Result<()> {
    words.only(&[])?;
    let gpu = Gpu::open()?;
    let c = &gpu.caps;
    let memory = if cfg!(all(target_os = "macos", target_arch = "aarch64")) { "GiB recommended working set" } else { "GB of its own" };
    writeln!(out, "{} (driver {}), {:.1} {memory}", c.name, c.driver, c.vram as f64 / (1u64 << 30) as f64)?;
    writeln!(out, "matrix units: {}; bf16 on them: {}", if c.coop { "yes" } else { "no" }, if c.coop_bf16 { "yes" } else { "no" })?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words = Words::read(&args)?;
    match words.plain.first().map(String::as_str) {
        Some("worker") => worker::worker(&words),
        _ => command(&words, None, &mut io::stdout().lock()),
    }
}

/// A command, alone or one of a worker's requests (the models it keeps on the card between them). A command that
/// keeps none has the card to itself.
fn command(words: &Words, mut resident: Option<&mut Resident>, out: &mut dyn Write) -> Result<()> {
    let name = words.plain.first().map(String::as_str);
    if let (Some(resident), Some("edit" | "music" | "video" | "sound" | "hdr")) = (resident.as_deref_mut(), name) {
        resident.clear();
    }
    match name {
        Some("image") => image(words, resident),
        Some("upscale") => upscale(words, resident),
        Some("edit") => edit(words),
        Some("music") => music(words),
        Some("video") => video(words),
        Some("sound") => sound(words),
        Some("hdr") => hdr(words),
        Some("worker") => bail!("a worker runs commands, not another worker"),
        _ => report(words, out),
    }
}

/// A reader can finish after the first few lines of a model listing. Limit broken-pipe
/// handling to these reports so a failure writing a generated file is never hidden.
fn report(words: &Words, out: &mut dyn Write) -> Result<()> {
    let result = match words.plain.first().map(String::as_str) {
        Some("--version" | "version") => writeln!(
            out,
            "diffuse {}\nMusic by ACE Music V1 Flash: \"ACE Music\", https://acemusic.ai\nIdeogram 4.6 dev's weights: the Ideogram Non-Commercial Model Agreement, Copyright (c) Ideogram, Inc.\nLTX-2.5's weights: the LTX-2 Community License, Lightricks Ltd.",
            env!("CARGO_PKG_VERSION")
        ).map_err(Into::into),
        Some("--help" | "-h") => writeln!(out, "{USAGE}").map_err(Into::into),
        Some("models") => models(words, out),
        Some("gpu") => gpu(words, out),
        _ => bail!("{USAGE}"),
    };
    match result {
        Err(err) if err.downcast_ref::<io::Error>().is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) => Ok(()),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_and_usage_flags_are_whole_commands() {
        let read = |command: &str| {
            let words = Words::read(&[command.into()]).unwrap();
            let mut out = Vec::new();
            report(&words, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        let version = read("--version");
        assert!(version.starts_with(&format!("diffuse {}\n", env!("CARGO_PKG_VERSION"))));
        assert_eq!(version, read("version"));
        assert_eq!(read("--help"), format!("{USAGE}\n"));
        assert_eq!(read("-h"), read("--help"));
        assert!(Words::read(&["image".into(), "--version".into()]).is_err());
        let words = Words::read(&["image".into(), "--negative".into(), "--help".into()]).unwrap();
        assert_eq!(words.option(&["--negative"]), Some("--help"));
    }

    #[test]
    fn an_early_reader_exit_is_ok_but_other_output_errors_are_reported() {
        struct Fail(io::ErrorKind);
        impl Write for Fail {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(self.0.into())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let words = Words::read(&["models", "--models", "."].map(String::from)).unwrap();
        assert!(report(&words, &mut Fail(io::ErrorKind::BrokenPipe)).is_ok());
        let err = report(&words, &mut Fail(io::ErrorKind::PermissionDenied)).unwrap_err();
        assert_eq!(err.downcast_ref::<io::Error>().unwrap().kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn a_picture_s_place_in_a_clip_is_a_frame_a_time_or_the_end() {
        let of = |text: &str| placed(text, 121, 24.0).unwrap();
        let at = |path: &str, frame: i32, strength: f32, place: bool| Placed { path: PathBuf::from(path), frame, strength, place };
        assert_eq!(of("a.png"), at("a.png", 0, 1.0, true));
        assert_eq!(of("C:\\a@b\\c.png"), at("C:\\a@b\\c.png", 0, 1.0, true));
        assert_eq!(of("a.png@0:0.8"), at("a.png", 0, 0.8, true));
        assert_eq!(of("a.png@0:guide"), at("a.png", 0, 1.0, false));
        assert_eq!(of("a.png@-24"), at("a.png", -24, 1.0, false));
        assert_eq!(of("a.png@-1s:0.5"), at("a.png", -24, 0.5, false));
        assert_eq!(of("a.png@last"), at("a.png", 120, 1.0, false));
        assert_eq!(of("a.png@41:1:replace"), at("a.png", 41, 1.0, true));
        assert!(placed("a.png@3:1.5", 121, 24.0).is_err() && placed("a.png@3:held", 121, 24.0).is_err());
    }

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
    fn the_cache_s_threshold_may_be_left_out_and_few_steps_or_fresh_noise_are_refused() {
        let read = |line: &str| Words::read(&line.split(' ').map(String::from).collect::<Vec<_>>()).unwrap();
        let of = |line: &str, sampler, steps| read(line).cache(sampler, steps);
        assert_eq!(of("image fox -o fox.png", Sampler::Euler, 4).unwrap(), None);
        for line in ["image fox --cache -o fox.png", "image --cache fox -o fox.png", "image fox -o fox.png --cache"] {
            assert_eq!(read(line).plain, ["image", "fox"], "{line}");
            assert_eq!(of(line, Sampler::Euler, 50).unwrap(), Some(StepCache::THRESHOLD), "{line}");
        }
        assert_eq!(of("image fox --cache 0.2", Sampler::Res2m, 50).unwrap(), Some(0.2));
        assert!(of("image fox --cache", Sampler::Euler, 4).is_err() && of("image fox --cache", Sampler::Lcm, 50).is_err());
        assert!(of("image fox --cache 0", Sampler::Euler, 50).is_err());
    }

    #[test]
    fn a_sound_is_written_as_a_wav() {
        let bytes = wav(&[vec![0.0, 1.0], vec![-1.0, 0.5]]);
        assert_eq!((bytes.len(), &bytes[..4], &bytes[36..40], bytes[40]), (56, b"RIFF".as_slice(), b"data".as_slice(), 12));
        assert_eq!((&bytes[44..47], &bytes[47..50], &bytes[50..53]), ([0u8; 3].as_slice(), [1, 0, 0x80].as_slice(), [0xff, 0xff, 0x7f].as_slice()));
    }

    #[test]
    fn variants_hold_seed_order_and_limit_host_memory_before_sampling() {
        let words = Words::read(&["image", "a hill", "--also-prompt", "clouds above the hill", "--also-prompt", "a hill"].map(String::from)).unwrap();
        let list = ImageList::new(&words, Family::Klein, 2, 41, (1024, 1024)).unwrap();
        assert_eq!(list.prompts, ["a hill", "clouds above the hill", "a hill"]);
        assert_eq!(list.total(), 6);
        assert_eq!((0..6).map(|i| list.picture(i)).collect::<Vec<_>>(), [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]);
        assert!(ImageList::new(&words, Family::ZImage, 2, 41, (1024, 1024)).is_err());
        assert!(ImageList::new(&words, Family::Klein, 2, u64::MAX, (1024, 1024)).is_err());
        assert!(ImageList::new(&words, Family::Klein, 1, u64::MAX, (1024, 1024)).is_ok());
        assert!(ImageList::new(&words, Family::Klein, 22, 41, (1024, 1024)).is_err());
        assert!(ImageList::new(&words, Family::Klein, 1, 41, (8192, 8192)).is_err());
        assert!(ImageList::new(&words, Family::Klein, 0, 41, (1024, 1024)).is_err());

        let mut full = Words { plain: vec!["image".into(), "plain".into()], options: vec![("--also-prompt".into(), "bright".into()); 15] };
        let list = ImageList::new(&full, Family::Klein, 4, 41, (2048, 1024)).unwrap();
        assert_eq!((list.total(), list.picture(63)), (64, (15, 3)));
        assert!(ImageList::new(&full, Family::Klein, 4, 41, (2048, 1040)).is_err());
        full.options.push(("--also-prompt".into(), "dark".into()));
        assert!(ImageList::new(&full, Family::Klein, 1, 41, (256, 256)).is_err());

        let ordinary = Words::read(&["image", "one prompt"].map(String::from)).unwrap();
        let list = ImageList::new(&ordinary, Family::Moss, 3, 7, (1024, 1024)).unwrap();
        assert_eq!((list.total(), list.picture(2)), (3, (0, 2)));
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
    fn noise_levels_are_read_and_refused() {
        assert_eq!(sigmas("1, 0.91").unwrap(), [1.0, 0.91, 0.0]);
        assert_eq!(sigmas("1,0.5,0").unwrap(), [1.0, 0.5, 0.0]);
        for wrong in ["", "0", "a", "0.5,0.9", "2,1", "1,1", "1,nan"] {
            assert!(sigmas(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_model_s_file_is_found_in_a_folder_inside() {
        let root = std::env::temp_dir().join(format!("diffuse-cli-test-{}", std::process::id()));
        let inside = root.join("vae").join("deeper");
        std::fs::create_dir_all(&inside).unwrap();
        std::fs::write(inside.join("flux2-vae.safetensors"), b"x").unwrap();
        assert_eq!(find(&root, "flux2-vae.safetensors", 4), Some(inside.join("flux2-vae.safetensors")));
        assert_eq!(find_in(std::slice::from_ref(&root), "other.safetensors|flux2-vae.safetensors"), Some(inside.join("flux2-vae.safetensors")));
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
        // What a program reads of it: Klein whole, the video model not, and what it misses.
        let all = catalogue(&folders);
        assert_eq!(
            (all["image"][0]["name"].as_str(), all["image"][0]["whole"].as_bool(), all["image"][0]["steps"].as_u64()),
            (Some("klein"), Some(true), Some(4))
        );
        assert_eq!((all["video"][0]["whole"].as_bool(), all["video"][0]["missing"].as_array().map(Vec::len)), (Some(false), Some(5)));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
