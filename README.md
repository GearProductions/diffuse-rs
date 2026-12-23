# diffuse-rs

**Diffusion models in pure Rust, 2 to 9 times faster than their official PyTorch code, and ahead of ComfyUI.**

No Python, no PyTorch, no CUDA toolkit: one binary and the display driver. The engine writes its own GPU kernels
in Rust and runs them through Vulkan or Metal. It works as a command and as a library.

**On a Mac?** Start with the [Apple Silicon quick start](#apple-silicon) for FLUX.2 Klein, Z-Image,
MOSS-Image, Kandinsky ImageSR and LTX-2.5 with stereo sound. The comparisons below use NVIDIA GPUs.
[Mac benchmarks](docs/BENCH.md#apple-m5) report end-to-end times and prompt memory separately.

## Against the official code

| Model | Command | diffuse-rs | Official PyTorch code | Faster | Licence of the weights |
|---|---|---:|---:|---:|---|
| FLUX.2 Klein 4B, 4 steps (Blackwell) | `diffuse image` | 0.69 s | 1.22 to 1.31 s | **1.8x** | Apache-2.0 |
| Z-Image | `diffuse image --model z-image` | 28 s | 192 s | **6.9x** | Apache-2.0 |
| Ideogram 4.6 dev | `diffuse image --model ideogram` | 28 s | 264 s | **9.4x** | Non-commercial; commercial use under US$1M revenue only |
| Krea 2 Turbo, 8 steps (RTX 5090) | `diffuse image --model krea2-turbo` | 3.9 s; 1.7 s in 8 bits | 4.4 s; 2.6 s (ComfyUI\*\*) | **1.1x; 1.5x** | Krea 2 Community: commercial use under US$1M revenue only, content filters required |
| MOSS-Image, 50 steps (RTX 5090) | `diffuse image --model moss` | 27.7 s; 12.6 s in 8 bits | 35.0 s | **1.3x**; 2.8x in 8 bits | Apache-2.0 |
| Kandinsky ImageSR 2.0 | `diffuse upscale` | 11.1 s | 79 s | **7.1x** | MIT |
| ACE Music V1 Flash, by [ACE Music](https://acemusic.ai) | `diffuse music` | 21 to 26 s, 3.0 GB | 68 to 74 s, 9.6 GB | **2.6x** | ACE Music community licence |
| LTX-2.5: video with sound; the distilled and dev models, DFR, pictures at any frame, LoRAs and IC-LoRAs, retakes, longer clips, SDR to HDR | `diffuse video`, `diffuse hdr` | 98 s | 203 s\* | **2.1x** | LTX-2.x Community (free under US$10M revenue) |
| Qwen-Image-Edit 2511 and 2509 | `diffuse edit` | 76 s | 1041 s\* | **13.7x** | Apache-2.0 |
| FLUX 3 Image Klein, 16 steps, and editing with it (RTX 5090) | `diffuse image --model flux3`, `diffuse edit --model flux3` | 3.0 s; 1.4 s in 8 bits | 3.0 s; 1.9 s (ComfyUI\*\*) | **1.0x; 1.4x** | FLUX Kommunity: commercial use under US$5M revenue only, content filters or review required |

Times are on a Quadro RTX 6000 (Turing) unless noted, on the same machine and day as the reference, from the
code each model's makers publish (diffusers where that is what they publish), in bf16. Turing has no bf16 tensor
cores, which slows a bf16 reference. \*The bf16 weights do not fit the card, so the reference streams them from the
CPU while the engine holds them in 8 bits. \*\*Measured against ComfyUI, the sampling alone, the models loaded: bf16
against bf16, 8-bit integers against its fastest 8-bit floats. Every model's parts match its makers' code number for number;
[`docs/BENCH.md`](docs/BENCH.md) has every measurement and how it was taken.

Kandinsky ImageSR 2.0 Flash (MIT) runs too, with `diffuse upscale --model flash`: twice as fast as the 4B model, and level
with its makers' own fast code at 2048 x 2048 ([docs/BENCH.md](docs/BENCH.md)).

Pictures go in as well as prompts: up to four references for Klein and three for Qwen-Image-Edit, image to image and
inpainting on every image model, and pose, depth or edge control for Z-Image
([docs/USAGE.md](docs/USAGE.md#a-picture-from-pictures)).

Every image model samples by Euler's steps, its makers' way, or by `--sampler euler-ancestral`, `lcm`, `er-sde`,
`res-2m` or `res-2s`, checked against ComfyUI's own ([docs/USAGE.md](docs/USAGE.md#samplers)).

## Ahead of ComfyUI too

ComfyUI is usually the fastest way to run these models under PyTorch. FLUX.2 Klein 4B distilled, 4 steps at
1024 x 1024, ComfyUI 0.45.3 on the same machine on the same day:

| Card | diffuse-rs | ComfyUI |
|---|---:|---:|
| RTX PRO 6000 Blackwell, bf16 | **0.60 s** | 0.66 s |
| RTX PRO 6000 Blackwell, 8 bits | **0.39 s** (`--products i8`) | 0.49 s (`fp8_e4m3fn_fast`) |
| RTX 3060 12 GB, 8 bits | **2.43 s, 5.3 GB** | 4.87 s, 11.6 GB (bf16, `--fast`: no 8-bit floats before Ada) |
| RTX 3080 Ti 12 GB, 8 bits | **1.00 s** | 1.77 s (bf16, `--fast`) |
| RTX 3090 24 GB, 8 bits | **1.02 s** | 1.82 s (bf16, `--fast`) |
| RTX 4060 Ti 16 GB (100 W), 8 bits | **1.40 s** | 2.89 s (`fp8_e4m3fn_fast`) |
| RTX 4070 12 GB, 8 bits | **1.12 s** | 1.98 s (`fp8_e4m3fn_fast`) |
| RTX 5060 Ti 16 GB, 8 bits | **1.27 s** | 2.48 s (`fp8_e4m3fn_fast`) |
| RTX 5070 12 GB, 8 bits | **0.93 s** | 1.73 s (`fp8_e4m3fn_fast`) |
| Quadro RTX 6000 (Turing) | **2.16 s, 8.3 GB** | 2.68 s, 18.6 GB (fp16) |

GeForce cards multiply 8-bit integers four times as fast as bf16 with float sums (their rate of float sums is
halved), which `--products i8` uses for its products and its attentions' scores; ComfyUI's fastest is 8-bit floats
with float sums. The consumer cards were rented, on Linux (docs/BENCH.md, 20 December, later).

LTX-2.5 and Qwen-Image-Edit stream the blocks a card cannot hold from the machine's memory, beside the blocks that
compute: on an RTX 5060 Ti 16 GB a 49-frame clip with sound takes 90 s; planned as for a 12 GB card, both fit in
11.1 GB at nearly the same speed.

Z-Image and Ideogram take `--products i8` too, which puts them on 12 GB cards: an RTX 3060 makes Z-Image's 1024 x
1024 picture in 152 s and Ideogram's in 41 s; an RTX 5060 Ti, Z-Image's in 66 s against 136 s in bf16.

On Blackwell the engine's own matrix products beat cuBLAS on every Klein layer (257 to 279 TFLOPS against 255 to
271); on Turing they are still 12 % behind. On an RTX 5090 Krea 2 Turbo's 8 steps
take 3.90 s against ComfyUI's 4.40, and 1.73 against 2.61 in 8 bits. FLUX 3 Image Klein's 16 steps take
3.02 s against 2.96 (2 % behind), and 1.39 against 1.95 in 8 bits.

MOSS-Image on an RTX 5090, 1024 x 1024, against ComfyUI 0.49.0: in bf16 27.6 s against 30.4 s for 50 steps, and 1.3 s
against 1.5 s for 4 steps with a LoRA. In 8 bits ComfyUI is ahead, 10.6 s against 12.7 s for 50 steps (0.7 s each for 4):
its attention computes the values in integers too. The other models are not yet measured against ComfyUI.

## Quick start

### Apple Silicon

The native Rust backend uses Metal 4. Setup and generation need neither Python nor MLX.
We tested on a 32 GB M5 running macOS 26.3. Use a native arm64 shell, Rust 1.99 or newer
and the Xcode Command Line Tools. If you installed Rust with rustup and your shell cannot
find `cargo`, run `. "$HOME/.cargo/env"` first.

Run these commands from the repository root. The first builds the CLI and checks the GPU.
The last two download and import the Klein and Z-Image weights once per installation.
Allow about 53 GiB for the downloads and converted files together.

```sh
scripts/metal/setup.sh

# Skip these two commands if the image weights are already imported.
scripts/metal/download.sh images
CARGO_TARGET_DIR=target/metal cargo run --release -p diffuse-weights --example import_images -- models models/native
```

Once the weights are installed, generation works offline.

```sh
scripts/metal/diffuse models
scripts/metal/diffuse image "A red fox asleep on a mossy stone wall at dawn" -o fox.png
```

| Tested model | Mac options |
|---|---|
| FLUX.2 Klein 4B | Defaults to 1024 × 1024 and four steps. Add `--size 512x512 --steps 2` for a quick preview. Use `--reference` for a guide or `--image` to edit. |
| Z-Image | Add `--model z-image` for 50 guided steps. Supports `--image` and LoRAs. The optional adapters give approximate previews with `--distill 2` or `--distill 4`. |
| MOSS-Image SFT | [Download the BF16 files](docs/METAL.md#moss-image) with `scripts/metal/download.sh moss`. Use `--model moss` for generation or masked edits. |
| Kandinsky ImageSR 2.0 | Enlarge a PNG with `upscale --model flash` or `--model 4b`. Each has a separate download. |
| LTX-2.5 with stereo sound | Use the [4-bit pack](docs/METAL.md#import-tested-snapshots) for approximate video or standalone sound. MP4 needs FFmpeg. Use `.avi` for Rust-only output. |

For longer image runs, [step caching](docs/METAL.md#skipping-image-steps) can save time
at the cost of changed details. In a 50-step Z-Image test at 256 × 256 on the M5,
`--cache 0.15` skipped 21 calls and cut wall time from 42.66 to 26.21 seconds.

To enlarge `fox.png`, download Flash once (4.24 GB). It runs directly from those files.

```sh
scripts/metal/download.sh flash
scripts/metal/diffuse upscale fox.png --model flash --scale 2 -o fox-2x.png
```

After importing the LTX-2.5 weights, try a 49-frame clip.

```sh
scripts/metal/diffuse video "A fox running through snow" --size 768x512 --frames 49 -o fox.mp4
```

For larger clips, try `--sparse 1` to trade some detail for faster sampling.
It starts at 4,096 tokens. Try `--size 1024x640` for the 49-frame example.
The [optional diffusion decoder](docs/METAL.md#ltx-video-options) needs one more
download. The default convolutional decoder was faster in our M5 test.

See the [Mac examples](docs/METAL.md#editing-upscaling-and-sound) for editing, starting
a clip from a picture, extending a video and generating a WAV.

When memory is tight, prefix a command with `DIFFUSE_MEMORY=3` to load the text encoder in parts.
This lowers [prompt memory](docs/METAL.md#prompt-memory) and can add loading time. The transformer
and decoder still need their usual memory. Keep the default BF16 image products on Mac.

The [Metal guide](docs/METAL.md#import-tested-snapshots) covers model licences, verified downloads,
optional Z-Image adapters and LTX-2.5 setup.

### Windows and Linux

```
cargo build --release
diffuse image "A red fox asleep on a mossy stone wall at dawn" -o fox.png --models <folder>
diffuse edit photo.png "Make it a watercolor painting" -o edited.png --models <folder>
diffuse video "A red vintage convertible on a coastal road at sunset" -o clip.mp4 --models <folder>
diffuse music "An upbeat synth-pop song" --lyrics lyrics.txt -o song.wav --models <folder>
```

`--models` names the folder of the published weight files; a ComfyUI `models` folder works as is. Every
command, its options and the library API are in [`docs/USAGE.md`](docs/USAGE.md).

These platforms need a Vulkan 1.3 GPU with cooperative matrices, such as an NVIDIA RTX 20 series or later.
The engine has run on Turing, Ampere (RTX 3090, A100), Ada (RTX 4090), Hopper (H100) and Blackwell
(RTX 5090, RTX PRO 6000). On Linux without a display, see [`docs/USAGE.md`](docs/USAGE.md#linux).

### The playground

`diffuse serve --models <folder>` serves a page at http://127.0.0.1:7860/ with every command's options. It
queues runs on the card, shows their progress and results, and passes one run's picture or clip to the next command.
See [the playground](docs/USAGE.md#the-playground).

## No regressions

`python scripts/regress.py <machine> --build` reruns every model's accuracy check, its speed and the command's
pictures against what was recorded on that machine. It fails on an error 2 % larger, a pass 6 % slower or a
picture that changed by one bit.

## More

- [`docs/USAGE.md`](docs/USAGE.md): every command and option.
- [`docs/BENCH.md`](docs/BENCH.md): every measurement, by date.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): how the engine works and why.
- [`docs/RESEARCH.md`](docs/RESEARCH.md): the models, their licences and dates, and the papers behind the choices.

## Licence

diffuse-rs is under the Apache License 2.0 ([`LICENSE`](LICENSE)). It ships no weights: each model is downloaded
from its makers under its own licence, which binds whoever runs it. [`NOTICE`](NOTICE) lists those licences and
what a distribution must carry.
