# diffuse-rs

**Diffusion models in pure Rust, faster than ComfyUI, in less memory.**

No Python, no PyTorch, no CUDA toolkit: one binary and the display driver. The engine writes its own GPU kernels
in Rust and runs them on the tensor cores through Vulkan. It works as a command and as a library.

## Faster than ComfyUI

FLUX.2 Klein 4B distilled, 4 steps at 1024 x 1024, on the same machine on the same day as ComfyUI 0.45.3:

| Card | diffuse-rs | ComfyUI |
|---|---:|---:|
| RTX PRO 6000 Blackwell, bf16 | **0.60 s** | 0.66 s |
| RTX PRO 6000 Blackwell, 8-bit floats | **0.41 s** | 0.49 s (`fp8_e4m3fn_fast`) |
| Quadro RTX 6000 (Turing) | **2.16 s, 8.3 GB** | 2.68 s, 18.6 GB (fp16) |

- On Blackwell, the engine's own matrix products beat cuBLAS on every Klein layer: 257 to 279 TFLOPS against
  255 to 271. On Turing they are still 12 % behind; its attention and fused kernels lead on both cards.
- Every result is checked against the reference implementation before it is timed. [`docs/BENCH.md`](docs/BENCH.md)
  has every measurement and how it was taken.

## Models

| Model | Command | Against its makers' PyTorch code | Licence of the weights |
|---|---|---|---|
| FLUX.2 Klein 4B, base and distilled | `diffuse image` | 0.69 s against 1.22 to 1.31 s (4 steps, Blackwell) | Apache-2.0 |
| Z-Image | `diffuse image --model z-image` | 28 s against 192 s | Apache-2.0 |
| Ideogram 4.6 dev | `diffuse image --model ideogram` | 28 s against 264 s | Non-commercial; commercial use under US$1M revenue only |
| Qwen-Image-Edit 2511 and 2509 | `diffuse edit` | 76 s against 1041 s | Apache-2.0 |
| Kandinsky ImageSR 2.0 | `diffuse upscale` | 11.1 s against 79 s | MIT |
| LTX-2.5: video with sound, IC-LoRAs, SDR to HDR, tiled | `diffuse video`, `diffuse hdr` | 98 s against 203 s | LTX-2.x Community (free under US$10M revenue) |
| ACE Music V1 Flash, by [ACE Music](https://acemusic.ai) | `diffuse music` | a 40 s song in 21 to 26 s and 3.0 GB, against 68 to 74 s and 9.6 GB | ACE Music community licence |
| FLUX 3 Image Klein | transformer only (examples) | a pass in 714 ms against 6341 ms | FLUX Kommunity (free under US$5M revenue) |

Times are on a Quadro RTX 6000 unless noted. These rows compare against each model's own published code, not
against ComfyUI, and that card has no bf16 tensor cores, which slows a bf16 reference. Qwen-Image-Edit and LTX-2.5
hold their weights in 8 bits here, while their references stream the bf16 weights from the CPU. Every model's
parts match its makers' code number for number.

## Quick start

```
cargo build --release
diffuse image "A red fox asleep on a mossy stone wall at dawn" -o fox.png --models <folder>
diffuse edit photo.png "Make it a watercolor painting" -o edited.png --models <folder>
diffuse video "A red vintage convertible on a coastal road at sunset" -o clip.mp4 --models <folder>
diffuse music "An upbeat synth-pop song" --lyrics lyrics.txt -o song.wav --models <folder>
```

`--models` names the folder of the published weight files; a ComfyUI `models` folder works as is. Every
command, its options and the library API are in [`docs/USAGE.md`](docs/USAGE.md).

You need Windows (other systems come later) and a Vulkan 1.3 GPU with cooperative matrices: NVIDIA RTX 20 series
or later. The fastest path has been measured on Blackwell.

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
