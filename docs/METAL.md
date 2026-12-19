# Apple Silicon with Metal 4

On arm64 macOS, the Rust CLI and library run their plans directly through Metal.
The tested paths are FLUX.2 Klein 4B distilled, Z-Image base and LTX-2.5
distilled with stereo sound. The test machine was a 32 GB M5 on macOS 26.3.
This backend needs Metal 4 tensor operations. Other Apple chips, smaller
memory sizes, larger jobs and other models have not been verified.

## Build and find weights

Use a native arm64 shell, Rust 1.99 or newer and the command line tools.
From the checkout run

```sh
scripts/metal/setup.sh
scripts/metal/diffuse models
```

The launcher runs `target/metal/release/diffuse` and looks under
`models/native` and `models/adapters`. Override the folders with
`DIFFUSE_MODELS` or `--models`, separated by a colon. Use the original
image weights listed in [USAGE.md](USAGE.md) or import the packs below.
For LTX on this machine use the Q4 pack. The official BF16 transformer
alone exceeds the recommended working set. Use a separate model folder
when both are present because the CLI prefers the official files.

### Import tested snapshots

The Rust importers convert names and tensor layouts once. No Python
environment, MLX library, network or Hugging Face login is used during
inference. For downloads the examples use the optional Hugging Face CLI.
Keep each model's licence and terms with its weights. Review [NOTICE](../NOTICE)
and the model cards before use. Budget about 63 GiB for these downloads
and 53 GiB for the converted files. The image imports share Klein's Qwen3
encoder. Run each importer once with fresh destination filenames.

```sh
export CARGO_TARGET_DIR=target/metal
hf download mflux-community/flux2-klein-4b-mflux-bf16 --revision 45572819c402470e3b675e075015512a324055c3 --local-dir models/klein
hf download mflux-community/z-image-base-mflux-bf16 --revision 9176635a16e4ef773b7722a609a9540679ae1934 --local-dir models/z-image
cargo run --release -p diffuse-weights --example import_images -- models models/native

# Optional Z-Image adapters
hf download alibaba-pai/Z-Image-Fun-Lora-Distill --revision f9a4db417ab7d8c1c5ffa9c0f03bdd72ae4a070c --include '*-[24]-Steps-2603-ComfyUI.safetensors' --local-dir models/adapters

# LTX-2.5
hf download reverie-studio/ltx-2.5-mlx-q4-distilled --revision b5f30d7f061f3ba1ff6e6d1695a31ff778127aa9 --local-dir models/ltx
cargo run --release -p diffuse-weights --example import_ltx -- models/ltx models/native/ltx
scripts/metal/diffuse models
```

## Generate

```sh
mkdir -p out
prompt="A red fox asleep on a mossy stone wall at dawn, mist in the valley behind, 85 mm photograph"
scripts/metal/diffuse image "$prompt" --count 2 -o out/klein.png
scripts/metal/diffuse image "$prompt" --size 512x512 --steps 2 --count 2 -o out/preview.png
scripts/metal/diffuse image "$prompt" --model z-image --size 512x512 --distill 2 --count 2 -o out/z2.png
scripts/metal/diffuse image "$prompt" --model z-image --size 512x512 --distill 4 --count 2 -o out/z4.png
scripts/metal/diffuse image "$prompt" --model z-image --size 512x512 -o out/z.png
motion="A red fox runs through fresh snow in a pine forest at dusk. The camera tracks the fox from the side. Soft crunching footsteps and the whisper of wind."
scripts/metal/diffuse video "$motion" --size 768x512 --frames 49 --seed 10 -o out/snow.mp4
```

Klein defaults to 1024 × 1024 and four steps. Two steps are an approximate
preview. Images start at seed 1. A batch reuses the loaded model and
prompt and numbers the output files from 1. Z-Image defaults to 50 steps
and guidance 5. The optional rank-128 adapters merge into BF16 weights at
load time and run without guidance at shift 3. They change the picture.

LTX defaults to 8 steps at half resolution and 3 at full resolution.
Add `--stage1-steps 5 --stage2-steps 1` for an approximate preview.
Reducing steps changes both motion and sound. Use multiples of 64 for
the sides and 8k + 1 frames. MP4 needs FFmpeg on PATH. Use AVI for
Rust-only output. Prepacked affine Q4 is approximate and incompatible
with `--group` or transformer LoRAs. The pack stores eight 4-bit values
per word, with a BF16 scale and bias per 64 values. The large transformer
and Gemma matrices stay compressed between calls. One reusable allocation
holds the BF16 matrix for the next projection.

## Verify the device

The hardware tests require a free local Metal GPU. They cover causal and
limited attention, BF16 projections, large Gemma activations, the 188160-wide
connector, scalar lowering and Q4 unpacking. See [BENCH.md](BENCH.md)
for full model measurements and their limitations.

```sh
CARGO_TARGET_DIR=target/metal cargo test --release -p diffuse-vk -p diffuse-models --lib -- --include-ignored --test-threads=1
```
