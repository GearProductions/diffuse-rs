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

The download script uses macOS curl and openssl. It fetches public files
at the revisions pinned in [download.sh](../scripts/metal/download.sh)
and verifies each SHA-256 against [weights.txt](../scripts/metal/weights.txt).
Interrupted downloads resume from a `.part` file. Existing complete files
are checked in place. The importers convert names and tensor layouts in Rust.
Setup and generation work without Python, MLX or a Hugging Face login.
After import the models run offline.

Keep each model's licence and terms with its weights. Review [NOTICE](../NOTICE)
and the model cards for [Klein](https://huggingface.co/mflux-community/flux2-klein-4b-mflux-bf16),
[Z-Image](https://huggingface.co/mflux-community/z-image-base-mflux-bf16),
[the optional adapters](https://huggingface.co/alibaba-pai/Z-Image-Fun-Lora-Distill)
and [LTX-2.5](https://huggingface.co/reverie-studio/ltx-2.5-mlx-q4-distilled)
before use. Budget 55 GiB for these downloads and 53 GiB for converted files.
The image imports share Klein's Qwen3 encoder. Run each importer once with
fresh destination filenames.

```sh
export CARGO_TARGET_DIR=target/metal
scripts/metal/download.sh images
cargo run --release -p diffuse-weights --example import_images -- models models/native

# Optional Z-Image adapters
scripts/metal/download.sh adapters

# LTX-2.5
scripts/metal/download.sh ltx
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
and Gemma matrices stay compressed between calls. For eligible 128-row
projections the Metal kernel unpacks each tile in shared memory and
uses it immediately. Other projections share a reusable BF16 buffer.

## Prompt memory

The CLI keeps the text encoder resident during prompt encoding when it
fits. Otherwise it loads groups of layers in turn and reports how many
parts it used. Each prompt then reads the weights again. The planner uses
Metal's recommended working set and accounts for allocations on this
device in the current process. It cannot see memory held by other apps.

To leave more room during prompt encoding, try a lower planning budget
in decimal GB for one command.

```sh
DIFFUSE_MEMORY=3 scripts/metal/diffuse image "a red fox" --size 512x512 -o fox.png
```

The planner reserves 10% and 512 MiB, leaving about 2.16 GB for encoder
buffers in this example. The transformer and decoder still need their
usual memory. Metal shares system memory, so the Vulkan copy queue and
`DIFFUSE_COPIER` do not apply. Use the default `--products bf16` for images.
The `i8` and `f8` image kernels require NVIDIA hardware.

Z-Image sizes the encoder in groups of 128 rows, up to 512 tokens, to
cover the prompt and the empty guidance prompt. Klein uses all 512 rows.

## Verify the device

The hardware tests require a free local Metal GPU. They cover causal and
limited attention, BF16 projections, large Gemma activations, the 188160-wide
connector, scalar lowering and Q4 unpacking. See [BENCH.md](BENCH.md)
for full model measurements and their limitations.

```sh
CARGO_TARGET_DIR=target/metal cargo test --release -p diffuse-vk -p diffuse-models --lib -- --include-ignored --test-threads=1
```

## What the newer models and modes still need

None of this has run on a Mac. Every kernel the models' unit tests plan was put through the two translators
(`crates/diffuse-vk/src/metal`) on another machine, which says what they refuse, not whether what they take is right.

- Attention over a number of tokens that is not a multiple of 32 is refused. Klein with some picture sizes and
  references, FLUX 3 Klein, Ideogram, Krea 2, Qwen-Image-Edit's vision encoder, ACE's diffusion transformer and FLUX.2's autoencoder
  plan some. Either their layouts pad on macOS or `matrix::attention` takes a last tile cut short.
- Kandinsky ImageSR 2.0 Flash's attention over windows (`diffuse_spirv::nearby`) has no Metal form.
- LTX-2.5's sparse attention (`--sparse`, `diffuse_spirv::sparse`) has no Metal form: the translators refuse the blocks' scores
  and the attention itself.
- LTX-2.5's diffusion decoder (`--decoder diffusion`) has a window kernel written for Metal 4 and never compiled there. Run
  `ltx_check diffusion` before the command; suspect first the products over 12 keys and those that take a threadgroup's
  tensor with a device's.
- Metal runs a plan's calls one after another and ignores `Plan::beside`: FLUX 3 Klein is right without it, and slower.
- Steps skipped (`--cache`) bring no kernel, but their loops on the host's side (`walk`) are untested there: run `cache_check`, and
  `walk_check` for MOSS-Image and Krea 2.
- The products and attention in 8 bits (`--products i8|f8`) are for NVIDIA's cards.
- Attention whose heads share keys (`kv_group`), its limits and its parts, which only Krea 2, Ideogram and FLUX.2's autoencoder ask for are translated
  and untested.
- The steps kept exact on Vulkan by `NoContraction` (the division in the packing of 8-bit weights) have no equivalent in
  the translation: macOS packs on the processor, and should go on doing so.
- To try first, each against its reference: LoRAs, samplers and `--image` on Klein and Z-Image, then LTX-2.5's `--image`,
  `--lora`, `--chunk`, `--retake`, `--extend`, `--sound`, `--dev` and `--dfr`, then MOSS-Image, Krea 2 and FLUX 3 Klein, their
  samplers, `--image` and `--mask` (Krea 2's through Qwen-Image's encoder, which has not run on Metal), and `Gpu::stop`.
