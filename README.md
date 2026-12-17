# diffuse-rs

Diffusion models run from Rust alone: no Python, no PyTorch, no CUDA toolkit, nothing to install beside the
display driver. The engine writes its own GPU kernels (as SPIR-V, from Rust) and runs them on the tensor cores
through Vulkan. The aim is the fastest inference there is for current image, video and music models on a
workstation GPU, as a library and a command the Gear apps can ship.

It is at its beginning: the transformer of a first model (FLUX.2 Klein 4B) runs whole on the model's weights,
faster than PyTorch and in less memory, and so do its text encoder and its whole sampling, from a prompt to the
final latents; its VAE is still to write, so no image yet.

## Status

| Piece | State |
|---|---|
| Kernels written as SPIR-V from Rust (`diffuse-spirv`) | the matrix product, by subgroup and by workgroup; attention in one kernel |
| Vulkan device, buffers, pipelines, recorded runs (`diffuse-vk`) | first version, with a capability probe |
| Weight files (`diffuse-weights`) | safetensors read through a map or by several threads |
| Tokenizers (`diffuse-text`) | Qwen3, id for id with the reference |
| The kernels between the products (norm with shift and scale, QK norm and RoPE, gated activation, sum) | written; a whole block runs and matches the CPU |
| Models as plans (`diffuse-models`): buffers, kernels kept once, runs in order | FLUX.2 Klein 4B's transformer: one pass matches the published model's code under PyTorch |
| Text encoder (Qwen3-4B, the 27 layers Klein reads) | a prompt's states match `transformers` under PyTorch |
| Sampler (schedule, guidance, the step on the card) | FLUX.2 Klein's 50 guided steps from a prompt, checked against the published sampling loop |
| VAE kernels (convolutions, group norm) | not started |
| A first model end to end (FLUX.2 Klein 4B) | prompt to final latents; the VAE is missing |

## Measured

RTX PRO 6000 Blackwell Max-Q, 16 and 17 December 2026. Every result checked against sums made on the CPU in
doubles, or against the reference implementation.

One pass of FLUX.2 Klein 4B's transformer (the model's weights, 512 text and 4096 image tokens: a step of a
1024 x 1024 image), against the published model's code under PyTorch, the card settled at its power limit:

| | ms | error against the pass in f32 | memory the pass writes | memory held in all |
|---|---:|---:|---:|---:|
| PyTorch 2.10, bf16 | 219.6 | 0.0148 | 670 MB at its peak | 8680 MB reserved |
| diffuse-rs, bf16 | 163.3 | 0.0149 | 283 MB | 7666 MB |

Its text encoder (Qwen3-4B on a prompt padded to 512 tokens), against `transformers` under PyTorch:

| | ms | error against the same in f32 | weights on the card |
|---|---:|---:|---:|
| PyTorch 2.10, bf16 (all 36 layers, as the pipeline runs it) | 87 to 91 | 0.316 | 7726 MB |
| diffuse-rs, bf16 (the 27 layers the states need) | 19.4 | 0.225 | 5197 MB |

A whole sampling of a 1024 x 1024 image (50 steps at guidance 4, two passes a step), from the same noise:

| | the 50 steps | final latents against the sampling in f32 | on the card while sampling |
|---|---:|---:|---:|
| PyTorch 2.10, bf16 | 22.9 to 23.1 s | 0.378 | 16.5 GB (it keeps both models) |
| diffuse-rs, bf16 | 17.4 to 19.0 s | 0.333 | 8.0 GB |

The model is ready 2.3 s after the command starts (7.4 GB of weights on the card in 2 s, kernels compiled in
0.01 s once the driver has seen them); PyTorch takes 10 to 15 s for the weights alone.

The pieces it is made of:

One product of the size of a transformer layer's (4096 tokens x 3072, times 3072 x 3072 outputs):

| | TFLOPS |
|---|---:|
| PyTorch 2.10 (CUDA 13.0), `linear`, bf16 | 262 |
| diffuse-rs, bf16 with float sums | 237 |
| diffuse-rs, 8-bit floats with float sums | 438 |
| diffuse-rs, 8-bit floats with half sums | 455 to 462 |

One attention of the size of FLUX.2 Klein's at 1024 x 1024 (24 heads, 4608 tokens of 128), bf16:

| | ms |
|---|---:|
| PyTorch 2.10, `scaled_dot_product_attention` | 2.18 |
| diffuse-rs, any scores | 1.28 to 1.48 |
| diffuse-rs, scores the model bounds (normed queries and keys) | 1.11 |

One whole block of FLUX.2 Klein (its single-stream block, random weights, 4608 tokens, bf16), the card settled:

| | ms | memory the block writes | memory held in all |
|---|---:|---:|---:|
| PyTorch 2.10 | 8.40 | 594 MB at its peak | 1136 MB reserved |
| diffuse-rs | 6.50 to 6.55 | 243 MB | 506 MB |

A whole block takes 78 % of PyTorch's time today and writes 41 % of the memory. Attention, fused into one
kernel that never leaves the matrix units, takes half of PyTorch's time; the MLP's activation is computed inside
the first layer's product and the block's sum inside the second's, so their inputs are never written. The 16-bit
product itself is still behind PyTorch's once the card has settled (3.5 ms against 2.8 for the block's first
layer, 1.7 against 1.35 for the second) and is the next thing to win. The 8-bit products are what PyTorch does
not do on this path. `docs/BENCH.md` has every number and how it was taken.

## A picture from a prompt

```
diffuse image "A red fox asleep on a mossy stone wall at dawn" -o fox.png --models <folder>
diffuse models --models <folder>     # which of the model's files are in the folder
diffuse gpu                          # the card the engine would run on
```

One binary, `diffuse`, built by `cargo build --release`: no Python, no PyTorch, no CUDA toolkit, the GPU's
driver only. `--models` (or the `DIFFUSE_MODELS` variable) names a folder, or several, that hold FLUX.2 Klein 4B's three
files under their published names, in them or in folders inside them; a ComfyUI `models` folder is laid out
right. Two models are known: `klein`, distilled by its makers to sample in 4 steps without guidance
(`flux-2-klein-4b.safetensors`), and `klein-base`, 50 guided steps (`flux-2-klein-base-4b.safetensors`); the
first whose files are there is run, or the one `--model` names. `--size 1024x768`, `--steps`, `--guidance`
(the base model's), `--seed` and `--count` (several seeds' pictures for one load of the models) are the
options. The same steps are a library (`diffuse_models::klein`: `TextEncoder`, `Transformer`, `Decoder`, each
loaded once, run as often as wanted and freed when dropped).

## Build and run

```
cargo build --release
cargo run --release -p diffuse-vk --example probe        # what this machine's GPU offers; computes nothing
cargo run --release -p diffuse-vk --example gemm_bench   # loads the GPU fully for a few seconds
cargo run --release -p diffuse-vk --example attn_bench   # the same
cargo run --release -p diffuse-models --example block_bench   # the same: a whole transformer block
cargo run --release -p diffuse-models --example klein_block -- <weights> <reference>   # a real block of FLUX.2 Klein
cargo run --release -p diffuse-models --example klein_pass -- <weights> <reference>    # its whole transformer
cargo run --release -p diffuse-models --example qwen3_states -- <weights> <reference>  # its text encoder
cargo run --release -p diffuse-models --example klein_sample -- <qwen weights> <klein weights> <reference>  # a whole sampling
cargo run --release -p diffuse-models --example image_check   # the decoder's kernels against the CPU
cargo run --release -p diffuse-models --example klein_decode -- <vae weights> <reference>   # the decoder
```

Windows first. Vulkan 1.3; the fast path needs a GPU whose driver offers cooperative matrices (NVIDIA RTX 20
series and later; the fastest path NVIDIA's `VK_NV_cooperative_matrix2`).

`scripts/remote.sh` builds and runs on a GPU test machine: a workstation whose only GPU drives its display is
no place for benchmarks.

## Reading on

- `docs/ARCHITECTURE.md`: how the engine is built and why.
- `docs/BENCH.md`: what was measured, when, on what.
- `docs/RESEARCH.md`: the models, their licences and dates, and the papers and specifications behind the choices.
- `CLAUDE.md`: notes for agents working here.
