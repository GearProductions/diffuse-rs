# diffuse-rs

Diffusion models run from Rust alone: no Python, no PyTorch, no CUDA toolkit, nothing to install beside the
display driver. The engine writes its own GPU kernels (as SPIR-V, from Rust) and runs them on the tensor cores
through Vulkan. The aim is the fastest inference there is for current image, video and music models on a
workstation GPU, as a library and a command the Gear apps can ship.

It is at its very beginning: the kernels' foundation is measured, no model runs end to end yet.

## Status

| Piece | State |
|---|---|
| Kernels written as SPIR-V from Rust (`diffuse-spirv`) | the matrix product, by subgroup and by workgroup |
| Vulkan device, buffers, pipelines, recorded runs (`diffuse-vk`) | first version, with a capability probe |
| Weight files (`diffuse-weights`) | in progress |
| Tokenizers (`diffuse-text`) | in progress (Qwen3) |
| Transformer kernels (norms, attention, gated MLP) | not started |
| VAE kernels (convolutions, group norm) | not started |
| A first model end to end (FLUX.2 Klein 4B) | not started |

## Measured

One product of the size of a transformer layer's (4096 tokens x 3072, times 3072 x 3072 outputs), RTX PRO 6000
Blackwell Max-Q, 16 December 2026. Every result checked against sums made on the CPU in doubles.

| | TFLOPS |
|---|---:|
| PyTorch 2.10 (CUDA 13.0), `linear`, bf16 | 262 |
| diffuse-rs, bf16 with float sums | 237 |
| diffuse-rs, 8-bit floats with float sums | 438 |
| diffuse-rs, 8-bit floats with half sums | 455 to 462 |

At equal precision the product is at 90 % of PyTorch's, which is at the card's limit for 16-bit numbers; the
8-bit products are what PyTorch does not do on this path. `docs/BENCH.md` has every number and how it was taken.

## Build and run

```
cargo build --release
cargo run --release -p diffuse-vk --example probe        # what this machine's GPU offers; computes nothing
cargo run --release -p diffuse-vk --example gemm_bench   # loads the GPU fully for a few seconds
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
