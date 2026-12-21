# Research

What the engine's choices rest on: the models it is to run, with their licences and dates, and the papers,
specifications and measurements about running them fast. Gathered from the web on 16 December 2026 unless a
line says "measured here" (then it is in `BENCH.md`). A fact from the web is a pointer, checked again before
anything is built on it; "not verified" marks what no primary source confirmed.

## Metal 4 on 19 December 2026

[Apple's M5 measurements](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)
describe the GPU's matrix accelerators. The
[Metal Performance Primitives guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)
covers tile sizes, synchronization and fused operations. The
[Metal Shading Language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
defines cooperative tensors and row reductions. We used these for the two matrix
products and online softmax in attention. [Measurements](BENCH.md#apple-m5)
compare the native path with MLX on the same M5.

We consulted the [MLX matrix product dispatch](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/matmul.cpp)
([MIT licence](https://github.com/ml-explore/mlx/blob/main/LICENSE)) for tile
selection. Our Rust generator uses 128 × 256 groups for aligned large
products. Adjacent groups visit neighbouring rows to reuse weights.
For 128 rows, four SIMD groups share a 32 × 128 tile of unpacked Q4
weights. Extending that approach to taller matrices repeated the unpacking
and lost time on the M5, so those products still expand the weights once.

[The tested revisions](METAL.md#import-tested-snapshots) include
[Reverie's LTX-2.5 Q4 pack](https://huggingface.co/reverie-studio/ltx-2.5-mlx-q4-distilled)
and [Alibaba PAI's Z-Image distillation adapters](https://huggingface.co/alibaba-pai/Z-Image-Fun-Lora-Distill).
The former reduces resident weight memory. The latter reduce the number of predictions.
Both can change the output.

## Models

The rule: released less than 12 months before being chosen, weights and code licensed for a closed-source
commercial product, or the user has said otherwise for that model. Dates and licences as found; the licence
text is read again before a model ships.

The user's decision of 17 December 2026: every model below that the engine can support is in scope, up to
LTX-2.5, the revenue-capped licences included. Qwen-Image 2.1 is skipped; Qwen-Image-Edit-2511 and 2509 are
supported in its place, although older than a year.

| Model | Released | Licence | Size | Fits the rule |
|---|---|---|---|---|
| FLUX.2 Klein 4B (Black Forest Labs), distilled and base | January 2026 | Apache-2.0 | 4B, 7.2 GB bf16 | yes: the first model |
| MOSS-Image Base / SFT (OpenMOSS) | 11 October 2026 (ComfyUI's files: 16 October) | Apache-2.0 (the model cards; `f972bd4b`, `85975793`) | 5B, 10.2 GB | yes |
| Z-Image base (Tongyi-MAI) | 27 January 2026 | Apache-2.0 | 6B | yes (the Turbo is from November 2025: too old) |
| ACE-Step 1.5 XL (music) | 2 April 2026 | MIT | 4B, 8.3 GB | yes |
| Ming-Image-0.2-Design (inclusionAI) | 25 November 2026 | MIT | Z-Image's shape | yes |
| Krea 2 Raw and Turbo (Krea.ai) | 22 June 2026 | Krea 2 Community: commercial use under US$1M revenue a year only, content filters required | 13B, 26.3 GB | accepted by the user; run from Comfy-Org/Krea-2 at revision 588feaf9 |
| FLUX 3 Image Klein (BFL) | 15 October 2026 | FLUX Kommunity: free under US$5M revenue a year | 5.6B, 11.1 GB | accepted by the user; run from black-forest-labs/flux-3-image-klein-comfy at revision 09192d1a |
| LTX-2.5 (Lightricks, video with sound) | July to August 2026 | LTX-2.x Community: free under US$10M revenue | 22B, 42 GB | accepted by the user |
| Stable Audio 3 Medium | May 2026 | Stability Community | 2.3B | accepted by the user |
| Qwen-Image 2.1, and Turbo | 20 September, 9 October 2026 | Qwen Research: no commercial use without a separate licence | 7B, 14.2 GB | no: skipped |
| Qwen-Image-Edit-2511 | 17 December 2025 (the repository's date) | Apache-2.0 (the model page) | 20B transformer, 41 GB; 7B text encoder | older than the rule allows: the user's choice; run at revision 6f3ccc0b |
| Qwen-Image-Edit-2509 | 22 September 2025 (the repository's date) | Apache-2.0 (the model page) | the same | older than the rule allows: the user's choice; its transformer at revision d3968ef9, the rest 2511's (the same bytes) |

There is no open FLUX 3 [dev]. "Qwen Image Edit" is now part of the Qwen-Image 2.1 checkpoint; the two
edit models above are the separate ones that came before it.

### What they are made of

- **FLUX.2 Klein 4B** (read from the Apache-2.0 reference, github.com/black-forest-labs/flux2, and from the
  weight files): width 3072, 24 heads of 128; 5 blocks of two streams (image, text) then 20 of one; every
  linear without bias. A block: LayerNorm without weights, shift and scale from the timestep (one modulation
  shared by all blocks of a kind), `qkv`, RMS norm of queries and keys, RoPE on 4 axes of 32 (theta 2000),
  attention over text and image together, a gated MLP (`silu(a) * b`, ratio 3), gates on the residuals. The
  single-stream block makes `qkv` and the MLP's input in one linear (3072 to 27648) and joins attention and MLP
  in one (12288 to 3072). Text: Qwen3-4B (36 layers of 2560, 32 heads with 8 for keys and values, RMS norms,
  QK norms, a gated MLP of 9728), the hidden states after layers 9, 18 and 27 side by side (7680), prompts in
  the chat form without thinking, 512 tokens. VAE: 32 channels at 1/8, patches of 2 x 2 (128 numbers a token at
  1/16), a decoder of residual blocks with group norms (512, 512, 256, 128 channels) and one attention, latents
  rescaled by stored statistics. Sampling: Euler steps on a schedule shifted by the image's size; the base
  model 50 steps with guidance 4, the distilled one 4 steps without.
- **MOSS-Image**: one stream, 42 blocks of 3072, 24 heads; RMS norms with shift, scale and gate from one shared
  modulation; RoPE on 4 axes; a clamped gated MLP (8192); text through Qwen3.5-9B, whose layers are three in
  four a linear attention with a convolution; the FLUX.2 VAE; Euler, shift 5, 50 steps, guidance 3.
- **FLUX 3 Image Klein**: 3072, 24 heads, 5 blocks per stream then 28 joint; text through Qwen3-VL-4B (eight
  hidden states side by side, 20480); the FLUX.2 VAE; the distilled model takes 16 steps without guidance and
  a second timestep (a flow map).
- **Qwen-Image 2.1**: one stream, 32 layers of 4096; text causal, image both ways; text through Qwen3-VL 8B; a
  VAE of 64 channels at 1/16 with causal 3D convolutions.
- **Qwen-Image-Edit (2511, 2509)** (read from diffusers 0.39's `QwenImageEditPlusPipeline` and its transformer, and
  transformers 5.15's Qwen2.5-VL): two streams, 60 blocks of 3072, 24 heads of 128, attention over text and image
  together, RoPE on 3 axes (16, 56, 56 of the 128; the image centred, the text after it on the diagonal), an MLP
  of 12288 with tanh-GELU, shift, scale and gate per stream from the timestep. The picture's latents are tokens
  after the noise's, on a frame axis of their own; 2511 modulates them at timestep 0 (`zero_cond_t`), 2509 at the
  step's. Text through Qwen2.5-VL-7B (28 layers of 3584, 28 heads with 4 for keys and values, MRoPE on 3 axes of
  16, 24, 24), the picture read by its vision tower (32 blocks of 1280, windows of 4 x 4 merged patches except
  blocks 7, 15, 23 and 31, then 2 x 2 patches merged to 3584), the last layer's states after a fixed template's
  64 tokens. VAE: Wan 2.1's, 16 channels at 1/8, causal 3D convolutions on one frame, RMS norms, latents
  rescaled by stored statistics. Sampling: true CFG (4) with each token's prediction rescaled to the conditional
  one's length, Euler on a schedule shifted by the size (exponential, `mu` from 0.5 to 0.9) and stretched to end at
  0.02. diffusers 0.39 under transformers 5 does not tell the text encoder which tokens are the picture's, so they
  are placed on one axis; the engine places them on three, as the model was released.
- **LTX-2.5**: 48 blocks of two streams of unequal width (video 4096, sound 2048), each with self-attention, a
  cross-attention to the text and one to the other stream; text through Gemma 4 12B; a video VAE of 128
  channels at 1/32 in space and 1/8 in time; distilled, 8 steps then 4 after an upsampling of the latents.
  (Its checkpoint's configuration is gated and was not read: the widths are the code's defaults.)
- **ACE-Step 1.5 XL**: 32 layers of 2560, attention alternately in windows of 128 and whole; a VAE of 48 kHz
  stereo at 25 latents a second; the turbo takes 8 steps.

What one set of kernels must then cover: a linear layer without bias (most of the time of every model);
attention with RMS-normed queries and keys, RoPE on 1 to 4 axes, and masks (whole, causal, causal by blocks,
windows, keys and values kept from an earlier step); LayerNorm and RMS norm with a shift, scale and gate;
gated MLPs (SiLU, tanh-GELU); for the VAEs, 2D and causal 3D convolutions, group norm, nearest upsampling,
1D convolutions for sound; for the text, a decoder-only LLM (the same pieces, with fewer heads for keys and
values) and, for Qwen3.5, a linear attention.

## Running them fast

### Where the time goes, and what is left to win

- PyTorch's 16-bit matrix product is at the card's limit: 216 to 238 TFLOPS on an RTX 5090 against a nominal
  209.5 (LuisaCompute issue 285); attention kernels at 91 to 97 % of it (gau-nernst.github.io/fa-5090).
  Measured here on an RTX PRO 6000 Blackwell: 262 TFLOPS in bf16. An engine at the model's own precision
  cannot win much on the product itself.
- What is left at equal precision is around the products: fused kernels, launches recorded once, memory
  planned once. Published gains over plain PyTorch: 10 to 40 % from `torch.compile` on FLUX (Pruna; PyTorch's
  own log gives 6.7 s to 4.5 s on an H100), 9 to 16 % from CUDA graphs on a 5090 (arXiv 2602.10940), 1.2 to
  1.32 times from kernel fusion on LTX-2.5 (NVIDIA's Sol engine), 1.5 times from TensorRT at 16 bits
  (NVIDIA's Torch-TensorRT post). So: 1.2 to 1.5 times, exact.
- The large step is the number type. Measured by others on a 5090: about 250 TFLOPS in bf16, 729 to 757 in
  8-bit floats, 1369 in 4-bit floats with block scales (github.com/aidxhxr/5090-blackwell-kernels, not
  verified here). Measured here through Vulkan: 237 in bf16, 438 to 462 in 8-bit floats. End to end, others
  report 1.6 to 1.7 times from 8-bit and 2.5 to 3 times from 4-bit weights (NVIDIA's posts on TensorRT and
  ComfyUI; SVDQuant), with a loss of quality that is small for 8-bit and visible for 4-bit unless the weights
  were made for it. These are approximate modes.
- GeForce cards halve the paths that sum in floats (419 TFLOPS with half sums against 209.5, by NVIDIA's
  architecture paper as cited by ai.rs); whether the RTX PRO does is not verified. Measured here: half sums
  are 4 % faster than float sums, not twice.
- 4-bit floats with block scales are reachable only as machine instructions of the CUDA kind (PTX `mma.sync`
  of kinds `f8f6f4`, `mxf4nvf4`, target `sm_120a`), not through Vulkan. Vulkan's block loads with a decode
  function are the nearest: weights kept in 4 bits and decoded as they load, multiplied in 8 or 16.

### Fewer or cheaper steps (all approximate, none needs training)

- Step caching: TeaCache about 1.4 to 2 times; First-Block Cache 1.55 times on FLUX.1, 1.3 on LTX-2.5;
  MagCache and EasyCache 2.1 to 2.5 times on video at better fidelity than TeaCache; TaylorSeer up to 5 times
  with disputed fidelity and much memory. A 2026 survey puts the near-lossless plateau at 2 to 3 times
  (arXiv 2607.23159). They collapse on Qwen-Image at high ratios (arXiv 2607.01642).
- Guidance: applied only in a middle range of the noise it costs fewer second passes and can improve the image
  (arXiv 2404.07724). Both passes in one batch: 2 times the throughput at 512 px, nothing at 1024 px.
- Solvers: UniPC beats DPM-Solver++ under 10 evaluations; the gap closes above.
- Distilled weights, where published, are the largest gain of all: 4 steps for FLUX.2 Klein, 16 for FLUX 3
  Klein, 8 for Z-Image Turbo and ACE-Step turbo, 8 + 4 for LTX-2.5.
- Attention in 8-bit integers or 4-bit floats (SageAttention 2 and 3): 3 to 5 times the kernel, 1.8 to 3
  times end to end on video, not lossless on every model.
- Once the transformer takes few steps the VAE's decoder dominates: a tiny decoder for previews (TAEF2 for
  the FLUX.2 VAE), the full one for the result.

### Loading

- Reading through a memory map and copying from pageable memory is what made loading slow: ComfyUI's change to
  threads reading into pinned memory took one case from 464 s to 144 s (its pull request 13802). Aggregated
  reads reach the drives' speed without anything special (arXiv 2505.23072: 26 GB/s on four drives). One
  NVMe drive bounds a cold load of 20 to 60 GB at about 3 to 9 s.
- Windows: let memory fall back to system RAM and everything is about 10 times slower (NVIDIA's note on
  "system memory fallback"): the engine must know what fits and say so, never spill.

### The backend, and why Vulkan

- The alternatives for NVIDIA: the CUDA driver interface with kernels as PTX (reaches every instruction of
  the tensor cores, the 4-bit ones included; NVIDIA only; PTX written by hand or by a compiler that is not
  Rust today), wgpu (its cooperative matrices are experimental, 8 x 8 floats by its documentation, no bf16;
  default limits of 256 MB a buffer), Burn's and candle's CUDA paths (compile CUDA at run time, or need the
  toolkit at build time).
- Vulkan with SPIR-V written from Rust reaches the tensor cores through `VK_KHR_cooperative_matrix`, bf16
  through `VK_KHR_shader_bfloat16`, 8-bit floats through `VK_EXT_shader_float8`, and NVIDIA's
  `VK_NV_cooperative_matrix2` adds matrices held by a workgroup, reductions, per-element functions, tensor
  addressing and decoding loads: what fused kernels need. Measured here at 90 % of PyTorch's product in bf16.
  It needs the display driver and nothing else, and the same kernels' plain forms run on AMD and Intel.
- Known hazards: a driver crash in the property query on an RTX 5050 with driver 591.74 (NVIDIA's forum); a
  cooperative matrix too large for its threads loses the device (measured here). NVIDIA's driver of
  4 December 2026 "improves cooperative matrix performance and correctness": not tried yet.

### The name

`diffuse-rs` and `diffuse_rs` are free on crates.io; `diffuse_rs_core` and `diffuse_rs_cli` exist there,
yanked, from a project since renamed `diffusion-rs` (MIT, FLUX.1 on candle, last push April 2025). This
repository publishes no crate, so nothing collides; a public release would want the question settled.

## Inspiration

`diffusers.js` (Hugging Face, 13 to 16 December 2026, Apache-2.0): diffusion models in the browser on WebGPU,
with models written by hand as graphs over a library of 257 kernels, weights streamed straight to the GPU, no
ONNX. Its own figures on an M4 Max against PyTorch's MPS: 1.0 to 1.18 times per step. The same idea with a
desktop's tensor cores and number types is this project.
