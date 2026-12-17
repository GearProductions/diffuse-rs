# Changes

## Unreleased

### Features

- Kernels: a transformer layer's matrix product on the tensor cores, written as SPIR-V from Rust, in halves,
  bf16 and 8-bit floats, held by subgroup (any GPU with cooperative matrices) or by workgroup (NVIDIA).
- Device: `probe` lists what a machine's GPU offers the engine; `gemm_bench` measures its matrix product and
  checks every result against the CPU.
- Kernels: attention in one kernel (scores, softmax and the product with the values on the matrix units, nothing
  of size queries x keys written to memory); `attn_bench` measures it and checks it against the CPU.
- Kernels: what a transformer block needs between its products (the norm with the timestep's shift and scale,
  queries and keys normed and turned, the gated activation, the sum with the input); `block_bench` runs a whole
  block of FLUX.2 Klein in one submission, times it and checks it against the CPU.
- Weights: safetensors files read from Rust (`diffuse-weights`): the header checked, a tensor borrowed from a
  memory map, or many read by several threads at the disk's speed; `weights <file> [--read]` lists a file and
  times its reading.
- Text: the Qwen3 tokenizer (prompts to ids and back, FLUX.2 Klein's wrapper with padding), id for id with the
  reference.

### Fixes

- `gemm_bench`'s sweep of workgroup tiles stays inside a tighter bound (128 sums and 256 bytes of staged
  operands a thread): a tile past it lost the device on the first layer's product.
