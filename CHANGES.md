# Changes

## Unreleased

### Features

- Kernels: a transformer layer's matrix product on the tensor cores, written as SPIR-V from Rust, in halves,
  bf16 and 8-bit floats, held by subgroup (any GPU with cooperative matrices) or by workgroup (NVIDIA).
- Device: `probe` lists what a machine's GPU offers the engine; `gemm_bench` measures its matrix product and
  checks every result against the CPU.
- Kernels: attention in one kernel (scores, softmax and the product with the values on the matrix units, nothing
  of size queries x keys written to memory); `attn_bench` measures it and checks it against the CPU.
- Text: the Qwen3 tokenizer (prompts to ids and back, FLUX.2 Klein's wrapper with padding), id for id with the
  reference.
