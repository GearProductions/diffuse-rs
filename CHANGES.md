# Changes

## Unreleased

### Features

- Kernels: a transformer layer's matrix product on the tensor cores, written as SPIR-V from Rust, in halves,
  bf16 and 8-bit floats, held by subgroup (any GPU with cooperative matrices) or by workgroup (NVIDIA).
- Device: `probe` lists what a machine's GPU offers the engine; `gemm_bench` measures its matrix product and
  checks every result against the CPU.
- Text: the Qwen3 vocabulary, with reference tokenisations to test against.
