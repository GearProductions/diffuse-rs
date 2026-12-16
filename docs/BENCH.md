# Benchmarks

Speed is measured, not quoted. One section per date; keep the history. Each number says its machine, driver,
sizes and command, and sits beside its reference taken on the same machine the same day.

## 16 December 2026 (the matrix product on the tensor cores)

RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB), driver 595.79, Windows, the GPU otherwise idle.
One product of the size of a transformer layer's: `A` 4096 x 3072 (tokens x width) times `W` 3072 x 3072
(outputs x width, as the weight files hold it), 77.3 GFLOP. `cargo run --release -p diffuse-vk --example
gemm_bench -- --reps 200 --workgroup --only <kind> --tile <threads,rows,cols,depth>`: 200 products in one
submission, timed by the machine's clock around the submission; 400 results of each run compared with sums
made on the CPU in doubles (the four corners and 396 places at random).

The reference: PyTorch 2.10.0+cu130 (CUDA 13.0), an installation already on the machine, the same sizes, best
of 5 runs of 200 products.

| | ms a product | TFLOPS |
|---|---:|---:|
| PyTorch `linear`, half | 0.299 | 258.6 |
| PyTorch `linear`, bf16 | 0.295 | 262.1 |
| PyTorch `a @ w.t()`, half; bf16 | 0.328; 0.322 | 235.9; 239.8 |
| PyTorch `linear`, float; float with TF32 | 1.778; 0.647 | 43.5; 119.4 |

diffuse-rs, the best tiling of each kind (two runs each):

| Numbers (A x W, sums) | Tiling | ms a product | TFLOPS | Error (rms; worst) of results of rms 18 (10 for 8-bit) |
|---|---|---:|---:|---|
| bf16 x bf16, float | workgroup of 128, tile 128 x 128, 64 deep | 0.326 | 237.5; 236.1 | 0.0001; 0.0002 |
| half x half, float | the same | 0.335 | 230.6; 230.4 | 0.0001; 0.0002 |
| half x half, half | workgroup of 128, tile 128 x 128, 32 deep | 0.320 | 241.2; 238.8 | 0.038; 0.28 |
| 8-bit x 8-bit, half | workgroup of 128, tile 128 x 128, 64 deep | 0.170 | 454.9; 461.9 | 0.016; 0.07 |
| 8-bit x 8-bit, float | workgroup of 128, tile 128 x 128, 128 deep | 0.177 | 437.7; 437.9 | 0; 0 |

- At equal precision (bf16, sums in floats) the product is at 90 % of PyTorch's `linear`. PyTorch's is at
  the card's limit for 16-bit numbers; what is left is in how the driver stages the loads.
- 8-bit floats (4 bits of exponent, 3 of mantissa: the "fp8" of scaled 8-bit weight files) multiply 1.7 times
  as fast as PyTorch's bf16. Both operands must be 8-bit: the driver lists no product of halves by 8-bit
  numbers, so the activations are converted too. That changes the result and is an approximate mode.
- Sums kept in halves lose precision over a long row (an error of 0.2 % of the results' size here) for 4 %
  more speed in halves: not worth having. With 8-bit operands the half sums are 5 % faster.

What a kernel may hold, found by a sweep of 49 tilings a kind (`--workgroup`, 20 products each):

- By subgroup (32 threads, tiles of 16 x 16, what every GPU with cooperative matrices offers), the best is
  4 x 4 tiles with float sums (89 TFLOPS in bf16 and in halves; 136 in 8-bit) or 4 x 8 with half sums (135 in
  halves, 142 in 8-bit). One tile a subgroup: 35 (44 in 8-bit). With more tiles than the registers hold (32 of
  float sums, 64 of half sums in halves) the product falls to 6 to 8 TFLOPS, 37 in one case.
- By workgroup (NVIDIA's second extension: the driver cuts a tile of chosen sides into the units' own and
  stages the loads through shared memory), 128 threads and a tile of 128 x 128 is the best in every kind; 256
  threads on the same tile 7 % slower, 64 threads on 64 x 128 (in halves) 10 % slower.
- A tile fits when a thread's share of the sums is at most 256 numbers and the staged operands
  (`(rows + cols) x depth` numbers) at most 40 KB. Past either bound the kernels ran 10 to 30 times slower
  (9 TFLOPS), and the largest tried (64 threads, 256 x 256, 128 deep) lost the device. `gemm_bench` leaves
  those out.

What the driver lists on this card (`--example probe`): products of 16 x 16 tiles of halves (sums in halves or
floats), bf16 (floats), 8-bit floats of both layouts (halves or floats, 32 deep), 8-bit integers (32-bit sums,
32 deep); by workgroup of 32 to 256 threads with sides up to 1024; reductions, conversions between uses,
per-element functions, tensor addressing and block loads, all offered. One binding covers 4 GB at most.
