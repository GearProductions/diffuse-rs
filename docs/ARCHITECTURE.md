# Architecture

How diffuse-rs is built and why. What exists is said as fact; what does not exist yet is under "Next" in each
part, so that a reader never takes a plan for the engine.

## The idea

A diffusion model at inference is a short, fixed program: a few dozen blocks of the same few operations, run
a few dozen times on tensors whose sizes are known before the first step. A general framework pays for
generality at every operation (a dispatch, an allocation, a kernel written for any shape). An engine that
knows the whole program ahead can write each kernel for its exact sizes, fuse what a framework runs as five
operations, plan every buffer once, and record the whole step as one list of GPU commands.

Almost all of the time is matrix products on the tensor cores, and PyTorch's are already at the hardware's
limit for 16-bit numbers (`RESEARCH.md`). So the engine's speed comes from three places, in this order:

1. products as fast as the card allows, in every number type it multiplies (measured: `BENCH.md`);
2. everything between the products fused into them or into few passes over memory, nothing allocated or
   decided while a step runs;
3. modes that change the result, offered by name: 8-bit products, cached steps, distilled weights.

## Pure Rust, through the display driver

The GPU is driven through Vulkan (`ash`), loaded from the driver at run time. Kernels are SPIR-V modules built
in Rust (`rspirv`), with no shading language and no compiler outside the binary. That is the only way from
Rust today to the tensor cores with bf16 and 8-bit floats: no shading-language front end written in Rust emits
those instructions. It also means a kernel is generated for one layer of one model at one size, with its sizes
as constants.

Three ways a product is held, by what the driver offers:

- **by workgroup** (`VK_NV_cooperative_matrix2`, NVIDIA): a tile of chosen sides (128 x 128 here) held by 128
  threads; the driver cuts it into the units' own tiles and stages the loads through shared memory. The fast
  path: 237 TFLOPS in bf16.
- **by subgroup** (`VK_KHR_cooperative_matrix`: NVIDIA, AMD, Intel): tiles of 16 x 16 held by 32 threads, the
  kernel does the blocking. 89 TFLOPS in bf16 on the same card.
- **plain**: no matrix units. Not written yet.

The device (`diffuse-vk`) reads what the card multiplies (`Caps`) and a kernel says what it needs (`Needs`), so
a kernel is refused by name before the driver sees it. Sizes a driver accepts but cannot hold are a hazard
(`BENCH.md`): the bounds are measured and kept in one place.

The CUDA driver interface was the alternative (`RESEARCH.md`). It reaches the 4-bit products Vulkan does not,
on NVIDIA only, with kernels in PTX. It is planned as a second backend behind the same kernels' descriptions
(below, "Backends").

## Backends

The engine is to run on every GPU a workstation or a laptop has, each at the speed its hardware allows: NVIDIA
first and fastest, then AMD, Intel and Apple, without the others costing NVIDIA anything.

What exists: a model builds a `Plan` (its buffers, then its calls in order) without a device; each call's kernel
is a description (`Gemm`, `Attention`, `RmsNorm` and 54 others, in `diffuse-spirv`) that is turned into SPIR-V
as the plan is built; `diffuse-vk` loads the plan and runs it. The SPIR-V, and the tilings a model picks for it,
are Vulkan's on NVIDIA: the descriptions are the only part every backend would share.

### Next

- **Operations as data.** A plan holds each call's description, not its SPIR-V. A backend lowers every kernel of
  a plan once, when the plan loads, to its own code; the run loop is the same list of dispatches it is now, so
  nothing is paid per step. The descriptions say the mathematics (sizes, number types, what is fused into a
  product's start and end); the backend chooses how (tiles, staging, workgroups).
- **Choices of the card in the backend.** Tilings, the packing of weights (8 bits widened to bf16, fp8, NVFP4,
  int8) and the precision tiers a card has. A model asks for "8-bit weights, groups of 128"; each backend packs
  and multiplies them its fastest way, and an approximate tier stays named wherever it is offered.
- **One device interface** (`load`, `fill`, `read`, `run`, `free`, what the card offers) that every backend
  implements; the models use it and nothing below it. The engine opens the best backend the machine has.
- **A backend may cover part of the operations.** On NVIDIA, CUDA can take the products and the attention (96 %
  of a FLUX.2 Klein pass) while Vulkan runs the rest on the same buffers (exported memory and semaphores), so the
  fast path grows a kernel at a time and keeps a kernel only where it measures faster.
- **The same checks on every backend.** Each kernel's CPU reference test and each model's check against its
  makers' code run per backend, and a speed says which backend made it.

The backends, in order:

| Backend | Cards | What it adds |
|---|---|---|
| Vulkan, NVIDIA's extensions (`VK_NV_cooperative_matrix2`) | NVIDIA, Turing on | what runs today |
| CUDA through the display driver (`nvcuda`, kernels in PTX built in Rust, no toolkit) | NVIDIA | products staged by the kernel as cuBLAS stages them; fp8 on Ada and Blackwell, NVFP4 on Blackwell, int8 on Turing and Ampere |
| Vulkan, the standard extension (`VK_KHR_cooperative_matrix`) | AMD RDNA 3 and 4, Intel Arc | the kernels blocking their own tiles; subgroups of 32 or 64 |
| Metal 4 | Apple Silicon | Rust-generated Metal shaders with Metal Performance Primitives |

On arm64 macOS, `diffuse-vk` uses Metal and the same plan loader as Vulkan.
Matrix kernels carry their product or attention description on that target.
Other kernels lower the engine's scalar SPIR-V subset to Metal Shading Language.
Unsupported instructions fail during pipeline creation. Metal compiles the shaders
through the system driver. Allocation locks cover writes, readback and completion
of each command buffer on shared memory. The Rust device bindings use objc2.

The product kernel walks the inner dimension and applies bias, activation and
residuals on the accumulator. The very wide Gemma projection stages 64-column
slices in threadgroup memory. Attention keeps a running maximum and sum per
query, multiplying each tile of probabilities by the corresponding values.
Global attention uses 16 queries by 32 keys per SIMD group. The last
query tensor and its stores stop at the actual row count. The plan pads
the keys and values, and the score mask excludes the extra rows.
LTX sparse attention uses the same running softmax. Metal scores the
block means, then follows the shared selector's list of 64-token blocks.
It visits each remaining block once through its mean, adding the logarithm
of its valid token count to that score. The diffusion decoder uses 16-key
tiles even when neighbouring queries together see only 12 columns.
Kandinsky Flash uses a 16 by 64 tile. Each SIMD group walks the 8 × 8
cells touched by two rows of queries, masks keys outside each query's
window and sums the bounded weights with the model's softmax shift.
Short affine Q4 products unpack a 32 × 128 tile into threadgroup memory.
Four SIMD groups reuse that tile across 128 rows. Taller products unpack
the weight matrix once and share a BF16 scratch buffer across projections.
The loader maps the original call boundaries to the packed plan so that a
selected pass includes each product's unpack when it needs one.
Metal uses a concurrent compute encoder for batches containing independent
calls marked by `Plan::beside`, with buffer barriers between dependent groups.
The driver compiles independent shaders concurrently. LTX prepares the
upsampler during coarse sampling and the sound decoder during video decoding.
[Metal setup](METAL.md) lists the tested paths and hardware limitations.

The first step changes no number: the descriptions become the plan's data and `diffuse-vk` lowers them, and every
model's plan must give the same SPIR-V, word for word, before and after (a test of plans, on the CPU).

## Number types

- **Exact mode** (the default): weights as the files hold them (bf16), activations in bf16, sums in floats,
  the pieces the reference computes in floats (norms, RoPE, the softmax's sums, the VAE) computed in floats.
  Results comparable to the reference's up to rounding.
- **8-bit mode** (approximate): both operands of a product in 8-bit floats. The weights are converted once at
  load with a scale per output; the activations as they are written by the kernel before. Measured at 1.7
  times the bf16 product; its effect on images is not measured yet, and it is not offered until it is.

## The crates

| Crate | What it is |
|---|---|
| `diffuse-spirv` | The kernels. `Kb` builds one compute kernel (buffers, counted loops, cooperative matrices, helper functions); `gemm` is the product (and the convolution), `attention` the attention, `rows` what lies between them (norms, RoPE, the gated activation, sums), `image` what a convolutional decoder needs between its convolutions. No GPU needed to build or test a kernel's module. |
| `diffuse-cuda` | NVIDIA's cards through the driver's CUDA interface (`nvcuda`, loaded at run time): products written as PTX from Rust, compiled by the driver. A product's `Kernel` carries its PTX form (`Gemm::ptx`), which `diffuse-vk` runs inside its own command buffers where the driver offers `VK_NV_cuda_kernel_launch`, on the buffers' addresses; elsewhere the SPIR-V runs. |
| `diffuse-vk` | The device: capabilities, buffers in the card's memory, pipelines from kernels, runs of recorded steps. |
| `diffuse-weights` | safetensors files: every tensor's place known from the header, bytes through a memory map or read by several threads at the disk's speed. |
| `diffuse-text` | Tokenizers (Qwen3's byte-level BPE first) and the prompt forms the models expect. |
| `diffuse-models` | A model as its kernels in order and the buffers each binds. `flux2::SingleBlock` is FLUX.2's single-stream block: six kernels, four buffers written. `klein` runs a whole model: text encoder, sampling, decoder. |
| `diffuse-cli` | `diffuse`, the command: a picture from a prompt, the models' files found by name in a folder. |

## Images and convolutions

A decoder's convolutions run on the matrix units as products, like a transformer's layers. What makes that
possible is how an image is laid out (`diffuse-spirv/src/image.rs`): pixels row after row, each pixel its
channels, inside a border of zeros one pixel wide. A pixel is then a row of a product, and the nine pixels of a
3 x 3 window are nine rows at fixed distances from it, whatever the pixel: the kernel walks its inner numbers
nine times, each time reading the image a fixed number of pixels further and the weights a window's pixel
further, with no test at the edges and nothing gathered into patches first. The weights are reordered once at
load, the window's pixel first (`flux2_vae::window_first`). The product computes the border's pixels too and
writes them as zeros (a test in the function that ends the product, where the bias and the block's sum are
added as well), so the next convolution finds its zeros. Every kernel that writes an image writes its border:
no buffer is trusted to hold zeros.

Between the convolutions: a group norm is three kernels (sums by workgroup, which the border's zeros do not
disturb; a scale and a shift for each channel, the norm's weights folded in; the norm with its `swish`); an
image is doubled by a kernel that repeats pixels; the attention in the decoder's middle is the transformer's
attention kernel over the picture's pixels without their border, its one head of 512 numbers computed in four
parts so that every matrix keeps the sides the card was measured with. A whole decoder lives in three image
buffers, each as large as its largest use.

### Next

- A model is a plan (`diffuse-spirv/src/plan.rs`): its buffers by name (weights, inputs, what is written on the
  way, the result), its kernels kept once, and the runs in order, each binding buffers from a byte of its
  choosing, so that a kernel works on some rows of a buffer. `Gpu::load` puts a plan on the card and
  `Gpu::run_plan` runs it as one submission. FLUX.2 Klein's transformer is 203 runs of 22 kernels over ten
  buffers of the tokens' size. Its kernels are compiled a thread each, and what the driver made of them is kept
  on disk by card and driver (`Gpu::keep_kernels`): 2.5 s the first time at a size, 0.01 s after. Weights are
  read by several threads straight into memory the card copies from (`Gpu::fill_many`): 7.4 GB in 2 s. Still
  to do there: one allocation for a plan instead of one a buffer; kernels that take their sizes when run, so
  that a new image size compiles nothing.
- The product, settled, is still 20 % behind PyTorch's (`BENCH.md`), at 225 to 235 TFLOPS against 275. A layer
  whose weights do not fit the cache is computed in panels of them (`Gemm::cached`); a layer whose rows are long
  (the block's second, 12288 numbers a row) is not helped by panels, and its inner size split in passes is to
  be tried.
- Memory: a block writes four buffers (the normed input, the queries, keys and values, the second layer's
  input, the result). In a whole model they are the same four for every block, and the normed input can be the
  result's buffer of the block before.
- Kernels still to write for the first model: a last block of queries that is not whole (tokens are taken 128
  at a time today); for the VAE, convolutions as products over gathered patches, group norm, upsampling.
- `diffuse-models`: FLUX.2 Klein 4B's transformer (`flux2::Klein`) and its text encoder (`qwen3::Qwen3`) are
  laid out and checked against the reference implementations; `load::weights` fills a plan from a model's
  file. Its VAE follows, checked the same way on the same input.
- A sampling is a plan run once a step. `Klein { batch: 2, sampling: Some(steps) }` lays out a guided step:
  the two passes together (row-wise kernels over both passes' rows, attentions a pass at a time, each bound to
  its pass's rows by offset), then `rows::Guided`, which moves the latents (kept in f32 on the card) along the
  guided prediction and writes the next input. What changes from step to step (the timestep's vector, the step
  in time) is a row a step in two buffers filled before the first step; `Gpu::run_plan_shifted` binds a step's
  rows. Nothing crosses to the CPU between steps. Still to do: the steps of a sampling as one submission, or a
  few; other samplers' updates.
- `diffuse-cli`: `diffuse` the command; then the library's public face, and a Gear add-on helper around it.
- Loading: what does not fit the card said before anything is loaded; a file read for the first time read past
  the system's cache when the disk is faster that way.

## Attention

`softmax(scale x Q Kt) V` is one kernel (`diffuse-spirv/src/attention.rs`). A workgroup of 256 threads takes 128
queries of one head and walks the keys 64 at a time. The scores (a product), the weights (`exp`, per element),
their sums by query (a reduction) and the weights times the values (a second product) stay in cooperative
matrices from the first load to the last store: nothing of size queries x keys reaches memory, and no thread
loops over numbers. It is the scheme of "flash" attention, written with the matrix units' own operations.

- **Any scores:** a running largest score by query, and what was summed before it grew scaled down, so one pass
  over the keys is enough.
- **Bounded scores:** when the model norms its queries and keys, the scores cannot pass `scale x |q| x |k|`,
  known when the weights load. Under 70 the largest score is not needed (every `exp` and sum fits a float) and
  the kernel is two products and an `exp`: the speed of the bare product. Exact, like the other.
- One number a query (a sum, a largest score) is a matrix whose rows repeat it, 32 columns wide: the extension
  has no vectors, and its per-element functions take matrices of one type.

What a thread can hold bounds the block (`BENCH.md`): 64 of the result's sums and 32 scores a thread.

## Checking

A kernel is checked three times: its module assembles (a unit test, no GPU); its results match a CPU
computation in doubles (the benchmarks do this on every run); and a model's results match the reference
implementation's on the same input (each model's check example: its distance from the reference run in f32,
against PyTorch's own bf16 run's). Speed is taken on the test machines only, with the reference taken beside it.

**The regression suite** (`scripts/regress.py`, its checks in `tests/regress/suite.json`) runs every model's check
on a test machine and compares what it says with what was recorded there (`tests/regress/baseline-<machine>.json`):

| What | Fails when |
|---|---|
| a check's verdict | it says WRONG, or exits with an error, or the driver logged an error during it |
| each distance from the f32 reference | it grows by more than 2 % |
| each time the check names (a pass, a step, a product, a decoding) | it is slower by more than 6 % (8 % for whole pictures) |
| each picture the command line writes | it is not the recorded one, bit for bit |

Before a change merges: `python scripts/regress.py <machine> --build` on each test machine (an NVIDIA Blackwell card,
where the PTX products run, and a Turing one, where the SPIR-V does). A change that moves the numbers on purpose
records them again (`--record`) in the same pull request and says why; faster or nearer than recorded is reported,
and recorded once it holds. How to reach the machines, and where their models and reference files are, is each
developer's own `tests/regress/machines.json` (the form in `machines.example.json`); the reference files are
written by `scripts/reference/`.
