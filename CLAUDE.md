# diffuse-rs: notes for agents

diffuse-rs runs diffusion models (image first, then video and music) from Rust alone, on the GPU's tensor cores
through Vulkan, with kernels it writes itself as SPIR-V. Read `docs/ARCHITECTURE.md` before changing the engine,
`docs/BENCH.md` before claiming a speed, `docs/RESEARCH.md` before choosing a model or a method.

## Rules

- **Never push**, and never open, merge or comment on a pull request, unless the user approved that specific
  push. Work is committed locally; the user reviews and pushes.
- **No attribution lines** in commits or pull requests (`Co-Authored-By`, "Generated with").
- **Commit messages:** one line in plain English saying what changed for the user, the way `git log --oneline`
  reads today.
- **`CHANGES.md`:** one line per change a user, a script or an agent would notice, under `## Unreleased`.
- **Pure Rust.** No Python, no C or C++ to compile, no CUDA toolkit, no runtime to install. What the display
  driver ships (Vulkan; NVIDIA's CUDA driver interface; Metal on a Mac) is the only thing called. A new
  dependency is a pure-Rust crate, and few of them.
- **Every GPU, NVIDIA fastest.** Backends sit behind one description of the operations (`docs/ARCHITECTURE.md`,
  "Backends"): another vendor's backend never slows NVIDIA's path, and NVIDIA's may use what only NVIDIA has.
- **Measured, not quoted.** A speed goes into `docs/BENCH.md` with its date, machine, driver, sizes and the
  command that took it, next to the reference it is compared with, taken on the same machine the same day.
  Nothing else compiles or runs on the GPU while timing. A card runs faster for a moment after resting: a time
  is settled (after 1.5 s of the same work) or says it is fresh, and both sides of a comparison are the same kind. A kernel is only fast if its results are right: every
  benchmark checks its output against a reference computed another way.
- **Exact or approximate, said plainly.** A mode that changes the image (8-bit weights, step caching, fewer
  steps) is named as such wherever it is offered and wherever its speed is shown. The default is exact: the
  model's own number types, results comparable to the reference implementation's up to rounding.
- **The GPU of a developer's PC is off limits.** It drives the display and has crashed under load. Nothing that
  opens a GPU device runs there: no benchmark, no `cargo test` of a crate that opens a device, no example but
  CPU ones. GPU work runs on the test machine through `scripts/remote.sh` (`DIFFUSE_REMOTE=user@host`), in its
  own folder, never in a CI runner's. Check that machine's GPU is free first; it is shared.
- **Kernels the driver may reject.** A cooperative matrix too large for its threads does not fail cleanly: it
  runs 10 to 30 times slower, or loses the device. Sizes stay inside the bounds measured in `docs/BENCH.md`;
  a new shape is tried once, alone, before it enters a sweep.
- **Models and weights:** released less than 12 months before they are chosen, and licensed (weights and code)
  for a closed-source commercial product, or the user has said otherwise for that model. The exact version and
  its date are recorded in `docs/RESEARCH.md`. Weights never enter the repository.
- **Reference code is read, not copied.** An implementation is written from the model's published description
  and its permissively licensed reference; nothing is taken from GPL code.
- **No network names** in code or documents: no addresses, share names or e-mails.
- Comments say what and why, in plain English, tersely. Clippy is clean (`-D warnings`); `cargo fmt` with the
  repository's `rustfmt.toml`.

## Layout

- `crates/diffuse-spirv`: the kernels, built instruction by instruction (`Kb`), no shading language.
- `crates/diffuse-vk`: the device (what the card's matrix units multiply), buffers, pipelines, runs.
- `crates/diffuse-weights`: safetensors files, read without a copy or at the disk's speed.
- `crates/diffuse-models`: the models, each laid out as kernels and the buffers they read and write
  (`flux2`: FLUX.2's single-stream block and Klein 4B's whole transformer as a `Plan`; `qwen3`: its text
  encoder; `flux2_vae`: its decoder; `load`: a plan's weights from a file; `klein`: the three run one after the
  other, a prompt to a picture); `block_bench`, `klein_block`, `klein_pass`, `qwen3_states`, `klein_sample` (a
  whole guided sampling), `image_check` (the decoder's kernels) and `klein_decode` time and check them, and
  `klein_image` writes a picture.
- `crates/diffuse-cli`: `diffuse`, the command (`diffuse image "a prompt" -o picture.png --models <folder>`).
- `scripts/reference/`: the PyTorch scripts that make what the engine is compared with (a reference block's
  timings, a real block's result). Not part of the engine: nothing in it runs when the engine does.
- `crates/diffuse-text`: prompts to token ids.
- `assets/tokenizers/`: vocabularies, byte for byte as published (never converted, never edited).

The build folder is outside the checkout (`.cargo/config.toml`); `CARGO_TARGET_DIR` moves it.

## Tests

- `cargo test --workspace`: unit tests, CPU only. A test that needs a GPU returns early when no device opens,
  and is not run on a developer's PC.
- `cargo run --release -p diffuse-vk --example probe` then `--example gemm_bench` on the test machine.
