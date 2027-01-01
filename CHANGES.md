# Changes

## Unreleased

### Features

- `diffuse worker` runs commands read as lines of JSON on its input, the card opened once. Klein's models and both upscalers
  stay on it between requests: a 1024 x 1024 Klein picture in 1.2 to 1.4 s instead of 12.8 s, the same bytes.
- `diffuse image --also-prompt` compares prompts at the same seeds with one model load on Klein and Klein Base.
- `diffuse models --format json` prints which of each command's models are whole under the models folder, what each misses and
  its sampling's defaults, for a program to read.
- Apple Silicon runs LTX-2.5 with `--sparse` and the optional diffusion decoder from the Q4 pack. The [Metal guide](docs/METAL.md) covers both.
- Metal can run independent calls marked by `Plan::beside` concurrently.
- Download MOSS-Image SFT with `scripts/metal/download.sh moss`. The `walk_check` example accepts its sharded weights.
- LTX-2.5's large stages can attend sparsely (`diffuse video --sparse 1`, `Request::sparse`), off by default: each block of
  64 tokens attends exactly to the blocks whose score stands out and to the others by their means (Sol-Attn,
  arXiv 2607.24027, written from the paper), over an order of tokens that keeps neighbours in space and time together. A
  second-stage step of 121 frames of 1920 x 1088 takes 5.7 s where it took 9.8 s, on an RTX 5090. The clip is another one,
  of the same scene. The kernels (`diffuse_spirv::sparse`) are checked against the processor by `sparse_check`.
- FLUX 3 Image Klein (`diffuse image --model flux3`, 16 steps; `--model flux3-base`, 50 guided steps) and editing with it
  (`diffuse edit a.png b.png "..." --model flux3`, up to ten pictures), from the makers' files for ComfyUI, with
  `--products i8|f8`, `--lora` and streaming. On an RTX 5090 a 1024 x 1024 picture samples in 3.02 s in bf16 and 1.39 s in 8-bit
  integers, against ComfyUI's 2.96 and 1.95 s (8-bit floats). Its weights are under the FLUX Kommunity License: commercial use
  under US$5M of yearly revenue only, with content filters or a review of the pictures (`NOTICE` has all the terms).
- FLUX 3 Image Klein takes the samplers (`--sampler`), a picture to begin from (`--image`, `--strength`) and a mask (`--mask`, with
  `diffuse edit` too), checked against ComfyUI's (`flux3_check samplers`).
- Krea 2 and MOSS-Image take the samplers, `--image`/`--strength` and `--mask`, through their host-side loop (`walk`, which
  takes what is kept of a picture), and Krea 2's pictures are encoded by Qwen-Image's encoder (`krea2_pipeline::encoded`).
  Checked against ComfyUI at `12bf1e3` on an RTX 5090 (`krea2_check samplers` for Turbo and Raw, `moss_check samplers`,
  against `scripts/reference/walk_ref.py`): every sampler and a start kept in part nearer ComfyUI's f32 than its bf16 is, or
  within 1.5 times it, the kept part the picture's own, and the picture's latents against ComfyUI's encoder. The suite's
  `krea2-samplers`, `krea2-raw-samplers` and `moss-samplers` run them once a machine names `WALK_REFS`. A masked part's
  edges show on both models.
- FLUX 3 Klein takes `--cache` (`diffuse image` and `diffuse edit`): at 0.1 its base model samples 1.45 times as fast,
  PSNR 30.1 against the whole sampling; the distilled model's 16 steps skip little below 0.2.
- Calls of a plan that touch nothing of each other's can run at the same time (`Plan::beside`, `Plan::alongside`): 7 % off a pass of
  FLUX 3 Image Klein on an RTX 5090.
- Steps skipped (`--cache [threshold]`, on `diffuse image`, `diffuse edit` and `diffuse video --dev plain`; `StepCache` and
  the requests' `cache` in the library), off by default: a call of the model whose answer is expected to have changed little
  is not made, by EasyCache's rule on the guided velocity. At the default 0.1, 1.3 to 2.7 times as fast by model, for a
  picture near the whole sampling's and not the same; LTX-2.5 skips nothing there. Refused under 12 steps and with
  samplers that draw fresh noise. MOSS-Image and Krea 2 have a host-side loop for it (`walk`, against the card's by
  `walk_check`); the cost by `cache_check`.
- Run Kandinsky ImageSR 2.0 Flash on Metal and download either upscaler with `scripts/metal/download.sh flash` or `4b`.
- Use Klein sizes and references that end in a partial attention tile on Apple Silicon, including 528 × 528.
- The library takes an IC-LoRA's guide as floats and gives LTX-2.5's frames as floats (`ltx_pipeline::Frames`,
  `make_floats`), so an HDR plate goes through without a stop at 8 bits. `hdr::Space` takes RGB floats between
  scene-linear ACEScg, scene-linear Rec.709, ACEScct codes and display values: the model sees the last two.
- The library's LTX-2.5 pipelines say how far they are and can be stopped. They take a `Watch` (`diffuse_models::progress`)
  in place of a function of text: `Progress { stage, done, total, window, took }` at every step, every window and guided
  pass within it, every decoded tile, and around the prompt, the guide and the load; answered with `ControlFlow::Break`,
  the pipeline ends in the error `Cancelled`. For any model, `Gpu::stop` stops the work from another thread, between two
  submissions to the card or two batches of weights. Either way what the pipeline held of the card's memory is freed, and
  the GPU can be used again (`ltx_check progress`).
- LTX-2.5's diffusion decoder (`diffuse video --decoder diffusion`), for plain clips and for `--dfr`, whose keyframes it sees.
  The convolutional decoder stays the default. Underneath, attention inside windows of 11 x 11 x 11 tokens (`window`, in PTX,
  SPIR-V and Metal), a clip held in chunks of frames that a block walks in time, and tiles for
  a card that cannot hold the clip, on noise that depends on a pixel's place in the clip, so that a tiled decode gives the
  whole one's pictures. Against the makers' code by `ltx_check diffusion`; 1.6 to 4.3 times faster than it on an RTX 4090.
- LTX-2.5 by DFR (`diffuse video --dfr 1|2|4`), its makers' slower way for more detail: keyframes made with the clip, the
  detailing LoRA in the second stage, then up to two rounds that each double the frames a second, and with `--stages 3`
  a last pass that doubles the size. Underneath, generated keyframes as tokens (`Tokens::slots`), the temporal upscaler,
  ancestral steps of any strength, and a LoRA that comes and goes between stages; each stage's tokens, places and passes
  against the makers' by `ltx_check dfr`. By default the clip is decoded by the convolutional decoder, which does not look
  at the keyframes; `--decoder diffusion` does.
- LTX-2.5's dev model, guided (`diffuse video --dev plain|fine`): the makers' two-stage pipelines, by Euler steps or by
  second-order ones (`res_2s`), with `--steps`, `--guidance`, `--sound-guidance` and `--negative`; the second stage has the
  distilled LoRA merged into its weights. Classifier-free, perturbed-attention and cross-modality guidance run on one
  set of weights. The guidance is the makers' bit for bit, each pass checked by `ltx_check guided`.
- LTX-2.5's 8-bit weights, and the other models' scaled by groups, are packed on the card rather than on the processor.
- LTX-2.5 goes on from a clip (`diffuse video --extend clip.mp4`), makes a part of one again, its pictures, its sound or
  both (`--retake clip.mp4 --from S --to S`, `--keep picture|sound`), makes a clip for a sound (`--sound voice.wav`), and
  clips of any length in chunks that go on from one another (`--chunk 97`), on the memory of one chunk. `diffuse sound`
  makes a sound without a video. Underneath, the audio autoencoder's encoder (`ltx_listen`), the chunks (`ltx_chunks`),
  and the transformer's audio half alone; against the makers' code by `ltx_check given` and `listen`.
- LTX-2.5 makes a clip from pictures (`diffuse video --image picture.png@FRAME[:STRENGTH]`, any number): its first
  frame, a guide at any frame or time, or a reference before its start (`@-1s`) or past its end, as the makers'
  `ImageConditioningInput`. PNG and JPEG are read (by `diffuse edit` and `diffuse upscale` too). Underneath, each token
  has a noise level of its own (`ltx_tokens`), and an IC-LoRA's guide below strength 1 now evolves with the clip as the
  makers' does, where it was held as given.
- LTX-2.5 takes any number of LoRAs (`--lora file[:strength]`, in place of `--lora-strength`), merged into its weights as
  they load, so they cost a step nothing; with `--guide`, the first is the guide's IC-LoRA. A guide smaller or slower than
  the clip is made as its IC-LoRA asks (`reference_downscale_factor`, `reference_temporal_scale_factor`), as for
  Lightricks' Pixel-Spatial-Upscaler.
- Krea 2 (`diffuse image --model krea2-turbo`, 8 steps; `--model krea2`, the Raw model, 52 guided steps), from the files
  ComfyUI uses, with `--products i8|f8`, `--lora` and streaming. On an RTX 5090 a 1024 x 1024 Turbo picture samples in 3.90 s in
  bf16 and 1.73 s in 8-bit integers, against ComfyUI's 4.40 and 2.61 s (8-bit floats), and in bf16 ends 2.4 times closer to
  f32 than the makers' code. Streaming, it fits a 16 GB card in bf16 and a 12 GB one in 8 bits. Its weights
  are under the Krea 2 Community License: commercial use under US$1M of yearly revenue only, content filters required
  (`NOTICE`).
- Attention keeps its precision where a key's channel is far larger than the rest: the keys are counted from one token's
  (`QkRope::kernel_less_origin`), which a softmax does not see. Krea 2's first block has one, which in bf16 alone moves
  the velocity by a quarter of its size.
- 8-bit scores for attentions whose heads share keys (`Attention::int8` with `kv_group`).
- `diffuse upscale --model flash`: Kandinsky ImageSR 2.0 Flash (MIT), the one-step upscaler with 2B parameters, about twice
  as fast as the 4B model. Its tokens attend to the 31 x 31 about them by a kernel of its own (`diffuse_spirv::nearby`),
  so the transformer runs once over the whole picture. Checked against its makers' pipeline (`flash_check`).
- Pictures as inputs of the image models: up to four references for FLUX.2 Klein and three pictures for Qwen-Image-Edit
  (`--reference`), image to image on every model (`--image`, `--strength`), inpainting (`--mask`, `diffuse edit --mask` too),
  and control pictures for Z-Image (`--control`, `alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1`). Checked against ComfyUI and
  diffusers (`inputs_check`, `qwen_check pictures`); FLUX.2's encoder is new.
- Samplers for every image model (`diffuse image --sampler`, `diffuse edit --sampler`): `euler` (the default, unchanged),
  `euler-ancestral`, `lcm`, `er-sde`, `res-2m` and `res-2s`, checked against ComfyUI's functions (`sampler_check`, against
  `scripts/reference/sampler_ref.py`). Each is a table of weights made before the first step
  (`diffuse_models::sampler`), which any model trained on straight paths can follow.
- MOSS-Image (`diffuse image --model moss`, the instruction-tuned one, or `moss-base`; 5B, Apache-2.0), from ComfyUI's
  files or its makers' folders, in bf16 or 8 bits, any size, with a negative prompt (`--negative`) and its few-step
  LoRAs (`--sigmas` gives the noise levels one was trained at). On an RTX 5090 a 1024 x 1024 picture of 50 guided steps
  takes 27.6 s in bf16 against ComfyUI's 30.4 s, and 4 steps with a LoRA 1.3 s against 1.5 s. In 8 bits it takes 12.7 s,
  behind the 10.6 s of ComfyUI's int8 file; 4 steps take 0.7 s on both. A pass in bf16 is as near the makers' f32 as
  PyTorch's bf16 pass. The library is `diffuse_models::moss_pipeline`. SFT also runs on Apple Silicon.
- Qwen3.5 9B's text tower as a text encoder, whole or in parts on a card that cannot hold it, and Qwen3.5's tokenizer;
  FLUX.2's small decoder.
- LoRAs on every image model (`diffuse image --lora file[:strength]`, `diffuse edit --lora`), any number at once: merged
  into the transformer's weights as they load, so a step costs nothing more and 8-bit products and streaming work
  as before. LoRA, LoKr, LoHa and whole differences, under the makers' names, diffusers' or kohya's; few-step ones
  included (Ideogram 4.6 in 2 steps, Qwen-Image-Edit-2511 in 4 with `--shift 3`). The merged weights are ComfyUI's to
  bf16's rounding (`lora_check`, against `scripts/reference/lora_ref.py`). The library: `diffuse_models::lora`.
- Apple Silicon can load Klein, Z-Image and LTX-2.5 text encoders in parts when they exceed the Metal budget.
  `DIFFUSE_MEMORY` can lower that budget. The command reports the number of parts used.
- Z-Image skips unused rows of prompt padding on Metal. The image command flags NVIDIA-only 8-bit products
  before running the text encoder.
- A model larger than the card streams the blocks it cannot hold from the machine's memory: each copied onto the
  card while the blocks before it compute (the card's copy engines), the fewest needed, spread through the model.
  LTX-2.5 (20 GB of weights) now runs on a 16 GB card, a 49-frame 768 x 512 clip with sound in 90 s on an RTX 5060
  Ti, and Qwen-Image-Edit-2511 no longer stalls there (373 s for 40 steps); planned as for a 12 GB card both fit in
  11.1 GB, at the same speed and 3 % slower. The results are the same bit for bit whatever is streamed.
  `DIFFUSE_COPIER=0` makes the copies between the kernels instead, to compare.
- Z-Image and Ideogram take `--products i8|f8` (NVIDIA's cards from Ampere on; floats from Ada on): their large
  products in 8 bits, half the weights' memory. Both now run on a 12 GB card: on an RTX 3060, Z-Image's 1024 x 1024
  picture (50 guided steps) in 152 s and 8.4 GB, Ideogram's in 41 s and 10.6 GB. On an RTX 5060 Ti, Z-Image's in
  66 s against 136 s in bf16 (7.1 GB against 12.5). A pass is 5.6 (Z-Image) and 5.4 (Ideogram) times bf16's distance
  from the reference; Z-Image's MLP's second layer, whose inputs have outlying channels, is held in 8-bit floats (bf16
  on Ampere), which halves that distance.
- A text encoder the card cannot hold runs in parts, each part's layers loaded, run and freed in turn: Ideogram's
  (13.9 GB) in 2 parts on a 12 GB card, the same states and pictures bit for bit, about 5 s a prompt. The parts are
  cut by what the driver says is still free, so a card shared with other programs splits too (on a 16 GB card with
  6.4 GB taken by another process: 2 parts, where the encoder whole failed to allocate).
  `DIFFUSE_MEMORY=<GB>` makes the engine plan for a card of that size, to try a smaller card's way on a larger one.
- `DIFFUSE_REFUSED=<folder>` keeps a kernel the driver refuses there (its SPIR-V), for a validator or a driver's bug
  report; the error names the file.
- FLUX.2 Klein's `--products i8` also computes its attentions' scores in 8-bit integers (queries and keys in bytes,
  a scale for each token's head): 9 to 13 % faster on every GeForce card measured (RTX 3060 2.43 s, 3080 Ti 1.00 s,
  3090 1.02 s, 4060 Ti 1.40 s, 4070 1.12 s, 5060 Ti 1.27 s, 5070 0.93 s for a 1024 x 1024 picture), 1.8 to 2.1
  times as fast as ComfyUI's fastest on the same card; the pass's error grows by 0.5 to 2 %.
- FLUX.2 Klein in 8-bit integers (`diffuse image --products i8`, NVIDIA's cards from Ampere on): GeForce cards
  multiply them four times as fast as bf16, so a 1024 x 1024 picture samples about twice as fast (RTX 3060 2.83 s,
  3080 Ti 1.16 s, 4060 Ti 1.57 s, 4070 1.34 s), 1.5 to 1.8 times as fast as ComfyUI's fastest on the same card, in
  5.4 GB; nearer the reference than 8-bit floats, and the same pictures bit for bit on every card.
- `cuda_gemm` measures 16-bit sums (`--half`), 8-bit floats (`--f8`) and 8-bit integers (`--i8`); `comfy_bench.py`
  passes ComfyUI's own options (`COMFY_BENCH_ARGS`, for `--fast`).
- Run Klein, Z-Image and LTX-2.5 with sound in Rust on Apple Silicon through Metal 4 (see `docs/METAL.md`).
- Download and verify the tested model files on macOS with `scripts/metal/download.sh`.
- Speed up Metal projections, attention and LTX video loading on the M5.
- Import BF16 image packs and prepacked affine Q4 LTX-2.5 weights with the Rust weight tools.
- Generate approximate Z-Image previews with `--distill 2|4` and the matching Alibaba PAI adapter.
- Choose shorter approximate LTX-2.5 schedules with `--stage1-steps` and `--stage2-steps`.
- Linux: checked on five more NVIDIA cards (RTX 3090, A100, RTX 4090, H100, RTX 5090). Without a display, the engine
  reaches NVIDIA's Vulkan driver through its EGL library, and it never runs on a CPU device unless `DIFFUSE_GPU`
  names one (it said nothing and failed on llvmpipe).
- FLUX.2's autoencoder is read in Black Forest Labs' tensor names too (ComfyUI's download, Comfy-Org's), not only
  in `diffusers`' ones.
- `diffuse image`, `upscale` and `edit` write each picture beside its path and rename it when whole: a failed run
  no longer leaves empty files, or empties an older picture of the same name; `music` and `video` no longer empty
  theirs either.
- README: short, with the speed against ComfyUI, the models and a quick start; every command's options moved to
  `docs/USAGE.md`, the detailed measurements are in `docs/BENCH.md`.
- A regression suite (`scripts/regress.py`): 32 checks on an NVIDIA Blackwell card and a Turing one, every model
  against its reference in f32, its speed and the command's pictures, against the numbers recorded there.
- `diffuse-cuda`: the engine's products in PTX through the display driver's CUDA interface, no toolkit; on an RTX PRO
  6000 Blackwell they run at 1.01 to 1.03 times cuBLAS on FLUX.2 Klein's products.
- The PTX products run inside the engine's own Vulkan work (`VK_NV_cuda_kernel_launch`) wherever the driver takes
  them: FLUX.2 Klein samples 4 steps in 0.60 s on an RTX PRO 6000 Blackwell, against 0.69 before and ComfyUI's 0.66,
  with the same pictures bit for bit (`DIFFUSE_PTX=0` keeps to the Vulkan kernels).
- `diffuse image --products f8`: FLUX.2 Klein's large products in 8-bit floats with a scale a row and a token, on
  NVIDIA's cards from Ada on: 4 steps in 0.41 s on an RTX PRO 6000 Blackwell (bf16 0.60, ComfyUI's fp8 mode 0.49),
  half the weights' memory; approximate, closer to bf16's pictures than ComfyUI's fp8 mode is to its own.
- The PTX products take a start, a bias, 8-bit weights' scales, GELU and SiLU too: most of every model's products run
  as PTX on NVIDIA's cards from Ampere on.
- Benchmarks: FLUX.2 Klein against ComfyUI on Blackwell (even; the products are the gap), 8-bit float products with
  a scale a row (`pack_fp8`, `gemm_bench --f8`: 1.7 times bf16), and what was tried on the Vulkan products.

- Design: backends behind one description of the operations (NVIDIA through Vulkan and CUDA first, then AMD and
  Intel through standard Vulkan, Apple through Metal), in `docs/ARCHITECTURE.md`.

- Benchmarks: `scripts/reference/comfy_bench.py` times a ComfyUI workflow (a checkout of its own, localhost, no custom
  nodes), cold and warm, and `comfy_profile.py` one pass by kind of kernel; `klein_pass --kinds` does the same for
  the engine. FLUX.2 Klein against ComfyUI 0.45.3: the engine samples 24 % faster on a Quadro RTX 6000.

- Licence: diffuse-rs is under the Apache License 2.0 (`LICENSE`); `NOTICE` names every model's licence and what
  the repository carries from others (the Qwen3 tokenizer's files).
- README: one table of every model's speed beside what it was measured against, with the cards' caveats; ComfyUI
  is not measured yet, so nothing is claimed against it.

- Command: `diffuse edit <picture> "<instruction>" -o <edited.png> [--model 2511|2509]` edits a picture with
  Qwen-Image-Edit 2511 or 2509 (Apache-2.0), as `QwenImageEditPlusPipeline` does: the picture encoded by the Wan
  autoencoder, the prompt read with it by Qwen2.5-VL-7B and its vision tower (the picture's places on three axes, as
  the model was released), true CFG with each token's prediction rescaled, the transformer's products in 8 bits.
  40 steps at 1024 x 1024 in 352 s and 14.7 GB on a Quadro RTX 6000; 4 steps at 512 x 512 in 76 s against diffusers'
  1041 s, as far from it as two roundings of the engine's own sampling are from each other.

- Command: `diffuse hdr <clip> -o <master.mp4>` makes an SDR video's HDR with Lightricks' SDR-to-HDR IC-LoRA for
  LTX-2.5, as their pipeline does without its seam keyframes: the source in ACEScct as the reference, one stage of
  the distilled steps with the video alone and the LoRA's scene embedding (no text encoder), the decoder's last
  numbers in floats; out come a BT.2020 HLG master (10-bit HEVC by ffmpeg) and ACEScg (or ACEScct, linear sRGB)
  EXR frames. Any size (padded to multiples of 32 and 8k + 1 frames by their rules, cropped back); long clips in
  fused windows (`--tile-frames`), which hold their exposure over 241 frames. 768 x 512 x 49 in 72 s against
  their pipeline's 274 s, as far from theirs as another seed.

- Models: LTX-2.5's transformer runs a video alone (no audio stream, no crossings), as the HDR pipeline does; the
  video decoder can end in floats, 58.6 dB from the makers' float32 decode against their bf16's 55.1.

- Command: `diffuse video --lora <file> --guide <clip> [--stages 1]` makes a clip from another with an IC-LoRA
  of LTX-2.5 (Refine-Details, Restore, Colorization...): the guide encoded by the video autoencoder's encoder, its
  tokens after the clip's in every pass at a timestep of their own, the LoRA merged into the weights just before each
  product. The makers' recipes: two stages (the guide on the first, on both when tiled across) or one at the size,
  tiled or not. A pass of 768 x 512 x 49 with its guide is 2.1 % (rms) from the makers' prediction, against 80 %
  without the LoRA and the guide; Refine-Details at that size in 130 s against their pipeline's 347 s, both as
  close to the guide (25.0 and 24.7 dB). `--lora` alone adds any LoRA.

- Models: LTX-2.5's video encoder (`ltx_video::VideoEncoder`), causal in time, and its tiled encode: 0.80 % (rms)
  from the makers' float32 encode, their own bf16 0.82 %; 49 frames of 768 x 512 in 0.83 s.

- Command: `diffuse video --tile WxH [--tile-overlap XxY] [--tile-frames N] [--frame-overlap F]` samples a clip in
  tiles across and in time, as LTX-2's tiled pipeline does: each step the transformer runs a tile at a time over
  one latent, the tiles' denoised latents blended with the makers' ramps, one noise field for all; a tile's place
  in time starts at zero. The decoder works in tiles too (at most 768 x 768 pixels, 121 frames). 1536 x 1024, 121
  frames in 288 s and 21.9 GB on a Quadro RTX 6000; 768 x 512, 241 frames in 171 s. On the makers' own tiling of
  49 frames (8 tiles), 120 s against their tiled pipeline's 429 s.

- Command: `diffuse video` makes a clip and its sound with LTX-2.5 distilled from a prompt: Gemma 4 reads it, the
  transformer (8 bits in memory, 20 GB) samples video and sound together at half the size in 8 steps, the latent
  upsampler doubles the video's, 3 more steps at the size, then both autoencoders and the vocoder with its
  bandwidth extension decode. Written as AVI (uncompressed) or, through ffmpeg, as MP4, MOV, MKV or WebM. 49
  frames of 768 x 512 in 98 s on a Quadro RTX 6000 (most of it loading) against the makers' pipeline's 203 s;
  each part checked against their code, the sampler's arithmetic bit for bit.

- Command: `diffuse image --model ideogram` makes a picture with Ideogram 4.6 dev (its published folder,
  `Ideogram-4.6-dev`): the text tower of Qwen3-VL-8B reads the prompt, the transformer samples in 12 steps without
  guidance on its makers' schedule, FLUX.2's decoder decodes. A 1024 x 1024 picture in 28 s and 18.2 GB of the card
  on a Quadro RTX 6000 against its makers' code's 264 s and 23.1 GB; each part checked against their code, the
  final latents nearer the sampling in f32 than theirs (0.084 against 0.143). The prompt is read as written: their
  magic prompt is not run.
- Models: Ideogram 4.6 dev's transformer (`ideogram`): 34 blocks over the prompt's tokens and the picture's
  together, heads of 256 turned on three interleaved axes, the prompt's part made once a prompt; its timestep's
  layers on the CPU; its logit-normal schedule. The Qwen3 text encoder at a second size (`qwen3::Size`: Qwen3-VL-8B's
  text tower, the 13 states Ideogram reads).
- Command: `diffuse music "a caption" -o song.wav [--lyrics ...] [--seconds 60]` makes a song with ACE Music V1
  Flash ("ACE Music", https://acemusic.ai): its language model plans the song and writes its music tokens, the DiT
  renders them window by window, the decoder makes 48 kHz stereo, mastered to -16 LUFS in 24 bits as its makers'
  pipeline does. A 40 s song in 21 to 26 s and 3.0 GB of the card on a Quadro RTX 6000 against their pipeline's
  68 to 74 s and 9.6 GB; checked against their DiT, decoder and master (the master the same to the bit).
- Models: ACE Music V1 Flash's looped language model (`ace_lm`, Qwen3.5 2B, 24 layers visited 32 times): its
  layers' weights at 4 bits as its makers' runtime packs them by default (a token 5.5 ms against their runtime's
  4.4 alone and 10.5 in their pipeline), or as published (`--lm-bits 16`: 8.4 ms against 9.1, Transformers 71.8).
- Kernels: a product of one row by a 4-bit weight (`Gemv::int4`), a 4-bit weight unpacked to bf16 for a prompt's
  products (`Unpack4`), a norm folded into a bf16 product; a plan's step recorded once and run again with its
  input and output in the same submission (`Gpu::repeat_plan`).
- Models: ACE Music V1 Flash's DiT and its two text encoders ("ACE Music", https://acemusic.ai; `ace_dit`): the
  Qwen3.5 towers' Gated DeltaNet layers (a recurrence over the tokens, either way), their gated attention and the
  learnt refiner rows, the request's texts and tokens and the makers' seeded noise as their code makes them. A pass
  in 58 ms on a Quadro RTX 6000 against their 476, a window of 32 passes in 1.9 s against 15.7, as close to f32.
- Kernels: the Gated DeltaNet's convolution and gates (`delta::DeltaPrep`) and recurrence (`delta::DeltaScan`); a
  gated RMS norm, a sigmoid gate, attention to learnt rows (`rows::Refine`); RoPE over the first part of a head
  only (`QkRope::turned`); a wide head split in parts with keys shared by several heads.
- Models: ACE Music V1 Flash's audio decoder ("ACE Music", https://acemusic.ai; `ace_decoder`): a song's latents to
  48 kHz stereo, chunk by chunk as the makers' player decodes them, the card's next chunk computed while the CPU
  makes the last one's samples. 128 frames (5.1 s) in 104 ms on a Quadro RTX 6000 against the makers' network's
  108 compiled and 186 as it runs, twice as close to f32 as their f16; a 40 s song in 1.36 s.
- Kernels: a convolution's window is any rectangle of the 3 x 3 (`gemm::Window`): a transposed convolution runs
  as its phases. The Snake activation, a transposed convolution's phases put in place, a 7 x 7 convolution's taps
  gathered. Results written as f16 are rounded to the nearest (the Quadro RTX 6000's conversion cuts toward zero).
- Command: `diffuse upscale picture.png -o larger.png [--scale 4] [--creativity 4]` makes a picture 1, 2 or 4
  times larger with Kandinsky ImageSR 2.0 (its published folder): 512 x 512 to 2048 x 2048 in 11.1 s on a
  Quadro RTX 6000 against its makers' pipeline's 79 s (45 s in f32), as close to the f32 picture as theirs, in
  10 GB of the card's memory against 15 to 19.
- Models: Kandinsky ImageSR 2.0's transformer (`kandinsky_sr::KandinskySr`), its one-step correction and its
  tiles blended as the reference blends them; a 1024 x 1024 tile in 1.2 s against 8.7.
- Speed: a bounded attention takes scores up to 78 (they were 70) by shifting its weights (`Attention::shift`):
  Kandinsky ImageSR's transformer 750 to 696 ms a tile. Results are read back through memory the CPU caches: a
  1024 x 1024 picture's 135 ms sooner.
- Speed: a 3 x 3 convolution walks its window as one rolled loop on cards that keep uneven walks rolled (the
  Quadro RTX 6000): 74 to 81 TFLOPS over 128 to 512 channels, from 21 to 47. FLUX.2's and FLUX.1's decoders at
  1024 x 1024 462 to 269 ms, FLUX.1's encoder 268 to 165.
- Models: FLUX.1's encoder (`flux2_vae::Encoder`): 1024 x 1024 in 267 ms against diffusers' 753.
- Kernels: GELU in the products (`Gemm::gelu`), an image halved (`Halved`), a gated sum with a bias after it
  (`GateAdd`).
- Command: `diffuse image --model z-image` makes Z-Image's pictures from a prompt (its published folder beside
  ComfyUI's Qwen3-4B): 28 s for a 512 x 512 picture of 50 guided steps on a Quadro RTX 6000, loading included,
  against diffusers' 192 s; 1024 x 1024 in 114 s.
- Models: FLUX.1's decoder (16 channels, the latents' fixed scale and shift; `Decoder::flux1`), from f32 or bf16
  files: 106 ms at 512 x 512 against diffusers' 392. Qwen3-4B gives Z-Image's prompt states (layer 35, the
  prompt's own tokens; `TextEncoder::z_image`): 67 ms against 566.
- Models: Z-Image's transformer (`zimage::ZImage`, Tongyi-MAI/Z-Image, Apache-2.0) and its guided sampling,
  checked against diffusers' own: on a Quadro RTX 6000 a guided pass at 512 x 512 takes 455 ms against
  PyTorch's 3503, and 4 guided steps 1.77 s against 14.49. `zimage_pass` runs it from the published shards.
- Kernels: on a card whose driver unrolls a product's walk badly when it is not whole eights of blocks (measured
  when the device is opened), that walk stays rolled: a product 3840 numbers deep runs three times faster on a
  Quadro RTX 6000 (24 to 69 TFLOPS); other cards' kernels are as they were.
- Weights: a model split over several files (shards) loads as one (`load::weights_from`).
- Kernels: norms with a learnt scale times the timestep's (`RmsScale`), a norm gated by `tanh` and added to the
  stream (`NormGateAdd`), rows copied (`Copy`); Qwen3's states after any layers (`Qwen3::states`); the
  Z-Image prompt's template (`Tokenizer::encode_z_image`).
- Models: FLUX 3 Image Klein's transformer (`flux3::Klein3`, the base model and the one distilled to jump),
  laid out on FLUX.2's kernels; `klein3_pass` runs a pass and compares it with the published model's code
  under PyTorch, on weights made at random in the published layout until the licensed ones are at hand: on a
  Quadro RTX 6000, 726 ms a 1024 x 1024 pass against PyTorch's 849 in halves and 6449 in bf16.
- Models: FLUX 3 Klein's sampling (the distilled model's jumps, the base model's guided steps) on the card,
  checked against the published sampling loop: `klein3_pass` takes a file written by `klein3_pass.py sample`.
- Kernels: attention walks its keys in whole eights of blocks (`Attention::walk`): a picture whose tokens are
  not a multiple of 512 no longer runs an attention that keeps its largest score two to four times slower
  (measured on a Quadro RTX 6000: 27.8 ms to 7.5 ms at 4112 tokens).
- Plans: a weight buffer made of tensors side by side (`Plan::weights_beside`); rows read and never written
  start as zeros (`Plan::zeros_from`).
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

- Models: `diffuse-models`, with FLUX.2's single-stream block as the model has it (the timestep's gate
  included); `klein_block` runs a block of the model's own weights and compares it with PyTorch's result and
  with the same block in doubles. `block_bench` moved there.
- Models: FLUX.2 Klein 4B's whole transformer (`flux2::Klein`), laid out as a plan the device loads and runs in
  one submission; `klein_pass` runs a pass on the model's weights and compares it with the published model's
  code under PyTorch: 163 ms against 220, 283 MB written against 670.

- Models: FLUX.2 Klein's text encoder (`qwen3::Qwen3`: the 27 layers of Qwen3-4B whose states Klein reads);
  `qwen3_states` makes a prompt's ids, runs the encoder on the model's weights and compares the states with
  `transformers` under PyTorch: 19 ms against 87, 5.2 GB of weights against 7.7.
- Kernels: a norm by the root mean square with learnt weights, RoPE pairing a head's halves, attention with
  keys shared by a group of heads, a causal mask and a number of keys read when run, a product ending with a
  plain sum.
- Sampling: FLUX.2 Klein's guided sampling from a prompt to the final latents (`Klein::schedule`, a plan of
  two passes and the guided step on the card, run once a step with nothing read back in between);
  `klein_sample` runs it and compares it with the published sampling loop under PyTorch: 50 steps in 17 to
  19 s against 23.
- Kernels: convolutions on the matrix units (`gemm`'s `Conv`: an image held with a border of zeros, a 3 x 3
  window read as nine shifts of the product, no patches gathered), and what a decoder needs between them
  (`image`: group norm in three kernels, doubling, unpacking latents, adding an attention's result).
- Models: FLUX.2's decoder (`flux2_vae::Decoder`), latents to a picture as one plan in three image buffers;
  `image_check` checks its kernels against the CPU and `klein_decode` the whole against the published
  autoencoder under PyTorch.
- Models: `klein`, the text encoder, the sampling and the decoder run one after the other, each model freed
  before the next is loaded; `klein_image` writes a picture from a prompt.
- Command: `diffuse image "a prompt" -o picture.png --models <folder>` (`diffuse-cli`), the model's files found
  by name in the folder; `diffuse models` says which are there, `diffuse gpu` names the card.
- Models: FLUX.2 Klein 4B as distilled by its makers to sample in 4 steps without guidance
  (`flux-2-klein-4b.safetensors`): a sampling's plan with one pass and a plain step (`klein::sample` without a
  guidance). `diffuse image` runs it when its file is there (`--model klein`, or `klein-base` for the base
  model), and `--models` takes several folders.
- Models: the text encoder, the transformer and the decoder are each put on the card once and run as often as
  wanted (`klein::TextEncoder`, `Transformer`, `Decoder`, freed when dropped); `diffuse image --count 4` writes
  four seeds' pictures for one load of each.
- Models: a picture's sides are any multiples of 16 (1280 x 720, 832 x 1216): the transformer's and the
  decoder's plans no longer want their tokens in whole blocks of 128.
- Device: the card's memory is measured, not summed from the plan: `Gpu::held` (the engine's buffers, now and
  at the most) and `Gpu::on_card` (the driver's count for the process). `klein_sample` and `klein_image` print
  both, and `card_memory` follows them through a load, a rest and a sampling. The driver holds 6.0 GB more
  than the engine asks for once work is sustained: the figures in the README say so.
- Sampling: each step's time is kept (`Sampled::steps`), and `klein_sample` and `card_memory` name the steps
  that took half as long again as the others; `probe` says which queue the work goes to. With
  `DIFFUSE_SUBMIT=1` every dispatch is timed alone and `card_memory` names the ones that stalled.
- A second card runs the engine as it is: a Quadro RTX 6000 (2018's generation) makes FLUX.2 Klein's picture
  in 2.2 s of sampling, against PyTorch's 2.7 s in halves and 21 s in bf16 (`docs/BENCH.md`).
  `scripts/remote.sh` drives a test machine whose shell is PowerShell too (`DIFFUSE_REMOTE_BASH`).

### Performance

- Loading: a model's kernels are compiled a thread each and kept on disk for the next run, and its weights read
  by several threads straight into memory the card copies from: FLUX.2 Klein's transformer is ready in 2.3 s
  (it took 25 s; PyTorch takes 10 to 15 s for the weights alone).

- A layer whose weights do not fit the GPU's cache is computed in panels of them: FLUX.2 Klein's first layer in
  3.4 ms instead of 4.7, a whole block in 6.6 to 6.7 ms against PyTorch's 8.4 (`Gemm::cached`).

- The MLP's gated activation is computed inside the first layer's product and the block's sum inside the
  second's: a block writes 243 MB instead of 432 at 4608 tokens (PyTorch: 594), in 6.5 to 6.6 ms.

### Fixes

- `diffuse --help` and `-h` show the commands. `--version` now works, and piping a model listing to a short reader exits cleanly.
- Z-Image edits read the encoder in earlier Mac imports. New imports use the standard tensor names.
- Metal counts live engine buffers separately from driver allocations so cancelled jobs report released memory correctly.
- LTX sound reports prepacked Q4 weights and rejects a conflicting `--group` just as video does.
- Kernels: a product of more than 65 535 blocks of rows (an LTX-2.5 decoder of 768 x 768 pixels and 121 frames)
  folds the extra blocks into the dispatch's third axis. The driver used to run such a call partly, without an
  error, and every frame from the tenth on came out as noise. A plan with a call larger than the device dispatches
  is now refused.


- A product adding its sums to a stream in place could add them two to five times to the last block of the
  stream's columns: its panels of blocks did not divide the blocks across, and the last panel's spare workgroups
  were moved back onto its last block. Harmless while they ran at the same moment (every product small enough to
  be on the card at once), wrong and different from run to run when not (LTX-2.5's second stage). Panels now
  divide the blocks across (`Gemm::cached`); no workgroup is spare, which also saves their work (Ideogram 4.6
  dev's step: 1639 to 1600 ms). `gemm_race` checks it.
- A submission's kernels read what the submissions before it wrote only by chance: each now starts with a
  barrier after them and ends with one for the CPU, as Vulkan asks (a fence lets the CPU go on; it does not make
  the card's later reads see the writes).
- A prompt's states were 7 to 8 % off on a card whose driver cuts a float to bf16 instead of giving the nearest
  (a Quadro RTX 6000 on driver 581.42), and every picture with them: the engine measures how the driver rounds
  when it opens a device (`Caps::bf16_nearest`, printed by `probe`) and the kernels round by themselves where
  it does not. `rows_check` checks that what a step and a product write is the nearest bf16.
- `gemm_bench`'s sweep of workgroup tiles stays inside a tighter bound (128 sums and 256 bytes of staged
  operands a thread): a tile past it lost the device on the first layer's product.
