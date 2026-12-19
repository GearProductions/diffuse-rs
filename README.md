# diffuse-rs

Diffusion models run from Rust alone: no Python, no PyTorch, no CUDA toolkit, nothing to install beside the
display driver. The engine writes its own GPU kernels (as SPIR-V, from Rust) and runs them on the tensor cores
through Vulkan. The aim is the fastest inference there is for current image, video and music models on a
workstation GPU, in less of the card's memory, as a library and a command.

It runs pictures from a prompt (FLUX.2 Klein 4B, Z-Image, Ideogram 4.6 dev), picture edits (Qwen-Image-Edit 2511
and 2509), upscaling (Kandinsky ImageSR 2.0), video with sound, IC-LoRAs and SDR to HDR (LTX-2.5) and songs (ACE
Music V1 Flash). Each model's parts are checked number for number against its makers' PyTorch code. It is young:
the open problems are said below and in `docs/BENCH.md`.

## Speed

Every time here was taken on the same machine, the same day, as the time it is set beside, and every result was
checked against the reference's; `docs/BENCH.md` has how. The reference to beat is **ComfyUI**, usually the fastest
way these models run under PyTorch (its own model code, the weights in the type it picks for the card). It has been
measured on FLUX.2 Klein so far: on a Quadro RTX 6000 the engine samples 24 % faster than ComfyUI in 45 % of the
memory; on an RTX PRO 6000 Blackwell 8 % faster, with pictures bit for bit the same as from its Vulkan kernels
alone. There the engine's products are its own, in PTX, run by the driver inside the engine's Vulkan work
(`VK_NV_cuda_kernel_launch`): they match or beat cuBLAS. On the Quadro its Vulkan products are still 12 % slower
than cuBLAS; its attention and its fused kernels are ahead on both cards. The other rows are against the makers'
own code, which ComfyUI usually beats: they are not claims against ComfyUI.

| FLUX.2 Klein 4B distilled, 4 steps at 1024 x 1024, Quadro RTX 6000 | diffuse-rs | ComfyUI 0.45.3 (fp16) |
|---|---:|---:|
| The sampling | **2.16 s** | 2.68 s |
| A picture with the models loaded (sampling, decoding, the PNG) | **3.1 s** | 3.64 s |
| The first picture, from the disk | **6.6 s** from the command's start | 6.69 s once started (16.7 s) |
| The card's memory | **8.3 GB** | 18.6 GB |

| FLUX.2 Klein 4B distilled, 4 steps at 1024 x 1024, RTX PRO 6000 Blackwell Max-Q | diffuse-rs | ComfyUI 0.45.3 (bf16) |
|---|---:|---:|
| The sampling | **0.60 to 0.61 s** | 0.66 s |
| One pass (4096 image and 512 text tokens) | **142 ms** | 155 ms |
| its products; attention; the rest | 108; 29; **7 ms** | **95**; **26**; 20 ms |
| In 8-bit floats (`--products f8`; ComfyUI's `fp8_e4m3fn_fast`), 4 steps | **0.41 s** | 0.49 s |

| A product of Klein's (4608 rows), RTX PRO 6000 Blackwell Max-Q, TFLOPS settled | diffuse-rs, PTX | cuBLAS (PyTorch 2.10) | diffuse-rs, Vulkan |
|---|---:|---:|---:|
| 9216 outputs of 3072 (queries, keys, values) | **278.8** | 271.0 | 236.5 |
| 18432 of 3072 (the MLP's two halves) | **275.6** | 267.6 | 241.2 |
| 27648 of 3072 (the single block's first layer) | **275.1** | 270.0 | not measured |
| 3072 of 12288 (the single block's second layer) | **257.5** | 255.4 | 222.8 |

Against the makers' code:

| Model, work | diffuse-rs | Measured against | Card |
|---|---:|---|---|
| FLUX.2 Klein 4B, 50 guided steps at 1024 x 1024 | 16.8 to 19.0 s, 14.0 GB | 22.5 to 23.1 s, 18.5 GB: the published code, PyTorch 2.10, bf16 | RTX PRO 6000 Blackwell Max-Q |
| FLUX.2 Klein 4B distilled, 4 steps at 1024 x 1024 | 0.69 s | 1.22 to 1.31 s: the same | RTX PRO 6000 Blackwell Max-Q |
| the same | 2.15 to 2.20 s, 7.7 GB | 2.65 to 2.78 s, 15.8 GB: the same in fp16; 20.7 s in bf16 | Quadro RTX 6000 |
| FLUX 3 Image Klein, one pass at 1024 x 1024 | 714 ms | 6341 ms: the published code, bf16 | Quadro RTX 6000 |
| Z-Image, 50 guided steps at 512 x 512, from the prompt | 28 s | 192 s: diffusers, bf16 | Quadro RTX 6000 |
| Ideogram 4.6 dev, 12 steps at 1024 x 1024, from the prompt | 28 s, 18.2 GB | 264 s, 23.1 GB: the makers' code, bf16 | Quadro RTX 6000 |
| Kandinsky ImageSR 2.0, 512 x 512 to 2048 x 2048 | 11.1 s | 79 s (45 in f32): the makers' pipeline, bf16 | Quadro RTX 6000 |
| Qwen-Image-Edit 2511, 4 steps at 512 x 512 (8-bit weights) | 76 s, 14.8 GB | 1041 s, 24.1 GB: diffusers, bf16, the transformer streamed from the CPU | Quadro RTX 6000 |
| LTX-2.5 distilled, 49 frames of 768 x 512 with sound (8-bit weights) | 98 s, 21 GB | 203 s, 8.8 GB: the makers' pipeline, bf16, weights streamed from the CPU | Quadro RTX 6000 |
| LTX-2.5 SDR to HDR, 49 frames of 768 x 512 (8-bit weights) | 72 s | 274 s: the same | Quadro RTX 6000 |
| ACE Music V1 Flash, a 40 s song (language model in 4 bits on both sides) | 21 to 26 s, 3.0 GB | 68 to 74 s, 9.6 GB: the makers' pipeline (Triton kernels, CUDA graphs) | Quadro RTX 6000 |

Read the large ratios with care. The Quadro RTX 6000 (Turing, 2018) has no bf16 on its tensor cores, so a bf16
pipeline runs slowly there; run in fp16 (FLUX.2 Klein's fp16 row), PyTorch is far closer. Where a model's bf16
weights do not fit the card (Qwen-Image-Edit, LTX-2.5), the reference streams them from the CPU while the engine
holds them in 8 bits, which changes the results slightly (each such row says so, and `docs/BENCH.md` how much).
The Blackwell rows are against PyTorch in its native type there.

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
| Sampler (schedule, guidance, the step on the card) | FLUX.2 Klein's 50 guided steps and the distilled model's 4, checked against the published sampling loop |
| Decoder (convolutions on the tensor cores, group norm, attention) | FLUX.2's, checked against the published autoencoder under PyTorch |
| A first model end to end (FLUX.2 Klein 4B) | `diffuse image`: a prompt to a PNG, sides any multiples of 16 |
| FLUX 3 Image Klein | the transformer and its sampling (base and distilled) on the published weights: a pass matches the published code under PyTorch, 714 ms against 6341 at 1024 x 1024 on a Quadro RTX 6000; the text encoder (Qwen3-VL-4B) is next |
| Z-Image (base, Apache-2.0) | `diffuse image --model z-image`: a prompt to a PNG; the text encoder's states, a guided pass and FLUX.1's decoder each match diffusers' under PyTorch; a 512 x 512 picture of 50 guided steps in 28 s against diffusers' 192 on a Quadro RTX 6000 |
| Kandinsky ImageSR 2.0 (upscaling, MIT) | `diffuse upscale`: a PNG 1, 2 or 4 times larger; encoder, transformer and decoder each match the makers' pipeline under PyTorch; 512 x 512 to 2048 x 2048 in 11.1 s against 79 (45 in f32) on a Quadro RTX 6000 |
| Ideogram 4.6 dev (pictures, the Ideogram Non-Commercial Model Agreement) | `diffuse image --model ideogram`: a prompt to a PNG; the text encoder (Qwen3-VL-8B's text tower), a pass of the transformer and the sampling each checked against the makers' code; a 1024 x 1024 picture in 28 s and 18.2 GB against their code's 264 s and 23.1 GB on a Quadro RTX 6000. Text to image: editing from reference pictures and the magic prompt are not done |
| LTX-2.5 distilled (video with sound, the LTX-2.x Community License) | `diffuse video`: a prompt to a clip with its sound; Gemma 4's text tower and the connectors, a pass of the transformer (in 8 bits), the sampler (bit for bit), the latent upsampler, the video autoencoder and the sound's decoder, vocoder and bandwidth extension each checked against the makers' code; 49 frames of 768 x 512 in 98 s and 21 GB against their pipeline's 203 s (with its weights streamed from the CPU, 8.8 GB) on a Quadro RTX 6000. Text to video: from a picture, retakes and LoRAs are not done |
| Qwen-Image-Edit 2511 and 2509 (editing, Apache-2.0) | `diffuse edit`: a picture and an instruction to a PNG; the autoencoder, the text encoder (Qwen2.5-VL-7B with its vision tower), a pass of the transformer (in 8 bits) and the sampling each checked against diffusers and transformers; 40 steps at 1024 x 1024 in 352 s and 14.7 GB on a Quadro RTX 6000, 4 steps at 512 x 512 in 76 s against diffusers' 1041 s. One picture at a time: several reference pictures are not done |
| ACE Music V1 Flash (songs, [ACE Music](https://acemusic.ai) community licence) | `diffuse music`: a caption and lyrics to a mastered song; the looped language model (at 4 bits as its makers' runtime runs it, or as published), the DiT with its text encoders and the audio decoder each checked against the makers' code; a 40 s song in 21 to 26 s and 3.0 GB against their pipeline's 68 to 74 s and 9.6 GB on a Quadro RTX 6000 |

## Measured in detail: FLUX.2 Klein 4B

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

A whole sampling of a 1024 x 1024 image, from the same noise. The memory is what Windows counts of the card
for the process while it samples:

| | the base model, 50 steps at guidance 4 | the distilled model, 4 steps | final latents against the sampling in f32 (base; distilled) | the card's memory held |
|---|---:|---:|---:|---:|
| PyTorch 2.10, bf16 | 22.5 to 23.1 s | 1.22 to 1.31 s | 0.378; 0.356 | 18.5 GB (it keeps both models) |
| diffuse-rs, bf16 | 16.8 to 19.0 s | 0.69 to 0.70 s | 0.333; 0.278 | 14.0 GB (8.0 GB of the engine's and 6.0 GB the driver adds); 20 GB seen |

The decoder, latents to a 1024 x 1024 picture:

| | ms | error against the decoding in f32 | memory a decoding writes |
|---|---:|---:|---:|
| PyTorch 2.10, bf16 | 144.5 to 145.1 | 0.00264 | 2185 MB at its peak |
| diffuse-rs, bf16 | 66.4 to 69.9 | 0.00153 | 1400 MB |

`diffuse image` with the distilled model writes a first 1024 x 1024 picture 7.9 s after the command starts
(models read from the disk included) and three in 10.4 s (`--count 3`).

On a second machine, a Quadro RTX 6000 (2018's generation, 24 GB, driver 581.42), the same kernels as they
are, 17 December 2026. The distilled model's 4 steps at 1024 x 1024, PyTorch in bf16 as the pipeline is
published and in halves, the type that generation is usually run in:

| | the 4 steps | the card's memory |
|---|---:|---:|
| PyTorch 2.10, bf16 | 20.7 to 21.0 s | 20.1 GB at most in tensors (it keeps both models) |
| PyTorch 2.10, halves | 2.65 to 2.78 s | 15.8 GB at most in tensors |
| diffuse-rs, bf16 | 2.15 to 2.20 s | 7.7 GB by the driver's count |

`diffuse image` writes its first picture there 7.7 s after the command starts. That card's driver cuts a float
to bf16 where the other gives the nearest, which made the text encoder wrong; the engine measures it when it
opens a device and has the kernels round where the driver does not (4 % of a step on that card).

**Open**, all three on the first machine (driver 621.61) and none of them seen on the second in 22 s of
sampling in one program, so they are that card's or that driver's rather than the engine's way of working:

- The driver adds 6.0 GB of the card to the process a few seconds into any sustained work, whatever the model,
  and keeps it until the program ends. Twice it added a second block (20 GB held, more than PyTorch's 18.5).
- A program that keeps the card busy for more than a second or two stalls now and then, with nothing else on
  the card: for a second or so every product runs 10 to 40 times slower while the card works at full power
  (no throttling, 47 degrees). 5.1 to 10.7 s for the same 30 steps. The times in the tables are of runs that
  did not stall.
- Four runs on 17 December ended with the driver resetting the card's engine, most likely a stall that passed
  the 2 s Windows allows: two 50-step samplings of the base model out of seven, and two programs sampling the
  distilled model over and over. The command stops with an error and the machine carries on. A single picture
  with the distilled model (0.7 s of sampling) has never stalled.

`docs/BENCH.md` has what was measured about each.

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

`--model ideogram` runs Ideogram 4.6 dev from its published folder (`Ideogram-4.6-dev`, with `text_encoder`,
`transformer` and `vae`) under `--models`: 12 steps, no guidance, sides multiples of 16 from 256 to 8192 (at most
4096 x 4096 pixels). Its makers recommend JSON captions (their `docs/prompting.md`); the prompt is read as given,
without their magic prompt. Its weights are under the Ideogram Non-Commercial Model Agreement: non-commercial use
(research and evaluation by a company included), commercial use only by those whose yearly revenue, with their
affiliates', is under US$1M, and no hosted model service without Ideogram's own agreement; `NOTICE` says what a
distribution carries. Their safety notes expect a filter on what is served to others; the engine adds none.

## A picture made larger

```
diffuse upscale photo.png -o larger.png --scale 4 --creativity 4 --models <folder>
```

Kandinsky ImageSR 2.0 (its published folder, `Kandinsky-ImageSR-2.0/transformer` and `vae`, under `--models`)
makes a picture 2 or 4 times larger, or corrects it at its size (`--scale 1`), in tiles of 1024 pixels blended as
its makers' pipeline blends them. `--creativity` (0 to 8) is how much the model may invent; 4 is its makers'
default. PNG in and out; a picture's colour profile, if it has one, is not applied. The same is a library
(`diffuse_models::kandinsky_sr_pipeline::Upscaler`).

## A picture edited

```
diffuse edit photo.png "Make it a watercolor painting, keep the composition" -o edited.png --models <folder>
```

Qwen-Image-Edit-2511 (its published folder, `Qwen-Image-Edit-2511` with `text_encoder`, `tokenizer`, `transformer`
and `vae`, under `--models`) edits a picture as an instruction says; `--model 2509` runs Qwen-Image-Edit-2509, of
which only the `transformer` folder is needed beside 2511's. 40 steps by default (`--steps`), true CFG 4 (`--cfg`)
away from `--negative` (a space), the result the picture's shape at about 1024 x 1024 or `--size`. The
transformer's products are held in 8 bits (`--group 128`, or 32), so the 20B model takes 14.7 GB. The same is a
library (`diffuse_models::qwen_image_pipeline::edit`). Both models are under the Apache License 2.0.

## A song

```
diffuse music "An upbeat synth-pop song with bright female vocals" -o song.wav --lyrics lyrics.txt --seconds 60 --models <folder>
```

ACE Music V1 Flash, by ACE Music (https://acemusic.ai), under the ACE Music v1 Flash Community License Agreement,
from its published folder (`ACE-Music-V1-Flash`, with `lm`, `dit` and `decoder`) under `--models`. Its language
model writes a plan (tempo, key, metre, length, a fuller caption) and the song's music tokens; the DiT renders them
window by window and the decoder makes 48 kHz stereo, which is mastered to -16 LUFS and written as a 24-bit WAV.
`--lyrics` is a file or the lyrics themselves (`\n` between lines; none for an instrumental); `--seconds`,
`--bpm`, `--key`, `--time-signature` and `--language` fix what the plan would otherwise choose; `--seed` makes
the same song again (without it, one is drawn and printed). `--lm-bits 16` runs the language model as published
instead of packed to 4 bits as its makers' runtime runs it by default. The licence lets the model be used in a
product, with its name shown, but not a service whose main purpose is making music for others without ACE's own
agreement, and not to train other models on its output; `NOTICE` says what a distribution carries.

## A clip

```
diffuse video "A red vintage convertible drives along a coastal road at sunset" -o clip.mp4 --size 768x512 --frames 121 --models <folder>
```

LTX-2.5 by Lightricks, its distilled pipeline from its published files (`Lightricks/LTX-2.5`: the transformer, the
Gemma 4 text encoder with its projections, the latent upsampler and both autoencoders, found by name under
`--models`). The video and its 48 kHz stereo sound are sampled together: 8 steps at half the size, the latent
upsampled, 3 steps at the size. The sides are multiples of 64, the frames one more than a multiple of 8 (121 is
5 s at the default 24 a second). A `.avi` is written here, uncompressed; `.mp4`, `.mov`, `.mkv` and `.webm` are
encoded by ffmpeg when it is on the PATH. The transformer is held in 8 bits (a scale for every 128 numbers;
`--group 32` is a little closer to the bf16 model for 1.7 GB more). The noise is this engine's, so a seed does
not give the makers' clip for that seed. The weights are under the LTX-2.x Community License: free under US$10M
of yearly revenue, with its use restrictions; `NOTICE` says what a distribution carries. The makers' pipeline can
mark its outputs (VideoSeal, AudioSeal) when given their marking pack; it does not by default, nor does this.

A clip larger or longer than one pass holds is sampled in tiles, as the makers' tiled pipeline does
(`TiledDiffusionModel`): each step the transformer runs tile by tile over one latent, the tiles' denoised latents
blended with their ramps, one noise field for all.

```
diffuse video "..." -o big.mp4 --size 1536x1024 --frames 121 --tile 768x512 --models <folder>
diffuse video "..." -o long.mp4 --size 768x512 --frames 241 --tile-frames 97 --models <folder>
```

`--tile WxH` tiles the second stage across (`--tile-overlap XxY`, half a tile by default); `--tile-frames N`
tiles both stages in time (`--frame-overlap F`, 24 frames by default). The first stage is tiled in time only, so the
whole frame is planned at once. Tile sides are multiples of 32 pixels; tile lengths are one more than a multiple of
8 frames. The decoder works in tiles of at most 768 x 768 pixels and 121 frames. A 1536 x 1024 clip of 121 frames
takes 288 s and 21.9 GB on a Quadro RTX 6000.

### From a video: IC-LoRAs

```
diffuse video "sharp photographic detail, crisp natural texture, fine surface detail, clean edges, natural film grain, high resolution footage" \
    -o refined.mp4 --guide source.mp4 --lora ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors \
    --stages 1 --size 1536x1024 --frames 97 --tile 1024x576 --models <folder>
```

An IC-LoRA makes a clip from another one, the guide: Lightricks publishes them for LTX-2.5 (`Lightricks/LTX-2.5-22b-
IC-LoRA-*`: Refine-Details, Restore, Deblur, Colorization, Day-To-Night...), under the same Community License. The
guide is read by ffmpeg, scaled to cover the size (lanczos) and cropped to it, and encoded by the video autoencoder's
encoder; its tokens follow the clip's in every pass, clean and at the clip's places, with a timestep of their own
(`--guide-strength`, 1 by default: they never change). `--lora` adds any LoRA of the transformer (`--lora-strength`,
1 by default), merged into the weights just before each product, so the model's own stay as they are. By default
the makers' two stages run: the first at half the size with the LoRA and the guide, the second without, or with
both when `--tile` splits the picture (a window would otherwise make its own picture). `--stages 1` samples once at
the size from noise, as Refine-Details is run. A guide whose LoRA asks for a smaller or slower reference
(`reference_downscale_factor`) is not supported yet. 1536 x 1024, 49 frames refined in 1024 x 576 windows in 320 s
on a Quadro RTX 6000.

### SDR to HDR

```
diffuse hdr source.mp4 -o source_hdr.mp4 [--exr-colorspace acescg|acescct|srgb_linear] [--exr-depth 16|32] \
    [--tile-frames 49 --frame-overlap 24] --models <folder>
```

Lightricks' SDR-to-HDR IC-LoRA (`Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR`, revision d634dfb6, the same Community
License) as their HDR pipeline runs it, without its seam keyframes (their `--no-keyframes`): the source is read by
ffmpeg at its own size, padded as they pad it (by reflection to multiples of 32, by its last frame to 8k + 1 frames)
and taken to ACEScct (`--input-colorspace srgb_gamma`, display-referred sRGB, by default; `srgb` for linear
Rec.709), encoded as the IC-LoRA's reference; one stage of the 8 distilled steps from noise, video alone, the
context the LoRA's file of it gives (no text encoder); the convolutional decoder ends in floats (a bf16 step at
code 1 is about 10 units of light). Out come a BT.2020 HLG master (10-bit HEVC by ffmpeg's libx265, their settings)
and its EXR frames beside it (`source_hdr_acescg_exr/frame_00000.exr`, half floats with ZIP, ACEScg by default).
A long clip goes through windows of frames fused at every step (`--tile-frames`); `--tile` splits the picture too.
768 x 512, 49 frames in 72 s on a Quadro RTX 6000 against their pipeline's 274 s; 241 frames in fused windows hold
their exposure as the whole clip does (docs/BENCH.md). The seam keyframes of their default recipe, and the diffusion
decoder that reads them, are not done yet.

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

`python scripts/regress.py <machine> --build` is the regression suite: every model's check against its reference,
its speed and the command's pictures, against what was recorded on that machine. It fails on an error 2 % larger,
a pass 6 % slower or a picture not the same bit for bit (`docs/ARCHITECTURE.md`, Checking).

## Reading on

- `docs/ARCHITECTURE.md`: how the engine is built and why.
- `docs/BENCH.md`: what was measured, when, on what.
- `docs/RESEARCH.md`: the models, their licences and dates, and the papers and specifications behind the choices.
- `CLAUDE.md`: notes for agents working here.

## Licence

diffuse-rs is under the Apache License 2.0 (`LICENSE`). The models are not part of it: each is downloaded from its
makers under its own licence (several allow commercial use only under a revenue limit, Ideogram 4.6 dev not at
all), which binds whoever runs it. `NOTICE` lists them and what a distribution must carry.
