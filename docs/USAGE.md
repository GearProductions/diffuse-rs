# Using diffuse-rs

Every command is one binary, `diffuse`, built by `cargo build --release`. `--models` (or the `DIFFUSE_MODELS`
variable) names a folder, or several, holding the models' published files under their published names, in them or
in folders inside them; a ComfyUI `models` folder is laid out right.

On Apple Silicon, see [Metal 4 setup and tested models](METAL.md). Z-Image accepts
`--distill 2` or `--distill 4` with the matching adapter, in place of `--steps` and `--guidance`.
On Metal, `DIFFUSE_MEMORY` can lower the [text encoder budget](METAL.md#prompt-memory).
The transformer stays in unified memory and the image products use BF16.
For video, `--stage1-steps` accepts 1 through 8 and `--stage2-steps` accepts 1 through 3.
The adapters, shorter schedules and prepacked Q4 weights are approximate.

Run `diffuse --help` or `diffuse -h` for usage, and `diffuse --version` for the version and model notices.
These commands do not need a device or a models folder.

## A picture from a prompt

```
diffuse image "A red fox asleep on a mossy stone wall at dawn" -o fox.png --models <folder>
diffuse models --models <folder>     # which of the model's files are in the folder
diffuse models --models <folder> --format json   # the same, for a program to read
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

For `klein` and `klein-base`, repeat `--also-prompt` to compare prompts at the same size, settings and seeds.

```
diffuse image "a fox at dawn" --also-prompt "a fox at dusk" --model klein --seed 41 --count 2 -o fox.png --models <folder>
```

This writes dawn at seeds 41 and 42 as `fox-1.png` and `fox-2.png`, then dusk at seeds 41 and 42 as `fox-3.png`
and `fox-4.png`. The encoder reads the prompts before the transformer runs. The decoder runs after all the pictures
have been sampled. The three models load once each when the encoder fits in memory. A split encoder still loads
its parts per prompt. For several prompts, give up to 16 including the first, up to 64 pictures in all and
at most 134,217,728 pixels across them (256 MiB of sampled latents).

`--products i8` (Klein, NVIDIA's cards from Ampere on) runs the transformer's large layers in 8-bit integers, a
scale for each row of weights and each token, packed as they load, and its attentions' scores from queries and
keys in bytes, a scale for each token's head: 2.1 to 2.5 times as fast as bf16 on GeForce cards (they multiply
integers four times as fast as bf16), 2.4 GB less memory, and approximate (a pass is 3.9 times as far from the
reference as bf16's; the pictures are the same scenes, 24 to 29 dB from bf16's). Its pictures are the same bit
for bit on every card it was run on. `--products f8` does the same in 8-bit floats (from Ada on): a little further
from the reference, and on GeForce cards slower than integers.

Z-Image and Ideogram take `--products i8` and `f8` too, which puts them on 12 GB cards (their transformers in 6.0 and
9.8 GB in place of 11.7 and 18.6). In integers a Z-Image pass is 5.6 times as far from the reference as bf16's (the MLP's
second layer, whose inputs have outlying channels, is held in 8-bit floats, or bf16 on Ampere), Ideogram's 5.4 times;
on an RTX 5060 Ti Z-Image's picture takes 66 s against 136 s in bf16. A text encoder larger than the card (Ideogram's,
13.9 GB, on a 12 GB card) runs in parts, each loaded, run and freed in turn: the same states, about 5 s a prompt.
`DIFFUSE_MEMORY=<GB>` plans for a card of that size.

A model larger than the card streams the blocks it cannot hold: their weights stay in the machine's memory and
each is copied onto the card while the blocks before it compute, on the card's copy engines. LTX-2.5 (its
transformer 20 GB in 8 bits, its text encoder 26 GB) and Qwen-Image-Edit (14 GB, and a 16 GB text encoder) run so on
16 and 12 GB cards, at the speed of the whole model or a few percent below it; the command says how many blocks it
streamed. The machine needs the streamed weights in its memory besides (a 12 GB card running LTX-2.5: 12 GB).

`--model z-image` uses the base model with 50 steps and guidance 5. Place its
`Z-Image/transformer` shards and `Z-Image/vae/diffusion_pytorch_model.safetensors`
under a models directory alongside the shared `qwen_3_4b.safetensors` text encoder.
The optional [distillation adapters](METAL.md#import-tested-snapshots) are separate files.

`--model ideogram` runs Ideogram 4.6 dev from its published folder (`Ideogram-4.6-dev`, with `text_encoder`,
`transformer` and `vae`) under `--models`: 12 steps, no guidance, sides multiples of 16 from 256 to 8192 (at most
4096 x 4096 pixels). Its makers recommend JSON captions (their `docs/prompting.md`); the prompt is read as given,
without their magic prompt. Its weights are under the Ideogram Non-Commercial Model Agreement: non-commercial use
(research and evaluation by a company included), commercial use only by those whose yearly revenue, with their
affiliates', is under US$1M, and no hosted model service without Ideogram's own agreement; `NOTICE` says what a
distribution carries. Their safety notes expect a filter on what is served to others; the engine adds none.

`--model krea2-turbo` runs Krea 2 Turbo (8 steps, no guidance) and `--model krea2` Krea 2 Raw (52 steps, guidance 3.5 as
its makers count it, which is ComfyUI's cfg 4.5), from the files ComfyUI uses (`Comfy-Org/Krea-2`:
`krea2_turbo_bf16.safetensors` or `krea2_raw_bf16.safetensors`, `qwen3vl_4b_bf16.safetensors`, `qwen_image_vae.safetensors`).
Raw is the model to train on, Turbo the one for pictures; Raw with the makers' Turbo LoRA (`--lora
krea2_turbo_lora_rank_64_bf16.safetensors --steps 8 --guidance 0`) samples in 8 steps too. Sides are multiples of 16; a prompt
is read up to 512 tokens. The transformer is 25 GB in bf16, 13 GB with `--products f8` and 16 GB with `i8`, and streams what the
card cannot hold: in bf16 it fits a 16 GB card and in 8 bits a 12 GB one.

Krea 2's weights are under the Krea 2 Community License Agreement (https://krea.ai/krea-2-licensing), not this engine's
licence:

- Commercial use is allowed only while your company's whole yearly revenue, affiliates included, is under US$1M.
- You must have content filters: something, or someone, that catches prohibited, harmful or unlawful pictures. The engine
  adds none.
- You must say that a picture is made by AI where the law or a platform asks for it, and follow Krea's Acceptable Use Policy.
- Krea may end the licence on 30 days' notice. `NOTICE` says what a distribution carries.

`--model flux3` runs FLUX 3 Image Klein (16 steps, no guidance) and `--model flux3-base` its base model (50 steps, guidance
4), from the makers' files for ComfyUI (`black-forest-labs/flux-3-image-klein-comfy`: `flux3-image-klein-bf16.safetensors` or
`flux3-image-klein-base-bf16.safetensors`, `qwen3vl_4b_bf16.safetensors`, the same text encoder as Krea 2's, and
`flux2-vae.safetensors`). Sides are multiples of 16; a prompt is read up to 4096 tokens. It is made for prompts that describe
the whole picture: subject, setting, light, and any words to be written, in quotes. The makers' prompt upsampler, a model that
turns a short prompt into such a caption, is not run. `diffuse edit --model flux3` changes pictures ([below](#a-picture-edited)).
On an RTX 5090 it took at most 13.5 GB in bf16 and 8.1 GB with `--products i8` (15.9 and 9.7 GB for an edit at 1024 x 1024). Blocks
that a smaller card cannot hold are streamed from the machine's memory, with the same picture: 11.0 GB at most in bf16 that way.
No card under 12 GB has been tried.

FLUX 3 Image Klein's weights are under the FLUX Kommunity License (`licenses/FLUX-Kommunity-License.txt`), not this engine's
licence:

- It is free for non-commercial use, and for commercial use only while your yearly revenue, affiliates included, is under
  US$5M. Otherwise you need a licence from Black Forest Labs (https://bfl.ai/licensing).
- For commercial use you must have content filters, or review the pictures for unlawful or infringing content before
  anyone sees them. The engine adds no filter.
- You must say that a picture was made or changed by AI where the law asks for it.
- No military, surveillance or biometric use.
- Neither the model nor its pictures may be used to improve another AI model that does what it does. `NOTICE` says what a
  distribution carries.

`--model moss` runs MOSS-Image SFT (5B, Apache-2.0) and `--model moss-base` the model before its instruction tuning, 50
steps with guidance 3 by default. The files are ComfyUI's (`moss_image_sft_bf16.safetensors` or
`moss_image_base_bf16.safetensors`, `qwen3.5_9b_bf16.safetensors`, `flux2-vae_small.safetensors`) or the makers' folders
(`MOSS-Image-SFT`, `MOSS-Image-Base`). `--negative` is what the guidance leads away from (nothing by default).
`--products i8` samples 2.2 times as fast as bf16 on an RTX 5090, in half the memory (5.4 GB of weights), a pass 1.7 to
1.9 times as far from the reference; `f8` is slower there and further. The text encoder (13.8 GB) runs in parts on a card
that cannot hold it.

Few-step LoRAs make a picture in 2 to 8 steps, without guidance:

```
diffuse image "a fox by a stream" --model moss --steps 4 --guidance 1 --lora moss_sft_4step_rank_64_lora.safetensors -o fox.png
diffuse image "a fox by a stream" --model moss --sigmas 1,0.91 --guidance 1 --lora <the 2-step one> -o fox.png
```

`--sigmas` gives the noise level of each step, from 1 down (the last step goes to 0), in place of the makers' schedule: a
LoRA's page says whether it needs its own. Three were tried: `lvladikov/MOSS-SFT-Distill-4step-LoRA`,
`lvladikov/MOSS-SFT-Distill-2step-LoRA` (the levels above) and `lodestones/MOSS-Image-SFT-8-steps-dmd`.

### LoRAs

```
diffuse image "a knight at a castle gate, pixel art" --model klein --lora pixel.safetensors:0.8 --lora anime.safetensors:0.5 -o knight.png
diffuse image "an owl family in the forest" --model ideogram --steps 2 --lora ideogram-dmd2-2steps.safetensors -o owls.png
diffuse edit photo.png "make it a watercolour painting" --steps 4 --cfg 1 --shift 3 \
    --lora Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors -o edited.png
```

`--lora file[:strength]` adds a LoRA to the transformer of any image model, `diffuse edit`'s included, as many times as
wanted (strength 1 by default; a negative one takes the LoRA away). It is merged into the weights as they load, so a
step costs the same as without, in bf16, 8 bits or streamed. LoRAs, LoKrs, LoHas and whole differences are read, under the
makers' names, diffusers' or kohya's. The command says how many layers each changed, and which of its layers the model
does not have; a LoRA of another model is refused, as is a DoRA. A few-step LoRA wants its own settings: the steps
it was made for, no guidance (`--guidance 1` or `--cfg 1`), and for the Qwen-Image-Edit Lightning ones `--shift 3`.
A LoRA has its own licence, and its model's.

### Samplers

`--sampler`, on every image model, and with `diffuse edit`, chooses how the steps go from the noise to the picture:

| Name | What it does | Model calls a step |
|---|---|---|
| `euler` | A straight line along each prediction: the default, what the makers use | 1 |
| `euler-ancestral` | Fresh noise at every step: more variation, no settling as steps are added | 1 |
| `lcm` | Each prediction noised afresh to the next level: for LCM-type few-step LoRAs | 1 |
| `er-sde` | The third order with fresh noise | 1 |
| `res-2m` | The second order from the prediction before (ComfyUI's `res_multistep`) | 1 |
| `res-2s` | The second order in two calls a step, the last step one | 2 |

`lcm` is for models distilled to few steps: with Z-Image's 50-step model and its guidance it burns the colours.

They are ComfyUI's samplers of the same names, number for number from the same noise (`res-2s` is RES4LYF's, without its
added noise). The noise itself is this engine's, so a seed is not the same picture as in ComfyUI. The names are taken
with `_` too.

FLUX 3 Klein distilled is told at each call which noise level it lands on, the next call's, as ComfyUI tells it; its makers
sample it by `euler`. `res-2s` with it was not compared with another program's.

Krea 2 (Turbo and Raw) and MOSS-Image take them too, and `--image` and `--mask`, through the same loop as `--cache`: checked
against ComfyUI's on an RTX 5090, every sampler, a start kept in part, and the picture's latents against ComfyUI's encoder
(`krea2_check samplers`, `moss_check samplers`, against `scripts/reference/walk_ref.py`). ComfyUI's MOSS-Image skips no block
in the empty prompt's pass; the makers skip block 22 there, and so does `diffuse image`.
With MOSS-Image and `--image`, `--sigmas` gives the levels of the steps run: it begins below 1, or the picture is not used.

### Steps skipped

```
diffuse image "a lighthouse in a storm" --model klein-base --cache -o lighthouse.png
diffuse edit photo.png "make it a watercolour painting" --cache -o edited.png
```

`--cache [threshold]` does not call the model for the steps whose answer is expected to be what the last ones say it will
be: a faster sampling, and a picture near the whole one's, not the same. It is off unless asked for. The threshold is how
far the answer may be expected to have changed, 0.1 when none is given; a larger one skips more. The first fifth of the
steps and the last are always made, and the command says how many were skipped.

- At 0.1 a sampling is 1.3 times as fast on Klein's base model, 1.4 on MOSS-Image and FLUX 3 Klein's base, 1.8 on Krea 2
  and 2.7 for `diffuse edit`. The pictures looked at kept their composition, faces and lettering. A scene full of small things (gears,
  tools, the hands among them) is partly drawn anew, and Krea 2's skin is a little smoother.
- At 0.2 it is 2 to 3 times as fast, and it shows: Krea 2 and `diffuse edit` spoiled lettering that was right without it.
  Use it for drafts.
- LTX-2.5's `--dev plain` (its first stage) skips nothing at 0.1. At 0.2 it is 1.3 times as fast and makes another clip:
  other faces, another sound. Ideogram's 12 steps leave next to nothing to skip; it gains when more are asked for. FLUX 3
  Klein distilled's 16 skip 0 to 3 calls at 0.1, and 4 to 6 at 0.2 (1.45 times as fast, composition and lettering kept).
- With fewer than 12 steps, a sampler that draws fresh noise (`euler-ancestral`, `lcm`, `er-sde`) or `--dev fine`, it is
  refused: no step is like the one before. [The measurements](BENCH.md).
- When to skip is EasyCache's rule (https://arxiv.org/abs/2507.02860), decided on the velocity after the guidance rather than
  on the prompt's own pass; a guided step's passes are made or skipped together.

## A picture from pictures

```
diffuse image "Make the scene a snowy winter night" --reference photo.png -o night.png --model klein --models <folder>
diffuse image "The dog of the first picture on the sofa of the second" --reference dog.png --reference sofa.png -o both.png --model klein --models <folder>
diffuse image "An oil painting of a harbour" --image photo.png --strength 0.6 -o painting.png --models <folder>
diffuse image "Add a red kite in the sky" --image photo.png --mask sky.png --reference photo.png -o kite.png --model klein --models <folder>
diffuse image "A dancer on a beach" --control pose.png -o dancer.png --model z-image --models <folder>
```

Pictures are PNG files. Without `--size` the result has the size of the picture it is made from, shrunk to about 1024 x
1024 pixels if it is larger; with one, the picture is scaled to cover it and its middle kept.

**References** (`--reference`, up to four; `klein` and `klein-base`): pictures the model looks at and the prompt speaks of, as
an instruction or a description. Each is shrunk to 1024 x 1024 pixels' worth at most, encoded once, and read by every step: on
an RTX 4090 a step takes 2 times as long with one at 1024 x 768 and 2.6 times with a second at 640 x 512. `diffuse edit`
takes them too, two beside the picture edited, which the prompt calls picture 1, picture 2 and picture 3.

**A start** (`--image`, every image model): the sampling begins from the picture, noised, in place of noise alone. `--strength` is
how far from it the result may go, over 0 and up to 1 (0.6 by default): the end of a longer schedule is run, always in as many
steps as asked (ComfyUI's `denoise`). Klein in its 4 steps changes a picture's style little this way; a reference does it better.

**A mask** (`--mask`, with `--image`, or with `diffuse edit`): a picture of the same size, white where the result is made anew,
black where the picture is kept, greys in between. The pixels under black are the picture's own, not decoded again.
`--strength` is then 1 unless said. A model shown only its own noise blends poorly at the edges; two ways blend well:
with Klein, give the same picture as a `--reference` as well; with FLUX 3 Klein, use `diffuse edit --mask`; with Z-Image, add
`--control-model Z-Image-Fun-Controlnet-Union-2.1.safetensors`, which was trained to inpaint. Krea 2 and MOSS-Image have no
such way yet: a rectangle masked on them shows its edges (the mist lighter inside than around it, an animal cut off at the
line), as FLUX 3 Klein's `diffuse image --mask` does.

**A control** (`--control`, `z-image`): the result follows a control picture, made beforehand by a tool of your own: a pose, a
depth map, edges (canny, HED), a scribble or a grey picture. It runs `alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1` (February
2026, Apache-2.0; `Z-Image-Fun-Controlnet-Union-2.1.safetensors`, 6.7 GB, under `--models`; `--control-model` names another
of that repository, the Tile or the lite ones). `--control-strength` is 1 by default; 0.65 to 1 is its makers' range, and 0 is the
picture without it, bit for bit. A step takes 1.6 times as long. With `--image` and `--mask` the control inpaints as well.

## A picture made larger

```
diffuse upscale photo.png -o larger.png --scale 4 --creativity 4 --models <folder>
```

Kandinsky ImageSR 2.0 (its published folder, `Kandinsky-ImageSR-2.0/transformer` and `vae`, under `--models`)
makes a picture 2 or 4 times larger, or corrects it at its size (`--scale 1`), in tiles of 1024 pixels blended as
its makers' pipeline blends them. `--creativity` (0 to 8) is how much the model may invent; 4 is its makers'
default. PNG in and out; a picture's colour profile, if it has one, is not applied. The same is a library
(`diffuse_models::kandinsky_sr_pipeline::Upscaler`).

`--model flash` runs Kandinsky ImageSR 2.0 Flash (December 2026, MIT; `Kandinsky-ImageSR-2.0-Flash/transformer`, 4.1 GB,
under `--models`; its autoencoder is the 4B model's, taken from either folder): half the size and about
twice as fast. Its transformer sees the whole picture at once, each token its
neighbourhood, so only the autoencoder goes by tiles, and the low frequencies of the result are put back to the
original's, which keeps its colours. The same scales and `--creativity`. A result of 4096 x 4096 pixels takes about 11.5 GB
of the card's memory; 8192 x 8192 is the most, and the 4B model has no such limit
(`diffuse_models::kandinsky_flash::Upscaler`).

## A picture edited

```
diffuse edit photo.png "Make it a watercolor painting, keep the composition" -o edited.png --models <folder>
```

Qwen-Image-Edit-2511 (its published folder, `Qwen-Image-Edit-2511` with `text_encoder`, `tokenizer`, `transformer`
and `vae`, under `--models`) edits a picture as an instruction says; `--model 2509` runs Qwen-Image-Edit-2509, of
which only the `transformer` folder is needed beside 2511's. 40 steps by default (`--steps`), true CFG 4 (`--cfg`)
away from `--negative` (a space), the result the picture's shape at about 1024 x 1024 or `--size`. `--reference` gives up to
two more pictures and `--mask` limits the edit to a part ([A picture from pictures](#a-picture-from-pictures)). The
transformer's products are held in 8 bits (`--group 128`, or 32), so the 20B model takes 14.7 GB. The same is a
library (`diffuse_models::qwen_image_pipeline::edit`). Both models are under the Apache License 2.0.

With `--model flux3` (or `flux3-base`), FLUX 3 Image Klein edits, from one picture or up to ten:

```
diffuse edit photo.png "Make it a winter night with a green aurora in the sky, keep the house as it is" --model flux3 -o night.png
diffuse edit person.png jacket.png "The person from the first image wearing the jacket from the second image, in a studio" --model flux3 -o worn.png
```

One picture alone is read at its size (up to 4 megapixels) and the result has that size; several are each fitted under one
megapixel, and the result has the first one's shape, unless `--size` says otherwise. `--steps`, `--guidance` (base only),
`--seed`, `--count`, `--products`, `--lora`, `--sampler` and `--cache` are as for `diffuse image`. `--mask` limits the edit to a part of the first
picture, of whose size it is (not with `--size`). Its licence is not Apache's: the terms are
[above](#a-picture).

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

### From pictures

```
diffuse video "The fox turns its head and walks away" -o clip.mp4 --image fox.png --models <folder>
diffuse video "..." -o clip.mp4 --image first.png --image middle.png@60:0.8 --image end.png@last --models <folder>
diffuse video "..." -o clip.mp4 --image character.png@-1s --models <folder>
```

`--image PICTURE@FRAME:STRENGTH`, as many as wanted (PNG or JPEG). FRAME is a frame of the clip, a time (`2.5s`), or
`last`; left out, it is the first frame. STRENGTH is 1 unless said (less lets the model change the picture).

- **At frame 0** the picture is the clip's first frame. `:replace` holds one the same way inside the clip, at a frame
  that is one more than a multiple of 8 (9, 17, 25...).
- **At any other frame** it guides the clip: the clip is drawn to it at that time. `@0:guide` does so at the start.
- **Before the start**, at a negative frame or time, or past the end, the picture is seen by the model but is not in
  the clip. How far matters: at `@-1` (a frame before) the clip carries on from it, almost as from a first frame; at
  `@-1s` (24 frames at 24 a second) it is a reference, for a character or a place that the clip should keep. LoRAs
  trained with a reference before the clip say how far theirs was: give that time.

Pictures and an IC-LoRA's guide video go together, and every stage sees the pictures. Each is scaled to cover the
clip's size, cropped to its middle, and compressed once in H.264 by ffmpeg as the makers do (`--image-crf`, 18 by
default, 0 for none; without ffmpeg it is used as it is): the model was trained on videos' frames, and holds a
cleaner picture still.

### Long clips, in chunks

```
diffuse video "..." -o long.mp4 --frames 481 --chunk 97 --models <folder>
```

`--chunk 97` makes a clip of any length in chunks of so many frames, as the makers' chunked pipelines do. Each chunk
goes on from the last `--carry` frames (25 by default, 17 or more) of the one before, pictures and sound, at both
stages; decoded, one fades into the next over them. The card's memory is that of one chunk, however long the clip, and
the time grows with the length alone. A chunk sees nothing from before the frames it goes on from: a thing that left
the picture may come back different. `--tile-frames` samples the whole clip together instead, and costs more. A picture
of `--image` is seen by the chunk that makes its frame.

### Going on from a clip, and making a part of one again

```
diffuse video "The fox stands up and walks away" -o longer.mp4 --extend fox.mp4 --frames 96 --models <folder>
diffuse video "The fox opens its eyes" -o better.mp4 --retake fox.mp4 --from 1.5 --to 3 --models <folder>
diffuse video "Footsteps on gravel" -o footsteps.mp4 --retake walk.mp4 --keep picture --models <folder>
```

`--extend CLIP` goes on from a clip: `--frames` (96 by default, a multiple of 8) are added to it. The added frames start
from the clip's last `--carry` frames and their sound; the file written is the whole, the clip's own frames first.
Pictures of `--image` are placed from the first frame added. With `--chunk`, any length can be added.

`--retake CLIP --from S --to S` makes the part between two times (seconds) again from the prompt, and keeps the rest,
which it sees: the makers' `RetakePipeline`, one stage of 8 steps at the clip's size. Times are met to a latent frame, 8
frames of the video. `--keep sound` makes only the pictures again, to go with the sound as it is; `--keep picture` only
the sound, which gives a silent clip one. A clip's length is one more than a multiple of 8: a few of its last frames
may be left out.

Both take the clip's size (cut to multiples of 64 pixels, 32 for a retake) and its frames a second unless `--size` and
`--fps` say otherwise. The kept part of a retake is decoded with the rest, so it is not the file's own to the bit.

### For a sound, and a sound alone

```
diffuse video "A woman speaks to the camera in a sunlit kitchen" -o speech.mp4 --sound voice.wav --models <folder>
diffuse sound "Rain on a tin roof, distant thunder" -o rain.wav --seconds 8 --models <folder>
```

`--sound FILE` makes a clip that goes with a sound (a voice, music; any file ffmpeg reads): the makers' audio to video.
The clip is as long as the sound unless `--frames` says otherwise, and its sound is the file's own. `--image` and
`--chunk` go with it.

`diffuse sound` makes a sound without a video, up to 60 seconds, with the audio half of the transformer alone (6 GB of
its weights): a WAV of 48 kHz, 24 bits.

### The dev model, guided

```
diffuse video "A fox runs through snow at sunset" -o fox.mp4 --dev plain --models <folder>
diffuse video "A fox runs through snow at sunset" -o fox.mp4 --dev fine --models <folder>
```

The distilled model makes a clip in 11 passes, and that is the default. `--dev` uses the model it was distilled from,
which is slower and follows its prompt through guidance: each step runs the prompt, a negative prompt, and one or two
passes that show it what to stay away from.

| | First stage (half the size) | Second stage | Passes |
|---|---|---|---:|
| the distilled model | 8 steps | 3 steps | 11 |
| `--dev plain` | 30 Euler steps of 4 passes | 3 steps, the distilled LoRA in the weights | 123 |
| `--dev fine` | 15 second-order steps of 6 passes, the LoRA at 0.25 | 3 second-order steps, the LoRA at 0.5 | 100 |

They are the makers' two pipelines (`TI2VidTwoStagesPipeline` and `TI2VidTwoStagesHQPipeline`) with their settings.
`--steps`, `--guidance` (the video's, 3), `--sound-guidance` (7) and `--negative "what to avoid"` change them. Two more
files of `Lightricks/LTX-2.5` are needed: `diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors` (42 GB) and
`loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors` (8.9 GB; not with `--dev plain --stages 1`).

`--cache` can skip first-stage steps of `--dev plain`, at a cost in likeness ([Steps skipped](#steps-skipped)).

`--image`, `--lora`, `--sound`, `--chunk`, `--extend` and, with `--dev plain`, `--retake` go with it; `--guide` and the 4-bit
pack do not.

### More detail, more frames a second: DFR

```
diffuse video "A fox runs through snow at sunset" -o fox.mp4 --dfr 1 --models <folder>
diffuse video "A fox runs through snow at sunset" -o fox.mp4 --dfr 2 --models <folder>
diffuse video "A fox runs through snow at sunset" -o fox.mp4 --dfr 2 --stages 3 --size 1920x1280 --models <folder>
```

`--dfr` makes the clip as its makers' `DFRPipeline` does, with the distilled model. Pictures of the clip about a second
apart are made with it, each on its own (its keyframes), and the later stages follow them. The second stage has the
makers' detailing LoRA and sees the first one's result. `--dfr 2` then doubles the frames a second, and `--dfr 4` doubles
them twice: `--frames` and `--fps` are the clip's before that, so 73 frames at 24 a second become 145 at 48. With
`--stages 3`, a last pass makes the clip at twice the size of the stages before it: `--size` is the size that comes out.

Two more files of Lightricks' are needed: `loras/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors`
(`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`) and, for `--dfr 2` and `4`,
`latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors` (`Lightricks/LTX-2.5`).

`--image` and `--lora` go with it. `--guide`, `--dev`, `--tile`, `--chunk`, `--extend`, `--retake` and `--sound` do not.

### The diffusion decoder

```
diffuse video "..." -o clip.mp4 --decoder diffusion --models <folder>
diffuse video "..." -o clip.mp4 --dfr 2 --decoder diffusion --models <folder>
```

LTX-2.5 has two decoders for its pictures. The convolutional one is the default. `--decoder diffusion` decodes with the other,
a small diffusion transformer that makes the pictures from noise in one step, the one the makers' own examples run. After
`--dfr` it also sees the clip's keyframes, which the convolutional one cannot. On the one clip compared side by side (768 x 512, a
fox in snow) its pictures are a little softer than the convolutional decoder's and as detailed as the makers' run of it.

It needs one more file, `vae/ltx-2.5-video-vae-bf16.safetensors` (`Lightricks/LTX-2.5`), besides the convolutional decoder's.
97 frames of 768 x 512 take 0.9 s on an RTX 4090 (0.8 s by the convolutional decoder), 121 frames of 1920 x 1088 5.8 s and
19.3 GB. A card that cannot hold the clip decodes it in tiles, chosen by the memory it has; each tile starts from the noise its
place in the clip has, so the tiles agree with each other.

`diffuse hdr` always uses the convolutional decoder. On Apple Silicon both video decoders have run with the
[Q4 pack](METAL.md#ltx-video-options).
### Large and long clips faster: sparse attention

```
diffuse video "A fox runs through snow at sunset" -o fox.mp4 --size 1920x1088 --sparse 1 --models <folder>
```

In a large clip each token looks at tens of thousands of others, most of which hardly count for it. With `--sparse`, each
group of 64 neighbouring tokens looks exactly at the groups that matter to it and at the others by their averages. The
number says how far above the mean a group's score must be to be looked at exactly, in standard deviations: were the scores
spread as a bell curve, `0` would keep half of the groups, `1` a sixth and `1.3` a tenth. Higher is faster and further from
the whole attention's clip; past 1 little time is left to gain.

It is off unless asked for, and it is an approximation: the clip is of the same scene, moves and framing, but details of it
come out differently, as with another seed, and fine texture shimmers slightly more in fast motion (docs/BENCH.md has the
measures and a blind review). The first stage, which lays the clip out, is
always whole, and so are stages of fewer than 4096 tokens, where there is nothing to gain. It goes with every mode of LTX-2.5,
`--dfr` among them.

### LoRAs of LTX-2.5

`--lora file[:strength]`, as many as wanted: each is merged into the transformer's weights as they load, for every
stage, at no cost to a step. With `--guide`, that is every one after the first.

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
(`--guide-strength`, 1 by default: they never change). The first `--lora file[:strength]` is the guide's IC-LoRA. A
LoRA trained on a guide smaller or slower than the clip says so in its file, and is given one of that size. By default
the makers' two stages run: the first at half the size with the LoRA and the guide, the second without, or with
both when `--tile` splits the picture (a window would otherwise make its own picture). `--stages 1` samples once at
the size from noise, as Refine-Details is run. 1536 x 1024, 49 frames refined in 1024 x 576 windows in 320 s
on a Quadro RTX 6000.

### LTX-2.5 from a program

`diffuse_models::ltx_pipeline::make` takes a `Request` and gives a `Clip`; `ltx_dfr::make` and `make_sound` are the other
two ways. Each takes a `Watch` (`diffuse_models::progress`), which hears how far it is and may stop it:

```rust
let mut tell = |p: Progress| {
    // p.stage: EncodeText, EncodeGuide, Load, Sample, Decode; p.done of p.total parts; within a step p.window
    if closed() { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
};
match ltx_pipeline::make(&gpu, &files, &request, threads, &mut Watch::progress(&mut tell)) {
    Err(e) if e.is::<Cancelled>() => ...,
```

To stop from another thread without waiting for a report, clone `gpu.stop` there and call `stop()`: whatever model runs
ends in the same `Cancelled` before its next piece of work, inside a load too. `gpu.stop.again()` lets the GPU be used
again. What the pipeline held of the card's memory is freed either way.

An IC-LoRA's guide may be floats (`Frames::Floats`, values from 0 to 1 of what the model sees), and `make_floats` hands the
clip's frames over as floats, one by one. `hdr::Space` converts: a scene-linear ACEScg plate goes in as
`Space::Acescg.to(Space::Acescct, &plate)` for a LoRA trained on ACEScct, and comes back the other way.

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
their exposure as the whole clip does (docs/BENCH.md). The seam keyframes of their default recipe, and this
pipeline's decode by the diffusion decoder that reads them, are not done yet.

## Many commands in one process: the worker

`diffuse worker` runs commands one after another, each read as a line of JSON on its input. It opens the card once
and keeps models on it between them: a program that makes pictures one after another pays for loading them once.

```
{"id": 1, "args": ["image", "a fox at dawn", "--model", "klein", "-o", "fox.png", "--models", "<folder>"]}
{"id": 2, "args": ["upscale", "fox.png", "-o", "fox-2x.png", "--model", "flash", "--scale", "2", "--models", "<folder>"]}
```

`args` are the words that would follow `diffuse`; `id` is any JSON value, given back. A command's lines go to the
error stream as they do alone, and its end follows there on a line of its own: `{"done": 1, "ok": true, "seconds":
1.4}`, or `{"done": 1, "ok": false, "error": "..."}`, with `"output"` for `models`, `gpu` and `version`. Everything is
on that one stream, in order: a request's lines all come before its end. The first line is `{"ready": true, "gpu":
"...", "driver": "..."}`. The worker ends when its input does. To stop a request, end the process: that frees the card.

FLUX.2 Klein (`klein`, `klein-base`: the text encoder, the transformer at each size and setting, the decoder) and both
upscalers stay on the card. When it runs short, the model used longest ago goes first; a model that does not load
beside the others is loaded again once they are gone. A Klein request with `--lora` gets a transformer of its own and
leaves the kept one as it was. The other commands drop what is kept and run as they do alone. `diffuse worker
--keep 2` keeps at most two models, to leave the card to other programs. The pictures are the
same, byte for byte, as the commands' alone. On an RTX PRO 6000 Blackwell, a 1024 x 1024 Klein picture takes 1.2 to
1.4 s once its models are on the card, against 12.8 s alone; a Flash upscale x2 of it, 3.1 s against 31.6 s. A model's
file is read once: after changing one, start a new worker.

## Linux

The same `cargo build --release` builds it on Linux (checked on Ubuntu 22.04: the binaries need glibc and the
Vulkan loader, `libvulkan1`, nothing else). NVIDIA's Vulkan driver comes with the display driver's graphics
libraries:

- On a desktop, nothing to do.
- Without a display (a server, a container, a rented GPU), the driver's usual entry (`libGLX_nvidia`) gives the loader
  nothing, and only Mesa's CPU device is left. The engine then asks through the driver's EGL library
  (`libEGL_nvidia.so.0`) itself. It never runs on a CPU device unless `DIFFUSE_GPU` names it.
- A container must have the graphics libraries mounted: `NVIDIA_DRIVER_CAPABILITIES=all` (or `graphics`), not the
  `compute,utility` of CUDA images. A host that mounts only the compute libraries leaves Vulkan without a driver; the
  same version's user-space libraries, taken from NVIDIA's installer, make up for it:

```
V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
curl -fLO https://us.download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run
sh NVIDIA-Linux-x86_64-$V.run --extract-only --target nv && cd nv
for f in libGLX_nvidia libEGL_nvidia libnvidia-glcore libnvidia-eglcore libnvidia-glsi libnvidia-glvkspirv libnvidia-gpucomp libnvidia-tls; do
  cp $f.so.$V /usr/lib/x86_64-linux-gnu/; done
ln -sf libEGL_nvidia.so.$V /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 && ldconfig
```

`diffuse gpu` (or the `probe` example) says which device the engine opens and what it offers.

## Checks and benchmarks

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

Windows and Linux. Vulkan 1.3; the fast path needs a GPU whose driver offers cooperative matrices (NVIDIA RTX 20
series and later; the fastest path NVIDIA's `VK_NV_cooperative_matrix2`).

`scripts/remote.sh` builds and runs on a GPU test machine: a workstation whose only GPU drives its display is
no place for benchmarks.

`python scripts/regress.py <machine> --build` is the regression suite: every model's check against its reference,
its speed and the command's pictures, against what was recorded on that machine. It fails on an error 2 % larger,
a pass 6 % slower or a picture not the same bit for bit (`docs/ARCHITECTURE.md`, Checking).
