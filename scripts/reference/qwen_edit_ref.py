"""A reference for Qwen-Image-Edit (2509, 2511) from diffusers' own classes (QwenImageTransformer2DModel), for the
qwen_check example to compare with. Not part of the engine: it needs PyTorch, diffusers and safetensors.

  python qwen_edit_ref.py pass <transformer folder> <out.safetensors> [rows] [cols] [text] [sigma]
  python qwen_edit_ref.py vae <vae folder> <out.safetensors> [height] [width]
  python qwen_edit_ref.py text <model folder> <out.safetensors> <picture> <prompt>
  python qwen_edit_ref.py text32 <model folder> <out.safetensors> <text.safetensors>
  python qwen_edit_ref.py edit <model folder> <out.safetensors> <picture> <prompt> [steps] [size]
  python qwen_edit_ref.py step <model folder> <out.safetensors> <edit.safetensors> [steps] [size] [transformer folder]
  python qwen_edit_ref.py step32 <transformer folder> <out.safetensors> <step.safetensors>
  python qwen_edit_ref.py pictures <model folder> <out.safetensors> <picture> <second picture> <prompt>

`pass`: one pass of the transformer in bf16 (its blocks streamed from the CPU: the model is larger than the card)
on seeded inputs: the noise's tokens and a picture's (rows x cols each, 64 numbers a token), a prompt's states
(text x 3584), the timestep as the pipeline hands it over. Saved: the inputs, `velocity` (the noise's tokens), the
timestep's vector `temb`, block 0's `mod.0.img` and `mod.0.txt` and the output's `mod.out`.

`vae`: a picture made of waves and edges (height x width, -1 to 1) encoded in bf16, the mode of its latents
normalised and packed as the pipeline packs them (`tokens`), and those tokens decoded (`decoded`, cut to -1..1).

`text`: the picture (its top 1024 x 680, as `rgb`) and the prompt read as `QwenImageEditPlusPipeline` reads them:
the picture resized to the condition's size, the processor's `input_ids` and `pixel_values`, the vision tower's
`merged` patches, and the text encoder's last states with the picture's tokens placed on three axes (`states`, the
model's way: `mm_token_type_ids` given) and on one (`states_1d`: what the pipeline gets from transformers 5, which
does not place them when it is not given those ids).

`edit`: `QwenImageEditPlusPipeline` itself on the picture's top 1024 x 680 (`rgb`), the negative prompt " " and true
CFG of 4, `steps` steps (4) to a result of `size` x `size` (512): the prompts read first (the text encoder told the
picture's tokens' places on three axes, as the model was released), then the sampling from seeded noise (`noise`),
the transformer streamed from the CPU. Saved: the prompts' states (`context`, `negative`), the noise levels
(`sigmas`), the latents the sampling ends with (`latents`) and the result (`result`, 8-bit).

`step`: the same pipeline on what `edit` saved (its picture, prompt states and noise), stopped after the first
step's two passes, which it saves as `pass` does (the conditional one's inputs and output, and `context.neg`,
`velocity.neg` for the negative), with the picture's own token grid in `shape`; with another transformer's folder
(2509's), that one.

`step32`: the two passes `step` saved, again in float32 (the weights as published, widened; a block at a time on the
card): `velocity` and `velocity.neg`.

`pictures`: an edit's two pictures, in bf16 and in float32 (`.exact`). The prompt read with both (`rgb.0`, `rgb.1`: the
processor's `input_ids`, the last states past the template's first 64 tokens, the float32 ones on the CPU), and one
pass on seeded tokens of a 32 x 32 image, a 20 x 28 and a 36 x 16 picture (`velocity`).

`text32`: the same inputs (a `text` run's file) through the text encoder in float32 on the CPU: `states`, what bf16's
rounding is measured against.
"""
import sys
import time

import torch
from diffusers import QwenImageTransformer2DModel
from safetensors.torch import save_file

mode, folder, out = sys.argv[1:4]
dev, bf16 = torch.device("cuda"), torch.bfloat16
assert mode in ("pass", "vae", "text", "text32", "edit", "step", "step32", "pictures"), mode

if mode == "pictures":
    import math
    import numpy as np
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    images = [Image.open(path).convert("RGB") for path in sys.argv[4:6]]
    saved = {f"rgb.{i}": torch.from_numpy(np.asarray(image).copy()) for i, image in enumerate(images)}
    conditions = []
    for image in images:
        ratio = image.size[0] / image.size[1]
        w = math.sqrt(384 * 384 * ratio)
        conditions.append(image.resize((round(w / 32) * 32, round(w / ratio / 32) * 32), resample=Image.LANCZOS))
    system = "Describe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate."
    seen = "".join(f"Picture {i}: <|vision_start|><|image_pad|><|vision_end|>" for i in (1, 2))
    text = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{seen}{sys.argv[6]}<|im_end|>\n<|im_start|>assistant\n"
    inputs = AutoProcessor.from_pretrained(f"{folder}/processor")(text=[text], images=conditions, padding=True, return_tensors="pt")
    saved["input_ids"] = inputs["input_ids"][0].contiguous()
    n, sizes, sigma = 32 * 32, [(20, 28), (36, 16)], 0.6
    generator = torch.Generator().manual_seed(2027)
    tokens = torch.randn(1, n + sum(h * w for h, w in sizes), 64, generator=generator).to(bf16)
    context = (4.0 * torch.randn(1, 200, 3584, generator=generator)).to(bf16)
    saved |= {"latents": tokens[0].contiguous(), "context": context[0].contiguous(), "sigma": torch.tensor([sigma])}
    for kind, dtype, where in [("", bf16, dev), (".exact", torch.float32, torch.device("cpu"))]:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(f"{folder}/text_encoder", torch_dtype=dtype).to(where).eval()
        with torch.inference_mode():
            states = model(**inputs.to(where), output_hidden_states=True).hidden_states[-1][0]
        saved[f"states{kind}"] = states[64:].float().cpu().contiguous()
        del model
        torch.cuda.empty_cache()
        print("the prompt read", kind, flush=True)
    for kind, dtype in [("", bf16), (".exact", torch.float32)]:
        model = QwenImageTransformer2DModel.from_pretrained(f"{folder}/transformer", torch_dtype=dtype).eval()
        model.enable_group_offload(onload_device=dev, offload_device=torch.device("cpu"), offload_type="block_level", num_blocks_per_group=1)
        with torch.inference_mode():
            velocity = model(
                hidden_states=tokens.to(dev, dtype), encoder_hidden_states=context.to(dev, dtype), encoder_hidden_states_mask=None,
                timestep=torch.tensor([sigma * 1000.0]).to(bf16).to(dev, dtype) / 1000,
                img_shapes=[[(1, 32, 32)] + [(1, h, w) for h, w in sizes]], return_dict=False,
            )[0]
        saved[f"velocity{kind}"] = velocity[0, :n].float().cpu().contiguous()
        del model
        torch.cuda.empty_cache()
        print("a pass", kind, flush=True)
    save_file(saved, out)
    sys.exit(0)

if mode == "step32":
    from safetensors import safe_open
    from diffusers import QwenImageTransformer2DModel

    with safe_open(sys.argv[4], "pt") as f:
        saved = {name: f.get_tensor(name) for name in f.keys()}
    shape = [int(v) for v in saved["shape"].tolist()]
    model = QwenImageTransformer2DModel.from_pretrained(folder, torch_dtype=bf16)
    model.eval()
    blocks = model.transformer_blocks
    model.transformer_blocks = torch.nn.ModuleList()
    model.to(dev, torch.float32)
    model.transformer_blocks = blocks

    def onto(module, args):
        module.to(dev, torch.float32)

    def back(module, args, output):
        module.to("cpu", bf16)

    for block in blocks:
        block.register_forward_pre_hook(onto)
        block.register_forward_hook(back)
    hidden = torch.cat([saved["noise"], saved["picture"]]).float()[None].to(dev)
    shapes = [[(1, shape[0], shape[1]), (1, shape[3], shape[4])]]
    result = {}
    start = time.time()
    with torch.inference_mode():
        for name, context in (("velocity", "context"), ("velocity.neg", "context.neg")):
            out_ = model(hidden_states=hidden, encoder_hidden_states=saved[context].float()[None].to(dev),
                         timestep=saved["sigma"].float().to(dev), img_shapes=shapes, return_dict=False)[0]
            result[name] = out_[0, : shape[0] * shape[1]].float().cpu().contiguous()
    print(f"two passes in float32: {time.time() - start:.0f} s")
    save_file(result, out)
    sys.exit(0)

if mode == "step":
    from safetensors import safe_open
    from PIL import Image
    from diffusers import QwenImageEditPlusPipeline

    saved = {}
    with safe_open(sys.argv[4], "pt") as f:
        for name in ("rgb", "context", "negative", "noise"):
            saved[name] = f.get_tensor(name)
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    side = int(sys.argv[6]) if len(sys.argv) > 6 else 512
    image = Image.fromarray(saved["rgb"].numpy())
    extra = {}
    if len(sys.argv) > 7:
        from diffusers import QwenImageTransformer2DModel
        extra["transformer"] = QwenImageTransformer2DModel.from_pretrained(sys.argv[7], torch_dtype=bf16)
    pipe = QwenImageEditPlusPipeline.from_pretrained(folder, text_encoder=None, torch_dtype=bf16, **extra)
    pipe.vae.to(dev)
    pipe.transformer.enable_group_offload(onload_device=dev, offload_device=torch.device("cpu"), offload_type="block_level", num_blocks_per_group=1)
    calls = []

    class Enough(Exception):
        pass

    def seen(module, args, kwargs, output):
        calls.append((kwargs["hidden_states"].cpu(), kwargs["timestep"].float().cpu(), kwargs["encoder_hidden_states"].cpu(), output[0].cpu(), kwargs["img_shapes"]))
        if len(calls) == 2:
            raise Enough()

    pipe.transformer.register_forward_hook(seen, with_kwargs=True)
    noise_tokens = (side // 16) ** 2
    start = time.time()
    try:
        with torch.inference_mode():
            pipe(
                image=[image], prompt=None, prompt_embeds=saved["context"][None].to(bf16).to(dev),
                negative_prompt_embeds=saved["negative"][None].to(bf16).to(dev), true_cfg_scale=4.0,
                num_inference_steps=steps, height=side, width=side, latents=saved["noise"][None].to(bf16).to(dev),
                guidance_scale=None,
            )
    except Enough:
        pass
    print(f"the first step: {time.time() - start:.0f} s; shapes {calls[0][4]}")
    (hidden, timestep, context, velocity, shapes), (_, _, negative, velocity_neg, _) = calls
    picture = shapes[0][1]
    text = context.shape[1]
    save_file({
        "noise": hidden[0, :noise_tokens].contiguous(),
        "picture": hidden[0, noise_tokens:].contiguous(),
        "context": context[0].contiguous(),
        "context.neg": negative[0].contiguous(),
        "velocity": velocity[0, :noise_tokens].float().contiguous(),
        "velocity.neg": velocity_neg[0, :noise_tokens].float().contiguous(),
        "sigma": timestep[:1].contiguous(),
        "shape": torch.tensor([side // 16, side // 16, text, picture[1], picture[2], negative.shape[1]], dtype=torch.float32),
    }, out)
    sys.exit(0)

if mode == "edit":
    import gc
    import numpy as np
    from PIL import Image
    from diffusers import QwenImageEditPlusPipeline

    picture_path, prompt = sys.argv[4], sys.argv[5]
    steps = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    side = int(sys.argv[7]) if len(sys.argv) > 7 else 512
    image = Image.open(picture_path).convert("RGB").crop((0, 0, 1024, 680))
    start = time.time()
    pipe = QwenImageEditPlusPipeline.from_pretrained(folder, transformer=None, torch_dtype=bf16)
    encoder = pipe.text_encoder.to(dev)
    forward = encoder.forward
    def placed(*args, **kwargs):
        ids = kwargs.get("input_ids")
        if ids is not None and kwargs.get("mm_token_type_ids") is None:
            kwargs["mm_token_type_ids"] = (ids == 151655).int()
        encoder.model.rope_deltas = None
        return forward(*args, **kwargs)
    encoder.forward = placed
    w, h = image.size
    import math
    cw = math.sqrt(384 * 384 * w / h)
    ch = cw / (w / h)
    cw, ch = round(cw / 32) * 32, round(ch / 32) * 32
    condition = pipe.image_processor.resize(image, ch, cw)
    with torch.inference_mode():
        context, context_mask = pipe.encode_prompt(image=[condition], prompt=prompt, device=dev)
        negative, negative_mask = pipe.encode_prompt(image=[condition], prompt=" ", device=dev)
    del pipe, encoder
    gc.collect()
    torch.cuda.empty_cache()
    print(f"the prompts: {time.time() - start:.0f} s")
    pipe = QwenImageEditPlusPipeline.from_pretrained(folder, text_encoder=None, torch_dtype=bf16)
    pipe.vae.to(dev)
    pipe.transformer.enable_group_offload(onload_device=dev, offload_device=torch.device("cpu"), offload_type="block_level", num_blocks_per_group=1)
    tokens = (side // 16) ** 2
    noise = torch.randn(1, tokens, 64, generator=torch.Generator().manual_seed(42)).to(bf16)
    ended = {}
    def keep_latents(pipeline, i, t, kwargs):
        ended["latents"] = kwargs["latents"].float().cpu()
        return {}
    start = time.time()
    with torch.inference_mode():
        result = pipe(
            image=[image], prompt=None, prompt_embeds=context, prompt_embeds_mask=context_mask,
            negative_prompt_embeds=negative, negative_prompt_embeds_mask=negative_mask, true_cfg_scale=4.0,
            num_inference_steps=steps, height=side, width=side, latents=noise.to(dev), guidance_scale=None,
            callback_on_step_end=keep_latents, callback_on_step_end_tensor_inputs=["latents"],
        ).images[0]
    print(f"the sampling: {time.time() - start:.0f} s")
    save_file({
        "rgb": torch.from_numpy(np.asarray(image).copy()),
        "context": context[0].float().cpu().contiguous(),
        "negative": negative[0].float().cpu().contiguous(),
        "noise": noise[0].float().contiguous(),
        "sigmas": pipe.scheduler.sigmas.float().cpu().contiguous(),
        "latents": ended["latents"][0].contiguous(),
        "result": torch.from_numpy(np.asarray(result).copy()),
    }, out)
    sys.exit(0)

if mode == "text32":
    from safetensors.torch import load_file
    from transformers import Qwen2_5_VLForConditionalGeneration

    given = load_file(sys.argv[4])
    ids = given["input_ids"][None]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(f"{folder}/text_encoder", torch_dtype=torch.float32).eval()
    torch.set_num_threads(max(1, (torch.get_num_threads())))
    start = time.time()
    with torch.inference_mode():
        states = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            pixel_values=given["pixel_values"],
            image_grid_thw=given["grid"][None],
            mm_token_type_ids=(ids == 151655).int(),
            output_hidden_states=True,
        ).hidden_states[-1][0]
    print(f"float32 on the CPU: {time.time() - start:.0f} s")
    save_file({"states": states.contiguous()}, out)
    sys.exit(0)

if mode == "text":
    import math
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    picture_path, prompt = sys.argv[4], sys.argv[5]
    image = Image.open(picture_path).convert("RGB").crop((0, 0, 1024, 680))
    w, h = image.size
    cw = math.sqrt(384 * 384 * w / h)
    ch = cw / (w / h)
    cw, ch = round(cw / 32) * 32, round(ch / 32) * 32
    condition = image.resize((cw, ch), resample=Image.LANCZOS)
    template = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    text = template.format("Picture 1: <|vision_start|><|image_pad|><|vision_end|>" + prompt)
    processor = AutoProcessor.from_pretrained(f"{folder}/processor")
    inputs = processor(text=[text], images=[condition], padding=True, return_tensors="pt").to(dev)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(f"{folder}/text_encoder", torch_dtype=bf16).to(dev).eval()
    seen = {}
    def keep(name):
        def hook(module, args, output):
            output = output[0] if isinstance(output, tuple) else output
            seen.setdefault(name, output.detach().float().cpu().contiguous())
        return hook
    visual = model.model.visual
    visual.patch_embed.register_forward_hook(keep("vision.patches"))
    for n in (0, 1, 6, 7, 8, 31):
        visual.blocks[n].register_forward_hook(keep(f"vision.block.{n}"))
    with torch.inference_mode():
        merged = model.model.visual(inputs["pixel_values"].to(bf16), grid_thw=inputs["image_grid_thw"]).pooler_output
        common = dict(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], pixel_values=inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"], output_hidden_states=True)
        states = model(**common, mm_token_type_ids=inputs["mm_token_type_ids"]).hidden_states[-1][0]
        model.model.rope_deltas = None
        states_1d = model(**common).hidden_states[-1][0]
    # The same tower in floats: how far bf16's rounding alone takes the reference.
    import copy
    tower = copy.deepcopy(visual).float()
    for module in tower.modules():
        module._forward_hooks.clear()
    for n in (8, 31):
        tower.blocks[n].register_forward_hook(keep(f"vision.block.{n}.f32"))
    with torch.inference_mode():
        seen["merged.f32"] = tower(inputs["pixel_values"].float(), grid_thw=inputs["image_grid_thw"]).pooler_output.float().cpu().contiguous()
    del tower
    import numpy as np
    save_file({
        "rgb": torch.from_numpy(np.asarray(image).copy()),
        "condition": torch.from_numpy(np.asarray(condition).copy()),
        "input_ids": inputs["input_ids"][0].cpu().contiguous(),
        "pixel_values": inputs["pixel_values"].float().cpu().contiguous(),
        "grid": inputs["image_grid_thw"][0].cpu().contiguous(),
        "merged": merged.float().cpu().contiguous(),
        "states": states.float().cpu().contiguous(),
        "states_1d": states_1d.float().cpu().contiguous(),
        **seen,
    }, out)
    print("tokens", inputs["input_ids"].shape[1], "grid", inputs["image_grid_thw"].tolist(), "condition", cw, ch)
    sys.exit(0)

if mode == "vae":
    from diffusers import AutoencoderKLQwenImage

    height, width = (int(v) for v in (sys.argv[4:6] + ["384", "512"][len(sys.argv[4:6]):]))
    vae = AutoencoderKLQwenImage.from_pretrained(folder, torch_dtype=bf16).to(dev).eval()
    y, x = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    picture = torch.stack([
        torch.sin(9 * x + 4 * y),
        torch.cos(13 * x * y + 2) * (x > 0.4).float(),
        torch.sign(torch.sin(20 * y)) * 0.6 + 0.3 * torch.sin(31 * x),
    ], dim=-1)
    picture = (picture + 0.15 * torch.randn(height, width, 3, generator=torch.Generator().manual_seed(7))).clamp(-1, 1)
    mean = torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, 16, 1, 1, 1)
    with torch.inference_mode():
        given = picture.permute(2, 0, 1)[None, :, None].to(dev, bf16)
        latents = vae.encode(given).latent_dist.mode().float().cpu()
        normed = (latents - mean) / std
        # (The pipeline's packing: each channel's 2 x 2 pixels in turn, tokens row after row.)
        c, h, w = 16, height // 8, width // 8
        tokens = normed.view(c, h // 2, 2, w // 2, 2).permute(1, 3, 0, 2, 4).reshape(-1, 4 * c)
        z = (normed * std + mean).to(dev, bf16)
        decoded = vae.decode(z, return_dict=False)[0][0, :, 0].float().clamp(-1, 1).permute(1, 2, 0).cpu()
    save_file({"picture": picture.contiguous(), "tokens": tokens.contiguous(), "decoded": decoded.contiguous()}, out)
    sys.exit(0)

rows, cols, text = (int(v) for v in (sys.argv[4:7] + ["32", "32", "200"][len(sys.argv[4:7]):]))
sigma = float(sys.argv[7]) if len(sys.argv) > 7 else 0.6

model = QwenImageTransformer2DModel.from_pretrained(folder, torch_dtype=bf16).eval()
model.enable_group_offload(onload_device=dev, offload_device=torch.device("cpu"), offload_type="block_level", num_blocks_per_group=1)
gen = torch.Generator().manual_seed(2026)
n = rows * cols
noise = torch.randn(1, n, 64, generator=gen).to(bf16)
picture = torch.randn(1, n, 64, generator=gen).to(bf16)
context = (4.0 * torch.randn(1, text, 3584, generator=gen)).to(bf16)
# (The pipeline: the scheduler's timestep, sigma x 1000, in the latents' type, over 1000.)
timestep = torch.tensor([sigma * 1000.0]).to(bf16) / 1000

saved = {}
def keep(name):
    def hook(module, args, output):
        saved[name] = output.detach().float().cpu().contiguous()
    return hook

model.time_text_embed.register_forward_hook(keep("temb"))
model.transformer_blocks[0].img_mod.register_forward_hook(keep("mod.0.img"))
model.transformer_blocks[0].txt_mod.register_forward_hook(keep("mod.0.txt"))
model.norm_out.linear.register_forward_hook(keep("mod.out"))
with torch.inference_mode():
    start = time.time()
    result = model(
        hidden_states=torch.cat([noise, picture], dim=1).to(dev),
        encoder_hidden_states=context.to(dev),
        encoder_hidden_states_mask=None,
        timestep=timestep.to(dev),
        img_shapes=[[(1, rows, cols), (1, rows, cols)]],
        return_dict=False,
    )[0]
    torch.cuda.synchronize()
    print(f"a pass: {time.time() - start:.1f} s (streamed); zero_cond_t {model.config.zero_cond_t}")
saved.update({
    "noise": noise[0].contiguous(), "picture": picture[0].contiguous(), "context": context[0].contiguous(),
    "sigma": torch.tensor([sigma]), "shape": torch.tensor([rows, cols, text]),
    "velocity": result[0, :n].to(bf16).cpu().contiguous(),
})
save_file(saved, out)
