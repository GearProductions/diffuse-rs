"""A reference for Qwen-Image-Edit (2509, 2511) from diffusers' own classes (QwenImageTransformer2DModel), for the
qwen_check example to compare with. Not part of the engine: it needs PyTorch, diffusers and safetensors.

  python qwen_edit_ref.py pass <transformer folder> <out.safetensors> [rows] [cols] [text] [sigma]

`pass`: one pass of the transformer in bf16 (its blocks streamed from the CPU: the model is larger than the card)
on seeded inputs: the noise's tokens and a picture's (rows x cols each, 64 numbers a token), a prompt's states
(text x 3584), the timestep as the pipeline hands it over. Saved: the inputs, `velocity` (the noise's tokens), the
timestep's vector `temb`, block 0's `mod.0.img` and `mod.0.txt` and the output's `mod.out`.
"""
import sys
import time

import torch
from diffusers import QwenImageTransformer2DModel
from safetensors.torch import save_file

mode, folder, out = sys.argv[1:4]
rows, cols, text = (int(v) for v in (sys.argv[4:7] + ["32", "32", "200"][len(sys.argv[4:7]):]))
sigma = float(sys.argv[7]) if len(sys.argv) > 7 else 0.6
dev, bf16 = torch.device("cuda"), torch.bfloat16
assert mode == "pass", mode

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
