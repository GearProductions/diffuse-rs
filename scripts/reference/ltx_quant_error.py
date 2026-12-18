"""How far 8-bit weights move LTX-2.5's layers: for a sample of the transformer's linear layers, the relative rms
difference of W x and Q(W) x over random inputs (rows of unit normals), for Q = codes of a row over its largest
magnitude (diffuse-rs' `pack_int8`), and for codes over groups of 128 and 32 numbers of a row; with the same for bf16
inputs rounded (what a bf16 product's own rounding of its input costs) for scale. CPU only.

python ltx_quant_error.py <transformer.safetensors> [blocks, e.g. 0,24,47]
"""
import sys

import torch
from safetensors import safe_open

path = sys.argv[1]
blocks = [int(b) for b in (sys.argv[2] if len(sys.argv) > 2 else "0,12,24,36,47").split(",")]
names = ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn2.to_q", "attn2.to_out.0", "ff.net.0.proj", "ff.net.2",
         "audio_attn1.to_q", "audio_attn1.to_out.0", "audio_ff.net.0.proj", "audio_ff.net.2", "audio_to_video_attn.to_q",
         "video_to_audio_attn.to_k"]
torch.manual_seed(0)


def codes(w, group):
    rows, k = w.shape
    g = w.reshape(rows, k // group, group)
    scale = g.abs().amax(dim=2, keepdim=True) / 127
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(g / scale), -127, 127)
    return (q * scale).reshape(rows, k)


with safe_open(path, "pt") as f:
    print(f"{'layer':<44} {'max/rms':>8} {'row':>8} {'g128':>8} {'g32':>8} {'bf16 x':>8}")
    for b in blocks:
        for n in names:
            key = f"model.diffusion_model.transformer_blocks.{b}.{n}.weight"
            w = f.get_tensor(key).float()
            x = torch.randn(w.shape[1], 256)
            y = w @ x
            rms = y.pow(2).mean().sqrt()
            err = lambda yy: ((yy - y).pow(2).mean().sqrt() / rms).item()
            ratio = (w.abs().amax(dim=1) / w.pow(2).mean(dim=1).sqrt()).mean().item()
            xb = x.to(torch.bfloat16).float()
            print(f"{b:>2} {n:<41} {ratio:>8.1f} {err(codes(w, w.shape[1]) @ x):>8.5f} {err(codes(w, 128) @ x):>8.5f} "
                  f"{err(codes(w, 32) @ x):>8.5f} {err(w @ xb):>8.5f}", flush=True)
