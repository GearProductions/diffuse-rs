# One pass of a diffusion model as ComfyUI runs it, timed and broken down by kind of GPU kernel (PyTorch's profiler):
# where ComfyUI's time goes, to set beside the engine's (`klein_pass --kinds`). The model is loaded by ComfyUI's own
# loader in the type it picks for the card, from a checkout of ComfyUI, imported alone (a portable ComfyUI's Python
# would import its own ComfyUI folder first: that path is dropped). Run with -s -B. Not part of the engine.
#   python -s -B comfy_profile.py <comfyui folder> <diffusion model file> <side in latent tokens> <text tokens> [reps]
import os, sys
from pathlib import Path

home = str(Path(sys.argv[1]).resolve())
model_path, side, text = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
reps = int(sys.argv[5]) if len(sys.argv) > 5 else 5
# (COMFY_BENCH_PATH, as for comfy_bench.py: packages the checkout needs newer than the Python's own.)
extra = [p for p in os.environ.get("COMFY_BENCH_PATH", "").split(os.pathsep) if p]
sys.path = [home] + extra + [p for p in sys.path if not p.rstrip("\\/").lower().endswith("comfyui")]
sys.argv = [sys.argv[0]]
os.chdir(home)
import torch
import comfy.sd, comfy.model_management

patcher = comfy.sd.load_diffusion_model(model_path)
comfy.model_management.load_models_gpu([patcher], force_full_load=True)
model = patcher.model
net = model.diffusion_model
dtype = model.get_dtype()
dev = comfy.model_management.get_torch_device()
channels = net.img_in.in_features // (net.patch_size ** 2)
width = net.txt_in.in_features
print(f"{type(net).__name__}: {dtype}, {channels} latent channels, text width {width}, attention {comfy.model_management.xformers_enabled() and 'xformers' or 'pytorch'}")
torch.manual_seed(0)
x = torch.randn(1, channels, side * net.patch_size, side * net.patch_size, device=dev, dtype=dtype)
context = torch.randn(1, text, width, device=dev, dtype=dtype)
t = torch.tensor([0.5], device=dev, dtype=dtype)


def one():
    with torch.inference_mode():
        return net(x, t, context=context, transformer_options={})


for _ in range(3):
    one()
torch.cuda.synchronize()
times = []
for _ in range(reps):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    one()
    end.record()
    torch.cuda.synchronize()
    times.append(start.elapsed_time(end))
times.sort()
print(f"a pass: {times[len(times) // 2]:.1f} ms (median of {reps}; least {times[0]:.1f})")

from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    one()
    torch.cuda.synchronize()
kinds = {}
for event in prof.key_averages():
    us = event.device_time_total if hasattr(event, "device_time_total") else event.cuda_time_total
    if us <= 0:
        continue
    name = event.key.lower()
    if any(k in name for k in ("fmha", "attention", "flash", "attn")):
        kind = "attention"
    elif any(k in name for k in ("gemm", "xmma", "cutlass", "s16816", "s1688", "h1688", "h16816", "matmul", "sm75", "sm80", "sm90", "ampere", "turing")):
        kind = "products"
    else:
        kind = "other"
    total, names = kinds.get(kind, (0.0, {}))
    names[event.key[:90]] = names.get(event.key[:90], 0.0) + us
    kinds[kind] = (total + us, names)
whole = sum(v[0] for v in kinds.values())
print(f"by kind ({whole / 1000:.1f} ms of kernels):")
for kind, (us, names) in sorted(kinds.items(), key=lambda kv: -kv[1][0]):
    print(f"  {kind:<10}{us / 1000:8.1f} ms {100 * us / whole:5.1f} %")
    for name, n_us in sorted(names.items(), key=lambda kv: -kv[1])[:4]:
        print(f"      {n_us / 1000:7.1f} ms  {name}")
