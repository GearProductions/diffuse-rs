"""ComfyUI's samplers on its own Krea 2 and MOSS-Image, for `krea2_check samplers` and `moss_check samplers`: a checkout named
by COMFY, its files of the models, and the states of a prompt and of the empty one as `krea2_ref.py` or `moss_ref.py` wrote
them. Not part of the engine: it needs PyTorch.

  python walk_ref.py <krea2-turbo|krea2|moss> <transformer> <autoencoder> <states.safetensors> <picture.png> <out.safetensors>

From seeded noises, 512 x 512 in 8 steps (Krea 2 Raw: ComfyUI's cfg 4.5, the makers' guidance of 3.5 added to the
prompt's own; MOSS-Image: 3), each sampler in bf16 and again computed in f32, with the fresh noises they drew; and Euler's
steps from the picture at a strength of 0.6, a part of it kept. The picture's latents by ComfyUI's encoder too, in f32 and
in bf16. ComfyUI's MOSS-Image skips no block in either pass."""
import math, os, sys

which, model, autoencoder, given, path, out = sys.argv[1:7]
sys.argv = [sys.argv[0], "--disable-dynamic-vram"]
sys.path.insert(0, os.environ["COMFY"])
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
import comfy.k_diffusion.sampling as k
import comfy.model_management
import comfy.samplers
import comfy.sd
import comfy.utils

SIDE, STEPS, SEEDS, dev = 32, 8, 3, "cuda"
bf16, f32 = torch.bfloat16, torch.float32
given, moss = load_file(given), which == "moss"
if moss:
    # 128 channels of 16-pixel squares.
    shift, cfg, shape = 5.0, 3.0, (1, 128, SIDE, SIDE)
    states = [given["exact.1"].to(bf16).float(), given["exact.0"].to(bf16).float()]
    tokens = lambda t: t.reshape(128, SIDE * SIDE).T
    channels = lambda t: t.T.reshape(shape)
else:
    # 16 channels of 8-pixel squares, 2 x 2 a token, each channel's four in turn.
    mu = 1.15 if which == "krea2-turbo" else 0.5 + (SIDE * SIDE - 256) * 0.65 / 6144
    shift, cfg, shape = math.exp(mu), 4.5 if which == "krea2" else 1.0, (1, 16, 1, 2 * SIDE, 2 * SIDE)
    states = [torch.stack([given[f"{start}states.{n}"].float() for n in range(12)], 1).flatten(1) for start in ["", "empty."]]
    tokens = lambda t: t.reshape(16, SIDE, 2, SIDE, 2).permute(1, 3, 0, 2, 4).reshape(SIDE * SIDE, 64)
    channels = lambda t: t.reshape(SIDE, SIDE, 16, 2, 2).permute(2, 0, 3, 1, 4).reshape(shape)
latent = 128 if moss else 64
level = lambda u: shift * u / (1 + (shift - 1) * u)
schedule = lambda n: torch.tensor([level(1 - i / n) for i in range(n + 1)], dtype=torch.float64)
sigmas, late = schedule(STEPS), schedule(int(STEPS / 0.6))[-(STEPS + 1):]
drawn = lambda generator: torch.randn(SIDE * SIDE, latent, generator=generator)
# Kept outside the middle, half at its edge.
fine = shape[-1] // 16
mask = torch.zeros(shape[-2:])
mask[3 * fine:13 * fine, 3 * fine:13 * fine], mask[4 * fine:12 * fine, 4 * fine:12 * fine] = 0.5, 1.0
picture = torch.from_numpy(np.array(Image.open(path).convert("RGB").resize((16 * SIDE, 16 * SIDE), Image.LANCZOS)))
saved = {"side": torch.tensor([SIDE], dtype=torch.int32), "sigmas": sigmas, "kept.sigmas": late, "picture": picture}
saved["kept.mask"] = tokens(mask.expand(shape))
for seed in range(SEEDS):
    saved[f"{seed}.noise"] = drawn(torch.Generator().manual_seed(seed + 40))

encoded = {}
for dtype, kind in [(f32, ""), (bf16, ".bf16")]:
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(autoencoder), dtype=dtype)
    encoded[kind] = vae.encode(picture[None].float() / 255.0).float().cpu().reshape(shape)
    del vae
comfy.model_management.unload_all_models()

ways = {"euler": (k.sample_euler, False), "euler-ancestral": (k.sample_euler_ancestral_RF, True), "lcm": (k.sample_lcm, True),
        "er-sde": (k.sample_er_sde, True), "res-2m": (k.sample_res_multistep, False), "kept": (k.sample_euler, False)}
for dtype, kind in [(bf16, "out"), (f32, "exact")]:
    # (Krea 2 in f32 is 52 GB: ComfyUI holds on the card what fits and brings the rest in as each pass needs it.)
    patcher = comfy.sd.load_diffusion_model(model, model_options={"dtype": dtype})
    into = lambda t: patcher.model.process_latent_in(t).float()
    for name, latents in encoded.items():
        saved[f"kept.latents{name}"] = tokens(into(latents))
    for seed in range(SEEDS):
        for name, (function, draws) in ways.items():
            generator, count = torch.Generator().manual_seed(1000 * seed + len(name) + 7), [0]

            def fresh(sigma, sigma_next):
                noise = drawn(generator)
                saved[f"{seed}.{name}.noise.{count[0]}"] = noise
                count[0] += 1
                return channels(noise).to(dev)

            guider = comfy.samplers.CFGGuider(patcher)
            guider.inner_set_conds({c: [[s[None].float(), {}]] for c, s in zip(["positive", "negative"], states)})
            guider.set_cfg(cfg)
            levels, noise = (late if name == "kept" else sigmas).float(), channels(saved[f"{seed}.noise"])
            if name == "er-sde":
                levels[0] = 1 - 1e-4  # (what the engine calls pure noise)
                noise = noise / levels[0].item()
            # (An empty latent, which the model's own scaling leaves empty.)
            start = encoded[""] if name == "kept" else patcher.model.process_latent_out(torch.zeros(shape))
            more = {"denoise_mask": mask[None, None]} if name == "kept" else {}
            sampler = comfy.samplers.KSAMPLER(function, extra_options={"noise_sampler": fresh} if draws else {})
            result = guider.sample(noise, start, sampler, levels, disable_pbar=True, seed=1, **more)
            saved[f"{seed}.{name}.{kind}"] = tokens(into(result.cpu()))
            print(kind, seed, name, f"{saved[f'{seed}.{name}.{kind}'].square().mean().sqrt():.4f}", flush=True)
    del patcher, guider
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
save_file({n: t.contiguous().clone() for n, t in saved.items()}, out)
print("written to", out, flush=True)
os._exit(0)  # (its own hooks fail as Python ends)
