# ComfyUI's samplers on FLUX.2 Klein 4B, for `sampler_check`: its own model, sampling functions and guider.
#
#   python sampler_ref.py <ComfyUI folder, or packages;ComfyUI> <the distilled transformer> <klein_sample's reference> <out.safetensors>
#
# The prompt's states, the noise and the noise levels are those of the reference `klein_sample.py` wrote. Each sampler
# is run in bf16 and in f32 from the same noises, which are written too, for that start and SEEDS - 1 others (four steps
# make so much of a rounding that one start says little). `res-2s` is ComfyUI's `sample_seeds_2` without
# fresh noise, its second call halfway and weighed by phi 2, on the logarithms of the noise levels as `res_multistep`
# (its own functions use those of the picture's ratio to the noise, which pure noise has none of).
import itertools
import os
import sys

comfy, model, given, out = sys.argv[1:5]
sys.argv = [sys.argv[0], "--disable-dynamic-vram"]
for folder in reversed(comfy.split(";")):
    sys.path.insert(0, folder)
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import comfy.k_diffusion.sampling as k
import comfy.model_management
import comfy.samplers
import comfy.sd

with safe_open(given, "pt") as f:
    meta = f.metadata()
ref = load_file(given)
side = int(meta["side"])
sigmas = ref["timesteps"].double()
context = ref["ctx"].reshape(1, 512, -1)
picture = lambda t: t.reshape(1, side, side, 128).permute(0, 3, 1, 2)
tokens = lambda t: t.permute(0, 2, 3, 1).reshape(side * side, 128)


def res_2s(model, x, sigmas, extra_args=None, callback=None, disable=None):
    kept = k.sigma_to_half_log_snr, k.half_log_snr_to_sigma, k.offset_first_sigma_for_snr
    k.sigma_to_half_log_snr = lambda s, model_sampling: s.log().neg()
    k.half_log_snr_to_sigma = lambda l, model_sampling: l.neg().exp()
    k.offset_first_sigma_for_snr = lambda s, model_sampling, percent_offset=0: s
    try:
        return k.sample_seeds_2(model, x, sigmas, extra_args, callback, disable, eta=0.0, s_noise=0.0, r=0.5, solver_type="phi_2")
    finally:
        k.sigma_to_half_log_snr, k.half_log_snr_to_sigma, k.offset_first_sigma_for_snr = kept


SEEDS = 6
samplers = {
    "euler": (k.sample_euler, False),
    "euler-ancestral": (k.sample_euler_ancestral_RF, True),
    "lcm": (k.sample_lcm, True),
    "er-sde": (k.sample_er_sde, True),
    "res-2s": (res_2s, False),
    "res-2m": (k.sample_res_multistep, False),
}
written = {"context": ref["ctx"].contiguous(), "sigmas": sigmas}
for seed in range(SEEDS):
    drawn = torch.randn(side * side, 128, generator=torch.Generator().manual_seed(seed))
    written[f"{seed}.noise"] = drawn if seed else ref["noise"].float().reshape(side * side, 128)
for dtype, kind in [(torch.bfloat16, "out"), (torch.float32, "exact")]:
    patcher = comfy.sd.load_diffusion_model(model, model_options={"dtype": dtype})
    for seed, (name, (function, draws)) in itertools.product(range(SEEDS), samplers.items()):
        generator, count = torch.Generator().manual_seed(1000 * seed + len(name) + 7), 0

        def fresh(sigma, sigma_next):
            global count
            drawn = torch.randn(side * side, 128, generator=generator)
            written[f"{seed}.{name}.noise.{count}"] = drawn
            count += 1
            return picture(drawn).to("cuda")

        guider = comfy.samplers.CFGGuider(patcher)
        guider.inner_set_conds({"positive": [[context.float(), {}]]})
        guider.set_cfg(1.0)
        levels = sigmas.float()
        if name == "er-sde":
            levels[0] = min(levels[0].item(), 1 - 1e-4)  # (what the engine calls pure noise; ComfyUI's differs by its shift)
        sampler = comfy.samplers.KSAMPLER(function, extra_options={"noise_sampler": fresh} if draws else {})
        noise = picture(written[f"{seed}.noise"])
        # (The first level's share of the picture, none here, is taken from an empty latent.)
        start = noise / (levels[0].item() if name == "er-sde" else 1.0)
        latents = guider.sample(start, torch.zeros_like(noise), sampler, levels, disable_pbar=True, seed=1)
        latents = patcher.model.process_latent_in(latents) if hasattr(patcher.model, "process_latent_in") else latents
        written[f"{seed}.{name}.{kind}"] = tokens(latents.cpu()).to(dtype).contiguous().clone()
        print(kind, seed, name, written[f"{seed}.{name}.{kind}"].float().pow(2).mean().sqrt().item(), flush=True)
    del patcher, guider
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
save_file({n: t.contiguous() for n, t in written.items()}, out, metadata={"side": str(side), "seeds": str(SEEDS), "prompt": meta["prompt"]})
print("written to", out, flush=True)
os._exit(0)  # (its own hooks fail as Python ends)
