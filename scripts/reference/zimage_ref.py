# A reference for Z-Image's transformer (Tongyi-MAI/Z-Image), from diffusers' own classes: a pass of a guided step
# (the empty prompt's and a prompt's, of different lengths), or a whole sampling through ZImagePipeline, on seeded
# inputs, in bf16 as the pipeline runs it and again in f32. Writes inputs and results to a safetensors file for
# the zimage_pass example to compare with. Not part of the engine: it needs PyTorch, diffusers and safetensors.
#   python zimage_ref.py pass   <transformer folder> <out.safetensors> [side in latent pixels] [tokens a] [tokens b]
#   python zimage_ref.py sample <transformer folder> <out.safetensors> [side] [tokens a] [tokens b] [steps] [guidance]
# The prompts' states are drawn at random (the text encoder is checked on its own): pass 0 is the empty prompt's
# (`tokens a`), pass 1 the prompt's.
import sys, time, torch
from safetensors.torch import save_file
from diffusers import ZImageTransformer2DModel, ZImagePipeline, FlowMatchEulerDiscreteScheduler

mode, folder, out_path = sys.argv[1:4]
rest = [int(v) if v.isdigit() else float(v) for v in sys.argv[4:]]
side = rest[0] if len(rest) > 0 else 64
na, nb = (rest[1], rest[2]) if len(rest) > 2 else (9, 40)
steps = rest[3] if len(rest) > 3 else 4
guidance = float(rest[4]) if len(rest) > 4 else 5.0
dev, bf16 = "cuda", torch.bfloat16

model = ZImageTransformer2DModel.from_pretrained(folder, torch_dtype=bf16).to(dev).eval()
gen = torch.Generator().manual_seed(2026)
x = torch.randn(16, side, side, generator=gen).to(bf16)
caps = [(4.0 * torch.randn(n, 2560, generator=gen)).to(bf16) for n in (na, nb)]
sigma = 0.5

def passes(device, kind):
    xs = [x.to(device, kind).unsqueeze(1) for _ in caps]
    t = torch.full((2,), 1.0 - sigma, device=device, dtype=torch.float32)
    return model(xs, t, [c.to(device, kind) for c in caps], return_dict=False)[0]

def pipeline(device):
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=False, shift=6.0)
    pipe = ZImagePipeline(scheduler=scheduler, vae=None, text_encoder=None, tokenizer=None, transformer=model)
    pipe.set_progress_bar_config(disable=True)
    latents = x.float().unsqueeze(0).to(device)
    out = pipe(prompt_embeds=[caps[1].to(device, model.dtype)], negative_prompt_embeds=[caps[0].to(device, model.dtype)],
               height=8 * side, width=8 * side, num_inference_steps=steps, guidance_scale=guidance, latents=latents,
               output_type="latent", return_dict=False)[0]
    return out[0].float(), pipe.scheduler

with torch.inference_mode():
    if mode == "pass":
        out = passes(dev, bf16)
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(3):
            passes(dev, bf16)
        torch.cuda.synchronize(); took = (time.perf_counter() - start) / 3
        print(f"a guided pass in bf16: {took * 1e3:.1f} ms (2 passes, {na} and {nb} prompt tokens + {side * side // 4} image tokens, "
              f"torch {torch.__version__}); {torch.cuda.max_memory_allocated() >> 20} MB at most in tensors")
        model = model.to("cpu").float()
        exact = passes("cpu", torch.float32)
        tensors = {"out.0": out[0][:, 0].float().cpu(), "out.1": out[1][:, 0].float().cpu(),
                   "exact.0": exact[0][:, 0].float(), "exact.1": exact[1][:, 0].float()}
    else:
        out, scheduler = pipeline(dev)
        torch.cuda.synchronize(); start = time.perf_counter()
        pipeline(dev)
        torch.cuda.synchronize(); took = time.perf_counter() - start
        print(f"a second sampling in bf16: {took:.2f} s, {took / steps * 1e3:.0f} ms a step ({steps} guided steps at {guidance}, "
              f"torch {torch.__version__}); {torch.cuda.max_memory_allocated() >> 20} MB at most in tensors")
        sigmas = scheduler.sigmas.float().cpu()
        model = model.to("cpu").float()
        exact, _ = pipeline("cpu")
        tensors = {"out": out.cpu(), "exact": exact.cpu(), "sigmas": sigmas}
    size = torch.cat([v.flatten() for k, v in tensors.items() if k.startswith("exact")]).pow(2).mean().sqrt().item()
    apart = torch.cat([(tensors[k] - tensors[k.replace("exact", "out")]).flatten() for k in tensors if k.startswith("exact")]).pow(2).mean().sqrt()
    print(f"the result, of rms {size:.4f}: bf16 against f32 {apart.item():.5f}")

tensors.update({"x": x.float(), "cap.0": caps[0], "cap.1": caps[1], "sigma": torch.tensor([sigma])})
save_file({k: v.contiguous() for k, v in tensors.items()}, out_path,
          metadata={"side": str(side), "prompts": f"{na},{nb}", "steps": str(steps), "guidance": str(guidance), "mode": mode})
print(f"written: {out_path}")
