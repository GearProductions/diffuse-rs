# References for MOSS-Image (OpenMOSS-Team/MOSS-Image-SFT or -Base), from the makers' own pipeline (the
# pipeline_moss_image.py their folder ships): the prompts' states, one pass of a guided step, a whole sampling and its
# picture. Each in bf16 as the makers run it, the states and the pass again in f32. For the moss_check example to compare
# with. Not part of the engine: it needs PyTorch, diffusers and transformers.
#   python moss_ref.py states  <model folder> <out.safetensors>
#   python moss_ref.py pass    <model folder> <states.safetensors> <out.safetensors> [height] [width] [sigma]
#   python moss_ref.py picture <model folder> <states.safetensors> <out.safetensors> [size] [steps] [guidance] [exact]
# `pass` is both passes of a guided step, the one without the prompt without block 22, on noise drawn here. `picture` is a
# whole sampling from noise drawn here, with `exact` in f32 (20 GB of weights on the card), and the picture.
import sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

mode, folder = sys.argv[1:3]
sys.path.insert(0, folder)
from diffusers import AutoencoderKLFlux2
from transformers import AutoModel, AutoTokenizer
from pipeline_moss_image import MOSSImagePipeline, MOSSImageScheduler, MOSSImageTransformer

PROMPT = ("A cinematic photo of a red fox sitting on a mossy rock in a misty pine forest at dawn, golden light through the "
          "trees, a wooden sign beside it that reads \"MOSS & CO. - 1987\", shallow depth of field, 85 mm.")
SKIPPED = (22,)
bf16, dev = torch.bfloat16, "cuda"


def read(path):
    with safe_open(path, "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def transformer(kind):
    return MOSSImageTransformer.from_pretrained(f"{folder}/transformer", torch_dtype=kind).to(dev).eval()


with torch.inference_mode():
    if mode == "states":
        tokenizer = AutoTokenizer.from_pretrained(f"{folder}/tokenizer")
        out = {}
        encoder = AutoModel.from_pretrained(f"{folder}/text_encoder", dtype=bf16).to(dev).eval()
        ids = []
        for i, prompt in enumerate(["", PROMPT]):
            text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=True)
            ids.append(tokenizer(text, return_tensors="pt").input_ids)
            read_it = lambda: encoder(input_ids=ids[-1].to(encoder.device), use_cache=False, return_dict=True).last_hidden_state[0]
            out[f"ids.{i}"] = ids[-1][0].to(torch.int32).clone()
            out[f"states.{i}"] = read_it().cpu()
            torch.cuda.synchronize(); start = time.perf_counter()
            for _ in range(3):
                read_it()
            torch.cuda.synchronize()
            print(f"prompt {i}: {ids[-1].shape[1]} tokens, {(time.perf_counter() - start) / 3 * 1e3:.1f} ms in bf16")
        encoder = encoder.to("cpu").float()
        for i in range(2):
            out[f"exact.{i}"] = encoder(input_ids=ids[i], use_cache=False, return_dict=True).last_hidden_state[0].contiguous()
        save_file({k: v.contiguous() for k, v in out.items()}, sys.argv[3], metadata={"prompt": PROMPT})
    elif mode == "pass":
        states, path, rest = read(sys.argv[3]), sys.argv[4], sys.argv[5:]
        height, width = (int(rest[0]), int(rest[1])) if len(rest) > 1 else (1024, 1024)
        sigma = float(rest[2]) if len(rest) > 2 else 0.717
        noise = torch.randn(1, 128, height // 16, width // 16, generator=torch.Generator().manual_seed(2026))
        x, t = noise.to(dev), torch.tensor([sigma * 1000.0], device=dev)
        out = {"noise": noise[0].flatten(1).T.contiguous(), "sigma": torch.tensor([sigma])}
        for kind, name in [(bf16, "out"), (torch.float32, "exact")]:
            model = transformer(kind)
            run = lambda i, skip: model(x, t, states[f"states.{i}"][None].to(dev, kind), skip_layers=skip).sample.float()
            for i, skip in enumerate([SKIPPED, None]):
                out[f"{name}.{i}"] = run(i, skip)[0].flatten(1).T.cpu().contiguous()
            if kind == bf16:
                torch.cuda.synchronize(); start = time.perf_counter()
                for _ in range(3):
                    run(0, SKIPPED), run(1, None)
                torch.cuda.synchronize()
                print(f"a guided pass at {width}x{height}: {(time.perf_counter() - start) / 3 * 1e3:.1f} ms in bf16 (torch {torch.__version__})")
            del model
            torch.cuda.empty_cache()
        save_file(out, path, metadata={"height": str(height), "width": str(width)})
    else:
        states, path, rest = read(sys.argv[3]), sys.argv[4], sys.argv[5:]
        size, steps = int(rest[0]) if rest else 1024, int(rest[1]) if len(rest) > 1 else 50
        guidance = float(rest[2]) if len(rest) > 2 else 3.0
        kind = torch.float32 if "exact" in rest else bf16
        noise = torch.randn(1, 128, size // 16, size // 16, generator=torch.Generator().manual_seed(2026))
        pipe = MOSSImagePipeline(transformer(kind), MOSSImageScheduler())
        text = [states[f"states.{i}"][None].to(dev, kind) for i in range(2)]
        torch.cuda.synchronize(); start = time.perf_counter()
        latents = pipe(prompt_embeds=text[1], negative_prompt_embeds=text[0], height=size, width=size, num_inference_steps=steps,
                       guidance_scale=guidance, latents=noise, output_type="latent").images
        torch.cuda.synchronize()
        print(f"{steps} steps at {size}x{size}: {time.perf_counter() - start:.2f} s in {kind}")
        sigmas = pipe.scheduler.sigmas.cpu().float()
        pipe.transformer = None
        torch.cuda.empty_cache()
        # (As the makers' pipeline decodes: in f32.)
        vae = AutoencoderKLFlux2.from_pretrained(f"{folder}/vae", torch_dtype=torch.float32).to(dev).eval()
        bn, z = vae.bn, latents.float()
        z = z * (bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1) + bn.running_mean.view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        picture = ((vae.decode(z, return_dict=False)[0].clamp(-1, 1) / 2 + 0.5) * 255).round().to(torch.uint8)[0].permute(1, 2, 0)
        tokens = lambda t: t[0].flatten(1).T.cpu().float().contiguous()
        save_file({"noise": tokens(noise), "latents": tokens(latents), "sigmas": sigmas, "picture": picture.cpu().contiguous()}, path,
                  metadata={"size": str(size), "guidance": str(guidance)})
        from PIL import Image
        Image.fromarray(picture.cpu().numpy()).save(path.replace(".safetensors", ".png"))
