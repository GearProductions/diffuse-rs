# ComfyUI's own code on the pictures given to the image models, for `inputs_check`: the autoencoders' encoders, a pass
# of FLUX.2 Klein with reference pictures, a pass of Z-Image with its control.
#
#   python inputs_ref.py vae <ComfyUI folder> <flux2-vae> <Z-Image's vae> <picture.png> <out.safetensors>
#   python inputs_ref.py klein <ComfyUI folder> <the distilled transformer> <klein_sample's reference> <vae's out> <out.safetensors>
#   python inputs_ref.py control <ComfyUI folder> <Z-Image's transformer folder> <qwen_3_4b> <Z-Image's vae> <the control>
#                                <control picture> <picture> <mask> <out.safetensors>
#
# Each is run in bf16 and in f32 (`.exact`) on the same inputs, which are written too. The picture is cut to 1024 x 768
# (its top left) for Klein's and Z-Image's latents, and to 640 x 512 for a second reference.
import glob
import os
import sys

mode, comfy = sys.argv[1:3]
args, sys.argv = sys.argv[3:], [sys.argv[0], "--disable-dynamic-vram"]
sys.path.insert(0, comfy)
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
import comfy.latent_formats
import comfy.model_management as management
import comfy.sd
import comfy.utils
import numpy as np

torch.set_grad_enabled(False)  # (as its nodes run)
KINDS = [("", torch.bfloat16), (".exact", torch.float32)]
out = args[-1]


def pixels(path, size=None):
    picture = Image.open(path).convert("RGB")
    picture = picture.resize(size, Image.LANCZOS) if size else picture
    return torch.from_numpy(np.array(picture))


def autoencoder(path, dtype):
    return comfy.sd.VAE(sd=comfy.utils.load_torch_file(path), dtype=dtype)


def free():
    management.unload_all_models()
    management.soft_empty_cache()


def velocity(patcher, x, sigma, **given):
    """The prediction of one pass, from the picture ComfyUI makes of it."""
    management.load_models_gpu([patcher])
    options = {**patcher.model_options.get("transformer_options", {}), "sigmas": torch.tensor([sigma], device="cuda")}
    with torch.inference_mode():
        level = torch.tensor([sigma], device="cuda")
        picture = patcher.model.apply_model(x.to("cuda"), level, transformer_options=options, **given)
    return ((x - picture.float().cpu()) / sigma).float()


written = {}
if mode == "vae":
    flux2, flux1, picture = args[:3]
    rgb = pixels(picture)
    for name, h, w in [("first", 768, 1024), ("second", 512, 640)]:
        written[name] = rgb[:h, :w].contiguous().clone()
    for kind, dtype in KINDS:
        for path, model, process in [(flux2, "klein", lambda t: t), (flux1, "z_image", comfy.latent_formats.Flux().process_in)]:
            vae = autoencoder(path, dtype)
            for name in ["first", "second"]:
                latents = process(vae.encode(written[name][None].float() / 255.0).float().cpu())[0]
                written[f"{model}.{name}{kind}"] = latents.contiguous().clone()
                print(model, name, kind, tuple(latents.shape), latents.std().item(), flush=True)
            free()
elif mode == "klein":
    model, given, encoded = args[:3]
    context, encoded = load_file(given)["ctx"].reshape(1, 512, -1), load_file(encoded)
    references = [encoded[f"klein.{name}.exact"][None] for name in ["first", "second"]]
    sigma = 0.7
    noise = torch.randn(1, 128, 48, 64, generator=torch.Generator().manual_seed(11))
    x = sigma * noise + (1 - sigma) * references[0]
    tokens = lambda t: t[0].flatten(1).T.contiguous().clone()
    written = {"context": context[0].contiguous().clone(), "x": tokens(x), "sigma": torch.tensor([sigma])}
    written |= {f"reference.{i}": tokens(r) for i, r in enumerate(references)}
    for kind, dtype in KINDS:
        patcher = comfy.sd.load_diffusion_model(model, model_options={"dtype": dtype})
        for name, refs in [("alone", None), ("one", references[:1]), ("two", references)]:
            refs = {} if refs is None else {"ref_latents": [r.to("cuda") for r in refs]}
            written[f"{name}{kind}"] = tokens(velocity(patcher, x, sigma, c_crossattn=context.float().to("cuda"), **refs))
            print(name, kind, written[f"{name}{kind}"].std().item(), flush=True)
        del patcher
        free()
elif mode == "control":
    import folder_paths
    from comfy_extras import nodes_model_patch as nodes

    folder, encoder, flux1, control, control_picture, picture, mask = args[:7]
    folder_paths.add_model_folder_path("model_patches", os.path.dirname(os.path.abspath(control)))
    size, sigma, strength = (576, 1024), 0.8, 0.8
    shown, own, masked = pixels(control_picture, size), pixels(picture, size), pixels(mask, size).float().mean(-1) / 255.0
    masked = (masked > 0.5).float()
    # (By squares of 16 pixels: ComfyUI takes one pixel of 8 x 8, the engine the largest.)
    masked = torch.nn.functional.max_pool2d(masked[None], 16).repeat_interleave(16, 1).repeat_interleave(16, 2)[0]
    clip = comfy.sd.load_clip([encoder], clip_type=comfy.sd.CLIPType.LUMINA2)
    states = clip.encode_from_tokens_scheduled(clip.tokenize("a woman in a red dress by the sea"))[0][0].float().cpu()
    del clip
    free()
    noise = torch.randn(1, 16, 128, 72, generator=torch.Generator().manual_seed(12))
    written = {"states": states[0].to(torch.bfloat16).contiguous().clone(), "x": noise[0].clone(), "sigma": torch.tensor([sigma])}
    written |= {"strength": torch.tensor([strength]), "control": shown.clone(), "picture": own.clone(), "mask": masked.clone()}
    weights = {}
    for shard in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        weights |= load_file(shard)
    for kind, dtype in KINDS:
        patcher = comfy.sd.load_diffusion_model_state_dict(dict(weights), model_options={"dtype": dtype})
        vae = autoencoder(flux1, dtype)
        patch = nodes.ModelPatchLoader().load_model_patch(os.path.basename(control))[0]
        run = nodes.ZImageFunControlnet()
        run = getattr(run, run.FUNCTION)
        given = {"c_crossattn": states.to("cuda"), "num_tokens": states.shape[1]}
        whole = lambda t: t[None].float() / 255.0
        for name, inputs in [("alone", None), ("controlled", {}), ("inpainted", {"inpaint_image": whole(own), "mask": masked[None]})]:
            use = patcher if inputs is None else run(patcher, patch, vae, strength=strength, image=whole(shown), **inputs)[0]
            written[f"{name}{kind}"] = velocity(use, noise, sigma, **given)[0].contiguous().clone()
            print(name, kind, written[f"{name}{kind}"].std().item(), flush=True)
            if inputs is not None:
                patches = use.model_options["transformer_options"]["patches"]["double_block"]
                written[f"{name}.given{kind}"] = patches[0].encoded_image[0].float().cpu().contiguous().clone()
        del patcher, patch, use, vae
        free()
save_file({n: t.contiguous() for n, t in written.items()}, out)
print("written to", out, flush=True)
os._exit(0)  # (its own hooks fail as Python ends)
