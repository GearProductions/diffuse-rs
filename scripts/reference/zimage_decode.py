# A reference for FLUX.1's decoder as Z-Image uses it: diffusers' AutoencoderKL from Z-Image's `vae` folder (its
# config.json and bf16 weights), decoding latents as ZImagePipeline does (`latents / scaling_factor +
# shift_factor`). Writes the latents, the picture decoded in bf16 and the same in f32 to a safetensors file for the
# klein_decode example to compare with, and times it. Not part of the engine: it needs PyTorch, diffusers and
# safetensors.
#   python zimage_decode.py <Z-Image's vae folder> <a zimage_ref.py sample result> <out.safetensors>
import sys, time, torch
from safetensors.torch import load_file, save_file
from diffusers import AutoencoderKL

folder, sampled_path, out_path = sys.argv[1:4]
dev = "cuda"
vae = AutoencoderKL.from_pretrained(folder, torch_dtype=torch.float32).to(dev).eval()
scale, shift = vae.config.scaling_factor, vae.config.shift_factor
# The latents the f32 sampling ended with: [16][side][side].
latents = load_file(sampled_path)["exact"].float()
z = latents[None].to(dev) / scale + shift


def sync():
    torch.cuda.synchronize()


with torch.no_grad():
    exact = vae.decode(z).sample[0]
    vae = vae.to(torch.bfloat16)
    half = z.to(torch.bfloat16)
    vae.decode(half)
    sync()
    held = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(5):
        sync(); start = time.perf_counter()
        out = vae.decode(half).sample[0]
        sync(); times.append(time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated()

size = exact.pow(2).mean().sqrt().item()
err = (out.float() - exact).pow(2).mean().sqrt().item()
side = latents.shape[1]
print(f"FLUX.1's decoder, {side} x {side} latent pixels to {exact.shape[1]} x {exact.shape[2]} pixels, torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
print("decoding in bf16, ms: " + "; ".join(f"{t * 1e3:.1f}" for t in times))
print(f"memory: {held / 2**20:.0f} MB held before, {(peak - held) / 2**20:.0f} MB more at the peak")
print(f"picture's numbers rms {size:.4f}; PyTorch in bf16 against f32: error {err:.5f}")
# Pictures as rows of pixels of three numbers, from -1 (black) to 1 (white), uncut.
save_file({"latents": latents.contiguous(), "out": out.float().permute(1, 2, 0).contiguous().cpu(), "exact": exact.permute(1, 2, 0).contiguous().cpu()},
          out_path, metadata={"rows": str(side // 2), "cols": str(latents.shape[2] // 2), "model": "flux1"})
