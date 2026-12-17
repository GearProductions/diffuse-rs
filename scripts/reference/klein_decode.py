# A reference for FLUX.2's decoder: the published autoencoder's code (black-forest-labs/flux2,
# src/flux2/autoencoder.py) on the autoencoder's weights as ComfyUI ships them (flux2-vae.safetensors, tensors
# named as diffusers names them, f32), decoding the latents a sampling ended with. Writes the latents' tokens, the
# picture decoded in bf16 (weights and numbers, as a pipeline runs it on a card that has bf16) and the same in f32
# to a safetensors file for the klein_decode example to compare with, and times it. Not part of the engine: it
# needs PyTorch, einops and safetensors.
#   python klein_decode.py <flux2's autoencoder.py> <flux2-vae.safetensors> <a klein_sample.py result> <out.safetensors>
import importlib.util, re, sys, time, torch
from safetensors.torch import load_file, save_file

spec = importlib.util.spec_from_file_location("flux2_autoencoder", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules["flux2_autoencoder"] = module
spec.loader.exec_module(module)
weights_path, sampled_path, out_path = sys.argv[2:5]
dev = "cuda"
torch.zeros(1, device=dev)


def published(name):
    """A tensor's name in the published code, from its name in the file."""
    name = name.replace("decoder.mid_block.resnets.0.", "decoder.mid.block_1.").replace("decoder.mid_block.resnets.1.", "decoder.mid.block_2.")
    name = name.replace("decoder.mid_block.attentions.0.group_norm.", "decoder.mid.attn_1.norm.")
    for theirs, ours in (("to_q", "q"), ("to_k", "k"), ("to_v", "v"), ("to_out.0", "proj_out")):
        name = name.replace(f"decoder.mid_block.attentions.0.{theirs}.", f"decoder.mid.attn_1.{ours}.")
    # (The file counts the levels in the order they run, the code from the largest picture down.)
    name = re.sub(r"^decoder\.up_blocks\.(\d)\.resnets\.(\d)\.", lambda m: f"decoder.up.{3 - int(m[1])}.block.{m[2]}.", name)
    name = re.sub(r"^decoder\.up_blocks\.(\d)\.upsamplers\.0\.conv\.", lambda m: f"decoder.up.{3 - int(m[1])}.upsample.conv.", name)
    name = name.replace(".conv_shortcut.", ".nin_shortcut.").replace("decoder.conv_norm_out.", "decoder.norm_out.")
    return "decoder." + name if name.startswith("post_quant_conv.") else name


ae = module.AutoEncoder(module.AutoEncoderParams())
state = {}
for name, tensor in load_file(weights_path).items():
    if name.startswith(("decoder.", "post_quant_conv.", "bn.")):
        # (The attention's layers are plain ones in the file, 1 x 1 convolutions in the code.)
        state[published(name)] = tensor[:, :, None, None] if "mid_block.attentions" in name and tensor.dim() == 2 else tensor
missing, unexpected = ae.load_state_dict(state, strict=False)
assert not unexpected and all(m.startswith(("encoder.", "quant_conv.")) for m in missing), (missing, unexpected)
ae = ae.to(dev).eval()

# The latents: the f32 sampling's tokens, a row of the grid after the other, as the picture's [128][side][side].
sampled = load_file(sampled_path)
tokens = sampled["exact"].float()
side = int(tokens.shape[0] ** 0.5)
z = tokens.reshape(side, side, 128).permute(2, 0, 1)[None].to(dev)


def sync():
    torch.cuda.synchronize()


with torch.no_grad():
    exact = ae.decode(z)[0]
    ae = ae.to(torch.bfloat16)
    half = z.to(torch.bfloat16)
    ae.decode(half)
    sync()
    held = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(5):
        sync(); start = time.perf_counter()
        out = ae.decode(half)[0]
        sync(); times.append(time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated()

size = exact.pow(2).mean().sqrt().item()
err = (out.float() - exact).pow(2).mean().sqrt().item()
print(f"FLUX.2's decoder, {side} x {side} tokens to {exact.shape[1]} x {exact.shape[2]} pixels, torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
print("decoding in bf16, ms: " + "; ".join(f"{t * 1e3:.1f}" for t in times))
print(f"memory: {held / 2**20:.0f} MB held before, {(peak - held) / 2**20:.0f} MB more at the peak")
print(f"picture's numbers rms {size:.4f}; PyTorch in bf16 against f32: error {err:.5f}")
# Pictures as rows of pixels of three numbers, from -1 (black) to 1 (white), uncut.
save_file({"tokens": tokens.contiguous(), "out": out.float().permute(1, 2, 0).contiguous().cpu(), "exact": exact.permute(1, 2, 0).contiguous().cpu()},
          out_path, metadata={"rows": str(side), "cols": str(side)})
