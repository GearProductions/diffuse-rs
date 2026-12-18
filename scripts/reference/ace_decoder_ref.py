# A reference for ACE Music V1 Flash's audio decoder (ACE-Music/ACE-Music-V1-Flash, `decoder/`) from its makers'
# own model code (the code repository's `acemusic/backend/pytorch/audio_decoder_model.py`; the folder holding
# `acemusic` given as `code`). Not part of the engine: it needs PyTorch and safetensors.
#   python ace_decoder_ref.py <decoder folder> <code folder> <out.safetensors> [frames] [seed]
# Latents of `frames` frames (normal, seeded): their first 128 (a chunk) through the network in f32 (no TF32) and in
# f16 (as the makers' pipeline runs it on a GPU), each side's spectrum and the inverse STFT's stereo wave kept; with
# more than 128, the whole song decoded chunk by chunk as the makers' player does (`iter_pcm`), in both; then the
# f16 network timed settled, as it is and compiled (TorchInductor, the pipeline's default).
import sys, time, json, torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn.utils.parametrize import remove_parametrizations

folder, code, out_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
frames = int(sys.argv[4]) if len(sys.argv) > 4 else 128
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
sys.path.insert(0, code)
# The model file alone: the package's other modules need its whole environment.
import importlib.util
spec = importlib.util.spec_from_file_location("audio_decoder_model", Path(code) / "acemusic/backend/pytorch/audio_decoder_model.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
config = json.loads((folder / "config.json").read_text())


class FoldedSnake(nn.Module):
    # As `acemusic/backend/pytorch/audio_decoder.py` loads the file's alphas and inverse betas.
    def __init__(self, snake):
        super().__init__()
        self.register_buffer("alpha", torch.empty_like(snake.alpha))
        self.register_buffer("inverse_beta", torch.empty_like(snake.beta))
        self.shape = (1, -1, 1) if isinstance(snake, M.SnakeBeta1d) else (1, 1, 1, -1)

    def forward(self, x):
        y = x * self.alpha.view(self.shape)
        torch.sin(y, out=y)
        y.mul_(y).mul_(self.inverse_beta.view(self.shape)).add_(x)
        return y


def load():
    # `_load_folded` of the same file: the bundle's axes put back.
    with torch.device("meta"):
        model = M.SpecDecoder(C0=config["width"])
    with safe_open(str(folder / "weights.safetensors"), framework="pt", device="cpu") as w:
        state = {name: w.get_tensor(name) for name in w.keys()}
    for name, module in list(model.named_modules()):
        if isinstance(module, (M.SnakeBeta1d, M.SnakeBeta2d)):
            model.set_submodule(name, FoldedSnake(module))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            remove_parametrizations(module, "weight", leave_parametrized=True)
            key = name + ".weight"
            value = state[key]
            if value.ndim == 2:
                value = value.reshape(module.weight.shape)
            elif isinstance(module, nn.ConvTranspose2d):
                value = value.permute(3, 0, 1, 2)
            else:
                value = value.permute(0, 3, 1, 2)
            state[key] = value.contiguous()
    model.load_state_dict(state, assign=True)
    return model.requires_grad_(False).eval().to(dev)


window = torch.hann_window(4096).to(dev)


@torch.inference_mode()
def run(model, latents, half):
    features = latents.T.unsqueeze(0)
    left, right = model(features.half() if half else features)
    stereo = torch.cat((left, right), dim=0).float()
    spectrum = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)
    spectrum = torch.nn.functional.pad(spectrum, (0, 0, 0, 1))
    wave = M.istft_center_true(spectrum, 4096, 480, 4096, window, len(latents) * 1920)
    # Spectra as the example reads them: [side][frame][bin][real, imaginary], the Nyquist bin left out.
    return stereo.permute(0, 2, 3, 1).contiguous(), wave.transpose(0, 1).contiguous()


g = torch.Generator().manual_seed(seed)
song = torch.randn(frames, 128, generator=g).to(dev)
latents = song[:128]


def decode(model, half):
    # `AceMusicFlashAudioDecoder.iter_pcm` from sample 0, its chunks of 128 frames, 32 shared.
    chunk, overlap, spl, total = 128, 32, 1920, len(song)
    last = max(0, total - chunk)
    starts = list(range(0, last, chunk - overlap)) + [last]
    position, pieces = 0, []
    for start in starts:
        end = min(total, start + chunk)
        stable_end = end if start == last else end - overlap // 2
        if stable_end * spl <= position:
            continue
        _, audio = run(model, song[start:end], half)
        pieces.append(audio[position - start * spl:(stable_end - start) * spl])
        position = stable_end * spl
    return torch.cat(pieces)


model = load()
spec32, wave32 = run(model, latents, False)
out = {"latents": song.cpu(), "spectrum.f32": spec32.cpu(), "wave.f32": wave32.cpu()}
if frames > 128:
    out["song.f32"] = decode(model, False).cpu()
model.half()
spec16, wave16 = run(model, latents, True)
out.update({"spectrum.f16": spec16.cpu(), "wave.f16": wave16.cpu()})
if frames > 128:
    out["song.f16"] = decode(model, True).cpu()
save_file(out, out_path)
d = (spec16 - spec32).float()
print(f"{frames} frames: spectrum rms {spec32.pow(2).mean().sqrt():.4f}, f16 off f32 by {d.pow(2).mean().sqrt():.5f}; "
      f"wave rms {wave32.pow(2).mean().sqrt():.4f}, f16 off by {(wave16 - wave32).pow(2).mean().sqrt():.6f}")


def settled(f):
    # Runs for 2 s, then the median of 5.
    torch.cuda.synchronize()
    start = time.perf_counter()
    while time.perf_counter() - start < 2.0:
        f()
        torch.cuda.synchronize()
    times = []
    for _ in range(5):
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return sorted(times)[2] * 1e3


torch.cuda.reset_peak_memory_stats()
features = latents.T.unsqueeze(0).half()
with torch.inference_mode():
    print(f"the network in f16, settled: {settled(lambda: model(features)):.1f} ms; with the inverse STFT {settled(lambda: run(model, latents, True)):.1f} ms; "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB at most")
    try:
        compiled = torch.compile(model, dynamic=False)
        t = time.perf_counter()
        compiled(features)
        torch.cuda.synchronize()
        print(f"compiled in {time.perf_counter() - t:.1f} s; settled: {settled(lambda: compiled(features)):.1f} ms")
    except Exception as e:
        print(f"not compiled: {type(e).__name__}: {str(e)[:200]}")
