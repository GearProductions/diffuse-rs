"""LTX-2.5's reference: what its makers' code (Lightricks/LTX-2, `ltx-core` and `ltx-pipelines`) makes, dumped for
the engine's checks to compare with.

    python ltx_ref.py states <text encoder .safetensors> <transformer .safetensors> <prompt file> <out .safetensors>

`states`: the prompt read as the distilled pipeline reads it (`PromptEncoder`, Gemma streamed from the CPU as its
`OffloadMode.CPU` does, on the GPU), and saved: `ids` (the prompt's tokens, `<bos>` first), `states` (each of
them's 49 states, tokens x 49 x 3840, bf16), `video_features` and `audio_features` (the feature extractor's, before
the connectors: the prompt's tokens), `video` and `audio` (the connectors' results: 1024 rows, the prompt's first).

The code is read from `LTX_CODE` (a checkout's `packages` folder) and `LTX_PYLIB` (packages installed apart, first
on the path: `transformers` 5.14.1, which `ltx-core` needs).
"""

import os
import sys
import time

for path in [os.path.join(os.environ["LTX_CODE"], p, "src") for p in ("ltx-pipelines", "ltx-core")] + [os.environ["LTX_PYLIB"]]:
    sys.path.insert(0, path)

import safetensors  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

# With LTX_LEAN: for a machine without the memory of its models. A file's tensors are read one by one (Windows
# counts the whole of a mapped file against the memory it can promise), and the models streamed from the disk at
# every pass (their `OffloadMode.DISK`: slower, the same numbers).
LEAN = os.environ.get("LTX_LEAN") is not None


class Reader:
    """`safetensors.safe_open` by ordinary reads."""

    DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64, "I64": torch.int64,
              "I32": torch.int32, "U8": torch.uint8, "I8": torch.int8, "BOOL": torch.bool}

    def __init__(self, path, framework="pt", device="cpu"):
        import json

        self.file, self.device = open(path, "rb"), device
        length = int.from_bytes(self.file.read(8), "little")
        self.tensors, self.start = json.loads(self.file.read(length)), 8 + length
        self.about = self.tensors.pop("__metadata__", None)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def metadata(self):
        return self.about

    def keys(self):
        return list(self.tensors)

    def get_slice(self, name):
        from types import SimpleNamespace

        return SimpleNamespace(get_shape=lambda: self.tensors[name]["shape"])

    def get_tensor(self, name):
        t = self.tensors[name]
        first, last = t["data_offsets"]
        self.file.seek(self.start + first)
        data = bytearray(self.file.read(last - first))
        dtype = self.DTYPES[t["dtype"]]
        made = torch.frombuffer(data, dtype=dtype) if data else torch.empty(0, dtype=dtype)
        return made.reshape(t["shape"]).to(self.device)


if LEAN:
    safetensors.safe_open = Reader


def windows_host_buffers() -> None:
    """The streaming loader page-locks its host buffers through an anonymous mapping that only Linux offers
    (`mmap.MAP_PRIVATE`). Elsewhere they are plain host memory: slower to copy, the same numbers."""
    import mmap

    if hasattr(mmap, "MAP_PRIVATE"):
        return
    import importlib

    def host_bytes(nbytes: int, *, pin: bool = False) -> torch.Tensor:
        return torch.empty(nbytes, dtype=torch.uint8)

    for name in ("ltx_core.loader.buffers", "ltx_core.loader.streaming_builder", "ltx_core.loader.registry", "ltx_core.loader.state_loader"):
        module = importlib.import_module(name)
        if hasattr(module, "host_bytes"):
            module.host_bytes = host_bytes


def states(text_encoder: str, transformer: str, prompt_file: str, out: str) -> None:
    from ltx_pipelines.utils.blocks.prompt_encoder import PromptEncoder
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import OffloadMode

    windows_host_buffers()
    prompt = open(prompt_file, encoding="utf-8").read()
    paths = ModelPaths.from_split(transformer_path=transformer, text_encoder_path=text_encoder)
    encoder = PromptEncoder(paths, torch.bfloat16, torch.device("cuda"), offload_mode=OffloadMode.CPU)
    start = time.time()
    with torch.inference_mode():
        with encoder._text_encoder_ctx() as gemma:
            ids = [t for t, _ in gemma.tokenizer.tokenize_with_weights(prompt)["gemma"]]
            [(hidden, mask)] = gemma.encode([prompt])
        print(f"Gemma: {time.time() - start:.1f} s")
        valid = mask[0].bool().cpu()
        prompt_ids = torch.tensor(ids, dtype=torch.int32)[valid]
        # Each of the prompt's tokens' 49 states, one after another.
        per_token = torch.stack([h[0].cpu()[valid] for h in hidden], dim=1).contiguous()
        processor = encoder._build_embeddings_processor()
        video_features, audio_features = processor.feature_extractor(hidden, mask, "left")
        result = processor.process_hidden_states(hidden, mask)
    print(f"all: {time.time() - start:.1f} s; {int(valid.sum())} tokens of the prompt")
    save_file(
        {
            "ids": prompt_ids.contiguous(),
            "states": per_token,
            "video_features": video_features[0].cpu()[valid].contiguous(),
            "audio_features": audio_features[0].cpu()[valid].contiguous(),
            "video": result.video_encoding[0].cpu().contiguous(),
            "audio": result.audio_encoding[0].cpu().contiguous(),
        },
        out,
    )


class StopAfterBlocks(Exception):
    """Raised after the blocks LTX_BLOCKS asked for, to end the run there."""


# `--tile f,r,c,sf,sr,sc`: each transformer call of the second stage made in tiles of f latent frames, r rows and c
# columns sharing sf, sr and sc, by the makers' `TiledDiffusionModel`; the first stage's in tiles of its frames alone.
TILE: list[int] | None = None


class Pinned:
    """Tiles of one size on each axis given, the frames too (`split_by_size_pinned`, the makers' layout for a
    transformer's windows, `FixedSizeSpatialTiling`): what diffuse-rs tiles a sampling with."""

    def __init__(self, sizes):
        self.sizes = sizes  # (size, overlap) or None for each of frames, rows, columns

    def to_splitters(self, scale_factors, min_tile_size=None, *, causal_temporal=False):
        from ltx_core.tiling import DEFAULT_SPLIT_OPERATION, split_by_size_pinned

        return tuple(DEFAULT_SPLIT_OPERATION if s is None else split_by_size_pinned(*s) for s in self.sizes)


def video(folder: str, prompt_file: str, out: str, height: str, width: str, frames: str, seed: str = "10") -> None:
    from ltx_pipelines.distilled import DistilledPipeline
    from ltx_pipelines.utils import denoisers
    from ltx_pipelines.utils.blocks import prompt_encoder, video_upsampler
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import OffloadMode

    windows_host_buffers()
    saved: dict[str, torch.Tensor] = {}

    def keep(name: str, tensor: torch.Tensor) -> None:
        saved[name] = tensor.detach().to("cpu").contiguous().clone()

    # Every noise draw, in order.
    draws = [0]
    real_randn = torch.randn

    def randn(*args, **kwargs):
        x = real_randn(*args, **kwargs)
        keep(f"noise.{draws[0]}", x)
        draws[0] += 1
        return x

    torch.randn = randn
    # The context, each transformer call's latents and prediction, the upsampler's way in and out.
    real_prompt = prompt_encoder.PromptEncoder.__call__

    def prompt_call(self, prompts, **kwargs):
        result = real_prompt(self, prompts, **kwargs)
        keep("context.video", result[0].video_encoding[0])
        keep("context.audio", result[0].audio_encoding[0])
        return result

    prompt_encoder.PromptEncoder.__call__ = prompt_call
    calls = [0]
    real_denoise = denoisers.SimpleDenoiser.__call__

    def denoise(self, transformer, video_state, audio_state, sigmas, step_index, v_context=None, a_context=None):
        n = calls[0]
        if TILE is not None:
            from ltx_core.components.patchifiers import VideoLatentPatchifier
            from ltx_core.tools import VideoLatentTools
            from ltx_core.types import VideoLatentShape
            from ltx_pipelines.utils.tiled_diffusion import TiledDiffusionModel

            f, (sf, sr, sc) = (int(frames) - 1) // 8 + 1, TILE[3:]
            if n < 8:
                shape, sizes = (f, int(height) // 64, int(width) // 64), [(TILE[0], sf), None, None]
            else:
                shape, sizes = (f, int(height) // 32, int(width) // 32), [(TILE[0], sf), (TILE[1], sr), (TILE[2], sc)]
            tools = VideoLatentTools(
                patchifier=VideoLatentPatchifier(patch_size=1),
                target_shape=VideoLatentShape(batch=1, channels=128, frames=shape[0], height=shape[1], width=shape[2]),
                fps=24.0,
            )
            transformer = TiledDiffusionModel(transformer, video_tools=tools, tiling=Pinned(sizes))
            if step_index == 0:
                print(f"stage {1 if n < 8 else 2}: {len(transformer.tiles)} tiles", flush=True)
        keep(f"step.{n}.video", video_state.latent[0])
        keep(f"step.{n}.audio", audio_state.latent[0])
        keep(f"step.{n}.sigma", sigmas[step_index].reshape(1).float())
        result = real_denoise(self, transformer, video_state, audio_state, sigmas, step_index, v_context, a_context)
        keep(f"step.{n}.video_x0", result.video.denoised[0])
        keep(f"step.{n}.audio_x0", result.audio.denoised[0])
        calls[0] += 1
        print(f"step {n}: sigma {float(sigmas[step_index]):.6f}", flush=True)
        return result

    denoisers.SimpleDenoiser.__call__ = denoise
    real_upsample = video_upsampler.VideoUpsampler.__call__

    def upsample(self, latent):
        keep("upsampler.in", latent[0])
        result = real_upsample(self, latent)
        keep("upsampler.out", result[0])
        return result

    video_upsampler.VideoUpsampler.__call__ = upsample

    # With LTX_BLOCKS (block numbers, commas): both streams after each of those blocks of the first transformer
    # call, and its input, then stop there.
    blocks = [int(b) for b in os.environ.get("LTX_BLOCKS", "").split(",") if b]
    if blocks:
        from ltx_core.model.transformer import transformer as av

        real_block = av.BasicAVTransformerBlock.forward
        seen = [0]

        def block(self, video, audio):
            b = seen[0]
            if b == 0:
                keep("block.in.video", video.x[0])
                keep("block.in.audio", audio.x[0])
                # The step's modulation vectors, the first token's (they are the same for every token here).
                for name, args, w in (("video", video, 4096), ("audio", audio, 2048)):
                    keep(f"mod.{name}.adaln", args.timestep_embedding.modulation.reshape(-1)[: 9 * w])
                    keep(f"mod.{name}.embedding", args.timestep_embedding.embedding.reshape(-1)[:w])
                    keep(f"mod.{name}.prompt", args.prompt_timestep.reshape(-1)[: 2 * w])
                    keep(f"mod.{name}.cross", args.cross_scale_shift_timestep.reshape(-1)[: 4 * w])
                    keep(f"mod.{name}.gate", args.cross_gate_timestep.reshape(-1)[:w])
            # With LTX_DEEP (a block number): what goes into and comes out of each of that block's video layers.
            hooks = []
            if b == int(os.environ.get("LTX_DEEP", "-1")):
                layers = {"attn1": self.attn1, "attn2": self.attn2, "a2v": self.audio_to_video_attn}
                for name, layer in layers.items():
                    hooks.append(layer.register_forward_pre_hook(lambda m, args, n=name: keep(f"deep.{n}.in", args[0][0])))
                    hooks.append(layer.to_out[0].register_forward_pre_hook(lambda m, args, n=name: keep(f"deep.{n}.heads", args[0][0])))
                    hooks.append(layer.register_forward_hook(lambda m, args, out, n=name: keep(f"deep.{n}.out", out[0])))
                hooks.append(self.ff.register_forward_pre_hook(lambda m, args: keep("deep.ff.in", args[0][0])))
                hooks.append(self.ff.net[2].register_forward_pre_hook(lambda m, args: keep("deep.ff.hidden", args[0][0])))
                hooks.append(self.ff.register_forward_hook(lambda m, args, out: keep("deep.ff.out", out[0])))
            v, a = real_block(self, video, audio)
            for hook in hooks:
                hook.remove()
            if b in blocks:
                keep(f"block.{b}.video", v.x[0])
                keep(f"block.{b}.audio", a.x[0])
            seen[0] += 1
            if seen[0] == 48:
                raise StopAfterBlocks()
            return v, a

        av.BasicAVTransformerBlock.forward = block

    m = folder.rstrip("/")
    paths = ModelPaths.from_split(
        transformer_path=f"{m}/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        text_encoder_path=f"{m}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        video_vae_path=f"{m}/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        audio_vae_path=f"{m}/vae/ltx-2.5-audio-vae-bf16.safetensors",
    )
    pipeline = DistilledPipeline(
        model_paths=paths,
        spatial_upsampler_path=f"{m}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        loras=(),
        offload_mode=OffloadMode.DISK if LEAN else OffloadMode.CPU,
    )
    prompt = open(prompt_file, encoding="utf-8").read()
    start = time.time()
    with torch.inference_mode():
        if blocks:
            try:
                pipeline(prompt=prompt, seed=int(seed), height=int(height), width=int(width), frame_rate=24.0, images=[], num_frames=int(frames))
            except StopAfterBlocks:
                save_file(saved, out)
                print(f"blocks {blocks} of the first call: {time.time() - start:.1f} s")
                return
        result = pipeline(prompt=prompt, seed=int(seed), height=int(height), width=int(width), frame_rate=24.0, images=[], num_frames=int(frames))
        video_frames = torch.cat([chunk.to("cpu") for chunk in result.video])
    print(f"the pipeline: {time.time() - start:.1f} s; {calls[0]} transformer calls, {draws[0]} noise draws")
    keep("frames", video_frames)
    keep("waveform", result.audio.waveform)
    saved["sampling_rate"] = torch.tensor([result.audio.sampling_rate], dtype=torch.int32)
    save_file(saved, out)


def iclora(
    folder: str, lora: str, guide: str, prompt_file: str, out: str, height: str, width: str, frames: str, seed: str = "10", stages: str = "1"
) -> None:
    """Their IC-LoRA pipeline (`ICLoraPipeline`) as one stage at the size (8 distilled levels from noise, the LoRA
    at strength 1 on it, the guide video at strength 1): the recipe of Refine-Details; with `stages` 2, their
    default two (`DEFAULT_IC_LORA_STAGES`: the first at half the size with the LoRA and the guide, the second
    without). Saved: each transformer call's
    `step.{n}.video` (the generated tokens, then the guide's), `step.{n}.mask` (each token's denoise mask),
    `step.{n}.positions`, `step.{n}.audio`, `step.{n}.sigma`, its `step.{n}.video_x0` and `step.{n}.audio_x0`; the
    context; the frames."""
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
    from ltx_pipelines.ic_lora import ICLoraPipeline, ICLoraStageConfig
    from ltx_pipelines.utils import denoisers
    from ltx_pipelines.utils.blocks import prompt_encoder
    from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import OffloadMode

    windows_host_buffers()
    saved: dict[str, torch.Tensor] = {}

    def keep(name: str, tensor: torch.Tensor) -> None:
        saved[name] = tensor.detach().to("cpu").contiguous().clone()

    real_prompt = prompt_encoder.PromptEncoder.__call__

    def prompt_call(self, prompts, **kwargs):
        result = real_prompt(self, prompts, **kwargs)
        keep("context.video", result[0].video_encoding[0])
        keep("context.audio", result[0].audio_encoding[0])
        return result

    prompt_encoder.PromptEncoder.__call__ = prompt_call
    calls = [0]
    real_denoise = denoisers.SimpleDenoiser.__call__

    def denoise(self, transformer, video_state, audio_state, sigmas, step_index, v_context=None, a_context=None):
        n = calls[0]
        keep(f"step.{n}.video", video_state.latent[0])
        keep(f"step.{n}.mask", video_state.denoise_mask.tensor[0].reshape(-1).float())
        keep(f"step.{n}.positions", video_state.positions[0].float())
        keep(f"step.{n}.audio", audio_state.latent[0])
        keep(f"step.{n}.sigma", sigmas[step_index].reshape(1).float())
        result = real_denoise(self, transformer, video_state, audio_state, sigmas, step_index, v_context, a_context)
        keep(f"step.{n}.video_x0", result.video.denoised[0])
        keep(f"step.{n}.audio_x0", result.audio.denoised[0])
        calls[0] += 1
        print(f"step {n}: sigma {float(sigmas[step_index]):.6f}, video tokens {video_state.latent.shape[1]}", flush=True)
        return result

    denoisers.SimpleDenoiser.__call__ = denoise
    m = folder.rstrip("/")
    paths = ModelPaths.from_split(
        transformer_path=f"{m}/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        text_encoder_path=f"{m}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        video_vae_path=f"{m}/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        audio_vae_path=f"{m}/vae/ltx-2.5-audio-vae-bf16.safetensors",
    )
    pipeline = ICLoraPipeline(
        model_paths=paths,
        spatial_upsampler_path=f"{m}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        loras=[LoraPathStrengthAndSDOps(lora, 1.0, LTXV_LORA_COMFY_RENAMING_MAP)],
        offload_mode=OffloadMode.DISK if LEAN else OffloadMode.CPU,
        stages=(ICLoraStageConfig(resolution_divisor=1, apply_ic_lora=True, sigmas=tuple(DISTILLED_SIGMA_VALUES)),) if stages == "1" else None,
    )
    prompt = open(prompt_file, encoding="utf-8").read()
    start = time.time()
    with torch.inference_mode():
        result = pipeline(
            prompt=prompt,
            seed=int(seed),
            height=int(height),
            width=int(width),
            num_frames=int(frames),
            frame_rate=24.0,
            images=[],
            video_conditioning=[(guide, 1.0)],
            tiling_config=None,
        )
        video_frames = torch.cat([chunk.to("cpu") for chunk in result.video])
    print(f"the pipeline: {time.time() - start:.1f} s; {calls[0]} transformer calls")
    keep("frames", video_frames)
    save_file(saved, out)


def images(folder: str, prompt_file: str, out: str, height: str, width: str, frames: str, *pictures: str) -> None:
    """Their distilled pipeline (`DistilledPipeline`, seed 10) with pictures, each `<file>@<frame>:<strength>[:replace]`: in
    place of that frame with `replace`, else a guide at it (it may be before the video). Saved: each picture as the
    pipeline scales it (`image.{i}`, re-compressed at its checkpoint's CRF, height x width x 3 bytes) with
    `image.{i}.at` (its frame, its strength, 1 for one in place); each transformer call's `step.{n}.video` (the video's
    tokens, then the guides'), `step.{n}.clean`, `step.{n}.mask`, `step.{n}.positions`, `step.{n}.audio`,
    `step.{n}.sigma`, its `step.{n}.video_x0` and `step.{n}.audio_x0`; the context; the frames."""
    from ltx_pipelines.distilled import DistilledPipeline
    from ltx_pipelines.utils import denoisers
    from ltx_pipelines.utils.blocks import image_conditioner, prompt_encoder
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import ImageConditioningInput, OffloadMode

    windows_host_buffers()
    saved: dict[str, torch.Tensor] = {}

    def keep(name: str, tensor: torch.Tensor) -> None:
        saved[name] = tensor.detach().to("cpu").contiguous().clone()

    inputs = []
    for i, picture in enumerate(pictures):
        path, at = picture.rsplit("@", 1)
        frame, strength, *how = at.split(":")
        make = ImageConditioningInput.replace if how == ["replace"] else ImageConditioningInput.guide
        inputs.append(make(path, int(frame), float(strength)))
        saved[f"image.{i}.at"] = torch.tensor([float(frame), float(strength), float(how == ["replace"])])
    real_load = image_conditioner.ImageConditioner.load_conditionings

    def load(self, *args, **kwargs):
        loaded = real_load(self, *args, **kwargs)
        for i, image in enumerate(loaded):
            keep(f"image.{i}", torch.tensor(image.still.future.result().pixels))
        return loaded

    image_conditioner.ImageConditioner.load_conditionings = load
    real_prompt = prompt_encoder.PromptEncoder.__call__

    def prompt_call(self, prompts, **kwargs):
        result = real_prompt(self, prompts, **kwargs)
        keep("context.video", result[0].video_encoding[0])
        keep("context.audio", result[0].audio_encoding[0])
        return result

    prompt_encoder.PromptEncoder.__call__ = prompt_call
    calls = [0]
    real_denoise = denoisers.SimpleDenoiser.__call__

    def denoise(self, transformer, video_state, audio_state, sigmas, step_index, v_context=None, a_context=None):
        n = calls[0]
        keep(f"step.{n}.video", video_state.latent[0])
        keep(f"step.{n}.clean", video_state.clean_latent[0])
        keep(f"step.{n}.mask", video_state.denoise_mask.tensor[0].reshape(-1).float())
        keep(f"step.{n}.positions", video_state.positions[0].float())
        keep(f"step.{n}.audio", audio_state.latent[0])
        keep(f"step.{n}.sigma", sigmas[step_index].reshape(1).float())
        result = real_denoise(self, transformer, video_state, audio_state, sigmas, step_index, v_context, a_context)
        keep(f"step.{n}.video_x0", result.video.denoised[0])
        keep(f"step.{n}.audio_x0", result.audio.denoised[0])
        calls[0] += 1
        print(f"step {n}: sigma {float(sigmas[step_index]):.6f}, video tokens {video_state.latent.shape[1]}", flush=True)
        return result

    denoisers.SimpleDenoiser.__call__ = denoise
    m = folder.rstrip("/")
    pipeline = DistilledPipeline(
        model_paths=ModelPaths.from_split(
            transformer_path=f"{m}/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
            text_encoder_path=f"{m}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
            video_vae_path=f"{m}/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
            audio_vae_path=f"{m}/vae/ltx-2.5-audio-vae-bf16.safetensors",
        ),
        spatial_upsampler_path=f"{m}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        loras=(),
        offload_mode=OffloadMode.DISK if LEAN else OffloadMode.CPU,
    )
    prompt = open(prompt_file, encoding="utf-8").read()
    start = time.time()
    with torch.inference_mode():
        result = pipeline(prompt=prompt, seed=10, height=int(height), width=int(width), frame_rate=24.0, images=inputs, num_frames=int(frames))
        video_frames = torch.cat([chunk.to("cpu") for chunk in result.video])
    print(f"the pipeline: {time.time() - start:.1f} s; {calls[0]} transformer calls")
    keep("frames", video_frames)
    save_file(saved, out)


def hdr(folder: str, lora: str, embedding: str, video: str, out: str, seed: str = "10") -> None:
    """Their HDR IC-LoRA pipeline (`HDRICLoraPipeline`) without its seam keyframes (`keyframe_strength=None`, their
    `--no-keyframes`) and with the convolutional autoencoder, the source read as display-referred sRGB
    (`--input-colorspace srgb_gamma`). Saved: each transformer call's `step.{n}.video` (the generated tokens, then the
    reference's), `step.{n}.mask`, `step.{n}.positions`, `step.{n}.sigma` and `step.{n}.video_x0`; the context;
    `frames`, the decoded ACEScct codes (frames x height x width x 3, float32)."""
    from pathlib import Path

    from ltx_pipelines.hdr_ic_lora import HDRICLoraPipeline
    from ltx_pipelines.utils import denoisers
    from ltx_pipelines.utils.media_io import VideoInput
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import OffloadMode

    windows_host_buffers()
    saved: dict[str, torch.Tensor] = {}

    def keep(name: str, tensor: torch.Tensor) -> None:
        saved[name] = tensor.detach().to("cpu").contiguous().clone()

    calls = [0]
    real_denoise = denoisers.SimpleDenoiser.__call__

    def denoise(self, transformer, video_state, audio_state, sigmas, step_index, v_context=None, a_context=None):
        n = calls[0]
        keep(f"step.{n}.video", video_state.latent[0])
        keep(f"step.{n}.mask", video_state.denoise_mask.tensor[0].reshape(-1).float())
        keep(f"step.{n}.positions", video_state.positions[0].float())
        keep(f"step.{n}.sigma", sigmas[step_index].reshape(1).float())
        if n == 0 and v_context is not None:
            # (The scene embedding has no batch axis.)
            keep("context.video", v_context[0] if v_context.dim() == 3 else v_context)
        result = real_denoise(self, transformer, video_state, audio_state, sigmas, step_index, v_context, a_context)
        keep(f"step.{n}.video_x0", result.video.denoised[0])
        calls[0] += 1
        audio = "none" if audio_state is None else str(tuple(audio_state.latent.shape))
        print(f"step {n}: sigma {float(sigmas[step_index]):.6f}, video tokens {video_state.latent.shape[1]}, audio {audio}", flush=True)
        return result

    denoisers.SimpleDenoiser.__call__ = denoise
    m = folder.rstrip("/")
    paths = ModelPaths.from_split(
        transformer_path=f"{m}/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        video_vae_path=f"{m}/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    )
    pipeline = HDRICLoraPipeline(
        model_paths=paths, hdr_lora=lora, text_embeddings_path=embedding, quantization=None, offload_mode=OffloadMode.CPU
    )
    start = time.time()
    with torch.inference_mode():
        codes, fps = pipeline(video=VideoInput(path=Path(video), gamma_encoded=True), seed=int(seed), keyframe_strength=None)
    print(f"the pipeline: {time.time() - start:.1f} s; {calls[0]} transformer calls; {fps} frames a second")
    keep("frames", codes.float())
    save_file(saved, out)


def exact(folder: str, video_file: str, out: str) -> None:
    """The upsampler on `upsampler.in` and the decoder on the last latent of a `video` dump, both in float32 and in
    bfloat16: how far a bf16 run is from the exact numbers, to judge another bf16 run by."""
    from safetensors.torch import load_file
    from ltx_pipelines.utils.blocks.video_decoder import VideoDecoder
    from ltx_pipelines.utils.blocks.video_upsampler import VideoUpsampler

    windows_host_buffers()
    m = folder.rstrip("/")
    vae = f"{m}/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
    upsampler = f"{m}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
    dumped = load_file(video_file)
    device = torch.device("cuda")
    saved = {}
    # The last latent as the decoder takes it: tokens (frames x rows x cols, 128) to [1, 128, frames, rows, cols].
    rows, cols = dumped["upsampler.out"].shape[2:]
    frames = dumped["upsampler.out"].shape[1]
    latent = dumped["step.10.video_x0"].reshape(frames, rows, cols, 128).permute(3, 0, 1, 2)[None]
    with torch.inference_mode():
        for name, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
            up = VideoUpsampler(vae, upsampler, dtype, device)
            saved[f"upsampler.{name}"] = up(dumped["upsampler.in"][None].to(device, dtype))[0].float().cpu().contiguous()
            decoder = VideoDecoder(vae, dtype, device)
            chunks = decoder(latent.to(device, dtype), None)
            saved[f"frames.{name}"] = torch.cat([c.float().cpu() for c in chunks]).contiguous()
            print(f"{name}: done", flush=True)
    save_file(saved, out)


def encode(folder: str, frames_file: str, frames: str, height: str, width: str, out: str) -> None:
    """The video encoder (`ImageConditioner`'s, from the convolutional autoencoder's file) on raw frames
    (`frames x height x width x 3` bytes, as ffmpeg's `-f rawvideo -pix_fmt rgb24` writes them), normalised as
    their pipelines normalise a reference video (`x / 127.5 - 1`, then bf16 or float32): `latent.bf16` and
    `latent.f32`, tokens (frames x rows x cols, 128), and `tiled.bf16`, their tiled encode at 256 pixels sharing 128
    (`TileSizeConfig`) for a check of the tiles' blend."""
    import numpy as np
    from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig
    from ltx_pipelines.utils.blocks.image_conditioner import ImageConditioner

    windows_host_buffers()
    f, h, w = int(frames), int(height), int(width)
    vae = f"{folder.rstrip('/')}/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
    pixels = torch.from_numpy(np.fromfile(frames_file, dtype=np.uint8).reshape(f, h, w, 3).copy())
    video = pixels.permute(3, 0, 1, 2)[None].to(torch.float32)
    device = torch.device("cuda")
    saved = {}
    tokens = lambda latent: latent[0].permute(1, 2, 3, 0).reshape(-1, latent.shape[1]).float().cpu().contiguous()
    with torch.inference_mode():
        for name, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
            x = (video / 127.5 - 1.0).to(device=device, dtype=dtype)
            begun = time.perf_counter()
            latent = ImageConditioner(vae, dtype, device)(lambda enc: enc(x))
            torch.cuda.synchronize()
            print(f"{name}: {tuple(latent.shape)} in {time.perf_counter() - begun:.1f} s (with the load)", flush=True)
            saved[f"latent.{name}"] = tokens(latent)
            if name == "bf16":
                config = TileSizeConfig(height=DimensionSizeConfig(256, 128), width=DimensionSizeConfig(256, 128))
                tiled = ImageConditioner(vae, dtype, device)(lambda enc: enc.tiled_encode(x, config))
                saved["tiled.bf16"] = tokens(tiled)
                saved["shape"] = torch.tensor(list(latent.shape[2:]))
    save_file(saved, out)


def audio(folder: str, video_file: str, out: str) -> None:
    """The audio decoder and the vocoder on the last audio latent of a `video` dump, each stage saved: `mel` (the
    decoder's spectrogram), `wave16` (the vocoder's 16 kHz), `bwe_mel`, `residual`, `waveform`; and the waveform
    again with the vocoder made float32 throughout (`waveform.float`)."""
    from safetensors.torch import load_file
    from ltx_pipelines.utils.blocks.audio_decoder import AudioDecoder

    windows_host_buffers()
    vae = f"{folder.rstrip('/')}/vae/ltx-2.5-audio-vae-bf16.safetensors"
    dumped = load_file(video_file)
    tokens = dumped["step.10.audio_x0"]
    latent = tokens.reshape(tokens.shape[0], 8, 16).permute(1, 0, 2)[None].to("cuda", torch.bfloat16)
    saved = {}
    block = AudioDecoder(vae, torch.bfloat16, torch.device("cuda"))
    with torch.inference_mode():
        decoder = block._decoder_builder.build(device=torch.device("cuda"), dtype=torch.bfloat16).eval()
        vocoder = block._vocoder_builder.build(device=torch.device("cuda"), dtype=torch.bfloat16).eval()
        def keep_wave(module, inputs, output):
            saved["wave16"] = output[0].float().cpu().contiguous()

        def keep_bwe(module, inputs, output):
            saved["bwe_mel"] = inputs[0][0].float().cpu().contiguous()
            saved["residual"] = output[0].float().cpu().contiguous()

        hooks = [vocoder.vocoder.register_forward_hook(keep_wave), vocoder.bwe_generator.register_forward_hook(keep_bwe)]

        # The decoder's layers' results, channels first, by their names in the file.
        def probe(name):
            def keep(module, inputs, output):
                saved[f"probe.audio_vae.decoder.{name}"] = output[0].float().cpu().contiguous()

            return keep

        def probe_vocoder(name):
            def keep(module, inputs, output):
                saved[f"probe.vocoder.vocoder.{name}"] = output[0].float().cpu().contiguous()
                if name == "resblocks.0.acts1.0":
                    saved["probe.vocoder.vocoder.resblocks.0.in"] = inputs[0][0].float().cpu().contiguous()

            return keep

        for name, module in vocoder.vocoder.named_modules():
            if name in ("conv_pre", "ups.0", "resblocks.0.acts1.0", "resblocks.0.convs1.0", "resblocks.0", "resblocks.1", "ups.1", "resblocks.17", "act_post", "conv_post"):
                hooks.append(module.register_forward_hook(probe_vocoder(name)))

        def probe_extension(name):
            def keep(module, inputs, output):
                saved[f"probe.vocoder.bwe_generator.{name}"] = output[0].float().cpu().contiguous()

            return keep

        for name, module in vocoder.bwe_generator.named_modules():
            if name in ("conv_pre", "ups.0", "resblocks.0", "resblocks.1", "resblocks.2", "ups.1", "ups.4", "conv_post"):
                hooks.append(module.register_forward_hook(probe_extension(name)))

        for name, module in decoder.named_modules():
            if name in ("conv_in", "mid.block_1", "mid.block_2", "up.2.block.0", "up.2.upsample", "up.1.block.0", "up.1.upsample", "up.0.block.2", "conv_out"):
                hooks.append(module.register_forward_hook(probe(name)))
        mel = decoder(latent)
        saved["mel"] = mel[0].float().cpu().contiguous()
        saved["waveform"] = vocoder(mel).squeeze(0).float().cpu().contiguous()
        for h in hooks:
            h.remove()
        saved["waveform.float"] = vocoder.float()(mel).squeeze(0).float().cpu().contiguous()
        # Their own decoder in float32: how far bf16's noise alone moves the sound.
        mel32 = decoder.float()(latent.float())
        saved["waveform.decoder_f32"] = vocoder(mel32).squeeze(0).float().cpu().contiguous()
        a, b = saved["waveform"], saved["waveform.decoder_f32"]
        print(f"their bf16 decoder against their float32 one: SNR {10 * torch.log10((b ** 2).sum() / ((a - b) ** 2).sum()):.1f} dB")
    for k, v in saved.items():
        print(k, tuple(v.shape))
    print("against the dumped run:", float((saved["waveform"] - dumped["waveform"]).abs().max()))
    save_file(saved, out)


def listen(folder: str, sound: str, seconds: str, out: str) -> None:
    """The audio encoder on the first seconds of a file's sound, as audio-to-video and retake read it
    (`decode_audio_from_file`, `encode_audio`): `sound` and `rate` (as decoded), `sound16` (resampled to 16 kHz), `mel`
    (the log-mel spectrogram: sides x rows x bins), `latent` (tokens x 128), and `latent.float`, the encoder made
    float32 throughout."""
    from ltx_core.model.audio_vae.ops import AudioProcessor
    from ltx_pipelines.utils.blocks.audio_conditioner import AudioConditioner
    from ltx_pipelines.utils.media_io import decode_audio_from_file

    device = torch.device("cuda")
    block = AudioConditioner(f"{folder.rstrip('/')}/vae/ltx-2.5-audio-vae-bf16.safetensors", torch.bfloat16, device)
    audio = decode_audio_from_file(sound, device, 0.0, float(seconds))
    saved = {"sound": audio.waveform[0].float().cpu().contiguous(), "rate": torch.tensor([audio.sampling_rate], dtype=torch.int32)}

    def run(encoder):
        for name, dtype in (("latent", torch.bfloat16), ("latent.float", torch.float32)):
            encoder = encoder.to(dtype)
            processor = AudioProcessor(encoder.sample_rate, encoder.mel_bins, encoder.mel_hop_length, encoder.n_fft).to(device)
            mel = processor.waveform_to_mel(audio)
            latent = encoder(mel.to(dtype))
            saved[name] = latent[0].permute(1, 0, 2).flatten(1).cpu().contiguous()
        saved["sound16"] = processor.resample_audio(audio).waveform[0].float().cpu().contiguous()
        saved["mel"] = mel[0].float().cpu().contiguous()

    with torch.inference_mode():
        block(run)
    for k, v in saved.items():
        print(k, tuple(v.shape))
    save_file(saved, out)


def recorded(saved: dict, steps: tuple[int, ...]) -> None:
    """Has every later run keep its prompt's context (`context.video`, `context.audio`) and, of the transformer's calls
    `steps`, both modalities' tokens: `step.{n}.{video|audio}` (as given), `.clean`, `.mask`, `.positions`, `.x0`, and
    `step.{n}.sigma`. A modality the run has not is left out."""
    from ltx_pipelines.utils import denoisers
    from ltx_pipelines.utils.blocks import prompt_encoder

    def keep(name: str, tensor: torch.Tensor) -> None:
        saved[name] = tensor.detach().to("cpu").contiguous().clone()

    real_prompt = prompt_encoder.PromptEncoder.__call__

    def prompt_call(self, prompts, **kwargs):
        result = real_prompt(self, prompts, **kwargs)
        for name in ("video", "audio"):
            if getattr(result[0], f"{name}_encoding") is not None:
                keep(f"context.{name}", getattr(result[0], f"{name}_encoding")[0])
        return result

    prompt_encoder.PromptEncoder.__call__ = prompt_call
    calls = [0]
    real_denoise = denoisers.SimpleDenoiser.__call__

    def denoise(self, transformer, video_state, audio_state, sigmas, step_index, *args, **kwargs):
        n = calls[0]
        result = real_denoise(self, transformer, video_state, audio_state, sigmas, step_index, *args, **kwargs)
        for name, state, made in (("video", video_state, result.video), ("audio", audio_state, result.audio)):
            if n in steps and state is not None:
                keep(f"step.{n}.{name}", state.latent[0])
                keep(f"step.{n}.{name}.clean", state.clean_latent[0])
                keep(f"step.{n}.{name}.mask", state.denoise_mask.tensor[0].reshape(-1).float())
                keep(f"step.{n}.{name}.positions", state.positions[0].float())
                keep(f"step.{n}.{name}.x0", made.denoised[0])
        if n in steps:
            keep(f"step.{n}.sigma", sigmas[step_index].reshape(1).float())
        calls[0] += 1
        print(f"step {n}: sigma {float(sigmas[step_index]):.6f}", flush=True)
        return result

    denoisers.SimpleDenoiser.__call__ = denoise


def split(folder: str, which: str = "distilled"):
    from ltx_pipelines.utils.model_paths import ModelPaths

    m = folder.rstrip("/")
    return ModelPaths.from_split(
        transformer_path=f"{m}/diffusion_models/ltx-2.5-22b-{which}-transformer-bf16.safetensors",
        text_encoder_path=f"{m}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        video_vae_path=f"{m}/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        audio_vae_path=f"{m}/vae/ltx-2.5-audio-vae-bf16.safetensors",
    )


def retake(folder: str, prompt_file: str, clip: str, start: str, end: str, what: str, out: str) -> None:
    """Their retake (`RetakePipeline`, distilled, seed 10) of a clip from `start` to `end` seconds, of its `both`, its
    `video` (the sound kept: the frozen modality) or its `audio`. Saved: calls 0 and 6 (`recorded`), the frames, the
    sound."""
    from ltx_pipelines.retake import RetakePipeline
    from ltx_pipelines.utils.types import OffloadMode

    windows_host_buffers()
    saved: dict[str, torch.Tensor] = {}
    recorded(saved, (0, 6))
    pipeline = RetakePipeline(model_paths=split(folder), loras=[], distilled=True, offload_mode=OffloadMode.DISK if LEAN else OffloadMode.CPU)
    begun = time.time()
    with torch.inference_mode():
        result = pipeline(
            clip, open(prompt_file, encoding="utf-8").read(), float(start), float(end), 10, regenerate_video=what != "audio", regenerate_audio=what != "video"
        )
        saved["frames"] = torch.cat([chunk.to("cpu") for chunk in result.video]).contiguous()
    saved["sound"] = result.audio.waveform.float().cpu().contiguous()
    print(f"the pipeline: {time.time() - begun:.1f} s")
    save_file(saved, out)


def sound(folder: str, prompt_file: str, seconds: str, out: str) -> None:
    """Their sound without a video (`T2AOneStagePipeline`'s parts, on the distilled levels without guidance, seed 10).
    Saved: calls 0 and 6 (`recorded`), the `sound`."""
    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.types import AudioLatentShape
    from ltx_pipelines.t2a_one_stage import T2AOneStagePipeline
    from ltx_pipelines.utils import SimpleDenoiser
    from ltx_pipelines.utils.constants import DISTILLED_SIGMAS
    from ltx_pipelines.utils.types import ModalitySpec, OffloadMode, VideoAudio

    windows_host_buffers()
    saved: dict[str, torch.Tensor] = {}
    recorded(saved, (0, 6))
    pipeline = T2AOneStagePipeline(model_paths=split(folder), loras=(), offload_mode=OffloadMode.DISK if LEAN else OffloadMode.CPU)
    with torch.inference_mode():
        context = pipeline.prompt_encoder([open(prompt_file, encoding="utf-8").read()])[0].audio_encoding
        shape = AudioLatentShape.from_duration(batch=1, duration=float(seconds)).to_torch_shape()
        _, state = pipeline.stage(
            denoiser=SimpleDenoiser(),
            sigmas=DISTILLED_SIGMAS.to(dtype=torch.float32, device=pipeline.device),
            noiser=GaussianNoiser(generator=torch.Generator(device=pipeline.device).manual_seed(10)),
            modalities=VideoAudio(
                audio=ModalitySpec(latent=torch.zeros(*shape, device=pipeline.device, dtype=pipeline.dtype), conditioning_fps=24.0, context=context)
            ),
        )
        saved["sound"] = pipeline.audio_decoder(state.latent).waveform.float().cpu().contiguous()
    save_file(saved, out)


def guided(folder: str, prompt_file: str, out: str, fine: str = "") -> None:
    """Steps 0 and 2 of the dev model's guided first stage (`TI2VidTwoStagesPipeline`, 4 steps; with `fine`, the first
    two evaluations of `TI2VidTwoStagesHQPipeline`, the distilled LoRA at 0.25 in its weights), 1536 x 1024, 49 frames
    at 24 a second, seed 10: `step.{n}.{video|audio}` (as given), each pass's result (`.cond`, `.uncond`, `.ptb`,
    `.mod`), the guided one (`.x0`), `step.{n}.sigma`, and both contexts (`context.{video|audio}[.negative]`)."""
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
    from ltx_pipelines.ti2vid_two_stages import TI2VidTwoStagesPipeline
    from ltx_pipelines.ti2vid_two_stages_hq import TI2VidTwoStagesHQPipeline
    from ltx_pipelines.utils import constants, denoisers
    from ltx_pipelines.utils.blocks import prompt_encoder

    class Enough(Exception):
        pass

    saved: dict[str, torch.Tensor] = {}
    steps, calls = (0, 1) if fine else (0, 2), [0]
    keep = lambda name, tensor: saved.__setitem__(name, tensor.detach().to("cpu").contiguous().clone())  # noqa: E731
    real_prompt, real_guided = prompt_encoder.PromptEncoder.__call__, denoisers._guided_denoise

    def prompt_call(self, prompts, **kwargs):
        result = real_prompt(self, prompts, **kwargs)
        for context, end in zip(result, ("", ".negative")):
            keep(f"context.video{end}", context.video_encoding[0])
            keep(f"context.audio{end}", context.audio_encoding[0])
        return result

    def denoise(transformer, video_state, audio_state, sigma, *args, **kwargs):
        n = calls[0]
        calls[0] += 1
        result = real_guided(transformer, video_state, audio_state, sigma, *args, **kwargs)
        if n in steps:
            keep(f"step.{n}.sigma", sigma.reshape(1).float())
            for name, state, made in (("video", video_state, result.video), ("audio", audio_state, result.audio)):
                keep(f"step.{n}.{name}", state.latent[0])
                keep(f"step.{n}.{name}.x0", made.denoised[0])
                for which in ("cond", "uncond", "ptb", "mod"):
                    if isinstance(getattr(made, which), torch.Tensor):
                        keep(f"step.{n}.{name}.{which}", getattr(made, which)[0])
        print(f"step {n}: sigma {float(sigma):.6f}", flush=True)
        if n == steps[-1]:
            raise Enough
        return result

    prompt_encoder.PromptEncoder.__call__, denoisers._guided_denoise = prompt_call, denoise
    m = folder.rstrip("/")
    lora = [LoraPathStrengthAndSDOps(f"{m}/loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors", 1.0, LTXV_LORA_COMFY_RENAMING_MAP)]
    paths = split(folder, "dev")
    upsampler = f"{m}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
    if fine:
        params = constants.LTX_2_3_HQ_PARAMS
        pipeline = TI2VidTwoStagesHQPipeline(model_paths=paths, distilled_lora=lora, distilled_lora_strength_stage_1=0.25,
                                             distilled_lora_strength_stage_2=0.5, spatial_upsampler_path=upsampler, loras=())
    else:
        params = constants.LTX_2_3_PARAMS
        pipeline = TI2VidTwoStagesPipeline(model_paths=paths, distilled_lora=lora, spatial_upsampler_path=upsampler, loras=[])
    try:
        with torch.inference_mode():
            pipeline(open(prompt_file, encoding="utf-8").read(), constants.DEFAULT_NEGATIVE_PROMPT, 10, 1024, 1536, 24.0, 4,
                     params.video_guider_params, params.audio_guider_params, [], num_frames=49)
    except Enough:
        pass
    for name, tensor in saved.items():
        print(name, tuple(tensor.shape))
    save_file(saved, out)


def dfr(folder: str, prompt_file: str, out: str, height: str, width: str, frames: str, rounds: str = "1") -> None:
    """Their `DFRPipeline` (seed 10, the Pixel-Spatial-Upscaler as its detailing LoRA, the diffusion autoencoder) with
    `rounds` temporal upscalings. Saved: calls 0 and 6 (the first stage), 8 and 10 (the second), and the first two of
    each of the first round's tiles (`recorded`, each with `.marked`: the tokens given the keyframes' vector); each
    stage's latent and generated keyframes (`s1`, `s2`, `t1`..., `.keyframes`, `.positions`) and `s1.sound`; the temporal upscaler's first
    input and output (`temporal.in`, `temporal.out`); the `frames` and the `sound`."""
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
    from ltx_pipelines import dfr_pipeline
    from ltx_pipelines.utils import denoisers
    from ltx_pipelines.utils.types import OffloadMode

    windows_host_buffers()
    saved: dict[str, torch.Tensor] = {}
    steps = (0, 6, 8, 10, 11, 12, 15, 16)
    recorded(saved, steps)
    calls, real = [0], denoisers.SimpleDenoiser.__call__

    def denoise(self, transformer, video_state, *args, **kwargs):
        if calls[0] in steps and video_state.keyframes_mask is not None:
            saved[f"step.{calls[0]}.video.marked"] = video_state.keyframes_mask[0].reshape(-1).float().cpu().contiguous().clone()
        calls[0] += 1
        return real(self, transformer, video_state, *args, **kwargs)

    denoisers.SimpleDenoiser.__call__ = denoise
    m = folder.rstrip("/")
    paths = split(folder)
    paths = type(paths).from_split(
        transformer_path=paths.transformer(), text_encoder_path=f"{m}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        video_vae_path=f"{m}/vae/ltx-2.5-video-vae-bf16.safetensors", audio_vae_path=f"{m}/vae/ltx-2.5-audio-vae-bf16.safetensors",
    )
    upscaler = f"{m}/latent_upscale_models/ltx-2.5-latent"
    pipeline = dfr_pipeline.DFRPipeline(
        model_paths=paths,
        spatial_upsampler_path=f"{upscaler}-spatial-upscaler-x2-bf16-1.0.safetensors",
        temporal_upsampler_path=f"{upscaler}-temporal-upscaler-x2-bf16-1.0.safetensors",
        loras=[],
        detailing_lora=[LoraPathStrengthAndSDOps(f"{m}/loras/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors", 1.0, LTXV_LORA_COMFY_RENAMING_MAP)],
        offload_mode=OffloadMode.DISK if LEAN else OffloadMode.CPU,
    )

    def sink(name, *, latent, keyframes, positions, **shape):
        saved[name] = latent[0].detach().cpu().contiguous().clone()
        saved[f"{name}.keyframes"] = keyframes[0].detach().cpu().contiguous().clone()
        saved[f"{name}.positions"] = torch.tensor([float(p) for p in positions])

    pipeline._stage_latent_sink = sink
    first = dfr_pipeline.denoise_stage1

    def stage1(**kwargs):
        result = first(**kwargs)
        sink("s1", latent=result.video_state.latent, keyframes=torch.cat(list(result.keyframes.values()), dim=2), positions=list(result.keyframes))
        saved["s1.sound"] = result.audio_state.latent[0].detach().cpu().contiguous().clone()
        return result

    dfr_pipeline.denoise_stage1 = stage1
    upsample = pipeline.temporal_upsampler

    def temporal(latent):
        result = upsample(latent)
        if "temporal.in" not in saved:
            saved["temporal.in"], saved["temporal.out"] = (v[0].detach().cpu().contiguous().clone() for v in (latent, result))
        return result

    pipeline.temporal_upsampler = temporal
    begun = time.time()
    with torch.inference_mode():
        result = pipeline(open(prompt_file, encoding="utf-8").read(), 10, int(height), int(width), 24.0, [], num_frames=int(frames), temporal_upscalings=int(rounds))
        saved["frames"] = torch.cat([chunk.to("cpu") for chunk in result.video]).contiguous()
    saved["sound"] = result.audio.waveform.float().cpu().contiguous()
    print(f"the pipeline: {time.time() - begun:.1f} s, {calls[0]} calls")
    for name, tensor in saved.items():
        print(name, tuple(tensor.shape), tensor.dtype)
    save_file(saved, out)


def decode(folder: str, dfr_file: str, out: str, mode: str = "combined_compile") -> None:
    """The diffusion decoder (`DiffusionVideoDecoder`, untiled) on pieces of a `dfr` dump's `t1`, in float32: `large`
    (5 x 8 x 10 latent cells, wider than every window) and `small` (1 x 3 x 4, padded to the windows), each without
    keyframes and (`.keys`) with those of `t1.keyframes`. Saved for each: the `latent`, the `noise` (and `noise.keys`,
    the keyframes'), what each stage and the blocks 0, 3 and 7 make (`stage.1`..`stage.4`, `block.N`; `.keys` of the
    keyframes; tokens in frames, rows, columns), the `pixels` in -1..1, and `pixels.bf16`, a bf16 run's on that noise.
    The layers' results are saved in bf16. `clip` is the whole `t1` in bf16: latent, noise and pixels only (as bytes), and
    `clip.tiled` its pixels by their pipelines' tiling, on noise of its own. Their `combined_compile` way unless `mode`
    says otherwise, not compiled (`TORCHDYNAMO_DISABLE=1`): the `chunked` ones attend in four slabs of columns whose
    outer borders are padded with copies, "a deliberate approximation" of the model at the clip's left and right."""
    from ltx_core.model.video_vae.keyframes import DecodeKeyframes
    from ltx_core.model.video_vae.transformer import DiffVAEMode
    from ltx_pipelines.utils.blocks.video_decoder import VideoDecoder
    from ltx_pipelines.utils.helpers import tiling_config_for_vae
    from safetensors.torch import load_file

    windows_host_buffers()
    vae = f"{folder.rstrip('/')}/vae/ltx-2.5-video-vae-bf16.safetensors"
    dumped = load_file(dfr_file)
    device = torch.device("cuda")
    saved: dict[str, torch.Tensor] = {}
    latent, planes, places = dumped["t1"], dumped["t1.keyframes"], dumped["t1.positions"]
    print("keyframes at", places.tolist())
    cases = {"large": latent[:, :5, 4:12, 6:16], "small": latent[:, 2:3, 5:8, 7:11]}
    crops = {"large": planes[:, :, 4:12, 6:16], "small": planes[:, :, 5:8, 7:11]}
    keep: dict[str, torch.Tensor] | None = None
    noises: list[torch.Tensor] = []
    real_randn = torch.randn

    def randn(size, *, dtype=None, generator=None, device=None, **kwargs):
        made = real_randn(tuple(size), generator=torch.Generator().manual_seed(100 + len(noises)))
        noises.append(made)
        return made.to(dtype=dtype, device=device)

    def note(name, tensor):
        if keep is not None:
            keep[name] = tensor[0].detach().float().cpu().contiguous().clone()

    with torch.inference_mode():
        for dtype in (torch.float32, torch.bfloat16):
            decoder = VideoDecoder(vae, dtype, device, diffvae_optimization=DiffVAEMode(mode))._prepared_builder().build(device=device, dtype=dtype).eval()
            block = decoder.diff_blocks[0]
            print(type(decoder).__name__, type(block).__name__, type(block.attn.attention_function).__name__, "x0 steps", decoder.default_inference_timesteps.tolist())
            print("least latent", decoder.stage_min_tile_sizes, "least stage-4 tile", decoder.tile_min_sizes, "halos", decoder.tile_halos)
            for i in range(3):
                calls = []

                def hook(module, args, result, i=i, calls=calls):
                    calls.append(result)
                    if keep is not None and result.shape[0] == 1 and f"stage.{i + 1}" not in keep:
                        note(f"stage.{i + 1}", result)
                    elif keep is not None:
                        keep[f"stage.{i + 1}.keys"] = result[:, 0].detach().float().cpu().contiguous().clone()

                decoder.upsamples[i].register_forward_hook(hook)
            four, four_keys = decoder.forward_stage_4, decoder.forward_stage_4_with_keyframes

            def stage4(*args, **kwargs):
                result = four(*args, **kwargs)
                note("stage.4", result)
                return result

            def stage4_keys(*args, **kwargs):
                result, stream = four_keys(*args, **kwargs)
                note("stage.4", result)
                note("stage.4.keys", stream.x)
                return result, stream

            decoder.forward_stage_4, decoder.forward_stage_4_with_keyframes = stage4, stage4_keys
            names = ["forward_x_ctx" if hasattr(decoder.diff_blocks[0], "forward_x_ctx") else "forward_combined"]
            names.append(f"{names[0]}_with_keyframes")
            for i in (0, 3, 7):
                one, two = [getattr(decoder.diff_blocks[i], name) for name in names]

                def plain(*args, one=one, i=i, **kwargs):
                    result = one(*args, **kwargs)
                    note(f"block.{i}", result)
                    return result

                def joint(*args, two=two, i=i, **kwargs):
                    result, keys = two(*args, **kwargs)
                    note(f"block.{i}", result)
                    note(f"block.{i}.keys", keys)
                    return result, keys

                for name, call in zip(names, (plain, joint)):
                    setattr(decoder.diff_blocks[i], name, call)
            for name in cases:
                for keys in (False, True):
                    label = f"{name}.with" if keys else name
                    keep = {}
                    noises.clear()
                    torch.randn = randn
                    z = cases[name][None].to(device, dtype)
                    if keys:
                        frames = DecodeKeyframes(latents=crops[name][None].to(device, dtype), pixel_frame_indices=places.long())
                        pixels = torch.cat(list(decoder._decode_pixels_with_keyframes(z, frames)), dim=2)
                    else:
                        pixels = torch.cat(list(decoder._decode_pixels(z)), dim=2)
                    torch.randn = real_randn
                    pixels = pixels[0].float().cpu().contiguous()
                    if dtype == torch.bfloat16:
                        apart = lambda a, b: ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()
                        print(label, "bf16 layer by layer:", {k: round(apart(v, saved[f"{label}.{k}"]), 5) for k, v in keep.items()})
                        exact = saved[f"{label}.pixels"]
                        print(f"{label}: bf16 {((pixels - exact).pow(2).mean().sqrt() / exact.pow(2).mean().sqrt()).item():.4f} of rms from f32")
                        saved[f"{label}.pixels.bf16"] = pixels
                        continue
                    keep = {k: v.to(torch.bfloat16) for k, v in keep.items()}
                    keep["latent"], keep["pixels"], keep["noise"] = cases[name].contiguous().clone(), pixels, noises[0][0].contiguous()
                    if keys:
                        keep["keys"], keep["positions"], keep["noise.keys"] = crops[name].contiguous().clone(), places.clone(), noises[1][0].contiguous()
                    saved.update({f"{label}.{k}": v for k, v in keep.items()})
            keep = None
            torch.cuda.empty_cache()
        z, crop = latent[None].to(device, dtype), planes[None].to(device, dtype)
        tiling = tiling_config_for_vae(vae, height=latent.shape[2] * 32, width=latent.shape[3] * 32, num_frames=latent.shape[1] * 8 - 7, device=device)
        for keys in (False, True):
            label = "clip.with" if keys else "clip"
            noises.clear()
            torch.randn = randn
            frames = DecodeKeyframes(latents=crop, pixel_frame_indices=places.long())
            made = decoder._decode_pixels_with_keyframes(z, frames) if keys else decoder._decode_pixels(z)
            pixels = torch.cat([chunk.cpu() for chunk in made], dim=2)
            torch.randn = real_randn
            saved[f"{label}.noise"] = noises[0][0].to(torch.bfloat16).contiguous()
            if keys:
                saved[f"{label}.noise.keys"] = noises[1][0].contiguous()
            tiled = torch.cat([chunk.cpu() for chunk in decoder.decode_video(z, tiling, torch.Generator(device).manual_seed(1), keyframes=frames if keys else None)])
            for name, frames in ((f"{label}.pixels", pixels[0].permute(1, 2, 3, 0).float() * 0.5 + 0.5), (f"{label}.tiled", tiled.float())):
                saved[name] = (frames.clamp(0, 1) * 255).round().to(torch.uint8).contiguous()
            print(label, "tiles", tiling.frames.tile_size, tiling.height.tile_size, tiling.width.tile_size)
        saved["clip.latent"], saved["clip.keys"], saved["clip.positions"] = latent.clone(), planes.clone(), places.clone()
    for name, tensor in saved.items():
        print(name, tuple(tensor.shape), tensor.dtype)
    save_file(saved, out)


def decode_time(folder: str, dfr_file: str, mode: str = "chunked_eager") -> None:
    """The makers' time and memory for decoding clips by the diffusion decoder, tiled as their pipelines tile them."""
    from ltx_core.model.video_vae.keyframes import DecodeKeyframes
    from ltx_core.model.video_vae.transformer import DiffVAEMode
    from ltx_pipelines.utils.blocks.video_decoder import VideoDecoder
    from ltx_pipelines.utils.helpers import tiling_config_for_vae
    from safetensors.torch import load_file

    windows_host_buffers()
    vae = f"{folder.rstrip('/')}/vae/ltx-2.5-video-vae-bf16.safetensors"
    device, dtype = torch.device("cuda"), torch.bfloat16
    source = load_file(dfr_file)["t1"][None].to(device, dtype)
    how = DiffVAEMode(mode)
    with torch.inference_mode():
        decoder = VideoDecoder(vae, dtype, device, diffvae_optimization=how)._prepared_builder().build(device=device, dtype=dtype).eval()
        print(mode, type(decoder.diff_blocks[0] if hasattr(decoder.diff_blocks, "__getitem__") else decoder.diff_blocks).__name__)
        for height, width, frames in ((640, 960, 73), (1088, 1920, 121)):
            cells = ((frames + 7) // 8, height // 32, width // 32)
            z = source.repeat(1, 1, 2, 3, 3)[:, :, : cells[0], : cells[1], : cells[2]]
            for keys in (False, True):
                tiling = tiling_config_for_vae(vae, height=height, width=width, num_frames=frames, diffvae_optimization=how, device=device, keyframes=keys)
                extra = {}
                if keys:
                    places = torch.arange(24, frames, 24)
                    extra["keyframes"] = DecodeKeyframes(latents=z[:, :, places // 8], pixel_frame_indices=places)
                for turn in range(2):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    begun = time.time()
                    count = sum(chunk.shape[0] for chunk in decoder.decode_video(z, tiling, torch.Generator(device).manual_seed(1), **extra))
                    torch.cuda.synchronize()
                    took = time.time() - begun
                print(f"{width}x{height}, {count} frames{', keyframes' if keys else ''}: {took:.2f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB at most, tiles {tiling.frames.tile_size} x {tiling.height.tile_size} x {tiling.width.tile_size}", flush=True)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if "--tile" in args:
        i = args.index("--tile")
        TILE = [int(v) for v in args[i + 1].split(",")]
        del args[i : i + 2]
    {"states": states, "video": video, "exact": exact, "audio": audio, "encode": encode, "iclora": iclora, "images": images, "hdr": hdr, "listen": listen, "retake": retake, "sound": sound, "guided": guided, "dfr": dfr, "decode": decode, "decode-time": decode_time}[mode](*args)
