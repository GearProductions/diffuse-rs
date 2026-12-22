//! Import the reverie-studio LTX-2.5 distilled affine Q4 pack. Keep the
//! large matrices packed and reverse the convolution layout once on disk.
use anyhow::{Result, ensure};
use diffuse_weights::{Dtype, TensorData, WeightFile, write_safetensors};
use std::borrow::Cow;
use std::path::Path;

fn name(part: &str, s: &str) -> String {
    match part {
        "text_encoder" => s.trim_start_matches("text_encoder.").into(),
        "transformer-distilled" => s
            .replacen("transformer.", "model.diffusion_model.", 1)
            .replace(".to_out.", ".to_out.0.")
            .replace("timestep_embedder.linear", "timestep_embedder.linear_")
            .replace("ff.proj_in.", "ff.net.0.proj.")
            .replace("ff.proj_out.", "ff.net.2."),
        "connector" => s.replacen("connector.", "model.diffusion_model.", 1),
        "spatial_upscaler_x2_v1_0" => s.trim_start_matches("spatial_upscaler_x2_v1_0.").into(),
        "audio_vae" => s.replace("._mean_of_means", ".mean-of-means").replace("._std_of_means", ".std-of-means"),
        "vocoder" if !s.starts_with("vocoder.bwe_generator.") && !s.starts_with("vocoder.mel_stft.") => s.replacen("vocoder.", "vocoder.vocoder.", 1),
        "vae_decoder_conv" | "vae_encoder_conv" | "vae_decoder_av" if s.contains(".per_channel_statistics.") => {
            if s.ends_with(".std") {
                "per_channel_statistics.std-of-means".into()
            } else {
                "per_channel_statistics.mean-of-means".into()
            }
        }
        "vae_decoder_conv" => s.replacen("vae_decoder_conv.", "decoder.", 1),
        "vae_decoder_av" => s.replacen("vae_decoder_av.", "decoder.", 1),
        "vae_encoder_conv" => s.replacen("vae_encoder_conv.", "encoder.", 1),
        _ => s.into(),
    }
}

fn convert(root: &Path, out: &Path, parts: &[&str], target: &str) -> Result<()> {
    let dest = out.join(target);
    ensure!(!dest.exists(), "{} already exists", dest.display());
    std::fs::create_dir_all(out)?;
    let files = parts.iter().map(|p| WeightFile::open(root.join(format!("{p}.safetensors")))).collect::<Result<Vec<_>>>()?;
    let mut tensors = vec![];
    if parts.contains(&"text_encoder") {
        let json = std::fs::read(root.join("tokenizer.json"))?;
        tensors.push(("tokenizer_json".to_string(), vec![json.len() as u64], Cow::Owned(json), Dtype::U8));
    }
    for (part, file) in parts.iter().zip(&files) {
        for t in file.tensors() {
            let s = &t.name;
            if *part == "vae_encoder_conv" && s.contains(".per_channel_statistics.") {
                continue;
            }
            let key = name(part, s);
            let mut shape = t.shape.clone();
            let data = file.bytes(s)?;
            let mut bytes = Cow::Borrowed(data);
            if matches!(*part, "audio_vae" | "vocoder" | "vae_decoder_conv" | "vae_encoder_conv" | "spatial_upscaler_x2_v1_0")
                && s.ends_with(".weight")
                && shape.len() >= 3
            {
                ensure!(t.dtype == Dtype::BF16 && !shape.contains(&0), "invalid convolution {s}");
                let o = shape[0] as usize;
                let c = shape.pop().unwrap() as usize;
                let taps = shape[1..].iter().product::<u64>() as usize;
                let transposed = s.contains(".ups.");
                let mut reordered = vec![0; data.len()];
                for n in 0..o {
                    for tap in 0..taps {
                        for channel in 0..c {
                            let i = (n * taps + tap) * c + channel;
                            let j = if transposed { (channel * o + n) * taps + tap } else { (n * c + channel) * taps + tap };
                            reordered[2 * j..2 * j + 2].copy_from_slice(&data[2 * i..2 * i + 2]);
                        }
                    }
                }
                shape.insert(1, c as u64);
                if transposed {
                    shape.swap(0, 1)
                }
                bytes = Cow::Owned(reordered);
            }
            tensors.push((key, shape, bytes, t.dtype.clone()));
        }
    }
    eprintln!("{} tensors to {target}", tensors.len());
    let data: Vec<_> = tensors.iter().map(|(name, shape, data, dtype)| TensorData { name, shape, data, dtype: dtype.clone() }).collect();
    let metadata = if parts.contains(&"text_encoder") || parts.contains(&"transformer-distilled") {
        [("diffuse.quantization".into(), "affine4-64".into())].into()
    } else {
        Default::default()
    };
    write_safetensors(dest, &data, &metadata)
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    let diffusion = args.len() == 4 && args[3] == "--diffusion";
    ensure!(args.len() == 3 || diffusion, "import_ltx <Q4 pack> <output folder> [--diffusion]");
    let root = Path::new(&args[1]);
    // This optional decoder has BF16 linear layers in the engine's layout already.
    if diffusion {
        return convert(root, Path::new(&args[2]), &["vae_decoder_av"], "ltx-2.5-video-vae-bf16.safetensors");
    }
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("quantize_config.json"))?)?;
    let quant = &config["quantization"];
    ensure!(quant["bits"] == 4 && quant["group_size"] == 64, "expected affine Q4 weights in groups of 64");
    for (parts, target) in [
        (&["text_encoder"][..], "gemma4-12b-ltx-q4.safetensors"),
        (&["transformer-distilled", "connector"][..], "ltx-2.5-distilled-q4.safetensors"),
        (&["spatial_upscaler_x2_v1_0"][..], "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
        (&["vae_decoder_conv", "vae_encoder_conv"][..], "ltx-2.5-video-vae-conv-bf16.safetensors"),
        (&["audio_vae", "vocoder"][..], "ltx-2.5-audio-vae-bf16.safetensors"),
    ] {
        convert(root, Path::new(&args[2]), parts, target)?;
    }
    Ok(())
}
