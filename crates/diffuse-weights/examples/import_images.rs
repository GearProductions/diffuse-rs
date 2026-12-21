//! Reuse local BF16 image packs. This is a one-time layout conversion, with
//! no inference runtime dependency. The CLI also accepts the original weights.
use anyhow::{Context, Result, bail, ensure};
use diffuse_weights::{Dtype, TensorData, WeightFile, write_safetensors};
use std::borrow::Cow;
use std::path::Path;

fn klein(name: &str) -> Result<String> {
    let s = name.trim_end_matches(".weight");
    let value = match s {
        "context_embedder" => "txt_in",
        "x_embedder" => "img_in",
        "norm_out.linear" => "final_layer.adaLN_modulation.1",
        "proj_out" => "final_layer.linear",
        "time_guidance_embed.linear_1" => "time_in.in_layer",
        "time_guidance_embed.linear_2" => "time_in.out_layer",
        _ if s.ends_with("_modulation.linear") || s.starts_with("double_stream_modulation_") => return Ok(name.replace(".linear.", ".lin.")),
        _ if s.starts_with("single_transformer_blocks.") => {
            return Ok(name
                .replace("single_transformer_blocks.", "single_blocks.")
                .replace("attn.norm_q.weight", "norm.query_norm.scale")
                .replace("attn.norm_k.weight", "norm.key_norm.scale")
                .replace("attn.to_qkv_mlp_proj", "linear1")
                .replace("attn.to_out", "linear2"));
        }
        _ if s.starts_with("transformer_blocks.") => {
            let mut pieces = s.splitn(3, '.');
            pieces.next();
            let index = pieces.next().context("missing index")?;
            let suffix = pieces.next().context("missing suffix")?;
            let field = match suffix {
                "attn.to_out" => "img_attn.proj.weight",
                "attn.to_add_out" => "txt_attn.proj.weight",
                "attn.norm_added_k" => "txt_attn.norm.key_norm.scale",
                "attn.norm_added_q" => "txt_attn.norm.query_norm.scale",
                "attn.norm_k" => "img_attn.norm.key_norm.scale",
                "attn.norm_q" => "img_attn.norm.query_norm.scale",
                "attn.add_q_proj" => "txt_attn.qkv.weight",
                "attn.to_q" => "img_attn.qkv.weight",
                "ff.linear_in" => "img_mlp.0.weight",
                "ff.linear_out" => "img_mlp.2.weight",
                "ff_context.linear_in" => "txt_mlp.0.weight",
                "ff_context.linear_out" => "txt_mlp.2.weight",
                _ => bail!("unexpected Klein tensor {name}"),
            };
            return Ok(format!("double_blocks.{index}.{field}"));
        }
        _ => bail!("unexpected Klein tensor {name}"),
    };
    Ok(format!("{value}.weight"))
}
fn convert(root: &Path, out: &Path, kind: &str, target: &str) -> Result<()> {
    let dest = out.join(target);
    ensure!(!dest.exists(), "{} already exists", dest.display());
    std::fs::create_dir_all(dest.parent().unwrap())?;
    let mut files = vec![];
    for i in 0.. {
        let path = root.join(kind).join(format!("{i}.safetensors"));
        if !path.is_file() {
            break;
        }
        files.push(WeightFile::open(path)?);
    }
    ensure!(!files.is_empty(), "no shards in {kind}");
    let mut tensors = vec![];
    for file in &files {
        for tensor in file.tensors() {
            let name = &tensor.name;
            if name == "rotary_emb.inv_freq" {
                continue;
            }
            ensure!(tensor.dtype == Dtype::BF16, "expected BF16 in {kind}: {name}");
            let mut shape = tensor.shape.clone();
            let data = file.bytes(name)?;
            let mut bytes = Cow::Borrowed(data);
            let key = match kind {
                "klein/text_encoder" => format!("model.{name}"),
                "klein/transformer" => {
                    if name.contains(".attn.add_k_proj.")
                        || name.contains(".attn.add_v_proj.")
                        || name.contains(".attn.to_k.")
                        || name.contains(".attn.to_v.")
                    {
                        continue;
                    }
                    if name.contains(".attn.to_q.") || name.contains(".attn.add_q_proj.") {
                        let mut qkv = data.to_vec();
                        for letter in ["k", "v"] {
                            let other = name.replace("_q", &format!("_{letter}"));
                            let shard = files.iter().find(|f| f.get(&other).is_some()).context("incomplete QKV")?;
                            ensure!(shard.get(&other).unwrap().shape == shape, "mismatched QKV");
                            qkv.extend_from_slice(shard.bytes(&other)?);
                        }
                        bytes = Cow::Owned(qkv);
                        shape[0] *= 3;
                    }
                    if name == "norm_out.linear.weight" {
                        let (scale, shift) = data.split_at(data.len() / 2);
                        bytes = Cow::Owned([shift, scale].concat());
                    }
                    klein(name)?
                }
                "z-image/transformer" => name
                    .replace("all_final_layer.2-1.adaLN_modulation.0.", "all_final_layer.2-1.adaLN_modulation.1.")
                    .replace("t_embedder.linear1.", "t_embedder.mlp.0.")
                    .replace("t_embedder.linear2.", "t_embedder.mlp.2."),
                _ => {
                    if let [o, h, w, c] = shape[..] {
                        let mut reordered = vec![0; data.len()];
                        let taps = (h * w) as usize;
                        for (i, pair) in data.as_chunks::<2>().0.iter().enumerate() {
                            let j = i / (taps * c as usize) * taps * c as usize + i % c as usize * taps + (i / c as usize) % taps;
                            reordered[2 * j..2 * j + 2].copy_from_slice(pair);
                        }
                        bytes = Cow::Owned(reordered);
                        shape = vec![o, c, h, w];
                    }
                    name.replace(".to_out.weight", ".to_out.0.weight")
                        .replace(".to_out.bias", ".to_out.0.bias")
                        .replace("conv_in.conv2d.", "conv_in.")
                        .replace("conv_out.conv2d.", "conv_out.")
                        .replace("conv_in.conv.", "conv_in.")
                        .replace("conv_out.conv.", "conv_out.")
                        .replace("conv_norm_out.norm.", "conv_norm_out.")
                }
            };
            tensors.push((key, shape, bytes));
        }
    }
    eprintln!("{} tensors to {target}", tensors.len());
    let data: Vec<_> = tensors.iter().map(|(name, shape, data)| TensorData { name, shape, data, dtype: Dtype::BF16 }).collect();
    write_safetensors(dest, &data, &Default::default())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(args.len() == 3, "import_images <BF16 packs> <new output folder>");
    for (kind, target) in [
        ("klein/text_encoder", "qwen_3_4b.safetensors"),
        ("klein/transformer", "flux-2-klein-4b.safetensors"),
        ("klein/vae", "flux2-vae.safetensors"),
        ("z-image/transformer", "Z-Image/transformer/model.safetensors"),
        ("z-image/vae", "Z-Image/vae/diffusion_pytorch_model.safetensors"),
    ] {
        convert(Path::new(&args[1]), Path::new(&args[2]), kind, target)?;
    }
    Ok(())
}
