//! The models diffuse-rs runs. A model is laid out as kernels and the buffers each reads and writes; running
//! them is the device's part (`diffuse-vk`), reading their weights the weight files' (`diffuse-weights`).

pub mod ace_decoder;
pub mod ace_dit;
pub mod ace_lm;
pub mod ace_music;
pub mod flux2;
pub mod flux2_vae;
pub mod flux3;
pub mod gemma4;
pub mod hdr;
pub mod ideogram;
pub mod ideogram_pipeline;
pub mod inputs;
pub mod kandinsky_flash;
pub mod kandinsky_sr;
pub mod kandinsky_sr_pipeline;
pub mod klein;
pub mod krea2;
pub mod krea2_pipeline;
pub mod load;
pub mod lora;
pub mod ltx;
pub mod ltx_audio;
pub mod ltx_chunks;
pub mod ltx_dfr;
pub mod ltx_listen;
pub mod ltx_pipeline;
pub mod ltx_tokens;
pub mod ltx_transformer;
pub mod ltx_video;
pub mod moss;
pub mod moss_pipeline;
pub mod parts;
pub mod progress;
pub mod qwen25vl;
pub mod qwen3;
pub mod qwen_image;
pub mod qwen_image_pipeline;
pub mod qwen_vae;
pub mod resample;
pub mod sampler;
pub mod stream;
pub mod tiles;
pub mod zimage;
pub mod zimage_pipeline;

mod affine;
