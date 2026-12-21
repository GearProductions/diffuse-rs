//! Prompts to token ids for the text encoders of diffuse-rs.
//!
//! A text encoder reads ids, not text, and only the ids its tokenizer would have given it: this crate reproduces
//! those tokenizers id for id, from their published vocabulary files, with no Python and no C behind it. The first
//! is Qwen3's ([`Tokenizer::qwen3`]), the byte-level BPE of GPT-2 with Qwen's rules for cutting text:
//!
//! 1. the added tokens (`<|im_start|>`, `<think>`...) are taken out of the text as written;
//! 2. what is between them is composed (Unicode NFC);
//! 3. and cut into pieces: a word with the space before it, a digit, a run of punctuation, white space;
//! 4. each piece becomes its UTF-8 bytes, and neighbouring tokens merge in the order the vocabulary learnt them.
//!
//! ```
//! let tokenizer = diffuse_text::Tokenizer::qwen3()?;
//! assert_eq!(tokenizer.encode("a cat"), [64, 8251]);
//! let (ids, mask) = tokenizer.encode_klein("a cat", 512);
//! assert_eq!((ids.len(), mask.iter().sum::<u32>()), (512, 14));
//! # anyhow::Ok(())
//! ```

mod added;
mod bpe;
mod chat;
mod pieces;
mod sentencepiece;

pub use bpe::Tokenizer;
pub use chat::{KLEIN_TEMPLATE, KREA_DROPPED, KREA_TEMPLATE, MOSS_TEMPLATE, Z_IMAGE_TEMPLATE, klein_prompt, moss_prompt, z_image_prompt};
pub use sentencepiece::SentencePiece;
