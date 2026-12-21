//! The wrappers image models put around a prompt before their text encoder reads it.

use crate::Tokenizer;

/// What FLUX.2 Klein wraps a prompt in, `{}` being the prompt: one user turn of Qwen3's chat, and the opening of
/// the answer with its thinking left empty.
pub const KLEIN_TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// Z-Image's form of a prompt: the chat template with thinking on (`enable_thinking=True`), which adds nothing
/// after the assistant's turn opens.
pub const Z_IMAGE_TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";

/// MOSS-Image's form of a prompt: Qwen3.5's chat template with thinking on, which opens the thinking.
pub const MOSS_TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n";

/// A prompt in MOSS-Image's form (the template trims it).
pub fn moss_prompt(text: &str) -> String {
    MOSS_TEMPLATE.replacen("{}", text.trim(), 1)
}

/// A prompt in Z-Image's form.
pub fn z_image_prompt(text: &str) -> String {
    Z_IMAGE_TEMPLATE.replacen("{}", text, 1)
}

/// `text` as FLUX.2 Klein's text encoder reads it: inside [`KLEIN_TEMPLATE`].
pub fn klein_prompt(text: &str) -> String {
    KLEIN_TEMPLATE.replacen("{}", text, 1)
}

impl Tokenizer {
    /// The ids of `text` inside FLUX.2 Klein's wrapper, cut or padded on the right to exactly `len` (the reference
    /// pipeline's is 512), and the attention mask: 1 where there is a token, 0 where there is padding.
    pub fn encode_klein(&self, text: &str, len: usize) -> (Vec<u32>, Vec<u32>) {
        self.pad_to(self.encode(&klein_prompt(text)), len)
    }

    /// The ids of `text` inside Z-Image's wrapper, unpadded: Z-Image reads only the prompt's own tokens.
    pub fn encode_z_image(&self, text: &str) -> Vec<u32> {
        self.encode(&z_image_prompt(text))
    }
}
