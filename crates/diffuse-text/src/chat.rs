//! The wrappers image models put around a prompt before their text encoder reads it.

use crate::Tokenizer;

/// What FLUX.2 Klein wraps a prompt in, `{}` being the prompt: one user turn of Qwen3's chat, and the opening of
/// the answer with its thinking left empty.
pub const KLEIN_TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// Z-Image's form of a prompt: the chat template with thinking on (`enable_thinking=True`), which adds nothing
/// after the assistant's turn opens.
pub const Z_IMAGE_TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";

/// Krea 2's form of a prompt: its makers' system turn, the prompt as the user's, the assistant's turn opened. The
/// transformer reads the states from [`KREA_DROPPED`] on: the prompt's own tokens and what closes its turn.
pub const KREA_TEMPLATE: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";

/// The tokens of [`KREA_TEMPLATE`] before the prompt.
pub const KREA_DROPPED: usize = 34;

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

    /// The ids of `text` inside Krea 2's wrapper, unpadded.
    pub fn encode_krea(&self, text: &str) -> Vec<u32> {
        self.encode(&KREA_TEMPLATE.replacen("{}", text, 1))
    }

    /// The ids of `text` inside Z-Image's wrapper, unpadded: Z-Image reads only the prompt's own tokens.
    pub fn encode_z_image(&self, text: &str) -> Vec<u32> {
        self.encode(&z_image_prompt(text))
    }
}
