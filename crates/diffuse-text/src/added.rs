//! The tokens a vocabulary adds beside its merges (`<|im_start|>`, `<think>`...): found in the text as written,
//! before anything else looks at it.

use std::ops::Range;

use anyhow::{Context, Result, bail};
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

/// One added token, with the flags `tokenizer_config.json` gives it.
#[derive(Clone, Debug)]
pub(crate) struct AddedToken {
    pub id: u32,
    /// The text of the token as a prompt writes it.
    pub content: String,
    /// The white space before the token belongs to it (it is dropped).
    lstrip: bool,
    /// The white space after the token belongs to it (it is dropped).
    rstrip: bool,
    /// Only a match that no word character touches counts.
    single_word: bool,
    /// Looked for in the normalised text instead of the text as written.
    normalized: bool,
}

/// A stretch of text: an added token, or text for the merges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part<'a> {
    Token(u32),
    Text(&'a str),
}

/// The added tokens of a vocabulary.
#[derive(Clone, Debug)]
pub(crate) struct AddedTokens {
    /// Longest first, so that the first match at a place is the longest.
    tokens: Vec<AddedToken>,
    /// Whether a token looked for in the text as written, or in the normalised text, starts with this byte.
    starts: [[bool; 256]; 2],
}

impl AddedTokens {
    /// Reads `added_tokens_decoder` of a `tokenizer_config.json`: id to `{content, lstrip, rstrip, ...}`.
    pub fn from_config(config: &Value) -> Result<AddedTokens> {
        let mut tokens = Vec::new();
        if let Some(listed) = config.get("added_tokens_decoder").and_then(Value::as_object) {
            for (id, token) in listed {
                let id: u32 = id.parse().ok().with_context(|| format!("tokenizer_config.json: the added token id `{id}` is not a number"))?;
                let Some(content) = token.get("content").and_then(Value::as_str) else {
                    bail!("tokenizer_config.json: the added token {id} has no `content`");
                };
                let flag = |name: &str| token.get(name).and_then(Value::as_bool).unwrap_or(false);
                let normalized = flag("normalized");
                // `special` is not read: it only says whether a decoder may hide the token, and this one hides none.
                tokens.push(AddedToken {
                    id,
                    content: if normalized { content.nfc().collect() } else { content.to_owned() },
                    lstrip: flag("lstrip"),
                    rstrip: flag("rstrip"),
                    single_word: flag("single_word"),
                    normalized,
                });
            }
        }
        tokens.retain(|token| !token.content.is_empty());
        tokens.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));
        let mut starts = [[false; 256]; 2];
        for token in &tokens {
            starts[usize::from(token.normalized)][usize::from(token.content.as_bytes()[0])] = true;
        }
        Ok(AddedTokens { tokens, starts })
    }

    /// The tokens, longest first.
    pub fn iter(&self) -> impl Iterator<Item = &AddedToken> {
        self.tokens.iter()
    }

    /// Hands `text` to `each` in parts, in order: the added tokens found in it and the text between them.
    /// `normalized` chooses the tokens looked for: those matched after normalisation, or those matched before.
    ///
    /// As the reference does: the leftmost match wins, the longest at that place; a single-word token that a
    /// word character touches is passed over, and the search goes on after it.
    pub fn split<'a>(&self, text: &'a str, normalized: bool, mut each: impl FnMut(Part<'a>)) {
        let starts = &self.starts[usize::from(normalized)];
        let bytes = text.as_bytes();
        // Where the text not handed out yet starts, and where the next match may start.
        let (mut done, mut at) = (0, 0);
        while at < bytes.len() {
            if !starts[usize::from(bytes[at])] {
                at += 1;
                continue;
            }
            let here = &bytes[at..];
            let Some(token) = self.tokens.iter().find(|token| token.normalized == normalized && here.starts_with(token.content.as_bytes())) else {
                at += 1;
                continue;
            };
            let mut found: Range<usize> = at..at + token.content.len();
            at = found.end;
            if token.single_word && (text[..found.start].ends_with(is_word) || text[found.end..].starts_with(is_word)) {
                continue;
            }
            if token.lstrip {
                found.start = text[..found.start].trim_end().len().max(done);
            }
            if token.rstrip {
                let after = &text[found.end..];
                found.end += after.len() - after.trim_start().len();
            }
            if done < found.start {
                each(Part::Text(&text[done..found.start]));
            }
            each(Part::Token(token.id));
            // The search goes on from the end of the token itself: a token that starts with white space is still
            // found in the white space the one before it stripped, as in the reference.
            done = found.end;
        }
        if done < text.len() {
            each(Part::Text(&text[done..]));
        }
    }
}

/// A word character as the reference's `\w` has it: alphabetic, a mark, a decimal digit, a connector such as
/// the underscore, or one of the two joiners.
fn is_word(c: char) -> bool {
    use GeneralCategory::{ConnectorPunctuation, DecimalNumber, EnclosingMark, NonspacingMark, SpacingMark};
    c.is_alphabetic()
        || matches!(c.general_category(), DecimalNumber | ConnectorPunctuation | NonspacingMark | SpacingMark | EnclosingMark)
        || matches!(c, '\u{200c}' | '\u{200d}')
}

#[cfg(test)]
mod tests {
    use super::{AddedTokens, Part};
    use serde_json::json;

    fn parts<'a>(tokens: &AddedTokens, text: &'a str) -> Vec<Part<'a>> {
        let mut parts = Vec::new();
        tokens.split(text, false, |part| parts.push(part));
        parts
    }

    fn config(flags: serde_json::Value) -> AddedTokens {
        let mut token = json!({"content": "<x>"});
        for (name, value) in flags.as_object().into_iter().flatten() {
            token[name] = value.clone();
        }
        AddedTokens::from_config(&json!({"added_tokens_decoder": {"7": token, "8": {"content": "<x>>"}}})).unwrap()
    }

    #[test]
    fn the_longest_token_wins_and_the_text_between_is_kept() {
        let tokens = config(json!({}));
        assert_eq!(parts(&tokens, "a <x> b<x>>"), [Part::Text("a "), Part::Token(7), Part::Text(" b"), Part::Token(8)]);
        assert_eq!(parts(&tokens, "<x><x"), [Part::Token(7), Part::Text("<x")]);
        assert_eq!(parts(&tokens, ""), []);
    }

    #[test]
    fn stripping_takes_the_white_space_beside_the_token() {
        let tokens = config(json!({"lstrip": true, "rstrip": true}));
        assert_eq!(parts(&tokens, "a \n<x>\t b"), [Part::Text("a"), Part::Token(7), Part::Text("b")]);
        assert_eq!(parts(&tokens, "<x> <x>"), [Part::Token(7), Part::Token(7)]);
    }

    #[test]
    fn a_single_word_token_is_not_found_inside_a_word() {
        let tokens = config(json!({"single_word": true}));
        assert_eq!(parts(&tokens, "a<x> <x>_ <x>."), [Part::Text("a<x> <x>_ "), Part::Token(7), Part::Text(".")]);
    }
}
