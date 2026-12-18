//! BPE as SentencePiece trains it and Gemma's `tokenizer.json` writes it: spaces become `▁`, the text is merged
//! character by character (not byte by byte), and a character the vocabulary lacks becomes the tokens of its
//! UTF-8 bytes (`<0xE2>`...). Gemma's file splits nothing before the merges (its split is on spaces, which the
//! normaliser has already replaced), so the text between two added tokens is one piece.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

use crate::added::{AddedTokens, Part};
use crate::bpe::{Work, merge};

/// A SentencePiece BPE tokenizer: prompts to the ids of Gemma's vocabulary, and back.
pub struct SentencePiece {
    vocab: HashMap<String, u32>,
    /// The text of each id (`▁` for spaces), for decoding.
    tokens: Vec<String>,
    /// The token of each byte (`<0x00>` to `<0xFF>`), for the characters the vocabulary lacks.
    byte_ids: [u32; 256],
    merges: HashMap<(u32, u32), (u32, u32)>,
    added: AddedTokens,
    added_ids: HashMap<u32, String>,
    work: Mutex<Work>,
}

impl std::fmt::Debug for SentencePiece {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_struct("SentencePiece").field("tokens", &self.tokens.len()).field("merges", &self.merges.len()).finish_non_exhaustive()
    }
}

impl SentencePiece {
    /// From the text of a `tokenizer.json` whose model is BPE with byte fallback and whose normaliser replaces
    /// spaces with `▁` (Gemma's); anything else is refused rather than read wrong.
    pub fn from_json(text: &str) -> Result<SentencePiece> {
        let json: Value = serde_json::from_str(text).map_err(|e| anyhow!("tokenizer.json is not JSON: {e}"))?;
        let model = &json["model"];
        ensure!(model["type"] == "BPE" && model["byte_fallback"] == true, "the tokenizer is not BPE with byte fallback");
        let normaliser = &json["normalizer"];
        ensure!(
            normaliser["type"] == "Replace" && normaliser["pattern"]["String"] == " " && normaliser["content"] == "\u{2581}",
            "the tokenizer's normaliser is not SentencePiece's spaces to `▁`: {normaliser}"
        );
        let split = &json["pre_tokenizer"];
        ensure!(
            split.is_null() || (split["type"] == "Split" && split["pattern"]["String"] == " "),
            "the tokenizer cuts the text before merging it ({split}): not read here"
        );

        let listed = model["vocab"].as_object().context("tokenizer.json has no vocabulary")?;
        let mut vocab = HashMap::with_capacity(listed.len());
        let mut tokens = vec![String::new(); listed.len()];
        for (token, id) in listed {
            let id = id.as_u64().filter(|&id| (id as usize) < listed.len()).with_context(|| format!("the token `{token}` has a bad id: {id}"))?;
            vocab.insert(token.clone(), id as u32);
            tokens[id as usize] = token.clone();
        }
        let mut byte_ids = [0; 256];
        for byte in 0..=255u8 {
            let name = format!("<0x{byte:02X}>");
            byte_ids[usize::from(byte)] = *vocab.get(&name).with_context(|| format!("the vocabulary has no {name}"))?;
        }

        let listed = model["merges"].as_array().context("tokenizer.json has no merges")?;
        let mut merges = HashMap::with_capacity(listed.len());
        let mut joined = String::new();
        for (rank, pair) in listed.iter().enumerate() {
            let (left, right) = match pair {
                Value::Array(pair) if pair.len() == 2 => (pair[0].as_str().unwrap_or_default(), pair[1].as_str().unwrap_or_default()),
                Value::String(line) => line.split_once(' ').with_context(|| format!("merge {rank} is not two tokens: `{line}`"))?,
                other => bail!("merge {rank} is neither a pair nor a line: {other}"),
            };
            let id = |token: &str| vocab.get(token).copied().with_context(|| format!("merge {rank}: no token `{token}`"));
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            merges.insert((id(left)?, id(right)?), (rank as u32, id(&joined)?));
        }

        let mut added = serde_json::Map::new();
        for token in json["added_tokens"].as_array().map(Vec::as_slice).unwrap_or_default() {
            let id = token["id"].as_u64().context("an added token without an id")?;
            added.insert(id.to_string(), token.clone());
        }
        let added = AddedTokens::from_config(&serde_json::json!({ "added_tokens_decoder": added }))?;
        let added_ids = added.iter().map(|token| (token.id, token.content.clone())).collect();
        Ok(SentencePiece { vocab, tokens, byte_ids, merges, added, added_ids, work: Mutex::default() })
    }

    /// The ids of `text`. Nothing is put before or after; added tokens written in the text (`<bos>`) become their
    /// single id.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 1);
        let mut work = self.work.lock().unwrap_or_else(PoisonError::into_inner);
        // (Gemma's added tokens are all matched in the text as written; the normaliser runs on what is between.)
        self.added.split(text, false, |part| match part {
            Part::Token(id) => ids.push(id),
            Part::Text(text) => {
                let text = text.replace(' ', "\u{2581}");
                let mut start = Vec::with_capacity(text.len());
                for c in text.chars() {
                    let mut spelt = [0; 4];
                    let spelt = c.encode_utf8(&mut spelt);
                    match self.vocab.get(spelt as &str) {
                        Some(&id) => start.push(id),
                        None => start.extend(spelt.bytes().map(|byte| self.byte_ids[usize::from(byte)])),
                    }
                }
                merge(&self.merges, start.into_iter(), &mut work, &mut ids);
            }
        });
        ids
    }

    /// The text of `ids`: `▁` as spaces, byte tokens as their bytes. Added tokens are written out; unknown ids are
    /// skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(content) = self.added_ids.get(&id) {
                bytes.extend_from_slice(content.as_bytes());
            } else if let Some(byte) = self.byte_ids.iter().position(|&b| b == id) {
                bytes.push(byte as u8);
            } else if let Some(token) = self.tokens.get(id as usize) {
                bytes.extend_from_slice(token.replace('\u{2581}', " ").as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The id of a token as the vocabulary spells it (`▁cat`, `<bos>`).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added.iter().find(|added| added.content == token).map(|added| added.id).or_else(|| self.vocab.get(token).copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vocabulary of a few tokens with Gemma's rules.
    fn small() -> SentencePiece {
        let mut vocab = serde_json::Map::new();
        let mut add = |token: &str| {
            let id = vocab.len();
            vocab.insert(token.to_owned(), id.into());
        };
        add("<pad>");
        add("<bos>");
        for byte in 0..=255u8 {
            add(&format!("<0x{byte:02X}>"));
        }
        for token in ["a", "c", "t", "\u{2581}", "\u{2581}c", "at", "\u{2581}cat", "\u{2581}a"] {
            add(token);
        }
        let json = serde_json::json!({
            "model": { "type": "BPE", "byte_fallback": true, "vocab": vocab,
                       "merges": [["a", "t"], ["\u{2581}", "c"], ["\u{2581}c", "at"], ["\u{2581}", "a"]] },
            "normalizer": { "type": "Replace", "pattern": { "String": " " }, "content": "\u{2581}" },
            "pre_tokenizer": { "type": "Split", "pattern": { "String": " " }, "behavior": "MergedWithPrevious", "invert": false },
            "added_tokens": [ { "id": 0, "content": "<pad>", "special": true, "normalized": false, "lstrip": false, "rstrip": false, "single_word": false },
                              { "id": 1, "content": "<bos>", "special": true, "normalized": false, "lstrip": false, "rstrip": false, "single_word": false } ],
        });
        SentencePiece::from_json(&json.to_string()).unwrap()
    }

    #[test]
    fn spaces_merge_with_the_word_after_them_and_unknown_characters_fall_back_to_bytes() {
        let t = small();
        let id = |token: &str| t.token_id(token).unwrap();
        // "<bos>a cat é": the added token, then "a▁cat▁é" merged: a, ▁cat, ▁, and é's two bytes.
        let ids = t.encode("<bos>a cat \u{e9}");
        assert_eq!(ids, [1, id("a"), id("\u{2581}cat"), id("\u{2581}"), id("<0xC3>"), id("<0xA9>")]);
        assert_eq!(t.decode(&ids), "<bos>a cat \u{e9}");
        // The lowest rank merges first: "at" (0) before "▁c" + "at" can happen (2).
        assert_eq!(t.encode(" cat"), [id("\u{2581}cat")]);
    }
}
