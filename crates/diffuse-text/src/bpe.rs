//! Byte-level BPE as GPT-2 and Qwen do it: text to bytes, then pairs merged in the order the vocabulary learnt them.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::Value;
use unicode_normalization::{UnicodeNormalization, is_nfc};

use crate::added::{AddedTokens, Part};
use crate::pieces::pieces;

/// No symbol: the end of a piece's chain, or a symbol already merged into the one before it.
const NONE: u32 = u32::MAX;
/// Pieces longer than this (in bytes) are not remembered: they are rare and seldom come twice.
const REMEMBERED_LEN: usize = 48;
/// The memory of pieces starts over when it holds this many.
const REMEMBERED_PIECES: usize = 1 << 16;
/// Past this, an id in a vocabulary file is a mistake, not a vocabulary.
const MAX_ID: u32 = 1 << 24;

/// A byte-level BPE tokenizer: prompts to the ids a text encoder was trained on, and back.
pub struct Tokenizer {
    /// Token to id. A token spells its bytes with GPT-2's characters (`Ġcat` is " cat").
    vocab: HashMap<String, u32>,
    /// The bytes of every token of the vocabulary end to end; id `i` holds `bytes[ends[i - 1]..ends[i]]`.
    bytes: Vec<u8>,
    ends: Vec<u32>,
    /// The token of each single byte, where every piece starts.
    byte_ids: [u32; 256],
    /// Two tokens side by side to their rank (lower merges first) and the token they merge into.
    merges: HashMap<(u32, u32), (u32, u32)>,
    added: AddedTokens,
    added_ids: HashMap<u32, String>,
    pad: u32,
    work: Mutex<Work>,
}

/// What encoding reuses from one call to the next.
#[derive(Debug, Default)]
pub(crate) struct Work {
    /// Pieces already merged, and their ids.
    pieces: HashMap<Box<str>, Box<[u32]>>,
    /// The piece being merged, as a chain: the token at each place, and the places after and before it.
    tokens: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    /// The pairs that can merge, lowest rank first, leftmost first among equals.
    queue: BinaryHeap<Reverse<(u32, u32)>>,
}

impl std::fmt::Debug for Tokenizer {
    /// The sizes only: the tables are hundreds of thousands of entries.
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let mut shown = f.debug_struct("Tokenizer");
        shown.field("tokens", &self.ends.len()).field("merges", &self.merges.len()).field("added", &self.added_ids.len());
        shown.field("pad", &self.pad).finish_non_exhaustive()
    }
}

impl Tokenizer {
    /// The tokenizer of Qwen3, the text encoder of FLUX.2 Klein and Z-Image, from the vocabulary built into the binary.
    pub fn qwen3() -> Result<Tokenizer> {
        Tokenizer::new(
            include_str!("../../../assets/tokenizers/qwen3/vocab.json"),
            include_str!("../../../assets/tokenizers/qwen3/merges.txt"),
            include_str!("../../../assets/tokenizers/qwen3/tokenizer_config.json"),
        )
        .context("the built-in Qwen3 vocabulary does not load")
    }

    /// The tokenizer of Qwen3.5, the text encoder of MOSS-Image, from the merges built into the binary. Its
    /// vocabulary is the 256 bytes, then each merge's token in the merges' order; the 201 tokens no merge makes are
    /// listed with their ids (`unmerged.json`), which the merges' tokens step over.
    pub fn qwen35() -> Result<Tokenizer> {
        let merges = include_str!("../../../assets/tokenizers/qwen3.5/merges.txt");
        let unmerged: HashMap<String, u32> = serde_json::from_str(include_str!("../../../assets/tokenizers/qwen3.5/unmerged.json"))?;
        let taken: std::collections::HashSet<u32> = unmerged.values().copied().collect();
        let mut bytes: Vec<char> = (0..=255u8).map(byte_char).collect();
        bytes.sort_unstable();
        let mut vocab = unmerged;
        vocab.extend(bytes.into_iter().zip(0..).map(|(c, id)| (c.to_string(), id)));
        let mut id = 256;
        for line in merges.lines().filter(|line| !line.is_empty() && !line.starts_with("#version")) {
            while taken.contains(&id) {
                id += 1;
            }
            vocab.insert(line.replacen(' ', "", 1), id);
            id += 1;
        }
        Tokenizer::with_vocab(vocab, merges, include_str!("../../../assets/tokenizers/qwen3.5/tokenizer_config.json"))
            .context("the built-in Qwen3.5 vocabulary does not load")
    }

    /// A tokenizer from a model's `vocab.json`, `merges.txt` and `tokenizer_config.json` on disk.
    pub fn from_files(vocab: &Path, merges: &Path, config: &Path) -> Result<Tokenizer> {
        let read = |path: &Path| std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()));
        Tokenizer::new(&read(vocab)?, &read(merges)?, &read(config)?)
            .with_context(|| format!("{} and the files beside it are not a byte-level BPE vocabulary", vocab.display()))
    }

    /// A tokenizer from a model's `tokenizer.json` (the `tokenizers` library's one file: its BPE model's vocabulary
    /// and merges, its added tokens), with the pad token of the `tokenizer_config.json` beside it when there is one
    /// (`<|endoftext|>` otherwise). Only byte-level BPE with the GPT-2 / Qwen split is read as such.
    pub fn from_tokenizer_json(path: &Path) -> Result<Tokenizer> {
        let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        let json: Value = serde_json::from_str(&text).with_context(|| format!("{} is not JSON", path.display()))?;
        let model = &json["model"];
        ensure!(model["type"] == "BPE", "{}: its model is not BPE", path.display());
        let vocab = serde_json::to_string(&model["vocab"])?;
        let mut merges = String::new();
        for merge in model["merges"].as_array().with_context(|| format!("{}: no merges", path.display()))? {
            match merge {
                Value::String(line) => merges.push_str(line),
                Value::Array(pair) if pair.len() == 2 => {
                    merges.push_str(pair[0].as_str().unwrap_or_default());
                    merges.push(' ');
                    merges.push_str(pair[1].as_str().unwrap_or_default());
                }
                other => anyhow::bail!("{}: a merge that is neither a line nor a pair: {other}", path.display()),
            }
            merges.push('\n');
        }
        let mut added = serde_json::Map::new();
        for token in json["added_tokens"].as_array().map(Vec::as_slice).unwrap_or_default() {
            let id = token["id"].as_u64().with_context(|| format!("{}: an added token without an id", path.display()))?;
            added.insert(id.to_string(), token.clone());
        }
        let beside = path.with_file_name("tokenizer_config.json");
        let pad = std::fs::read_to_string(&beside)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .and_then(|c| c["pad_token"].as_str().map(str::to_owned))
            .unwrap_or_else(|| "<|endoftext|>".to_owned());
        let config = serde_json::json!({ "added_tokens_decoder": added, "pad_token": pad });
        Tokenizer::new(&vocab, &merges, &config.to_string()).with_context(|| format!("{} is not a byte-level BPE vocabulary", path.display()))
    }

    /// A tokenizer from the contents of `vocab.json` (token to id), `merges.txt` (one merge a line, first learnt
    /// first) and `tokenizer_config.json` (the added tokens and the pad token).
    pub fn new(vocab: &str, merges: &str, config: &str) -> Result<Tokenizer> {
        let vocab = serde_json::from_str(vocab).map_err(|e| anyhow!("vocab.json is not a JSON object of token to id: {e}"))?;
        Tokenizer::with_vocab(vocab, merges, config)
    }

    fn with_vocab(vocab: HashMap<String, u32>, merges: &str, config: &str) -> Result<Tokenizer> {
        let config: Value = serde_json::from_str(config).map_err(|e| anyhow!("tokenizer_config.json is not JSON: {e}"))?;

        // The bytes of each token, by id.
        let size = vocab.values().max().map_or(0, |&id| id as usize + 1);
        ensure!(size <= MAX_ID as usize, "vocab.json has the id {}: ids above {MAX_ID} are not supported", size - 1);
        let mut by_id: Vec<&str> = vec![""; size];
        for (token, &id) in &vocab {
            by_id[id as usize] = token;
        }
        let mut bytes = Vec::with_capacity(by_id.iter().map(|token| token.len()).sum());
        let mut ends = Vec::with_capacity(size);
        for token in by_id {
            let start = bytes.len();
            bytes.extend(token.chars().map_while(char_byte));
            // A token with a character that spells no byte stands for its own text.
            if bytes.len() - start != token.chars().count() {
                bytes.truncate(start);
                bytes.extend_from_slice(token.as_bytes());
            }
            ends.push(bytes.len() as u32);
        }

        let mut byte_ids = [0; 256];
        for byte in 0..=255u8 {
            let mut spelt = [0; 4];
            byte_ids[usize::from(byte)] = *vocab
                .get(byte_char(byte).encode_utf8(&mut spelt) as &str)
                .with_context(|| format!("vocab.json has no token for the byte {byte}: it is not a byte-level vocabulary"))?;
        }

        // The first line may be a `#version` comment; every other one is a merge, the most frequent first.
        let mut pairs = HashMap::with_capacity(merges.len() / 8);
        let mut merged = String::new();
        let lines = merges.lines().enumerate().filter(|&(at, line)| !(line.is_empty() || (at == 0 && line.starts_with("#version"))));
        for (rank, (at, line)) in lines.enumerate() {
            let id =
                |token: &str| vocab.get(token).copied().with_context(|| format!("merges.txt line {}: vocab.json has no token `{token}`", at + 1));
            let (left, right) = line
                .split_once(' ')
                .filter(|(_, right)| !right.contains(' '))
                .with_context(|| format!("merges.txt line {} is not two tokens with a space between: `{line}`", at + 1))?;
            merged.clear();
            merged.push_str(left);
            merged.push_str(right);
            pairs.insert((id(left)?, id(right)?), (rank as u32, id(&merged)?));
        }

        let added = AddedTokens::from_config(&config)?;
        let added_ids: HashMap<u32, String> = added.iter().map(|token| (token.id, token.content.clone())).collect();
        for &id in added_ids.keys() {
            ensure!(id <= MAX_ID, "tokenizer_config.json has the added token id {id}: ids above {MAX_ID} are not supported");
        }

        let mut tokenizer = Tokenizer { vocab, bytes, ends, byte_ids, merges: pairs, added, added_ids, pad: 0, work: Mutex::default() };
        // The pad token is a string, or an object with the string as its `content`.
        let pad = &config["pad_token"];
        let pad = pad.as_str().or_else(|| pad["content"].as_str()).context("tokenizer_config.json names no `pad_token`")?;
        tokenizer.pad = tokenizer.token_id(pad).with_context(|| format!("the pad token `{pad}` is not in the vocabulary"))?;
        Ok(tokenizer)
    }

    /// The ids of `text`. Nothing is put before or after; added tokens written in the text (`<|im_end|>`) become
    /// their single id.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 1);
        // A panic elsewhere leaves the memory of pieces whole: every entry is written in one go.
        let mut work = self.work.lock().unwrap_or_else(PoisonError::into_inner);
        let mut plain = |part: Part<'_>| match part {
            Part::Token(id) => ids.push(id),
            Part::Text(text) => pieces(text).for_each(|piece| self.encode_piece(piece, &mut work, &mut ids)),
        };
        // Tokens matched in the text as written come out first; what is between them is composed (NFC), and
        // searched for the tokens matched in normalised text. The reference composes with older Unicode tables:
        // of every character, three vowel signs added in Unicode 16 (U+113C2, U+1611E, U+16D67) differ, composed
        // here when doubled and left apart there.
        self.added.split(text, false, |part| match part {
            Part::Token(id) => plain(Part::Token(id)),
            Part::Text(text) => {
                let text: Cow<str> = if is_nfc(text) { text.into() } else { text.nfc().collect::<String>().into() };
                self.added.split(&text, true, &mut plain);
            }
        });
        ids
    }

    /// The text of `ids`: what [`Tokenizer::encode`] was given, after composition. Added tokens are written out;
    /// unknown ids are skipped; bytes that are not UTF-8 (a character cut in two) become U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(content) = self.added_ids.get(&id) {
                bytes.extend_from_slice(content.as_bytes());
            } else if let Some(&end) = self.ends.get(id as usize) {
                let start = if id == 0 { 0 } else { self.ends[id as usize - 1] };
                bytes.extend_from_slice(&self.bytes[start as usize..end as usize]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The id of a token: an added token as written (`<|im_start|>`), or a token as `vocab.json` spells it (`Ġcat`).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added.iter().find(|added| added.content == token).map(|added| added.id).or_else(|| self.vocab.get(token).copied())
    }

    /// The id prompts are padded with.
    pub fn pad_id(&self) -> u32 {
        self.pad
    }

    /// How many ids there are: one more than the highest, added tokens included.
    pub fn vocab_size(&self) -> usize {
        self.added_ids.keys().map(|&id| id as usize + 1).max().unwrap_or(0).max(self.ends.len())
    }

    /// `ids` cut or padded on the right with the pad id to exactly `len`, and the attention mask: 1 where there is
    /// a token, 0 where there is padding.
    pub fn pad_to(&self, mut ids: Vec<u32>, len: usize) -> (Vec<u32>, Vec<u32>) {
        ids.truncate(len);
        let mut mask = vec![1; ids.len()];
        ids.resize(len, self.pad);
        mask.resize(len, 0);
        (ids, mask)
    }

    /// Appends the ids of one piece of text (a word with its space, a run of punctuation...).
    fn encode_piece(&self, piece: &str, work: &mut Work, ids: &mut Vec<u32>) {
        if let &[byte] = piece.as_bytes() {
            ids.push(self.byte_ids[usize::from(byte)]);
            return;
        }
        let remembered = piece.len() <= REMEMBERED_LEN;
        if remembered && let Some(known) = work.pieces.get(piece) {
            ids.extend_from_slice(known);
            return;
        }
        let start = ids.len();
        merge(&self.merges, piece.as_bytes().iter().map(|&byte| self.byte_ids[usize::from(byte)]), work, ids);
        if remembered {
            if work.pieces.len() >= REMEMBERED_PIECES {
                work.pieces.clear();
            }
            work.pieces.insert(piece.into(), ids[start..].into());
        }
    }
}

/// Appends the ids a piece's first tokens (`start`, one or more) merge into, by `merges` (two tokens side by side to
/// their rank and the token they become). The pair of lowest rank merges first, the leftmost first among equals,
/// until no pair of neighbours is a merge: a queue of candidate pairs over a chain of tokens, so a long piece (a
/// paragraph of Chinese has no spaces) costs its length times a logarithm, not its square.
pub(crate) fn merge(merges: &HashMap<(u32, u32), (u32, u32)>, start: impl Iterator<Item = u32>, work: &mut Work, ids: &mut Vec<u32>) {
    let Work { tokens, next, prev, queue, .. } = work;
    tokens.clear();
    tokens.extend(start);
    let len = tokens.len() as u32;
    if len == 0 {
        return;
    }
    next.clear();
    next.extend((1..len).chain([NONE]));
    prev.clear();
    prev.extend([NONE].into_iter().chain(0..len - 1));
    queue.clear();
    queue.extend((0..len - 1).filter_map(|at| {
        let pair = (tokens[at as usize], tokens[at as usize + 1]);
        merges.get(&pair).map(|&(rank, _)| Reverse((rank, at)))
    }));

    while let Some(Reverse((rank, at))) = queue.pop() {
        let (left, right) = (at as usize, next[at as usize]);
        // The entry is stale when either token has since merged into something else.
        if tokens[left] == NONE || right == NONE {
            continue;
        }
        let Some(&(now, merged)) = merges.get(&(tokens[left], tokens[right as usize])) else { continue };
        if now != rank {
            continue;
        }
        // The right token joins the left one and leaves the chain.
        tokens[left] = merged;
        tokens[right as usize] = NONE;
        let after = next[right as usize];
        next[left] = after;
        if after != NONE {
            prev[after as usize] = at;
            if let Some(&(rank, _)) = merges.get(&(merged, tokens[after as usize])) {
                queue.push(Reverse((rank, at)));
            }
        }
        let before = prev[left];
        if before != NONE
            && let Some(&(rank, _)) = merges.get(&(tokens[before as usize], merged))
        {
            queue.push(Reverse((rank, before)));
        }
    }

    let mut at = 0;
    while at != NONE {
        ids.push(tokens[at as usize]);
        at = next[at as usize];
    }
}

/// The character GPT-2's vocabularies spell a byte with: itself for printable Latin-1, and U+0100 onwards, in
/// byte order, for the 68 others (controls and space, 127 to 160, the soft hyphen 173).
fn byte_char(byte: u8) -> char {
    let moved = match byte {
        0..=32 => u32::from(byte),
        127..=160 => u32::from(byte) - 127 + 33,
        173 => 67,
        _ => return char::from(byte),
    };
    char::from_u32(0x100 + moved).unwrap_or(char::REPLACEMENT_CHARACTER)
}

/// The byte a character of a token spells, the inverse of [`byte_char`]; none for a character that spells no byte.
fn char_byte(c: char) -> Option<u8> {
    let byte = match u32::from(c) {
        own @ (33..=126 | 161..=172 | 174..=255) => own,
        moved @ 0x100..=0x120 => moved - 0x100,
        moved @ 0x121..=0x142 => moved - 0x121 + 127,
        0x143 => 173,
        _ => return None,
    };
    u8::try_from(byte).ok()
}

#[cfg(test)]
mod tests {
    use super::{Tokenizer, byte_char, char_byte};

    #[test]
    fn every_byte_has_its_own_character() {
        for byte in 0..=255u8 {
            assert_eq!(char_byte(byte_char(byte)), Some(byte));
        }
        assert_eq!((byte_char(b' '), byte_char(b'\n'), byte_char(b'a'), byte_char(0xa0), byte_char(0xad)), ('Ġ', 'Ċ', 'a', 'ł', 'Ń'));
        assert_eq!(char_byte(' '), None);
        assert_eq!(char_byte('\u{144}'), None);
    }

    /// A vocabulary of the 256 bytes and the tokens of `merges`, in order.
    fn tiny(merges: &[(&str, &str)], config: &str) -> anyhow::Result<Tokenizer> {
        let mut tokens: Vec<String> = (0..=255u8).map(|byte| byte_char(byte).to_string()).collect();
        tokens.extend(merges.iter().map(|(left, right)| format!("{left}{right}")));
        let vocab: serde_json::Map<String, serde_json::Value> = tokens.iter().enumerate().map(|(id, token)| (token.clone(), id.into())).collect();
        let merges: String = merges.iter().map(|(left, right)| format!("{left} {right}\r\n")).collect();
        Tokenizer::new(&serde_json::to_string(&vocab)?, &format!("#version: 0.2\n{merges}"), config)
    }

    const CONFIG: &str = r#"{"pad_token": "<pad>", "added_tokens_decoder": {"300": {"content": "<pad>"}}}"#;

    #[test]
    fn merges_go_by_rank_then_from_the_left() -> anyhow::Result<()> {
        let tokenizer = tiny(&[("a", "a"), ("b", "c"), ("aa", "b"), ("a", "b")], CONFIG)?;
        let (aa, bc, aab, ab) = (256, 257, 258, 259);
        assert_eq!(tokenizer.encode("aaa"), [aa, u32::from(b'a')]);
        assert_eq!(tokenizer.encode("aaaa"), [aa, aa]);
        // `a b` is the last merge learnt: `b c` and `a a` take its letters first.
        assert_eq!(tokenizer.encode("aabc"), [aa, bc]);
        assert_eq!(tokenizer.encode("aabab"), [aab, ab]);
        assert_eq!(tokenizer.decode(&tokenizer.encode("aabab<pad>abc")), "aabab<pad>abc");
        assert_eq!((tokenizer.pad_id(), tokenizer.vocab_size(), tokenizer.token_id("aa")), (300, 301, Some(aa)));
        Ok(())
    }

    #[test]
    fn a_long_piece_merges_like_a_short_one() -> anyhow::Result<()> {
        let tokenizer = tiny(&[("a", "b"), ("ab", "ab"), ("abab", "abab")], CONFIG)?;
        // 4097 times `ab`: 1024 tokens of eight letters, then one `ab`.
        let ids = tokenizer.encode(&"ab".repeat(4097));
        assert_eq!((ids.len(), ids[0], ids[1023], ids[1024]), (1025, 258, 258, 256));
        Ok(())
    }

    #[test]
    fn broken_files_say_what_is_wrong() {
        let error = |result: anyhow::Result<Tokenizer>| format!("{:#}", result.unwrap_err());
        assert!(error(Tokenizer::new("[]", "", CONFIG)).contains("vocab.json is not a JSON object"));
        assert!(error(Tokenizer::new("{\"a\": 0}", "", CONFIG)).contains("no token for the byte 0"));
        assert!(error(tiny(&[("a", "b")], "{}")).contains("names no `pad_token`"));
        assert!(error(tiny(&[("a", "b")], r#"{"pad_token": "<pad>"}"#)).contains("`<pad>` is not in the vocabulary"));
        let vocab = include_str!("../../../assets/tokenizers/qwen3/vocab.json");
        assert!(error(Tokenizer::new(vocab, "a b c\n", CONFIG)).contains("merges.txt line 1 is not two tokens"));
        assert!(error(Tokenizer::new(vocab, "#version: 0.2\nq \u{1F980}\n", CONFIG)).contains("merges.txt line 2: vocab.json has no token"));
    }
}
