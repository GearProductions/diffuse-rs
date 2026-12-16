//! The Qwen3 tokenizer against ids recorded from the reference (transformers' `Qwen2Tokenizer`).
//!
//! `data/qwen3_cases.json` is the reference the crate was written to: prompts of every kind, recorded with
//! transformers 5.0.0. `data/qwen3_edge_cases.json` adds what those leave out (decomposed accents, white space of
//! every kind, scripts whose vowel signs are not letters, contractions in capitals, added tokens side by side and
//! in part, long pieces), recorded with the version its `source` names.

use std::sync::LazyLock;

use diffuse_text::{KLEIN_TEMPLATE, Tokenizer, klein_prompt};
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(|| Tokenizer::qwen3().expect("the built-in vocabulary loads"));

/// `qwen3_cases.json`: the template, the pad id, and `{text, ids, templated}` for each prompt.
static REFERENCE: LazyLock<Value> = LazyLock::new(|| serde_json::from_str(include_str!("data/qwen3_cases.json")).expect("the reference is JSON"));

/// `qwen3_edge_cases.json`: `{text, ids, templated}` for each prompt.
static EDGES: LazyLock<Value> = LazyLock::new(|| serde_json::from_str(include_str!("data/qwen3_edge_cases.json")).expect("the edge cases are JSON"));

fn ids(value: &Value) -> Vec<u32> {
    value.as_array().expect("a list of ids").iter().map(|id| id.as_u64().expect("an id") as u32).collect()
}

/// Each prompt of the two files with the ids of the prompt alone and of the prompt in Klein's wrapper.
fn cases() -> Vec<(&'static str, Vec<u32>, Vec<u32>)> {
    let (reference, edges) = (REFERENCE["cases"].as_array().expect("the cases"), EDGES["cases"].as_array().expect("the edge cases"));
    assert!(reference.len() >= 19 && edges.len() >= 75, "cases were lost: {} and {}", reference.len(), edges.len());
    let all = reference.iter().chain(edges);
    all.map(|case| (case["text"].as_str().expect("a text"), ids(&case["ids"]), ids(&case["templated"]))).collect()
}

#[test]
fn every_reference_prompt_gives_the_reference_ids() {
    for (text, expected, _) in cases() {
        assert_eq!(TOKENIZER.encode(text), expected, "{text:?}");
        // A second time, from the memory of pieces.
        assert_eq!(TOKENIZER.encode(text), expected, "{text:?}, encoded again");
    }
}

#[test]
fn every_reference_prompt_in_kleins_wrapper_gives_the_reference_ids() {
    assert_eq!(REFERENCE["template"], KLEIN_TEMPLATE);
    for (text, _, expected) in cases() {
        assert_eq!(TOKENIZER.encode(&klein_prompt(text)), expected, "{text:?}");
    }
}

#[test]
fn decoding_gives_the_composed_text_back() {
    for (text, ids, templated) in cases() {
        let composed: String = text.nfc().collect();
        assert_eq!(TOKENIZER.decode(&ids), composed);
        assert_eq!(TOKENIZER.decode(&templated), klein_prompt(&composed));
    }
    // Decomposed text comes back composed, and encodes as the composed text does.
    let (decomposed, composed) = ("cafe\u{301} de\u{301}ja\u{300} vu", "café déjà vu");
    assert_eq!(TOKENIZER.encode(decomposed), TOKENIZER.encode(composed));
    assert_eq!(TOKENIZER.decode(&TOKENIZER.encode(decomposed)), composed);
    // Half a character is not text: it decodes to the replacement character; unknown ids to nothing.
    let sparkles = TOKENIZER.encode(" ✨");
    assert_eq!(sparkles.len(), 2);
    assert_eq!(TOKENIZER.decode(&sparkles[..1]), " \u{fffd}");
    assert_eq!(TOKENIZER.decode(&[64, 4_000_000, 8251]), "a cat");
}

#[test]
fn klein_prompts_are_padded_or_cut_to_the_length_asked() {
    let pad = TOKENIZER.pad_id();
    let (_, _, templated) = cases().into_iter().find(|(text, ..)| *text == "a cat").expect("the reference has `a cat`");
    assert_eq!(templated.len(), 14);

    let (ids, mask) = TOKENIZER.encode_klein("a cat", 512);
    assert_eq!((ids.len(), mask.len()), (512, 512));
    assert_eq!(ids[..14], templated);
    assert!(ids[14..].iter().all(|&id| id == pad));
    assert!(mask[..14].iter().all(|&m| m == 1) && mask[14..].iter().all(|&m| m == 0));

    // Too long: the end is cut, as the reference pipeline does, the closing of the wrapper with it.
    let (ids, mask) = TOKENIZER.encode_klein("a cat", 10);
    assert_eq!((ids.as_slice(), mask), (&templated[..10], vec![1; 10]));
    assert_eq!(TOKENIZER.encode_klein("a cat", 14), (templated, vec![1; 14]));
    assert_eq!(TOKENIZER.pad_to(vec![], 2), (vec![pad, pad], vec![0, 0]));
    assert_eq!(TOKENIZER.pad_to(vec![7, 8], 0), (vec![], vec![]));
}

#[test]
fn the_built_in_vocabulary_is_qwen3s() {
    // 151 643 tokens of the merges, then the 26 added ones.
    assert_eq!(TOKENIZER.vocab_size(), 151_669);
    assert_eq!(TOKENIZER.pad_id(), 151_643);
    assert_eq!(REFERENCE["pad"], TOKENIZER.pad_id());
    let added = [
        ("<|endoftext|>", 151_643),
        ("<|im_start|>", 151_644),
        ("<|im_end|>", 151_645),
        ("<|vision_start|>", 151_652),
        ("<tool_call>", 151_657),
        ("<think>", 151_667),
        ("</think>", 151_668),
    ];
    for (token, id) in added {
        assert_eq!(TOKENIZER.token_id(token), Some(id), "{token}");
        assert_eq!(TOKENIZER.encode(token), [id], "{token}");
        assert_eq!(TOKENIZER.decode(&[id]), token);
    }
    assert_eq!(TOKENIZER.token_id("Ġcat"), Some(8251));
    assert_eq!(TOKENIZER.token_id("!"), Some(0));
    assert_eq!(TOKENIZER.token_id(" cat"), None);
}
