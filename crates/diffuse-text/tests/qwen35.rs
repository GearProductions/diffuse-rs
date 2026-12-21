//! The Qwen3.5 tokenizer, whose vocabulary is made from its merges, against ids recorded from the reference
//! (transformers' tokenizer of MOSS-Image's `tokenizer` folder): `{text, ids, templated}` for each prompt, `templated`
//! the prompt in MOSS-Image's chat template.

use diffuse_text::{Tokenizer, moss_prompt};
use serde_json::Value;

#[test]
fn every_reference_prompt_gives_the_reference_ids() {
    let reference: Value = serde_json::from_str(include_str!("data/qwen35_cases.json")).expect("the reference is JSON");
    let tokenizer = Tokenizer::qwen35().expect("the built-in vocabulary loads");
    let ids = |value: &Value| -> Vec<u32> { value.as_array().expect("ids").iter().map(|id| id.as_u64().expect("an id") as u32).collect() };
    let cases = reference["cases"].as_array().expect("the cases");
    assert!(cases.len() >= 100, "cases were lost: {}", cases.len());
    let mut wrong = Vec::new();
    for case in cases {
        let text = case["text"].as_str().expect("a text");
        if tokenizer.encode(text) != ids(&case["ids"]) || tokenizer.encode(&moss_prompt(text)) != ids(&case["templated"]) {
            wrong.push(text);
        }
    }
    assert!(wrong.is_empty(), "{} of {}: {wrong:?}", wrong.len(), cases.len());
    // (The last token no merge makes, the last one a merge does, an added one.)
    assert_eq!((tokenizer.vocab_size(), tokenizer.token_id("<|im_end|>")), (248_077, Some(248_046)));
}
