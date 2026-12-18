//! The ids of each line of a file by a SentencePiece `tokenizer.json` (Gemma's), one line of ids a line, to compare
//! with the reference's: `cargo run --release -p diffuse-text --example sentencepiece_ids -- tokenizer.json prompts.txt`.

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (json, prompts) = (std::fs::read_to_string(&args[1])?, std::fs::read_to_string(&args[2])?);
    let start = std::time::Instant::now();
    let tokenizer = diffuse_text::SentencePiece::from_json(&json)?;
    eprintln!("loaded in {:.2} s", start.elapsed().as_secs_f64());
    for line in prompts.lines() {
        let ids: Vec<String> = tokenizer.encode(&line.replace("\\n", "\n")).iter().map(u32::to_string).collect();
        println!("{}", ids.join(" "));
    }
    Ok(())
}
