//! `diffuse worker`: commands one after another in one process, each read as a line of JSON on its input, with the
//! card opened once and the models kept on it between them.
//!
//! A request is `{"id": 1, "args": ["image", "a fox", "-o", "fox.png", "--models", "<folder>"]}`: the words of a
//! command as they would follow `diffuse`, and an id, any JSON value, given back. What the command says goes to the
//! error stream as it would alone, and its end follows there on a line of its own: `{"done": 1, "ok": true,
//! "seconds": 1.2}`, or `{"done": 1, "ok": false, "error": "..."}`; `models`, `gpu` and `version` give their report
//! as `"output"`. All of it is on that one stream, in order, so a request's lines are read before its end. The first
//! line is `{"ready": true, "gpu": "...", "driver": "..."}`, and the worker ends at the end of its input.
//!
//! Requests run one at a time, in order. To stop one, end the process: that frees the card.
//!
//! FLUX.2 Klein's three models (`image --model klein|klein-base`) and both upscalers stay on the card, each for the
//! size and settings it was laid out for. When the card runs short, the one used longest ago goes first. A model that
//! does not load beside the others, or loads only in parts, is loaded again with the others gone. The other commands
//! drop what is kept and run as they do alone. `--keep 2` keeps at most two models, to leave the card to others. A
//! model's file is read once: after changing one, start a new worker.

use super::*;
use std::any::Any;
use std::collections::HashMap;
use std::io::BufRead;

/// What stays between a worker's requests: the card, the weight files read, and the models on the card.
pub struct Resident {
    pub gpu: &'static Gpu,
    files: HashMap<PathBuf, &'static [WeightFile]>,
    shelf: Shelf,
    /// The most models kept (`--keep`), if fewer than fit.
    keep: Option<usize>,
}

impl Resident {
    /// The card, opened for as long as the process runs.
    fn open(keep: Option<usize>) -> Result<Resident> {
        let gpu: &'static Gpu = Box::leak(Box::new(Gpu::open()?));
        Ok(Resident { gpu, files: HashMap::new(), shelf: Shelf::default(), keep })
    }

    /// A model's file (or its shards), opened once for the worker's life.
    pub fn files(&mut self, path: &Path) -> Result<&'static [WeightFile]> {
        if let Some(files) = self.files.get(path) {
            return Ok(files);
        }
        let files: &'static [WeightFile] = Box::leak(opened(path)?.into_boxed_slice());
        self.files.insert(path.to_path_buf(), files);
        Ok(files)
    }

    /// The model of that key, on the card from an earlier request or loaded now and kept. `whole` says a model
    /// loaded beside the others is as it would be alone (the text encoders load in parts when the card is short).
    pub fn model<T: 'static>(&mut self, key: String, whole: impl Fn(&T) -> bool, load: impl Fn(&'static Gpu) -> Result<T>) -> Result<&T> {
        if self.shelf.find(&key) {
            eprintln!("kept on the card: {key}");
        } else {
            let model = self.loaded(whole, load)?;
            self.shelf.put(key, Box::new(model));
            self.trim();
        }
        self.shelf.last::<T>().context("a kept model is of another kind than asked")
    }

    /// A model loaded for this request alone. If it does not load beside the kept ones, or loads only in parts,
    /// they are dropped and it is loaded again.
    pub fn loaded<T>(&mut self, whole: impl Fn(&T) -> bool, load: impl Fn(&'static Gpu) -> Result<T>) -> Result<T> {
        match load(self.gpu) {
            Ok(model) if whole(&model) || self.shelf.is_empty() => Ok(model),
            Err(err) if self.shelf.is_empty() => Err(err),
            first => {
                drop(first);
                eprintln!("making room on the card: {} model(s) dropped", self.shelf.len());
                self.shelf.clear();
                load(self.gpu)
            }
        }
    }

    /// Whether the model of that key is on the card.
    pub fn has(&self, key: &str) -> bool {
        self.shelf.models.iter().any(|(k, _)| k == key)
    }

    /// Everything dropped from the card, for a command that keeps nothing.
    pub fn clear(&mut self) {
        self.shelf.clear();
    }

    /// The models used longest ago dropped until what the card has left is a margin for a request's own buffers
    /// (an eighth of the card, at least 2 GiB), and no more are kept than `--keep` says. Where the driver does not
    /// say what is left, three models are kept.
    fn trim(&mut self) {
        let margin = (self.gpu.caps.vram / 8).max(2 << 30);
        loop {
            let room = match self.gpu.room() {
                Some(room) => room >= margin,
                None => self.shelf.len() <= 3,
            };
            if room && self.keep.is_none_or(|keep| self.shelf.len() <= keep) {
                break;
            }
            match self.shelf.drop_oldest() {
                Some(key) => eprintln!("dropped from the card: {key}"),
                None => break,
            }
        }
    }
}

/// The models kept, the one used last at the end.
#[derive(Default)]
struct Shelf {
    models: Vec<(String, Box<dyn Any>)>,
}

impl Shelf {
    /// Whether the model of that key is kept; if so, it becomes the one used last.
    fn find(&mut self, key: &str) -> bool {
        let Some(at) = self.models.iter().position(|(k, _)| k == key) else { return false };
        let model = self.models.remove(at);
        self.models.push(model);
        true
    }

    fn put(&mut self, key: String, model: Box<dyn Any>) {
        self.models.push((key, model));
    }

    fn last<T: 'static>(&self) -> Option<&T> {
        self.models.last()?.1.downcast_ref()
    }

    /// The model used longest ago dropped, never the one used last; its key, or `None` when only that one is left.
    fn drop_oldest(&mut self) -> Option<String> {
        (self.models.len() > 1).then(|| self.models.remove(0).0)
    }

    fn clear(&mut self) {
        // The newest first: the reverse of the order they were loaded in.
        while self.models.pop().is_some() {}
    }

    fn len(&self) -> usize {
        self.models.len()
    }

    fn is_empty(&self) -> bool {
        self.models.is_empty()
    }
}

/// `diffuse worker`: the requests on the input, one at a time, until it ends.
pub fn worker(words: &Words) -> Result<()> {
    words.only(&["--keep"])?;
    ensure!(words.plain.len() == 1, "the worker reads its commands on its input, a line of JSON each\n{USAGE}");
    let keep = words.option(&["--keep"]).map(|_| words.number::<usize>("--keep", 0)).transpose()?;
    ensure!(keep != Some(0), "--keep is the most models kept on the card, 1 or more");
    let mut resident = Resident::open(keep)?;
    say(&json!({"ready": true, "gpu": resident.gpu.caps.name, "driver": resident.gpu.caps.driver}))?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let start = Instant::now();
        let (id, args) = request(&line);
        let result = args.and_then(|args| run(&args, &mut resident));
        say(&reply(id, result, start.elapsed().as_secs_f64()))?;
    }
    Ok(())
}

/// A line on the error stream, where the commands' own lines go: a reader that has gone ends the worker.
fn say(line: &Value) -> Result<()> {
    let mut err = io::stderr().lock();
    writeln!(err, "{line}")?;
    Ok(err.flush()?)
}

/// A request's id (null if it has none or is not JSON) and its command's words.
fn request(line: &str) -> (Value, Result<Vec<String>>) {
    let value: Value = match serde_json::from_str(line) {
        Ok(value) => value,
        Err(err) => return (Value::Null, Err(anyhow::anyhow!("a request is a line of JSON, {{\"id\": 1, \"args\": [\"image\", ...]}}: {err}"))),
    };
    let id = value.get("id").cloned().unwrap_or(Value::Null);
    let args = value.get("args").and_then(Value::as_array).context("a request's \"args\" are its command's words, a list of strings");
    let args = args.and_then(|args| {
        args.iter().map(|arg| arg.as_str().map(String::from)).collect::<Option<Vec<_>>>().context("each of a request's \"args\" is a string")
    });
    (id, args)
}

/// A request's command run, the report it writes if it is one.
fn run(args: &[String], resident: &mut Resident) -> Result<Option<String>> {
    let words = Words::read(args)?;
    let mut out = Vec::new();
    command(&words, Some(resident), &mut out)?;
    Ok((!out.is_empty()).then(|| String::from_utf8_lossy(&out).trim_end().to_string()))
}

/// The line that ends a request.
fn reply(id: Value, result: Result<Option<String>>, seconds: f64) -> Value {
    let seconds = (seconds * 100.0).round() / 100.0;
    match result {
        Ok(None) => json!({"done": id, "ok": true, "seconds": seconds}),
        Ok(Some(output)) => json!({"done": id, "ok": true, "seconds": seconds, "output": output}),
        Err(err) => json!({"done": id, "ok": false, "seconds": seconds, "error": format!("{err:#}")}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_used_last_stays_and_the_oldest_goes_first() {
        let mut shelf = Shelf::default();
        assert!(!shelf.find("a") && shelf.drop_oldest().is_none());
        shelf.put("a".into(), Box::new(1u32));
        assert_eq!(shelf.drop_oldest(), None, "the only model is the one in use");
        shelf.put("b".into(), Box::new(2u32));
        shelf.put("c".into(), Box::new("three"));
        assert!(shelf.find("a"));
        assert_eq!(shelf.last::<u32>(), Some(&1));
        assert_eq!(shelf.last::<&str>(), None, "a model is only given as its own kind");
        assert_eq!(shelf.drop_oldest().as_deref(), Some("b"));
        assert_eq!(shelf.drop_oldest().as_deref(), Some("c"));
        assert_eq!(shelf.drop_oldest(), None);
        assert_eq!(shelf.len(), 1);
        shelf.clear();
        assert!(shelf.is_empty());
    }

    #[test]
    fn a_request_gives_its_id_back_with_its_end() {
        let (id, args) = request(r#"{"id": "n7", "args": ["image", "a fox", "-o", "fox.png"]}"#);
        assert_eq!((id, args.unwrap()), (json!("n7"), ["image", "a fox", "-o", "fox.png"].map(String::from).to_vec()));
        let (id, args) = request(r#"{"args": ["gpu"]}"#);
        assert_eq!((id, args.unwrap().len()), (Value::Null, 1));
        let (id, args) = request(r#"{"id": 3, "args": ["image", 4]}"#);
        assert_eq!(id, json!(3));
        assert!(args.unwrap_err().to_string().contains("is a string"));
        let (id, args) = request("image a fox");
        assert_eq!(id, Value::Null);
        assert!(args.unwrap_err().to_string().contains("a line of JSON"));

        assert_eq!(reply(json!(3), Ok(None), 1.234), json!({"done": 3, "ok": true, "seconds": 1.23}));
        assert_eq!(reply(json!(4), Ok(Some("diffuse 0.1.0".into())), 0.0)["output"], json!("diffuse 0.1.0"));
        let failed = reply(json!(5), Err(anyhow::anyhow!("inner").context("outer")), 0.5);
        assert_eq!((&failed["ok"], &failed["error"]), (&json!(false), &json!("outer: inner")));
    }
}
