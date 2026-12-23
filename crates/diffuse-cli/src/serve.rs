//! `diffuse serve`: the playground. A page in the browser with every command's options, which runs what is asked one
//! run at a time (there is one card), shows each run's lines as they come and what it made, and keeps them all.
//!
//! Each run is this same program started with the command's words, as a person would type them: the page is only
//! another way to write them, and shows them, so a run it made can be made again from a terminal. What a run makes is
//! written in its own folder under `--out` (`runs/7/image.png`), with `run.json` beside it (its words, its lines,
//! how it ended), so the page finds the runs again after a restart. Pictures and clips given to a run are sent to
//! `uploads/` there, or named by their path on this machine.
//!
//! The page is served to this machine alone (`127.0.0.1`) unless `--listen` says otherwise: whoever reaches it can run
//! any command and read anything it made.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::{
    ACE_MUSIC, FLASH, HDR, LTX_DEV, LTX_DFR, LTX_DIFFUSION, MODELS, QWEN_EDIT, UPSCALER, Words, ace_music_folder, either, find_in, shown,
    upscaler_file, video_files,
};

const PAGE: &str = include_str!("playground.html");

/// The commands the page runs, and the kinds of file each may write.
const COMMANDS: [(&str, &[&str]); 7] = [
    ("image", &["png"]),
    ("edit", &["png"]),
    ("upscale", &["png"]),
    ("video", &["mp4", "webm", "mov", "mkv", "avi"]),
    ("sound", &["wav"]),
    ("music", &["wav"]),
    ("hdr", &["mp4", "mov", "mkv"]),
];

/// The options the page may not give: where a run writes and where the models are is the server's to say.
const OWN: [&str; 3] = ["-o", "--out", "--models"];

/// The most lines kept of a run: the first ones and the last ones are what say most.
const LINES: usize = 4000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Status {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl Status {
    fn name(self) -> &'static str {
        match self {
            Status::Queued => "queued",
            Status::Running => "running",
            Status::Done => "done",
            Status::Failed => "failed",
            Status::Cancelled => "cancelled",
        }
    }
    fn named(name: &str) -> Status {
        match name {
            "done" => Status::Done,
            "cancelled" => Status::Cancelled,
            _ => Status::Failed,
        }
    }
}

/// A run: what was asked, how far it is, what it made.
struct Run {
    id: u64,
    command: String,
    args: Vec<String>,
    ext: String,
    status: Status,
    lines: Vec<String>,
    /// When it was asked for, in seconds since 1970.
    asked: u64,
    started: Option<Instant>,
    took: Option<f64>,
    /// What it wrote, by name in its folder.
    made: Vec<String>,
    stop: bool,
}

impl Run {
    fn folder(&self, out: &Path) -> PathBuf {
        out.join("runs").join(self.id.to_string())
    }

    fn said(&mut self, line: String) {
        if self.lines.len() == LINES {
            self.lines.drain(LINES / 4..LINES / 4 + 1);
        }
        self.lines.push(line);
    }

    fn summary(&self, out: &Path) -> Value {
        let took = self.took.or_else(|| self.started.map(|s| s.elapsed().as_secs_f64()));
        let folder = self.folder(out);
        json!({
            "id": self.id,
            "command": self.command,
            "args": self.args,
            "ext": self.ext,
            "status": self.status.name(),
            "asked": self.asked,
            "took": took,
            "lines": self.lines.len(),
            "last": self.lines.last(),
            "made": self.made.iter().map(|name| json!({
                "name": name,
                "url": format!("/files/runs/{}/{}", self.id, name),
                "path": folder.join(name).display().to_string(),
            })).collect::<Vec<_>>(),
        })
    }

    fn saved(&self) -> Value {
        json!({
            "command": self.command,
            "args": self.args,
            "ext": self.ext,
            "status": self.status.name(),
            "asked": self.asked,
            "took": self.took,
            "lines": self.lines,
        })
    }

    /// A run saved by an earlier server, or `None` where its folder holds none.
    fn read(id: u64, folder: &Path) -> Option<Run> {
        let saved: Value = serde_json::from_slice(&std::fs::read(folder.join("run.json")).ok()?).ok()?;
        let strings = |key: &str| -> Vec<String> {
            saved[key].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default()
        };
        let mut run = Run {
            id,
            command: saved["command"].as_str()?.to_string(),
            args: strings("args"),
            ext: saved["ext"].as_str().unwrap_or("png").to_string(),
            status: Status::named(saved["status"].as_str().unwrap_or("failed")),
            lines: strings("lines"),
            asked: saved["asked"].as_u64().unwrap_or(0),
            started: None,
            took: saved["took"].as_f64(),
            made: Vec::new(),
            stop: false,
        };
        run.made = made(folder);
        Some(run)
    }
}

/// The files a run wrote in its folder (and the folders, such as the HDR pipeline's frames), by name.
fn made(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(folder)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|name| name != "run.json" && !name.ends_with(".partial"))
                .collect()
        })
        .unwrap_or_default();
    names.sort_by_key(|name| (name.len(), name.clone()));
    names
}

struct State {
    runs: Vec<Run>,
    queue: VecDeque<u64>,
    next: u64,
    /// Which models' files are there, as the page shows it: read at the start and when asked.
    models: Value,
}

struct Server {
    state: Mutex<State>,
    work: Condvar,
    out: PathBuf,
    folders: Option<Vec<PathBuf>>,
    ffmpeg: bool,
}

impl Server {
    fn run(&self, id: u64, change: impl FnOnce(&mut Run)) {
        let mut state = self.state.lock().unwrap();
        if let Some(run) = state.runs.iter_mut().find(|r| r.id == id) {
            change(run);
        }
    }

    fn save(&self, id: u64) {
        let state = self.state.lock().unwrap();
        if let Some(run) = state.runs.iter().find(|r| r.id == id) {
            let folder = run.folder(&self.out);
            let text = serde_json::to_string_pretty(&run.saved()).unwrap_or_default();
            drop(state);
            let partial = folder.join("run.json.partial");
            if std::fs::write(&partial, text).is_ok() {
                let _ = std::fs::rename(&partial, folder.join("run.json"));
            }
        }
    }
}

pub fn serve(words: &Words) -> Result<()> {
    words.only(&["--models", "--out", "--port", "--listen"])?;
    ensure!(
        words.plain.len() == 1,
        "diffuse serve takes no words, only options: diffuse serve [--port 7860] [--listen 127.0.0.1] [--out playground] [--models <folder>]"
    );
    let port: u16 = words.number("--port", 7860)?;
    let listen = words.option(&["--listen"]).unwrap_or("127.0.0.1");
    let out = PathBuf::from(words.option(&["--out"]).unwrap_or("playground"));
    std::fs::create_dir_all(out.join("runs")).with_context(|| format!("{} cannot be made", out.display()))?;
    std::fs::create_dir_all(out.join("uploads"))?;
    let out = std::path::absolute(&out)?;
    // (No folder said is not refused: the page says so, and which models it would find.)
    let folders = words.models().ok();
    let ffmpeg = Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success());

    let mut runs = Vec::new();
    if let Ok(entries) = std::fs::read_dir(out.join("runs")) {
        for entry in entries.flatten() {
            if let Some(id) = entry.file_name().to_str().and_then(|n| n.parse::<u64>().ok()) {
                runs.extend(Run::read(id, &entry.path()));
            }
        }
    }
    runs.sort_by_key(|r| r.id);
    let next = runs.last().map_or(1, |r| r.id + 1);
    let models = catalogue(folders.as_deref());
    let server =
        Arc::new(Server { state: Mutex::new(State { runs, queue: VecDeque::new(), next, models }), work: Condvar::new(), out, folders, ffmpeg });

    let listener = TcpListener::bind((listen, port)).with_context(|| format!("{listen}:{port} cannot be listened on"))?;
    let shown_at = if listen == "0.0.0.0" { "localhost" } else { listen };
    eprintln!("the playground: http://{shown_at}:{port}/");
    eprintln!("  runs are written in {}", server.out.display());
    match &server.folders {
        Some(folders) => eprintln!("  models are looked for under {}", shown(folders)),
        None => eprintln!("  no models folder said (--models or DIFFUSE_MODELS): the page lists what is missing"),
    }
    if !server.ffmpeg {
        eprintln!("  ffmpeg is not on the PATH: clips are written as AVI, which a browser does not play");
    }
    if listen != "127.0.0.1" && listen != "localhost" && listen != "::1" {
        eprintln!("  listening on {listen}: anyone who reaches this port can run commands on this machine and read what they made");
    }

    let worker = Arc::clone(&server);
    std::thread::spawn(move || work(worker));
    for stream in listener.incoming().flatten() {
        let server = Arc::clone(&server);
        std::thread::spawn(move || {
            if let Err(error) = answer(&server, stream) {
                eprintln!("  a request failed: {error:#}");
            }
        });
    }
    Ok(())
}

/// The runs, one after the other: each is this program, started with the run's words.
fn work(server: Arc<Server>) {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("diffuse"));
    loop {
        let (id, command, mut args, folder) = {
            let mut state = server.state.lock().unwrap();
            let id = loop {
                if let Some(id) = state.queue.pop_front() {
                    break id;
                }
                state = server.work.wait(state).unwrap();
            };
            let Some(run) = state.runs.iter_mut().find(|r| r.id == id) else { continue };
            if run.status != Status::Queued {
                continue;
            }
            run.status = Status::Running;
            run.started = Some(Instant::now());
            let folder = run.folder(&server.out);
            let out = folder.join(format!("{}.{}", run.command, run.ext));
            let mut args = run.args.clone();
            args.extend(["-o".to_string(), out.display().to_string()]);
            (id, run.command.clone(), args, folder)
        };
        if let Some(folders) = &server.folders {
            let joined = std::env::join_paths(folders).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
            args.extend(["--models".to_string(), joined]);
        }
        let ended = match std::fs::create_dir_all(&folder) {
            Ok(()) => started(&server, id, &exe, &command, &args),
            Err(error) => Err(anyhow::anyhow!("{} cannot be made: {error}", folder.display())),
        };
        server.run(id, |run| {
            run.took = run.started.map(|s| s.elapsed().as_secs_f64());
            run.status = match &ended {
                Ok(true) => Status::Done,
                _ if run.stop => Status::Cancelled,
                _ => Status::Failed,
            };
            if let Err(error) = &ended {
                run.said(format!("{error:#}"));
            }
            run.made = made(&folder);
        });
        server.save(id);
    }
}

/// Runs one command to its end, its lines kept as they come; whether it ended well. It is stopped when the run is.
fn started(server: &Arc<Server>, id: u64, exe: &Path, command: &str, args: &[String]) -> Result<bool> {
    let mut child = Command::new(exe)
        .arg(command)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("{} cannot be started", exe.display()))?;
    let readers: Vec<_> = [child.stdout.take().map(|o| Box::new(o) as Box<dyn Read + Send>), child.stderr.take().map(|e| Box::new(e) as _)]
        .into_iter()
        .flatten()
        .map(|stream| {
            let server = Arc::clone(server);
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream);
                let mut line = Vec::new();
                while reader.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
                    let text = String::from_utf8_lossy(&line).trim_end().to_string();
                    server.run(id, |run| run.said(text));
                    line.clear();
                }
            })
        })
        .collect();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        let stop = server.state.lock().unwrap().runs.iter().any(|r| r.id == id && r.stop);
        if stop {
            let _ = child.kill();
            break child.wait()?;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    for reader in readers {
        let _ = reader.join();
    }
    Ok(status.success())
}

/// Which of every command's models are whole under `folders`, and what each misses.
fn catalogue(folders: Option<&[PathBuf]>) -> Value {
    let none: [PathBuf; 0] = [];
    let folders = folders.unwrap_or(&none);
    let missing = |files: &[(&str, &str)]| -> Vec<String> {
        files.iter().filter(|(_, name)| find_in(folders, name).is_none()).map(|(what, name)| format!("{what}: {}", either(name))).collect()
    };
    let entry = |name: &str, title: &str, missing: Vec<String>, extra: Value| {
        let mut value = json!({ "name": name, "title": title, "whole": missing.is_empty(), "missing": missing });
        if let (Some(value), Some(extra)) = (value.as_object_mut(), extra.as_object()) {
            value.extend(extra.clone());
        }
        value
    };
    let image: Vec<Value> = MODELS
        .iter()
        .map(|m| entry(m.name, m.title, missing(&m.files), json!({ "steps": m.steps, "guidance": m.guidance, "family": format!("{:?}", m.family) })))
        .collect();
    let flux3: Vec<Value> = MODELS
        .iter()
        .filter(|m| m.name.starts_with("flux3"))
        .map(|m| entry(m.name, &format!("{} (edit)", m.title), missing(&m.files), json!({ "steps": m.steps, "guidance": m.guidance })))
        .collect();
    let mut edit: Vec<Value> = QWEN_EDIT
        .iter()
        .map(|name| {
            let lacks = if find_in(folders, &format!("{name}/transformer")).is_some() { vec![] } else { vec![format!("{name}/transformer")] };
            entry(name.trim_start_matches("Qwen-Image-Edit-"), name, lacks, json!({ "steps": 40, "cfg": 4 }))
        })
        .collect();
    edit.extend(flux3);
    let upscale: Vec<Value> = [("4b", "Kandinsky ImageSR 2.0", UPSCALER), ("flash", "Kandinsky ImageSR 2.0 Flash", FLASH)]
        .into_iter()
        .map(|(name, title, files)| {
            let lacks = files.iter().filter(|(_, f)| upscaler_file(folders, f).is_none()).map(|(what, f)| format!("{what}: {f}")).collect();
            entry(name, title, lacks, json!({}))
        })
        .collect();
    let ltx = video_files(folders);
    let video = entry(
        "ltx-2.5",
        "LTX-2.5 distilled",
        missing(&ltx),
        json!({
            "dev": missing(&LTX_DEV).is_empty(),
            "dfr": missing(&LTX_DFR).is_empty(),
            "diffusion": missing(&[LTX_DIFFUSION]).is_empty(),
        }),
    );
    let sound = entry("ltx-2.5", "LTX-2.5's sound", missing(&[ltx[0], ltx[1], ltx[4]]), json!({}));
    let music = entry(
        "ace-music",
        "ACE Music V1 Flash",
        if ace_music_folder(folders).is_some() { vec![] } else { vec![format!("{ACE_MUSIC}/lm")] },
        json!({}),
    );
    let hdr = entry("ltx-2.5-hdr", "LTX-2.5 SDR-to-HDR", missing(&HDR), json!({}));
    json!({
        "image": image,
        "edit": edit,
        "upscale": upscale,
        "video": [video],
        "sound": [sound],
        "music": [music],
        "hdr": [hdr],
    })
}

/// A request read from the browser: its method, its path and query, its headers' values by lowercase name.
struct Request {
    method: String,
    path: String,
    query: Vec<(String, String)>,
    headers: Vec<(String, String)>,
}

impl Request {
    fn read(reader: &mut BufReader<TcpStream>) -> Result<Option<Request>> {
        let mut first = String::new();
        if reader.read_line(&mut first)? == 0 {
            return Ok(None);
        }
        let mut parts = first.split_whitespace();
        let (method, target) = (parts.next().unwrap_or("").to_string(), parts.next().unwrap_or("/").to_string());
        let mut headers = Vec::new();
        loop {
            let mut line = String::new();
            ensure!(reader.read_line(&mut line)? > 0, "the request ends in its headers");
            let line = line.trim_end();
            if line.is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
            }
            ensure!(headers.len() < 100, "too many headers");
        }
        let (path, query) = target.split_once('?').unwrap_or((&target, ""));
        let query = query.split('&').filter_map(|pair| pair.split_once('=').map(|(k, v)| (decoded(k), decoded(v)))).collect();
        Ok(Some(Request { method, path: decoded(path), query, headers }))
    }
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }
    fn param(&self, name: &str) -> Option<&str> {
        self.query.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }
    fn length(&self) -> u64 {
        self.header("content-length").and_then(|l| l.parse().ok()).unwrap_or(0)
    }
}

/// `%20` and `+` as what they stand for.
fn decoded(text: &str) -> String {
    let bytes = text.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(bytes.len()), 0);
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => match std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) {
                Some(byte) => {
                    out.push(byte);
                    i += 2;
                }
                None => out.push(b'%'),
            },
            byte => out.push(byte),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn answer(server: &Server, stream: TcpStream) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let Some(request) = Request::read(&mut reader)? else { return Ok(()) };
    let mut stream = stream;
    let reply = respond(server, &request, &mut reader);
    match reply {
        Ok(Reply::Json(value)) => send(&mut stream, "200 OK", "application/json", value.to_string().as_bytes(), &[]),
        Ok(Reply::Page) => send(&mut stream, "200 OK", "text/html; charset=utf-8", PAGE.as_bytes(), &[]),
        Ok(Reply::File(path)) => file(&mut stream, &request, &path),
        Ok(Reply::Missing) => send(&mut stream, "404 Not Found", "text/plain", b"not here", &[]),
        Err(error) => {
            let body = json!({ "error": format!("{error:#}") }).to_string();
            send(&mut stream, "400 Bad Request", "application/json", body.as_bytes(), &[])
        }
    }
}

enum Reply {
    Json(Value),
    Page,
    File(PathBuf),
    Missing,
}

fn respond(server: &Server, request: &Request, body: &mut BufReader<TcpStream>) -> Result<Reply> {
    let id = || request.param("id").and_then(|id| id.parse::<u64>().ok()).context("which run: ?id=");
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/") => Ok(Reply::Page),
        ("GET", "/api/state") => {
            let state = server.state.lock().unwrap();
            let runs: Vec<Value> = state.runs.iter().map(|r| r.summary(&server.out)).collect();
            Ok(Reply::Json(json!({
                "version": env!("CARGO_PKG_VERSION"),
                "models": state.models,
                "folders": server.folders.as_ref().map(|f| shown(f)),
                "out": server.out.display().to_string(),
                "ffmpeg": server.ffmpeg,
                "queue": state.queue.iter().collect::<Vec<_>>(),
                "runs": runs,
            })))
        }
        ("GET", "/api/lines") => {
            let (id, from) = (id()?, request.param("from").and_then(|f| f.parse::<usize>().ok()).unwrap_or(0));
            let state = server.state.lock().unwrap();
            let run = state.runs.iter().find(|r| r.id == id).context("no such run")?;
            let from = from.min(run.lines.len());
            Ok(Reply::Json(json!({ "from": from, "lines": run.lines[from..], "status": run.status.name() })))
        }
        ("POST", "/api/run") => {
            let mut text = Vec::new();
            body.take(request.length().min(1 << 20)).read_to_end(&mut text)?;
            let asked: Value = serde_json::from_slice(&text).context("the run is asked for in JSON")?;
            let command = asked["command"].as_str().context("which command")?.to_string();
            let args: Vec<String> = asked["args"]
                .as_array()
                .context("the command's words: args")?
                .iter()
                .map(|v| v.as_str().map(String::from).context("each word is a string"))
                .collect::<Result<_>>()?;
            let ext = asked["ext"].as_str().unwrap_or("").to_string();
            let id = queued(server, command, args, ext)?;
            Ok(Reply::Json(json!({ "id": id })))
        }
        ("POST", "/api/stop") => {
            let id = id()?;
            let mut state = server.state.lock().unwrap();
            state.queue.retain(|&q| q != id);
            let run = state.runs.iter_mut().find(|r| r.id == id).context("no such run")?;
            run.stop = true;
            if run.status == Status::Queued {
                run.status = Status::Cancelled;
            }
            Ok(Reply::Json(json!({ "id": id })))
        }
        ("POST", "/api/forget") => {
            // A run put away: its folder moved into `forgotten/`, nothing deleted.
            let id = id()?;
            let mut state = server.state.lock().unwrap();
            let at = state.runs.iter().position(|r| r.id == id).context("no such run")?;
            ensure!(!matches!(state.runs[at].status, Status::Running | Status::Queued), "stop the run first");
            let folder = state.runs[at].folder(&server.out);
            if folder.exists() {
                let away = server.out.join("forgotten");
                std::fs::create_dir_all(&away)?;
                std::fs::rename(&folder, away.join(id.to_string()))?;
            }
            state.runs.remove(at);
            Ok(Reply::Json(json!({ "id": id })))
        }
        ("POST", "/api/rescan") => {
            let models = catalogue(server.folders.as_deref());
            server.state.lock().unwrap().models = models;
            Ok(Reply::Json(json!({ "ok": true })))
        }
        ("POST", "/api/upload") => {
            let name: String = request
                .param("name")
                .unwrap_or("upload")
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '_' })
                .collect();
            let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
            let path = server.out.join("uploads").join(format!("{stamp}-{}", name.trim_start_matches('.')));
            let partial = path.with_extension("partial");
            let mut file = std::fs::File::create(&partial)?;
            let length = request.length();
            let copied = std::io::copy(&mut body.take(length), &mut file)?;
            drop(file);
            ensure!(copied == length, "the upload ended after {copied} of {length} bytes");
            std::fs::rename(&partial, &path)?;
            Ok(Reply::Json(json!({ "path": path.display().to_string() })))
        }
        ("GET", "/api/gpu") => {
            let exe = std::env::current_exe()?;
            let said = Command::new(exe).arg("gpu").output()?;
            let text = format!("{}{}", String::from_utf8_lossy(&said.stdout), String::from_utf8_lossy(&said.stderr));
            Ok(Reply::Json(json!({ "gpu": text.trim() })))
        }
        ("GET", "/api/look") => {
            // A file of this machine shown in the page (a picture or clip named by its path): only what a run could read.
            let path = PathBuf::from(request.param("path").context("which file: ?path=")?);
            ensure!(path.is_absolute() && path.is_file(), "{} is not a file", path.display());
            ensure!(kind(&path).is_some_and(|k| !k.starts_with("application")), "{} is not a picture, a clip or a sound", path.display());
            Ok(Reply::File(path))
        }
        ("GET", path) if path.starts_with("/files/") => {
            let inside = Path::new(&path["/files/".len()..]);
            ensure!(inside.components().all(|c| matches!(c, Component::Normal(_))), "not a file of the playground");
            let full = server.out.join(inside);
            Ok(if full.is_file() { Reply::File(full) } else { Reply::Missing })
        }
        _ => Ok(Reply::Missing),
    }
}

/// A run asked for, put in the queue: its id.
fn queued(server: &Server, command: String, args: Vec<String>, ext: String) -> Result<u64> {
    let (_, exts) = COMMANDS.iter().find(|(c, _)| *c == command).with_context(|| format!("{command} is not a command the playground runs"))?;
    let ext = if ext.is_empty() { exts[0].to_string() } else { ext };
    ensure!(exts.contains(&ext.as_str()), "{command} writes {}, not {ext}", exts.join(", "));
    // (The words are read as the command will read them, so an option whose value is missing is refused here.)
    let words = Words::read(&std::iter::once(command.clone()).chain(args.iter().cloned()).collect::<Vec<_>>())?;
    if let Some((name, _)) = words.options.iter().find(|(name, _)| OWN.contains(&name.as_str())) {
        bail!("{name} is the playground's to say");
    }
    let mut state = server.state.lock().unwrap();
    let id = state.next;
    state.next += 1;
    let asked = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let run =
        Run { id, command, args, ext, status: Status::Queued, lines: Vec::new(), asked, started: None, took: None, made: Vec::new(), stop: false };
    state.runs.push(run);
    state.queue.push_back(id);
    drop(state);
    server.work.notify_one();
    Ok(id)
}

fn send(stream: &mut TcpStream, status: &str, kind: &str, body: &[u8], more: &[(&str, String)]) -> Result<()> {
    let mut head =
        format!("HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n", body.len());
    for (name, value) in more {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    Ok(())
}

/// What a file is, by its extension, as a browser is told.
fn kind(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "mp4" | "m4v" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "avi" => "video/x-msvideo",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "exr" => "application/octet-stream",
        "txt" | "log" => "text/plain; charset=utf-8",
        "json" => "application/json",
        _ => return None,
    })
}

/// A file sent whole, or the part a `Range` asks for (a clip's player seeks so).
fn file(stream: &mut TcpStream, request: &Request, path: &Path) -> Result<()> {
    let mut file = std::fs::File::open(path)?;
    let size = file.metadata()?.len();
    let kind = kind(path).unwrap_or("application/octet-stream");
    let range = request.header("range").and_then(|r| r.strip_prefix("bytes=")).and_then(|r| r.split_once('-')).and_then(|(a, b)| {
        let from: u64 = a.parse().ok()?;
        let to: u64 = if b.is_empty() { size.saturating_sub(1) } else { b.parse::<u64>().ok()?.min(size.saturating_sub(1)) };
        (from <= to && to < size).then_some((from, to))
    });
    let (status, from, length) = match range {
        Some((from, to)) => ("206 Partial Content", from, to - from + 1),
        None => ("200 OK", 0, size),
    };
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {length}\r\nAccept-Ranges: bytes\r\nCache-Control: no-cache\r\nConnection: close\r\n"
    );
    if range.is_some() {
        head.push_str(&format!("Content-Range: bytes {from}-{}/{size}\r\n", from + length - 1));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    use std::io::Seek;
    file.seek(std::io::SeekFrom::Start(from))?;
    // (A browser that has what it wants closes the connection: not an error worth a line.)
    let _ = std::io::copy(&mut file.take(length), stream);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_query_s_escapes_are_read() {
        assert_eq!(decoded("a%20b+c"), "a b c");
        assert_eq!(decoded("C%3A%5Cmodels%5Cx.png"), "C:\\models\\x.png");
        assert_eq!(decoded("100%"), "100%");
        assert_eq!(decoded("%zz"), "%zz");
        assert_eq!(decoded("%e2%9c%93"), "\u{2713}");
    }

    #[test]
    fn a_run_is_refused_its_output_and_unknown_commands() {
        let server = Server {
            state: Mutex::new(State { runs: Vec::new(), queue: VecDeque::new(), next: 1, models: json!({}) }),
            work: Condvar::new(),
            out: std::env::temp_dir(),
            folders: None,
            ffmpeg: false,
        };
        let words = |list: &[&str]| list.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        assert!(queued(&server, "image".into(), words(&["a fox", "-o", "x.png"]), String::new()).is_err());
        assert!(queued(&server, "image".into(), words(&["a fox", "--models", "C:/"]), String::new()).is_err());
        assert!(queued(&server, "gpu".into(), words(&[]), String::new()).is_err());
        assert!(queued(&server, "video".into(), words(&["a fox"]), "png".into()).is_err());
        assert!(queued(&server, "image".into(), words(&["a fox", "--steps"]), String::new()).is_err());
        assert_eq!(queued(&server, "image".into(), words(&["a fox", "--steps", "4"]), String::new()).unwrap(), 1);
        assert_eq!(queued(&server, "video".into(), words(&["a fox"]), "mp4".into()).unwrap(), 2);
        let state = server.state.lock().unwrap();
        assert_eq!((state.queue.len(), state.runs[0].ext.as_str(), state.runs[1].status), (2, "png", Status::Queued));
    }

    #[test]
    fn a_run_s_lines_keep_their_start_and_end() {
        let mut run = Run {
            id: 1,
            command: "image".into(),
            args: vec![],
            ext: "png".into(),
            status: Status::Running,
            lines: vec![],
            asked: 0,
            started: None,
            took: None,
            made: vec![],
            stop: false,
        };
        for i in 0..LINES + 10 {
            run.said(i.to_string());
        }
        assert_eq!((run.lines.len(), run.lines[0].as_str(), run.lines.last().unwrap().as_str()), (LINES, "0", (LINES + 9).to_string().as_str()));
    }
}
