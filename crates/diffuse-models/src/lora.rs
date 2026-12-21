//! LoRAs of any model: read as their trainers write them, their layers found in the model by any of the names
//! those use, and merged into its weights as they are read from the file (`WeightFile::patch`). A merged model runs
//! at its own speed, in every kind of product, streamed or not; several LoRAs add up before the one rounding.

use anyhow::{Context, Result, bail, ensure};
use diffuse_weights::{WeightFile, to_floats};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

/// A LoRA's file and how strongly it is added.
#[derive(Clone, Debug, PartialEq)]
pub struct Lora {
    pub path: PathBuf,
    pub strength: f32,
}

impl Lora {
    /// `path` or `path:strength` (1 unsaid). A drive's colon is not a strength's.
    pub fn parse(text: &str) -> Lora {
        match text.rsplit_once(':').and_then(|(path, s)| Some((path, s.parse::<f32>().ok().filter(|v| v.is_finite())?))) {
            Some((path, strength)) if path.len() > 1 => Lora { path: path.into(), strength },
            _ => Lora { path: text.into(), strength: 1.0 },
        }
    }
}

/// What merging a LoRA did: the model's layers it changed, and its own layers that the model has not.
#[derive(Clone, Debug, Default)]
pub struct Merged {
    pub layers: usize,
    pub unknown: Vec<String>,
}

/// Rows and columns, and the numbers row by row.
struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    fn read(file: &WeightFile, name: &str) -> Result<Matrix> {
        let t = file.get(name).with_context(|| format!("no tensor named {name}"))?;
        let data = to_floats(&t.dtype, file.bytes(name)?).with_context(|| name.to_string())?;
        // (A convolution's factor is flat past its first dimension; a vector is one row.)
        let rows = if t.shape.len() < 2 { 1 } else { t.shape[0] as usize };
        ensure!(rows > 0 && !data.is_empty(), "{name} is empty");
        Ok(Matrix { rows, cols: data.len() / rows, data })
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..][..self.cols]
    }

    /// The product with another, whole: for the small factors of a factored factor.
    fn times(&self, other: &Matrix) -> Result<Matrix> {
        ensure!(self.cols == other.rows, "factors of {} x {} and {} x {}", self.rows, self.cols, other.rows, other.cols);
        let mut data = vec![0f32; self.rows * other.cols];
        add_product(self, other, 1.0, 0..self.rows, &mut data);
        Ok(Matrix { rows: self.rows, cols: other.cols, data })
    }
}

/// `out += scale up down`, for the rows `rows` of `up`.
fn add_product(up: &Matrix, down: &Matrix, scale: f32, rows: Range<usize>, out: &mut [f32]) {
    /// Columns by panels of 64, each of the rank's rows copied next to one another; then two rows' panels summed in
    /// the processor's registers over the whole rank.
    #[inline(always)]
    fn run(up: &Matrix, down: &Matrix, scale: f32, rows: Range<usize>, out: &mut [f32], sum: impl Fn(f32, f32, f32) -> f32 + Copy) {
        const WIDE: usize = 64;
        const AT_ONCE: usize = 2;
        let k = down.cols;
        let mut panel = vec![[0f32; WIDE]; down.rows];
        for left in (0..k).step_by(WIDE) {
            let right = (left + WIDE).min(k);
            for (j, part) in panel.iter_mut().enumerate() {
                part[..right - left].copy_from_slice(&down.data[j * k + left..j * k + right]);
            }
            for (i, both) in rows.clone().step_by(AT_ONCE).zip(out.chunks_mut(AT_ONCE * k)) {
                let mut sums = [[0f32; WIDE]; AT_ONCE];
                let count = both.len() / k;
                let (first, second) = (up.row(i), up.row(i + count - 1));
                for ((part, a), b) in panel.iter().zip(first).zip(second) {
                    for x in 0..WIDE {
                        sums[0][x] = sum(*a, part[x], sums[0][x]);
                    }
                    for x in 0..WIDE {
                        sums[1][x] = sum(*b, part[x], sums[1][x]);
                    }
                }
                for (row, sums) in both.chunks_exact_mut(k).zip(&sums) {
                    row[left..right].iter_mut().zip(sums).for_each(|(o, s)| *o += scale * s);
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f,fma")]
        fn widest(up: &Matrix, down: &Matrix, scale: f32, rows: Range<usize>, out: &mut [f32]) {
            run(up, down, scale, rows, out, |a, b, c| a.mul_add(b, c))
        }
        #[target_feature(enable = "avx2,fma")]
        fn wide(up: &Matrix, down: &Matrix, scale: f32, rows: Range<usize>, out: &mut [f32]) {
            run(up, down, scale, rows, out, |a, b, c| a.mul_add(b, c))
        }
        if std::arch::is_x86_feature_detected!("fma") {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: the processor has AVX-512 and fused multiply-adds, asked just above.
                return unsafe { widest(up, down, scale, rows, out) };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the processor has AVX2 and fused multiply-adds, asked just above.
                return unsafe { wide(up, down, scale, rows, out) };
            }
        }
    }
    // (On ARM a fused multiply-add is one of the processor's own; elsewhere it would be a call.)
    let each = |a: f32, b: f32, c: f32| if cfg!(target_arch = "aarch64") { a.mul_add(b, c) } else { a * b + c };
    run(up, down, scale, rows, out, each)
}

/// What a LoRA adds to one layer, by its kind, the strength and the rank's scale folded into `scale`.
enum Delta {
    /// `up down` (LoRA).
    Product { up: Matrix, down: Matrix, scale: f32 },
    /// The Kronecker product of two (LoKr): the entry at row `i m + p`, column `j q + r` is `a[i, j] b[p, r]`.
    Kronecker { a: Matrix, b: Matrix, scale: f32 },
    /// Two products multiplied number by number (LoHa).
    Hadamard { a: [Matrix; 2], b: [Matrix; 2], scale: f32 },
    /// The difference itself.
    Whole { all: Matrix, scale: f32 },
}

impl Delta {
    fn shape(&self) -> (usize, usize) {
        match self {
            Delta::Product { up, down, .. } => (up.rows, down.cols),
            Delta::Kronecker { a, b, .. } => (a.rows * b.rows, a.cols * b.cols),
            Delta::Hadamard { a: [up, down], .. } => (up.rows, down.cols),
            Delta::Whole { all, .. } => (all.rows, all.cols),
        }
    }

    /// Adds its rows `rows` to `out`.
    fn add(&self, rows: Range<usize>, out: &mut [f32]) {
        match self {
            Delta::Product { up, down, scale } => add_product(up, down, *scale, rows, out),
            Delta::Kronecker { a, b, scale } => {
                for (i, row) in rows.zip(out.chunks_exact_mut(a.cols * b.cols)) {
                    let right = b.row(i % b.rows);
                    for (part, x) in row.chunks_exact_mut(b.cols).zip(a.row(i / b.rows)) {
                        let c = x * scale;
                        part.iter_mut().zip(right).for_each(|(o, y)| *o += c * y);
                    }
                }
            }
            Delta::Hadamard { a, b, scale } => {
                let cols = a[1].cols;
                let (mut x, mut y) = (vec![0f32; rows.len() * cols], vec![0f32; rows.len() * cols]);
                add_product(&a[0], &a[1], *scale, rows.clone(), &mut x);
                add_product(&b[0], &b[1], 1.0, rows, &mut y);
                out.iter_mut().zip(x).zip(y).for_each(|((o, x), y)| *o += x * y);
            }
            Delta::Whole { all, scale } => {
                let data = &all.data[rows.start * all.cols..rows.end * all.cols];
                out.iter_mut().zip(data).for_each(|(o, v)| *o += scale * v);
            }
        }
    }

    /// The layer's delta from its tensors (by what each is, `PARTS`), `scale` being the strength.
    fn read(file: &WeightFile, parts: &BTreeMap<&'static str, String>, strength: f32, alpha: Option<f32>) -> Result<Option<Delta>> {
        let has = |part: &str| parts.contains_key(part);
        let matrix = |part: &str| Matrix::read(file, parts.get(part).with_context(|| format!("its {part} is missing"))?);
        let alpha = match parts.get("alpha") {
            Some(name) => Some(Matrix::read(file, name)?.data[0]),
            None => alpha,
        };
        let scaled = |rank: usize| strength * alpha.map_or(1.0, |a| a / rank as f32);
        ensure!(!has("dora"), "it is a DoRA (a LoRA with a magnitude for each column): not supported yet");
        ensure!(!has("mid") && !has("lokr_t2") && !has("hada_t1") && !has("hada_t2"), "it factors a convolution in three: not supported");
        Ok(Some(if has("up") || has("down") {
            let (up, down) = (matrix("up")?, matrix("down")?);
            ensure!(up.cols == down.rows, "its factors are of ranks {} and {}", up.cols, down.rows);
            let scale = scaled(down.rows);
            Delta::Product { up, down, scale }
        } else if has("lokr_w1") || has("lokr_w1_a") {
            // (The rank is that of a factor given as a product: both whole, no scale is applied. LyCORIS.)
            let mut rank = None;
            let mut factor = |whole: &str, a: &str, b: &str| -> Result<Matrix> {
                if has(whole) {
                    return matrix(whole);
                }
                let (a, b) = (matrix(a)?, matrix(b)?);
                rank = Some(b.rows);
                a.times(&b)
            };
            let a = factor("lokr_w1", "lokr_w1_a", "lokr_w1_b")?;
            let b = factor("lokr_w2", "lokr_w2_a", "lokr_w2_b")?;
            Delta::Kronecker { a, b, scale: rank.map_or(strength, scaled) }
        } else if has("hada_w1_a") {
            let a = [matrix("hada_w1_a")?, matrix("hada_w1_b")?];
            let b = [matrix("hada_w2_a")?, matrix("hada_w2_b")?];
            ensure!(a[0].cols == a[1].rows && b[0].cols == b[1].rows && a[0].rows == b[0].rows && a[1].cols == b[1].cols, "its factors do not fit");
            let scale = scaled(a[1].rows);
            Delta::Hadamard { a, b, scale }
        } else if has("diff") {
            Delta::Whole { all: matrix("diff")?, scale: strength }
        } else {
            // An alpha alone.
            return Ok(None);
        }))
    }
}

/// How the tensors of a layer end, and what each is.
const PARTS: [(&str, &str); 27] = [
    (".lora_A.weight", "down"),
    (".lora_B.weight", "up"),
    (".lora_A.default.weight", "down"),
    (".lora_B.default.weight", "up"),
    (".lora_down.weight", "down"),
    (".lora_up.weight", "up"),
    (".lora.down.weight", "down"),
    (".lora.up.weight", "up"),
    (".lora_A", "down"),
    (".lora_B", "up"),
    (".lora_mid.weight", "mid"),
    (".alpha", "alpha"),
    (".dora_scale", "dora"),
    (".lokr_w1", "lokr_w1"),
    (".lokr_w1_a", "lokr_w1_a"),
    (".lokr_w1_b", "lokr_w1_b"),
    (".lokr_w2", "lokr_w2"),
    (".lokr_w2_a", "lokr_w2_a"),
    (".lokr_w2_b", "lokr_w2_b"),
    (".lokr_t2", "lokr_t2"),
    (".hada_w1_a", "hada_w1_a"),
    (".hada_w1_b", "hada_w1_b"),
    (".hada_w2_a", "hada_w2_a"),
    (".hada_w2_b", "hada_w2_b"),
    (".hada_t1", "hada_t1"),
    (".hada_t2", "hada_t2"),
    (".diff", "diff"),
];

/// What trainers write before a layer's name.
const PREFIXES: [&str; 8] =
    ["base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet.", "lora_unet_", "lora_transformer_", "lycoris_"];

/// A layer's name without what trainers write before it.
fn bare(mut name: &str) -> &str {
    while let Some(rest) = PREFIXES.iter().find_map(|p| name.strip_prefix(p)) {
        name = rest;
    }
    name
}

/// Rows of a layer, as a LoRA knows it, that are rows of a tensor of the model's.
#[derive(Clone, Debug, PartialEq)]
struct Place {
    file: usize,
    tensor: String,
    /// The tensor's rows, and the first of the layer's that they are.
    rows: Range<usize>,
    from: usize,
}

/// Every name a model's layers go by, and where each is in its files.
fn places(files: &[WeightFile]) -> HashMap<String, Vec<Place>> {
    let mut names: HashMap<String, Vec<Place>> = HashMap::new();
    for (file, f) in files.iter().enumerate() {
        for t in f.tensors() {
            let rows = if t.shape.len() < 2 { 1 } else { t.shape[0] as usize };
            let place = |rows: Range<usize>, from: usize| Place { file, tensor: t.name.clone(), rows, from };
            let own = bare(&t.name);
            let own = own.strip_suffix(".weight").unwrap_or(own);
            let mut add = |name: String, place: Place| {
                let known = names.entry(name).or_default();
                if !known.contains(&place) {
                    known.push(place);
                }
            };
            add(own.to_string(), place(0..rows, 0));
            for (name, at, from) in aliases(own, rows) {
                add(name, place(at, from));
            }
        }
    }
    // Kohya's trainers write a name's dots as underscores.
    let written: Vec<(String, Vec<Place>)> = names.iter().map(|(n, p)| (n.replace('.', "_"), p.clone())).collect();
    for (name, place) in written {
        names.entry(name).or_insert(place);
    }
    names
}

/// The other names of a layer of `rows` rows: for each, the rows of the layer it is, and the first row of its own
/// that they are.
fn aliases(own: &str, rows: usize) -> Vec<(String, Range<usize>, usize)> {
    let mut all = Vec::new();
    let mut whole = |name: String| all.push((name, 0..rows, 0));
    // A layer of queries, keys and values kept as three, by the name of the one: each a third.
    for (i, part) in [".to_q", ".to_k", ".to_v"].iter().enumerate() {
        if let Some(block) = own.strip_suffix(part) {
            return vec![(format!("{block}.qkv"), 0..rows, i * rows)];
        }
    }
    // MOSS-Image's in ComfyUI's file, one tensor: a LoRA knows the three.
    if let Some(block) = own.strip_suffix(".proj.qkv") {
        let third = rows / 3;
        return ["q", "k", "v"].iter().enumerate().map(|(i, q)| (format!("{block}.proj.{q}"), i * third..(i + 1) * third, 0)).collect();
    }
    if let Some(block) = own.strip_suffix(".to_out.0") {
        for name in ["out", "o", "to_out"] {
            whole(format!("{block}.{name}"));
        }
    }
    // Z-Image's names in ComfyUI.
    for (theirs, ours) in [("final_layer.", "all_final_layer.2-1."), ("x_embedder", "all_x_embedder.2-1")] {
        if let Some(rest) = own.strip_prefix(ours) {
            whole(format!("{theirs}{rest}"));
        }
    }
    // FLUX.2's names in diffusers.
    let renamed = [
        ("img_in", "x_embedder"),
        ("txt_in", "context_embedder"),
        ("time_in.in_layer", "time_guidance_embed.timestep_embedder.linear_1"),
        ("time_in.out_layer", "time_guidance_embed.timestep_embedder.linear_2"),
        ("double_stream_modulation_img.lin", "double_stream_modulation_img.linear"),
        ("double_stream_modulation_txt.lin", "double_stream_modulation_txt.linear"),
        ("single_stream_modulation.lin", "single_stream_modulation.linear"),
        ("final_layer.linear", "proj_out"),
    ];
    if let Some((_, theirs)) = renamed.iter().find(|(ours, _)| *ours == own) {
        whole(theirs.to_string());
    }
    if own == "final_layer.adaLN_modulation.1" {
        // (The scale then the shift there, the shift then the scale here.)
        let half = rows / 2;
        all.extend([("norm_out.linear".to_string(), 0..half, half), ("norm_out.linear".to_string(), half..rows, 0)]);
        return all;
    }
    if own == "final_layer.image.adaLN_modulation.1" {
        // (FLUX 3's: the same two halves.)
        let half = rows / 2;
        all.extend([("norm_out.linear".to_string(), 0..half, half), ("norm_out.linear".to_string(), half..rows, 0)]);
        return all;
    }
    if let Some(theirs) = krea2_name(own).or_else(|| flux3_name(own)) {
        whole(theirs);
        return all;
    }
    let block = |kind: &str| own.strip_prefix(kind).and_then(|rest| rest.split_once('.'));
    if let Some((n, layer)) = block("single_blocks.") {
        match layer {
            "linear1" => whole(format!("single_transformer_blocks.{n}.attn.to_qkv_mlp_proj")),
            "linear2" => whole(format!("single_transformer_blocks.{n}.attn.to_out")),
            _ => {}
        }
    }
    if let Some((n, layer)) = block("double_blocks.") {
        let third = rows / 3;
        let mut split = |names: [&str; 3]| {
            all.extend(names.iter().enumerate().map(|(i, name)| (format!("transformer_blocks.{n}.attn.{name}"), i * third..(i + 1) * third, 0)));
        };
        match layer {
            "img_attn.qkv" => split(["to_q", "to_k", "to_v"]),
            "txt_attn.qkv" => split(["add_q_proj", "add_k_proj", "add_v_proj"]),
            _ => {
                let theirs = match layer {
                    "img_attn.proj" => "attn.to_out.0",
                    "txt_attn.proj" => "attn.to_add_out",
                    "img_mlp.0" => "ff.linear_in",
                    "img_mlp.2" => "ff.linear_out",
                    "txt_mlp.0" => "ff_context.linear_in",
                    "txt_mlp.2" => "ff_context.linear_out",
                    _ => return all,
                };
                all.push((format!("transformer_blocks.{n}.{theirs}"), 0..rows, 0));
            }
        }
    }
    all
}

/// A layer of FLUX 3 by its name in diffusers' files (and its trainers').
fn flux3_name(own: &str) -> Option<String> {
    let alone = [
        ("time_in.in_layer", "timestep_embedder.linear_1"),
        ("time_in.out_layer", "timestep_embedder.linear_2"),
        ("ref_time_in.in_layer", "target_timestep_embedder.linear_1"),
        ("ref_time_in.out_layer", "target_timestep_embedder.linear_2"),
        ("final_layer.image.linear", "proj_out"),
    ];
    if let Some((_, theirs)) = alone.iter().find(|(ours, _)| *ours == own) {
        return Some(theirs.to_string());
    }
    if let Some(kind) = own.strip_prefix("emb_in.") {
        return Some(format!("x_embedders.{kind}"));
    }
    let kinds =
        [("content_mode_blocks.", "mode_blocks."), ("txt_mode_blocks.", "txt_mode_blocks."), ("single_blocks.", "single_transformer_blocks.")];
    let (kind, rest) = kinds.iter().find_map(|(ours, theirs)| own.strip_prefix(ours).map(|rest| (*theirs, rest)))?;
    let (block, layer) = rest.rsplit_once('.')?;
    let theirs = match layer {
        "q_proj" => "attn.to_q",
        "k_proj" => "attn.to_k",
        "v_proj" => "attn.to_v",
        "attn_out" => "attn.to_out.0",
        "mlp_in" => "ff.linear_in",
        "mlp_out" => "ff.linear_out",
        _ => return None,
    };
    Some(format!("{kind}{block}.{theirs}"))
}

/// A layer of Krea 2 by its name in diffusers' files (and its trainers').
fn krea2_name(own: &str) -> Option<String> {
    let alone = [
        ("first", "img_in"),
        ("last.linear", "final_layer.linear"),
        ("tmlp.0", "time_embed.linear_1"),
        ("tmlp.2", "time_embed.linear_2"),
        ("tproj.1", "time_mod_proj"),
        ("txtmlp.1", "txt_in.linear_1"),
        ("txtmlp.3", "txt_in.linear_2"),
        ("txtfusion.projector", "text_fusion.projector"),
    ];
    if let Some((_, theirs)) = alone.iter().find(|(ours, _)| *ours == own) {
        return Some(theirs.to_string());
    }
    let kinds = [
        ("blocks.", "transformer_blocks."),
        ("txtfusion.layerwise_blocks.", "text_fusion.layerwise_blocks."),
        ("txtfusion.refiner_blocks.", "text_fusion.refiner_blocks."),
    ];
    let (kind, rest) = kinds.iter().find_map(|(ours, theirs)| own.strip_prefix(ours).map(|rest| (*theirs, rest)))?;
    let (n, layer) = rest.split_once('.')?;
    let theirs = match layer {
        "attn.wq" => "attn.to_q",
        "attn.wk" => "attn.to_k",
        "attn.wv" => "attn.to_v",
        "attn.gate" => "attn.to_gate",
        "attn.wo" => "attn.to_out.0",
        "mlp.gate" => "ff.gate",
        "mlp.up" => "ff.up",
        "mlp.down" => "ff.down",
        _ => return None,
    };
    Some(format!("{kind}{n}.{theirs}"))
}

/// The scale diffusers writes for all the layers beside them (`lora_adapter_metadata`), as an alpha for a rank.
fn written_alpha(file: &WeightFile) -> Option<(f32, f32)> {
    let text = file.metadata().get("lora_adapter_metadata")?;
    let json: serde_json::Value = serde_json::from_str(text).ok()?;
    let number = |name: &str| ["transformer.", ""].iter().find_map(|p| json.get(format!("{p}{name}"))?.as_f64());
    Some((number("lora_alpha")? as f32, number("r")? as f32))
}

/// Merges LoRAs into a model's files, in every read of them that follows. A LoRA none of whose layers is the
/// model's, or one of whose layers is of another size, is one of another model and is refused.
pub fn merge(files: &mut [WeightFile], loras: &[Lora]) -> Result<Vec<Merged>> {
    if loras.is_empty() {
        return Ok(Vec::new());
    }
    let places = places(files);
    loras.iter().map(|lora| merge_one(files, &places, lora).with_context(|| format!("the LoRA {}", lora.path.display()))).collect()
}

fn merge_one(files: &mut [WeightFile], places: &HashMap<String, Vec<Place>>, lora: &Lora) -> Result<Merged> {
    let file = WeightFile::open(&lora.path)?;
    let mut layers: BTreeMap<String, BTreeMap<&'static str, String>> = BTreeMap::new();
    let mut unknown = Vec::new();
    for t in file.tensors() {
        // A bias's difference is a layer of its own, whole.
        if let Some(layer) = t.name.strip_suffix(".diff_b") {
            layers.entry(format!("{layer}.bias")).or_default().insert("diff", t.name.clone());
            continue;
        }
        match PARTS.iter().find_map(|(end, part)| Some((t.name.strip_suffix(end)?, *part))) {
            Some((layer, part)) => _ = layers.entry(layer.to_string()).or_default().insert(part, t.name.clone()),
            None => unknown.push(t.name.clone()),
        }
    }
    let alpha = written_alpha(&file);
    let mut merged = Merged { layers: 0, unknown };
    let first = layers.keys().next().cloned();
    for (layer, parts) in &layers {
        let Some(at) = places.get(bare(layer)) else {
            merged.unknown.push(layer.clone());
            continue;
        };
        let alpha = alpha.and_then(|(alpha, rank)| Some(alpha / rank * file.get(parts.get("down")?)?.shape.first().copied()? as f32));
        let Some(delta) = Delta::read(&file, parts, lora.strength, alpha).with_context(|| layer.clone())? else { continue };
        let (rows, cols) = delta.shape();
        for place in at {
            let tensor = files[place.file].get(&place.tensor).expect("found in this file");
            let width = tensor.elements() as usize / if tensor.shape.len() < 2 { 1 } else { tensor.shape[0] as usize };
            let expected = at.iter().map(|p| p.from + p.rows.len()).max().unwrap_or(0);
            if (rows, cols) != (expected, width) {
                bail!("its layer {layer} is {rows} x {cols}, the model's is {expected} x {width}: it is a LoRA of another model");
            }
        }
        let delta = Arc::new(delta);
        for place in at {
            let (delta, from) = (delta.clone(), place.from);
            let add = Arc::new(move |rows: Range<usize>, out: &mut [f32]| delta.add(from + rows.start..from + rows.end, out));
            files[place.file].patch(&place.tensor, place.rows.clone(), add)?;
        }
        merged.layers += 1;
    }
    ensure!(
        merged.layers > 0,
        "it has no layer of this model: it is one of another model ({})",
        first.map_or("it holds no LoRA".to_string(), |l| format!("its first layer is {l}"))
    );
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use diffuse_weights::{Dtype, ReadOptions, TensorData, write_safetensors};
    use std::path::Path;

    /// Numbers that are all different, small enough for sums of products to be exact in floats.
    fn numbers(count: usize, seed: usize) -> Vec<f32> {
        (0..count).map(|i| ((i * 7 + seed * 13) % 17) as f32 - 8.0).collect()
    }

    fn write(path: &Path, tensors: &[(&str, &[u64], &[f32])]) {
        let bytes: Vec<Vec<u8>> = tensors.iter().map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect()).collect();
        let data: Vec<_> = tensors.iter().zip(&bytes).map(|((name, shape, _), data)| TensorData { name, dtype: Dtype::F32, shape, data }).collect();
        write_safetensors(path, &data, &BTreeMap::new()).unwrap();
    }

    fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("diffuse-lora-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    /// `up` (n x r) times `down` (r x k), times a scale.
    fn product(up: &[f32], down: &[f32], r: usize, scale: f32) -> Vec<f32> {
        let k = down.len() / r;
        up.chunks(r).flat_map(|u| (0..k).map(move |x| scale * (0..r).map(|j| u[j] * down[j * k + x]).sum::<f32>())).collect()
    }

    /// How fast the product is on one thread: `cargo test --release -p diffuse-models merges_at -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn merges_at() {
        let matrix = |rows: usize, cols: usize| Matrix { rows, cols, data: numbers(rows * cols, 3) };
        let (up, down, mut out) = (matrix(512, 450), matrix(450, 4096), vec![0f32; 512 * 4096]);
        let start = std::time::Instant::now();
        (0..4).for_each(|_| add_product(&up, &down, 0.5, 0..512, &mut out));
        println!("{:.1} GFLOPS a thread ({})", 4.0 * 2.0 * (512 * 450 * 4096) as f64 / start.elapsed().as_secs_f64() / 1e9, out[5]);
    }

    #[test]
    fn a_strength_follows_the_path() {
        let of = |text: &str| (Lora::parse(text).path.display().to_string(), Lora::parse(text).strength);
        assert_eq!(of("a.safetensors"), ("a.safetensors".into(), 1.0));
        assert_eq!(of("a.safetensors:0.8"), ("a.safetensors".into(), 0.8));
        assert_eq!(of(r"C:\l\a.safetensors"), (r"C:\l\a.safetensors".into(), 1.0));
        assert_eq!(of(r"C:\l\a.safetensors:-1"), (r"C:\l\a.safetensors".into(), -1.0));
    }

    #[test]
    fn a_lora_is_added_by_each_of_its_layers_names() {
        let folder = folder("names");
        // One attention of 5 inputs whose queries, keys and values are one layer (Klein's), and one whose are three.
        let (fused, split) = (numbers(6 * 5, 1), numbers(2 * 5, 2));
        let model = folder.join("model.safetensors");
        write(
            &model,
            &[
                ("double_blocks.0.img_attn.qkv.weight", &[6, 5], &fused),
                ("layers.3.attention.to_q.weight", &[2, 5], &split),
                ("layers.3.attention.to_k.weight", &[2, 5], &split),
                ("layers.3.attention.to_v.weight", &[2, 5], &split),
            ],
        );
        let (whole, part, down) = (numbers(6 * 5, 3), numbers(2 * 5, 4), numbers(5 * 5, 5));
        let read = |lora: &[(&str, &[u64], &[f32])], strength: f32, tensor: &str| -> Vec<f32> {
            let path = folder.join("lora.safetensors");
            write(&path, lora);
            let mut files = [WeightFile::open(&model).unwrap()];
            assert_eq!(merge(&mut files, &[Lora { path, strength }]).unwrap()[0].layers, 1);
            // Borrowed whole, read whole, and read by pieces that start inside a row: the same numbers.
            let bytes = files[0].bytes(tensor).unwrap().to_vec();
            let t = files[0].get(tensor).unwrap().clone();
            let mut read = vec![0u8; bytes.len()];
            let (a, b) = read.split_at_mut(12);
            files[0].read_many(vec![(t.offset, a), (t.offset + 12, b)], &ReadOptions::default()).unwrap();
            assert_eq!(read, bytes);
            floats(&bytes)
        };
        let sum = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
        // Fused on fused, by the makers' name and by kohya's with an alpha of half the rank.
        let delta = product(&whole, &down, 5, 1.0);
        let name = "double_blocks.0.img_attn.qkv.weight";
        for (down_name, up_name) in [
            ("diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight", "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight"),
            ("lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight", "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight"),
        ] {
            assert_eq!(read(&[(down_name, &[5, 5], &down), (up_name, &[6, 5], &whole)], 1.0, name), sum(&fused, &delta));
        }
        let halved: Vec<f32> = delta.iter().map(|v| v * 0.5).collect();
        let kohya = "lora_unet_double_blocks_0_img_attn_qkv";
        let lora: &[(&str, &[u64], &[f32])] = &[
            (&format!("{kohya}.lora_down.weight"), &[5, 5], &down),
            (&format!("{kohya}.lora_up.weight"), &[6, 5], &whole),
            (&format!("{kohya}.alpha"), &[], &[2.5]),
        ];
        assert_eq!(read(lora, 1.0, name), sum(&fused, &halved));
        // The keys alone on the fused layer: its middle third.
        let delta = product(&part, &down, 5, 2.0);
        let mut expected = fused.clone();
        expected[10..20].iter_mut().zip(&delta).for_each(|(e, d)| *e += d);
        let lora: &[(&str, &[u64], &[f32])] = &[
            ("transformer.transformer_blocks.0.attn.to_k.lora_A.weight", &[5, 5], &down),
            ("transformer.transformer_blocks.0.attn.to_k.lora_B.weight", &[2, 5], &part),
        ];
        assert_eq!(read(lora, 2.0, name), expected);
        // The fused layer's on three: each its third.
        let delta = product(&whole, &down, 5, 1.0);
        let lora: &[(&str, &[u64], &[f32])] = &[
            ("diffusion_model.layers.3.attention.qkv.lora_A.weight", &[5, 5], &down),
            ("diffusion_model.layers.3.attention.qkv.lora_B.weight", &[6, 5], &whole),
        ];
        for (i, part) in ["to_q", "to_k", "to_v"].iter().enumerate() {
            assert_eq!(read(lora, 1.0, &format!("layers.3.attention.{part}.weight")), sum(&split, &delta[i * 10..(i + 1) * 10]), "{part}");
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn moss_image_s_layers_are_found_fused_and_apart() {
        // A LoRA has the three; ComfyUI's file one tensor of the queries', keys' and values' rows, the makers' three.
        let fused = aliases("layers.3.proj.qkv", 9216);
        assert_eq!(fused.len(), 3);
        assert_eq!(fused[1], ("layers.3.proj.k".to_string(), 3072..6144, 0));
        assert!(aliases("layers.3.proj.k", 3072).iter().all(|(name, rows, _)| name == "layers.3.proj.k" || *rows == (0..3072)));
    }

    #[test]
    fn loras_add_up_and_a_kronecker_one_is_its_product() {
        let folder = folder("sums");
        let base = numbers(6 * 8, 1);
        let model = folder.join("model.safetensors");
        write(&model, &[("layers.0.o.weight", &[6, 8], &base)]);
        let (a, b, d) = (numbers(2 * 4, 2), numbers(3 * 2, 3), numbers(6 * 8, 4));
        let (one, two) = (folder.join("one.safetensors"), folder.join("two.safetensors"));
        write(
            &one,
            &[
                ("diffusion_model.layers.0.o.lokr_w1", &[2, 4], &a),
                ("diffusion_model.layers.0.o.lokr_w2", &[3, 2], &b),
                ("diffusion_model.layers.0.o.alpha", &[], &[9.0]),
            ],
        );
        write(&two, &[("layers.0.o.diff", &[6, 8], &d), ("layers.9.o.diff", &[6, 8], &d)]);
        let mut files = [WeightFile::open(&model).unwrap()];
        let done = merge(&mut files, &[Lora { path: one, strength: 0.5 }, Lora { path: two, strength: -1.0 }]).unwrap();
        assert_eq!((done[0].layers, done[1].layers, &done[1].unknown[..]), (1, 1, &["layers.9.o".to_string()][..]));
        let mut expected = base.clone();
        for (i, e) in expected.iter_mut().enumerate() {
            let (row, col) = (i / 8, i % 8);
            *e += 0.5 * a[row / 3 * 4 + col / 2] * b[row % 3 * 2 + col % 2] - d[i];
        }
        assert_eq!(floats(files[0].bytes("layers.0.o.weight").unwrap()), expected);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn flux3_s_layers_go_by_diffusers_names() {
        let theirs = |own: &str, rows: usize| aliases(own, rows);
        assert_eq!(theirs("content_mode_blocks.image_cond.3.q_proj", 4), [("mode_blocks.image_cond.3.attn.to_q".into(), 0..4, 0)]);
        assert_eq!(theirs("txt_mode_blocks.0.mlp_in", 4), [("txt_mode_blocks.0.ff.linear_in".into(), 0..4, 0)]);
        assert_eq!(theirs("single_blocks.27.attn_out", 4), [("single_transformer_blocks.27.attn.to_out.0".into(), 0..4, 0)]);
        assert_eq!(theirs("emb_in.image", 4), [("x_embedders.image".into(), 0..4, 0)]);
        assert!(theirs("time_in.in_layer", 4).contains(&("timestep_embedder.linear_1".into(), 0..4, 0)));
        let halves = theirs("final_layer.image.adaLN_modulation.1", 4);
        assert_eq!(halves, [("norm_out.linear".into(), 0..2, 2), ("norm_out.linear".into(), 2..4, 0)]);
    }

    #[test]
    fn a_lora_of_another_model_is_refused() {
        let folder = folder("other");
        let model = folder.join("model.safetensors");
        write(&model, &[("layers.0.o.weight", &[6, 8], &numbers(48, 1))]);
        let path = folder.join("lora.safetensors");
        for (name, shape, said) in [("blocks.0.attn.wo.diff", [6u64, 8], "no layer of this model"), ("layers.0.o.diff", [4, 12], "another model")] {
            write(&path, &[(name, &shape, &numbers(48, 2))]);
            let mut files = [WeightFile::open(&model).unwrap()];
            let error = format!("{:#}", merge(&mut files, &[Lora { path: path.clone(), strength: 1.0 }]).unwrap_err());
            assert!(error.contains(said), "{error}");
        }
        std::fs::remove_dir_all(folder).unwrap();
    }
}
