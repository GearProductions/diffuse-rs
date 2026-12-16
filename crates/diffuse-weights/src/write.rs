//! A safetensors file written from tensors in memory.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

use crate::dtype::Dtype;
use crate::header::METADATA_KEY;

/// One tensor to write: its entry in the header and its bytes.
#[derive(Clone, Debug)]
pub struct TensorData<'a> {
    /// The tensor's name in the file.
    pub name: &'a str,
    /// Its element type.
    pub dtype: Dtype,
    /// Its dimensions, outermost first; empty for a scalar.
    pub shape: &'a [u64],
    /// Its elements as the file stores them: little-endian, row-major.
    pub data: &'a [u8],
}

/// Writes a safetensors file holding `tensors`, their bytes in the order given, and `metadata` if it is not empty.
/// The file is written under a temporary name beside `path` and renamed once complete, so a file already at `path`
/// is replaced whole or not at all.
pub fn write_safetensors(path: impl AsRef<Path>, tensors: &[TensorData<'_>], metadata: &BTreeMap<String, String>) -> Result<()> {
    let path = path.as_ref();
    let name = path.display();

    let mut header = Map::new();
    if !metadata.is_empty() {
        header.insert(METADATA_KEY.to_owned(), json!(metadata));
    }
    let mut begin = 0u64;
    for tensor in tensors {
        let TensorData { name: tensor_name, dtype, shape, data } = tensor;
        if *tensor_name == METADATA_KEY {
            bail!("{name}: a tensor cannot be named \"{METADATA_KEY}\": the format keeps that name for the metadata");
        }
        let elements = shape.iter().try_fold(1u64, |count, &dim| count.checked_mul(dim));
        if let Some(element) = dtype.size()
            && elements.and_then(|elements| elements.checked_mul(element)) != Some(data.len() as u64)
        {
            bail!(
                "{name}: the tensor \"{tensor_name}\" was given {} bytes, but its shape {shape:?} of {dtype} needs {element} per element",
                data.len()
            );
        }
        let end = begin + data.len() as u64;
        let entry = json!({ "dtype": dtype.name(), "shape": shape, "data_offsets": [begin, end] });
        if header.insert((*tensor_name).to_owned(), entry).is_some() {
            bail!("{name}: two tensors to write are named \"{tensor_name}\"");
        }
        begin = end;
    }
    let mut json = serde_json::to_vec(&Value::Object(header)).with_context(|| format!("{name}: could not write the header as JSON"))?;
    // Spaces after the JSON, as the reference writer adds, so that the data starts on a multiple of 8 bytes.
    json.resize(json.len().next_multiple_of(8), b' ');

    let temporary = temporary_beside(path);
    let written = (|| -> Result<()> {
        let file = File::options()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .with_context(|| format!("{}: could not create the file", temporary.display()))?;
        let mut out = BufWriter::with_capacity(1 << 20, file);
        let failed = || format!("{}: could not write the file", temporary.display());
        out.write_all(&(json.len() as u64).to_le_bytes()).with_context(failed)?;
        out.write_all(&json).with_context(failed)?;
        for tensor in tensors {
            out.write_all(tensor.data).with_context(failed)?;
        }
        // On the disk before it takes the destination's name: a power cut must not leave a half-written file there.
        let file = out.into_inner().map_err(|e| e.into_error()).with_context(failed)?;
        file.sync_all().with_context(failed)?;
        drop(file);
        fs::rename(&temporary, path).with_context(|| format!("{name}: could not move the finished file into place from {}", temporary.display()))
    })();
    if written.is_err() {
        // Best effort: the error worth reporting is the one that stopped the write.
        let _ = fs::remove_file(&temporary);
    }
    written
}

/// A name in the destination's folder that no other write is using: the same volume, so the rename is atomic.
fn temporary_beside(path: &Path) -> PathBuf {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}-{}.tmp", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed)));
    path.with_file_name(name)
}
