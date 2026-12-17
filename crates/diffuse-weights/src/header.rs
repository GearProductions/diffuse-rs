//! The header of a safetensors file: 8 bytes of length, then JSON naming every tensor and where its bytes are.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;

use crate::dtype::Dtype;
use crate::file::TensorInfo;

/// The largest header accepted. Real ones are a few megabytes, so a longer one means the file is not safetensors.
const MAX_HEADER: u64 = 100 << 20;

/// The key of the header that holds the file's free-form metadata instead of a tensor.
pub(crate) const METADATA_KEY: &str = "__metadata__";

/// What a header says, checked against the file's size.
pub(crate) struct Header {
    /// Every tensor, in the order of their bytes in the file.
    pub tensors: Vec<TensorInfo>,
    /// The file's `__metadata__`, empty when it has none.
    pub metadata: BTreeMap<String, String>,
    /// The file offset of the first data byte.
    pub data_start: u64,
}

/// Reads and checks the header of a file of `size` bytes, through `read_at` (fill the bytes from a file offset).
/// `path` is only for the error messages.
pub(crate) fn read(read_at: impl Fn(u64, &mut [u8]) -> io::Result<()>, size: u64, path: &Path) -> Result<Header> {
    let name = path.display();
    if size < 8 {
        bail!("{name}: this is not a safetensors file: it is {size} bytes long, and the format starts with 8 bytes of header length");
    }
    let mut prefix = [0u8; 8];
    read_at(0, &mut prefix).with_context(|| format!("{name}: could not read the header length"))?;
    let length = u64::from_le_bytes(prefix);
    if length > size - 8 {
        bail!("{name}: the header claims {length} bytes but only {} follow in the file: it is truncated, or is not a safetensors file", size - 8);
    }
    if length > MAX_HEADER {
        bail!("{name}: the header claims {length} bytes, more than the {} MB accepted: this is not a safetensors file", MAX_HEADER >> 20);
    }
    let mut json = vec![0u8; length as usize];
    read_at(8, &mut json).with_context(|| format!("{name}: could not read the {length} bytes of header"))?;
    parse(&json, 8 + length, size, path)
}

/// Checks the header's JSON against a file of `size` bytes whose data starts at `data_start`.
fn parse(json: &[u8], data_start: u64, size: u64, path: &Path) -> Result<Header> {
    let name = path.display();
    let data_len = size - data_start;
    let root: Value = serde_json::from_slice(json).map_err(|e| anyhow!("{name}: the header is not valid JSON ({e})"))?;
    let Value::Object(root) = root else { bail!("{name}: the header is not a JSON object") };

    let mut tensors = Vec::with_capacity(root.len());
    let mut metadata = BTreeMap::new();
    for (key, value) in root {
        if key == METADATA_KEY {
            metadata = parse_metadata(value, path)?;
            continue;
        }
        let Value::Object(entry) = value else { bail!("{name}: the header's entry for the tensor \"{key}\" is not a JSON object") };
        let dtype = entry.get("dtype").and_then(Value::as_str).ok_or_else(|| anyhow!("{name}: the tensor \"{key}\" has no \"dtype\" string"))?;
        let dtype = Dtype::parse(dtype);
        let shape = entry
            .get("shape")
            .and_then(Value::as_array)
            .and_then(|dims| dims.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>())
            .ok_or_else(|| anyhow!("{name}: the tensor \"{key}\" has no \"shape\" list of whole numbers"))?;
        let (begin, end) = match entry.get("data_offsets").and_then(Value::as_array).map(|offsets| offsets.as_slice()) {
            Some([begin, end]) => begin.as_u64().zip(end.as_u64()),
            _ => None,
        }
        .ok_or_else(|| anyhow!("{name}: the tensor \"{key}\" has no \"data_offsets\" pair of whole numbers"))?;

        if begin > end {
            bail!("{name}: the tensor \"{key}\" ends (byte {end} of the data) before it begins (byte {begin})");
        }
        if end > data_len {
            bail!(
                "{name}: the tensor \"{key}\" ends at byte {end} of the data but the file holds only {data_len} bytes of data: \
                 the file is truncated (an unfinished download or copy?)"
            );
        }
        let len = end - begin;
        let elements = shape
            .iter()
            .try_fold(1u64, |count, &dim| count.checked_mul(dim))
            .ok_or_else(|| anyhow!("{name}: the shape {shape:?} of the tensor \"{key}\" has more elements than a file can hold"))?;
        if let Some(element) = dtype.size()
            && elements.checked_mul(element) != Some(len)
        {
            bail!(
                "{name}: the tensor \"{key}\" holds {len} bytes, but its shape {shape:?} of {dtype} needs {elements} x {element}: the header is corrupt"
            );
        }
        tensors.push(TensorInfo { name: key, dtype, shape, offset: data_start + begin, len });
    }

    // In the order of the file, which is the order a loader wants to read them in; empty tensors first among equals.
    tensors.sort_by(|a, b| (a.offset, a.len, &a.name).cmp(&(b.offset, b.len, &b.name)));
    let mut last: Option<&TensorInfo> = None;
    for tensor in tensors.iter().filter(|tensor| tensor.len > 0) {
        if let Some(last) = last
            && tensor.offset < last.end()
        {
            bail!(
                "{name}: the tensors \"{}\" and \"{}\" overlap (file bytes {}..{} and {}..{}): the header is corrupt",
                last.name,
                tensor.name,
                last.offset,
                last.end(),
                tensor.offset,
                tensor.end()
            );
        }
        // The one that ends last is the one a later tensor can overlap.
        if last.is_none_or(|last| tensor.end() > last.end()) {
            last = Some(tensor);
        }
    }
    Ok(Header { tensors, metadata, data_start })
}

/// The header's `__metadata__`: an object of strings, or null.
fn parse_metadata(value: Value, path: &Path) -> Result<BTreeMap<String, String>> {
    let name = path.display();
    let entries = match value {
        Value::Object(entries) => entries,
        Value::Null => return Ok(BTreeMap::new()),
        _ => bail!("{name}: the header's \"{METADATA_KEY}\" is not a JSON object"),
    };
    let mut metadata = BTreeMap::new();
    for (key, value) in entries {
        let Value::String(value) = value else { bail!("{name}: the metadata entry \"{key}\" is not a string") };
        metadata.insert(key, value);
    }
    Ok(metadata)
}
