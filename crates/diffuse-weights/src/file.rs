//! An open weight file: its tensors known from the header, their bytes mapped or read on demand.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use memmap2::Mmap;

use crate::bulk::ReadOptions;
use crate::direct::{open_unbuffered, read_through};
use crate::dtype::Dtype;
use crate::header;

/// One tensor of a weight file: what it is and where its bytes are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    /// The tensor's name in the file.
    pub name: String,
    /// Its element type.
    pub dtype: Dtype,
    /// Its dimensions, outermost first; empty for a scalar.
    pub shape: Vec<u64>,
    /// Where its bytes start, counted from the start of the file.
    pub offset: u64,
    /// How many bytes it holds.
    pub len: u64,
}

impl TensorInfo {
    /// The number of elements: the product of the dimensions, 1 for a scalar.
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }

    /// The file offset just past the tensor's last byte.
    pub fn end(&self) -> u64 {
        self.offset + self.len
    }
}

/// A safetensors file, opened read-only. Opening reads the header alone; the data is read when asked for.
#[derive(Debug)]
pub struct WeightFile {
    pub(crate) path: PathBuf,
    pub(crate) file: File,
    /// Whether `file`, and every handle the bulk reader opens, reads past the file cache.
    pub(crate) unbuffered: bool,
    /// Handles the bulk reader's threads opened, kept for its next read: opening eight costs milliseconds, which a
    /// load made of many reads would pay every time.
    pub(crate) spare: Mutex<Vec<File>>,
    /// The file's length in bytes when it was opened.
    pub(crate) size: u64,
    data_start: u64,
    /// In the order of the file.
    tensors: Vec<TensorInfo>,
    /// A tensor's place in `tensors`, by name.
    by_name: HashMap<String, usize>,
    metadata: BTreeMap<String, String>,
    /// The whole file, mapped the first time bytes are borrowed.
    map: OnceLock<Mmap>,
    /// What is added to tensors as they are read, by their place in `tensors` (`patch`).
    pub(crate) patched: HashMap<usize, crate::patch::Patched>,
}

impl WeightFile {
    /// Opens a safetensors file and checks its header against the file's size. No tensor data is read.
    pub fn open(path: impl AsRef<Path>) -> Result<WeightFile> {
        Self::open_as(path.as_ref(), false)
    }

    /// Opens a safetensors file to be read past the file cache (Windows `FILE_FLAG_NO_BUFFERING`): the header, then
    /// `read_into` and the bulk reader. On other systems, and on a volume that refuses, this is `open`:
    /// `is_unbuffered` tells.
    ///
    /// It is for a file larger than the free memory, whose pages would push everything else out of the cache, and it
    /// was not the faster way otherwise where it was measured (an NVMe disk, the bulk reader's defaults): a file read
    /// for the first time came as fast through the cache, and a file read before more than twice as fast. Opening a
    /// file this way drops it from the cache.
    ///
    /// A read lands in its destination without a copy where the destination's address and the file offset agree
    /// modulo `DIRECT_ALIGN` (see `direct_padding`), and through an aligned buffer and a copy elsewhere. Reads ran at
    /// little more than half speed while the file was also read through the cache or mapped (`bytes`), by this
    /// program or another, and for some seconds after.
    pub fn open_unbuffered(path: impl AsRef<Path>) -> Result<WeightFile> {
        Self::open_as(path.as_ref(), true)
    }

    fn open_as(path: &Path, unbuffered: bool) -> Result<WeightFile> {
        let name = path.display();
        let (file, unbuffered) = match unbuffered.then(|| open_unbuffered(path)) {
            Some(Ok(file)) => (file, true),
            // Refused, or the file is not there: the ordinary open finds out which, and reports it.
            _ => (File::open(path).with_context(|| format!("{name}: could not open the file"))?, false),
        };
        let size = file.metadata().with_context(|| format!("{name}: could not read the file's size"))?.len();
        let header = header::read(|offset, dest| read_through(&file, unbuffered, offset, dest), size, path)?;
        let by_name = header.tensors.iter().enumerate().map(|(index, tensor)| (tensor.name.clone(), index)).collect();
        Ok(WeightFile {
            path: path.to_path_buf(),
            file,
            unbuffered,
            spare: Mutex::new(Vec::new()),
            size,
            data_start: header.data_start,
            tensors: header.tensors,
            by_name,
            metadata: header.metadata,
            map: OnceLock::new(),
            patched: HashMap::new(),
        })
    }

    /// Whether the file is read past the file cache: `open_unbuffered` was used and the volume took it.
    pub fn is_unbuffered(&self) -> bool {
        self.unbuffered
    }

    /// The path the file was opened with.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The file's length in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The file offset of the first data byte, just past the header.
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    /// The number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the file holds no tensor.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Every tensor, in the order of their bytes in the file: the order that reads the disk front to back.
    pub fn tensors(&self) -> std::slice::Iter<'_, TensorInfo> {
        self.tensors.iter()
    }

    /// The tensor of that name, if the file has one.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&index| &self.tensors[index])
    }

    /// A tensor's place in the file's order.
    pub(crate) fn index(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }

    pub(crate) fn tensor(&self, index: usize) -> &TensorInfo {
        &self.tensors[index]
    }

    /// The file's `__metadata__`: free-form strings its writer left. Empty when the file has none.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// The whole file as a read-only memory map, created on first use: index it with a tensor's `offset` and `len`.
    pub fn mapped(&self) -> Result<&[u8]> {
        if let Some(map) = self.map.get() {
            return Ok(map);
        }
        // SAFETY: a map is undefined behaviour if the file's bytes change under it. The file is opened read-only, this
        // crate never writes to an existing file (the writer makes a new one and renames it), and weight files are
        // treated as immutable while a `WeightFile` is open; Windows also refuses to truncate a file that is mapped.
        let map = unsafe { Mmap::map(&self.file) }.with_context(|| format!("{}: could not map the file into memory", self.path.display()))?;
        // Two threads may both get here: the second map is dropped and both use the first.
        Ok(self.map.get_or_init(|| map))
    }

    /// The bytes of the tensor of that name, borrowed from the memory map: nothing is copied (but a patched tensor's,
    /// made whole the first time).
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let index = self.index(name).ok_or_else(|| anyhow!("{}: there is no tensor named \"{name}\" in the file", self.path.display()))?;
        let tensor = self.tensor(index);
        // The header's check made the range lie inside the file, and a file that is mapped fits the address space.
        match self.patched_bytes(index)? {
            Some(patched) => Ok(patched),
            None => Ok(&self.mapped()?[tensor.offset as usize..tensor.end() as usize]),
        }
    }

    /// Fills `dest` with the file's bytes from `offset` (counted from the start of the file), without the memory map.
    pub fn read_into(&self, offset: u64, dest: &mut [u8]) -> Result<()> {
        self.check_range(offset, dest.len() as u64)?;
        if self.patched() != 0 {
            return self.read_patched(vec![(offset, dest)], &ReadOptions::default()).map(|_| ());
        }
        read_through(&self.file, self.unbuffered, offset, dest)
            .with_context(|| format!("{}: could not read {} bytes at offset {offset}", self.path.display(), dest.len()))
    }

    /// Fails if `len` bytes from `offset` do not all lie inside the file.
    pub(crate) fn check_range(&self, offset: u64, len: u64) -> Result<()> {
        match offset.checked_add(len) {
            Some(end) if end <= self.size => Ok(()),
            _ => bail!("{}: {len} bytes at offset {offset} reach past the end of the file ({} bytes)", self.path.display(), self.size),
        }
    }
}
