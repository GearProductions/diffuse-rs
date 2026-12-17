//! Reads past the file cache (Windows `FILE_FLAG_NO_BUFFERING`), which the system takes only in whole sectors: file
//! offsets, lengths and memory addresses all multiples of the sector size.

use std::fs::File;
use std::io;
use std::path::Path;

use crate::pread::{end_of_file, read_at, read_exact_at};

/// The alignment unbuffered reads work in: file offsets, lengths and memory addresses are multiples of it. It is a
/// multiple of the sector size of the disks in use (512 or 4096 bytes).
pub const DIRECT_ALIGN: usize = 4096;

/// The largest aligned buffer an unbuffered read goes through when it cannot land in its destination.
pub(crate) const BOUNCE: usize = 8 << 20;

/// The most bytes one unbuffered read asks for: a read call's length is 32 bits on Windows.
const DIRECT_MAX: usize = 1 << 30;

/// How many bytes to leave unused at the front of `dest` so that the bytes of file offset `offset`, read just after
/// them from a file opened with `WeightFile::open_unbuffered`, land there without a copy: the address and the offset
/// then agree modulo `DIRECT_ALIGN`.
pub fn direct_padding(dest: &[u8], offset: u64) -> usize {
    let wanted = (offset % DIRECT_ALIGN as u64) as usize;
    let actual = dest.as_ptr().addr() % DIRECT_ALIGN;
    (wanted + DIRECT_ALIGN - actual) % DIRECT_ALIGN
}

/// Opens `path` for reads past the file cache. Fails where the system or the volume has no such thing.
#[cfg(windows)]
pub(crate) fn open_unbuffered(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    // The flag that goes with it for a file read front to back, FILE_FLAG_SEQUENTIAL_SCAN, tunes the cache's read
    // ahead: it means nothing on a handle that has no cache.
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    let file = File::options().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path)?;
    // A volume whose sectors are larger than `DIRECT_ALIGN` opens but refuses the reads: find out now.
    if file.metadata()?.len() > 0 {
        let mut bounce = AlignedBuf::new(DIRECT_ALIGN);
        read_unbuffered(&file, bounce.bytes(), 0, &mut [0u8; 1])?;
    }
    Ok(file)
}

/// Opens `path` for reads past the file cache. Fails where the system or the volume has no such thing.
#[cfg(not(windows))]
pub(crate) fn open_unbuffered(_path: &Path) -> io::Result<File> {
    // O_DIRECT is a constant of the C library, which this crate does not depend on.
    Err(io::Error::new(io::ErrorKind::Unsupported, "unbuffered reads are implemented on Windows only"))
}

/// Fills `dest` from `offset` through a handle that reads past the file cache (`unbuffered`) or through it.
pub(crate) fn read_through(file: &File, unbuffered: bool, offset: u64, dest: &mut [u8]) -> io::Result<()> {
    if !unbuffered {
        return read_exact_at(file, offset, dest);
    }
    // A buffer for the sectors around the bytes asked for, as far as they may need one.
    let sectors = ((offset % DIRECT_ALIGN as u64) as usize + dest.len()).next_multiple_of(DIRECT_ALIGN);
    let mut bounce = AlignedBuf::new(sectors.clamp(DIRECT_ALIGN, BOUNCE));
    read_unbuffered(file, bounce.bytes(), offset, dest).map(drop)
}

/// Memory whose address is a multiple of `DIRECT_ALIGN`, as unbuffered reads require: cut out of a larger allocation,
/// which takes no `unsafe`.
pub(crate) struct AlignedBuf {
    whole: Vec<u8>,
    /// Where the aligned bytes start in `whole`.
    start: usize,
}

impl AlignedBuf {
    /// An aligned buffer of `len` bytes, a multiple of `DIRECT_ALIGN`. Its pages cost nothing until they are used.
    pub(crate) fn new(len: usize) -> AlignedBuf {
        debug_assert!(len > 0 && len.is_multiple_of(DIRECT_ALIGN));
        let whole = vec![0u8; len + DIRECT_ALIGN];
        let start = (DIRECT_ALIGN - whole.as_ptr().addr() % DIRECT_ALIGN) % DIRECT_ALIGN;
        AlignedBuf { whole, start }
    }

    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let end = self.whole.len() - DIRECT_ALIGN + self.start;
        &mut self.whole[self.start..end]
    }
}

/// Fills `dest` from file offset `position` through a handle opened without buffering. Sectors that lie whole inside
/// `dest` at an aligned address are read straight into it; the rest goes through `bounce` (aligned, whole sectors) and
/// is copied. Returns the bytes read straight into `dest`.
pub(crate) fn read_unbuffered(file: &File, bounce: &mut [u8], mut position: u64, mut dest: &mut [u8]) -> io::Result<u64> {
    let mut direct = 0;
    while !dest.is_empty() {
        // How far `position` is into its sector, and whether `dest` is as far into a sector of memory.
        let lead = (position % DIRECT_ALIGN as u64) as usize;
        let agree = dest.as_ptr().addr() % DIRECT_ALIGN == lead;
        let done = if lead == 0 && agree && dest.len() >= DIRECT_ALIGN {
            let whole = (dest.len() - dest.len() % DIRECT_ALIGN).min(DIRECT_MAX);
            let read = read_some(file, &mut dest[..whole], position)?;
            direct += read as u64;
            read
        } else {
            // One sector if the destination can take the sectors after it directly, else as much as the buffer holds.
            let wanted = lead + dest.len();
            let sectors = if agree && wanted >= 2 * DIRECT_ALIGN { DIRECT_ALIGN } else { wanted.min(bounce.len()).next_multiple_of(DIRECT_ALIGN) };
            let read = read_some(file, &mut bounce[..sectors], position - lead as u64)?;
            if read <= lead {
                return Err(end_of_file());
            }
            let take = (read - lead).min(dest.len());
            dest[..take].copy_from_slice(&bounce[lead..lead + take]);
            take
        };
        position += done as u64;
        dest = &mut std::mem::take(&mut dest)[done..];
    }
    Ok(direct)
}

/// One read at `offset` that returns at least a byte: the end of the file is an error here.
fn read_some(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    loop {
        match read_at(file, buf, offset) {
            Ok(0) => return Err(end_of_file()),
            Ok(read) => return Ok(read),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}
