//! Weight files as diffuse-rs reads them.
//!
//! A safetensors file is 8 bytes of header length, a JSON header naming every tensor (type, shape, byte range) and
//! then the tensors' bytes. `WeightFile::open` reads and checks the header alone, so a 45 GB file opens at once. The
//! bytes then come two ways: borrowed from a memory map (`bytes`, no copy), or read into memory the caller owns
//! (`read_into`, and `read_ranges` with several threads for a load at the disk's speed into a GPU staging buffer).
//! `WeightFile::open_unbuffered` reads past the file cache, for files larger than the memory.

mod bulk;
mod direct;
mod dtype;
mod file;
mod header;
mod patch;
mod pread;
mod write;

pub use bulk::{ReadOptions, ReadReport};
pub use direct::{DIRECT_ALIGN, direct_padding};
pub use dtype::Dtype;
pub use file::{TensorInfo, WeightFile};
pub use patch::{AddRows, to_floats};
pub use write::{TensorData, write_safetensors};
