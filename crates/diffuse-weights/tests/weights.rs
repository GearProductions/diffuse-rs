//! Synthetic safetensors files written to the temporary folder, opened and read back. Disk and processor only.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use diffuse_weights::{DIRECT_ALIGN, Dtype, ReadOptions, ReadReport, TensorData, WeightFile, direct_padding, write_safetensors};

/// A folder of the temporary folder for one test, removed when the test ends. Declare it before the files opened
/// in it, so that they are closed first.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("diffuse-weights-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A small repeatable random number generator (splitmix64): the tests need arbitrary bytes, not good ones.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(len + 8);
        while bytes.len() < len {
            bytes.extend_from_slice(&self.next().to_le_bytes());
        }
        bytes.truncate(len);
        bytes
    }
}

/// Writes a file from a header given as text and raw data: the way to make files the writer refuses to.
fn write_raw(path: &Path, header: &str, data: &[u8]) {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    fs::write(path, bytes).unwrap();
}

/// The error of opening `path`, as the user reads it.
fn open_error(path: &Path) -> String {
    format!("{:#}", WeightFile::open(path).expect_err("the file should be refused"))
}

fn no_metadata() -> BTreeMap<String, String> {
    BTreeMap::new()
}

#[test]
fn round_trip_of_names_dtypes_shapes_and_bytes() {
    let scratch = Scratch::new("round-trip");
    let path = scratch.file("model.safetensors");
    let mut random = Random(1);
    // One tensor of each type, 2 x 3 elements, named after its type.
    let dtypes = [
        Dtype::F64,
        Dtype::F32,
        Dtype::F16,
        Dtype::BF16,
        Dtype::F8E4M3,
        Dtype::F8E5M2,
        Dtype::I64,
        Dtype::I32,
        Dtype::I16,
        Dtype::I8,
        Dtype::U64,
        Dtype::U32,
        Dtype::U16,
        Dtype::U8,
        Dtype::Bool,
    ];
    let names: Vec<String> = dtypes.iter().map(|dtype| format!("blocks.0.{}", dtype.name().to_lowercase())).collect();
    let data: Vec<Vec<u8>> = dtypes.iter().map(|dtype| random.bytes(6 * dtype.size().unwrap() as usize)).collect();
    let tensors: Vec<TensorData> =
        (0..dtypes.len()).map(|i| TensorData { name: &names[i], dtype: dtypes[i].clone(), shape: &[2, 3], data: &data[i] }).collect();
    write_safetensors(&path, &tensors, &no_metadata()).unwrap();

    let file = WeightFile::open(&path).unwrap();
    assert_eq!(file.len(), dtypes.len());
    assert!(!file.is_empty());
    assert_eq!(file.path(), path);
    assert_eq!(file.size(), fs::metadata(&path).unwrap().len());
    assert_eq!(file.data_start() % 8, 0, "the writer pads the header so the data starts on 8 bytes");
    assert!(file.metadata().is_empty());
    // The file's order is the order written.
    assert_eq!(file.tensors().map(|tensor| tensor.name.as_str()).collect::<Vec<_>>(), names.iter().map(String::as_str).collect::<Vec<_>>());

    let mut expected_offset = file.data_start();
    for i in 0..dtypes.len() {
        let tensor = file.get(&names[i]).unwrap();
        assert_eq!(tensor.name, names[i]);
        assert_eq!(tensor.dtype, dtypes[i]);
        assert_eq!(tensor.shape, [2, 3]);
        assert_eq!(tensor.elements(), 6);
        assert_eq!(tensor.offset, expected_offset);
        assert_eq!(tensor.len, data[i].len() as u64);
        assert_eq!(tensor.end(), tensor.offset + tensor.len);
        expected_offset = tensor.end();

        assert_eq!(file.bytes(&names[i]).unwrap(), data[i]);
        let mut read = vec![0u8; data[i].len()];
        file.read_into(tensor.offset, &mut read).unwrap();
        assert_eq!(read, data[i]);
    }
    assert_eq!(expected_offset, file.size());
    assert!(file.get("blocks.1.f32").is_none());
    let missing = format!("{:#}", file.bytes("blocks.1.f32").unwrap_err());
    assert!(missing.contains("model.safetensors") && missing.contains("blocks.1.f32"), "{missing}");
    let past = format!("{:#}", file.read_into(file.size() - 2, &mut [0u8; 3]).unwrap_err());
    assert!(past.contains("past the end"), "{past}");
}

#[test]
fn dtype_names_round_trip() {
    for name in ["F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "I64", "I32", "I16", "I8", "U64", "U32", "U16", "U8", "BOOL"] {
        let dtype = Dtype::parse(name);
        assert!(!matches!(dtype, Dtype::Other(_)), "{name}");
        assert_eq!(dtype.name(), name);
        assert_eq!(dtype.to_string(), name);
        assert!(dtype.size().is_some());
    }
    assert_eq!(Dtype::parse("f32"), Dtype::Other("f32".to_owned()));
    assert_eq!(Dtype::BF16.size(), Some(2));
    assert_eq!(Dtype::F8E4M3.size(), Some(1));
}

#[test]
fn metadata_round_trip() {
    let scratch = Scratch::new("metadata");
    let path = scratch.file("model.safetensors");
    let metadata: BTreeMap<String, String> = [("format", "pt"), ("modelspec.title", "A \"quoted\" title\nover two lines"), ("empty", "")]
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .into();
    write_safetensors(&path, &[TensorData { name: "w", dtype: Dtype::U8, shape: &[3], data: &[1, 2, 3] }], &metadata).unwrap();
    let file = WeightFile::open(&path).unwrap();
    assert_eq!(file.metadata(), &metadata);
    assert_eq!(file.len(), 1, "the metadata is not a tensor");
    assert_eq!(file.bytes("w").unwrap(), [1, 2, 3]);

    // A file with no tensor at all, and one whose metadata is null, are valid too.
    let empty = scratch.file("empty.safetensors");
    write_safetensors(&empty, &[], &no_metadata()).unwrap();
    let file = WeightFile::open(&empty).unwrap();
    assert!(file.is_empty() && file.metadata().is_empty());
    let null = scratch.file("null.safetensors");
    write_raw(&null, r#"{"__metadata__":null}"#, &[]);
    assert!(WeightFile::open(&null).unwrap().metadata().is_empty());

    let wrong = scratch.file("wrong.safetensors");
    write_raw(&wrong, r#"{"__metadata__":{"steps":1000}}"#, &[]);
    let error = open_error(&wrong);
    assert!(error.contains("wrong.safetensors") && error.contains("\"steps\""), "{error}");
}

#[test]
fn scalar_and_zero_dimension() {
    let scratch = Scratch::new("scalar");
    let path = scratch.file("model.safetensors");
    let scalar = 1.5f32.to_le_bytes();
    let tensors = [
        TensorData { name: "before", dtype: Dtype::U8, shape: &[2], data: &[7, 8] },
        TensorData { name: "scalar", dtype: Dtype::F32, shape: &[], data: &scalar },
        TensorData { name: "nothing", dtype: Dtype::F32, shape: &[4, 0, 2], data: &[] },
        TensorData { name: "after", dtype: Dtype::U8, shape: &[1], data: &[9] },
    ];
    write_safetensors(&path, &tensors, &no_metadata()).unwrap();
    let file = WeightFile::open(&path).unwrap();

    let info = file.get("scalar").unwrap();
    assert!(info.shape.is_empty());
    assert_eq!((info.elements(), info.len), (1, 4));
    assert_eq!(file.bytes("scalar").unwrap(), scalar);

    let info = file.get("nothing").unwrap();
    assert_eq!(info.shape, [4, 0, 2]);
    assert_eq!((info.elements(), info.len), (0, 0));
    assert_eq!(info.offset, file.get("after").unwrap().offset, "an empty tensor sits where the next one starts");
    assert!(file.bytes("nothing").unwrap().is_empty());
    file.read_into(info.offset, &mut []).unwrap();
    assert_eq!(file.bytes("after").unwrap(), [9]);
}

#[test]
fn rejects_truncated_file() {
    let scratch = Scratch::new("truncated");
    let path = scratch.file("model.safetensors");
    let data = Random(2).bytes(4000);
    let tensors = [
        TensorData { name: "first", dtype: Dtype::U8, shape: &[1000], data: &data[..1000] },
        TensorData { name: "last", dtype: Dtype::U8, shape: &[3000], data: &data[1000..] },
    ];
    write_safetensors(&path, &tensors, &no_metadata()).unwrap();
    let whole = fs::read(&path).unwrap();

    // Cut in the data: the tensor that lost bytes is named.
    let cut = scratch.file("cut.safetensors");
    fs::write(&cut, &whole[..whole.len() - 1]).unwrap();
    let error = open_error(&cut);
    assert!(error.contains("cut.safetensors") && error.contains("\"last\"") && error.contains("truncated"), "{error}");

    // Cut in the header.
    fs::write(&cut, &whole[..40]).unwrap();
    let error = open_error(&cut);
    assert!(error.contains("cut.safetensors") && error.contains("truncated"), "{error}");

    // Cut in the header's length, and an empty file.
    for len in [5, 0] {
        fs::write(&cut, &whole[..len]).unwrap();
        let error = open_error(&cut);
        assert!(error.contains("cut.safetensors") && error.contains("not a safetensors file"), "{error}");
    }

    let error = open_error(&scratch.file("absent.safetensors"));
    assert!(error.contains("absent.safetensors") && error.contains("could not open"), "{error}");
}

#[test]
fn rejects_header_length_past_the_end() {
    let scratch = Scratch::new("header-length");
    let path = scratch.file("model.safetensors");
    let header = r#"{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;

    // One byte more than the file holds after the length.
    let mut bytes = (header.len() as u64 + 3).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[1, 2]);
    fs::write(&path, &bytes).unwrap();
    let error = open_error(&path);
    assert!(error.contains("model.safetensors") && error.contains("header claims"), "{error}");

    // A length no header has: the first 8 bytes of a file that is something else.
    bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    fs::write(&path, &bytes).unwrap();
    let error = open_error(&path);
    assert!(error.contains("header claims") && error.contains("not a safetensors file"), "{error}");

    // A header longer than any real one, in a file long enough to hold it (its bytes are never written or read).
    let huge = scratch.file("huge.safetensors");
    let mut file = fs::File::create(&huge).unwrap();
    file.write_all(&((100u64 << 20) + 1).to_le_bytes()).unwrap();
    file.set_len(8 + (100 << 20) + 64).unwrap();
    drop(file);
    let error = open_error(&huge);
    assert!(error.contains("huge.safetensors") && error.contains("100 MB"), "{error}");

    // A header that is there but is not JSON, or not an object.
    write_raw(&path, "{\"w\":", &[]);
    assert!(open_error(&path).contains("not valid JSON"));
    write_raw(&path, "[1, 2]", &[]);
    assert!(open_error(&path).contains("not a JSON object"));
}

#[test]
fn header_padded_with_spaces() {
    let scratch = Scratch::new("padded");
    let path = scratch.file("model.safetensors");
    write_raw(&path, "  {\"w\":{\"dtype\":\"I16\",\"shape\":[1,2],\"data_offsets\":[1,5]}}        ", &[0, 1, 2, 3, 4, 5]);
    let file = WeightFile::open(&path).unwrap();
    // The byte before the tensor and the one after belong to no tensor: holes are accepted.
    assert_eq!(file.bytes("w").unwrap(), [1, 2, 3, 4]);
    assert_eq!(file.get("w").unwrap().offset, file.data_start() + 1);
}

#[test]
fn rejects_overlapping_ranges() {
    let scratch = Scratch::new("overlap");
    let path = scratch.file("model.safetensors");
    let entry = |begin: u64, end: u64| format!(r#"{{"dtype":"U8","shape":[{}],"data_offsets":[{begin},{end}]}}"#, end - begin);

    write_raw(&path, &format!(r#"{{"a":{},"b":{}}}"#, entry(0, 6), entry(5, 10)), &[0; 10]);
    let error = open_error(&path);
    assert!(error.contains("model.safetensors") && error.contains("\"a\"") && error.contains("\"b\"") && error.contains("overlap"), "{error}");

    // One inside another, with a third between them in the order of offsets.
    write_raw(&path, &format!(r#"{{"outer":{},"small":{},"inner":{}}}"#, entry(0, 10), entry(2, 3), entry(4, 6)), &[0; 10]);
    let error = open_error(&path);
    assert!(error.contains("\"outer\"") && error.contains("overlap"), "{error}");

    // The same bytes under two names.
    write_raw(&path, &format!(r#"{{"a":{},"b":{}}}"#, entry(0, 4), entry(0, 4)), &[0; 4]);
    assert!(open_error(&path).contains("overlap"));

    // Touching ranges and empty tensors inside another's range overlap nothing.
    write_raw(&path, &format!(r#"{{"a":{},"b":{},"empty":{}}}"#, entry(0, 5), entry(5, 10), entry(3, 3)), &[0; 10]);
    assert_eq!(WeightFile::open(&path).unwrap().len(), 3);
}

#[test]
fn rejects_wrong_byte_count_for_the_shape() {
    let scratch = Scratch::new("byte-count");
    let path = scratch.file("model.safetensors");
    write_raw(&path, r#"{"proj.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,20]}}"#, &[0; 24]);
    let error = open_error(&path);
    assert!(
        error.contains("model.safetensors") && error.contains("\"proj.weight\"") && error.contains("20 bytes") && error.contains("[2, 3]"),
        "{error}"
    );

    // A shape whose product does not fit 64 bits, and a range that ends before it begins.
    write_raw(&path, r#"{"w":{"dtype":"U8","shape":[4294967296,4294967296,2],"data_offsets":[0,0]}}"#, &[]);
    assert!(open_error(&path).contains("\"w\""));
    write_raw(&path, r#"{"w":{"dtype":"U8","shape":[0],"data_offsets":[3,2]}}"#, &[0; 4]);
    assert!(open_error(&path).contains("before it begins"));

    // Entries that lack a field, or have it in the wrong type, name the tensor and the field.
    for (header, field) in [
        (r#"{"w":{"shape":[1],"data_offsets":[0,1]}}"#, "dtype"),
        (r#"{"w":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#, "shape"),
        (r#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1,2]}}"#, "data_offsets"),
        (r#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1.5]}}"#, "data_offsets"),
    ] {
        write_raw(&path, header, &[0; 4]);
        let error = open_error(&path);
        assert!(error.contains("\"w\"") && error.contains(field), "{error}");
    }
    write_raw(&path, r#"{"w":7}"#, &[]);
    assert!(open_error(&path).contains("\"w\""));
}

#[test]
fn unknown_dtype_is_kept() {
    let scratch = Scratch::new("unknown-dtype");
    let path = scratch.file("model.safetensors");
    // 2 x 3 elements of a type of 12 bytes: a size this crate cannot know and does not check.
    let data = Random(3).bytes(72);
    let tensors = [
        TensorData { name: "known", dtype: Dtype::I16, shape: &[2], data: &[1, 0, 2, 0] },
        TensorData { name: "strange", dtype: Dtype::Other("C96".to_owned()), shape: &[2, 3], data: &data },
    ];
    write_safetensors(&path, &tensors, &no_metadata()).unwrap();
    let file = WeightFile::open(&path).unwrap();
    let info = file.get("strange").unwrap();
    assert_eq!(info.dtype, Dtype::Other("C96".to_owned()));
    assert_eq!(info.dtype.name(), "C96");
    assert_eq!(info.dtype.size(), None);
    assert_eq!((info.elements(), info.len), (6, 72));
    assert_eq!(file.bytes("strange").unwrap(), data);
    assert_eq!(file.get("known").unwrap().dtype, Dtype::I16);
}

#[test]
fn writer_replaces_whole_and_refuses_bad_tensors() {
    let scratch = Scratch::new("writer");
    let path = scratch.file("model.safetensors");
    let tensor = |name, data| TensorData { name, dtype: Dtype::U8, shape: &[2], data };
    write_safetensors(&path, &[tensor("old", &[1, 2])], &no_metadata()).unwrap();
    write_safetensors(&path, &[tensor("new", &[3, 4])], &no_metadata()).unwrap();
    let file = WeightFile::open(&path).unwrap();
    assert!(file.get("old").is_none());
    assert_eq!(file.bytes("new").unwrap(), [3, 4]);
    drop(file);

    // A refused write leaves the file that was there, and no temporary file beside it.
    let wrong_length = [TensorData { name: "w", dtype: Dtype::F32, shape: &[2], data: &[0; 7] }];
    let error = format!("{:#}", write_safetensors(&path, &wrong_length, &no_metadata()).unwrap_err());
    assert!(error.contains("\"w\"") && error.contains("7 bytes"), "{error}");
    let error = format!("{:#}", write_safetensors(&path, &[tensor("twice", &[1, 2]), tensor("twice", &[3, 4])], &no_metadata()).unwrap_err());
    assert!(error.contains("\"twice\""), "{error}");
    assert!(write_safetensors(&path, &[tensor("__metadata__", &[1, 2])], &no_metadata()).is_err());
    assert_eq!(WeightFile::open(&path).unwrap().bytes("new").unwrap(), [3, 4]);
    let left: Vec<_> = fs::read_dir(&scratch.0).unwrap().map(|entry| entry.unwrap().file_name()).collect();
    assert_eq!(left, ["model.safetensors"]);

    // A folder that does not exist: the error says where, and nothing is created.
    let nowhere = scratch.file("absent").join("model.safetensors");
    assert!(write_safetensors(&nowhere, &[tensor("w", &[1, 2])], &no_metadata()).is_err());
    assert!(!nowhere.parent().unwrap().exists());
}

/// A file of about 28 MB: tensors of awkward sizes, an empty one among them, so nothing lines up with anything.
fn write_large(path: &Path) {
    let mut random = Random(4);
    let sizes = [5 * 1024 * 1024 + 3, 1, 9 * 1024 * 1024, 0, 7 * 1024 * 1024 + 4097, 123_457, 6 * 1024 * 1024 + 511, 2];
    let names: Vec<String> = (0..sizes.len()).map(|i| format!("layers.{i}.weight")).collect();
    let data: Vec<Vec<u8>> = sizes.iter().map(|&size| random.bytes(size)).collect();
    let shapes: Vec<[u64; 1]> = sizes.iter().map(|&size| [size as u64]).collect();
    let tensors: Vec<TensorData> =
        (0..sizes.len()).map(|i| TensorData { name: &names[i], dtype: Dtype::U8, shape: &shapes[i], data: &data[i] }).collect();
    let metadata = [("note".to_owned(), "odd header length".to_owned())].into();
    write_safetensors(path, &tensors, &metadata).unwrap();
}

/// Ranges all over the file, header included: short and long, none aligned on purpose, some empty, one that ends
/// with the file and one that is the whole file.
fn random_ranges(random: &mut Random, size: u64) -> Vec<(u64, u64)> {
    let mut ranges = Vec::new();
    for i in 0..160 {
        let len = match i % 8 {
            0 => 0,
            1 => 1 + random.below(3 << 20),
            2 => 1 + random.below(100),
            _ => 1 + random.below(300_000),
        };
        let offset = random.below(size - len + 1);
        ranges.push((offset, len));
    }
    ranges.push((size - 12_345, 12_345));
    ranges.push((size, 0));
    ranges.push((0, size));
    // Neighbours in the file, which the reader joins into one read, and the same bytes twice.
    ranges.push((1000, 5000));
    ranges.push((6000, 1 << 20));
    ranges.push((1000, 5000));
    ranges
}

/// Reads `ranges` with the bulk reader, the data starting `padding` bytes into the destination, and checks every byte
/// against `map`, the file as a memory map holds it. Returns what the reader says it did.
fn check_ranges(file: &WeightFile, map: &[u8], ranges: &[(u64, u64)], options: &ReadOptions, padding: usize) -> ReadReport {
    let total: u64 = ranges.iter().map(|range| range.1).sum();
    let mut dest = vec![0xA5u8; padding + total as usize];
    let report = file.read_ranges(ranges, &mut dest[padding..], options).unwrap();
    assert_eq!(report.total(), total, "the report counts every byte once with {options:?}");
    let mut at = padding;
    for (index, &(offset, len)) in ranges.iter().enumerate() {
        let expected = &map[offset as usize..(offset + len) as usize];
        assert!(dest[at..at + len as usize] == *expected, "range {index} ({len} bytes at {offset}) differs from the map with {options:?}");
        at += len as usize;
    }
    assert!(dest[..padding].iter().all(|&byte| byte == 0xA5), "the bytes before the destination were written with {options:?}");
    report
}

#[test]
fn bulk_reader_matches_the_memory_map() {
    let scratch = Scratch::new("bulk");
    let path = scratch.file("large.safetensors");
    write_large(&path);
    let file = WeightFile::open(&path).unwrap();
    assert!(file.size() > 27 << 20 && !file.is_unbuffered());
    let map = file.mapped().unwrap();
    let mut random = Random(5);
    let ranges = random_ranges(&mut random, file.size());

    let default = ReadOptions::default();
    assert_eq!((default.threads, default.chunk), (8, 8 << 20));
    for (threads, chunk) in [(8, 8 << 20), (1, 16 << 20), (3, 100_000), (16, 4096), (0, 0)] {
        let report = check_ranges(&file, map, &ranges, &ReadOptions { threads, chunk }, 0);
        assert_eq!((report.direct, report.copied), (0, 0), "a file opened the ordinary way is read through the file cache");
    }

    // Every tensor in the file's order, as a loader reads them.
    let tensors: Vec<(u64, u64)> = file.tensors().map(|tensor| (tensor.offset, tensor.len)).collect();
    check_ranges(&file, map, &tensors, &default, 0);
    let mut dest = vec![0u8; tensors.iter().map(|range| range.1 as usize).sum()];
    file.read_ranges(&tensors, &mut dest, &default).unwrap();
    let mut at = 0;
    for tensor in file.tensors() {
        assert!(dest[at..at + tensor.len as usize] == *file.bytes(&tensor.name).unwrap(), "{}", tensor.name);
        at += tensor.len as usize;
    }

    // Nothing to read.
    assert_eq!(file.read_ranges(&[], &mut [], &default).unwrap(), ReadReport::default());
    assert_eq!(file.read_ranges(&[(7, 0), (file.size(), 0)], &mut [], &default).unwrap(), ReadReport::default());
}

#[test]
fn bulk_reader_unbuffered_matches_the_memory_map() {
    let scratch = Scratch::new("bulk-unbuffered");
    let path = scratch.file("large.safetensors");
    write_large(&path);
    // The bytes to expect come from a copy of the file, so that the file under test is never read through the cache.
    let copy = scratch.file("copy.safetensors");
    fs::copy(&path, &copy).unwrap();
    let reference = WeightFile::open(&copy).unwrap();
    let map = reference.mapped().unwrap();

    let file = WeightFile::open_unbuffered(&path).unwrap();
    // Elsewhere, or on a volume that refuses, the file is read through the cache and this test repeats the one above.
    assert_eq!(file.is_unbuffered(), cfg!(windows), "the temporary folder's volume refused unbuffered reads");
    assert_eq!(file.tensors().collect::<Vec<_>>(), reference.tensors().collect::<Vec<_>>());
    assert_eq!(file.metadata(), reference.metadata());

    let mut random = Random(6);
    let ranges = random_ranges(&mut random, file.size());
    for (threads, chunk) in [(8, 8 << 20), (1, 16 << 20), (5, 100_000), (4, 4096), (2, 64 << 20)] {
        let report = check_ranges(&file, map, &ranges, &ReadOptions { threads, chunk }, 0);
        assert_eq!(report.cached == 0, file.is_unbuffered());
    }

    // The same through `read_into`: short and long, from inside a sector and across the end of one.
    for &(offset, len) in ranges.iter().filter(|range| range.1 < 2 << 20) {
        let mut dest = vec![0u8; len as usize];
        file.read_into(offset, &mut dest).unwrap();
        assert!(dest == map[offset as usize..(offset + len) as usize], "{len} bytes at {offset} differ from the map");
    }

    // One long range placed so that it is read straight into the destination, and the same range placed one byte off,
    // which goes through the aligned buffer: from a sector's start, from inside a sector, and to the end of the file.
    let options = ReadOptions { threads: 4, chunk: 1 << 20 };
    let size = file.size();
    for (offset, len) in
        [(8192, 10 << 20), (8192 + 100, (10 << 20) + 1), (4095, 4097 + 4096), (size - (3 << 20) - 1, (3 << 20) + 1), (4096, 4096), (0, size)]
    {
        let aligned = check_direct(&file, map, offset, len, &options, 0);
        let one_off = check_direct(&file, map, offset, len, &options, 1);
        if file.is_unbuffered() {
            // All but the partial sectors at the two ends go straight in, when the destination is placed for it.
            assert!(aligned.cached == 0 && aligned.copied < 2 * DIRECT_ALIGN as u64, "{len} bytes at {offset}: {aligned:?}");
            assert_eq!(one_off, ReadReport { direct: 0, copied: len, cached: 0 }, "{len} bytes at {offset}");
        }
    }

    // A map of a file opened this way holds the same bytes.
    assert!(file.mapped().unwrap() == map);
    let last = file.tensors().last().unwrap();
    assert_eq!(file.bytes(&last.name).unwrap(), reference.bytes(&last.name).unwrap());
}

#[test]
fn unbuffered_open_checks_the_header_the_same() {
    let scratch = Scratch::new("unbuffered-open");
    let path = scratch.file("model.safetensors");
    // A header of several sectors, so that it is read across them, and data that ends inside one.
    let names: Vec<String> = (0..400).map(|i| format!("transformer.blocks.{i}.attention.to_out.weight")).collect();
    let data = Random(8).bytes(400 * 3);
    let tensors: Vec<TensorData> =
        (0..400).map(|i| TensorData { name: &names[i], dtype: Dtype::U8, shape: &[3], data: &data[3 * i..3 * i + 3] }).collect();
    write_safetensors(&path, &tensors, &no_metadata()).unwrap();
    let file = WeightFile::open_unbuffered(&path).unwrap();
    assert!(file.data_start() > 3 * DIRECT_ALIGN as u64);
    assert_eq!(file.len(), 400);
    let mut read = vec![0u8; data.len()];
    file.read_into(file.data_start(), &mut read).unwrap();
    assert_eq!(read, data);
    // One megabyte is not worth a second thread, whatever is asked for: the file's own handle reads it.
    let ranges: Vec<(u64, u64)> = file.tensors().map(|tensor| (tensor.offset, tensor.len)).collect();
    assert_eq!(file.read_ranges(&ranges, &mut read, &ReadOptions::default()).unwrap().total(), 1200);
    assert_eq!(read, data);
    drop(file);

    // The refusals of `open`, in the same words.
    let whole = fs::read(&path).unwrap();
    let cut = scratch.file("cut.safetensors");
    fs::write(&cut, &whole[..whole.len() - 1]).unwrap();
    let error = format!("{:#}", WeightFile::open_unbuffered(&cut).expect_err("the file should be refused"));
    assert_eq!(error, open_error(&cut));
    assert!(error.contains("truncated"), "{error}");
    for len in [5000, 5, 0] {
        fs::write(&cut, &whole[..len]).unwrap();
        assert_eq!(format!("{:#}", WeightFile::open_unbuffered(&cut).unwrap_err()), open_error(&cut));
    }
    let absent = scratch.file("absent.safetensors");
    assert_eq!(format!("{:#}", WeightFile::open_unbuffered(&absent).unwrap_err()), open_error(&absent));
}

/// Reads one range into a destination placed `off` bytes away from where unbuffered reads need no copy.
fn check_direct(file: &WeightFile, map: &[u8], offset: u64, len: u64, options: &ReadOptions, off: usize) -> ReadReport {
    let mut dest = vec![0xA5u8; len as usize + DIRECT_ALIGN + off + 1];
    let padding = direct_padding(&dest, offset);
    assert!(padding < DIRECT_ALIGN);
    assert_eq!((dest.as_ptr().addr() + padding) % DIRECT_ALIGN, (offset % DIRECT_ALIGN as u64) as usize);
    let padding = padding + off;
    let end = padding + len as usize;
    let report = file.read_ranges(&[(offset, len)], &mut dest[padding..end], options).unwrap();
    assert!(
        dest[padding..end] == map[offset as usize..(offset + len) as usize],
        "{len} bytes at {offset}, {off} off the alignment, differ from the map"
    );
    assert!(dest[..padding].iter().chain(&dest[end..]).all(|&byte| byte == 0xA5), "bytes around the destination were written");
    report
}

#[test]
fn bulk_reader_fills_scattered_destinations_and_refuses_bad_ranges() {
    let scratch = Scratch::new("bulk-many");
    let path = scratch.file("model.safetensors");
    let data = Random(7).bytes(300_000);
    write_safetensors(&path, &[TensorData { name: "w", dtype: Dtype::U8, shape: &[300_000], data: &data }], &no_metadata()).unwrap();
    let file = WeightFile::open(&path).unwrap();
    let start = file.data_start();

    // Destinations in an order of their own: the second half of the tensor first, then nothing, then the first half.
    let mut first = vec![0u8; 150_000];
    let mut second = vec![0u8; 150_000];
    let mut nothing = [0u8; 0];
    for file in [&file, &WeightFile::open_unbuffered(&path).unwrap()] {
        let options = ReadOptions { threads: 3, chunk: 4096 };
        let jobs: Vec<(u64, &mut [u8])> = vec![(start + 150_000, &mut second[..]), (start + 17, &mut nothing[..]), (start, &mut first[..])];
        file.read_many(jobs, &options).unwrap();
        assert!(first == data[..150_000] && second == data[150_000..]);
        first.fill(0);
        second.fill(0);
    }

    let options = ReadOptions::default();
    let error = format!("{:#}", file.read_ranges(&[(start, 10), (file.size() - 4, 5)], &mut [0u8; 15], &options).unwrap_err());
    assert!(error.contains("model.safetensors") && error.contains("past the end"), "{error}");
    let error = format!("{:#}", file.read_ranges(&[(u64::MAX, 2)], &mut [0u8; 2], &options).unwrap_err());
    assert!(error.contains("past the end"), "{error}");
    let error = format!("{:#}", file.read_ranges(&[(start, 10), (start, 10)], &mut [0u8; 19], &options).unwrap_err());
    assert!(error.contains("20 bytes") && error.contains("19"), "{error}");
    assert!(file.read_many(vec![(file.size(), &mut [0u8; 1][..])], &options).is_err());
}
