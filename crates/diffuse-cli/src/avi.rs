//! A clip as an AVI file: its frames uncompressed (24-bit RGB, which every player reads) and its sound as 16-bit
//! PCM, interleaved frame by frame, with the index players seek with. No encoder: the file is large (a 768 x 512
//! frame is 1.2 MB), and `ffmpeg` makes an MP4 of it when it is there.

/// The file's bytes: `frames` (`count` pictures of `width x height` RGB, top row first), `fps` a second, and the
/// sound (`rate` samples a second, left and right, from -1 to 1).
pub fn avi(frames: &[u8], width: u32, height: u32, count: u32, fps: f32, sound: &[Vec<f32>; 2], rate: u32) -> Vec<u8> {
    let picture = (width * height * 3) as usize;
    assert_eq!(frames.len(), picture * count as usize, "the frames are count pictures of width x height RGB");
    assert!((width * 3).is_multiple_of(4), "a row of an uncompressed AVI frame is a multiple of 4 bytes");
    let samples = sound[0].len().min(sound[1].len());
    // Each frame's sound: the samples of its span of time; what is left after the last frame, with it.
    let span = |i: u32| ((i as f64 * rate as f64 / fps as f64).round() as usize).min(samples);
    let spans: Vec<(usize, usize)> = (0..count).map(|i| (span(i), if i + 1 == count { samples } else { span(i + 1) })).collect();

    let mut out = Vec::with_capacity(frames.len() + samples * 4 + 64 * 1024);
    let mut index = Vec::new();
    out.extend(b"RIFF\0\0\0\0AVI ");
    let header = list(&mut out, b"hdrl");
    chunk(&mut out, b"avih", |o| {
        for v in [
            (1e6 / fps as f64).round() as u32,
            picture as u32 * fps.ceil() as u32 + rate * 4,
            0,
            0x10,
            count,
            0,
            2,
            picture as u32,
            width,
            height,
            0,
            0,
            0,
            0,
        ] {
            o.extend(v.to_le_bytes());
        }
    });
    // The video: frames of `fps`, written as the rational `rate / scale`.
    let (video_rate, video_scale) = ((fps as f64 * 1000.0).round() as u32, 1000u32);
    let strl = list(&mut out, b"strl");
    chunk(&mut out, b"strh", |o| stream_header(o, b"vids", b"DIB ", video_scale, video_rate, count, picture as u32, 0, width, height));
    chunk(&mut out, b"strf", |o| {
        // BITMAPINFOHEADER: the height positive, so the rows go bottom up.
        for v in [40u32, width, height] {
            o.extend(v.to_le_bytes());
        }
        o.extend(1u16.to_le_bytes());
        o.extend(24u16.to_le_bytes());
        for v in [0u32, picture as u32, 0, 0, 0, 0] {
            o.extend(v.to_le_bytes());
        }
    });
    end(&mut out, strl);
    // The sound: a sample of both sides is a unit of 4 bytes.
    let strl = list(&mut out, b"strl");
    chunk(&mut out, b"strh", |o| stream_header(o, b"auds", &[0; 4], 4, rate * 4, samples as u32, rate, 4, 0, 0));
    chunk(&mut out, b"strf", |o| {
        // WAVEFORMATEX: PCM, 2 channels, 16 bits.
        o.extend(1u16.to_le_bytes());
        o.extend(2u16.to_le_bytes());
        o.extend(rate.to_le_bytes());
        o.extend((rate * 4).to_le_bytes());
        o.extend(4u16.to_le_bytes());
        o.extend(16u16.to_le_bytes());
        o.extend(0u16.to_le_bytes());
    });
    end(&mut out, strl);
    end(&mut out, header);

    let movi = list(&mut out, b"movi");
    // (The index counts from the `movi` word.)
    let base = movi + 8;
    let row = (width * 3) as usize;
    for (i, &(from, to)) in spans.iter().enumerate() {
        let frame = &frames[i * picture..(i + 1) * picture];
        index.push((*b"00db", out.len() - base, picture));
        chunk(&mut out, b"00db", |o| {
            // Bottom row first, each pixel blue, green, red.
            for y in (0..height as usize).rev() {
                for p in frame[y * row..(y + 1) * row].as_chunks::<3>().0 {
                    o.extend([p[2], p[1], p[0]]);
                }
            }
        });
        if to > from {
            index.push((*b"01wb", out.len() - base, (to - from) * 4));
            chunk(&mut out, b"01wb", |o| {
                for s in from..to {
                    for side in sound {
                        o.extend(((side[s].clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
                    }
                }
            });
        }
    }
    end(&mut out, movi);
    chunk(&mut out, b"idx1", |o| {
        for (id, at, len) in &index {
            o.extend(id);
            o.extend(0x10u32.to_le_bytes());
            o.extend((*at as u32).to_le_bytes());
            o.extend((*len as u32).to_le_bytes());
        }
    });
    let riff = (out.len() - 8) as u32;
    out[4..8].copy_from_slice(&riff.to_le_bytes());
    out
}

/// AVISTREAMHEADER.
#[allow(clippy::too_many_arguments)]
fn stream_header(
    o: &mut Vec<u8>,
    kind: &[u8; 4],
    handler: &[u8; 4],
    scale: u32,
    rate: u32,
    length: u32,
    buffer: u32,
    sample: u32,
    width: u32,
    height: u32,
) {
    o.extend(kind);
    o.extend(handler);
    o.extend(0u32.to_le_bytes());
    o.extend([0u8; 4]);
    for v in [0u32, scale, rate, 0, length, buffer, u32::MAX, sample] {
        o.extend(v.to_le_bytes());
    }
    for v in [0i16, 0, width as i16, height as i16] {
        o.extend(v.to_le_bytes());
    }
}

/// A chunk: its id, its size, what `write` puts in it, padded to an even size.
fn chunk(out: &mut Vec<u8>, id: &[u8; 4], write: impl FnOnce(&mut Vec<u8>)) {
    out.extend(id);
    let at = out.len();
    out.extend([0u8; 4]);
    write(out);
    let size = (out.len() - at - 4) as u32;
    out[at..at + 4].copy_from_slice(&size.to_le_bytes());
    if size % 2 == 1 {
        out.push(0);
    }
}

/// A list's start: where its size is to be written by `end`.
fn list(out: &mut Vec<u8>, kind: &[u8; 4]) -> usize {
    let at = out.len();
    out.extend(b"LIST\0\0\0\0");
    out.extend(kind);
    at
}

fn end(out: &mut [u8], at: usize) {
    let size = (out.len() - at - 8) as u32;
    out[at + 4..at + 8].copy_from_slice(&size.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_avi_holds_its_frames_its_sound_and_their_index() {
        let (w, h, n) = (64u32, 32u32, 3u32);
        let frames: Vec<u8> = (0..w * h * 3 * n).map(|i| (i % 251) as u8).collect();
        let sound = [vec![0.5f32; 4000], vec![-0.5f32; 4000]];
        let bytes = avi(&frames, w, h, n, 24.0, &sound, 48_000);
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize, bytes.len() - 8);
        assert_eq!(&bytes[8..12], b"AVI ");
        // The index's entries: each names a chunk where it says, of the size it says.
        let idx = bytes.windows(4).rposition(|x| x == b"idx1").unwrap();
        let movi = bytes.windows(4).position(|x| x == b"movi").unwrap();
        let count = u32::from_le_bytes(bytes[idx + 4..idx + 8].try_into().unwrap()) as usize / 16;
        // Three frames, and sound with each: 2000, 2000 then none left (4000 samples, 2000 a frame).
        assert_eq!(count, 5);
        let mut audio = 0;
        for e in 0..count {
            let entry = &bytes[idx + 8 + 16 * e..][..16];
            let at = movi + u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize;
            let len = u32::from_le_bytes(entry[12..16].try_into().unwrap());
            assert_eq!(&bytes[at..at + 4], &entry[..4]);
            assert_eq!(u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()), len);
            if &entry[..4] == b"01wb" {
                audio += len / 4;
            }
        }
        assert_eq!(audio, 4000);
        // The first frame's first stored pixel is the bottom row's first, blue first.
        let first = movi + 4 + 8;
        let bottom = ((h - 1) * w * 3) as usize;
        assert_eq!(&bytes[first..first + 3], &[frames[bottom + 2], frames[bottom + 1], frames[bottom]]);
    }
}
