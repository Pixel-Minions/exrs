use half::f16;
use smallvec::smallvec;

use super::*;
use crate::{
    math::Vec2,
    meta::attribute::{ChannelDescription, Text},
};

fn bounds(width: usize, height: usize) -> IntegerBounds {
    IntegerBounds::new(Vec2(0, 0), Vec2(width, height))
}

#[test]
fn compress_decompress_rle_only_is_lossless() {
    let channels = ChannelList::new(smallvec![ChannelDescription::named("A", SampleType::F16)]);
    let rectangle = bounds(17, 3);
    let mut raw = Vec::new();

    for y in 0..rectangle.size.height() {
        for x in 0..rectangle.size.width() {
            let value = if (x + y) % 3 == 0 {
                f16::from_f32(0.25)
            } else {
                f16::from_f32(0.75)
            };
            raw.extend_from_slice(&value.to_bits().to_ne_bytes());
        }
    }

    let compressed = compress(&channels, raw.clone(), rectangle, Some(45.0)).unwrap();
    let decoded = decompress(&channels, compressed, rectangle, raw.len(), true).unwrap();

    assert_eq!(decoded, raw);
}

#[test]
fn compress_decompress_rgb_lossy_chunk_is_valid() {
    let channels = ChannelList::new(smallvec![
        ChannelDescription::named(Text::from("B"), SampleType::F16),
        ChannelDescription::named(Text::from("G"), SampleType::F16),
        ChannelDescription::named(Text::from("R"), SampleType::F16),
    ]);
    let rectangle = bounds(9, 9);
    let mut raw = Vec::new();

    for y in 0..rectangle.size.height() {
        for channel in 0..3 {
            for x in 0..rectangle.size.width() {
                let value = (x as f32 * 0.03125) + (y as f32 * 0.015625) + channel as f32 * 0.1;
                raw.extend_from_slice(&f16::from_f32(value).to_bits().to_ne_bytes());
            }
        }
    }

    let compressed = compress(&channels, raw.clone(), rectangle, Some(45.0)).unwrap();
    assert_ne!(compressed.len(), raw.len());
    let decoded = decompress(&channels, compressed, rectangle, raw.len(), true).unwrap();

    assert_eq!(decoded.len(), raw.len());
    assert!(decoded.iter().any(|&byte| byte != 0));
}

/// Every line `decompress_lines` hands out, assembled into the layout of
/// `decompress` (little endian), and how often each line was handed out.
fn assemble_lines(
    channels: &ChannelList,
    compressed: &[u8],
    rectangle: IntegerBounds,
    byte_size: usize,
) -> (Vec<u8>, Vec<Vec<usize>>) {
    let (infos, _) = classify_channels(channels, rectangle, &[]);
    let (starts, size) = line_starts(channels, &infos, rectangle);
    assert_eq!(size, byte_size);

    let mut out = vec![0xffu8; byte_size];
    let mut seen: Vec<Vec<usize>> = starts.iter().map(|starts| vec![0; starts.len()]).collect();

    decompress_lines(channels, compressed, rectangle, byte_size, |channel, y, samples| {
        let info = &infos[channel];
        let line = &mut out[starts[channel][y]..][..info.width * info.bytes_per_sample];
        write_line(samples, line);
        seen[channel][y] += 1;
    })
    .unwrap();

    (out, seen)
}

/// Handing out the lines must give the samples of the assembled chunk, each line
/// once, for every compression scheme, sample type and sampling at once.
#[test]
fn lines_are_those_of_the_assembled_chunk() {
    let channel = |name: &str, sample_type, sampling| ChannelDescription {
        name: Text::from(name),
        sample_type,
        quantize_linearly: name == "Y",
        sampling,
    };
    let full = Vec2(1, 1);
    let layouts = [
        // Two lossy groups, one of them f32, a lossy channel alone, one
        // subsampled, two run-length channels and two of unknown names.
        smallvec![
            channel("A", SampleType::F16, full),
            channel("B", SampleType::F16, full),
            channel("BY", SampleType::F16, Vec2(2, 2)),
            channel("G", SampleType::F16, full),
            channel("R", SampleType::F16, full),
            channel("Y", SampleType::F16, full),
            channel("Z", SampleType::F32, full),
            channel("id", SampleType::U32, full),
            channel("key.A", SampleType::F32, full),
            channel("key.B", SampleType::F32, full),
            channel("key.G", SampleType::F32, full),
            channel("key.R", SampleType::F32, full),
        ],
        // No lossy channel at all.
        smallvec![channel("A", SampleType::F16, full), channel("Z", SampleType::F32, full)],
    ];

    for channels in layouts.map(ChannelList::new) {
        for (width, height) in [(1, 1), (9, 9), (40, 32), (70, 21)] {
            let rectangle = bounds(width, height);
            let (infos, _) = classify_channels(&channels, rectangle, &[]);
            let (starts, byte_size) = line_starts(&channels, &infos, rectangle);

            let mut raw = vec![0u8; byte_size];
            for (channel, (info, starts)) in infos.iter().zip(&starts).enumerate() {
                for (y, &start) in starts.iter().enumerate() {
                    for x in 0..info.width {
                        let value = ((x * (channel + 2) + y * 7) % 23) as f32 * 0.07;
                        let at = start + x * info.bytes_per_sample;
                        let out = &mut raw[at..at + info.bytes_per_sample];
                        match info.sample_type {
                            SampleType::F16 => {
                                out.copy_from_slice(&f16::from_f32(value).to_ne_bytes())
                            }
                            SampleType::F32 => out.copy_from_slice(&value.to_ne_bytes()),
                            SampleType::U32 => out.copy_from_slice(&(x as u32).to_ne_bytes()),
                        }
                    }
                }
            }

            let compressed = compress(&channels, raw, rectangle, Some(45.0)).unwrap();
            // As the writer does, which stores what does not shrink as it is.
            if compressed.len() == byte_size {
                continue;
            }
            let whole =
                decompress(&channels, compressed.clone(), rectangle, byte_size, true).unwrap();
            let whole =
                crate::compression::convert_current_to_little_endian(whole, &channels, rectangle)
                    .unwrap();

            let (lines, seen) = assemble_lines(&channels, &compressed, rectangle, byte_size);
            assert_eq!(lines, whole, "{width}x{height}");
            assert!(seen.iter().flatten().all(|&times| times == 1), "{width}x{height}: {seen:?}");
        }
    }
}

/// Chunks without a header: black when empty, and stored as they are when
/// compression did not help.
#[test]
fn lines_of_chunks_stored_raw_or_empty() {
    let channels = ChannelList::new(smallvec![
        ChannelDescription::named("A", SampleType::F16),
        ChannelDescription::named("Z", SampleType::F32),
    ]);
    let rectangle = bounds(5, 3);
    let raw: Vec<u8> = (0..5 * 3 * 6).collect();

    let (lines, _) = assemble_lines(&channels, &raw, rectangle, raw.len());
    assert_eq!(lines, raw);

    let (lines, seen) = assemble_lines(&channels, &[], rectangle, raw.len());
    assert_eq!(lines, vec![0; raw.len()]);
    assert!(seen.iter().flatten().all(|&times| times == 1));
}

/// A chunk cut short anywhere is an error, never samples taken for the image.
#[test]
fn lines_of_a_truncated_chunk_are_an_error() {
    let channels = ChannelList::new(smallvec![
        ChannelDescription::named("A", SampleType::F16),
        ChannelDescription::named("B", SampleType::F16),
        ChannelDescription::named("G", SampleType::F16),
        ChannelDescription::named("R", SampleType::F16),
    ]);
    let rectangle = bounds(64, 32);
    let raw: Vec<u8> = (0..64 * 32 * 4)
        .flat_map(|index| f16::from_f32((index % 97) as f32 * 0.01).to_ne_bytes())
        .collect();
    let compressed = compress(&channels, raw.clone(), rectangle, Some(45.0)).unwrap();

    for length in 1..compressed.len() {
        let result =
            decompress_lines(&channels, &compressed[..length], rectangle, raw.len(), |_, _, _| {});
        assert!(result.is_err(), "{length} of {} bytes", compressed.len());
    }
}
