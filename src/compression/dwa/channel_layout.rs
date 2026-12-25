// Moving channel samples between the layouts DWA needs: the interleaved
// scanline buffer the rest of the crate uses, the per-channel byte runs, the
// planar byte planes of the UNKNOWN/RLE sections, and back again.

use super::{ChannelInfo, CompressorScheme, LineSamples};
use crate::{
    error::{Error, Result},
    meta::attribute::{ChannelList, IntegerBounds},
};

pub(super) fn split_scanline_channels(
    data: &[u8],
    channels: &ChannelList,
    infos: &[ChannelInfo],
    rectangle: IntegerBounds,
) -> Result<Vec<Vec<u8>>> {
    // The scanline buffer is already in channel order, but the encoder needs
    // each channel sliced back out so the per-scheme packing matches the C
    // reference's running cursors.
    let mut per_channel: Vec<Vec<u8>> = infos
        .iter()
        .map(|info| Vec::with_capacity(info.width * info.height * info.bytes_per_sample))
        .collect();
    let mut input = data;

    for y in rectangle.position.y()..rectangle.end().y() {
        for (index, channel) in channels.list.iter().enumerate() {
            let sampling_y = channel.sampling.y().max(1) as i32;
            if y % sampling_y != 0 {
                continue;
            }

            let row_length = infos[index].width * infos[index].bytes_per_sample;
            if row_length > input.len() {
                return Err(Error::invalid("DWA input data truncated"));
            }
            let (row, rest) = input.split_at(row_length);
            per_channel[index].extend_from_slice(row);
            input = rest;
        }
    }

    if !input.is_empty() {
        return Err(Error::invalid("DWA input data size mismatch"));
    }

    Ok(per_channel)
}

pub(super) fn pack_unknown_channels(
    infos: &[ChannelInfo],
    channel_bytes: &[Vec<u8>],
    scheme: CompressorScheme,
) -> Vec<u8> {
    // UNKNOWN channels stay planar and are concatenated in channel order
    // before the zlib step.
    let total_len = infos
        .iter()
        .zip(channel_bytes)
        .filter(|(info, _)| info.scheme == scheme)
        .map(|(_, bytes)| bytes.len())
        .sum();
    let mut out = Vec::with_capacity(total_len);

    for (info, bytes) in infos.iter().zip(channel_bytes) {
        if info.scheme == scheme {
            out.extend_from_slice(bytes);
        }
    }
    out
}

pub(super) fn pack_rle_channels(infos: &[ChannelInfo], channel_bytes: &[Vec<u8>]) -> Vec<u8> {
    // RLE channels are repacked into byte planes first, then byte-RLE'd and
    // zlib-compressed by the caller.
    let total_len = infos
        .iter()
        .zip(channel_bytes)
        .filter(|(info, _)| info.scheme == CompressorScheme::Rle)
        .map(|(_, bytes)| bytes.len())
        .sum();
    let mut out = Vec::with_capacity(total_len);

    for (info, bytes) in infos.iter().zip(channel_bytes) {
        if info.scheme == CompressorScheme::Rle {
            out.extend_from_slice(&separate_byte_planes(bytes, info.bytes_per_sample));
        }
    }
    out
}

fn separate_byte_planes(interleaved: &[u8], bytes_per_sample: usize) -> Vec<u8> {
    let sample_count = interleaved.len() / bytes_per_sample;
    let mut planar = vec![0u8; interleaved.len()];

    for byte in 0..bytes_per_sample {
        for sample in 0..sample_count {
            planar[byte * sample_count + sample] = interleaved[sample * bytes_per_sample + byte];
        }
    }

    planar
}

pub(super) fn u16s_to_le_bytes(values: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// The part of a planar section that holds each channel of the given scheme, in
/// channel order (mirrors "DwaCompressor_setupChannelData"s running per-scheme
/// cursor). Other schemes get an empty slice.
pub(super) fn split_planar_channels<'p>(
    infos: &[ChannelInfo],
    scheme: CompressorScheme,
    planar: &'p [u8],
) -> Result<Vec<&'p [u8]>> {
    let mut rest = planar;

    infos
        .iter()
        .map(|info| {
            if info.scheme != scheme {
                return Ok(&[][..]);
            }
            let length = info.width * info.height * info.bytes_per_sample;
            if length > rest.len() {
                return Err(Error::invalid("truncated DWA channel data"));
            }
            let (channel, remaining) = rest.split_at(length);
            rest = remaining;
            Ok(channel)
        })
        .collect()
}

/// Line `y` of each byte plane of a channel of the RLE section, lowest byte
/// first. Planes past the bytes of a sample are empty.
pub(super) fn byte_plane_line<'p>(planar: &'p [u8], info: &ChannelInfo, y: usize) -> [&'p [u8]; 4] {
    let samples = info.width * info.height;
    std::array::from_fn(|byte| {
        if byte < info.bytes_per_sample {
            &planar[byte * samples + y * info.width..][..info.width]
        } else {
            &[]
        }
    })
}

/// Restore per-sample byte order from byte planes
pub(super) fn interleave_byte_planes(planes: [&[u8]; 4], interleaved: &mut [u8]) {
    match planes {
        [a, b, [], []] => interleave_byte_planes_batched([a, b], interleaved),
        planes => interleave_byte_planes_batched(planes, interleaved),
    }
}

#[cfg_attr(
    any(target_arch = "x86", target_arch = "x86_64"),
    multiversion::multiversion(targets("x86_64+avx2", "x86+avx2"))
)]
fn interleave_byte_planes_batched<const BYTES_PER_SAMPLE: usize>(
    planes: [&[u8]; BYTES_PER_SAMPLE],
    interleaved: &mut [u8],
) {
    // Read 256 bits from each plane at a time. Fixed-size batches let LLVM
    // vectorize the interleave.
    const BATCH_SAMPLES: usize = 32;
    let sample_count = interleaved.len() / BYTES_PER_SAMPLE;
    assert!(
        interleaved.len() % BYTES_PER_SAMPLE == 0
            && planes.iter().all(|plane| plane.len() == sample_count),
        "incomplete DWA channel sample"
    );
    let mut planes = planes.map(|plane| plane.chunks_exact(BATCH_SAMPLES));
    let mut batches = interleaved.chunks_exact_mut(BATCH_SAMPLES * BYTES_PER_SAMPLE);

    for out in &mut batches {
        // Fixed-size references eliminate bounds checks in the transpose.
        // Every plane has the same number of full batches, so both unwraps
        // succeed.
        let chunks = planes
            .each_mut()
            .map(|plane| plane.next().unwrap().first_chunk::<BATCH_SAMPLES>().unwrap());
        let mut batch = [[0u8; BYTES_PER_SAMPLE]; BATCH_SAMPLES];
        for sample in 0..BATCH_SAMPLES {
            for byte in 0..BYTES_PER_SAMPLE {
                batch[sample][byte] = chunks[byte][sample];
            }
        }
        out.copy_from_slice(batch.as_flattened());
    }

    // At most 31 samples remain.
    let rest = batches.into_remainder().chunks_exact_mut(BYTES_PER_SAMPLE);
    for (sample, out) in rest.enumerate() {
        for (out, plane) in out.iter_mut().zip(&planes) {
            *out = plane.remainder()[sample];
        }
    }
}

/// Where each line of each channel starts in the scanline layout the rest of
/// exrs expects: rows of "y" ascending, channels in list order within each
/// row. Also returns the byte size of the whole layout.
pub(super) fn line_starts(
    channels: &ChannelList,
    infos: &[ChannelInfo],
    rectangle: IntegerBounds,
) -> (Vec<Vec<usize>>, usize) {
    let mut starts: Vec<Vec<usize>> =
        infos.iter().map(|info| Vec::with_capacity(info.height)).collect();
    let mut size = 0;

    for y in rectangle.position.y()..rectangle.end().y() {
        for (index, channel) in channels.list.iter().enumerate() {
            if y % channel.sampling.y().max(1) as i32 == 0 {
                starts[index].push(size);
                size += infos[index].width * infos[index].bytes_per_sample;
            }
        }
    }

    (starts, size)
}

/// Write one decoded line as little-endian samples.
pub(super) fn write_line(samples: LineSamples<'_>, out: &mut [u8]) {
    match samples {
        LineSamples::Half(samples) => {
            for (out, sample) in out.chunks_exact_mut(2).zip(samples) {
                out.copy_from_slice(&sample.to_le_bytes());
            }
        }
        LineSamples::Bytes(bytes) => out.copy_from_slice(bytes),
        LineSamples::BytePlanes(planes) => interleave_byte_planes(planes, out),
    }
}

#[cfg(test)]
mod test {
    use rand::{Rng, SeedableRng};

    use super::*;
    use crate::meta::attribute::SampleType;

    const SEED: [u8; 32] = [
        3, 128, 9, 44, 201, 17, 88, 6, 255, 61, 30, 11, 2, 121, 99, 1, 250, 77, 33, 7, 42, 13, 200,
        176, 22, 5, 66, 100, 19, 240, 8, 91,
    ];

    fn random_bytes(random: &mut impl Rng, count: usize) -> Vec<u8> {
        (0..count).map(|_| random.gen()).collect()
    }

    fn channel_info(scheme: CompressorScheme, width: usize, height: usize) -> ChannelInfo {
        // Use F16 (2 bytes) as a representative sample type; the layout code
        // only cares about the byte counts, not the semantics.
        ChannelInfo {
            scheme,
            width,
            height,
            bytes_per_sample: SampleType::F16.bytes_per_sample(),
            sample_type: SampleType::F16,
            quantize_linearly: false,
        }
    }

    /// Splitting interleaved samples into byte planes and interleaving them
    /// back must be the identity, for several samples-per-byte widths.
    #[test]
    fn byte_planes_roundtrip() {
        let mut random = rand::rngs::StdRng::from_seed(SEED);

        for bytes_per_sample in [2usize, 4] {
            for sample_count in [0usize, 1, 5, 31, 32, 33, 37, 63, 64, 65, 1024] {
                let original = random_bytes(&mut random, sample_count * bytes_per_sample);
                let planar = separate_byte_planes(&original, bytes_per_sample);
                let planes = std::array::from_fn(|byte| {
                    planar.get(byte * sample_count..(byte + 1) * sample_count).unwrap_or(&[])
                });
                let mut interleaved = vec![0u8; original.len()];
                interleave_byte_planes(planes, &mut interleaved);
                assert_eq!(interleaved, original);
            }
        }
    }

    /// Packing UNKNOWN channels into one planar buffer and splitting it back
    /// out must reproduce every channel's bytes exactly.
    #[test]
    fn pack_split_unknown_roundtrip() {
        let mut random = rand::rngs::StdRng::from_seed(SEED);

        let infos = vec![
            channel_info(CompressorScheme::Unknown, 4, 3),
            channel_info(CompressorScheme::Unknown, 5, 2),
        ];
        let channel_bytes: Vec<Vec<u8>> = infos
            .iter()
            .map(|info| random_bytes(&mut random, info.width * info.height * info.bytes_per_sample))
            .collect();

        let packed = pack_unknown_channels(&infos, &channel_bytes, CompressorScheme::Unknown);
        let split = split_planar_channels(&infos, CompressorScheme::Unknown, &packed).unwrap();

        assert_eq!(split, channel_bytes);
    }

    /// RLE channels are packed via byte-plane separation; splitting the planar
    /// buffer and interleaving each plane back must recover the input bytes.
    #[test]
    fn pack_split_rle_roundtrip() {
        let mut random = rand::rngs::StdRng::from_seed(SEED);

        let infos = vec![
            channel_info(CompressorScheme::Rle, 4, 3),
            channel_info(CompressorScheme::Rle, 6, 2),
        ];
        let channel_bytes: Vec<Vec<u8>> = infos
            .iter()
            .map(|info| random_bytes(&mut random, info.width * info.height * info.bytes_per_sample))
            .collect();

        let packed = pack_rle_channels(&infos, &channel_bytes);
        // Mirror `mod.rs::decompress`: split the planar buffer per channel,
        // then interleave the byte planes of each line back to sample order.
        let planar_per_channel =
            split_planar_channels(&infos, CompressorScheme::Rle, &packed).unwrap();
        let decoded: Vec<Vec<u8>> = infos
            .iter()
            .zip(&planar_per_channel)
            .map(|(info, planar)| {
                let mut bytes = vec![0u8; planar.len()];
                let lines = bytes.chunks_exact_mut(info.width * info.bytes_per_sample);
                for (y, line) in lines.enumerate() {
                    interleave_byte_planes(byte_plane_line(planar, info, y), line);
                }
                bytes
            })
            .collect();

        assert_eq!(decoded, channel_bytes);
    }
}
