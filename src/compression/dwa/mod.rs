// DWA / DWAB (lossy DCT) compression and decompression, ported from
// OpenEXRCores internal_dwa_compressor.h and alike.
//
// A DWA chunk is: 11 u64 counters, the channel rules (version >= 2),
// then four sections (UNKNOWN, AC, DC, RLE). Channels are classified by
// name suffix + sample type into a compression scheme; R/G/B triplets
// sharing a prefix are additionally CSC'd (Y'CbCr). All LOSSY_DCT
// channel groups of a chunk consume the same planar AC/DC streams.
//
// This module holds the public entry points (`compress`/`decompress`, and
// `decompress_lines`, which hands the lines out instead of assembling them) and
// the cross-cutting channel classification both directions share; each stage of
// the pipeline lives in its own submodule.

use half::{
    f16,
    slice::{HalfBitsSliceExt, HalfFloatSliceExt},
};

use crate::{
    compression::ByteVec,
    error::{Error, Result},
    meta::attribute::{ChannelList, IntegerBounds, SampleType},
};

mod channel_layout;
mod channel_rules;
mod chunk_header;
mod lossy_dct;
mod section_stream;

// public only for benchmarking
#[doc(hidden)]
pub mod discrete_cosine_transform;

#[cfg(test)]
mod tests;

use channel_layout::{
    byte_plane_line, line_starts, pack_rle_channels, pack_unknown_channels, split_planar_channels,
    split_scanline_channels, u16s_to_le_bytes, write_line,
};
use channel_rules::{
    default_channel_rules, legacy_channel_rules, parse_channel_rules, write_relevant_channel_rules,
    Rule,
};
use chunk_header::{AcCompression, DwaHeader};
use lossy_dct::{decode_lossy_channels, encode_lossy_channels};
use section_stream::{
    decode_ac_section, decode_dc_section, decode_rle_section, decode_unknown_section,
    split_sections, zip_deconstruct_bytes,
};

#[derive(Debug, Clone, Copy, PartialEq)]
enum CompressorScheme {
    Unknown,
    LossyDct,
    Rle,
}

/// The part of a channel name after the last '.'
fn channel_suffix(name: &str) -> &str {
    match name.rfind('.') {
        Some(dot) => &name[dot + 1..],
        None => name,
    }
}

#[derive(Debug, Clone)]
struct ChannelInfo {
    scheme: CompressorScheme,
    width: usize,
    height: usize,
    bytes_per_sample: usize,
    sample_type: SampleType,
    quantize_linearly: bool,
}

/// Classify every channel and find the CSC'd R/G/B triplets, mirroring
/// "DwaCompressor_classifyChannels": a prefix map (in order of first
/// appearance, which determines group decode order) collects which channel
/// holds each triplet slot, and a group forms when all three slots are
/// filled with LOSSY_DCT channels of identical sampling.
fn classify_channels(
    channels: &ChannelList,
    rectangle: IntegerBounds,
    rules: &[Rule],
) -> (Vec<ChannelInfo>, Vec<[usize; 3]>) {
    // Match channel names against the rule table, then collect R/G/B triplets
    // in the order the prefixes first appear. That order controls how the
    // shared lossy streams are consumed later.
    let mut infos = Vec::with_capacity(channels.list.len());
    let mut prefix_map: Vec<(String, [Option<usize>; 3])> = Vec::new();

    for (index, channel) in channels.list.iter().enumerate() {
        let name = channel.name.to_string();
        let suffix = channel_suffix(&name);
        let prefix = &name[..name.len() - suffix.len()];

        if !prefix_map.iter().any(|(known, _)| known == prefix) {
            prefix_map.push((prefix.to_string(), [None; 3]));
        }

        let mut scheme = CompressorScheme::Unknown;
        for rule in rules {
            if rule.matches(suffix, channel.sample_type) {
                scheme = rule.scheme;
                if let Some(csc_index) = rule.csc_index {
                    for (known, slots) in &mut prefix_map {
                        if known == prefix {
                            slots[csc_index] = Some(index);
                        }
                    }
                }
            }
        }

        let sampling_x = channel.sampling.x().max(1);
        let sampling_y = channel.sampling.y().max(1);
        infos.push(ChannelInfo {
            scheme,
            width: (rectangle.size.width() + sampling_x - 1) / sampling_x,
            height: (rectangle.size.height() + sampling_y - 1) / sampling_y,
            bytes_per_sample: channel.sample_type.bytes_per_sample(),
            sample_type: channel.sample_type,
            quantize_linearly: channel.quantize_linearly,
        });
    }

    let csc_groups = prefix_map
        .into_iter()
        .filter_map(|(_, slots)| {
            let [Some(r), Some(g), Some(b)] = slots else {
                return None;
            };
            let all_lossy =
                [r, g, b].iter().all(|&index| infos[index].scheme == CompressorScheme::LossyDct);
            let same_sampling = channels.list[r].sampling == channels.list[g].sampling
                && channels.list[r].sampling == channels.list[b].sampling;
            (all_lossy && same_sampling).then_some([r, g, b])
        })
        .collect();

    (infos, csc_groups)
}

pub fn compress(
    channels: &ChannelList,
    uncompressed_ne: ByteVec,
    rectangle: IntegerBounds,
    compression_level: Option<f32>,
) -> Result<ByteVec> {
    if uncompressed_ne.is_empty() {
        return Ok(vec![]);
    }

    let uncompressed_le =
        crate::compression::convert_current_to_little_endian(uncompressed_ne, channels, rectangle)?;

    // The chunk is written in the same section order the decoder expects:
    // header + rules, then UNKNOWN, AC, DC and RLE payloads.
    let rules = default_channel_rules();
    let rule_bytes = write_relevant_channel_rules(&rules, channels)?;
    let (channel_infos, csc_groups) = classify_channels(channels, rectangle, &rules);
    let channel_bytes =
        split_scanline_channels(&uncompressed_le, channels, &channel_infos, rectangle)?;

    let unknown_planar =
        pack_unknown_channels(&channel_infos, &channel_bytes, CompressorScheme::Unknown);
    let rle_raw = pack_rle_channels(&channel_infos, &channel_bytes);

    let quant_base_error = compression_level.unwrap_or(45.0) / 100000.0;
    let (ac_values, dc_values) =
        encode_lossy_channels(&channel_infos, &csc_groups, &channel_bytes, quant_base_error)?;

    let unknown_compressed = if unknown_planar.is_empty() {
        Vec::new()
    } else {
        miniz_oxide::deflate::compress_to_vec_zlib(&unknown_planar, 9)
    };

    let ac_compression = AcCompression::StaticHuffman;
    let ac_compressed = if ac_values.is_empty() {
        Vec::new()
    } else {
        crate::compression::piz::huffman::compress(&ac_values)?
    };

    let dc_compressed = if dc_values.is_empty() {
        Vec::new()
    } else {
        let mut dc_bytes = u16s_to_le_bytes(&dc_values);
        zip_deconstruct_bytes(&mut dc_bytes);
        miniz_oxide::deflate::compress_to_vec_zlib(&dc_bytes, 9)
    };

    let (rle_uncompressed_size, rle_compressed) = if rle_raw.is_empty() {
        (0, Vec::new())
    } else {
        let rle_tokens = super::rle::pack_rle_tokens(&rle_raw);
        let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&rle_tokens, 9);
        (rle_tokens.len(), compressed)
    };

    let header = DwaHeader {
        version: 2,
        unknown_uncompressed_size: unknown_planar.len(),
        unknown_compressed_size: unknown_compressed.len(),
        ac_compressed_size: ac_compressed.len(),
        dc_compressed_size: dc_compressed.len(),
        rle_compressed_size: rle_compressed.len(),
        rle_uncompressed_size,
        rle_raw_size: rle_raw.len(),
        ac_count: ac_values.len(),
        dc_count: dc_values.len(),
        ac_compression,
    };

    let mut out = Vec::with_capacity(
        11 * 8
            + rule_bytes.len()
            + unknown_compressed.len()
            + ac_compressed.len()
            + dc_compressed.len()
            + rle_compressed.len(),
    );
    header.write(&mut out);
    out.extend_from_slice(&rule_bytes);
    out.extend_from_slice(&unknown_compressed);
    out.extend_from_slice(&ac_compressed);
    out.extend_from_slice(&dc_compressed);
    out.extend_from_slice(&rle_compressed);
    Ok(out)
}

pub fn decompress(
    channels: &ChannelList,
    compressed_le: ByteVec,
    rectangle: IntegerBounds,
    expected_byte_size: usize,
    _pedantic: bool,
) -> Result<ByteVec> {
    if compressed_le.is_empty() {
        return Ok(vec![0u8; expected_byte_size]);
    }

    // the writer stores chunks raw when compression would not have helped
    if compressed_le.len() == expected_byte_size {
        return crate::compression::convert_little_endian_to_current(
            compressed_le,
            channels,
            rectangle,
        );
    }

    let chunk = Chunk::parse(channels, &compressed_le, rectangle)?;
    let (starts, byte_size) = line_starts(channels, &chunk.infos, rectangle);
    if byte_size != expected_byte_size {
        return Err(Error::invalid("DWA decoded size mismatch"));
    }

    let mut out = vec![0u8; expected_byte_size];
    chunk.decode_lines(|channel, y, samples| {
        // A subsampled channel can have one line less than its rounded height.
        if let Some(&start) = starts[channel].get(y) {
            let info = &chunk.infos[channel];
            write_line(samples, &mut out[start..][..info.width * info.bytes_per_sample]);
        }
    })?;

    crate::compression::convert_little_endian_to_current(out, channels, rectangle)
}

/// One decoded line of one channel, in the sample type of that channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LineSamples<'l> {
    /// The bits of `f16` samples, in native byte order.
    Half(&'l [u16]),

    /// Little-endian samples of any type.
    Bytes(&'l [u8]),

    /// Little-endian samples of any type, split into their bytes: first the
    /// lowest byte of every sample, then the next. Samples of two bytes leave
    /// the last two slices empty.
    BytePlanes([&'l [u8]; 4]),
}

/// Decompress a chunk without assembling it: `line` takes each line of each
/// channel exactly once, as it is decoded, and can write it right where it
/// belongs. Its arguments are the index of the channel in the list, the line
/// within the chunk (counting only the lines a subsampled channel has), and the
/// samples.
///
/// The lines of one channel come in ascending order. The channels do not come
/// one after the other, and their order is not specified. When this returns an
/// error, some lines may have been handed out already.
///
/// This needs much less memory than [`decompress`], and touches it less, which
/// matters where many chunks are decompressed at once: a 256-line DWAB chunk
/// does not fit any cache, so that memory bandwidth becomes the limit.
pub fn decompress_lines(
    channels: &ChannelList,
    compressed_le: &[u8],
    rectangle: IntegerBounds,
    expected_byte_size: usize,
    mut line: impl FnMut(usize, usize, LineSamples<'_>),
) -> Result<()> {
    // Empty chunks are black, and the writer stores chunks raw when compression
    // would not have helped. Neither has a header or rules.
    if compressed_le.is_empty() || compressed_le.len() == expected_byte_size {
        let (infos, _) = classify_channels(channels, rectangle, &[]);
        let (starts, byte_size) = line_starts(channels, &infos, rectangle);
        if byte_size != expected_byte_size {
            return Err(Error::invalid("DWA decoded size mismatch"));
        }

        for (channel, (info, starts)) in infos.iter().zip(&starts).enumerate() {
            let length = info.width * info.bytes_per_sample;
            let black = vec![0u8; if compressed_le.is_empty() { length } else { 0 }];
            for (y, &start) in starts.iter().enumerate() {
                let bytes = compressed_le.get(start..start + length).unwrap_or(&black);
                line(channel, y, LineSamples::Bytes(bytes));
            }
        }
        return Ok(());
    }

    let chunk = Chunk::parse(channels, compressed_le, rectangle)?;
    let (starts, byte_size) = line_starts(channels, &chunk.infos, rectangle);
    if byte_size != expected_byte_size {
        return Err(Error::invalid("DWA decoded size mismatch"));
    }

    chunk.decode_lines(|channel, y, samples| {
        if y < starts[channel].len() {
            line(channel, y, samples);
        }
    })
}

/// A chunk split into its sections, before any of them is decompressed.
struct Chunk<'d> {
    header: DwaHeader,
    infos: Vec<ChannelInfo>,
    csc_groups: Vec<[usize; 3]>,
    sections: [&'d [u8]; 4],
}

impl<'d> Chunk<'d> {
    fn parse(
        channels: &ChannelList,
        compressed_le: &'d [u8],
        rectangle: IntegerBounds,
    ) -> Result<Self> {
        let mut input = compressed_le;
        let header = DwaHeader::parse(&mut input)?;

        let rules = if header.version < 2 {
            legacy_channel_rules()
        } else {
            parse_channel_rules(&mut input)?
        };

        let (infos, csc_groups) = classify_channels(channels, rectangle, &rules);

        if infos.iter().any(|info| {
            info.scheme == CompressorScheme::LossyDct && info.sample_type == SampleType::U32
        }) {
            return Err(Error::unsupported("DWA lossy DCT compression of u32 channels"));
        }

        let sections = split_sections(input, &header)?;
        Ok(Self {
            header,
            infos,
            csc_groups,
            sections,
        })
    }

    /// Hand every line of every channel to `line`, as many as the rounded
    /// height of the channel.
    fn decode_lines(&self, mut line: impl FnMut(usize, usize, LineSamples<'_>)) -> Result<()> {
        let Self {
            header,
            infos,
            csc_groups,
            sections,
        } = self;
        let [unknown_section, ac_section, dc_section, rle_section] = *sections;

        let unknown_planar = decode_unknown_section(unknown_section, header)?;
        let ac_packed = decode_ac_section(ac_section, header)?;
        let dc_packed = decode_dc_section(dc_section, header)?;
        let rle_planar = decode_rle_section(rle_section, header)?;

        let unknown = split_planar_channels(infos, CompressorScheme::Unknown, &unknown_planar)?;
        let rle = split_planar_channels(infos, CompressorScheme::Rle, &rle_planar)?;

        // The lines of the lossless channels are handed out next to those of the
        // first lossy group: the caller likely writes them to the same place,
        // which is then still in cache.
        let mut stored_lines = 0..infos.iter().map(|info| info.height).max().unwrap_or(0);
        let mut stored_until = |end: usize, line: &mut dyn FnMut(usize, usize, LineSamples<'_>)| {
            while stored_lines.start < end.min(stored_lines.end) {
                let y = stored_lines.start;
                stored_lines.start += 1;

                for (channel, info) in infos.iter().enumerate().filter(|(_, info)| y < info.height)
                {
                    match info.scheme {
                        CompressorScheme::LossyDct => {}
                        CompressorScheme::Unknown => {
                            let length = info.width * info.bytes_per_sample;
                            let bytes = &unknown[channel][y * length..][..length];
                            line(channel, y, LineSamples::Bytes(bytes));
                        }
                        CompressorScheme::Rle => {
                            let planes = byte_plane_line(rle[channel], info, y);
                            line(channel, y, LineSamples::BytePlanes(planes));
                        }
                    }
                }
            }
        };

        let mut float_line = Vec::new();
        decode_lossy_channels(infos, csc_groups, &ac_packed, &dc_packed, |group, lines, strips| {
            for (&channel, strip) in group.iter().zip(strips) {
                let info = &infos[channel];
                for (y, samples) in lines.clone().zip(strip.chunks_exact(info.width.max(1))) {
                    if info.sample_type == SampleType::F32 {
                        widen_line(samples, &mut float_line);
                        line(channel, y, LineSamples::Bytes(&float_line));
                    } else {
                        line(channel, y, LineSamples::Half(samples));
                    }
                }
            }
            stored_until(lines.end, &mut line);
        })?;

        stored_until(usize::MAX, &mut line);
        Ok(())
    }
}

/// The bits of `f16` samples as little-endian `f32` samples.
fn widen_line(samples: &[u16], float_line: &mut Vec<u8>) {
    // Convert in batches, which uses F16C where the CPU has it.
    let mut floats = [0.0f32; 64];
    float_line.clear();

    for samples in samples.chunks(floats.len()) {
        let floats = &mut floats[..samples.len()];
        samples.reinterpret_cast::<f16>().convert_to_f32_slice(floats);
        float_line.extend(floats.iter().flat_map(|sample| sample.to_le_bytes()));
    }
}
