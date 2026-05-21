//! Push-based streaming decoder for the `.xz` file format.
//!
//! Unlike [`crate::decode::xz::decode_stream`], this decoder is driven by
//! repeatedly calling [`std::io::Write::write`] on an [`XzStream<W>`]. It only
//! buffers one LZMA2 chunk (≤ 64 KiB packed/unpacked) at a time and emits
//! decompressed output as the LZMA dictionary wraps, giving bounded memory
//! usage regardless of the input file size.

use crate::decode::lzbuffer::{LzBuffer, LzCircularBuffer};
use crate::decode::lzma::{DecoderState, LzmaProperties};
use crate::decode::rangecoder::RangeDecoder;
use crate::error::{Error, Result};
use crate::xz::crc::{CRC32, CRC64};
use crate::xz::footer::XZ_MAGIC_FOOTER;
use crate::xz::header::XZ_MAGIC;
use crate::xz::{CheckMethod, StreamFlags};
use byteorder::{BigEndian, ByteOrder, LittleEndian};
use std::fmt;
use std::io::{self, Cursor, Write};

const STREAM_HEADER_LEN: usize = 12;
const STREAM_FOOTER_LEN: usize = 12;
const DEFAULT_DICT_SIZE: usize = 8 * 1024 * 1024;

/// A push-based streaming decoder for `.xz` data.
///
/// Feed compressed bytes via the [`std::io::Write`] implementation; decompressed
/// bytes are written to the provided sink as soon as they become available.
/// Call [`XzStream::finish`] once all input has been pushed to validate the
/// stream footer and recover the sink.
pub struct XzStream<W: Write> {
    inner: Option<Inner<W>>,
}

impl<W: Write> fmt::Debug for XzStream<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("XzStream").finish()
    }
}

impl<W: Write> XzStream<W> {
    /// Create a new streaming decoder that writes decompressed bytes to `sink`.
    pub fn new(sink: W) -> Self {
        Self {
            inner: Some(Inner::StreamHeader {
                sink,
                buf: SmallBuf::new(),
            }),
        }
    }

    /// Consume the stream and recover the sink, validating that the input
    /// ended at a stream footer.
    pub fn finish(mut self) -> Result<W> {
        match self.inner.take() {
            Some(Inner::Done(w)) => Ok(w),
            Some(Inner::Failed) => Err(Error::XzError(
                "stream decoder is in a failed state".to_string(),
            )),
            _ => Err(Error::XzError(
                "truncated XZ stream: footer not reached".to_string(),
            )),
        }
    }

    /// Return a mutable reference to the sink so callers can drain produced
    /// bytes between [`std::io::Write::write`] calls.
    ///
    /// Returns `None` if the stream is in a failed state.
    pub fn get_sink_mut(&mut self) -> Option<&mut W> {
        match self.inner.as_mut()? {
            Inner::StreamHeader { sink, .. } => Some(sink),
            Inner::BlockOrIndex { sink, .. } => Some(sink),
            Inner::BlockHeader { sink, .. } => Some(sink),
            Inner::Block(bs) => Some(bs.accum.get_output_mut().inner_mut()),
            Inner::BlockTail { sink, .. } => Some(sink),
            Inner::IndexAndFooter { sink, .. } => Some(sink),
            Inner::Done(sink) => Some(sink),
            Inner::Failed => None,
        }
    }
}

impl<W: Write> Write for XzStream<W> {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let total = buf.len();
        while !buf.is_empty() {
            let inner = match self.inner.take() {
                Some(inner) => inner,
                None => return Err(io::Error::new(io::ErrorKind::Other, "XzStream poisoned")),
            };
            let (next, consumed) = match step(inner, buf) {
                Ok(v) => v,
                Err(e) => {
                    self.inner = Some(Inner::Failed);
                    return Err(io::Error::new(io::ErrorKind::InvalidData, e));
                }
            };
            self.inner = Some(next);
            if consumed == 0 {
                // Stream is in a terminal Done state; reject trailing bytes.
                if matches!(self.inner, Some(Inner::Done(_))) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unexpected data after XZ footer",
                    ));
                }
                // Otherwise: state requested more input but none consumed — bug.
                break;
            }
            buf = &buf[consumed..];
        }
        Ok(total)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

enum Inner<W: Write> {
    /// Reading the 12-byte stream header.
    StreamHeader {
        sink: W,
        buf: SmallBuf<STREAM_HEADER_LEN>,
    },
    /// Reading the 1-byte that distinguishes block (>0) from index (==0).
    BlockOrIndex {
        sink: W,
        check_method: CheckMethod,
        stream_flags: StreamFlags,
        records: Vec<Record>,
    },
    /// Reading the rest of a block header (`header_size*4-1` bytes) and CRC32.
    BlockHeader {
        sink: W,
        check_method: CheckMethod,
        stream_flags: StreamFlags,
        records: Vec<Record>,
        header_size_byte: u8,
        // body = (header_size_byte*4 - 1) bytes followed by 4 CRC32 bytes.
        body: Vec<u8>,
        want: usize,
    },
    /// Streaming LZMA2 payload of a block.
    Block(Box<BlockState<W>>),
    /// After block payload: optional zero padding then block check.
    BlockTail {
        sink: W,
        check_method: CheckMethod,
        stream_flags: StreamFlags,
        records: Vec<Record>,
        block_in_consumed: u64,
        unpacked_size: u64,
        header_size_bytes: u64,
        // Sub-phase encoded in fields below
        padding_remaining: usize,
        check_buf: Vec<u8>,
        check_want: usize,
        expected_check32: Option<u32>,
        expected_check64: Option<u64>,
    },
    /// Reading the index (after a 0 header-size byte) and stream footer.
    /// Buffers the rest of the stream — index size is bounded by the number
    /// of records (each record is up to 18 bytes of varint).
    IndexAndFooter {
        sink: W,
        stream_flags: StreamFlags,
        records: Vec<Record>,
        buf: Vec<u8>,
    },
    /// All done; sink can be recovered via [`XzStream::finish`].
    Done(W),
    /// Unrecoverable failure.
    Failed,
}

#[derive(Debug)]
struct Record {
    unpadded_size: u64,
    unpacked_size: u64,
}

/// Small fixed-capacity byte buffer used to collect short, fixed-size headers.
struct SmallBuf<const N: usize> {
    data: [u8; N],
    len: usize,
}

impl<const N: usize> SmallBuf<N> {
    fn new() -> Self {
        Self {
            data: [0; N],
            len: 0,
        }
    }
    fn fill(&mut self, input: &[u8]) -> usize {
        let want = N - self.len;
        let take = want.min(input.len());
        self.data[self.len..self.len + take].copy_from_slice(&input[..take]);
        self.len += take;
        take
    }
    fn is_full(&self) -> bool {
        self.len == N
    }
    fn as_slice(&self) -> &[u8] {
        &self.data[..self.len]
    }
}

struct BlockState<W: Write> {
    accum: LzCircularBuffer<TeeSink<W>>,
    lzma: DecoderState,
    lzma_initialized: bool,
    sub: LzmaSub,
    check_method: CheckMethod,
    stream_flags: StreamFlags,
    records: Vec<Record>,
    block_in_consumed: u64,
    header_size_bytes: u64,
    expected_packed: Option<u64>,
    expected_unpacked: Option<u64>,
    lzma2_packed: u64,
    lzma2_unpacked: u64,
}

enum LzmaSub {
    ChunkStart,
    UncompHeader {
        reset_dict: bool,
        buf: SmallBuf<2>,
    },
    UncompData {
        remaining: usize,
    },
    LzmaHeader {
        status: u8,
        buf: SmallBuf<5>,
        need: usize,
    },
    LzmaData {
        packed_size: usize,
        unpacked_size: u64,
        buf: Vec<u8>,
        reset_dict: bool,
        reset_state: bool,
        new_props: Option<LzmaProperties>,
    },
    EndOfStream,
}

/// Wraps a sink to forward writes and update a CRC32/CRC64 digest.
struct TeeSink<W: Write> {
    inner: W,
    crc32: crc::Digest<'static, u32>,
    crc64: crc::Digest<'static, u64>,
    method: CheckMethod,
    written: u64,
}

impl<W: Write> TeeSink<W> {
    fn new(inner: W, method: CheckMethod) -> Self {
        Self {
            inner,
            crc32: CRC32.digest(),
            crc64: CRC64.digest(),
            method,
            written: 0,
        }
    }
    fn into_parts(self) -> (W, u32, u64, u64) {
        let crc32 = self.crc32.finalize();
        let crc64 = self.crc64.finalize();
        (self.inner, crc32, crc64, self.written)
    }
    fn inner_mut(&mut self) -> &mut W {
        &mut self.inner
    }
}

impl<W: Write> Write for TeeSink<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write_all(buf)?;
        match self.method {
            CheckMethod::Crc32 => self.crc32.update(buf),
            CheckMethod::Crc64 => self.crc64.update(buf),
            _ => {}
        }
        self.written += buf.len() as u64;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn step<W: Write>(state: Inner<W>, input: &[u8]) -> Result<(Inner<W>, usize)> {
    match state {
        Inner::StreamHeader { sink, mut buf } => {
            let n = buf.fill(input);
            if !buf.is_full() {
                return Ok((Inner::StreamHeader { sink, buf }, n));
            }
            let raw = buf.as_slice();
            if &raw[..6] != XZ_MAGIC {
                return Err(Error::XzError(format!(
                    "Invalid XZ magic, expected {:?}",
                    XZ_MAGIC
                )));
            }
            let flags_field = BigEndian::read_u16(&raw[6..8]);
            let crc_actual = LittleEndian::read_u32(&raw[8..12]);
            let mut d = CRC32.digest();
            d.update(&raw[6..8]);
            let crc_calc = d.finalize();
            if crc_calc != crc_actual {
                return Err(Error::XzError(format!(
                    "Invalid header CRC32: expected 0x{:08x} but got 0x{:08x}",
                    crc_actual, crc_calc
                )));
            }
            let stream_flags = StreamFlags::parse(flags_field)?;
            Ok((
                Inner::BlockOrIndex {
                    sink,
                    check_method: stream_flags.check_method,
                    stream_flags,
                    records: Vec::new(),
                },
                n,
            ))
        }

        Inner::BlockOrIndex {
            sink,
            check_method,
            stream_flags,
            records,
        } => {
            if input.is_empty() {
                return Ok((
                    Inner::BlockOrIndex {
                        sink,
                        check_method,
                        stream_flags,
                        records,
                    },
                    0,
                ));
            }
            let byte = input[0];
            if byte == 0 {
                // Start of index. Buffer the rest of the stream (index + footer)
                // until we see the footer magic.
                Ok((
                    Inner::IndexAndFooter {
                        sink,
                        stream_flags,
                        records,
                        buf: vec![0u8], // index header byte
                    },
                    1,
                ))
            } else {
                Ok((
                    Inner::BlockHeader {
                        sink,
                        check_method,
                        stream_flags,
                        records,
                        header_size_byte: byte,
                        body: Vec::new(),
                        want: (byte as usize) * 4 - 1 + 4, // body + CRC32
                    },
                    1,
                ))
            }
        }

        Inner::BlockHeader {
            sink,
            check_method,
            stream_flags,
            records,
            header_size_byte,
            mut body,
            want,
        } => {
            let take = (want - body.len()).min(input.len());
            body.extend_from_slice(&input[..take]);
            if body.len() < want {
                return Ok((
                    Inner::BlockHeader {
                        sink,
                        check_method,
                        stream_flags,
                        records,
                        header_size_byte,
                        body,
                        want,
                    },
                    take,
                ));
            }
            let body_len = (header_size_byte as usize) * 4 - 1;
            let header_body = &body[..body_len];
            let crc_actual = LittleEndian::read_u32(&body[body_len..body_len + 4]);
            let mut d = CRC32.digest();
            d.update(&[header_size_byte]);
            d.update(header_body);
            let crc_calc = d.finalize();
            if crc_calc != crc_actual {
                return Err(Error::XzError(format!(
                    "Invalid block header CRC32: expected 0x{:08x} but got 0x{:08x}",
                    crc_actual, crc_calc
                )));
            }
            let parsed = parse_block_header(header_body)?;
            // Build the block state.
            let tee = TeeSink::new(sink, check_method);
            let accum = LzCircularBuffer::from_stream(tee, parsed.dict_size, usize::MAX);
            let lzma = DecoderState::new(
                LzmaProperties {
                    lc: 0,
                    lp: 0,
                    pb: 0,
                },
                None,
            );
            let block_state = BlockState {
                accum,
                lzma,
                lzma_initialized: false,
                sub: LzmaSub::ChunkStart,
                check_method,
                stream_flags,
                records,
                block_in_consumed: 0,
                header_size_bytes: (header_size_byte as u64 + 1) * 4,
                expected_packed: parsed.packed_size,
                expected_unpacked: parsed.unpacked_size,
                lzma2_packed: 0,
                lzma2_unpacked: 0,
            };
            Ok((Inner::Block(Box::new(block_state)), take))
        }

        Inner::Block(mut bs) => {
            let consumed = step_block(&mut bs, input)?;
            // If the LZMA2 stream finished, transition to BlockTail.
            if matches!(bs.sub, LzmaSub::EndOfStream) {
                // Validate packed/unpacked sizes if known.
                if let Some(expected) = bs.expected_packed {
                    if bs.lzma2_packed != expected {
                        return Err(Error::XzError(format!(
                            "Invalid compressed size: expected {} but got {}",
                            expected, bs.lzma2_packed
                        )));
                    }
                }
                if let Some(expected) = bs.expected_unpacked {
                    if bs.lzma2_unpacked != expected {
                        return Err(Error::XzError(format!(
                            "Invalid decompressed size: expected {} but got {}",
                            expected, bs.lzma2_unpacked
                        )));
                    }
                }
                let header_size_bytes = bs.header_size_bytes;
                let block_in_consumed = bs.block_in_consumed;
                let unpacked_size = bs.lzma2_unpacked;
                let check_method = bs.check_method;
                let stream_flags = bs.stream_flags;
                let records = std::mem::take(&mut bs.records);
                // Flush the circular buffer to recover the sink + checks.
                let tee = bs
                    .accum
                    .finish()
                    .map_err(|e| Error::XzError(format!("sink flush failed: {}", e)))?;
                let (sink, crc32, crc64, _written) = tee.into_parts();
                // padding: count includes header_size_bytes + block_in_consumed.
                let count = header_size_bytes + block_in_consumed;
                let padding_remaining = ((count ^ 0x03).wrapping_add(1) & 0x03) as usize;
                let (check_want, expected_check32, expected_check64) = match check_method {
                    CheckMethod::None => (0usize, None, None),
                    CheckMethod::Crc32 => (4, Some(crc32), None),
                    CheckMethod::Crc64 => (8, None, Some(crc64)),
                    CheckMethod::Sha256 => {
                        return Err(Error::XzError(
                            "Unsupported SHA-256 checksum (not yet implemented)".to_string(),
                        ));
                    }
                };
                Ok((
                    Inner::BlockTail {
                        sink,
                        check_method,
                        stream_flags,
                        records,
                        block_in_consumed,
                        unpacked_size,
                        header_size_bytes,
                        padding_remaining,
                        check_buf: Vec::with_capacity(check_want),
                        check_want,
                        expected_check32,
                        expected_check64,
                    },
                    consumed,
                ))
            } else {
                Ok((Inner::Block(bs), consumed))
            }
        }

        Inner::BlockTail {
            sink,
            check_method,
            stream_flags,
            mut records,
            block_in_consumed,
            unpacked_size,
            header_size_bytes,
            mut padding_remaining,
            mut check_buf,
            check_want,
            expected_check32,
            expected_check64,
        } => {
            let mut used = 0;
            // Consume padding zeros first.
            while padding_remaining > 0 && used < input.len() {
                if input[used] != 0 {
                    return Err(Error::XzError(
                        "Invalid block padding, must be null bytes".to_string(),
                    ));
                }
                used += 1;
                padding_remaining -= 1;
            }
            if padding_remaining > 0 {
                return Ok((
                    Inner::BlockTail {
                        sink,
                        check_method,
                        stream_flags,
                        records,
                        block_in_consumed,
                        unpacked_size,
                        header_size_bytes,
                        padding_remaining,
                        check_buf,
                        check_want,
                        expected_check32,
                        expected_check64,
                    },
                    used,
                ));
            }
            // Then the check field.
            let need = check_want - check_buf.len();
            let take = need.min(input.len() - used);
            check_buf.extend_from_slice(&input[used..used + take]);
            used += take;
            if check_buf.len() < check_want {
                return Ok((
                    Inner::BlockTail {
                        sink,
                        check_method,
                        stream_flags,
                        records,
                        block_in_consumed,
                        unpacked_size,
                        header_size_bytes,
                        padding_remaining,
                        check_buf,
                        check_want,
                        expected_check32,
                        expected_check64,
                    },
                    used,
                ));
            }
            match check_method {
                CheckMethod::None => {}
                CheckMethod::Crc32 => {
                    let got = LittleEndian::read_u32(&check_buf);
                    if let Some(exp) = expected_check32 {
                        if got != exp {
                            return Err(Error::XzError(format!(
                                "Invalid block CRC32, expected 0x{:08x} but got 0x{:08x}",
                                exp, got
                            )));
                        }
                    }
                }
                CheckMethod::Crc64 => {
                    let got = LittleEndian::read_u64(&check_buf);
                    if let Some(exp) = expected_check64 {
                        if got != exp {
                            return Err(Error::XzError(format!(
                                "Invalid block CRC64, expected 0x{:016x} but got 0x{:016x}",
                                exp, got
                            )));
                        }
                    }
                }
                CheckMethod::Sha256 => unreachable!(),
            }
            // Build the index record. unpadded_size = header + lzma2 + check
            // (per spec: header_size_bytes + block_in_consumed + check_size).
            let unpadded_size = header_size_bytes + block_in_consumed + check_want as u64;
            records.push(Record {
                unpadded_size,
                unpacked_size,
            });
            Ok((
                Inner::BlockOrIndex {
                    sink,
                    check_method,
                    stream_flags,
                    records,
                },
                used,
            ))
        }

        Inner::IndexAndFooter {
            sink,
            stream_flags,
            records,
            mut buf,
        } => {
            // Greedy: keep absorbing until we can validate index + footer.
            // The footer is exactly 12 bytes and ends with magic XZ_MAGIC_FOOTER.
            buf.extend_from_slice(input);
            let consumed = input.len();
            // We need at least: index (variable) + footer (12 bytes).
            // Try to parse: index = 1 header byte (already in buf[0]==0)
            //               + multibyte num_records
            //               + 2*num_records multibyte fields
            //               + 0..3 padding bytes
            //               + 4 CRC32
            //             + footer (12)
            match try_parse_index_and_footer(&buf, &records, stream_flags) {
                Ok(true) => Ok((Inner::Done(sink), consumed)),
                Ok(false) => Ok((
                    Inner::IndexAndFooter {
                        sink,
                        stream_flags,
                        records,
                        buf,
                    },
                    consumed,
                )),
                Err(e) => Err(e),
            }
        }

        Inner::Done(sink) => Ok((Inner::Done(sink), 0)),
        Inner::Failed => Err(Error::XzError("stream poisoned".to_string())),
    }
}

fn step_block<W: Write>(bs: &mut BlockState<W>, input: &[u8]) -> Result<usize> {
    let mut used = 0;
    while used < input.len() {
        let rest = &input[used..];
        match &mut bs.sub {
            LzmaSub::ChunkStart => {
                let status = rest[0];
                used += 1;
                bs.block_in_consumed += 1;
                bs.lzma2_packed += 1;
                if status == 0 {
                    bs.sub = LzmaSub::EndOfStream;
                    return Ok(used);
                } else if status == 1 {
                    bs.sub = LzmaSub::UncompHeader {
                        reset_dict: true,
                        buf: SmallBuf::new(),
                    };
                } else if status == 2 {
                    bs.sub = LzmaSub::UncompHeader {
                        reset_dict: false,
                        buf: SmallBuf::new(),
                    };
                } else if status & 0x80 != 0 {
                    let (reset_dict, reset_state, reset_props) = match (status >> 5) & 0x3 {
                        0 => (false, false, false),
                        1 => (false, true, false),
                        2 => (false, true, true),
                        3 => (true, true, true),
                        _ => unreachable!(),
                    };
                    let need = if reset_props { 5 } else { 4 };
                    bs.sub = LzmaSub::LzmaHeader {
                        status,
                        buf: SmallBuf::new(),
                        need,
                    };
                    // Stash reset bits inside status via re-derivation below.
                    let _ = (reset_dict, reset_state);
                } else {
                    return Err(Error::LzmaError(format!(
                        "LZMA2 invalid status {}, must be 0, 1, 2 or >= 128",
                        status
                    )));
                }
            }
            LzmaSub::UncompHeader { reset_dict, buf } => {
                let n = buf.fill(rest);
                used += n;
                bs.block_in_consumed += n as u64;
                bs.lzma2_packed += n as u64;
                if !buf.is_full() {
                    return Ok(used);
                }
                let raw = BigEndian::read_u16(buf.as_slice());
                let unpacked_size = (raw as usize) + 1;
                if *reset_dict {
                    // Reset by flushing the existing dictionary.
                    bs.accum
                        .reset()
                        .map_err(|e| Error::LzmaError(format!("LZMA2 dict reset failed: {}", e)))?;
                    bs.lzma_initialized = false;
                }
                bs.sub = LzmaSub::UncompData {
                    remaining: unpacked_size,
                };
            }
            LzmaSub::UncompData { remaining } => {
                let take = (*remaining).min(rest.len());
                // Append bytes literally and update unpacked count.
                for b in &rest[..take] {
                    bs.accum.append_literal(*b)?;
                }
                used += take;
                bs.block_in_consumed += take as u64;
                bs.lzma2_packed += take as u64;
                bs.lzma2_unpacked += take as u64;
                *remaining -= take;
                if *remaining == 0 {
                    bs.sub = LzmaSub::ChunkStart;
                }
            }
            LzmaSub::LzmaHeader { status, buf, need } => {
                let want = *need - buf.len;
                let take = want.min(rest.len());
                buf.data[buf.len..buf.len + take].copy_from_slice(&rest[..take]);
                buf.len += take;
                used += take;
                bs.block_in_consumed += take as u64;
                bs.lzma2_packed += take as u64;
                if buf.len < *need {
                    return Ok(used);
                }
                let bytes = &buf.data[..*need];
                let unpacked_raw = BigEndian::read_u16(&bytes[0..2]);
                let unpacked_size = ((((*status & 0x1F) as u64) << 16) | (unpacked_raw as u64)) + 1;
                let packed_raw = BigEndian::read_u16(&bytes[2..4]);
                let packed_size = (packed_raw as usize) + 1;
                let (reset_dict, reset_state, reset_props) = match (*status >> 5) & 0x3 {
                    0 => (false, false, false),
                    1 => (false, true, false),
                    2 => (false, true, true),
                    3 => (true, true, true),
                    _ => unreachable!(),
                };
                let new_props = if reset_props {
                    let props = bytes[4];
                    let mut pb = props as u32;
                    if pb >= 225 {
                        return Err(Error::LzmaError(format!(
                            "LZMA2 invalid properties: {} must be < 225",
                            pb
                        )));
                    }
                    let lc = pb % 9;
                    pb /= 9;
                    let lp = pb % 5;
                    pb /= 5;
                    if lc + lp > 4 {
                        return Err(Error::LzmaError(format!(
                            "LZMA2 invalid properties: lc + lp ({} + {}) must be <= 4",
                            lc, lp
                        )));
                    }
                    Some(LzmaProperties { lc, lp, pb })
                } else {
                    None
                };
                let _ = reset_state;
                bs.sub = LzmaSub::LzmaData {
                    packed_size,
                    unpacked_size,
                    buf: Vec::with_capacity(packed_size),
                    reset_dict,
                    reset_state: (*status >> 5) & 0x3 != 0,
                    new_props,
                };
            }
            LzmaSub::LzmaData {
                packed_size,
                unpacked_size,
                buf,
                reset_dict,
                reset_state,
                new_props,
            } => {
                let need = *packed_size - buf.len();
                let take = need.min(rest.len());
                buf.extend_from_slice(&rest[..take]);
                used += take;
                bs.block_in_consumed += take as u64;
                bs.lzma2_packed += take as u64;
                if buf.len() < *packed_size {
                    return Ok(used);
                }
                // Have a full LZMA2 chunk; decode it.
                if *reset_dict {
                    bs.accum
                        .reset()
                        .map_err(|e| Error::LzmaError(format!("LZMA2 dict reset failed: {}", e)))?;
                    bs.lzma_initialized = false;
                }
                if *reset_state {
                    let props = new_props.unwrap_or(bs.lzma.lzma_props);
                    bs.lzma.reset_state(props);
                    bs.lzma_initialized = true;
                } else if !bs.lzma_initialized {
                    return Err(Error::LzmaError(
                        "LZMA2 first chunk must reset state and props".to_string(),
                    ));
                }
                bs.lzma
                    .set_unpacked_size(Some(*unpacked_size + bs.accum.len()));
                let chunk = std::mem::take(buf);
                let mut cursor = Cursor::new(chunk);
                let mut rc = RangeDecoder::new(&mut cursor)
                    .map_err(|e| Error::LzmaError(format!("LZMA input too short: {}", e)))?;
                bs.lzma.process(&mut bs.accum, &mut rc)?;
                bs.lzma2_unpacked += *unpacked_size;
                bs.sub = LzmaSub::ChunkStart;
            }
            LzmaSub::EndOfStream => return Ok(used),
        }
    }
    Ok(used)
}

struct ParsedBlockHeader {
    packed_size: Option<u64>,
    unpacked_size: Option<u64>,
    dict_size: usize,
}

fn parse_block_header(body: &[u8]) -> Result<ParsedBlockHeader> {
    let mut cursor = Cursor::new(body);
    let flags = read_u8(&mut cursor)?;
    let num_filters = (flags & 0x03) + 1;
    let reserved = flags & 0x3C;
    let has_packed_size = flags & 0x40 != 0;
    let has_unpacked_size = flags & 0x80 != 0;
    if reserved != 0 {
        return Err(Error::XzError(format!(
            "Invalid block flags {}, reserved bits (mask 0x3C) must be zero",
            flags
        )));
    }
    let packed_size = if has_packed_size {
        Some(read_multibyte(&mut cursor)?)
    } else {
        None
    };
    let unpacked_size = if has_unpacked_size {
        Some(read_multibyte(&mut cursor)?)
    } else {
        None
    };
    let mut dict_size = DEFAULT_DICT_SIZE;
    for i in 0..num_filters {
        let filter_id = read_multibyte(&mut cursor)?;
        let prop_size = read_multibyte(&mut cursor)? as usize;
        let mut props = vec![0u8; prop_size];
        let pos = cursor.position() as usize;
        if pos + prop_size > body.len() {
            return Err(Error::XzError(
                "Truncated filter properties in block header".to_string(),
            ));
        }
        props.copy_from_slice(&body[pos..pos + prop_size]);
        cursor.set_position((pos + prop_size) as u64);
        if filter_id != 0x21 {
            return Err(Error::XzError(format!("Unknown filter id {}", filter_id)));
        }
        if i + 1 != num_filters {
            return Err(Error::XzError("LZMA2 must be the last filter".to_string()));
        }
        if props.len() != 1 {
            return Err(Error::XzError(format!(
                "Invalid LZMA2 filter properties length: {}",
                props.len()
            )));
        }
        let p = props[0];
        if p > 40 {
            return Err(Error::XzError(format!(
                "Invalid LZMA2 dictionary size byte: {}",
                p
            )));
        }
        dict_size = if p == 40 {
            u32::MAX as usize
        } else {
            let bits = (p & 0x1) as u32;
            let shift = (p >> 1) as u32 + 11;
            ((2u64 | bits as u64) << shift) as usize
        };
    }
    // Verify trailing padding is null bytes.
    let pos = cursor.position() as usize;
    for &b in &body[pos..] {
        if b != 0 {
            return Err(Error::XzError(
                "Invalid block header padding, must be null bytes".to_string(),
            ));
        }
    }
    Ok(ParsedBlockHeader {
        packed_size,
        unpacked_size,
        dict_size,
    })
}

fn try_parse_index_and_footer(
    buf: &[u8],
    records: &[Record],
    stream_flags: StreamFlags,
) -> Result<bool> {
    // Index: 1 header byte (0x00), CRC32 covers from header byte through last
    // padding byte (excluding the trailing 4 CRC bytes).
    let mut cursor = Cursor::new(buf);
    // header byte
    let hdr = read_u8(&mut cursor)?;
    if hdr != 0 {
        return Err(Error::XzError(format!(
            "Expected index header byte 0, got {}",
            hdr
        )));
    }
    let num_records = match read_multibyte_opt(&mut cursor) {
        Some(Ok(v)) => v,
        Some(Err(e)) => return Err(e),
        None => return Ok(false),
    };
    if num_records != records.len() as u64 {
        return Err(Error::XzError(format!(
            "Expected {} records but got {} records",
            num_records,
            records.len()
        )));
    }
    for (i, record) in records.iter().enumerate() {
        let unp = match read_multibyte_opt(&mut cursor) {
            Some(Ok(v)) => v,
            Some(Err(e)) => return Err(e),
            None => return Ok(false),
        };
        if unp != record.unpadded_size {
            return Err(Error::XzError(format!(
                "Invalid index for record {}: unpadded size ({}) does not match index ({})",
                i, record.unpadded_size, unp
            )));
        }
        let up = match read_multibyte_opt(&mut cursor) {
            Some(Ok(v)) => v,
            Some(Err(e)) => return Err(e),
            None => return Ok(false),
        };
        if up != record.unpacked_size {
            return Err(Error::XzError(format!(
                "Invalid index for record {}: unpacked size ({}) does not match index ({})",
                i, record.unpacked_size, up
            )));
        }
    }
    let after_records = cursor.position() as usize;
    let padding_size = (((after_records as u64) ^ 0x03).wrapping_add(1) & 0x03) as usize;
    let index_end = after_records + padding_size + 4;
    if buf.len() < index_end + STREAM_FOOTER_LEN {
        return Ok(false);
    }
    // Validate padding
    for &b in &buf[after_records..after_records + padding_size] {
        if b != 0 {
            return Err(Error::XzError(
                "Invalid index padding, must be null bytes".to_string(),
            ));
        }
    }
    let idx_crc = LittleEndian::read_u32(&buf[after_records + padding_size..index_end]);
    let mut d = CRC32.digest();
    d.update(&buf[..after_records + padding_size]);
    let calc = d.finalize();
    if calc != idx_crc {
        return Err(Error::XzError(format!(
            "Invalid index CRC32: expected 0x{:08x} but got 0x{:08x}",
            idx_crc, calc
        )));
    }
    // Footer (12 bytes): CRC32(4) | backward_size(4) | stream_flags(2) | magic(2)
    let footer = &buf[index_end..index_end + STREAM_FOOTER_LEN];
    let footer_crc = LittleEndian::read_u32(&footer[0..4]);
    let backward_size = LittleEndian::read_u32(&footer[4..8]);
    let footer_flags = BigEndian::read_u16(&footer[8..10]);
    let footer_magic = &footer[10..12];
    let index_size = after_records + padding_size + 4; // header byte..end-of-crc
    if (index_size as u32) != (backward_size + 1) << 2 {
        return Err(Error::XzError(format!(
            "Invalid index size: expected {} but got {}",
            (backward_size + 1) << 2,
            index_size
        )));
    }
    let mut d = CRC32.digest();
    d.update(&footer[4..10]);
    let calc = d.finalize();
    if calc != footer_crc {
        return Err(Error::XzError(format!(
            "Invalid footer CRC32: expected 0x{:08x} but got 0x{:08x}",
            footer_crc, calc
        )));
    }
    let footer_stream_flags = StreamFlags::parse(footer_flags)?;
    if footer_stream_flags != stream_flags {
        return Err(Error::XzError(format!(
            "Flags in header ({:?}) does not match footer ({:?})",
            stream_flags, footer_stream_flags
        )));
    }
    if footer_magic != XZ_MAGIC_FOOTER {
        return Err(Error::XzError(format!(
            "Invalid footer magic, expected {:?}",
            XZ_MAGIC_FOOTER
        )));
    }
    if buf.len() != index_end + STREAM_FOOTER_LEN {
        return Err(Error::XzError(
            "Unexpected data after last XZ block".to_string(),
        ));
    }
    Ok(true)
}

fn read_u8(c: &mut Cursor<&[u8]>) -> Result<u8> {
    let pos = c.position() as usize;
    let buf = c.get_ref();
    if pos >= buf.len() {
        return Err(Error::XzError("unexpected end of block header".to_string()));
    }
    let b = buf[pos];
    c.set_position((pos + 1) as u64);
    Ok(b)
}

fn read_multibyte(c: &mut Cursor<&[u8]>) -> Result<u64> {
    let mut result: u64 = 0;
    for i in 0..9u32 {
        let b = read_u8(c)?;
        result |= ((b & 0x7F) as u64) << (i * 7);
        if b & 0x80 == 0 {
            return Ok(result);
        }
    }
    Err(Error::XzError("multibyte integer too long".to_string()))
}

/// Returns None if the buffer is too short to read a complete multibyte int.
fn read_multibyte_opt(c: &mut Cursor<&[u8]>) -> Option<Result<u64>> {
    let start = c.position();
    let mut result: u64 = 0;
    for i in 0..9u32 {
        let pos = c.position() as usize;
        let buf = c.get_ref();
        if pos >= buf.len() {
            c.set_position(start);
            return None;
        }
        let b = buf[pos];
        c.set_position((pos + 1) as u64);
        result |= ((b & 0x7F) as u64) << (i * 7);
        if b & 0x80 == 0 {
            return Some(Ok(result));
        }
    }
    Some(Err(Error::XzError(
        "multibyte integer too long".to_string(),
    )))
}
