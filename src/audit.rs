//! Bounded, resumable, chunk-safe ingestion of concatenated JSON records.
//!
//! The regular entry points in this crate ([`crate::to_tape`],
//! [`crate::Deserializer::from_slice`], ...) require the whole document to be
//! present in one contiguous, mutable buffer. An audit service that receives a
//! high density stream over the network cannot use them directly: a chunk can
//! land in the middle of a string, an escape sequence or a multi-byte UTF-8
//! sequence, and naively retrying a chunk either delivers a record twice or
//! skips it.
//!
//! [`AuditReader`] solves this with a small state machine that is fed arbitrary
//! byte slices through [`AuditReader::push`]. Complete top-level JSON values are
//! located by a scanner that tracks string state, escape parity, nesting depth,
//! top-level scalars and partial UTF-8 sequences, then each completed record is
//! handed to the exact same stage-1/stage-2 engine as the one-shot entry
//! points. Because of that reuse, the field order, numeric values and the
//! position of the first error are identical to parsing the same bytes in one
//! go.
//!
//! # Bounds and recovery
//!
//! * Memory is bounded by [`AuditReader::with_max_record_size`]: only the
//!   not-yet-delivered tail is retained, and the working buffers amortize to a
//!   fixed size. A whole document is never accumulated in memory.
//! * [`AuditReader::checkpoint`] captures a deterministic position after every
//!   delivered record. [`AuditReader::cancel`] restores one; feeding the stream
//!   again resumes without duplicating or losing a record.
//! * A syntax error is reported with its absolute byte index inside the logical
//!   stream. The reader stays usable: the bytes before the failing record stay
//!   checkpointed, the caller can [`AuditReader::skip_record`] or replace it and
//!   continue.
//!
//! # Example
//!
//! ```
//! use simd_json::audit::AuditReader;
//!
//! let mut reader = AuditReader::new();
//! // Chunks may cut anywhere - even inside a string or a UTF-8 sequence.
//! let mut delivered = Vec::new();
//! for chunk in [&b"{\"a\":1"[..], b"}{\"b\":2", b"}", b" {\"c\":3}"].into_iter() {
//!     reader.push(chunk).unwrap();
//!     while let Some(record) = reader.try_next().unwrap() {
//!         delivered.push(record.encode());
//!     }
//! }
//! reader.finish().unwrap();
//! assert_eq!(
//!     delivered,
//!     vec![
//!         "{\"a\":1}".to_string(),
//!         "{\"b\":2}".to_string(),
//!         "{\"c\":3}".to_string()
//!     ]
//! );
//! ```

use value_trait::base::Writable;

use crate::Buffers;
use crate::Error;
use crate::ErrorType;
use crate::Result;
use crate::Tape;

/// Default cap for a single record and the retained carry buffer: 1 MiB.
pub const DEFAULT_MAX_RECORD_SIZE: usize = 1 << 20;

/// Layout of the logical stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StreamFormat {
    /// Any amount of JSON whitespace separates records, e.g.
    /// `{"a":1}{"b":2}` or newline-delimited JSON (NDJSON).
    #[default]
    Concatenated,
    /// Exactly one JSON document for the whole stream. Bytes after it surface
    /// as [`ErrorType::TrailingData`].
    SingleDocument,
}

/// A deterministic resume position inside a stream.
///
/// A checkpoint only ever points at a record boundary, so restoring it can
/// neither repeat nor skip a delivered record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Checkpoint {
    /// Bytes of the logical stream already consumed at this position. Stored
    /// as `u64` for a stable representation; the parser itself bounds
    /// individual documents to 4 GiB.
    stream_offset: u64,
    /// Records already delivered at this position.
    records: u64,
}

impl Checkpoint {
    /// Absolute byte offset of the logical stream this checkpoint points at.
    #[must_use]
    pub fn stream_offset(&self) -> u64 {
        self.stream_offset
    }

    /// Number of records delivered before this checkpoint.
    #[must_use]
    pub fn records_delivered(&self) -> u64 {
        self.records
    }
}

/// Internal view of a checkpoint with native-width offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Position {
    stream_offset: usize,
    records: u64,
}

impl From<Position> for Checkpoint {
    fn from(pos: Position) -> Self {
        Self {
            stream_offset: pos.stream_offset as u64,
            records: pos.records,
        }
    }
}

impl Checkpoint {
    fn to_position(self) -> Position {
        Position {
            stream_offset: usize::try_from(self.stream_offset)
                .expect("checkpoint offset fits the platform pointer width"),
            records: self.records,
        }
    }
}

/// Streaming UTF-8 validator implemented after the WHATWG encoding standard.
///
/// The one-shot parser validates whole documents through `simdutf8`; validating
/// per record would reject a legal multi-byte sequence that happens to be split
/// across chunks. This validator keeps the in-progress sequence state instead,
/// so its verdict on the reassembled stream matches validating the bytes all at
/// once, while an invalid sequence is reported at the first bad byte.
#[derive(Clone, Copy, Debug, Default)]
struct Utf8State {
    /// Bytes still required to finish the current multi-byte sequence.
    need: u8,
    /// Lower bound on the next continuation byte, per WHATWG state.
    lower: u8,
    /// Upper bound on the next continuation byte, per WHATWG state.
    upper: u8,
}

impl Utf8State {
    fn reset(&mut self) {
        self.need = 0;
        self.lower = 0x80;
        self.upper = 0xBF;
    }

    /// Feeds one byte; returns `Err(())` at the first byte that cannot start or
    /// continue a legal UTF-8 sequence.
    fn update(&mut self, byte: u8) -> std::result::Result<(), ()> {
        if self.need != 0 {
            if !(self.lower..=self.upper).contains(&byte) {
                self.reset();
                return Err(());
            }
            self.need -= 1;
            self.lower = 0x80;
            self.upper = 0xBF;
            return Ok(());
        }
        match byte {
            0x00..=0x7F => Ok(()),
            0xC2..=0xDF => {
                // Two-byte sequence: the single continuation uses the default
                // range; reset explicitly because an earlier 3/4-byte lead may
                // have narrowed it.
                self.need = 1;
                self.lower = 0x80;
                self.upper = 0xBF;
                Ok(())
            }
            0xE0..=0xEF => {
                self.need = 2;
                self.lower = if byte == 0xE0 { 0xA0 } else { 0x80 };
                self.upper = if byte == 0xED { 0x9F } else { 0xBF };
                Ok(())
            }
            0xF0..=0xF4 => {
                self.need = 3;
                self.lower = if byte == 0xF0 { 0x90 } else { 0x80 };
                self.upper = if byte == 0xF4 { 0x8F } else { 0xBF };
                Ok(())
            }
            // Continuation byte without a lead, or an illegal lead byte.
            _ => Err(()),
        }
    }

    fn is_at_boundary(self) -> bool {
        self.need == 0
    }
}

/// Scanner state that must survive chunk boundaries.
#[derive(Clone, Copy, Debug, Default)]
struct ScannerState {
    /// Brace/bracket nesting depth of the value currently being scanned.
    depth: u32,
    /// Inside a `"..."` string, with the opening quote already consumed.
    in_string: bool,
    /// Run of backslashes immediately before the current position inside a
    /// string has odd length, so the next byte is escaped.
    odd_backslash: bool,
    /// Positioned inside a bare top-level scalar (`true`, `false`, `null` or a
    /// number). Only meaningful while `depth == 0` and not inside a string.
    scalar: bool,
}

/// Chunk-safe, allocation-free JSON boundary scanner and UTF-8 validator.
///
/// It only tracks what is required to find the ends of top-level values; full
/// validation (everything inside strings and numbers, separators, keywords) is
/// left to the regular parser, so its notion of a boundary matches the
/// parser's notion of a document.
///
/// A scanner consumes each byte exactly once. `scan` therefore takes the
/// not-yet-scanned suffix and appends every boundary it finds to the caller's
/// queue.
#[derive(Clone, Copy, Debug, Default)]
struct Scanner {
    state: ScannerState,
    utf8: Utf8State,
}

impl Scanner {
    fn new() -> Self {
        Self::default()
    }

    /// Consumes `bytes` once, updating string/escape/depth/UTF-8 state and
    /// appending the suffix-local end index of every completed top-level value
    /// to `ends`.
    ///
    /// # Errors
    ///
    /// Fails with [`ErrorType::InvalidUtf8`] at the first byte that is not part
    /// of a legal UTF-8 sequence, and with [`ErrorType::Syntax`] on an
    /// unescaped ASCII control byte inside a string - the same case stage 1 of
    /// the regular parser rejects.
    fn scan(&mut self, bytes: &[u8], ends: &mut Vec<usize>) -> Result<()> {
        for (i, &b) in bytes.iter().enumerate() {
            self.utf8
                .update(b)
                .map_err(|()| Error::new(i, None, ErrorType::InvalidUtf8))?;

            if self.state.in_string {
                match b {
                    b'"' if !self.state.odd_backslash => {
                        self.state.in_string = false;
                        if self.state.depth == 0 {
                            // A top-level string is a complete value.
                            self.state.scalar = false;
                            ends.push(i + 1);
                        }
                    }
                    b'\\' => self.state.odd_backslash = !self.state.odd_backslash,
                    0x00..=0x1F => {
                        return Err(Error::new(i, None, ErrorType::Syntax));
                    }
                    _ => self.state.odd_backslash = false,
                }
                continue;
            }

            // Outside strings.
            if b.is_ascii_whitespace() {
                if self.state.scalar {
                    // Whitespace terminates a bare top-level scalar.
                    self.state.scalar = false;
                    ends.push(i);
                }
                // Whitespace inside or between containers is irrelevant.
                continue;
            }

            match b {
                b'"' => {
                    self.state.in_string = true;
                    self.state.odd_backslash = false;
                }
                b'{' | b'[' => {
                    self.state.depth = self.state.depth.checked_add(1).ok_or_else(|| {
                        Error::new(i, None, ErrorType::DepthLimitExceeded)
                    })?;
                    self.state.scalar = false;
                }
                b'}' | b']' => {
                    self.state.depth = self
                        .state
                        .depth
                        .checked_sub(1)
                        .ok_or_else(|| Error::new(i, Some(b as char), ErrorType::Syntax))?;
                    if self.state.depth == 0 {
                        ends.push(i + 1);
                    }
                }
                b',' | b':' => {
                    if self.state.scalar {
                        // The scalar ended before the separator; the parser
                        // rejects whatever follows, but the boundary itself is
                        // well defined.
                        self.state.scalar = false;
                        ends.push(i);
                    }
                }
                _ if self.state.depth == 0 => {
                    // Start or continuation of a bare top-level scalar; the
                    // parser validates the actual characters.
                    self.state.scalar = true;
                }
                _ => {}
            }
        }
        // A bare scalar with no terminator might still be continued by the next
        // chunk (e.g. "tr" followed by "ue"), so only `finish` can decide it is
        // complete; containers and strings carry their own terminators.
        Ok(())
    }

    /// Whether the scanner sits between records (no open value, complete
    /// UTF-8 sequence).
    fn is_at_boundary(self) -> bool {
        self.state.depth == 0
            && !self.state.in_string
            && !self.state.scalar
            && self.utf8.is_at_boundary()
    }
}

/// One parsed record plus its position in the logical stream.
///
/// The record owns the bytes the tape borrows, so it is fully detached from the
/// reader and can outlive it. Hand it back through
/// [`AuditReader::reclaim`] when done to reuse its byte and tape allocations for
/// the next record; dropping it simply frees them.
#[derive(Debug)]
pub struct AuditRecord {
    /// Working bytes the tape borrows; retained only to own the allocation.
    #[allow(dead_code)]
    scratch: Vec<u8>,
    tape: Tape<'static>,
    stream_offset: usize,
    index: u64,
}

impl AuditRecord {
    /// The parsed record as a [`Tape`].
    #[must_use]
    pub fn tape(&self) -> &Tape<'_> {
        &self.tape
    }

    /// Encodes the record back to canonical JSON, convenient for audit sinks
    /// that persist exactly what was parsed.
    #[must_use]
    pub fn encode(&self) -> String {
        self.tape.as_value().encode()
    }

    /// Absolute byte offset of this record's first byte in the logical stream.
    #[must_use]
    pub fn stream_offset(&self) -> u64 {
        self.stream_offset as u64
    }

    /// Zero-based ordinal of this record in the stream.
    #[must_use]
    pub fn record_index(&self) -> u64 {
        self.index
    }
}

/// Streaming, bounded and resumable reader for concatenated JSON records.
///
/// See the [module documentation](self) for the guarantees and the usage
/// pattern.
pub struct AuditReader {
    /// Bytes of in-progress and not-yet-delivered records.
    buffer: Vec<u8>,
    /// Prefix of `buffer` already consumed by the stateful scanner; the scanner
    /// sees each byte exactly once.
    scan_pos: usize,
    /// Buffer-relative end indices of records the scanner found but the reader
    /// has not delivered yet. Sorted, and all `>= scan_pos` at insertion.
    ends: Vec<usize>,
    /// Scratch holding the bytes of the record currently being parsed; the
    /// returned [`AuditRecord`] owns it, and [`Self::reclaim`] returns it.
    parse_buf: Vec<u8>,
    /// Scanner positioned at `buffer[scan_pos..]`.
    scanner: Scanner,
    /// Reusable stage-1/stage-2 buffers.
    buffers: Buffers,
    /// Reusable tape allocation, reset between records.
    tape: Option<Tape<'static>>,
    /// Largest record / carry buffer the reader will grow to.
    max_record_size: usize,
    format: StreamFormat,
    /// Checkpoint of everything already delivered or skipped.
    committed: Position,
    /// Set once [`AuditReader::finish`] has observed a clean end of stream.
    finished: bool,
}

impl std::fmt::Debug for AuditReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Every field is represented, either directly or through a summary for
        // the working allocations whose types do not implement `Debug`.
        f.debug_struct("AuditReader")
            .field("buffer", &self.buffer)
            .field("scan_pos", &self.scan_pos)
            .field("ends", &self.ends)
            .field("parse_buf_len", &self.parse_buf.len())
            .field("scanner", &self.scanner)
            .field("buffers", &BuffersDebug(&self.buffers))
            .field("tape_len", &self.tape.as_ref().map_or(0, |t| t.0.len()))
            .field("max_record_size", &self.max_record_size)
            .field("format", &self.format)
            .field("committed", &self.committed)
            .field("finished", &self.finished)
            .finish()
    }
}

/// Debug adapter exposing the observable capacity of the parser's reusable
/// buffers, whose own type does not implement `Debug`.
struct BuffersDebug<'a>(&'a Buffers);

impl std::fmt::Debug for BuffersDebug<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffers")
            .field("structural_indexes", &self.0.structural_indexes().len())
            .finish()
    }
}

impl Default for AuditReader {
    fn default() -> Self {
        Self::new()
    }
}

impl AuditReader {
    /// Creates a reader with [`DEFAULT_MAX_RECORD_SIZE`] and
    /// [`StreamFormat::Concatenated`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_record_size(DEFAULT_MAX_RECORD_SIZE)
    }

    /// Creates a reader that rejects any record (or retained tail) larger than
    /// `max_record_size` bytes.
    #[must_use]
    pub fn with_max_record_size(max_record_size: usize) -> Self {
        Self {
            buffer: Vec::with_capacity(max_record_size.min(4096)),
            scan_pos: 0,
            ends: Vec::new(),
            parse_buf: Vec::with_capacity(256),
            scanner: Scanner::new(),
            buffers: Buffers::new(4096),
            tape: Some(Tape::null()),
            max_record_size,
            format: StreamFormat::default(),
            committed: Position::default(),
            finished: false,
        }
    }

    /// Sets the expected stream layout. The format is fixed for the lifetime of
    /// the stream and should be configured before the first [`Self::push`].
    #[must_use]
    pub fn with_format(mut self, format: StreamFormat) -> Self {
        self.format = format;
        self
    }

    /// Bytes currently retained while waiting for the next record boundary.
    #[must_use]
    pub fn buffered_len(&self) -> usize {
        self.buffer.len()
    }

    /// Checkpoint of the last delivered record, the position a later
    /// [`Self::cancel`] returns to.
    #[must_use]
    pub fn checkpoint(&self) -> Checkpoint {
        self.committed.into()
    }

    /// Records delivered so far.
    #[must_use]
    pub fn records_delivered(&self) -> u64 {
        self.committed.records
    }

    /// Appends a chunk of the logical stream.
    ///
    /// Chunks may split strings, escape sequences and UTF-8 sequences
    /// arbitrarily; boundary detection resumes from the scanner state carried
    /// over from the previous chunk.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorType::Overflow`] if the retained tail would exceed the
    /// configured record size.
    pub fn push(&mut self, chunk: &[u8]) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        if self
            .buffer
            .len()
            .checked_add(chunk.len())
            .is_some_and(|total| total > self.max_record_size)
        {
            return Err(Error::generic(ErrorType::Overflow));
        }
        self.buffer.extend_from_slice(chunk);
        Ok(())
    }

    /// Runs the scanner over every not-yet-scanned retained byte, translating
    /// suffix-local boundaries into buffer-relative indices.
    fn scan_pending(&mut self) -> Result<()> {
        if self.scan_pos >= self.buffer.len() {
            return Ok(());
        }
        let suffix_start = self.scan_pos;
        let base_offset = self.committed.stream_offset + suffix_start;
        let mut local_ends: Vec<usize> = Vec::new();
        if let Err(err) = self.scanner.scan(&self.buffer[suffix_start..], &mut local_ends) {
            return Err(Error::new(
                base_offset + err.index(),
                err.character(),
                clone_error_type(err.error()),
            ));
        }
        self.scan_pos = self.buffer.len();
        self.ends.extend(local_ends.into_iter().map(|end| suffix_start + end));
        Ok(())
    }

    /// Parses and returns the next complete record, or `Ok(None)` when the
    /// current buffer only holds a partial one.
    ///
    /// On success the record's bytes are released and the checkpoint advances
    /// past it, so a later [`Self::cancel`] resumes after the record instead of
    /// re-delivering it.
    ///
    /// # Errors
    ///
    /// Returns the first UTF-8 or parse error at its absolute byte index in the
    /// logical stream. The reader stays usable and the bytes before the failing
    /// record remain checkpointed; see [`Self::skip_record`].
    pub fn try_next(&mut self) -> Result<Option<AuditRecord>> {
        self.scan_pending()?;

        let Some(local_end) = self.ends.first().copied() else {
            return Ok(None);
        };

        if self.format == StreamFormat::SingleDocument && self.committed.records != 0 {
            let absolute = self.committed.stream_offset + local_end;
            return Err(Error::new(absolute, None, ErrorType::TrailingData));
        }

        let record_offset = self.committed.stream_offset;
        let record_index = self.committed.records;

        // Move the record into its own working buffer. The returned record owns
        // this allocation, so the tape's borrow is tied to the record rather
        // than to `&mut self`; `reclaim` hands both allocations back.
        let mut scratch = std::mem::take(&mut self.parse_buf);
        scratch.clear();
        scratch.extend_from_slice(&self.buffer[..local_end]);

        let mut tape = self.tape.take().unwrap_or_else(Tape::null);
        if let Err(err) = crate::fill_tape(&mut scratch, &mut self.buffers, &mut tape) {
            self.tape = Some(tape.reset());
            self.parse_buf = scratch;
            let absolute = record_offset + err.index();
            // Re-create the same variant; ErrorType does not implement Clone
            // because the Io variant carries an io::Error, which parsing never
            // produces.
            return Err(Error::new(
                absolute,
                err.character(),
                clone_error_type(err.error()),
            ));
        }

        // Commit: the record bytes leave the carry buffer and the checkpoint
        // advances past them, so cancellation resumes after this record. The
        // queued boundaries and the scan cursor shift by the drained amount.
        self.buffer.drain(..local_end);
        self.scan_pos -= local_end;
        self.ends.remove(0);
        for end in &mut self.ends {
            *end -= local_end;
        }
        self.committed.stream_offset += local_end;
        self.committed.records += 1;

        // SAFETY: the tape borrows `scratch`, which moves into the same record
        // and is neither moved nor mutated while the record lives. The borrow
        // therefore ends no earlier than the tape's.
        let tape: Tape<'static> = unsafe { std::mem::transmute::<Tape<'_>, Tape<'static>>(tape) };
        Ok(Some(AuditRecord {
            scratch,
            tape,
            stream_offset: record_offset,
            index: record_index,
        }))
    }

    /// Reclaims the byte and tape allocations of a consumed record so the next
    /// [`Self::try_next`] reuses them instead of allocating fresh ones.
    pub fn reclaim(&mut self, record: AuditRecord) {
        self.tape = Some(record.tape.reset());
        self.parse_buf = record.scratch;
    }

    /// Drains the bytes of the record that just failed and re-synchronizes at
    /// its structural boundary.
    ///
    /// After [`Self::try_next`] returned an error, this advances the checkpoint
    /// past the offending bytes so ingestion can continue with the next record.
    /// Returns `false` and retains everything if no boundary is available yet,
    /// i.e. more chunks are required.
    #[must_use]
    pub fn skip_record(&mut self) -> bool {
        // A parse failure means the scanner already located the record; its end
        // is the queued boundary. A scanner-level failure leaves the queue empty,
        // in which case run the scanner once more to attempt resynchronization.
        if self.ends.is_empty() && self.scan_pending().is_err() {
            return false;
        }
        let Some(local_end) = self.ends.first().copied() else {
            return false;
        };
        self.buffer.drain(..local_end);
        self.scan_pos -= local_end;
        self.ends.remove(0);
        for end in &mut self.ends {
            *end -= local_end;
        }
        self.committed.stream_offset += local_end;
        true
    }

    /// Declares the stream complete.
    ///
    /// A bare top-level scalar with no trailing whitespace is finalized here,
    /// since the scanner cannot distinguish it from a scalar continued in the
    /// next chunk while more input is expected.
    ///
    /// # Errors
    ///
    /// [`ErrorType::Eof`] if bytes of an unfinished record remain (an
    /// unterminated string, an open container or a split UTF-8 sequence).
    pub fn finish(&mut self) -> Result<()> {
        self.scan_pending()?;

        // Deliver every record the scanner already terminated.
        while !self.ends.is_empty() {
            let record = self.try_next()?;
            if let Some(record) = record {
                self.reclaim(record);
            }
        }

        if self.buffer.iter().all(u8::is_ascii_whitespace) {
            if !self.scanner.is_at_boundary() && !self.buffer.is_empty() {
                return Err(Error::new(
                    self.committed.stream_offset,
                    None,
                    ErrorType::Eof,
                ));
            }
            self.committed.stream_offset += self.buffer.len();
            self.buffer.clear();
            self.scan_pos = 0;
            self.finished = true;
            return Ok(());
        }

        // A dangling bare scalar (depth zero, no open string, complete UTF-8)
        // is a valid final record; the parser still validates its characters.
        let s = &self.scanner.state;
        let dangling = s.depth == 0
            && !s.in_string
            && s.scalar
            && self.scanner.utf8.is_at_boundary();
        if !dangling {
            return Err(Error::new(
                self.committed.stream_offset,
                None,
                ErrorType::Eof,
            ));
        }

        let len = self.buffer.len();
        let record_offset = self.committed.stream_offset;
        let mut scratch = std::mem::take(&mut self.parse_buf);
        scratch.clear();
        scratch.extend_from_slice(&self.buffer);

        let mut tape = self.tape.take().unwrap_or_else(Tape::null);
        if let Err(err) = crate::fill_tape(&mut scratch, &mut self.buffers, &mut tape) {
            self.tape = Some(tape.reset());
            self.parse_buf = scratch;
            return Err(Error::new(
                record_offset + err.index(),
                err.character(),
                clone_error_type(err.error()),
            ));
        }

        self.tape = Some(tape.reset());
        self.parse_buf = scratch;
        self.buffer.clear();
        self.scan_pos = 0;
        self.committed.stream_offset += len;
        self.committed.records += 1;
        self.scanner = Scanner::new();
        self.finished = true;
        Ok(())
    }

    /// Restores a previously taken [`Checkpoint`], discarding every retained
    /// byte and all scanner state past it.
    ///
    /// This is the cancellation path: after `cancel`, re-pushing the stream
    /// from the checkpoint resumes delivery without repeating records already
    /// committed before it. Retained bytes that had already been delivered are
    /// gone, so the caller replays them from its own source starting at
    /// [`Checkpoint::stream_offset`].
    pub fn cancel(&mut self, checkpoint: Checkpoint) {
        let position = checkpoint.to_position();
        debug_assert!(position.stream_offset <= self.committed.stream_offset);
        self.buffer.clear();
        self.scan_pos = 0;
        self.ends.clear();
        self.scanner = Scanner::new();
        self.committed = position;
        self.finished = false;
    }
}

/// Produces a value of the same [`ErrorType`] variant as `ty`.
fn clone_error_type(ty: &ErrorType) -> ErrorType {
    match ty {
        ErrorType::Unexpected(a, b) => ErrorType::Unexpected(*a, *b),
        ErrorType::InputTooLarge => ErrorType::InputTooLarge,
        ErrorType::InsufficientPadding => ErrorType::InsufficientPadding,
        ErrorType::BadKeyType => ErrorType::BadKeyType,
        ErrorType::ExpectedArray => ErrorType::ExpectedArray,
        ErrorType::ExpectedArrayComma => ErrorType::ExpectedArrayComma,
        ErrorType::ExpectedBoolean => ErrorType::ExpectedBoolean,
        ErrorType::ExpectedEnum => ErrorType::ExpectedEnum,
        ErrorType::ExpectedFloat => ErrorType::ExpectedFloat,
        ErrorType::ExpectedInteger => ErrorType::ExpectedInteger,
        ErrorType::ExpectedMap => ErrorType::ExpectedMap,
        ErrorType::ExpectedObjectColon => ErrorType::ExpectedObjectColon,
        ErrorType::ExpectedMapComma => ErrorType::ExpectedMapComma,
        ErrorType::ExpectedMapEnd => ErrorType::ExpectedMapEnd,
        ErrorType::ExpectedNull => ErrorType::ExpectedNull,
        ErrorType::ExpectedTrue => ErrorType::ExpectedTrue,
        ErrorType::ExpectedFalse => ErrorType::ExpectedFalse,
        ErrorType::ExpectedNumber => ErrorType::ExpectedNumber,
        ErrorType::ExpectedSigned => ErrorType::ExpectedSigned,
        ErrorType::ExpectedString => ErrorType::ExpectedString,
        ErrorType::ExpectedUnsigned => ErrorType::ExpectedUnsigned,
        ErrorType::InternalError => ErrorType::InternalError,
        ErrorType::InvalidEscape => ErrorType::InvalidEscape,
        ErrorType::InvalidExponent => ErrorType::InvalidExponent,
        ErrorType::InvalidNumber => ErrorType::InvalidNumber,
        ErrorType::InvalidUtf8 => ErrorType::InvalidUtf8,
        ErrorType::InvalidUnicodeEscape => ErrorType::InvalidUnicodeEscape,
        ErrorType::InvalidUnicodeCodepoint => ErrorType::InvalidUnicodeCodepoint,
        ErrorType::KeyMustBeAString => ErrorType::KeyMustBeAString,
        ErrorType::NoStructure => ErrorType::NoStructure,
        ErrorType::Parser => ErrorType::Parser,
        ErrorType::Eof => ErrorType::Eof,
        ErrorType::Serde(s) => ErrorType::Serde(s.clone()),
        ErrorType::Syntax => ErrorType::Syntax,
        ErrorType::TrailingData => ErrorType::TrailingData,
        ErrorType::UnexpectedCharacter => ErrorType::UnexpectedCharacter,
        ErrorType::UnterminatedString => ErrorType::UnterminatedString,
        ErrorType::ExpectedArrayContent => ErrorType::ExpectedArrayContent,
        ErrorType::ExpectedObjectContent => ErrorType::ExpectedObjectContent,
        ErrorType::ExpectedObjectKey => ErrorType::ExpectedObjectKey,
        ErrorType::Overflow => ErrorType::Overflow,
        ErrorType::DepthLimitExceeded => ErrorType::DepthLimitExceeded,
        ErrorType::SimdUnsupported => ErrorType::SimdUnsupported,
        ErrorType::Io(e) => ErrorType::Io(std::io::Error::from(e.kind())),
    }
}
