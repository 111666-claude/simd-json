//! Per-document error isolation and continued reading for streams that pack
//! several JSON roots into one byte buffer (for example NDJSON log streams).
//!
//! The one-shot entry points of this crate ([`crate::to_owned_value`] and
//! [`crate::to_borrowed_value`]) parse exactly one document from the whole
//! slice: feeding them a buffer with several roots makes the parser fail at the
//! first root's closing structure, and one corrupt document therefore takes
//! every following document down with it. This module adds the missing stream
//! layer on top of those unchanged entry points:
//!
//! * the buffer is split into **document frames** before parsing;
//! * every frame is parsed independently with the ordinary single-document
//!   entry point, so a good frame produces exactly the same value and the same
//!   underlying [`Error`] as a standalone read of its bytes;
//! * a failed frame is reported as a [`DocError`] attached to its
//!   [`DocOutcome`] instead of aborting the stream, and the reader advances to
//!   the next frame — the bad document can only affect itself;
//! * all per-document parser state (tapes, string buffers, key tables) is
//!   created fresh for every frame, so a later document can never reuse keys or
//!   scratch state left by a failed one;
//! * [`Checkpoint`] records the boundary after the last delivered document; a
//!   new reader [`restore`](LogStream::restore)s that checkpoint and continues
//!   from the next complete document without repeating confirmed results.
//!
//! Two parsing entries are provided and share the same framing and position
//! machinery, so they always agree on document order and the first error
//! position:
//!
//! * [`LogStream`] / [`read_owned`] yields lifetime-free [`OwnedValue`]s;
//! * [`BorrowedLogStream`] / [`read_borrowed`] yields zero-allocation-for-strings
//!   [`BorrowedValue`]s borrowing the input buffer.
//!
//! # Framing
//!
//! [`Framing::Auto`] (the default) uses line framing whenever the stream
//! contains a line feed — the usual shape of a log stream, where every message
//! is one line and a truncated or malformed line is naturally delimited by the
//! newline — and falls back to a JSON-aware boundary scan for concatenated
//! roots such as `{"a":1}{"b":2}`. [`Framing::Lines`] and
//! [`Framing::Boundaries`] select the strategies explicitly.
//!
//! # Error positions
//!
//! The byte index carried by the underlying [`Error`] is the coordinate of the
//! chosen SIMD string parser and is relative to the scanned string in some
//! escape paths (and differs between the AVX2/SSE and native implementations).
//! [`DocError::position`] is the stable, document-relative offset of the first
//! defect computed by this module's own grammar scan — the start of an offending
//! escape for escape/unicode errors, the cut point for truncation — while
//! [`DocError::raw_index`] preserves the exact index returned by the unchanged
//! one-shot parser. [`DocError::absolute_position`] adds the frame's offset in
//! the whole stream.
//!
//! # Example
//!
//! ```
//! use simd_json::logstream::{read_owned, DocOutcome};
//!
//! let mut stream = b"{\"id\":1}\n{\"id\":2,\"bad\":\"\\q\"}\n{\"id\":3}\n".to_vec();
//! let outcomes = read_owned(&mut stream);
//! assert_eq!(outcomes.len(), 3);
//! assert!(outcomes[0].result.is_ok());
//! assert!(outcomes[1].result.is_err());
//! assert!(outcomes[2].result.is_ok());
//! // The offending `\q` backslash is at offset 15 inside the second line.
//! assert_eq!(outcomes[1].error().unwrap().position, 15);
//! ```

use std::fmt;
use std::slice;

use crate::{BorrowedValue, Error, ErrorType, OwnedValue, to_borrowed_value, to_owned_value};

#[cfg(feature = "serde_impl")]
use crate::from_slice as serde_from_slice;
#[cfg(feature = "serde_impl")]
use serde::de::DeserializeOwned;

/// Selects how a stream buffer is divided into document frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Framing {
    /// Detect the framing from the bytes: line framing when the buffer
    /// contains a line feed, otherwise JSON-boundary scanning.
    #[default]
    Auto,
    /// One document per line, delimited by `\n` (a trailing `\r` is accepted
    /// as part of the line's whitespace). Empty and whitespace-only lines are
    /// skipped and do not consume an ordinal.
    Lines,
    /// Split concatenated or whitespace-separated roots with a JSON-aware scan
    /// that tracks strings, escapes and bracket nesting.
    Boundaries,
}

impl Framing {
    /// Resolves [`Framing::Auto`] against the concrete input bytes.
    fn resolve(self, input: &[u8]) -> Framing {
        match self {
            Framing::Auto => {
                if input.contains(&b'\n') {
                    Framing::Lines
                } else {
                    Framing::Boundaries
                }
            }
            other => other,
        }
    }
}

/// A deterministic resume position inside a [`LogStream`] or
/// [`BorrowedLogStream`].
///
/// A checkpoint is the boundary immediately after the last document that was
/// handed to the consumer. Restoring it on a fresh reader continues with the
/// next document; documents before the checkpoint are never yielded again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    /// Ordinal of the next document that will be yielded (the number of
    /// documents already processed and confirmed).
    pub ordinal: usize,
    /// Byte offset in the original stream at which the next framing pass
    /// starts.
    pub offset: usize,
}

impl Checkpoint {
    /// Creates a checkpoint for the given ordinal and stream offset.
    #[must_use]
    pub fn new(ordinal: usize, offset: usize) -> Self {
        Self { ordinal, offset }
    }
}

/// One framed document's outcome in stream order.
///
/// The ordinal counts every non-empty frame, including frames that failed to
/// parse, so the sequence of [`DocOutcome`]s has exactly one entry per document
/// slot of the fixed stream and stays aligned with an independent manifest.
#[derive(Debug)]
pub struct DocOutcome<V> {
    /// Zero-based document ordinal in the stream.
    pub ordinal: usize,
    /// Start offset of the frame in the stream (the first byte of the line or
    /// root, including any leading whitespace).
    pub start: usize,
    /// Exclusive end offset of the frame in the stream.
    pub end: usize,
    /// The parsed value for a valid document, or the isolated per-document
    /// error.
    pub result: Result<V, DocError>,
}

impl<V> DocOutcome<V> {
    fn ok(ordinal: usize, frame: Frame, value: V) -> Self {
        Self {
            ordinal,
            start: frame.start,
            end: frame.end,
            result: Ok(value),
        }
    }

    fn err(ordinal: usize, frame: Frame, error: DocError) -> Self {
        Self {
            ordinal,
            start: frame.start,
            end: frame.end,
            result: Err(error),
        }
    }

    /// Returns the parsed value when this document was valid.
    #[must_use]
    pub fn value(&self) -> Option<&V> {
        self.result.as_ref().ok()
    }

    /// Returns the isolated error when this document was invalid.
    #[must_use]
    pub fn error(&self) -> Option<&DocError> {
        self.result.as_ref().err()
    }

    /// Consumes the outcome and returns the parsed value or the error.
    ///
    /// # Errors
    ///
    /// Returns [`DocError`] when the document frame failed to parse; the error
    /// carries the isolated document coordinates and the underlying parser
    /// error. The error type intentionally wraps the fairly large crate
    /// [`Error`] so that callers retain the exact one-shot diagnostic.
    #[allow(clippy::result_large_err)]
    pub fn into_result(self) -> Result<V, DocError> {
        self.result
    }

    /// Returns `true` when the document parsed successfully.
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.result.is_ok()
    }

    /// Returns `true` when the document failed in isolation.
    #[must_use]
    pub fn is_err(&self) -> bool {
        self.result.is_err()
    }
}

/// The error of a single document, fully isolated from its neighbours.
///
/// The stream never aborts on this error: the reader advances to the next frame
/// and every field here describes only the failed document.
#[derive(Debug)]
pub struct DocError {
    /// Zero-based ordinal of the failed document.
    pub ordinal: usize,
    /// Start offset of the failed frame in the stream.
    pub start: usize,
    /// Exclusive end offset of the failed frame in the stream.
    pub end: usize,
    /// Stable first-error offset relative to the start of the document frame.
    ///
    /// For an invalid escape or unicode escape this is the offset of the
    /// offending backslash; for truncation (an unterminated string or
    /// unclosed container) it is the frame length, i.e. the cut point.
    pub position: usize,
    /// Stable first-error offset relative to the start of the whole stream
    /// (`start + position`).
    pub absolute_position: usize,
    /// Error classification reported by the unchanged one-shot parser.
    pub kind: ErrorType,
    /// Character reported by the one-shot parser alongside the error, if any.
    pub character: Option<char>,
    /// The exact error returned by the single-document entry point.
    raw: Error,
}

impl DocError {
    /// Builds an isolated document error.
    ///
    /// `lexical_position` is the stable first-defect offset located on the
    /// pristine frame before the parser rewrote it; when the lexical scan has
    /// no precise location (for example a purely structural failure), the raw
    /// parser index is used as the fallback coordinate.
    fn new(ordinal: usize, frame: Frame, lexical_position: Option<usize>, raw: Error) -> Self {
        let document_len = frame.end - frame.start;
        let position = lexical_position.unwrap_or_else(|| raw.index().min(document_len));
        let absolute_position = frame.start.checked_add(position).unwrap_or(frame.start);
        let kind = raw.error().clone_kind();
        let character = raw.character();
        Self {
            ordinal,
            start: frame.start,
            end: frame.end,
            position,
            absolute_position,
            kind,
            character,
            raw,
        }
    }

    /// The exact [`Error`] produced by parsing this frame with the ordinary
    /// single-document entry point.
    #[must_use]
    pub fn raw_error(&self) -> &Error {
        &self.raw
    }

    /// The byte index carried by the raw one-shot error.
    ///
    /// Its coordinate convention depends on the active SIMD string parser (see
    /// the module docs); [`Self::position`] is the stable cross-entry,
    /// cross-platform position to compare against an independent manifest.
    #[must_use]
    pub fn raw_index(&self) -> usize {
        self.raw.index()
    }
}

impl fmt::Display for DocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "document #{} (stream bytes {}..{}) failed with {:?} at document offset {} \
             (stream offset {}); raw parser error: {}",
            self.ordinal,
            self.start,
            self.end,
            self.kind,
            self.position,
            self.absolute_position,
            self.raw
        )
    }
}

impl std::error::Error for DocError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.raw)
    }
}

/// A document frame located inside the stream buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Frame {
    start: usize,
    end: usize,
}

/// Shared framing/cursor state used by both value entries.
struct Engine<'a> {
    input: &'a mut [u8],
    cursor: usize,
    ordinal: usize,
    mode: Framing,
}

impl<'a> Engine<'a> {
    fn new(input: &'a mut [u8], framing: Framing) -> Self {
        let mode = framing.resolve(input);
        Self {
            input,
            cursor: 0,
            ordinal: 0,
            mode,
        }
    }

    fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            ordinal: self.ordinal,
            offset: self.cursor,
        }
    }

    fn restore(&mut self, checkpoint: Checkpoint) {
        self.cursor = checkpoint.offset.min(self.input.len());
        self.ordinal = checkpoint.ordinal;
    }

    /// Locates the next non-empty frame and advances the cursor past it.
    fn next_frame(&mut self) -> Option<Frame> {
        let len = self.input.len();
        loop {
            if self.cursor >= len {
                self.cursor = len;
                return None;
            }
            match self.mode {
                Framing::Lines => {
                    let line_start = self.cursor;
                    let mut nl = line_start;
                    while nl < len && self.input[nl] != b'\n' {
                        nl += 1;
                    }
                    let line_end = nl; // excludes the `\n`; a trailing `\r` is whitespace
                    let next = if nl < len { nl + 1 } else { len };
                    // A blank / whitespace-only line is not a document slot.
                    if self.input[line_start..line_end]
                        .iter()
                        .all(|b| matches!(b, b' ' | b'\t' | b'\r'))
                    {
                        self.cursor = next;
                        continue;
                    }
                    self.cursor = next;
                    return Some(Frame {
                        start: line_start,
                        end: line_end,
                    });
                }
                Framing::Boundaries | Framing::Auto => {
                    let mut p = self.cursor;
                    while p < len && is_whitespace(self.input[p]) {
                        p += 1;
                    }
                    if p >= len {
                        self.cursor = len;
                        return None;
                    }
                    let start = p;
                    let end = scan_root_end(self.input, start);
                    self.cursor = end;
                    return Some(Frame { start, end });
                }
            }
        }
    }
}

/// Stateful multi-document reader producing lifetime-free [`OwnedValue`]s.
///
/// This is the owned entry point of the stream isolation layer. It implements
/// [`Iterator`], yielding one [`DocOutcome`] per document slot; a corrupt
/// document is yielded as `Outcome::Err` and iteration continues with the next
/// frame.
///
/// The reader borrows the input buffer mutably for its lifetime; the yielded
/// owned values do not borrow it.
pub struct LogStream<'a> {
    engine: Engine<'a>,
}

impl<'a> LogStream<'a> {
    /// Opens a stream over `input` using [`Framing::Auto`].
    #[must_use]
    pub fn open(input: &'a mut [u8]) -> Self {
        Self::with_framing(input, Framing::Auto)
    }

    /// Opens a stream over `input` with an explicit framing strategy.
    #[must_use]
    pub fn with_framing(input: &'a mut [u8], framing: Framing) -> Self {
        Self {
            engine: Engine::new(input, framing),
        }
    }

    /// Returns the checkpoint at the current reader position (the boundary
    /// after the last document handed out).
    #[must_use]
    pub fn checkpoint(&self) -> Checkpoint {
        self.engine.checkpoint()
    }

    /// Restores a previously taken checkpoint, continuing from that boundary.
    ///
    /// Use this after cancellation or an early stop: build a fresh reader over
    /// the same buffer and call [`restore`](Self::restore) with the checkpoint
    /// of the last confirmed document. Documents before the checkpoint are not
    /// yielded again.
    pub fn restore(&mut self, checkpoint: Checkpoint) {
        self.engine.restore(checkpoint);
    }

    /// Builds a reader already positioned at `checkpoint`.
    #[must_use]
    pub fn from_checkpoint(input: &'a mut [u8], checkpoint: Checkpoint) -> Self {
        let mut stream = Self::open(input);
        stream.restore(checkpoint);
        stream
    }

    /// Yields the next document outcome, or `None` at the end of the stream.
    pub fn next_doc(&mut self) -> Option<DocOutcome<OwnedValue>> {
        let frame = self.engine.next_frame()?;
        let ordinal = self.engine.ordinal;
        self.engine.ordinal += 1;

        // Locate the stable first defect on the pristine frame: the parser
        // rewrites the slice in place while unescaping strings, which could
        // shift offsets of a later defect.
        let lexical_position = first_lexical_defect(&self.engine.input[frame.start..frame.end]);

        let span = &mut self.engine.input[frame.start..frame.end];
        let outcome = match to_owned_value(span) {
            Ok(value) => DocOutcome::ok(ordinal, frame, value),
            Err(raw) => {
                let error = DocError::new(ordinal, frame, lexical_position, raw);
                DocOutcome::err(ordinal, frame, error)
            }
        };
        Some(outcome)
    }
}

impl Iterator for LogStream<'_> {
    type Item = DocOutcome<OwnedValue>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_doc()
    }
}

impl std::iter::FusedIterator for LogStream<'_> {}

/// Stateful multi-document reader producing [`BorrowedValue`]s that borrow the
/// input buffer.
///
/// This is the borrowed entry point, with the same framing, ordering and error
/// positions as [`LogStream`]. Strings keep referencing the (in-place
/// unescaped) input bytes instead of allocating.
pub struct BorrowedLogStream<'a> {
    engine: Engine<'a>,
}

impl<'a> BorrowedLogStream<'a> {
    /// Opens a stream over `input` using [`Framing::Auto`].
    #[must_use]
    pub fn open(input: &'a mut [u8]) -> Self {
        Self::with_framing(input, Framing::Auto)
    }

    /// Opens a stream over `input` with an explicit framing strategy.
    #[must_use]
    pub fn with_framing(input: &'a mut [u8], framing: Framing) -> Self {
        Self {
            engine: Engine::new(input, framing),
        }
    }

    /// Returns the checkpoint at the current reader position.
    #[must_use]
    pub fn checkpoint(&self) -> Checkpoint {
        self.engine.checkpoint()
    }

    /// Restores a previously taken checkpoint.
    pub fn restore(&mut self, checkpoint: Checkpoint) {
        self.engine.restore(checkpoint);
    }

    /// Builds a reader already positioned at `checkpoint`.
    #[must_use]
    pub fn from_checkpoint(input: &'a mut [u8], checkpoint: Checkpoint) -> Self {
        let mut stream = Self::open(input);
        stream.restore(checkpoint);
        stream
    }

    /// Yields the next borrowed document outcome, or `None` at the end.
    pub fn next_doc(&mut self) -> Option<DocOutcome<BorrowedValue<'a>>> {
        let frame = self.engine.next_frame()?;
        let ordinal = self.engine.ordinal;
        self.engine.ordinal += 1;

        // Stable first-defect position on the pristine frame (see the owned
        // entry); computed before the parser rewrites the span.
        let lexical_position = first_lexical_defect(&self.engine.input[frame.start..frame.end]);

        // The frame is a disjoint range of the caller's buffer, which outlives
        // `'a`. The ordinary borrowed entry point performs in-place unescaping
        // through this mutable span; no other frame is accessed while the parse
        // runs. Manufacturing the `'a`-lived span from the base pointer is the
        // same raw-span pattern the parser itself uses for packed buffers.
        let base = self.engine.input.as_mut_ptr();
        let span =
            unsafe { slice::from_raw_parts_mut(base.add(frame.start), frame.end - frame.start) };
        let outcome = match to_borrowed_value(span) {
            Ok(value) => DocOutcome::ok(ordinal, frame, value),
            Err(raw) => {
                let error = DocError::new(ordinal, frame, lexical_position, raw);
                DocOutcome::err(ordinal, frame, error)
            }
        };
        Some(outcome)
    }
}

impl<'a> Iterator for BorrowedLogStream<'a> {
    type Item = DocOutcome<BorrowedValue<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_doc()
    }
}

impl std::iter::FusedIterator for BorrowedLogStream<'_> {}

/// Reads every document of `stream` through the owned entry point.
///
/// Returns one [`DocOutcome`] per frame in stream order; corrupt documents are
/// represented by `Err` outcomes and do not stop the scan.
#[must_use]
pub fn read_owned(stream: &mut [u8]) -> Vec<DocOutcome<OwnedValue>> {
    LogStream::open(stream).collect()
}

/// Reads every document of `stream` through the borrowed entry point.
///
/// All yielded values borrow `stream` and therefore share its lifetime.
#[must_use]
pub fn read_borrowed(stream: &mut [u8]) -> Vec<DocOutcome<BorrowedValue<'_>>> {
    BorrowedLogStream::open(stream).collect()
}

/// simdjson-`parse_many`-style alias for [`read_owned`].
#[must_use]
pub fn parse_many_owned(stream: &mut [u8]) -> Vec<DocOutcome<OwnedValue>> {
    read_owned(stream)
}

/// simdjson-`parse_many`-style alias for [`read_borrowed`].
#[must_use]
pub fn parse_many_borrowed(stream: &mut [u8]) -> Vec<DocOutcome<BorrowedValue<'_>>> {
    read_borrowed(stream)
}

/// Reads every document of `stream` directly into a serde type `T`.
///
/// This is the typed entry point: each frame is parsed with the unchanged
/// [`crate::serde::from_slice`] path, and a frame that fails is reported as a
/// [`DocError`] without affecting the others.
#[cfg(feature = "serde_impl")]
#[must_use]
pub fn read_typed<T: DeserializeOwned>(stream: &mut [u8]) -> Vec<DocOutcome<T>> {
    let mut engine = Engine::new(stream, Framing::Auto);
    let mut outcomes = Vec::new();
    while let Some(frame) = engine.next_frame() {
        let ordinal = engine.ordinal;
        engine.ordinal += 1;
        let lexical_position = first_lexical_defect(&engine.input[frame.start..frame.end]);
        let span = &mut engine.input[frame.start..frame.end];
        let outcome = match serde_from_slice::<T>(span) {
            Ok(value) => DocOutcome::ok(ordinal, frame, value),
            Err(raw) => {
                // `serde_from_slice` returns the crate [`Error`] type.
                let error = DocError::new(ordinal, frame, lexical_position, raw);
                DocOutcome::err(ordinal, frame, error)
            }
        };
        outcomes.push(outcome);
    }
    outcomes
}

fn is_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Returns the exclusive end offset of the single JSON root starting at `start`
/// inside `input` (which must have a non-whitespace byte at `start`).
///
/// The scan is string- and escape-aware and tracks bracket nesting so that
/// `}{` and `][` boundaries are found. An unclosed root (truncation) ends at
/// `input.len()`.
fn scan_root_end(input: &[u8], start: usize) -> usize {
    let len = input.len();
    let first = input[start];
    match first {
        b'"' => scan_string_end(input, start).unwrap_or(len),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut i = start;
            let mut in_string = false;
            while i < len {
                let b = input[i];
                if in_string {
                    match b {
                        b'\\' => {
                            // Skip the escaped byte (and the four hex digits of
                            // a `\u` sequence) so a quote hidden in an escape
                            // cannot close the string early.
                            i += 1;
                            if i < len {
                                i += 1; // escaped character
                            }
                            continue;
                        }
                        b'"' => in_string = false,
                        _ => {}
                    }
                } else {
                    match b {
                        b'"' => in_string = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return i + 1;
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            // Unbalanced / truncated container (or a string never closed).
            len
        }
        b'-' | b'0'..=b'9' | b't' | b'f' | b'n' => {
            let mut i = start;
            while i < len {
                let b = input[i];
                if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'+' | b'.') {
                    i += 1;
                } else {
                    break;
                }
            }
            i
        }
        _ => (start + 1).min(len),
    }
}

/// Returns the offset just after the closing quote of the string starting at
/// the opening quote `start`; `None` if the string is truncated.
fn scan_string_end(input: &[u8], start: usize) -> Option<usize> {
    let len = input.len();
    let mut i = start + 1;
    while i < len {
        let b = input[i];
        match b {
            b'\\' => {
                i += 1;
                if i < len {
                    i += 1; // skip the escaped character
                }
            }
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

/// Locates the first defect with a precise, ISA-independent byte position in
/// a pristine document frame: invalid UTF-8, a bad escape/unicode sequence, a
/// raw control character inside a string, or truncation (unterminated string /
/// unclosed container).
///
/// Returns the defect offset relative to the document start. For escape
/// defects this is the backslash; for truncation it is the document length.
/// Returns `None` when the frame is lexically balanced (purely structural
/// failures then fall back to the raw parser index).
fn first_lexical_defect(doc: &[u8]) -> Option<usize> {
    // Invalid UTF-8 has a precise validator coordinate.
    if let Err(utf8_err) = std::str::from_utf8(doc) {
        return Some(utf8_err.valid_up_to());
    }

    let len = doc.len();
    let mut i = 0;
    let mut stack: Vec<u8> = Vec::new();
    let mut in_string = false;

    while i < len {
        let b = doc[i];
        if in_string {
            if b == b'\\' {
                if i + 1 >= len {
                    // Truncated escape at the very end.
                    return Some(i);
                }
                let esc = doc[i + 1];
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        i += 2;
                    }
                    b'u' => {
                        // Returns the number of bytes consumed by the valid
                        // escape (12 when a high surrogate swallowed its paired
                        // low escape), or the defect offset.
                        match check_unicode_escape(doc, i) {
                            Ok(advance) => {
                                i += advance;
                            }
                            Err(defect) => return Some(defect),
                        }
                    }
                    _ => return Some(i), // invalid escape, anchored at the backslash
                }
            } else if b == b'"' {
                in_string = false;
                i += 1;
            } else if b < 0x20 {
                // Raw control character (e.g. a literal newline) inside a string.
                return Some(i);
            } else {
                i += 1;
            }
        } else {
            match b {
                b'"' => {
                    in_string = true;
                    i += 1;
                }
                b'{' | b'[' => {
                    stack.push(b);
                    i += 1;
                }
                b'}' | b']' => {
                    let expected = if b == b'}' { b'{' } else { b'[' };
                    if stack.last() == Some(&expected) {
                        stack.pop();
                    }
                    i += 1;
                }
                _ => i += 1,
            }
        }
    }

    if in_string || !stack.is_empty() {
        // Truncated document: the cut point is the end of the available bytes.
        return Some(len);
    }
    None
}

/// Validates a `\uXXXX` escape (and surrogate pairing) starting at backslash
/// `i`.
///
/// Returns `Ok(consumed)` with the number of bytes the escape occupies (6 for
/// a single `\uXXXX`, 12 for a high surrogate together with its required low
/// pair), or `Err(defect_offset)` anchored at the offending backslash.
fn check_unicode_escape(doc: &[u8], i: usize) -> Result<usize, usize> {
    // Need at least `\ u h h h h`.
    if i + 6 > doc.len() {
        return Err(i);
    }
    let hex = &doc[i + 2..i + 6];
    let Some(code) = decode_hex4(hex) else {
        return Err(i);
    };
    if (0xD800..=0xDBFF).contains(&code) {
        // A high surrogate must be immediately followed by a low surrogate
        // escape `\uDC00..\uDFFF`.
        let low_start = i + 6;
        if low_start + 6 > doc.len() || &doc[low_start..low_start + 2] != b"\\u" {
            return Err(i);
        }
        let Some(low) = decode_hex4(&doc[low_start + 2..low_start + 6]) else {
            return Err(i);
        };
        if !(0xDC00..=0xDFFF).contains(&low) {
            return Err(i);
        }
        Ok(12)
    } else if (0xDC00..=0xDFFF).contains(&code) {
        // A lone low surrogate is invalid.
        Err(i)
    } else {
        Ok(6)
    }
}

/// Decodes exactly four ASCII hex digits; `None` if any digit is invalid.
fn decode_hex4(bytes: &[u8]) -> Option<u32> {
    if bytes.len() != 4 {
        return None;
    }
    let mut value = 0u32;
    for &b in bytes {
        let digit = match b {
            b'0'..=b'9' => u32::from(b - b'0'),
            b'a'..=b'f' => u32::from(b - b'a' + 10),
            b'A'..=b'F' => u32::from(b - b'A' + 10),
            _ => return None,
        };
        value = value * 16 + digit;
    }
    Some(value)
}

/// Extension trait to clone the owned parts of [`ErrorType`] without requiring
/// a `Clone` derive upstream.
trait ErrorTypeClone {
    fn clone_kind(&self) -> ErrorType;
}

impl ErrorTypeClone for ErrorType {
    fn clone_kind(&self) -> ErrorType {
        match self {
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
            ErrorType::InternalError(e) => ErrorType::InternalError(e.clone()),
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
            ErrorType::Io(e) => ErrorType::Io(io_error_clone(e)),
        }
    }
}

/// Clones an [`std::io::Error`] by re-creating it from its kind and message.
fn io_error_clone(error: &std::io::Error) -> std::io::Error {
    std::io::Error::new(error.kind(), error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locator_anchors_invalid_escape_at_backslash() {
        let doc = br#"{"x":"a\qb"}"#;
        assert_eq!(first_lexical_defect(doc), Some(7));
        let doc = br#"{"id":1,"bad":"\q"}"#;
        // `\q` backslash is at index 15.
        assert_eq!(first_lexical_defect(doc), Some(15));
    }

    #[test]
    fn locator_anchors_bad_unicode_at_escape_start() {
        // `\u12G4` starts at the backslash, offset 6 inside the document.
        assert_eq!(first_lexical_defect(br#"{"x":"\u12G4"}"#), Some(6));
        assert_eq!(first_lexical_defect(br#"["\uD800"]"#), Some(2));
        assert_eq!(first_lexical_defect(br#"["\uDC00"]"#), Some(2));
        // Valid surrogate pair is not a defect.
        assert_eq!(first_lexical_defect(br#"["\uD83D\uDE00"]"#), None);
        // Valid ordinary escapes are not defects.
        assert_eq!(first_lexical_defect(br#""a\nb\t\\\"\u0041""#), None);
    }

    #[test]
    fn locator_reports_truncation_at_cut_point() {
        // These documents omit the closing quote/bracket; the quote before `#`
        // in the raw literals is the delimiter, not document content.
        assert_eq!(first_lexical_defect(b"{\"a\":1,\"b"), Some(9));
        assert_eq!(first_lexical_defect(b"{\"a\":\"abc"), Some(9));
        assert_eq!(first_lexical_defect(br#"[1,2,3"#), Some(6));
        assert_eq!(first_lexical_defect(br#"{"a":1}"#), None);
    }

    #[test]
    fn boundary_scan_finds_glued_roots() {
        // Structural roots and a string root pack back-to-back without any
        // separator (`}{`, `][` and quote-to-brace boundaries are unambiguous).
        let input = br#"{"a":1}{"b":2}[1,2]"x""#;
        let mut p = 0;
        let mut ends = Vec::new();
        while p < input.len() {
            let end = scan_root_end(input, p);
            ends.push((p, end));
            p = end;
        }
        assert_eq!(ends, vec![(0, 7), (7, 14), (14, 19), (19, 22)]);

        // Scalar roots are whitespace-separated and the engine skips it.
        let mut stream = b"42 true\nnull".to_vec();
        let outcomes = LogStream::with_framing(&mut stream, Framing::Boundaries)
            .map(|o| (o.start, o.end, o.is_ok()))
            .collect::<Vec<_>>();
        assert_eq!(outcomes.len(), 3);
        assert_eq!(outcomes[0], (0, 2, true)); // 42
        assert_eq!(outcomes[1], (3, 7, true)); // true
        assert_eq!(outcomes[2], (8, 12, true)); // null
    }

    #[test]
    fn line_framing_counts_each_non_empty_line() {
        let mut stream = b"   \r\n{\"a\":1}\r\n\n{\"b\":2}\n".to_vec();
        let outcomes = read_owned(&mut stream);
        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0].ordinal, 0);
        // The first non-blank line (`{"a":1}`) begins at offset 5: the first
        // line is three spaces + CR + LF (offsets 0..4).
        assert_eq!(outcomes[0].start, 5);
        assert!(outcomes[0].is_ok());
        assert_eq!(outcomes[1].ordinal, 1);
        assert!(outcomes[1].is_ok());
    }

    #[test]
    fn bad_middle_document_is_isolated() {
        let mut stream =
            b"{\"k\":\"first\"}\n{\"k\":\"bad\",\"x\":\"\\q\"}\n{\"k\":\"second\"}\n".to_vec();
        let outcomes = read_owned(&mut stream);
        assert_eq!(outcomes.len(), 3);
        assert_eq!(outcomes[0].value().unwrap()["k"], "first");
        let err = outcomes[1].error().unwrap();
        assert_eq!(err.ordinal, 1);
        // Inside `{"k":"bad","x":"\q"}` the `\q` backslash is at offset 16.
        assert_eq!(err.position, 16);
        assert!(matches!(err.kind, ErrorType::InvalidEscape));
        assert_eq!(outcomes[2].value().unwrap()["k"], "second");
    }

    #[test]
    fn checkpoint_resume_has_no_duplicate_or_gap() {
        let mut stream = b"{\"i\":0}\n{\"i\":1}\n{\"i\":2}\n{\"i\":3}\n".to_vec();
        let full: Vec<usize> = read_owned(&mut stream)
            .into_iter()
            .map(|o| o.ordinal)
            .collect();
        assert_eq!(full, vec![0, 1, 2, 3]);

        let mut reader = LogStream::open(&mut stream);
        let first = reader.next_doc().unwrap();
        assert_eq!(first.ordinal, 0);
        let cp = reader.checkpoint();
        assert_eq!(
            cp,
            Checkpoint {
                ordinal: 1,
                offset: 8
            }
        );
        drop(reader);

        let rest = LogStream::from_checkpoint(&mut stream, cp);
        let rest_ordinals: Vec<usize> = rest.map(|o| o.ordinal).collect();
        assert_eq!(rest_ordinals, vec![1, 2, 3]);
    }

    #[test]
    fn owned_and_borrowed_entries_agree() {
        let fixed =
            b"{\"id\":0}\n{\"id\":1,\"bad\":\"\\q\"}\n{\"id\":2,\"u\":\"\xc3\xa9\"}\n".to_vec();
        let mut owned_buf = fixed.clone();
        let owned = read_owned(&mut owned_buf);
        let mut borrowed_buf = fixed.clone();
        let borrowed = read_borrowed(&mut borrowed_buf);
        assert_eq!(owned.len(), borrowed.len());
        for (o, b) in owned.iter().zip(borrowed.iter()) {
            assert_eq!(o.ordinal, b.ordinal);
            assert_eq!(o.start, b.start);
            assert_eq!(o.end, b.end);
            match (&o.result, &b.result) {
                (Ok(ov), Ok(bv)) => {
                    assert_eq!(format!("{ov}"), format!("{bv}"));
                }
                (Err(oe), Err(be)) => {
                    assert_eq!(oe.position, be.position);
                    assert_eq!(oe.absolute_position, be.absolute_position);
                    assert_eq!(oe.kind, be.kind);
                    assert_eq!(oe.raw_index(), be.raw_index());
                }
                _ => panic!("entry disagreement at {}", o.ordinal),
            }
        }
    }
}
