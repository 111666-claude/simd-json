//! Strict, bounded, chunk-safe validation for streams of concatenated JSON
//! documents.
//!
//! The one-shot entry points of this crate ([`crate::from_slice`],
//! [`crate::to_tape`], ...) require the complete document in one contiguous
//! buffer and their string path reports escape failures with an index that is
//! relative to the scanned string in some code paths. A service that receives
//! JSON over the network needs a different guarantee: a 128-byte read can land
//! in the middle of a `\uXXXX` escape, between the two halves of a surrogate
//! pair or inside a multi-byte UTF-8 sequence, and a corrupt document must not
//! leak its state into the next message.
//!
//! [`StreamingValidator`] is a small explicit state machine that is fed
//! arbitrary byte slices through [`StreamingValidator::push`]. It validates the
//! *entire* JSON grammar strictly (structure, numbers, literals, strings and
//! UTF-8), and enforces the Unicode rules that the one-shot parser only covers
//! after a whole buffer is available:
//!
//! * a `\uXXXX` escape must carry four hex digits;
//! * a high surrogate (`D800..=DBFF`) must be immediately followed by a
//!   `\uDC00..=DFFF` low surrogate;
//! * a low surrogate on its own is rejected;
//! * raw UTF-8 sequences are validated incrementally, including sequences cut
//!   across chunks.
//!
//! Every error carries the **absolute byte offset of the start of the
//! offending escape** (the backslash of the relevant `\u` sequence), so the
//! position is stable no matter how the input was chunked.
//!
//! # Bounded buffering
//!
//! The validator never accumulates a document. At a chunk boundary only the
//! tail of an unfinished escape or UTF-8 sequence is retained (at most a dozen
//! bytes); all other partial tokens are represented in the machine state.
//! [`StreamingValidator::buffered_len`] reports the retained uncommitted bytes,
//! which stays far below the 4 KiB gate used by the acceptance example.
//!
//! # Recovery after a failure
//!
//! A failed document never produces a [`DocumentReport`] and the failing
//! machine state is never reused for the next document. Callers can either
//! discard the validator and build a fresh one for the next document, or call
//! [`StreamingValidator::recover_next_document`], which scans the remainder of
//! the failed document to its top-level boundary and installs a fresh machine
//! for the following document. [`validate_recovering`] is the ready-made
//! orchestration for a chunk iterator that may contain several documents, some
//! of them corrupt.
//!
//! # Example
//!
//! ```
//! use simd_json::streaming::{StreamingValidator, StreamingErrorKind};
//!
//! let mut v = StreamingValidator::new();
//! // Chunks cut through the surrogate pair and its escapes on purpose.
//! for chunk in [&b"[\"\\uD83D"[..], b"\\uDE00\"]", b"{\"ok\":true}"] {
//!     v.push(chunk).unwrap();
//! }
//! v.finish().unwrap();
//! assert_eq!(v.documents().len(), 2);
//!
//! // A lone high surrogate fails at the backslash that starts its escape.
//! let mut bad = StreamingValidator::new();
//! let err = bad.push(b"[\"\\uD800\"]").unwrap_err();
//! assert_eq!(err.kind(), StreamingErrorKind::LoneHighSurrogate);
//! assert_eq!(err.position(), 2); // the backslash of `\uD800`
//! ```

use std::fmt;

use crate::error::{Error, ErrorType};

/// Default maximum nesting depth, matching [`crate::DEFAULT_MAX_DEPTH`].
pub const DEFAULT_STREAM_MAX_DEPTH: usize = crate::DEFAULT_MAX_DEPTH;

/// Default hard cap on retained uncommitted bytes (the acceptance gate).
pub const DEFAULT_MAX_PENDING: usize = 4 * 1024;

/// Classification of a [`StreamingError`].
///
/// The variants are intentionally fine-grained so callers can distinguish a
/// malformed escape from an unpaired surrogate or a structural failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamingErrorKind {
    /// A raw byte sequence is not valid UTF-8.
    InvalidUtf8,
    /// A backslash is followed by a character that is not a valid JSON escape.
    InvalidEscape,
    /// A `\u` escape is not followed by exactly four hexadecimal digits.
    InvalidUnicodeEscape,
    /// A `\uXXXX` decoded to a low surrogate (`DC00..=DFFF`) with no preceding
    /// high surrogate.
    LoneLowSurrogate,
    /// A high surrogate (`D800..=DBFF`) is not followed by a matching
    /// `\uDC00..=DFFF` low surrogate. This also covers a high surrogate at
    /// end of input.
    LoneHighSurrogate,
    /// An unescaped control character (`U+0000..=U+001F`) appeared in a string.
    UnescapedControl,
    /// A string opening quote was never closed.
    UnterminatedString,
    /// End of input was reached while a document or construct was incomplete.
    UnexpectedEof,
    /// A byte appeared where no JSON token could start.
    UnexpectedCharacter,
    /// An object key must be a string followed by `:`.
    ExpectedObjectColon,
    /// After an object key string, `:` was expected.
    ExpectedObjectKey,
    /// After an object value, `,` or `}` was expected.
    ExpectedObjectEnd,
    /// After an array value, `,` or `]` was expected.
    ExpectedArrayEnd,
    /// A value was expected.
    ExpectedValue,
    /// A `true`/`false`/`null` literal is malformed.
    InvalidLiteral,
    /// A number does not conform to the strict JSON number grammar.
    InvalidNumber,
    /// Nesting exceeded [`StreamConfig::max_depth`].
    DepthLimitExceeded,
    /// Bytes followed a complete document in single-document mode.
    TrailingData,
    /// The retained uncommitted buffer would exceed
    /// [`StreamConfig::max_pending`].
    BufferLimitExceeded,
}

/// An error returned by the streaming validator.
///
/// [`StreamingError::position`] is always an absolute byte offset in the
/// logical stream fed to the validator. For escape and surrogate errors it
/// points at the backslash that starts the offending `\u` escape, independent
/// of the chunk boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamingError {
    kind: StreamingErrorKind,
    position: u64,
    document_start: u64,
    ordinal: u64,
    message: String,
}

impl StreamingError {
    /// Creates a new streaming error.
    fn new(
        kind: StreamingErrorKind,
        position: u64,
        document_start: u64,
        ordinal: u64,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            position,
            document_start,
            ordinal,
            message: message.into(),
        }
    }

    /// The kind of the error.
    #[must_use]
    pub fn kind(&self) -> StreamingErrorKind {
        self.kind
    }

    /// Absolute byte offset in the fed stream of the error anchor.
    ///
    /// For escape/surrogate errors this is the offset of the backslash
    /// starting the offending `\u` sequence.
    #[must_use]
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Absolute byte offset of the first byte of the document that failed.
    #[must_use]
    pub fn document_start(&self) -> u64 {
        self.document_start
    }

    /// Zero-based ordinal of the document attempt that failed (counts documents
    /// in stream order, including earlier failures).
    #[must_use]
    pub fn document_ordinal(&self) -> u64 {
        self.ordinal
    }

    /// A human-readable description.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Byte offset of the error relative to the start of its document.
    #[must_use]
    pub fn document_relative_position(&self) -> u64 {
        self.position.saturating_sub(self.document_start)
    }
}

impl fmt::Display for StreamingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} at byte {} (document offset {})",
            self.message,
            self.position,
            self.document_relative_position()
        )
    }
}

impl std::error::Error for StreamingError {}

/// Converts a streaming error into the crate's canonical [`Error`] type so
/// callers that already handle `simd_json::Error` can integrate the validator.
impl From<StreamingError> for Error {
    fn from(e: StreamingError) -> Self {
        let err_type = match e.kind {
            StreamingErrorKind::InvalidUtf8 | StreamingErrorKind::LoneLowSurrogate => {
                ErrorType::InvalidUtf8
            }
            StreamingErrorKind::InvalidEscape | StreamingErrorKind::UnescapedControl => {
                ErrorType::InvalidEscape
            }
            StreamingErrorKind::InvalidUnicodeEscape | StreamingErrorKind::LoneHighSurrogate => {
                ErrorType::InvalidUnicodeCodepoint
            }
            StreamingErrorKind::UnterminatedString => ErrorType::UnterminatedString,
            StreamingErrorKind::UnexpectedEof => ErrorType::Eof,
            StreamingErrorKind::UnexpectedCharacter => ErrorType::UnexpectedCharacter,
            StreamingErrorKind::ExpectedObjectColon => ErrorType::ExpectedObjectColon,
            StreamingErrorKind::ExpectedObjectKey => ErrorType::ExpectedObjectKey,
            StreamingErrorKind::ExpectedObjectEnd => ErrorType::ExpectedMapEnd,
            StreamingErrorKind::ExpectedArrayEnd => ErrorType::ExpectedArrayComma,
            StreamingErrorKind::ExpectedValue | StreamingErrorKind::InvalidLiteral => {
                ErrorType::Syntax
            }
            StreamingErrorKind::InvalidNumber => ErrorType::InvalidNumber,
            StreamingErrorKind::DepthLimitExceeded => ErrorType::DepthLimitExceeded,
            StreamingErrorKind::TrailingData => ErrorType::TrailingData,
            StreamingErrorKind::BufferLimitExceeded => ErrorType::Overflow,
        };
        let index = usize::try_from(e.position).unwrap_or(usize::MAX);
        Error::new(index, None, err_type)
    }
}

/// Configuration for a [`StreamingValidator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamConfig {
    /// Maximum nesting depth of objects and arrays.
    pub max_depth: usize,
    /// Maximum number of retained uncommitted bytes before a
    /// [`StreamingErrorKind::BufferLimitExceeded`] is raised.
    pub max_pending: usize,
    /// When `true`, exactly one document is allowed; any non-whitespace byte
    /// after it is [`StreamingErrorKind::TrailingData`].
    ///
    /// When `false` (the default), the input is a concatenated stream of
    /// documents separated by arbitrary JSON whitespace (including no
    /// separator at all, as in `{"a":1}{"b":2}`).
    pub single_document: bool,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_STREAM_MAX_DEPTH,
            max_pending: DEFAULT_MAX_PENDING,
            single_document: false,
        }
    }
}

impl StreamConfig {
    /// Creates the default stream configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum nesting depth.
    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Sets the retained-buffer cap.
    #[must_use]
    pub const fn with_max_pending(mut self, max_pending: usize) -> Self {
        self.max_pending = max_pending;
        self
    }

    /// Restricts the validator to a single document.
    #[must_use]
    pub const fn single_document(mut self) -> Self {
        self.single_document = true;
        self
    }
}

/// Identifies a document that passed validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DocumentReport {
    /// Zero-based ordinal of the document in the logical stream.
    pub ordinal: u64,
    /// Absolute byte offset of the document's first byte.
    pub start: u64,
    /// Absolute byte offset one past the document's last byte.
    pub end: u64,
}

/// Outcome of one document in a recovering stream pass (see
/// [`validate_recovering`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentOutcome {
    /// Zero-based ordinal of the document attempt.
    pub ordinal: u64,
    /// Absolute byte offset of the document's first byte, when known.
    pub start: u64,
    /// `Ok(report)` for a valid document; `Err(error)` for a rejected one.
    pub result: Result<DocumentReport, StreamingError>,
}

impl DocumentOutcome {
    /// Returns the report when the document was valid.
    #[must_use]
    pub fn report(&self) -> Option<DocumentReport> {
        self.result.as_ref().ok().copied()
    }

    /// Returns the error when the document was rejected.
    #[must_use]
    pub fn error(&self) -> Option<&StreamingError> {
        self.result.as_ref().err()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BracketKind {
    Object,
    Array,
}

#[derive(Clone, Copy, Debug)]
struct Bracket {
    kind: BracketKind,
    pos: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StringRole {
    Key,
    Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// A complete top-level value was consumed; skip whitespace and either
    /// start the next document or finish.
    DocEnd,
    /// A value is expected (document start, after `:` or after `,` in an array).
    ExpectValue,
    /// After `{` or `,` in an object: a key string or `}` (only immediately
    /// after `{` may the object be empty).
    ExpectObjectKey,
    /// After a comma in an object: another key string is required (no trailing
    /// comma is allowed).
    ExpectObjectKeyAfterComma,
    /// After an object key string: `:`.
    ExpectColon,
    /// After an object value: `,` or `}`.
    ObjectAfterValue,
    /// Right after `[`: `]` for an empty array or a value.
    ArrayFirst,
    /// After an array value: `,` or `]`.
    ArrayAfterValue,
    /// Inside a string literal.
    InString,
    /// Scanning a number.
    InNumber,
    /// Matching `true`/`false`/`null`.
    InLiteral,
    /// The current document failed; awaiting [`StreamingValidator::recover_next_document`].
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumStage {
    Minus,
    Zero,
    Digits,
    FracDot,
    FracDigits,
    ExpE,
    ExpSign,
    ExpDigits,
}

#[derive(Clone, Copy, Debug)]
struct NumberState {
    stage: NumStage,
    start: u64,
    /// Absolute offset one past the last accepted digit.
    end: u64,
}

impl NumberState {
    fn first(b: u8, abs: u64) -> Self {
        match b {
            b'-' => Self {
                stage: NumStage::Minus,
                start: abs,
                end: abs + 1,
            },
            b'0' => Self {
                stage: NumStage::Zero,
                start: abs,
                end: abs + 1,
            },
            _ => Self {
                // Callers only pass 1..=9 here.
                stage: NumStage::Digits,
                start: abs,
                end: abs + 1,
            },
        }
    }

    /// Feeds one byte into the number grammar.
    ///
    /// Returns [`NumStep::Accept`] when the byte extends the number,
    /// [`NumStep::Ended`] when the number is complete before this delimiter
    /// (the caller must reprocess the byte in the outer phase), or
    /// [`NumStep::Invalid`] for a grammar violation.
    #[allow(clippy::too_many_lines)] // one exhaustive state transition table
    fn step(&mut self, b: u8) -> NumStep {
        use NumStage::{Digits, ExpDigits, ExpE, ExpSign, FracDigits, FracDot, Minus, Zero};
        let digit = b.is_ascii_digit();
        let terminator = is_whitespace(b) || matches!(b, b',' | b'}' | b']');
        match self.stage {
            Minus => {
                if b == b'0' {
                    self.stage = Zero;
                    self.end += 1;
                    NumStep::Accept
                } else if matches!(b, b'1'..=b'9') {
                    self.stage = Digits;
                    self.end += 1;
                    NumStep::Accept
                } else {
                    NumStep::Invalid
                }
            }
            Zero => {
                if digit {
                    NumStep::Invalid // leading zero followed by a digit
                } else if b == b'.' {
                    self.stage = FracDot;
                    self.end += 1;
                    NumStep::Accept
                } else if b == b'e' || b == b'E' {
                    self.stage = ExpE;
                    self.end += 1;
                    NumStep::Accept
                } else if terminator {
                    NumStep::Ended
                } else {
                    NumStep::Invalid
                }
            }
            Digits => {
                if digit {
                    self.end += 1;
                    NumStep::Accept
                } else if b == b'.' {
                    self.stage = FracDot;
                    self.end += 1;
                    NumStep::Accept
                } else if b == b'e' || b == b'E' {
                    self.stage = ExpE;
                    self.end += 1;
                    NumStep::Accept
                } else if terminator {
                    NumStep::Ended
                } else {
                    NumStep::Invalid
                }
            }
            FracDot => {
                if digit {
                    self.stage = FracDigits;
                    self.end += 1;
                    NumStep::Accept
                } else {
                    NumStep::Invalid
                }
            }
            FracDigits => {
                if digit {
                    self.end += 1;
                    NumStep::Accept
                } else if b == b'e' || b == b'E' {
                    self.stage = ExpE;
                    self.end += 1;
                    NumStep::Accept
                } else if terminator {
                    NumStep::Ended
                } else {
                    NumStep::Invalid
                }
            }
            ExpE => {
                if b == b'+' || b == b'-' {
                    self.stage = ExpSign;
                    self.end += 1;
                    NumStep::Accept
                } else if digit {
                    self.stage = ExpDigits;
                    self.end += 1;
                    NumStep::Accept
                } else {
                    NumStep::Invalid
                }
            }
            ExpSign => {
                if digit {
                    self.stage = ExpDigits;
                    self.end += 1;
                    NumStep::Accept
                } else {
                    NumStep::Invalid
                }
            }
            ExpDigits => {
                if digit {
                    self.end += 1;
                    NumStep::Accept
                } else if terminator {
                    NumStep::Ended
                } else {
                    NumStep::Invalid
                }
            }
        }
    }

    fn complete_at_eof(&self) -> bool {
        matches!(
            self.stage,
            NumStage::Zero | NumStage::Digits | NumStage::FracDigits | NumStage::ExpDigits
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumStep {
    Accept,
    Ended,
    Invalid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LiteralKind {
    True,
    False,
    Null,
}

impl LiteralKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::True => "true",
            Self::False => "false",
            Self::Null => "null",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LiteralState {
    kind: LiteralKind,
    matched: u8,
    start: u64,
}

impl LiteralState {
    fn new(kind: LiteralKind, start: u64) -> Self {
        Self {
            kind,
            matched: 1,
            start,
        }
    }

    /// Feeds the next byte. Returns `Ok(true)` when the keyword is complete.
    fn step(&mut self, b: u8) -> Result<bool, ()> {
        let expected = self.kind.as_str().as_bytes()[self.matched as usize];
        if b != expected {
            return Err(());
        }
        self.matched += 1;
        Ok(usize::from(self.matched) == self.kind.as_str().len())
    }
}

/// Lexical context used to skip the remainder of a failed document and
/// resynchronize at the next top-level boundary.
#[derive(Clone, Copy, Debug)]
struct Recovery {
    in_string: bool,
    /// Parity of consecutive backslashes immediately before the current byte.
    backslash_parity: bool,
    /// Number of still-open containers from the failed document at the point
    /// where recovery started (brackets at/after the resume point are counted
    /// from zero).
    depth: usize,
}

/// The strict streaming validator.
///
/// See the [module documentation](self) for the semantics and bounds.
#[derive(Debug)]
pub struct StreamingValidator {
    cfg: StreamConfig,
    /// Bytes not yet committed. After a successful `push` this is either empty
    /// or the tiny tail of an unfinished string construct, starting at
    /// [`Self::base`].
    buf: Vec<u8>,
    /// Absolute stream offset of `buf[0]`.
    base: u64,

    phase: Phase,
    stack: Vec<Bracket>,
    role: StringRole,
    /// Absolute offset of the opening quote of the current string.
    string_start: u64,
    number: NumberState,
    literal: LiteralState,

    doc_start: u64,
    doc_ordinal: u64,
    attempts: u64,
    documents: Vec<DocumentReport>,

    /// The error that stopped the current document, if any.
    error: Option<StreamingError>,
    recovery: Option<Recovery>,
    /// Buffer index at which the resync scan starts on the first recovery pass.
    resync_cursor: usize,
}

impl Default for StreamingValidator {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingValidator {
    /// Creates a validator with the default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(StreamConfig::default())
    }

    /// Creates a validator with an explicit configuration.
    #[must_use]
    pub fn with_config(cfg: StreamConfig) -> Self {
        Self {
            cfg,
            buf: Vec::new(),
            base: 0,
            phase: Phase::DocEnd,
            stack: Vec::new(),
            role: StringRole::Value,
            string_start: 0,
            number: NumberState {
                stage: NumStage::Zero,
                start: 0,
                end: 0,
            },
            literal: LiteralState {
                kind: LiteralKind::True,
                matched: 0,
                start: 0,
            },
            doc_start: 0,
            doc_ordinal: 0,
            attempts: 0,
            documents: Vec::new(),
            error: None,
            recovery: None,
            resync_cursor: 0,
        }
    }

    /// Feeds one chunk of the logical stream.
    ///
    /// All bytes that can be resolved are processed immediately. If a syntax
    /// or Unicode error is found, processing stops at the error and the
    /// returned [`StreamingError`] carries the exact anchor position; the
    /// failed document is never reported and its state is frozen. Call
    /// [`Self::recover_next_document`] to skip the remainder of the failed
    /// document and resume with a fresh machine at the next document boundary
    /// (or call [`Self::reset`] for a completely fresh stream). Feeding more
    /// chunks while recovery is armed continues the resynchronization scan.
    ///
    /// # Errors
    ///
    /// Returns the first validation error encountered.
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), StreamingError> {
        self.buf.extend_from_slice(chunk);
        if self.recovery.is_some() {
            return self.scan_resync();
        }
        match self.scan_normal(false) {
            Ok(ScanEnd::AllConsumed) => {
                self.base = self.base.saturating_add(self.buf.len() as u64);
                self.buf.clear();
                Ok(())
            }
            Ok(ScanEnd::Retain(retain_at)) => {
                self.base = self.base.saturating_add(retain_at as u64);
                self.buf.drain(..retain_at);
                if self.buf.len() > self.cfg.max_pending {
                    let err = self.make_error(StreamingErrorKind::BufferLimitExceeded, self.base);
                    self.arm_failure(err.clone());
                    return Err(err);
                }
                Ok(())
            }
            Err(err) => {
                self.arm_failure(err.clone());
                Err(err)
            }
        }
    }

    /// Declares that the stream ends after the bytes already pushed.
    ///
    /// # Errors
    ///
    /// Returns an error if the input ends inside a document, string, escape or
    /// token, or if a previous failure was not recovered.
    pub fn finish(&mut self) -> Result<(), StreamingError> {
        if let Some(err) = self.error.clone() {
            return Err(err);
        }
        if !self.buf.is_empty() {
            // The retained tail is an unfinished string construct; re-scan it in
            // end-of-input mode so the truncation is reported at its start.
            match self.scan_normal(true) {
                Ok(ScanEnd::AllConsumed | ScanEnd::Retain(_)) => {}
                Err(err) => {
                    self.arm_failure(err.clone());
                    return Err(err);
                }
            }
            self.base = self.base.saturating_add(self.buf.len() as u64);
            self.buf.clear();
        }
        self.check_complete_at_eof()
    }

    /// Bytes currently retained as uncommitted input (the carry for an
    /// unfinished construct).
    #[must_use]
    pub fn buffered_len(&self) -> usize {
        self.buf.len()
    }

    /// Absolute number of stream bytes accepted so far (including bytes still
    /// in the carry).
    #[must_use]
    pub fn stream_offset(&self) -> u64 {
        self.base.saturating_add(self.buf.len() as u64)
    }

    /// Reports of all documents that validated successfully.
    #[must_use]
    pub fn documents(&self) -> &[DocumentReport] {
        &self.documents
    }

    /// Takes all completed document reports, leaving the internal list empty.
    pub fn drain_documents(&mut self) -> Vec<DocumentReport> {
        std::mem::take(&mut self.documents)
    }

    /// The error that stopped the current document, if any.
    #[must_use]
    pub fn last_error(&self) -> Option<&StreamingError> {
        self.error.as_ref()
    }

    /// Discards all parser state and starts a fresh logical stream at offset
    /// zero. Any previously completed reports are dropped as well.
    pub fn reset(&mut self) {
        let cfg = self.cfg;
        *self = Self::with_config(cfg);
    }

    /// After [`Self::push`] returned an error, skips the remainder of the
    /// failed document and resumes strict validation at the next top-level
    /// document boundary.
    ///
    /// The failed document's state is discarded: the next document is parsed
    /// by a fresh machine. Bytes of the next document already present in the
    /// internal buffer are validated immediately; call [`Self::push`] for
    /// later chunks. If the next document is itself invalid, the new error is
    /// returned and recovery is armed again.
    ///
    /// # Errors
    ///
    /// Returns the error of the next document if recovery reaches it and it is
    /// invalid.
    pub fn recover_next_document(&mut self) -> Result<(), StreamingError> {
        if self.recovery.is_none() {
            return Ok(());
        }
        self.scan_resync()
    }

    // ---------------------------------------------------------------------
    // Internal machinery
    // ---------------------------------------------------------------------

    fn make_error(&self, kind: StreamingErrorKind, position: u64) -> StreamingError {
        let message = match kind {
            StreamingErrorKind::InvalidUtf8 => "invalid UTF-8 sequence",
            StreamingErrorKind::InvalidEscape => "invalid escape sequence",
            StreamingErrorKind::InvalidUnicodeEscape => "invalid \\uXXXX escape",
            StreamingErrorKind::LoneLowSurrogate => "lone low surrogate in \\u escape",
            StreamingErrorKind::LoneHighSurrogate => "unpaired high surrogate in \\u escape",
            StreamingErrorKind::UnescapedControl => "unescaped control character in string",
            StreamingErrorKind::UnterminatedString => "unterminated string",
            StreamingErrorKind::UnexpectedEof => "unexpected end of input",
            StreamingErrorKind::UnexpectedCharacter => "unexpected character",
            StreamingErrorKind::ExpectedObjectColon => "expected ':' after object key",
            StreamingErrorKind::ExpectedObjectKey => "expected string object key or '}'",
            StreamingErrorKind::ExpectedObjectEnd => "expected ',' or '}' in object",
            StreamingErrorKind::ExpectedArrayEnd => "expected ',' or ']' in array",
            StreamingErrorKind::ExpectedValue => "expected a JSON value",
            StreamingErrorKind::InvalidLiteral => "invalid literal",
            StreamingErrorKind::InvalidNumber => "invalid number",
            StreamingErrorKind::DepthLimitExceeded => "nesting depth limit exceeded",
            StreamingErrorKind::TrailingData => "trailing data after single document",
            StreamingErrorKind::BufferLimitExceeded => "uncommitted buffer limit exceeded",
        };
        StreamingError::new(kind, position, self.doc_start, self.doc_ordinal, message)
    }

    fn arm_failure(&mut self, err: StreamingError) {
        let relative = err.position.saturating_sub(self.base);
        // The offset is clamped to the buffer length below, so the conversion
        // only fails on hypothetical >4 GiB streams on 32-bit targets.
        let cursor = usize::try_from(relative)
            .unwrap_or(usize::MAX)
            .min(self.buf.len());
        self.resync_cursor = cursor;
        self.recovery = Some(Recovery {
            in_string: self.phase == Phase::InString,
            backslash_parity: false,
            depth: self.stack.len(),
        });
        self.phase = Phase::Failed;
        self.error = Some(err);
    }

    /// Replaces per-document grammar state with a pristine machine while
    /// preserving stream-level configuration, offsets and completed reports.
    fn reset_document_machine(&mut self) {
        self.phase = Phase::DocEnd;
        self.stack.clear();
        self.role = StringRole::Value;
        self.string_start = 0;
        self.number = NumberState {
            stage: NumStage::Zero,
            start: 0,
            end: 0,
        };
        self.literal = LiteralState {
            kind: LiteralKind::True,
            matched: 0,
            start: 0,
        };
        self.doc_start = 0;
        self.doc_ordinal = 0;
        self.error = None;
        self.recovery = None;
        self.resync_cursor = 0;
    }

    fn begin_document(&mut self, abs: u64) {
        self.doc_start = abs;
        self.doc_ordinal = self.attempts;
        self.attempts += 1;
    }

    fn push_bracket(&mut self, kind: BracketKind, abs: u64) -> Result<(), StreamingError> {
        if self.stack.len() >= self.cfg.max_depth {
            return Err(self.make_error(StreamingErrorKind::DepthLimitExceeded, abs));
        }
        self.stack.push(Bracket { kind, pos: abs });
        Ok(())
    }

    /// Called when a value (string/number/literal/container) has ended at
    /// `end_abs` (one past its last byte).
    fn after_value(&mut self, end_abs: u64) {
        if self.stack.is_empty() {
            self.documents.push(DocumentReport {
                ordinal: self.doc_ordinal,
                start: self.doc_start,
                end: end_abs,
            });
            self.phase = Phase::DocEnd;
        } else {
            match self.stack.last().map(|b| b.kind) {
                Some(BracketKind::Object) => self.phase = Phase::ObjectAfterValue,
                Some(BracketKind::Array) => self.phase = Phase::ArrayAfterValue,
                None => self.phase = Phase::DocEnd,
            }
        }
    }

    fn check_complete_at_eof(&mut self) -> Result<(), StreamingError> {
        // A number's completion is normally discovered when the following
        // delimiter is scanned; at EOF a terminal digit stage is itself a
        // complete value, so finalize it before checking container closure.
        if self.phase == Phase::InNumber && self.number.complete_at_eof() {
            self.after_value(self.number.end);
        }
        match self.phase {
            Phase::DocEnd => Ok(()),
            Phase::InString => {
                Err(self.make_error(StreamingErrorKind::UnterminatedString, self.string_start))
            }
            Phase::InNumber => {
                Err(self.make_error(StreamingErrorKind::UnexpectedEof, self.number.start))
            }
            Phase::InLiteral => {
                Err(self.make_error(StreamingErrorKind::UnexpectedEof, self.literal.start))
            }
            Phase::ExpectValue
            | Phase::ExpectObjectKey
            | Phase::ExpectObjectKeyAfterComma
            | Phase::ExpectColon
            | Phase::ObjectAfterValue
            | Phase::ArrayFirst
            | Phase::ArrayAfterValue => {
                let pos = self.stack.last().map_or(self.doc_start, |b| b.pos);
                Err(self.make_error(StreamingErrorKind::UnexpectedEof, pos))
            }
            Phase::Failed => self.error.clone().map_or_else(
                || Err(self.make_error(StreamingErrorKind::UnexpectedEof, 0)),
                Err,
            ),
        }
    }

    /// Main cursor scan over `self.buf` starting at index 0.
    ///
    /// `eof` turns "need more bytes" decisions for unfinished constructs into
    /// end-of-input errors.
    #[allow(clippy::too_many_lines)] // one exhaustive grammar state machine
    fn scan_normal(&mut self, eof: bool) -> Result<ScanEnd, StreamingError> {
        let mut i = 0usize;
        while i < self.buf.len() {
            let b = self.buf[i];
            let abs = self.base.saturating_add(i as u64);
            match self.phase {
                Phase::DocEnd => {
                    if is_whitespace(b) {
                        i += 1;
                        continue;
                    }
                    if self.cfg.single_document && !self.documents.is_empty() {
                        return Err(self.make_error(StreamingErrorKind::TrailingData, abs));
                    }
                    self.begin_document(abs);
                    self.phase = Phase::ExpectValue;
                    // `i` is unchanged, so the next loop iteration reprocesses
                    // this byte as the first byte of the new value.
                }
                Phase::ExpectValue => {
                    if is_whitespace(b) {
                        i += 1;
                        continue;
                    }
                    if b >= 0x80 {
                        return Err(self.make_error(StreamingErrorKind::InvalidUtf8, abs));
                    }
                    match b {
                        b'"' => {
                            self.role = StringRole::Value;
                            self.string_start = abs;
                            self.phase = Phase::InString;
                            i += 1;
                        }
                        b'{' => {
                            self.push_bracket(BracketKind::Object, abs)?;
                            self.phase = Phase::ExpectObjectKey;
                            i += 1;
                        }
                        b'[' => {
                            self.push_bracket(BracketKind::Array, abs)?;
                            self.phase = Phase::ArrayFirst;
                            i += 1;
                        }
                        b't' | b'f' | b'n' => {
                            let kind = match b {
                                b't' => LiteralKind::True,
                                b'f' => LiteralKind::False,
                                _ => LiteralKind::Null,
                            };
                            self.literal = LiteralState::new(kind, abs);
                            self.phase = Phase::InLiteral;
                            i += 1;
                        }
                        b'-' | b'0'..=b'9' => {
                            self.number = NumberState::first(b, abs);
                            self.phase = Phase::InNumber;
                            i += 1;
                        }
                        _ => {
                            return Err(
                                self.make_error(StreamingErrorKind::UnexpectedCharacter, abs)
                            );
                        }
                    }
                }
                Phase::ExpectObjectKey => {
                    if is_whitespace(b) {
                        i += 1;
                        continue;
                    }
                    match b {
                        b'"' => {
                            self.role = StringRole::Key;
                            self.string_start = abs;
                            self.phase = Phase::InString;
                            i += 1;
                        }
                        b'}' => {
                            self.stack.pop();
                            self.after_value(abs + 1);
                            i += 1;
                        }
                        _ => {
                            return Err(self.make_error(StreamingErrorKind::ExpectedObjectKey, abs));
                        }
                    }
                }
                Phase::ExpectObjectKeyAfterComma => {
                    if is_whitespace(b) {
                        i += 1;
                        continue;
                    }
                    if b == b'"' {
                        self.role = StringRole::Key;
                        self.string_start = abs;
                        self.phase = Phase::InString;
                        i += 1;
                    } else {
                        return Err(self.make_error(StreamingErrorKind::ExpectedObjectKey, abs));
                    }
                }
                Phase::ExpectColon => {
                    if is_whitespace(b) {
                        i += 1;
                        continue;
                    }
                    if b == b':' {
                        self.phase = Phase::ExpectValue;
                        i += 1;
                    } else {
                        return Err(self.make_error(StreamingErrorKind::ExpectedObjectColon, abs));
                    }
                }
                Phase::ObjectAfterValue => {
                    if is_whitespace(b) {
                        i += 1;
                        continue;
                    }
                    match b {
                        b',' => {
                            self.phase = Phase::ExpectObjectKeyAfterComma;
                            i += 1;
                        }
                        b'}' => {
                            self.stack.pop();
                            self.after_value(abs + 1);
                            i += 1;
                        }
                        _ => {
                            return Err(self.make_error(StreamingErrorKind::ExpectedObjectEnd, abs));
                        }
                    }
                }
                Phase::ArrayFirst => {
                    if is_whitespace(b) {
                        i += 1;
                        continue;
                    }
                    if b == b']' {
                        self.stack.pop();
                        self.after_value(abs + 1);
                        i += 1;
                    } else {
                        self.phase = Phase::ExpectValue;
                        // `i` is unchanged; the next iteration reprocesses this
                        // byte as the first array element value.
                    }
                }
                Phase::ArrayAfterValue => {
                    if is_whitespace(b) {
                        i += 1;
                        continue;
                    }
                    match b {
                        b',' => {
                            self.phase = Phase::ExpectValue;
                            i += 1;
                        }
                        b']' => {
                            self.stack.pop();
                            self.after_value(abs + 1);
                            i += 1;
                        }
                        _ => {
                            return Err(self.make_error(StreamingErrorKind::ExpectedArrayEnd, abs));
                        }
                    }
                }
                Phase::InString => {
                    let next = self.scan_string(i, eof)?;
                    match next {
                        StringScan::Closed(j) => i = j,
                        StringScan::Tail => return Ok(ScanEnd::AllConsumed),
                        StringScan::NeedMore(retain_at) => {
                            return Ok(ScanEnd::Retain(retain_at));
                        }
                        StringScan::EofError(err) => return Err(err),
                    }
                }
                Phase::InNumber => match self.number.step(b) {
                    NumStep::Accept => i += 1,
                    NumStep::Ended => {
                        // The number is complete before this delimiter; move to
                        // the after-value phase and reprocess the delimiter.
                        self.after_value(self.number.end);
                    }
                    NumStep::Invalid => {
                        return Err(
                            self.make_error(StreamingErrorKind::InvalidNumber, self.number.start)
                        );
                    }
                },
                Phase::InLiteral => {
                    let Ok(complete) = self.literal.step(b) else {
                        return Err(
                            self.make_error(StreamingErrorKind::InvalidLiteral, self.literal.start)
                        );
                    };
                    i += 1;
                    if complete {
                        self.after_value(abs + 1);
                    }
                }
                Phase::Failed => {
                    // The current document failed; recovery must run before
                    // another normal scan.
                    return Err(self.make_error(StreamingErrorKind::UnexpectedEof, abs));
                }
            }
        }
        Ok(ScanEnd::AllConsumed)
    }

    /// Scans string content starting at buffer index `start`.
    #[allow(clippy::too_many_lines)] // escape/surrogate decision table
    fn scan_string(&mut self, start: usize, eof: bool) -> Result<StringScan, StreamingError> {
        let mut j = start;
        while j < self.buf.len() {
            let b = self.buf[j];
            let abs = self.base.saturating_add(j as u64);
            if b == b'"' {
                // Closing quote: the string token ends here.
                match self.role {
                    StringRole::Key => self.phase = Phase::ExpectColon,
                    StringRole::Value => self.after_value(abs + 1),
                }
                return Ok(StringScan::Closed(j + 1));
            }
            if b == b'\\' {
                let esc_abs = abs;
                // A backslash needs at least the escape character.
                if j + 1 >= self.buf.len() {
                    if eof {
                        return Ok(StringScan::EofError(
                            self.make_error(StreamingErrorKind::UnexpectedEof, esc_abs),
                        ));
                    }
                    return Ok(StringScan::NeedMore(j));
                }
                let esc = self.buf[j + 1];
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        j += 2;
                    }
                    b'u' => {
                        // A full `\uXXXX` is six bytes.
                        if j + 6 > self.buf.len() {
                            if eof {
                                return Ok(StringScan::EofError(
                                    self.make_error(StreamingErrorKind::UnexpectedEof, esc_abs),
                                ));
                            }
                            return Ok(StringScan::NeedMore(j));
                        }
                        let Ok(cp1) = parse_hex4(&self.buf[j + 2..j + 6]) else {
                            return Err(
                                self.make_error(StreamingErrorKind::InvalidUnicodeEscape, esc_abs)
                            );
                        };
                        if is_low_surrogate(cp1) {
                            return Err(
                                self.make_error(StreamingErrorKind::LoneLowSurrogate, esc_abs)
                            );
                        }
                        if is_high_surrogate(cp1) {
                            // The byte immediately after the high escape must be
                            // the backslash that starts the required low
                            // `\uXXXX`. If that byte has not arrived yet, retain
                            // the high escape and wait for the next chunk. If
                            // it is present but is not a backslash, the high
                            // surrogate is definitively unpaired and the error
                            // is anchored at this high escape's start.
                            if j + 6 >= self.buf.len() {
                                if eof {
                                    return Err(self.make_error(
                                        StreamingErrorKind::LoneHighSurrogate,
                                        esc_abs,
                                    ));
                                }
                                return Ok(StringScan::NeedMore(j));
                            }
                            if self.buf[j + 6] != b'\\' {
                                return Err(
                                    self.make_error(StreamingErrorKind::LoneHighSurrogate, esc_abs)
                                );
                            }
                            // The follow-up `\uXXXX` occupies another six bytes.
                            if j + 12 > self.buf.len() {
                                if eof {
                                    return Err(self.make_error(
                                        StreamingErrorKind::LoneHighSurrogate,
                                        esc_abs,
                                    ));
                                }
                                // Retain from the start of the high escape so the
                                // pair is re-evaluated when the next chunk arrives.
                                return Ok(StringScan::NeedMore(j));
                            }
                            if self.buf[j + 7] != b'u' {
                                return Err(
                                    self.make_error(StreamingErrorKind::LoneHighSurrogate, esc_abs)
                                );
                            }
                            let second_start = j + 6;
                            let Ok(cp2) = parse_hex4(&self.buf[j + 8..j + 12]) else {
                                return Err(self.make_error(
                                    StreamingErrorKind::InvalidUnicodeEscape,
                                    self.base.saturating_add(second_start as u64),
                                ));
                            };
                            if !is_low_surrogate(cp2) {
                                // The high escape is the start of the failed
                                // surrogate attempt and is the mandated anchor.
                                return Err(
                                    self.make_error(StreamingErrorKind::LoneHighSurrogate, esc_abs)
                                );
                            }
                            j += 12;
                        } else {
                            j += 6;
                        }
                    }
                    _ => {
                        return Err(self.make_error(StreamingErrorKind::InvalidEscape, esc_abs));
                    }
                }
            } else if b < 0x20 {
                return Err(self.make_error(StreamingErrorKind::UnescapedControl, abs));
            } else if b >= 0x80 {
                let len = utf8_lead_len(b);
                if len == 0 {
                    return Err(self.make_error(StreamingErrorKind::InvalidUtf8, abs));
                }
                if j + len > self.buf.len() {
                    if eof {
                        return Err(self.make_error(StreamingErrorKind::UnexpectedEof, abs));
                    }
                    return Ok(StringScan::NeedMore(j));
                }
                if !valid_utf8_sequence(&self.buf[j..j + len]) {
                    return Err(self.make_error(StreamingErrorKind::InvalidUtf8, abs));
                }
                j += len;
            } else {
                j += 1;
            }
        }
        Ok(StringScan::Tail)
    }

    /// Resynchronizes after a failure by scanning the remainder of the failed
    /// document to its top-level boundary, then hands the buffered tail to a
    /// fresh normal machine.
    fn scan_resync(&mut self) -> Result<(), StreamingError> {
        let Some(mut rs) = self.recovery.take() else {
            return Ok(());
        };
        let start = self.resync_cursor.min(self.buf.len());
        let mut i = start;
        while i < self.buf.len() {
            let b = self.buf[i];
            if rs.in_string {
                if b == b'\\' {
                    rs.backslash_parity = !rs.backslash_parity;
                } else {
                    if b == b'"' && !rs.backslash_parity {
                        rs.in_string = false;
                    }
                    rs.backslash_parity = false;
                }
            } else {
                match b {
                    b'"' => rs.in_string = true,
                    b'{' | b'[' => rs.depth += 1,
                    b'}' | b']' => {
                        if rs.depth > 0 {
                            rs.depth -= 1;
                        }
                        if rs.depth == 0 {
                            // The failed document ends after this bracket.
                            let mut j = i + 1;
                            while j < self.buf.len() && is_whitespace(self.buf[j]) {
                                j += 1;
                            }
                            if j >= self.buf.len() {
                                // No byte of the next document is buffered yet.
                                self.base = self.base.saturating_add(self.buf.len() as u64);
                                self.buf.clear();
                                self.resync_cursor = 0;
                                self.reset_document_machine();
                                return Ok(());
                            }
                            // Hand `buf[j..]` (the next document's first bytes)
                            // to a pristine machine.
                            self.base = self.base.saturating_add(j as u64);
                            self.buf.drain(..j);
                            self.resync_cursor = 0;
                            self.reset_document_machine();
                            return match self.scan_normal(false) {
                                Ok(ScanEnd::AllConsumed) => {
                                    self.base = self.base.saturating_add(self.buf.len() as u64);
                                    self.buf.clear();
                                    Ok(())
                                }
                                Ok(ScanEnd::Retain(retain_at)) => {
                                    self.base = self.base.saturating_add(retain_at as u64);
                                    self.buf.drain(..retain_at);
                                    Ok(())
                                }
                                Err(err) => {
                                    self.arm_failure(err.clone());
                                    Err(err)
                                }
                            };
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        // Boundary not reached yet; the lexical context is fully incremental,
        // so the scanned bytes can be discarded.
        self.resync_cursor = 0;
        self.recovery = Some(rs);
        self.base = self.base.saturating_add(self.buf.len() as u64);
        self.buf.clear();
        Ok(())
    }
}

/// Result of a normal scan pass.
enum ScanEnd {
    /// Every byte was consumed into machine state.
    AllConsumed,
    /// Bytes from the given buffer index onward are an unfinished construct
    /// that must be retained and rescanned with the next chunk.
    Retain(usize),
}

/// What the string scanner found.
enum StringScan {
    /// The closing quote was consumed; value is the next cursor index.
    Closed(usize),
    /// The buffer ended while the string is still open.
    Tail,
    /// An unfinished escape/UTF-8 construct starts at the given index.
    NeedMore(usize),
    /// End-of-input mode produced a truncation error.
    EofError(StreamingError),
}

fn is_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn hex_value(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some(u32::from(b - b'0')),
        b'a'..=b'f' => Some(u32::from(b - b'a' + 10)),
        b'A'..=b'F' => Some(u32::from(b - b'A' + 10)),
        _ => None,
    }
}

fn parse_hex4(s: &[u8]) -> Result<u32, ()> {
    if s.len() != 4 {
        return Err(());
    }
    let mut value = 0u32;
    for &b in s {
        value = (value << 4) | hex_value(b).ok_or(())?;
    }
    Ok(value)
}

fn is_high_surrogate(cp: u32) -> bool {
    (0xD800..0xDC00).contains(&cp)
}

fn is_low_surrogate(cp: u32) -> bool {
    (0xDC00..0xE000).contains(&cp)
}

/// Length of the UTF-8 sequence starting with `b`, or 0 for an invalid lead
/// byte.
fn utf8_lead_len(b: u8) -> usize {
    match b {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 0,
    }
}

/// Validates a complete UTF-8 sequence (caller guarantees `s.len()` matches
/// the lead length). Enforces overlong encodings and surrogate code points.
fn valid_utf8_sequence(s: &[u8]) -> bool {
    let lead = s[0];
    let continuation = |b: u8| (0x80..=0xBF).contains(&b);
    match utf8_lead_len(lead) {
        1 => lead <= 0x7F,
        2 => s.len() == 2 && continuation(s[1]),
        3 => {
            s.len() == 3
                && continuation(s[1])
                && continuation(s[2])
                && match lead {
                    0xE0 => (0xA0..=0xBF).contains(&s[1]),
                    0xED => (0x80..=0x9F).contains(&s[1]), // reject surrogates
                    _ => true,
                }
        }
        4 => {
            s.len() == 4
                && continuation(s[1])
                && continuation(s[2])
                && continuation(s[3])
                && match lead {
                    0xF0 => (0x90..=0xBF).contains(&s[1]),
                    0xF4 => (0x80..=0x8F).contains(&s[1]),
                    _ => true,
                }
        }
        _ => false,
    }
}

/// Validates a complete byte slice as a (possibly concatenated) JSON stream in
/// one pass.
///
/// # Errors
///
/// Returns the first validation error, with its absolute position.
pub fn validate_bytes(bytes: &[u8]) -> Result<Vec<DocumentReport>, StreamingError> {
    let mut validator = StreamingValidator::new();
    validator.push(bytes)?;
    validator.finish()?;
    Ok(validator.documents().to_vec())
}

/// Feeds a chunk iterator through a [`StreamingValidator`], resynchronizing
/// after every failure so later documents are validated independently.
///
/// The returned [`DocumentOutcome`]s are in stream order. A rejected document
/// never contributes a report and its parse state is discarded before the
/// next document is attempted.
pub fn validate_recovering<I, B>(chunks: I, config: StreamConfig) -> Vec<DocumentOutcome>
where
    I: IntoIterator<Item = B>,
    B: AsRef<[u8]>,
{
    let mut validator = StreamingValidator::with_config(config);
    let mut outcomes = Vec::new();

    let drain = |v: &mut StreamingValidator, out: &mut Vec<DocumentOutcome>| {
        for report in v.drain_documents() {
            out.push(DocumentOutcome {
                ordinal: report.ordinal,
                start: report.start,
                result: Ok(report),
            });
        }
    };

    for chunk in chunks {
        if let Err(err) = validator.push(chunk.as_ref()) {
            outcomes.push(DocumentOutcome {
                ordinal: err.document_ordinal(),
                start: err.document_start(),
                result: Err(err),
            });
            // Recovery may immediately expose further bad documents already
            // buffered in the same chunk.
            loop {
                match validator.recover_next_document() {
                    Ok(()) => break,
                    Err(err) => {
                        outcomes.push(DocumentOutcome {
                            ordinal: err.document_ordinal(),
                            start: err.document_start(),
                            result: Err(err),
                        });
                    }
                }
            }
        }
        drain(&mut validator, &mut outcomes);
    }

    if let Err(err) = validator.finish() {
        // A failure at end of input belongs to the last attempted document.
        if !outcomes
            .last()
            .is_some_and(|o| o.result.as_ref().err().is_some_and(|e| e == &err))
        {
            outcomes.push(DocumentOutcome {
                ordinal: err.document_ordinal(),
                start: err.document_start(),
                result: Err(err),
            });
        }
    }
    drain(&mut validator, &mut outcomes);

    outcomes.sort_by_key(|o| o.ordinal);
    outcomes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_and_surrogate_ranges() {
        assert_eq!(parse_hex4(b"0041"), Ok(0x41));
        assert_eq!(parse_hex4(b"d83d"), Ok(0xD83D));
        assert!(parse_hex4(b"D8G0").is_err());
        assert!(is_high_surrogate(0xD800));
        assert!(is_low_surrogate(0xDFFF));
        assert!(!is_high_surrogate(0xDC00));
    }

    #[test]
    fn utf8_validation_rules() {
        assert!(valid_utf8_sequence(&[0xC3, 0xA9]));
        assert!(valid_utf8_sequence(&[0xF0, 0x9F, 0x98, 0x80]));
        assert!(!valid_utf8_sequence(&[0xC0, 0x80])); // overlong
        assert!(!valid_utf8_sequence(&[0xED, 0xA0, 0x80])); // surrogate
        assert!(!valid_utf8_sequence(&[0xF4, 0x90, 0x80, 0x80])); // too high
        assert_eq!(utf8_lead_len(0xFF), 0);
    }
}
