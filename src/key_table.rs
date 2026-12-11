//! Independent table of JSON object keys that preserves each key's exact
//! decimal identity.
//!
//! The parser's stage 1/stage 2 pipeline is optimized for tape construction and
//! does not retain source offsets for the strings it stores.  Key-range
//! decisions (an integer-typed map key that does not fit the target width)
//! therefore need a separate, authoritative view of the key set: this module
//! scans the document with a small lexical state machine and records, in
//! document order, every object key together with its byte span and its
//! decimal classification.
//!
//! Two entries share the exact same scanner core:
//!
//! * the complete-document entry [`KeyTable::scan`] / [`parse_key_table`];
//! * the chunked streaming entry [`KeyTableStream`] / [`read_key_table`],
//!   which accepts arbitrary chunk boundaries — including a split in the
//!   middle of a key's digits or quotes — and produces an identical table.
//!
//! Positions are byte offsets into the logical document (the concatenation of
//! all fed chunks).  A key error points at the **opening quote** of the first
//! key that violates the configured [`KeyBound`]; [`KeyError::content_position`]
//! additionally gives the first content byte (the optional sign or first
//! digit).  This matches the token-start convention used by the rest of
//! simd-json's error reporting.
//!
//! The table is transactional: [`parse_key_table`] and
//! [`KeyTableStream::finish`] return the table only after every key passes the
//! bound.  On failure no table is published and the stream can be
//! [`KeyTableStream::reset`] for a corrected retry or the next document.

use std::fmt;
use std::io::Read;
use std::slice;

use crate::{Error, ErrorType, Result};

/// Numeric envelope used when deciding whether an integer-like key is in
/// bounds.
///
/// Keys that are not strict JSON integers (for example `"name"` or the
/// non-canonical `"01"`) are always kept verbatim as ordinary string keys;
/// the bound only rejects canonical decimal keys whose value cannot be
/// represented.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeyBound {
    /// Preserve every decimal identity verbatim; never reject on magnitude.
    Verbatim,
    /// Accept canonical JSON integers in the 128-bit envelope
    /// (`-2^127..=2^128-1`).  Longer decimal keys are truly out of bounds.
    #[default]
    Precise128,
    /// Only the unsigned 64-bit range `0..=u64::MAX`.
    U64,
    /// Only the signed 64-bit range `i64::MIN..=i64::MAX`.
    I64,
    /// Only the unsigned 128-bit range `0..=u128::MAX`.
    U128,
    /// Only the signed 128-bit range `i128::MIN..=i128::MAX`.
    I128,
}

impl KeyBound {
    /// Returns `true` when `text` is a canonical JSON integer that fits this
    /// bound.
    #[must_use]
    pub fn accepts_decimal(self, text: &str) -> bool {
        match self {
            Self::Verbatim => true,
            Self::Precise128 => text.parse::<u128>().is_ok() || text.parse::<i128>().is_ok(),
            Self::U64 => text.parse::<u64>().is_ok(),
            Self::I64 => text.parse::<i64>().is_ok(),
            Self::U128 => text.parse::<u128>().is_ok(),
            Self::I128 => text.parse::<i128>().is_ok(),
        }
    }
}

/// The bounded integer value carried by a canonical decimal key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyInteger {
    /// A non-negative value that fit the unsigned side of the envelope.
    Unsigned(u128),
    /// A negative value that fit the signed side of the envelope.
    Signed(i128),
}

/// Decimal classification of one key's raw content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecimalIdentity {
    /// The exact decimal text as it appeared between the quotes.
    pub text: String,
    /// Whether `text` follows strict JSON integer syntax
    /// (`0` or `-?(0|[1-9][0-9]*)` without the redundant `0` alternative).
    pub json_integer_syntax: bool,
    /// The parsed bounded value when the text is a canonical integer inside
    /// the 128-bit envelope; `None` for text that overflows 128 bits.
    pub integer: Option<KeyInteger>,
    /// Number of decimal digits, excluding the optional leading `-`.
    pub digit_count: usize,
}

/// One object key recorded by the independent key table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyRecord {
    /// Ordinal of this key among **all** object keys in document order
    /// (including keys of nested objects).
    pub ordinal: usize,
    /// Byte offset of the key token's opening `"`.
    pub quote_offset: usize,
    /// Byte offset of the first content byte (`quote_offset + 1`).
    pub content_offset: usize,
    /// Byte offset of the closing `"`.
    pub close_quote_offset: usize,
    /// Exact key content scanned between the quotes (raw source bytes,
    /// lossily decoded as UTF-8).  For the fixed decimal samples this is the
    /// verbatim decimal identity.
    pub key: String,
    /// Decimal classification when the content is a canonical decimal integer.
    pub decimal: Option<DecimalIdentity>,
}

impl KeyRecord {
    /// The canonical error position for this key: the opening quote.
    #[must_use]
    #[inline]
    pub fn position(&self) -> usize {
        self.quote_offset
    }

    /// The verbatim key text.
    #[must_use]
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.key
    }

    /// Returns the decimal identity of this key when it is a canonical JSON
    /// integer.
    #[must_use]
    #[inline]
    pub fn decimal(&self) -> Option<&DecimalIdentity> {
        self.decimal.as_ref()
    }
}

/// Why a key violated the configured bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyErrorKind {
    /// A canonical JSON integer key exceeded the configured numeric bound.
    Overflow,
}

/// The first key that violates a [`KeyBound`], with its table-indicated
/// position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyError {
    /// Position of the key token's opening quote.
    pub position: usize,
    /// Position of the first content byte (sign or first digit).
    pub content_position: usize,
    /// The verbatim text of the offending key.
    pub key: String,
    /// The bound that was applied.
    pub bound: KeyBound,
    /// The kind of violation.
    pub kind: KeyErrorKind,
}

impl KeyError {
    /// Converts this table error into the crate's parser [`Error`], preserving
    /// the first-offending-key position as reported by the table.
    #[must_use]
    pub fn into_simd_error(self) -> Error {
        Error::new(self.position, None, ErrorType::InvalidNumber)
    }
}

impl fmt::Display for KeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "integer object key {:?} is out of bounds ({:?}) at byte {}",
            self.key, self.bound, self.position
        )
    }
}

impl std::error::Error for KeyError {}

impl From<KeyError> for Error {
    #[inline]
    fn from(error: KeyError) -> Self {
        error.into_simd_error()
    }
}

/// The independent, ordered table of every object key in a JSON document.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeyTable {
    records: Vec<KeyRecord>,
}

impl KeyTable {
    /// Build the table by independently scanning a complete document.
    #[must_use]
    pub fn scan(source: &[u8]) -> Self {
        let mut scanner = KeyTableScanner::new();
        scanner.push(source);
        scanner.finish_table()
    }

    /// Build a table from an iterator of chunks, as if the chunks were
    /// concatenated.  Chunk boundaries may fall anywhere, including inside a
    /// key's digits.
    pub fn from_chunks<'a, I>(chunks: I) -> Self
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        let mut scanner = KeyTableScanner::new();
        for chunk in chunks {
            scanner.push(chunk);
        }
        scanner.finish_table()
    }

    /// The recorded key records in document order.
    #[must_use]
    #[inline]
    pub fn records(&self) -> &[KeyRecord] {
        &self.records
    }

    /// Iterator over the recorded keys.
    pub fn iter(&self) -> slice::Iter<'_, KeyRecord> {
        self.records.iter()
    }

    /// Number of object keys in the table (including nested objects).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the table contains no keys.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Returns the first record (in document order) that violates `bound`.
    #[must_use]
    pub fn first_violation(&self, bound: KeyBound) -> Option<KeyError> {
        self.records
            .iter()
            .find_map(|record| violation(record, bound))
    }

    /// Validates every key against `bound`, returning the first violation.
    ///
    /// # Errors
    ///
    /// Returns the [`KeyError`] of the earliest offending key.
    pub fn validate(&self, bound: KeyBound) -> std::result::Result<(), KeyError> {
        match self.first_violation(bound) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

impl IntoIterator for KeyTable {
    type Item = KeyRecord;
    type IntoIter = std::vec::IntoIter<KeyRecord>;

    fn into_iter(self) -> Self::IntoIter {
        self.records.into_iter()
    }
}

impl<'a> IntoIterator for &'a KeyTable {
    type Item = &'a KeyRecord;
    type IntoIter = slice::Iter<'a, KeyRecord>;

    fn into_iter(self) -> Self::IntoIter {
        self.records.iter()
    }
}

/// Stateful lexical scanner that builds a [`KeyTable`] from arbitrarily split
/// chunks.
///
/// The scanner keeps the active string's content and escape state across
/// [`KeyTableScanner::push`] calls, so a key whose digits or quotes span chunk
/// boundaries is reassembled exactly once.
#[derive(Debug, Default)]
pub struct KeyTableScanner {
    records: Vec<KeyRecord>,
    mode: ScanMode,
    quote_offset: usize,
    content: Vec<u8>,
    escaped: bool,
    pending: Option<PendingKey>,
    fed: usize,
    ordinal: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ScanMode {
    #[default]
    Normal,
    InString,
}

#[derive(Debug)]
struct PendingKey {
    quote_offset: usize,
    close_offset: usize,
    content: Vec<u8>,
}

impl KeyTableScanner {
    /// Creates an empty scanner.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds the next chunk of document bytes.
    ///
    /// Offsets are tracked relative to the concatenation of all chunks fed so
    /// far.
    pub fn push(&mut self, chunk: &[u8]) {
        for &byte in chunk {
            let position = self.fed;
            self.fed += 1;
            self.step(byte, position);
        }
    }

    /// Number of logical document bytes fed so far.
    #[must_use]
    #[inline]
    pub fn fed_len(&self) -> usize {
        self.fed
    }

    /// Discards all scanner state and records so the same scanner can parse a
    /// corrected document or the next document in a sequence.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Finishes scanning and returns the table accumulated so far.
    ///
    /// A document truncated inside a string leaves that unfinished string
    /// unrecorded; the main JSON parser reports the corresponding syntax/EOF
    /// error.
    pub fn finish_table(&mut self) -> KeyTable {
        let records = std::mem::take(&mut self.records);
        KeyTable { records }
    }

    fn step(&mut self, byte: u8, position: usize) {
        match self.mode {
            ScanMode::Normal => match byte {
                b'"' => {
                    self.mode = ScanMode::InString;
                    self.quote_offset = position;
                    self.content.clear();
                    self.escaped = false;
                    // The previous closed string, if any, was a value token
                    // (or otherwise not followed by a colon).
                    self.pending = None;
                }
                b':' => {
                    if let Some(pending) = self.pending.take() {
                        self.commit_key(pending);
                    }
                }
                b' ' | b'\t' | b'\n' | b'\r' => {
                    // Whitespace between a key's closing quote and its colon.
                }
                _ => {
                    self.pending = None;
                }
            },
            ScanMode::InString => {
                if self.escaped {
                    // Keep escape sequences verbatim in the raw content.
                    self.content.push(byte);
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.content.push(byte);
                    self.escaped = true;
                } else if byte == b'"' {
                    let content = std::mem::take(&mut self.content);
                    self.mode = ScanMode::Normal;
                    self.pending = Some(PendingKey {
                        quote_offset: self.quote_offset,
                        close_offset: position,
                        content,
                    });
                } else {
                    self.content.push(byte);
                }
            }
        }
    }

    fn commit_key(&mut self, pending: PendingKey) {
        let PendingKey {
            quote_offset,
            close_offset,
            content,
        } = pending;
        // Consume the assembled key bytes so the record owns the exact identity.
        let key = match String::from_utf8(content) {
            Ok(key) => key,
            Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
        };
        let decimal = classify_decimal(&key);
        let record = KeyRecord {
            ordinal: self.ordinal,
            quote_offset,
            content_offset: quote_offset + 1,
            close_quote_offset: close_offset,
            key,
            decimal,
        };
        self.ordinal += 1;
        self.records.push(record);
    }
}

/// Full-document entry: builds the independent key table and validates every
/// integer-like key against `bound` atomically.
///
/// # Errors
///
/// Returns the [`KeyError`] pointing at the first key that violates `bound`.
/// No [`KeyTable`] is returned on failure, so no partial key set is published.
pub fn parse_key_table(source: &[u8], bound: KeyBound) -> std::result::Result<KeyTable, KeyError> {
    let table = KeyTable::scan(source);
    table.validate(bound)?;
    Ok(table)
}

/// Stateful streaming entry for chunked key-table parsing.
///
/// Feed arbitrary chunks with [`KeyTableStream::push`] and call
/// [`KeyTableStream::finish`] when the document is complete.  The result is
/// identical to [`parse_key_table`] on the concatenated bytes for every chunk
/// decomposition.
#[derive(Debug)]
pub struct KeyTableStream {
    scanner: KeyTableScanner,
    bound: KeyBound,
}

impl KeyTableStream {
    /// Creates a stream applying `bound`.
    #[must_use]
    pub fn new(bound: KeyBound) -> Self {
        Self {
            scanner: KeyTableScanner::new(),
            bound,
        }
    }

    /// Feeds one chunk of the document.
    pub fn push(&mut self, chunk: &[u8]) {
        self.scanner.push(chunk);
    }

    /// Number of logical bytes fed so far.
    #[must_use]
    pub fn fed_bytes(&self) -> usize {
        self.scanner.fed_len()
    }

    /// Finishes the document and returns the validated table.
    ///
    /// On a bound violation the error identifies the first offending key and
    /// no table is returned.  Call [`KeyTableStream::reset`] before feeding a
    /// corrected document or the next document.
    ///
    /// # Errors
    ///
    /// Returns the first [`KeyError`] found by the independent table.
    pub fn finish(&mut self) -> std::result::Result<KeyTable, KeyError> {
        let table = self.scanner.finish_table();
        table.validate(self.bound)?;
        Ok(table)
    }

    /// Discards the staged document and resets all ordinal/offset state.
    pub fn reset(&mut self) {
        self.scanner.reset();
    }
}

/// Streaming [`Read`] entry: reads `rdr` in chunks of at most `chunk_size`
/// bytes and drives the chunk-safe key table.
///
/// `chunk_size` is clamped to at least 1, so callers can exercise every byte
/// boundary (for example `chunk_size = 1`).
///
/// # Errors
///
/// Returns an [`ErrorType::Io`] error if reading fails, or the first key
/// [`KeyError`] (converted to a crate [`Error`] with the table position) when
/// a key violates `bound`.
pub fn read_key_table<R: Read>(mut rdr: R, chunk_size: usize, bound: KeyBound) -> Result<KeyTable> {
    let chunk_size = chunk_size.max(1);
    let mut stream = KeyTableStream::new(bound);
    let mut buffer = vec![0_u8; chunk_size];
    loop {
        let read = match rdr.read(&mut buffer) {
            Ok(read) => read,
            Err(error) => return Err(Error::generic(ErrorType::Io(error))),
        };
        if read == 0 {
            break;
        }
        stream.push(&buffer[..read]);
    }
    stream.finish().map_err(Error::from)
}

/// Classifies a key's raw text as a canonical JSON integer and computes its
/// 128-bit value when it fits.
fn classify_decimal(text: &str) -> Option<DecimalIdentity> {
    let bytes = text.as_bytes();
    let digits: &[u8] = match bytes {
        [b'0'] => bytes,
        [b'1'..=b'9', rest @ ..] if rest.iter().all(u8::is_ascii_digit) => bytes,
        [b'-', b'1'..=b'9', rest @ ..] if rest.iter().all(u8::is_ascii_digit) => &bytes[1..],
        _ => return None,
    };

    let digit_count = digits.len();
    let integer = if bytes.first() == Some(&b'-') {
        text.parse::<i128>().ok().map(KeyInteger::Signed)
    } else {
        text.parse::<u128>().ok().map(KeyInteger::Unsigned)
    };

    Some(DecimalIdentity {
        text: text.to_owned(),
        json_integer_syntax: true,
        integer,
        digit_count,
    })
}

/// Returns the violation for `record` under `bound`, if any.
fn violation(record: &KeyRecord, bound: KeyBound) -> Option<KeyError> {
    let decimal = record.decimal.as_ref()?;
    if bound.accepts_decimal(&decimal.text) {
        return None;
    }
    Some(KeyError {
        position: record.quote_offset,
        content_position: record.content_offset,
        key: record.key.clone(),
        bound,
        kind: KeyErrorKind::Overflow,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn classifies_fixed_samples() {
        let cases: &[(&str, Option<KeyInteger>)] = &[
            ("0", Some(KeyInteger::Unsigned(0))),
            ("1", Some(KeyInteger::Unsigned(1))),
            (
                "18446744073709551615",
                Some(KeyInteger::Unsigned(u128::from(u64::MAX))),
            ),
            (
                "-9223372036854775808",
                Some(KeyInteger::Signed(i128::from(i64::MIN))),
            ),
            (
                "340282366920938463463374607431768211455",
                Some(KeyInteger::Unsigned(u128::MAX)),
            ),
            (
                "-170141183460469231731687303715884105728",
                Some(KeyInteger::Signed(i128::MIN)),
            ),
            (
                "12345678901234567890123456789012345678",
                Some(KeyInteger::Unsigned(
                    "12345678901234567890123456789012345678"
                        .parse::<u128>()
                        .expect("38-digit sample fits u128"),
                )),
            ),
        ];
        for (text, expected) in cases {
            let identity = classify_decimal(text).unwrap_or_else(|| panic!("{text}"));
            assert_eq!(identity.integer, *expected, "sample {text}");
            assert!(identity.json_integer_syntax);
        }

        let oob = "9".repeat(100);
        let oob_neg = format!("-{oob}");
        for bad in [oob.as_str(), oob_neg.as_str()] {
            let identity = classify_decimal(bad).expect("syntactically decimal");
            assert_eq!(identity.integer, None, "128-bit overflow: {bad}");
        }

        // Non-canonical / non-integer key text is not a decimal identity.
        for non_decimal in ["01", "-0", "+1", "1x", "", "-", "name", "1.0", "1e3"] {
            assert!(classify_decimal(non_decimal).is_none(), "{non_decimal}");
        }
    }

    #[test]
    fn chunk_scan_matches_one_shot_for_every_boundary() {
        let doc = br#"{"1":1,"0":0,"18446744073709551615":2,"-7":3,"12345678901234567890123456789012345678":4,"name":"x","340282366920938463463374607431768211455":6}"#;
        let expected = KeyTable::scan(doc);
        for chunk_size in 1..=doc.len() {
            let streamed = KeyTable::from_chunks(doc.chunks(chunk_size));
            assert_eq!(streamed, expected, "chunk size {chunk_size}");

            let mut stream = KeyTableStream::new(KeyBound::Precise128);
            for chunk in doc.chunks(chunk_size) {
                stream.push(chunk);
            }
            let table = stream.finish().expect("all keys in envelope");
            assert_eq!(table, expected, "stream chunk size {chunk_size}");
        }
    }

    #[test]
    fn first_overflow_position_and_atomic_failure() {
        let big45 = "9".repeat(45);
        let big100 = "9".repeat(100);
        let doc = format!(r#"{{"1":1,"{big45}":2,"{big100}":3,"9":4}}"#);
        let table = KeyTable::scan(doc.as_bytes());
        let error = table
            .first_violation(KeyBound::Precise128)
            .expect("45-digit key overflows 128 bits");
        let quote_pos = doc
            .find(&format!("\"{big45}\""))
            .expect("offending key present in document");
        assert_eq!(error.position, quote_pos);
        assert_eq!(error.content_position, quote_pos + 1);
        assert_eq!(error.key, big45);

        // The atomic entry exposes no table on failure.
        assert!(parse_key_table(doc.as_bytes(), KeyBound::Precise128).is_err());

        // A 38-digit key beyond u64 but inside the 128 envelope is accepted.
        let ok = r#"{"12345678901234567890123456789012345678":1}"#;
        assert!(parse_key_table(ok.as_bytes(), KeyBound::Precise128).is_ok());
        assert!(parse_key_table(ok.as_bytes(), KeyBound::U64).is_err());
    }

    #[test]
    fn records_nested_keys_in_document_order_with_offsets() {
        let doc = r#"{"outer":{"inner":1,"deep":{"x":2}},"arr":[{"k":3}],"tail":4}"#;
        let table = KeyTable::scan(doc.as_bytes());
        let keys: Vec<(&str, usize)> = table
            .records()
            .iter()
            .map(|r| (r.key.as_str(), r.quote_offset))
            .collect();
        assert_eq!(
            keys,
            vec![
                ("outer", doc.find("\"outer\"").unwrap()),
                ("inner", doc.find("\"inner\"").unwrap()),
                ("deep", doc.find("\"deep\"").unwrap()),
                ("x", doc.find("\"x\"").unwrap()),
                ("arr", doc.find("\"arr\"").unwrap()),
                ("k", doc.find("\"k\"").unwrap()),
                ("tail", doc.find("\"tail\"").unwrap()),
            ]
        );
        // Every recorded span is internally consistent.
        for record in table.records() {
            assert_eq!(doc.as_bytes()[record.quote_offset], b'"');
            assert_eq!(doc.as_bytes()[record.close_quote_offset], b'"');
            assert_eq!(record.content_offset, record.quote_offset + 1);
        }

        // The same table survives a one-byte-at-a-time chunk feed.
        let streamed = KeyTable::from_chunks(doc.as_bytes().chunks(1));
        assert_eq!(streamed, table);
    }

    #[test]
    fn stream_reset_isolates_retry_and_next_document() {
        let bad = format!(r#"{{"a":1,"{}":2}}"#, "9".repeat(100));
        let mut stream = KeyTableStream::new(KeyBound::Precise128);
        stream.push(&bad.as_bytes()[..10]);
        stream.push(&bad.as_bytes()[10..]);
        assert!(stream.finish().is_err());

        stream.reset();
        let corrected = r#"{"a":1,"12345678901234567890123456789012345678":2}"#;
        for chunk in corrected.as_bytes().chunks(3) {
            stream.push(chunk);
        }
        let table = stream.finish().expect("corrected retry succeeds");
        assert_eq!(
            table
                .records()
                .iter()
                .map(|r| r.key.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "12345678901234567890123456789012345678"]
        );

        stream.reset();
        stream.push(br#"{"next":"doc","b":[1,2]}"#);
        let next = stream.finish().expect("next document");
        assert_eq!(
            next.records()
                .iter()
                .map(|r| r.key.as_str())
                .collect::<Vec<_>>(),
            vec!["next", "b"]
        );
    }
}
