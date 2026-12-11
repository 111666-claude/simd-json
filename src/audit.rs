//! Duplicate-key audit for JSON objects.
//!
//! The regular DOM entry points ([`crate::to_owned_value`],
//! [`crate::to_borrowed_value`]) fold repeated object keys through the generic
//! map: every occurrence is inserted in source order and the map keeps the
//! value selected by its override rule (last write wins). Once folded, the
//! earlier occurrences - their byte positions, their values and the order in
//! which they appeared - are no longer observable through the map.
//!
//! This module provides the missing audit sidecar. For a document that parses
//! successfully it returns a [`DuplicateKeyReport`] containing, for every
//! repeated root object key:
//!
//! * every occurrence in key appearance order, with its exact byte offsets and
//!   the value parsed at that occurrence ([`KeyOccurrence`]);
//! * the conflicting key group ([`KeyConflict`]), including the value the
//!   object's existing override rule adopts - which is exactly the value found
//!   in the parsed document map;
//! * the deterministic group order (first appearance of the key).
//!
//! # Transactional publication
//!
//! A report is built in two phases. The whole document is parsed with the same
//! stage-1/stage-2 engine as the one-shot entry points first; only after that
//! succeeds are positions scanned and the conflict list assembled. If parsing
//! fails - for example on a truncated tail - [`audit_duplicate_keys`] returns
//! the parser error and no [`DuplicateKeyReport`] exists. The reusable
//! [`DuplicateKeyAuditor`] additionally keeps the last *published* report in a
//! cache slot: a failed audit never replaces it with a half-collected conflict
//! list, and retrying the same bytes always reproduces the same order.
//!
//! # Example
//!
//! ```
//! use simd_json::audit::audit_duplicate_keys;
//! use simd_json::prelude::*;
//!
//! let input = br#"{"id": 1, "dup": "first", "ok": true, "dup": "second"}"#;
//! let report = audit_duplicate_keys(input).expect("valid document");
//! assert_eq!(report.conflicts.len(), 1);
//! let conflict = &report.conflicts[0];
//! assert_eq!(conflict.key, "dup");
//! assert_eq!(conflict.count, 2);
//! assert_eq!(conflict.positions(), vec![10, 38]);
//! // The final value follows the map's last-write-wins rule.
//! assert_eq!(conflict.final_value.as_str(), Some("second"));
//! assert_eq!(conflict.occurrences[0].value.as_str(), Some("first"));
//! assert_eq!(conflict.occurrences[1].value.as_str(), Some("second"));
//! ```

use std::fmt;

use value_trait::base::ValueAsObject as _;

use crate::value::OwnedValue;
use crate::{Error, ErrorType, Result};

/// One observed occurrence of a root object key.
///
/// Offsets are zero-based byte indices into the original input slice, using the
/// same coordinate convention as [`Error::index`](crate::Error::index).
#[derive(Debug, Clone, PartialEq)]
pub struct KeyOccurrence {
    /// Decoded key text (JSON escapes such as `\uXXXX` are unescaped).
    pub key: String,
    /// Zero-based ordinal of this key/value pair among all pairs of the root
    /// object, counting unique and repeated keys alike, in source order.
    pub pair_index: usize,
    /// Zero-based ordinal of this occurrence among all occurrences of the same
    /// key (`0` for the first appearance).
    pub occurrence_index: usize,
    /// Byte offset of the opening quote of the key token - the occurrence's
    /// position in the document.
    pub key_offset: usize,
    /// Byte offset immediately after the closing quote of the key token.
    pub key_end: usize,
    /// Byte offset of the first byte of the value token.
    pub value_offset: usize,
    /// Byte offset immediately after the last byte of the value token.
    pub value_end: usize,
    /// The value carried by this occurrence, parsed with the crate's regular
    /// engine from exactly the value span.
    pub value: OwnedValue,
}

impl KeyOccurrence {
    /// Byte position of the key's opening quote.
    #[must_use]
    pub fn position(&self) -> usize {
        self.key_offset
    }

    /// The inclusive byte span of the key token (opening quote through closing
    /// quote), as `(start, end_exclusive)`.
    #[must_use]
    pub fn key_span(&self) -> (usize, usize) {
        (self.key_offset, self.key_end)
    }

    /// The byte span of the value token, as `(start, end_exclusive)`.
    #[must_use]
    pub fn value_span(&self) -> (usize, usize) {
        (self.value_offset, self.value_end)
    }
}

/// All occurrences of one repeated key, grouped in source order.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyConflict {
    /// The decoded key shared by every occurrence.
    pub key: String,
    /// Number of occurrences (always at least two).
    pub count: usize,
    /// Every occurrence in key appearance order.
    pub occurrences: Vec<KeyOccurrence>,
    /// The value the object's override rule adopts for this key.
    ///
    /// The generic map inserts every pair and applies last-write-wins, so this
    /// is the value of the final occurrence and is equal to the value found in
    /// the parsed document map.
    pub final_value: OwnedValue,
    /// Byte offset of the opening quote of the final (adopting) key occurrence.
    pub final_key_offset: usize,
    /// Byte offset of the first byte of the adopted value.
    pub final_value_offset: usize,
}

impl KeyConflict {
    /// Byte positions of every key occurrence, in appearance order.
    #[must_use]
    pub fn positions(&self) -> Vec<usize> {
        self.occurrences
            .iter()
            .map(KeyOccurrence::position)
            .collect()
    }

    /// The values of every occurrence, in appearance order.
    #[must_use]
    pub fn values(&self) -> Vec<&OwnedValue> {
        self.occurrences.iter().map(|o| &o.value).collect()
    }

    /// The last occurrence - the one whose value the map adopts.
    #[must_use]
    pub fn final_occurrence(&self) -> Option<&KeyOccurrence> {
        self.occurrences.last()
    }
}

/// The complete, atomically published duplicate-key audit report for one
/// document.
///
/// Groups are ordered by the first appearance of each conflicting key in the
/// source, so repeated audits of the same bytes yield identical ordering.
#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateKeyReport {
    /// Conflict groups in deterministic first-appearance order.
    pub conflicts: Vec<KeyConflict>,
    /// Every occurrence that belongs to a repeated key, flattened in global
    /// source order.
    pub duplicate_occurrences: Vec<KeyOccurrence>,
    /// Number of key/value pairs in the root object (`0` for an empty object
    /// and for a non-object root).
    pub pair_count: usize,
    /// Number of distinct keys that occur more than once.
    pub conflict_key_count: usize,
    /// Total number of occurrences belonging to repeated keys.
    pub duplicate_occurrence_count: usize,
    /// The canonical parsed document, built by the regular entry point with
    /// the object's last-wins override rule applied.
    pub document: OwnedValue,
    /// Length of the audited input in bytes.
    pub input_len: usize,
}

impl DuplicateKeyReport {
    /// Returns `true` when the root object has no repeated keys.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.conflicts.is_empty()
    }

    /// Returns the conflict group for `key`, if that key is repeated.
    #[must_use]
    pub fn conflict(&self, key: &str) -> Option<&KeyConflict> {
        self.conflicts.iter().find(|c| c.key == key)
    }

    /// Returns the ordered key positions for `key`, if it is repeated.
    #[must_use]
    pub fn key_positions(&self, key: &str) -> Option<Vec<usize>> {
        self.conflict(key).map(KeyConflict::positions)
    }

    /// A compact, order-stable signature of the audit: `(key, positions)` for
    /// every conflict group in report order. Useful for retry/determinism
    /// checks and for audit sinks that fingerprint a report.
    #[must_use]
    pub fn signature(&self) -> Vec<(String, Vec<usize>)> {
        self.conflicts
            .iter()
            .map(|c| (c.key.clone(), c.positions()))
            .collect()
    }
}

/// Alias for [`DuplicateKeyReport`], using the "audit report" vocabulary.
pub type DuplicateAuditReport = DuplicateKeyReport;

/// Alias for [`DuplicateKeyReport`], emphasizing the conflict list.
pub type ConflictReport = DuplicateKeyReport;

/// Alias for [`KeyConflict`].
pub type DuplicateKeyConflict = KeyConflict;

/// Alias for [`KeyOccurrence`].
pub type Occurrence = KeyOccurrence;

/// Alias for [`DuplicateKeyAuditor`] - the reusable, transactional audit cache.
pub type AuditCache = DuplicateKeyAuditor;

/// Alias for [`DuplicateKeyAuditor`].
pub type DuplicateKeyCache = DuplicateKeyAuditor;

impl fmt::Display for DuplicateKeyReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.conflicts.is_empty() {
            return write!(
                f,
                "duplicate-key audit: no duplicate keys ({} root pair(s), {} input byte(s))",
                self.pair_count, self.input_len
            );
        }
        writeln!(
            f,
            "duplicate-key audit: {} conflicting key(s), {} conflicting occurrence(s) \
             across {} root pair(s) and {} input byte(s):",
            self.conflict_key_count,
            self.duplicate_occurrence_count,
            self.pair_count,
            self.input_len
        )?;
        for conflict in &self.conflicts {
            write!(f, "  key {:?} at offsets", conflict.key)?;
            for (i, offset) in conflict.positions().iter().enumerate() {
                if i > 0 {
                    write!(f, ",")?;
                }
                write!(f, " {offset}")?;
            }
            writeln!(f, " -> adopted value {}", conflict.final_value)?;
        }
        Ok(())
    }
}

/// Reusable audit cache with transactional publication.
///
/// The auditor owns the last successfully published [`DuplicateKeyReport`].
/// Feed it documents through [`DuplicateKeyAuditor::audit`]:
///
/// * a successful audit replaces the cached report atomically and returns a
///   borrow of it;
/// * a failed audit (truncation, syntax error, ...) returns the parser error
///   and leaves the previously published report - and the absence of a report
///   for a fresh auditor - untouched. No half-collected conflict list is ever
///   visible through [`DuplicateKeyAuditor::report`] or
///   [`DuplicateKeyAuditor::take_report`].
///
/// Because every audit is deterministic and the input is borrowed immutably,
/// retrying a failed document reproduces the same error and, after a success,
/// the same conflict order.
#[derive(Debug, Default)]
pub struct DuplicateKeyAuditor {
    published: Option<DuplicateKeyReport>,
}

impl DuplicateKeyAuditor {
    /// Creates an empty auditor with no published report.
    #[must_use]
    pub fn new() -> Self {
        Self { published: None }
    }

    /// Audits one document and publishes the resulting report on success.
    ///
    /// # Errors
    ///
    /// Returns the regular parser error (with its absolute byte index and
    /// [`ErrorType`]) when `input` is not a valid JSON document. The previous
    /// published report is retained in that case.
    pub fn audit<'a>(&'a mut self, input: &[u8]) -> Result<&'a DuplicateKeyReport> {
        let report = audit_duplicate_keys(input)?;
        self.published = Some(report);
        match &self.published {
            Some(report) => Ok(report),
            None => Err(Error::generic(ErrorType::InternalError)),
        }
    }

    /// The last published report, if any.
    #[must_use]
    pub fn report(&self) -> Option<&DuplicateKeyReport> {
        self.published.as_ref()
    }

    /// Alias for [`DuplicateKeyAuditor::report`].
    #[must_use]
    pub fn published_report(&self) -> Option<&DuplicateKeyReport> {
        self.published.as_ref()
    }

    /// Returns whether a report is currently published.
    #[must_use]
    pub fn has_report(&self) -> bool {
        self.published.is_some()
    }

    /// Takes the published report out of the cache, leaving it empty.
    #[must_use]
    pub fn take_report(&mut self) -> Option<DuplicateKeyReport> {
        self.published.take()
    }

    /// Discards the published report.
    pub fn clear(&mut self) {
        self.published = None;
    }
}

/// Audits duplicate keys in `input` without retaining any state.
///
/// This is the stateless, one-shot entry point. It is deterministic: calling
/// it repeatedly on the same bytes yields equal reports (or equal errors).
///
/// # Errors
///
/// Returns the first parse error of the regular engine for invalid or truncated
/// input. In that case no conflict report is produced.
pub fn audit_duplicate_keys(input: &[u8]) -> Result<DuplicateKeyReport> {
    // Phase 1 - authoritative validation and canonical parse. The owned DOM
    // allocates its strings, so parsing a private copy never mutates the
    // caller's bytes and the pristine slice remains available for positioning.
    let mut document_buffer = input.to_vec();
    let document = crate::value::to_owned_value(&mut document_buffer)?;

    // Phase 2 - lexical position/order scan of the root object. This only runs
    // after the full document parsed, so every located span is well formed.
    let raw_occurrences = Scanner::new(input).scan_root_object_keys()?;

    // Phase 3 - materialize each occurrence value through the same engine.
    let mut occurrences = Vec::with_capacity(raw_occurrences.len());
    for raw in &raw_occurrences {
        let value = parse_value_span(input, raw.value_offset, raw.value_end)?;
        occurrences.push(KeyOccurrence {
            key: raw.key.clone(),
            pair_index: raw.pair_index,
            occurrence_index: 0,
            key_offset: raw.key_offset,
            key_end: raw.key_end,
            value_offset: raw.value_offset,
            value_end: raw.value_end,
            value,
        });
    }

    // Group by key while preserving first-appearance order; assign per-key
    // occurrence ordinals in source order.
    let mut groups: Vec<(String, Vec<KeyOccurrence>)> = Vec::new();
    for mut occurrence in occurrences {
        if let Some(group) = groups.iter_mut().find(|(key, _)| key == &occurrence.key) {
            occurrence.occurrence_index = group.1.len();
            group.1.push(occurrence);
        } else {
            occurrence.occurrence_index = 0;
            let key = occurrence.key.clone();
            groups.push((key, vec![occurrence]));
        }
    }

    let mut conflicts = Vec::new();
    for (key, occurrences) in groups {
        if occurrences.len() < 2 {
            continue;
        }

        // The adopted value is taken from the canonical parsed document map, so
        // the report can never disagree with the parse result. The decoder's
        // override rule is last-write-wins for every object size.
        let adopted = document
            .as_object()
            .and_then(|object| object.get(&key))
            .cloned()
            .ok_or_else(|| Error::generic(ErrorType::InternalError))?;

        let last = occurrences
            .last()
            .ok_or_else(|| Error::generic(ErrorType::InternalError))?;
        if adopted != last.value {
            // This would mean the audit's per-occurrence parse and the whole
            // document parse disagree about the final value - the exact
            // inconsistency this module exists to prevent.
            return Err(Error::new(last.key_offset, None, ErrorType::InternalError));
        }

        conflicts.push(KeyConflict {
            key,
            count: occurrences.len(),
            final_value: adopted,
            final_key_offset: last.key_offset,
            final_value_offset: last.value_offset,
            occurrences,
        });
    }

    // The flattened occurrence stream stays in global source order even when
    // repeated keys interleave (e.g. `a, b, a, b`), by sorting on the unique
    // root pair ordinal.
    let mut duplicate_occurrences: Vec<KeyOccurrence> = conflicts
        .iter()
        .flat_map(|conflict| conflict.occurrences.iter().cloned())
        .collect();
    duplicate_occurrences.sort_by_key(|occurrence| occurrence.pair_index);

    let conflict_key_count = conflicts.len();
    let duplicate_occurrence_count = duplicate_occurrences.len();
    Ok(DuplicateKeyReport {
        conflicts,
        duplicate_occurrences,
        pair_count: raw_occurrences.len(),
        conflict_key_count,
        duplicate_occurrence_count,
        document,
        input_len: input.len(),
    })
}

/// Namesake alias for [`audit_duplicate_keys`].
///
/// # Errors
///
/// Propagates the parser error for invalid or truncated input.
pub fn audit(input: &[u8]) -> Result<DuplicateKeyReport> {
    audit_duplicate_keys(input)
}

/// Alias for [`audit_duplicate_keys`] using the task vocabulary
/// "duplicate key audit".
///
/// # Errors
///
/// Propagates the parser error for invalid or truncated input.
pub fn duplicate_key_audit(input: &[u8]) -> Result<DuplicateKeyReport> {
    audit_duplicate_keys(input)
}

/// Alias for [`audit_duplicate_keys`], emphasizing the conflict report.
///
/// # Errors
///
/// Propagates the parser error for invalid or truncated input.
pub fn audit_conflicts(input: &[u8]) -> Result<DuplicateKeyReport> {
    audit_duplicate_keys(input)
}

/// Parses one located value span with the regular engine.
fn parse_value_span(input: &[u8], start: usize, end: usize) -> Result<OwnedValue> {
    let mut span_buffer = input
        .get(start..end)
        .map(<[u8]>::to_vec)
        .ok_or_else(|| Error::new(start, None, ErrorType::InternalError))?;
    crate::value::to_owned_value(&mut span_buffer).map_err(|error| remap_error(&error, start))
}

/// Re-bases a span-local parser error onto absolute input coordinates.
fn remap_error(error: &Error, base: usize) -> Error {
    Error::new(
        base + error.index(),
        error.character(),
        clone_error_type(error.error()),
    )
}

/// Re-creates an [`ErrorType`] value. `ErrorType` does not implement `Clone`
/// because its [`ErrorType::Serde`] and [`ErrorType::Io`] variants carry
/// non-cloneable payloads; parsing never produces `Io`.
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
        ErrorType::Io(io) => ErrorType::Io(std::io::Error::from(io.kind())),
    }
}

/// A raw key occurrence as located by the lexical scanner, before value
/// materialization and grouping.
#[derive(Debug, Clone)]
struct RawOccurrence {
    key: String,
    pair_index: usize,
    key_offset: usize,
    key_end: usize,
    value_offset: usize,
    value_end: usize,
}

/// Minimal lexical walker that only locates token spans. Full validation and
/// value decoding are delegated to the regular parser, so its notion of a
/// boundary cannot drift from the engine's.
struct Scanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn current_char(&self) -> Option<char> {
        self.bytes.get(self.pos).map(|&byte| byte as char)
    }

    fn syntax_error(&self, ty: ErrorType) -> Error {
        Error::new(self.pos, self.current_char(), ty)
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    /// Advances over a quoted string literal whose opening quote is at
    /// `self.pos`, honoring backslash escapes and even/odd backslash runs.
    fn skip_string_literal(&mut self) -> Result<()> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(self.syntax_error(ErrorType::ExpectedString));
        }
        self.pos += 1;
        let mut escaped = false;
        loop {
            match self.bytes.get(self.pos) {
                None => {
                    return Err(Error::new(
                        self.bytes.len(),
                        None,
                        ErrorType::UnterminatedString,
                    ));
                }
                Some(&b'"') if !escaped => {
                    self.pos += 1;
                    return Ok(());
                }
                Some(&b'\\') => {
                    escaped = !escaped;
                    self.pos += 1;
                }
                Some(_) => {
                    escaped = false;
                    self.pos += 1;
                }
            }
        }
    }

    /// Advances over a bare scalar token (`true`, `false`, `null`, a number)
    /// up to the next delimiter or whitespace, without consuming it.
    fn skip_scalar_token(&mut self) {
        while let Some(&byte) = self.bytes.get(self.pos) {
            if matches!(byte, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
                break;
            }
            self.pos += 1;
        }
    }

    /// Skips one complete value and leaves `self.pos` immediately after it.
    fn skip_value(&mut self) -> Result<()> {
        self.skip_whitespace();
        match self.bytes.get(self.pos) {
            Some(b'"') => self.skip_string_literal(),
            Some(b'{') => self.skip_object(),
            Some(b'[') => self.skip_array(),
            Some(_) => {
                self.skip_scalar_token();
                Ok(())
            }
            None => Err(Error::new(self.bytes.len(), None, ErrorType::Eof)),
        }
    }

    fn skip_object(&mut self) -> Result<()> {
        // The opening brace.
        self.pos += 1;
        self.skip_whitespace();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_whitespace();
            if self.bytes.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                return Ok(());
            }
            self.skip_string_literal()?;
            self.skip_whitespace();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(self.syntax_error(ErrorType::ExpectedObjectColon));
            }
            self.pos += 1;
            self.skip_value()?;
            self.skip_whitespace();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                Some(_) => return Err(self.syntax_error(ErrorType::ExpectedMapComma)),
                None => return Err(Error::new(self.bytes.len(), None, ErrorType::Eof)),
            }
        }
    }

    fn skip_array(&mut self) -> Result<()> {
        // The opening bracket.
        self.pos += 1;
        self.skip_whitespace();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_whitespace();
            if self.bytes.get(self.pos) == Some(&b']') {
                self.pos += 1;
                return Ok(());
            }
            self.skip_value()?;
            self.skip_whitespace();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                Some(_) => return Err(self.syntax_error(ErrorType::ExpectedArrayComma)),
                None => return Err(Error::new(self.bytes.len(), None, ErrorType::Eof)),
            }
        }
    }

    /// Locates every direct key/value pair of the root object, in source order.
    /// Returns an empty list when the root is not an object (the authoritative
    /// parse already accepted the document in that case).
    fn scan_root_object_keys(&mut self) -> Result<Vec<RawOccurrence>> {
        self.skip_whitespace();
        if self.bytes.get(self.pos) != Some(&b'{') {
            return Ok(Vec::new());
        }
        // Consume the root opening brace.
        self.pos += 1;

        let mut occurrences = Vec::new();
        let mut pair_index = 0usize;

        self.skip_whitespace();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(occurrences);
        }

        loop {
            self.skip_whitespace();
            if self.bytes.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                break;
            }

            let key_offset = self.pos;
            self.skip_string_literal()?;
            let key_end = self.pos;

            // Decode the key token with the same engine the decoder uses, so
            // escaped keys match the map's key text exactly.
            let mut key_buffer = self.bytes[key_offset..key_end].to_vec();
            let key_value = crate::value::to_owned_value(&mut key_buffer)
                .map_err(|error| remap_error(&error, key_offset))?;
            let OwnedValue::String(key) = key_value else {
                return Err(Error::new(
                    key_offset,
                    Some('"'),
                    ErrorType::KeyMustBeAString,
                ));
            };

            self.skip_whitespace();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(self.syntax_error(ErrorType::ExpectedObjectColon));
            }
            self.pos += 1;

            self.skip_whitespace();
            let value_offset = self.pos;
            self.skip_value()?;
            let value_end = self.pos;

            occurrences.push(RawOccurrence {
                key,
                pair_index,
                key_offset,
                key_end,
                value_offset,
                value_end,
            });
            pair_index += 1;

            self.skip_whitespace();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(self.syntax_error(ErrorType::ExpectedMapComma)),
                None => return Err(Error::new(self.bytes.len(), None, ErrorType::Eof)),
            }
        }

        Ok(occurrences)
    }
}
