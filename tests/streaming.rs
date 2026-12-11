//! Acceptance tests for the strict chunk-safe streaming validator
//! (`simd_json::streaming`).
//!
//! The specification's fixed samples and both acceptance gates are covered:
//!
//! 1. functional correctness and compatibility - valid surrogate pairs and
//!    escapes parse exactly like one-shot parsing, while lone high/low
//!    surrogates are rejected with the error anchored at the escape start,
//!    for every possible chunking;
//! 2. bounded run quality - a fixed 64 KiB escape-dense document fed in
//!    128-byte chunks never retains more than 4 KiB of uncommitted bytes, and
//!    a valid document after a failure is read independently.

use simd_json::streaming::{
    DocumentOutcome, StreamConfig, StreamingError, StreamingErrorKind, StreamingValidator,
    validate_recovering,
};

// Fixed samples from the task specification. Raw byte strings keep the
// backslashes literal.
const VALID_PAIR: &[u8] = br#"["\uD83D\uDE00"]"#; // valid surrogate pair -> 😀
const LONE_HIGH: &[u8] = br#"["\uD800"]"#;
const LONE_LOW: &[u8] = br#"["\uDC00"]"#;
const UTF8_E: &[u8] = b"{\"v\":\"\xC3\xA9\"}"; // {"v":"é"}
const UTF8_EMOJI: &[u8] = b"{\"v\":\"\xF0\x9F\x98\x80\"}"; // 😀 raw
const TWO_DOCS_BAD_FIRST: &[u8] = br#"["\uD800"]{"ok":true,"n":[1,2,3]}"#;
const TWO_DOCS_GOOD: &[u8] = br#"{"a":1}{"b":2}"#;
const SINGLE_GOOD_DOC: &[u8] = br#"{"ok":true,"n":[1,2,3]}"#;

/// Offset of `needle` inside `haystack`, or panics.
fn sub_offset(haystack: &[u8], needle: &[u8]) -> u64 {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
        .unwrap_or_else(|| panic!("needle {needle:?} not found in {haystack:?}")) as u64
}

/// Feeds `input` in fixed-size chunks and returns the final reports.
fn run_chunked(
    input: &[u8],
    chunk_size: usize,
    config: StreamConfig,
) -> Vec<simd_json::streaming::DocumentReport> {
    let mut validator = StreamingValidator::with_config(config);
    for chunk in input.chunks(chunk_size) {
        validator.push(chunk).unwrap();
    }
    validator.finish().unwrap();
    validator.documents().to_vec()
}

/// Runs `input` through a fresh validator with the given chunk size and
/// returns the first error (from `push` or `finish`).
fn error_chunked(input: &[u8], chunk_size: usize) -> StreamingError {
    let mut validator = StreamingValidator::new();
    for chunk in input.chunks(chunk_size) {
        if let Err(err) = validator.push(chunk) {
            return err;
        }
    }
    validator.finish().unwrap_err()
}

/// Runs a two-way split (prefix then suffix) and returns the validator result.
fn run_two_way(
    input: &[u8],
    split: usize,
) -> Result<Vec<simd_json::streaming::DocumentReport>, StreamingError> {
    let mut validator = StreamingValidator::new();
    validator.push(&input[..split])?;
    validator.push(&input[split..])?;
    validator.finish()?;
    Ok(validator.documents().to_vec())
}

/// Every chunk size from 1 to `len` must yield the same outcome.
fn assert_all_chunk_sizes_accept(input: &[u8]) {
    for chunk_size in 1..=input.len() {
        let reports = run_chunked(input, chunk_size, StreamConfig::default());
        assert_eq!(
            reports.len(),
            1,
            "expected exactly one document for chunk size {chunk_size} on {input:?}"
        );
    }
}

/// Every two-byte-boundary split must accept.
fn assert_all_two_way_splits_accept(input: &[u8]) {
    for split in 1..input.len() {
        let reports = run_two_way(input, split)
            .unwrap_or_else(|err| panic!("split at {split} rejected {input:?}: {err}"));
        assert_eq!(reports.len(), 1, "split {split}");
    }
}

#[test]
fn valid_surrogate_pair_and_utf8_survive_every_chunking() {
    assert_all_chunk_sizes_accept(VALID_PAIR);
    assert_all_two_way_splits_accept(VALID_PAIR);
    assert_all_chunk_sizes_accept(UTF8_E);
    assert_all_two_way_splits_accept(UTF8_E);
    assert_all_chunk_sizes_accept(UTF8_EMOJI);
    assert_all_two_way_splits_accept(UTF8_EMOJI);

    // The concatenated two-document sample yields both documents under every
    // chunking (no separator between `}{`).
    for chunk_size in 1..=TWO_DOCS_GOOD.len() {
        let reports = run_chunked(TWO_DOCS_GOOD, chunk_size, StreamConfig::default());
        assert_eq!(reports.len(), 2, "two-doc stream chunk size {chunk_size}");
        assert_eq!(reports[0].start, 0);
        assert_eq!(reports[0].end, 7);
        assert_eq!(reports[1].start, 7);
        assert_eq!(reports[1].end, TWO_DOCS_GOOD.len() as u64);
    }

    // The validated pair is semantically identical to whole-segment parsing.
    let parsed: serde_json::Value = serde_json::from_slice(VALID_PAIR).unwrap();
    assert_eq!(parsed, serde_json::json!(["😀"]));
    let mut owned = VALID_PAIR.to_vec();
    assert!(simd_json::to_borrowed_value(&mut owned).is_ok());

    let parsed_e: serde_json::Value = serde_json::from_slice(UTF8_E).unwrap();
    assert_eq!(parsed_e, serde_json::json!({"v": "é"}));
}

#[test]
fn lone_high_surrogate_errors_at_escape_start_for_every_chunking() {
    let expected_pos = sub_offset(LONE_HIGH, b"\\uD800");
    assert_eq!(expected_pos, 2);

    for chunk_size in 1..=LONE_HIGH.len() {
        let err = error_chunked(LONE_HIGH, chunk_size);
        assert_eq!(
            err.kind(),
            StreamingErrorKind::LoneHighSurrogate,
            "chunk size {chunk_size} gave {:?}",
            err.kind()
        );
        assert_eq!(
            err.position(),
            expected_pos,
            "position drifted for chunk size {chunk_size}: {err}"
        );
        assert_eq!(err.document_start(), 0);
        assert_eq!(err.document_relative_position(), expected_pos);
    }

    // Explicit two-way splits, including cuts inside the escape and between
    // the surrogate halves' surrounding bytes.
    for split in 1..LONE_HIGH.len() {
        let mut v = StreamingValidator::new();
        let result = (|| -> Result<(), StreamingError> {
            v.push(&LONE_HIGH[..split])?;
            v.push(&LONE_HIGH[split..])?;
            v.finish()?;
            Ok(())
        })();
        let err = result.expect_err("lone high must fail");
        assert_eq!(err.kind(), StreamingErrorKind::LoneHighSurrogate);
        assert_eq!(err.position(), expected_pos, "split at {split}: {err}");
    }
}

#[test]
fn lone_low_surrogate_errors_at_escape_start_for_every_chunking() {
    let expected_pos = sub_offset(LONE_LOW, b"\\uDC00");
    assert_eq!(expected_pos, 2);

    for chunk_size in 1..=LONE_LOW.len() {
        let err = error_chunked(LONE_LOW, chunk_size);
        assert_eq!(err.kind(), StreamingErrorKind::LoneLowSurrogate);
        assert_eq!(
            err.position(),
            expected_pos,
            "chunk size {chunk_size}: {err}"
        );
    }
}

#[test]
fn error_position_is_absolute_inside_nested_document() {
    // The bad escape is nested inside an object/array after other content.
    let sample = br#"{"pad":[1,2,3],"bad":["\uDC00"]}"#;
    let expected = sub_offset(sample, b"\\uDC00");
    assert!(expected > 2);

    for chunk_size in [1, 2, 3, 7, 16, 64, 128, sample.len()] {
        let err = error_chunked(sample, chunk_size);
        assert_eq!(err.kind(), StreamingErrorKind::LoneLowSurrogate);
        assert_eq!(err.position(), expected, "chunk {chunk_size}: {err}");
        assert_eq!(err.document_start(), 0);
    }

    // Prefixing whitespace shifts the absolute stream position as well.
    let mut prefixed = Vec::new();
    prefixed.extend_from_slice(b"   \n\t");
    prefixed.extend_from_slice(sample);
    let err = error_chunked(&prefixed, 128);
    assert_eq!(err.position(), 5 + expected);
    assert_eq!(err.document_start(), 5);
}

#[test]
fn surrogate_pair_malformed_variants_anchor_at_the_escape() {
    let cases: &[(
        &[u8],
        StreamingErrorKind,
        &[u8], // escape whose start must be reported
    )] = &[
        (
            br#"["\uD800"]"#,
            StreamingErrorKind::LoneHighSurrogate,
            b"\\uD800",
        ),
        (
            br#"["\uD800x"]"#,
            StreamingErrorKind::LoneHighSurrogate,
            b"\\uD800",
        ),
        (
            br#"["\uD800A"]"#,
            StreamingErrorKind::LoneHighSurrogate,
            b"\\uD800",
        ),
        (
            br#"["\uD800\uD800"]"#,
            StreamingErrorKind::LoneHighSurrogate,
            b"\\uD800",
        ),
        (
            br#"["\uD800\uDE0"]"#,
            StreamingErrorKind::InvalidUnicodeEscape,
            b"\\uDE0",
        ),
        (
            br#"["\uDC00"]"#,
            StreamingErrorKind::LoneLowSurrogate,
            b"\\uDC00",
        ),
        (
            br#"["\uDC00\uD800"]"#,
            StreamingErrorKind::LoneLowSurrogate,
            b"\\uDC00",
        ),
        (
            br#"["\uD8G0"]"#,
            StreamingErrorKind::InvalidUnicodeEscape,
            b"\\uD8G0",
        ),
        (br#"["\q"]"#, StreamingErrorKind::InvalidEscape, b"\\q"),
    ];

    for (sample, kind, anchor) in cases {
        let expected = sub_offset(sample, anchor);
        // Whole feed.
        let err = error_chunked(sample, sample.len());
        assert_eq!(err.kind(), *kind, "sample {sample:?}: {err}");
        assert_eq!(err.position(), expected, "sample {sample:?}");
        // One-byte chunks exercise every split inside the escapes.
        let err = error_chunked(sample, 1);
        assert_eq!(err.kind(), *kind, "1-byte sample {sample:?}: {err}");
        assert_eq!(err.position(), expected, "1-byte sample {sample:?}");
    }

    // Boundary pairs that are valid (U+10000 and U+10FFFF).
    assert!(run_chunked(br#"["\uD800\uDC00"]"#, 1, Default::default()).len() == 1);
    assert!(run_chunked(br#"["\uDBFF\uDFFF"]"#, 1, Default::default()).len() == 1);
}

#[test]
fn two_consecutive_documents_failure_then_valid_recovers() {
    let second_start = sub_offset(TWO_DOCS_BAD_FIRST, br#"{"ok""#);
    assert_eq!(second_start, LONE_HIGH.len() as u64); // `["\uD800"]` is 10 bytes

    // The exact fixed scenario run at the mandated 128-byte chunk size and
    // across a sweep of chunk sizes.
    for chunk_size in [1, 2, 3, 5, 7, 16, 32, 64, 128] {
        let outcomes = validate_recovering(
            TWO_DOCS_BAD_FIRST.chunks(chunk_size),
            StreamConfig::default(),
        );
        assert_eq!(outcomes.len(), 2, "chunk {chunk_size}: {outcomes:?}");

        let bad = &outcomes[0];
        assert_eq!(bad.ordinal, 0);
        let err = bad.error().expect("first document must fail");
        assert_eq!(err.kind(), StreamingErrorKind::LoneHighSurrogate);
        assert_eq!(err.position(), 2, "chunk {chunk_size}");

        let good = &outcomes[1];
        assert_eq!(good.ordinal, 1);
        let report = good.report().expect("second document must validate");
        assert_eq!(report.start, second_start, "chunk {chunk_size}");
        assert_eq!(report.end, TWO_DOCS_BAD_FIRST.len() as u64);
    }

    // The following valid document is independently readable with a fresh
    // validator (the mandated no-state-reuse pattern).
    let second_bytes = &TWO_DOCS_BAD_FIRST[second_start as usize..];
    let reports = run_chunked(second_bytes, 128, StreamConfig::default());
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].start, 0);
    let parsed: serde_json::Value = serde_json::from_slice(second_bytes).unwrap();
    assert_eq!(parsed, serde_json::json!({"ok": true, "n": [1, 2, 3]}));

    // A fresh validator on the whole two-document sample without recovery
    // reports only the failure and publishes no partial document.
    let mut v = StreamingValidator::new();
    let err = v.push(TWO_DOCS_BAD_FIRST).unwrap_err();
    assert_eq!(err.position(), 2);
    assert!(v.documents().is_empty(), "failed doc must not be published");
    assert!(v.last_error().is_some());
}

#[test]
fn repeated_failures_do_not_pollute_later_documents() {
    let mut stream = Vec::new();
    let mut expected_positions = Vec::new();
    let repeats = 30usize;
    for _ in 0..repeats {
        expected_positions.push(stream.len() as u64 + 2); // backslash of \uD800
        stream.extend_from_slice(LONE_HIGH);
        stream.push(b'\n');
    }
    let good_offset = stream.len() as u64;
    stream.extend_from_slice(br#"{"final":true}"#);

    let outcomes = validate_recovering(stream.chunks(128), StreamConfig::default());
    assert_eq!(outcomes.len(), repeats + 1);

    for (i, expected_pos) in expected_positions.iter().enumerate() {
        let outcome = &outcomes[i];
        let err = outcome
            .error()
            .unwrap_or_else(|| panic!("document {i} should fail: {outcome:?}"));
        assert_eq!(err.kind(), StreamingErrorKind::LoneHighSurrogate);
        assert_eq!(
            err.position(),
            *expected_pos,
            "position of failure {i} drifted across recoveries"
        );
    }

    let last = outcomes.last().unwrap();
    let report = last.report().expect("final document must succeed");
    assert_eq!(report.start, good_offset);
    assert_eq!(report.end, stream.len() as u64);
}

#[test]
fn reset_discards_failed_state_completely() {
    let mut v = StreamingValidator::new();
    assert!(v.push(LONE_LOW).is_err());
    assert_eq!(v.documents().len(), 0);
    assert!(v.last_error().is_some());

    v.reset();
    assert_eq!(v.stream_offset(), 0);
    assert!(v.documents().is_empty());
    assert!(v.last_error().is_none());
    assert_eq!(v.buffered_len(), 0);

    let reports = run_chunked(SINGLE_GOOD_DOC, 128, StreamConfig::default());
    assert_eq!(reports.len(), 1);

    // `reset` on the same validator instance after a successful run also works.
    v.reset();
    for chunk in SINGLE_GOOD_DOC.chunks(7) {
        v.push(chunk).unwrap();
    }
    v.finish().unwrap();
    assert_eq!(v.documents().len(), 1);
}

#[test]
fn gate_64k_dense_escapes_128_byte_chunks_bounded_buffer() {
    // Exactly 64 KiB: `["` (2) + 10922 * 6-byte `A` escapes (65532)
    // + `"]` (2) = 65536.
    const UNIT: &[u8] = b"\\u0041";
    const UNITS: usize = 10_922;
    let mut input = Vec::with_capacity(65_536);
    input.extend_from_slice(b"[\"");
    for _ in 0..UNITS {
        input.extend_from_slice(UNIT);
    }
    input.extend_from_slice(b"\"]");
    assert_eq!(
        input.len(),
        65_536,
        "fixed gate input must be exactly 64 KiB"
    );

    let mut validator = StreamingValidator::new();
    let mut peak_pending = 0usize;
    let mut max_seen = 0usize;
    for chunk in input.chunks(128) {
        validator.push(chunk).unwrap();
        let pending = validator.buffered_len();
        max_seen = max_seen.max(pending);
        peak_pending = peak_pending.max(pending);
        // Hard acceptance gate: uncommitted buffer never exceeds 4 KiB.
        assert!(
            pending <= 4096,
            "uncommitted buffer {pending} exceeds 4 KiB at chunk boundary"
        );
    }
    validator.finish().unwrap();
    assert_eq!(validator.documents().len(), 1);
    assert_eq!(validator.buffered_len(), 0);

    println!(
        "GATE 64KiB dense escapes: peak uncommitted buffer = {peak_pending} bytes \
         (per-chunk max {max_seen}); chunks = {}",
        input.chunks(128).count()
    );

    // The state machine only ever carries the tail of one unfinished escape.
    assert!(
        peak_pending <= 16,
        "carry grew beyond one escape: {peak_pending}"
    );

    // Compatibility: the same bytes parse with serde_json and simd-json and
    // decode to 10922 'A' characters.
    let decoded: serde_json::Value = serde_json::from_slice(&input).unwrap();
    assert_eq!(
        decoded,
        serde_json::Value::Array(vec![serde_json::Value::String("A".repeat(UNITS))])
    );
    let mut simd_buf = input.clone();
    assert!(simd_json::to_borrowed_value(&mut simd_buf).is_ok());

    // The gate run must be stable under other chunk sizes too.
    for chunk_size in [1, 2, 6, 64, 127, 256] {
        let reports = run_chunked(&input, chunk_size, StreamConfig::default());
        assert_eq!(reports.len(), 1, "chunk size {chunk_size}");
    }
}

#[test]
fn valid_escape_corpus_matches_reference_parsers() {
    let cases: &[(&str, serde_json::Value)] = &[
        (r#""plain ascii""#, serde_json::json!("plain ascii")),
        (
            r#""a\"b\\c\/d\b\f\n\r\t""#,
            serde_json::json!("a\"b\\c/d\u{8}\u{c}\n\r\t"),
        ),
        (r#""Aé€""#, serde_json::json!("Aé€")),
        (r#""😀""#, serde_json::json!("😀")),
        (r#""🚀""#, serde_json::json!("🚀")),
        (r#""é→世界""#, serde_json::json!("é→世界")),
        (
            r#"["🎉", "x\u0000y", "\t\n"]"#,
            serde_json::json!(["🎉", "x\0y", "\t\n"]),
        ),
    ];

    for (json_text, expected) in cases {
        let bytes = json_text.as_bytes();
        // My validator accepts under every relevant chunking.
        for chunk_size in [1, 2, 3, 7, 64, 128] {
            let reports = run_chunked(bytes, chunk_size, StreamConfig::default());
            assert_eq!(reports.len(), 1, "chunk {chunk_size} on {json_text}");
        }
        // Both reference parsers agree on the decoded value.
        let sj: serde_json::Value = serde_json::from_str(json_text).unwrap();
        assert_eq!(&sj, expected, "serde_json mismatch for {json_text}");
        let mut owned = bytes.to_vec();
        assert!(
            simd_json::to_borrowed_value(&mut owned).is_ok(),
            "simd-json rejected valid corpus entry {json_text}"
        );
    }

    let documents = [
        r#"{"a":1,"b":[true,false,null,-0.5,1e10],"c":"héllo","d":"😀"}"#,
        r#"[1, 2.5, -3, 1.0e-7, 9007199254740993, {"k":"v"}]"#,
        r#"42"#,
        r#"-0"#,
        r#"true"#,
        r#"null"#,
        r#""""#,
        r#"  { "x" : [ 1 , 2 , { "y" : "z" } ] }  "#,
    ];
    for doc in documents {
        let bytes = doc.as_bytes();
        for chunk_size in [1, 4, 13, 128] {
            let reports = run_chunked(bytes, chunk_size, StreamConfig::default());
            assert_eq!(reports.len(), 1, "doc {doc} chunk {chunk_size}");
        }
        assert!(
            serde_json::from_str::<serde_json::Value>(doc).is_ok(),
            "{doc}"
        );
        let mut owned = bytes.to_vec();
        assert!(simd_json::to_borrowed_value(&mut owned).is_ok(), "{doc}");
    }
}

#[test]
fn structural_and_number_errors_are_rejected() {
    let invalid: &[&[u8]] = &[
        br#"{"a":}"#,
        br#"[1,,2]"#,
        br#"{"a" 1}"#,
        br#"tru"#,
        br#"12x"#,
        br#"01"#,
        br#"{"a":1,}"#,
        br#"[1,2,]"#,
        b"{\"a\":\xff}",
        b"\"bad\nnewline\"", // raw LF (0x0A) inside a string is illegal
    ];
    for sample in invalid {
        // Whole feed must fail.
        error_chunked(sample, sample.len());
        // One-byte chunking must reject the same document as well.
        let one_byte = error_chunked(sample, 1);
        assert_ne!(one_byte.kind(), StreamingErrorKind::BufferLimitExceeded);
    }

    // In single-document mode, concatenated documents are trailing data.
    let mut v = StreamingValidator::with_config(StreamConfig::default().single_document());
    let err = v.push(TWO_DOCS_GOOD).unwrap_err();
    assert_eq!(err.kind(), StreamingErrorKind::TrailingData);
    assert_eq!(err.position(), 7); // second document's opening `{`

    // Single-document mode accepts one document with surrounding whitespace.
    let reports = run_chunked(
        b"  {\"a\":1}  ",
        128,
        StreamConfig::default().single_document(),
    );
    assert_eq!(reports.len(), 1);
}

#[test]
fn streaming_error_converts_to_crate_error_with_same_position() {
    let high = error_chunked(LONE_HIGH, 128);
    let crate_err: simd_json::Error = high.into();
    assert_eq!(crate_err.index(), 2);
    assert!(matches!(
        crate_err.error(),
        simd_json::ErrorType::InvalidUnicodeCodepoint
    ));

    let low = error_chunked(LONE_LOW, 128);
    let crate_err: simd_json::Error = low.into();
    assert_eq!(crate_err.index(), 2);
    assert!(matches!(
        crate_err.error(),
        simd_json::ErrorType::InvalidUtf8
    ));
}

#[test]
fn recovering_driver_reports_in_stream_order() {
    // Valid -> bad -> valid, all in one chunk iterator.
    let mut stream = Vec::new();
    stream.extend_from_slice(br#"{"first":1}"#);
    stream.extend_from_slice(LONE_LOW);
    stream.extend_from_slice(br#"{"last":2}"#);

    let outcomes: Vec<DocumentOutcome> =
        validate_recovering(stream.chunks(17), StreamConfig::default());
    assert_eq!(outcomes.len(), 3);
    assert!(outcomes[0].report().is_some());
    assert_eq!(
        outcomes[1].error().unwrap().kind(),
        StreamingErrorKind::LoneLowSurrogate
    );
    assert!(outcomes[2].report().is_some());
    assert_eq!(outcomes[0].report().unwrap().ordinal, 0);
    assert_eq!(outcomes[1].ordinal, 1);
    assert_eq!(outcomes[2].report().unwrap().ordinal, 2);
}
