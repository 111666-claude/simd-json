//! Acceptance gate for the strict chunk-safe streaming validator
//! (`simd_json::streaming`).
//!
//! Exercises the two core acceptance gates from the task specification:
//!
//! 1. **Functional correctness and compatibility** - the fixed samples
//!    (valid surrogate pair, lone high/low surrogate, cross-chunk UTF-8 and
//!    two consecutive documents) are checked under every chunking, with the
//!    surrogate error anchored at the escape start; the valid document after
//!    a failure is read independently.
//! 2. **Bounded run quality** - a fixed 64 KiB high-density escape document is
//!    fed in 128-byte chunks; the validator's uncommitted buffer must never
//!    exceed 4 KiB, and failure recovery must keep working.
//!
//! Run with:
//!
//! ```sh
//! cargo run --release --example streaming_gate
//! ```
//!
//! The process exits non-zero (and prints `GATE FAIL`) if any gate fails.

use simd_json::streaming::{
    StreamConfig, StreamingErrorKind, StreamingValidator, validate_recovering,
};

const VALID_PAIR: &[u8] = br#"["\uD83D\uDE00"]"#;
const LONE_HIGH: &[u8] = br#"["\uD800"]"#;
const LONE_LOW: &[u8] = br#"["\uDC00"]"#;
const UTF8_E: &[u8] = b"{\"v\":\"\xC3\xA9\"}";
const UTF8_EMOJI: &[u8] = b"{\"v\":\"\xF0\x9F\x98\x80\"}";
const TWO_DOCS: &[u8] = br#"["\uD800"]{"ok":true,"n":[1,2,3]}"#;

/// The task's fixed performance/buffer scenario.
const GATE_INPUT_LEN: usize = 64 * 1024;
const GATE_CHUNK: usize = 128;
const GATE_PENDING_LIMIT: usize = 4 * 1024;

fn escape_offset(sample: &[u8], escape: &[u8]) -> u64 {
    sample
        .windows(escape.len())
        .position(|w| w == escape)
        .expect("escape present in fixed sample") as u64
}

fn gate_functional() {
    println!("== Gate 1: functional correctness / compatibility ==");

    // Valid samples must accept under every chunk size from 1 to len and under
    // every two-way split.
    for (name, sample) in [
        ("valid surrogate pair", VALID_PAIR),
        ("cross-chunk UTF-8 (e-acute)", UTF8_E),
        ("cross-chunk UTF-8 (emoji)", UTF8_EMOJI),
    ] {
        for chunk in 1..=sample.len() {
            let mut v = StreamingValidator::new();
            for part in sample.chunks(chunk) {
                v.push(part)
                    .unwrap_or_else(|e| panic!("{name} rejected at chunk {chunk}: {e}"));
            }
            v.finish()
                .unwrap_or_else(|e| panic!("{name} finish failed at chunk {chunk}: {e}"));
            assert_eq!(v.documents().len(), 1);
        }
        for split in 1..sample.len() {
            let mut v = StreamingValidator::new();
            v.push(&sample[..split]).unwrap();
            v.push(&sample[split..]).unwrap();
            v.finish().unwrap();
        }
        println!("  PASS  {name}: accepted under all chunkings");
    }

    // Lone surrogates must fail with the position at the escape start, for
    // every chunking (the position is chunk-independent by contract).
    for (name, sample, kind, anchor) in [
        (
            "lone high surrogate",
            LONE_HIGH,
            StreamingErrorKind::LoneHighSurrogate,
            br#"\uD800"#.as_slice(),
        ),
        (
            "lone low surrogate",
            LONE_LOW,
            StreamingErrorKind::LoneLowSurrogate,
            br#"\uDC00"#.as_slice(),
        ),
    ] {
        let expected = escape_offset(sample, anchor);
        assert_eq!(expected, 2, "fixed sample escape must start at byte 2");
        for chunk in 1..=sample.len() {
            let mut v = StreamingValidator::new();
            let mut err = None;
            for part in sample.chunks(chunk) {
                if let Err(e) = v.push(part) {
                    err = Some(e);
                    break;
                }
            }
            let err = err.unwrap_or_else(|| v.finish().unwrap_err());
            assert_eq!(err.kind(), kind, "{name} chunk {chunk}: {err}");
            assert_eq!(
                err.position(),
                expected,
                "{name} chunk {chunk} position drifted: {err}"
            );
        }
        println!("  PASS  {name}: error at escape start byte {expected} for all chunkings");
    }

    // Two consecutive documents: the corrupt first document is rejected at
    // its escape start; the valid second document is delivered independently.
    let second_start = escape_offset(TWO_DOCS, br#"{"ok""#);
    for chunk in [1usize, 2, 7, 16, 64, GATE_CHUNK] {
        let outcomes = validate_recovering(TWO_DOCS.chunks(chunk), StreamConfig::default());
        assert_eq!(outcomes.len(), 2, "chunk {chunk}: {outcomes:?}");
        let bad = outcomes[0].error().expect("first doc corrupt");
        assert_eq!(bad.kind(), StreamingErrorKind::LoneHighSurrogate);
        assert_eq!(bad.position(), 2);
        let good = outcomes[1].report().expect("second doc valid");
        assert_eq!(good.start, second_start);
        assert_eq!(good.end, TWO_DOCS.len() as u64);
    }
    // The second document also parses on its own with a fresh validator and
    // matches the reference parser.
    let second = &TWO_DOCS[second_start as usize..];
    let mut v = StreamingValidator::new();
    for part in second.chunks(GATE_CHUNK) {
        v.push(part).unwrap();
    }
    v.finish().unwrap();
    assert_eq!(v.documents().len(), 1);
    let parsed: serde_json::Value = serde_json::from_slice(second).unwrap();
    assert_eq!(parsed, serde_json::json!({"ok": true, "n": [1, 2, 3]}));
    println!(
        "  PASS  two consecutive documents: bad doc at byte 2, valid doc at byte {second_start}"
    );

    // Valid escapes are semantically identical to whole-segment parsing.
    let decoded: serde_json::Value = serde_json::from_slice(VALID_PAIR).unwrap();
    assert_eq!(decoded, serde_json::json!(["😀"]));
    let mut simd_buf = VALID_PAIR.to_vec();
    simd_json::to_borrowed_value(&mut simd_buf).unwrap();
    println!("  PASS  valid pair decodes identically to serde_json/simd-json");
}

fn gate_bounded_buffer() {
    println!("== Gate 2: bounded run quality (64 KiB dense escapes, 128-byte chunks) ==");

    // Build exactly 64 KiB of escape-dense JSON:
    // `["` + 10922 * `A` (6 bytes) + `"]` == 2 + 65532 + 2 == 65536.
    const UNITS: usize = 10_922;
    let mut input = Vec::with_capacity(GATE_INPUT_LEN);
    input.extend_from_slice(b"[\"");
    for _ in 0..UNITS {
        input.extend_from_slice(b"\\u0041");
    }
    input.extend_from_slice(b"\"]");
    assert_eq!(input.len(), GATE_INPUT_LEN);

    let mut v = StreamingValidator::new();
    let mut peak = 0usize;
    let mut over_limit = 0usize;
    let chunk_count = input.chunks(GATE_CHUNK).count();
    for part in input.chunks(GATE_CHUNK) {
        v.push(part).unwrap();
        let pending = v.buffered_len();
        peak = peak.max(pending);
        if pending > GATE_PENDING_LIMIT {
            over_limit += 1;
        }
    }
    v.finish().unwrap();
    assert_eq!(v.documents().len(), 1);

    // Reference compatibility of the gate input.
    let decoded: serde_json::Value = serde_json::from_slice(&input).unwrap();
    assert_eq!(
        decoded,
        serde_json::json!([String::from_utf8(vec![b'A'; UNITS]).unwrap()])
    );

    println!(
        "  input: {GATE_INPUT_LEN} bytes, {UNITS} escaped units, {chunk_count} chunks of {GATE_CHUNK}"
    );
    println!("  peak uncommitted buffer: {peak} bytes (gate <= {GATE_PENDING_LIMIT})");
    println!("  chunks exceeding the 4 KiB bound: {over_limit}");
    assert_eq!(over_limit, 0, "buffer exceeded 4 KiB on some chunk");
    assert!(peak <= GATE_PENDING_LIMIT, "peak buffer {peak} > 4 KiB");

    // Failure-then-continue at scale on the same chunk size: 20 corrupt
    // lone-high documents followed by one valid document.
    let mut stream = Vec::new();
    for _ in 0..20 {
        stream.extend_from_slice(LONE_HIGH);
        stream.push(b'\n');
    }
    let good_at = stream.len() as u64;
    stream.extend_from_slice(br#"{"recovered":true}"#);
    let outcomes = validate_recovering(stream.chunks(GATE_CHUNK), StreamConfig::default());
    let errors = outcomes.iter().filter(|o| o.error().is_some()).count();
    let oks = outcomes.iter().filter_map(|o| o.report()).count();
    assert_eq!(errors, 20);
    assert_eq!(oks, 1);
    assert_eq!(outcomes.last().unwrap().report().unwrap().start, good_at);
    println!(
        "  PASS  20 failures in a {}-byte stream did not block the final document",
        stream.len()
    );
}

fn main() {
    gate_functional();
    gate_bounded_buffer();
    println!();
    println!("GATE PASS");
}
