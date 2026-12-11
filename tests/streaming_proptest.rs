//! Property tests for the strict streaming validator.
//!
//! Random JSON strings are assembled from plain characters, every short escape,
//! BMP `\uXXXX` code points, valid surrogate pairs and raw Unicode. For each
//! generated document we assert:
//!
//! * chunked validation at many chunk sizes (including 1-byte chunks) accepts;
//! * the decoded value matches `serde_json` exactly - i.e. valid escapes and
//!   surrogate pairs are semantically consistent with whole-segment parsing;
//! * a document containing a lone surrogate is rejected at the escape start no
//!   matter how it is chunked.

use proptest::prelude::*;
use simd_json::streaming::{StreamingErrorKind, StreamingValidator};

/// One lexical unit of a JSON string: the raw JSON fragment and the decoded
/// characters it contributes.
type Unit = (String, String);

fn ascii_unit() -> impl Strategy<Value = Unit> {
    // Printable ASCII except `"` and `\` (those are covered by escape units).
    (0x21u8..=0x7E)
        .prop_filter("exclude quote/backslash", |b| *b != b'"' && *b != b'\\')
        .prop_map(|b| {
            let c = b as char;
            (c.to_string(), c.to_string())
        })
}

fn escape_unit() -> impl Strategy<Value = Unit> {
    prop_oneof![
        Just((r#"\""#.to_string(), "\"".to_string())),
        Just((r"\\".to_string(), "\\".to_string())),
        Just((r"\/".to_string(), "/".to_string())),
        Just((r"\b".to_string(), "\u{8}".to_string())),
        Just((r"\f".to_string(), "\u{c}".to_string())),
        Just((r"\n".to_string(), "\n".to_string())),
        Just((r"\r".to_string(), "\r".to_string())),
        Just((r"\t".to_string(), "\t".to_string())),
    ]
}

fn bmp_unit() -> impl Strategy<Value = Unit> {
    // Exclude the surrogate range D800..DFFF.
    prop_oneof![0x20u32..0xD800, 0xE000u32..0x10000].prop_map(|cp| {
        let decoded = char::from_u32(cp).expect("valid scalar").to_string();
        (format!("\\u{cp:04X}"), decoded)
    })
}

fn pair_unit() -> impl Strategy<Value = Unit> {
    (0x1_0000u32..0x11_0000).prop_map(|cp| {
        let offset = cp - 0x1_0000;
        let high = 0xD800 + (offset >> 10);
        let low = 0xDC00 + (offset & 0x3FF);
        let decoded = char::from_u32(cp).expect("valid astral scalar").to_string();
        (format!("\\u{high:04X}\\u{low:04X}"), decoded)
    })
}

fn raw_unicode_unit() -> impl Strategy<Value = Unit> {
    prop_oneof![
        0x80u32..0x800,
        0x800u32..0xD800,
        0xE000u32..0x10000,
        0x10000u32..0x110000,
    ]
    .prop_filter_map("Unicode scalar", char::from_u32)
    .prop_map(|c| (c.to_string(), c.to_string()))
}

fn string_document() -> impl Strategy<Value = (String, String)> {
    let unit = prop_oneof![
        ascii_unit(),
        escape_unit(),
        bmp_unit(),
        pair_unit(),
        raw_unicode_unit(),
    ];
    prop::collection::vec(unit, 0..80).prop_map(|units| {
        let mut json = String::with_capacity(units.len() * 8);
        let mut decoded = String::new();
        json.push('"');
        for (fragment, value) in units {
            json.push_str(&fragment);
            decoded.push_str(&value);
        }
        json.push('"');
        (json, decoded)
    })
}

fn validate_chunked_at(
    input: &[u8],
    chunk_size: usize,
) -> Result<(), simd_json::streaming::StreamingError> {
    let mut validator = StreamingValidator::new();
    for chunk in input.chunks(chunk_size) {
        validator.push(chunk)?;
    }
    validator.finish()?;
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn generated_valid_strings_match_serde_under_all_small_chunkings(
        (json, decoded) in string_document(),
        random_chunk in 1usize..=32,
    ) {
        // Reference decoding must agree with the intended content.
        let parsed: String = serde_json::from_str(&json).expect("generated JSON is valid");
        prop_assert_eq!(parsed, decoded);

        let bytes = json.as_bytes();
        // A random fixed chunk size plus the adversarial 1-byte and 3-byte cuts.
        for chunk_size in [1, 2, 3, random_chunk, bytes.len().max(1)] {
            validate_chunked_at(bytes, chunk_size).map_err(|e| proptest::test_runner::TestCaseError::fail(format!(
                "chunk {chunk_size} rejected valid generated string {json:?}: {e}"
            )))?;
        }

        // The validator's document report covers the whole string.
        let mut v = StreamingValidator::new();
        for chunk in bytes.chunks(random_chunk) {
            v.push(chunk).unwrap();
        }
        v.finish().unwrap();
        prop_assert_eq!(v.documents().len(), 1);
        prop_assert_eq!(v.documents()[0].start, 0);
        prop_assert_eq!(v.documents()[0].end, bytes.len() as u64);
        prop_assert!(v.buffered_len() <= 16);
    }

    #[test]
    fn generated_lone_surrogates_fail_at_escape_start_under_any_chunking(
        high in any::<bool>(),
        // Ordinary printable content that can never form another escape or
        // close the string early, so the leading surrogate is definitively
        // lone and its own backslash is the mandated anchor. Malformed
        // follow-up escapes are covered deterministically in streaming.rs.
        tail in prop::collection::vec(
            (0x21u8..=0x7E)
                .prop_filter("exclude quote and backslash", |b| *b != b'"' && *b != b'\\'),
            0..12,
        ),
        chunk_size in 1usize..=9,
    ) {
        // Build `["\uD800...` / `["\uDC00...` with a complete 4-hex escape.
        let lead = if high { b"D800" } else { b"DC00" };
        let mut sample = Vec::from(&b"[\""[..]);
        sample.extend_from_slice(b"\\u");
        sample.extend_from_slice(lead);
        sample.extend_from_slice(&tail);
        sample.extend_from_slice(b"\"]");

        let expected_kind = if high {
            StreamingErrorKind::LoneHighSurrogate
        } else {
            StreamingErrorKind::LoneLowSurrogate
        };
        // The anchor is always the backslash of the first `\u`, at offset 2.
        for size in [1usize, 2, 3, chunk_size] {
            let mut v = StreamingValidator::new();
            let mut err = None;
            for chunk in sample.chunks(size) {
                match v.push(chunk) {
                    Ok(()) => {}
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            let err = match err {
                Some(e) => e,
                None => v.finish().expect_err("lone surrogate must fail"),
            };
            assert_eq!(
                err.kind(),
                expected_kind,
                "chunk size {size}, sample {sample:?}"
            );
            assert_eq!(
                err.position(),
                2,
                "chunk size {size}, sample {sample:?}"
            );
        }
    }
}
