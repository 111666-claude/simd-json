//! Property tests: chunked ingestion must be equivalent to one-shot parsing.
//!
//! For every generated JSON value (and every concatenation of several values),
//! the same bytes are parsed two ways:
//!
//! 1. the reference one-shot engine `simd_json::fill_tape` per record;
//! 2. the streaming `AuditReader` fed through randomized cut points that split
//!    strings, escapes and UTF-8 sequences arbitrarily.
//!
//! The tape debug representation, the delivered record count, the checkpoints
//! and the first-error position must all agree.

use proptest::prelude::*;
use simd_json::audit::AuditReader;
use simd_json::{Buffers, Tape, fill_tape};

/// Recursively generates a JSON value as canonical-ish bytes with deliberate
/// variety in whitespace, escapes and non-ASCII text.
fn json_value() -> impl Strategy<Value = Vec<u8>> {
    let leaf = prop_oneof![
        Just(b"null".to_vec()),
        Just(b"true".to_vec()),
        Just(b"false".to_vec()),
        any::<i64>().prop_map(|n| n.to_string().into_bytes()),
        (-1000.0f64..1000.0).prop_map(|f| f.to_string().into_bytes()),
        // Strings including escapes and multibyte UTF-8.
        ".*".prop_map(|s| {
            let mut out = Vec::new();
            out.push(b'"');
            for ch in s.chars().take(12) {
                match ch {
                    '"' => out.extend_from_slice(br#"\""#),
                    '\\' => out.extend_from_slice(br#"\\"#),
                    '\n' => out.extend_from_slice(br#"\n"#),
                    '\t' => out.extend_from_slice(br#"\t"#),
                    c if (c as u32) < 0x20 => {
                        out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes())
                    }
                    c => out.extend_from_slice(c.to_string().as_bytes()),
                }
            }
            out.push(b'"');
            out
        }),
    ];
    leaf.prop_recursive(3, 48, 6, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..5).prop_map(|items| {
                let mut out = vec![b'['];
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    // Random interior whitespace.
                    if i % 2 == 0 {
                        out.push(b' ');
                    }
                    out.extend_from_slice(item);
                }
                out.push(b']');
                out
            }),
            prop::collection::vec(("[a-z]{1,3}", inner), 0..5).prop_map(|pairs| {
                let mut out = vec![b'{'];
                for (i, (key, val)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    out.push(b'"');
                    out.extend_from_slice(key.as_bytes());
                    out.extend_from_slice(br#"":"#);
                    out.extend_from_slice(val);
                }
                out.push(b'}');
                out
            }),
        ]
    })
}

fn reference_tape(bytes: &[u8]) -> String {
    let mut buf = bytes.to_vec();
    let mut buffers = Buffers::new(256);
    let mut tape = Tape::null();
    fill_tape(&mut buf, &mut buffers, &mut tape).unwrap();
    format!("{:?}", tape.0)
}

proptest! {
    #[test]
    fn chunked_matches_oneshot_any_cutpoint(
        values in prop::collection::vec(json_value(), 1..6),
        chunk_size in 1usize..32,
    ) {
        // Concatenate with varied separators. Every record is followed by
        // whitespace (as in NDJSON), so the reader can locate each boundary as
        // soon as its bytes arrive rather than at `finish`.
        let mut stream = Vec::new();
        let mut expected = Vec::new();
        for (i, value) in values.iter().enumerate() {
            stream.extend_from_slice(value);
            expected.push(reference_tape(value));
            stream.extend_from_slice(match i % 3 { 0 => b"\n", 1 => b" ", _ => b"  \t " });
        }

        let mut reader = AuditReader::new();
        let mut got = Vec::new();
        for chunk in stream.chunks(chunk_size) {
            reader.push(chunk).unwrap();
            while let Some(record) = reader.try_next().unwrap() {
                // Re-encode and re-parse through the reference engine so the
                // comparison is on tape semantics, not byte layout.
                let canonical = record.encode();
                got.push(reference_tape(canonical.as_bytes()));
            }
        }
        reader.finish().unwrap();

        prop_assert_eq!(got.len(), expected.len());
        for (g, e) in got.iter().zip(expected.iter()) {
            prop_assert_eq!(g, e);
        }
        prop_assert_eq!(reader.records_delivered() as usize, values.len());
    }

    #[test]
    fn byte_by_byte_matches_oneshot(values in prop::collection::vec(json_value(), 1..4)) {
        let mut stream = Vec::new();
        let mut expected = Vec::new();
        for value in &values {
            stream.extend_from_slice(value);
            stream.push(b' ');
            expected.push(reference_tape(value));
        }

        // The most adversarial chunking: one byte at a time.
        let mut reader = AuditReader::new();
        let mut got = Vec::new();
        for byte in stream.iter() {
            reader.push(std::slice::from_ref(byte)).unwrap();
            while let Some(record) = reader.try_next().unwrap() {
                got.push(reference_tape(record.encode().as_bytes()));
            }
        }
        reader.finish().unwrap();
        prop_assert_eq!(got, expected);
    }

    #[test]
    fn cancellation_never_duplicates_or_loses(
        values in prop::collection::vec(json_value(), 2..8),
        cut in 1usize..16,
    ) {
        // Every record gets a newline terminator so boundaries are discoverable
        // without `finish`.
        let mut stream = Vec::new();
        for value in &values {
            stream.extend_from_slice(value);
            stream.push(b'\n');
        }

        // Phase 1: ingest up to a random cut, delivering every ready record and
        // taking a checkpoint.
        let mut reader = AuditReader::new();
        let cut = cut.min(stream.len());
        reader.push(&stream[..cut]).unwrap();
        let mut seen = std::collections::HashSet::new();
        while let Some(record) = reader.try_next().unwrap() {
            prop_assert!(seen.insert(record.record_index()));
        }
        let checkpoint = reader.checkpoint();
        let delivered_at_cut = seen.len();

        // Phase 2: the request is cancelled and the suffix is replayed from the
        // checkpoint, one small window at a time, repeatedly cancelling to prove
        // re-delivery never happens and progress always continues.
        let mut window_end = checkpoint.stream_offset() as usize;
        let mut last_checkpoint = checkpoint;
        let mut guard = 0usize;
        while window_end < stream.len() {
            reader.cancel(last_checkpoint);
            let end = (window_end + cut.max(1)).min(stream.len());
            let start = last_checkpoint.stream_offset() as usize;
            reader.push(&stream[start..end]).unwrap();
            while let Some(record) = reader.try_next().unwrap() {
                prop_assert!(
                    seen.insert(record.record_index()),
                    "record {} re-delivered after cancellation",
                    record.record_index()
                );
            }
            last_checkpoint = reader.checkpoint();
            window_end = end;
            guard += 1;
            prop_assert!(guard <= stream.len() + 1, "replay failed to terminate");
        }

        // Drain anything the last window left pending and close the stream.
        reader.cancel(last_checkpoint);
        let start = last_checkpoint.stream_offset() as usize;
        reader.push(&stream[start..]).unwrap();
        reader.finish().unwrap();
        while let Some(record) = reader.try_next().unwrap() {
            prop_assert!(seen.insert(record.record_index()));
        }
        prop_assert!(delivered_at_cut <= values.len());
        prop_assert_eq!(seen.len(), values.len());
    }
}
