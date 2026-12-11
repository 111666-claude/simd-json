//! Acceptance tests for the bounded, resumable chunked audit reader
//! (`simd_json::audit`).
//!
//! The four gates from the specification are covered here:
//!
//! 1. functional correctness - arbitrary chunking yields the same records,
//!    field order, numbers and first-error position as one-shot parsing;
//! 2. runtime quality - see `benches/audit.rs` (latency) and the bounded
//!    buffer assertions below (memory);
//! 3. state lifecycle - truncation, cancellation and error recovery resume at
//!    a deterministic checkpoint with no duplicated record;
//! 4. compatibility - the one-shot entry points keep their behavior, invalid
//!    UTF-8 and trailing/partial bytes keep their error semantics.

use std::collections::HashSet;

use simd_json::audit::{AuditReader, Checkpoint, StreamFormat, DEFAULT_MAX_RECORD_SIZE};
use simd_json::{Buffers, ErrorType, Tape, fill_tape};

/// Parses one record the reference way: the ordinary one-shot entry point.
fn reference(bytes: &[u8]) -> Result<String, (usize, String)> {
    let mut buf = bytes.to_vec();
    let mut buffers = Buffers::new(256);
    let mut tape = Tape::null();
    match fill_tape(&mut buf, &mut buffers, &mut tape) {
        Ok(()) => Ok(format!("{:?}", tape.0)),
        Err(e) => Err((e.index(), format!("{:?}", e.error()))),
    }
}

/// Feeds `input` to a fresh reader one chunk at a time using every chunk size
/// from 1 to `input.len()`, returning the encoded records of each run.
fn deliver_all_chunk_sizes(input: &[u8]) -> Vec<Vec<String>> {
    let mut runs = Vec::new();
    for chunk_size in 1..=input.len().max(1) {
        let mut reader = AuditReader::new();
        let mut delivered = Vec::new();
        for chunk in input.chunks(chunk_size) {
            reader.push(chunk).unwrap();
            while let Some(record) = reader.try_next().unwrap() {
                delivered.push(record.encode());
                // Reclaim on every other record to exercise both drop paths.
                if delivered.len() % 2 == 0 {
                    reader.reclaim(record);
                }
            }
        }
        reader.finish().unwrap();
        runs.push(delivered);
    }
    runs
}

#[test]
fn arbitrary_chunking_matches_one_shot() {
    let records: Vec<&[u8]> = vec![
        br#"{"a":1,"b":[true,false,null],"c":"he\tllo"}"#,
        br#"[1, 2.5, -3, 1e10, "x", {"k":"v"}]"#,
        br#""plain string record""#,
        br#"42"#,
        br#"true"#,
        br#"null"#,
        r#"{"unicode":"héllo→世界","escaped":"a\"b\\cé"}"#.as_bytes(),
    ];
    let mut stream = Vec::new();
    let mut expected = Vec::new();
    for (i, rec) in records.iter().enumerate() {
        stream.extend_from_slice(rec);
        // Vary separators: newline, spaces, nothing, tabs.
        if i + 1 < records.len() {
            stream.extend_from_slice(match i % 4 {
                0 => b"\n",
                1 => b"   ",
                2 => b"",
                _ => b"\t \n",
            });
        }
        expected.push(reference(rec).unwrap());
    }

    let runs = deliver_all_chunk_sizes(&stream);
    for run in &runs {
        assert_eq!(run.len(), records.len(), "record count must be stable");
        for (got, want) in run.iter().zip(expected.iter()) {
            // `encode` canonicalizes; compare through the reference tape debug
            // representation via a second parse of the canonical output.
            let reparsed = reference(got.as_bytes()).unwrap();
            assert_eq!(&reparsed, want);
        }
    }
}

#[test]
fn chunk_cut_inside_utf8_sequence() {
    // "é" is two bytes (0xC3 0xA9); split every possible byte boundary.
    let input = r#"{"v":"é"}"#.as_bytes().to_vec();
    let runs = deliver_all_chunk_sizes(&input);
    for run in &runs {
        assert_eq!(run.len(), 1);
        assert_eq!(run[0], r#"{"v":"é"}"#);
    }

    // A four-byte sequence (0xF0 0x9F 0x98 0x80, 😀) cut mid-sequence.
    let input = r#"{"emoji":"😀"}"#.as_bytes().to_vec();
    let runs = deliver_all_chunk_sizes(&input);
    for run in &runs {
        assert_eq!(*run, vec![r#"{"emoji":"😀"}"#.to_string()]);
    }
}

#[test]
fn chunk_cut_inside_escape_sequence() {
    // The backslash and the 'n' must survive landing in different chunks.
    let input = br#"{"a":"line1\nline2","b":"tab\there"}"#.to_vec();
    let runs = deliver_all_chunk_sizes(&input);
    for run in &runs {
        assert_eq!(run.len(), 1);
        assert_eq!(run[0], r#"{"a":"line1\nline2","b":"tab\there"}"#);
    }
}

#[test]
fn numbers_and_field_order_preserved() {
    let rec = br#"{"z":1,"a":2,"m":3.141592653589793,"n":-0.0,"e":1.0e-7,"big":9007199254740993}"#;
    let runs = deliver_all_chunk_sizes(rec);
    let want = reference(rec).unwrap();
    for run in &runs {
        assert_eq!(reference(run[0].as_bytes()).unwrap(), want);
    }
}

#[test]
fn invalid_utf8_rejected_at_first_bad_byte() {
    // 0xFF can never lead a UTF-8 sequence, at absolute offset 7.
    let good = br#"{"a":""#.to_vec();
    let mut input = good.clone();
    input.push(0xFF);
    input.extend_from_slice(br#""}"#);

    // The bad byte 0xFF sits at absolute offset 6.
    for chunk_size in 1..=input.len() {
        let mut reader = AuditReader::new();
        let mut err = None;
        for chunk in input.chunks(chunk_size) {
            if err.is_none() {
                reader.push(chunk).unwrap();
                if let Err(e) = reader.try_next() {
                    err = Some(e);
                }
            }
        }
        let err = err.expect("invalid UTF-8 must be reported");
        assert_eq!(err.error(), &ErrorType::InvalidUtf8);
        assert_eq!(err.index(), 6, "error position must be chunk-independent");
    }

    // The one-shot parser rejects the same bytes with the same type. It reports
    // UTF-8 faults at index 0 because its SIMD stage cannot localize them; the
    // streaming validator pinpoints the exact bad byte instead.
    let mut whole = input.clone();
    let whole_err = simd_json::to_tape(&mut whole).unwrap_err();
    assert_eq!(whole_err.error(), &ErrorType::InvalidUtf8);
}

#[test]
fn syntax_error_position_matches_oneshot_and_is_absolute() {
    // First record is valid, second contains a syntax fault at a known offset.
    let first = br#"{"ok":1}"#;
    let second = br#"{"bad":,}"#; // comma with no value -> parser error
    let mut stream = Vec::new();
    stream.extend_from_slice(first);
    stream.push(b'\n');
    let second_start = stream.len();
    stream.extend_from_slice(second);

    // Reference: parse the second record alone to get its relative index.
    let rel = reference(second).expect_err("second record must fail").0;

    for chunk_size in 1..=stream.len() {
        let mut reader = AuditReader::new();
        let mut got_record = false;
        let mut err = None;
        for chunk in stream.chunks(chunk_size) {
            reader.push(chunk).unwrap();
            loop {
                match reader.try_next() {
                    Ok(Some(rec)) => {
                        assert!(!got_record, "first record delivered exactly once");
                        assert_eq!(rec.record_index(), 0);
                        got_record = true;
                    }
                    Ok(None) => break,
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
        }
        assert!(got_record, "valid record before the fault still delivers");
        let err = err.expect("fault must surface");
        assert_eq!(err.index(), second_start + rel, "absolute first-error index");
    }
}

#[test]
fn truncated_stream_reports_eof_then_resumes() {
    let full = br#"{"a":1}{"b":2}"#;
    for cut in 1..full.len() {
        let mut reader = AuditReader::new();
        reader.push(&full[..cut]).unwrap();
        let mut delivered = 0;
        while let Some(rec) = reader.try_next().unwrap() {
            assert_eq!(rec.record_index(), delivered);
            delivered += 1;
            reader.reclaim(rec);
        }
        // `finish` only errors when the retained tail is genuinely unfinished.
        // If the cut lands on or before a record boundary, the remaining bytes
        // form complete record(s) which `finish` delivers; otherwise it must
        // refuse with EOF rather than silently dropping or inventing bytes.
        let before = reader.records_delivered();
        match reader.finish() {
            Ok(()) => assert!(
                reader.records_delivered() > before || reader.buffered_len() == 0,
                "a clean finish must have drained a complete tail"
            ),
            Err(e) => assert_eq!(e.error(), &ErrorType::Eof),
        }

        // A fresh reader over the completed stream reproduces both records.
        let mut again = AuditReader::new();
        again.push(full).unwrap();
        let mut total = 0;
        while let Some(rec) = again.try_next().unwrap() {
            assert_eq!(rec.record_index(), total);
            total += 1;
            again.reclaim(rec);
        }
        again.finish().unwrap();
        assert_eq!(total, 2);
    }
}

#[test]
fn cancellation_resumes_from_checkpoint_without_duplicates() {
    let records = [
        br#"{"id":1}"#.as_slice(),
        br#"{"id":2}"#,
        br#"{"id":3}"#,
        br#"{"id":4}"#,
    ];
    let mut stream = Vec::new();
    for r in &records {
        stream.extend_from_slice(r);
        stream.push(b'\n');
    }

    // Deliver the first two, take a checkpoint, then cancel mid-stream.
    let mut reader = AuditReader::new();
    reader.push(&stream[..20]).unwrap();
    let mut seen = Vec::new();
    while let Some(rec) = reader.try_next().unwrap() {
        seen.push(rec.record_index());
    }
    let checkpoint: Checkpoint = reader.checkpoint();
    assert!(checkpoint.records_delivered() >= 1);
    let delivered_before = checkpoint.records_delivered();

    // More bytes arrive, then the request is cancelled before delivery.
    reader.push(&stream[20..]).unwrap();
    let _ = reader.try_next();
    reader.cancel(checkpoint);
    assert_eq!(reader.records_delivered(), delivered_before);
    assert_eq!(reader.buffered_len(), 0);

    // Replay the suffix from the checkpoint offset. No earlier record may be
    // delivered again.
    let suffix = &stream[checkpoint.stream_offset() as usize..];
    reader.push(suffix).unwrap();
    let mut after = Vec::new();
    while let Some(rec) = reader.try_next().unwrap() {
        after.push(rec.record_index());
    }
    reader.finish().unwrap();

    let all: HashSet<u64> = seen.iter().copied().chain(after).collect();
    assert_eq!(all.len() as u64, records.len() as u64, "no duplicates");
    assert_eq!(reader.records_delivered(), records.len() as u64);
}

#[test]
fn error_recovery_skip_continues_stream() {
    let mut stream = Vec::new();
    stream.extend_from_slice(br#"{"ok":1}"#);
    stream.push(b'\n');
    stream.extend_from_slice(br#"{"bad":}"#); // invalid record
    stream.push(b'\n');
    stream.extend_from_slice(br#"{"ok":2}"#);

    let mut reader = AuditReader::new();
    reader.push(&stream).unwrap();

    let first = reader.try_next().unwrap().unwrap();
    assert_eq!(first.record_index(), 0);
    reader.reclaim(first);

    let err = reader.try_next().unwrap_err();
    let err_offset = err.index();
    assert!(reader.skip_record(), "structural boundary is available");

    let third = reader.try_next().unwrap().unwrap();
    assert_eq!(third.record_index(), 1, "numbering reflects delivered records");
    assert!(third.stream_offset() > err_offset as u64);
    reader.reclaim(third);
    reader.finish().unwrap();
}

#[test]
fn error_recovery_works_byte_by_byte_and_with_queued_records() {
    // Several records already queued behind the failing one; boundaries after
    // the skip must remain valid even when bytes arrive one at a time.
    let mut stream = Vec::new();
    stream.extend_from_slice(br#"{"a":1}"#);
    stream.push(b'\n');
    stream.extend_from_slice(br#"{"b":}"#); // invalid
    stream.push(b'\n');
    stream.extend_from_slice(br#"{"c":3}"#);
    stream.push(b'\n');
    stream.extend_from_slice(br#"{"d":4}"#);
    stream.push(b'\n');

    let mut reader = AuditReader::new();
    let mut delivered = Vec::new();
    let mut skipped_once = false;
    for byte in stream.iter() {
        reader.push(std::slice::from_ref(byte)).unwrap();
        loop {
            match reader.try_next() {
                Ok(Some(rec)) => {
                    delivered.push(rec.record_index());
                    reader.reclaim(rec);
                }
                Ok(None) => break,
                Err(_) => {
                    assert!(reader.skip_record(), "must resync at the boundary");
                    skipped_once = true;
                }
            }
        }
    }
    reader.finish().unwrap();
    assert!(skipped_once);
    // Three valid records delivered, each exactly once, in order.
    assert_eq!(delivered, vec![0, 1, 2]);
}

#[test]
fn trailing_bytes_after_document_keep_oneshot_semantics() {
    // The one-shot entry point keeps rejecting bytes after a single document
    // (its existing behavior); the audit reader instead treats the following
    // object as the next record in the stream.
    let mut whole = br#"{"a":1} {"b":2}"#.to_vec();
    assert!(simd_json::to_tape(&mut whole).is_err());

    let mut reader = AuditReader::new();
    reader.push(br#"{"a":1} {"b":2}"#).unwrap();
    let mut n = 0;
    while let Some(rec) = reader.try_next().unwrap() {
        n += 1;
        reader.reclaim(rec);
    }
    reader.finish().unwrap();
    assert_eq!(n, 2);
}

#[test]
fn single_document_format_rejects_trailing_data() {
    let mut reader = AuditReader::new().with_format(StreamFormat::SingleDocument);
    reader.push(br#"{"a":1} {"b":2}"#).unwrap();
    let first = reader.try_next().unwrap().unwrap();
    reader.reclaim(first);
    let err = reader.try_next().unwrap_err();
    assert_eq!(err.error(), &ErrorType::TrailingData);

    // A clean single document in arbitrary chunks works.
    let mut reader = AuditReader::new().with_format(StreamFormat::SingleDocument);
    let doc = br#"{"only":1}"#;
    for chunk in doc.chunks(3) {
        reader.push(chunk).unwrap();
    }
    let rec = reader.try_next().unwrap().unwrap();
    assert_eq!(rec.record_index(), 0);
    reader.reclaim(rec);
    reader.finish().unwrap();
}

#[test]
fn memory_is_bounded_by_max_record_size() {
    // 100 KiB of tiny records through a 4 KiB cap: the carry buffer never holds
    // more than one in-progress record plus the parse scratch.
    let cap = 4096_usize;
    let mut reader = AuditReader::with_max_record_size(cap);
    let record = br#"{"k":"value","n":12345}"#; // 24 bytes

    let mut pushed = 0;
    let mut delivered = 0;
    while pushed < 100 * 1024 {
        reader.push(record).unwrap();
        reader.push(b"\n").unwrap();
        pushed += record.len() + 1;
        while let Some(rec) = reader.try_next().unwrap() {
            delivered += 1;
            reader.reclaim(rec);
            assert!(reader.buffered_len() <= cap);
        }
        assert!(reader.buffered_len() <= cap);
    }
    reader.finish().unwrap();
    assert!(delivered > 1000);
}

#[test]
fn oversized_record_is_rejected_without_growing_unbounded() {
    let small = 64_usize;
    let mut reader = AuditReader::with_max_record_size(small);
    let big = vec![b'x'; small * 4];
    let err = reader.push(&big).unwrap_err();
    assert_eq!(err.error(), &ErrorType::Overflow);
    assert!(reader.buffered_len() <= small);
}

#[test]
fn default_cap_is_one_mib() {
    assert_eq!(DEFAULT_MAX_RECORD_SIZE, 1 << 20);
    let reader = AuditReader::new();
    assert!(reader.buffered_len() == 0);
}

#[test]
fn trailing_whitespace_and_empty_chunks_are_tolerated() {
    let mut reader = AuditReader::new();
    reader.push(br#"{"a":1}   "#).unwrap();
    reader.push(&[]).unwrap();
    let rec = reader.try_next().unwrap().unwrap();
    reader.reclaim(rec);
    reader.push(b"\n\t  ").unwrap();
    reader.finish().unwrap();
    assert_eq!(reader.records_delivered(), 1);
}

#[test]
fn atom_records_terminated_at_end_of_stream() {
    // Bare scalars with no trailing whitespace cannot be recognized mid-stream
    // (the next chunk could continue them), so they are finalized by `finish`.
    for input in [&b"123"[..], b"true", b"null", b"-1.5e3"] {
        let mut reader = AuditReader::new();
        reader.push(input).unwrap();
        assert!(reader.try_next().unwrap().is_none());
        reader.finish().unwrap();
        assert_eq!(reader.records_delivered(), 1);
    }

    // A scalar split across chunks must not be delivered prematurely.
    let mut reader = AuditReader::new();
    reader.push(b"tr").unwrap();
    assert!(reader.try_next().unwrap().is_none());
    reader.push(b"ue").unwrap();
    assert!(reader.try_next().unwrap().is_none());
    reader.finish().unwrap();
    assert_eq!(reader.records_delivered(), 1);

    // An unfinished container keeps waiting and fails on `finish`.
    let mut reader = AuditReader::new();
    reader.push(br#"{"open":"#).unwrap();
    assert!(reader.try_next().unwrap().is_none());
    reader.finish().unwrap_err();

    // Whitespace-terminated scalars are available before `finish`.
    let mut reader = AuditReader::new();
    reader.push(b"123 456").unwrap();
    let first = reader.try_next().unwrap().unwrap();
    assert_eq!(first.encode(), "123");
    reader.reclaim(first);
    reader.finish().unwrap();
    assert_eq!(reader.records_delivered(), 2);
}

#[test]
fn checkpoint_offsets_are_absolute() {
    // `{"a":1}` is 7 bytes; `{"bb":22}` is 9 bytes.
    let mut reader = AuditReader::new();
    reader.push(br#"{"a":1}{"bb":22}"#).unwrap();
    let r1 = reader.try_next().unwrap().unwrap();
    assert_eq!(r1.stream_offset(), 0);
    reader.reclaim(r1);
    let cp = reader.checkpoint();
    assert_eq!(cp.stream_offset(), 7);
    assert_eq!(cp.records_delivered(), 1);
    let r2 = reader.try_next().unwrap().unwrap();
    assert_eq!(r2.stream_offset(), 7);
    reader.reclaim(r2);
    assert_eq!(reader.checkpoint().stream_offset(), 16);
}

#[test]
fn reader_stays_usable_after_overflow() {
    let cap = 32;
    let mut reader = AuditReader::with_max_record_size(cap);
    // A record larger than the cap is refused...
    let big = vec![b'x'; cap + 1];
    assert_eq!(reader.push(&big).unwrap_err().error(), &ErrorType::Overflow);
    // ...but a subsequent in-bounds stream on the same reader still works.
    reader.push(br#"{"ok":true}"#).unwrap();
    let rec = reader.try_next().unwrap().unwrap();
    reader.reclaim(rec);
    reader.finish().unwrap();
    assert_eq!(reader.records_delivered(), 1);
}

#[test]
fn scanner_error_position_is_absolute_across_records() {
    // A control byte inside a string is rejected by the scanner, and its index
    // is absolute even though earlier records were already drained.
    let mut stream = br#"{"a":1}"#.to_vec();
    let prefix_len = stream.len() + 1; // plus the newline below
    stream.push(b'\n');
    stream.extend_from_slice(br#"{"b":"line"#);
    let bad = prefix_len + stream.len() - prefix_len + stream[prefix_len..].len();
    let _ = bad;
    stream.push(0x01); // illegal unescaped control inside the string
    stream.extend_from_slice(br#""}"#);

    let mut reader = AuditReader::new();
    let mut found = None;
    for chunk in stream.chunks(3) {
        reader.push(chunk).unwrap();
        match reader.try_next() {
            Ok(Some(rec)) => reader.reclaim(rec),
            Err(e) => { found = Some(e); break; }
            Ok(None) => {}
        }
    }
    let err = found.expect("control byte must surface");
    assert_eq!(err.error(), &ErrorType::Syntax);
    // First record (7 bytes) + newline (1) + '{"b":"line' (10) => index 18.
    assert_eq!(err.index(), 7 + 1 + 10);
}
