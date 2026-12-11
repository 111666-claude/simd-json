//! Acceptance gate for per-document error isolation on the fixed 256-document
//! log stream (`simd_json::logstream`).
//!
//! The fixed stream is built deterministically: 256 high-density small JSON
//! messages in line framing, with truncation, illegal escapes (including a
//! malformed `\u` sequence) and ordinary valid messages inserted at fixed
//! ordinals. An independent checklist is built at the same time:
//!
//! * the generator records the exact canonical first-error offset of every
//!   inserted defect (the cut point for truncation, the backslash for an
//!   escape defect);
//! * each line is additionally parsed with the unchanged one-shot entry point
//!   [`simd_json::to_owned_value`], giving the reference value / raw error
//!   classification and index.
//!
//! Both stream entry points (`read_owned` and `read_borrowed`) must reproduce
//! the checklist in order, with identical first-error positions; cancellation
//! and checkpoint resume must continue from the last confirmed document without
//! skipping or replaying.

use simd_json::logstream::{Checkpoint, Framing, LogStream, read_borrowed, read_owned};
use simd_json::prelude::*;
use simd_json::{ErrorType, OwnedValue, to_owned_value};

const DOCUMENT_COUNT: usize = 256;

/// Corruption schedule: `(ordinal, kind)`. The ordinals are fixed so the
/// "first error" position is stable across runs and entry points.
#[derive(Clone, Copy, Debug)]
enum Defect {
    /// The valid document is cut after this many bytes; expected position is
    /// the cut length.
    Truncated(usize),
    /// A `\q` illegal escape; expected position is the backslash offset.
    IllegalEscape,
    /// A `\u12G4` malformed unicode escape; expected position is the backslash.
    BadUnicode,
}

fn schedule() -> Vec<(usize, Defect)> {
    vec![
        (17, Defect::Truncated(52)),
        (53, Defect::IllegalEscape),
        (77, Defect::BadUnicode),
        (96, Defect::Truncated(61)),
        (141, Defect::IllegalEscape),
        (165, Defect::BadUnicode),
        (188, Defect::Truncated(45)),
        (220, Defect::IllegalEscape),
    ]
}

/// A dense, escape-free valid message. No backslashes are present so that a
/// truncation cut can never land inside an escape sequence.
fn good_line(i: usize) -> String {
    let minute = i % 60;
    let second = (i * 13 + 7) % 60;
    let score = i as f64 * 0.25 + 0.5;
    let count = i * 2 + 1;
    format!(
        "{{\"id\":{i},\"ts\":\"2026-12-12T04:{minute:02}:{second:02}Z\",\"ev\":\"login-ok-{i}\",\
         \"ok\":true,\"score\":{score},\"count\":{count},\"tags\":[\"a\",\"b\",{i},\"tag-{i}\"],\
         \"meta\":{{\"k\":\"msg-{i}\",\"dup\":{i},\"u\":\"用户{i}\",\"flag\":false,\"nil\":null}}}}"
    )
}

/// Builds an illegal-escape line and returns `(line, backslash_offset)`.
fn illegal_escape_line(i: usize, bad_unicode: bool) -> (String, usize) {
    let mut line = String::new();
    line.push_str("{\"id\":");
    line.push_str(&i.to_string());
    line.push_str(",\"note\":\"");
    let backslash = line.len();
    line.push('\\');
    if bad_unicode {
        line.push_str("u12G4");
    } else {
        line.push('q');
    }
    line.push_str("\",\"ok\":true,\"tail\":[1,2,{\"k\":\"v\"}]}");
    (line, backslash)
}

/// One checklist entry for a single document slot.
struct Slot {
    ordinal: usize,
    line: Vec<u8>,
    /// Generator-known canonical first-error offset (`None` for valid docs).
    expected_position: Option<usize>,
    /// Reference result from the unchanged single-document entry point.
    reference: Result<OwnedValue, simd_json::Error>,
}

struct Fixture {
    stream: Vec<u8>,
    slots: Vec<Slot>,
    /// Start offset of every line in `stream`.
    line_starts: Vec<usize>,
    /// Ordinal of the first corrupted slot.
    first_bad: usize,
}

fn build_fixture() -> Fixture {
    let defects = schedule();
    let mut stream = Vec::with_capacity(DOCUMENT_COUNT * 170);
    let mut slots = Vec::with_capacity(DOCUMENT_COUNT);
    let mut line_starts = Vec::with_capacity(DOCUMENT_COUNT);
    let mut first_bad = None;

    for i in 0..DOCUMENT_COUNT {
        line_starts.push(stream.len());
        let defect = defects.iter().find(|(ord, _)| *ord == i).map(|(_, d)| *d);

        let (line, expected_position) = match defect {
            None => (good_line(i).into_bytes(), None),
            Some(Defect::Truncated(cut)) => {
                let full = good_line(i);
                let cut = cut.min(full.len());
                (full.as_bytes()[..cut].to_vec(), Some(cut))
            }
            Some(Defect::IllegalEscape) => {
                let (line, pos) = illegal_escape_line(i, false);
                (line.into_bytes(), Some(pos))
            }
            Some(Defect::BadUnicode) => {
                let (line, pos) = illegal_escape_line(i, true);
                (line.into_bytes(), Some(pos))
            }
        };

        if defect.is_some() && first_bad.is_none() {
            first_bad = Some(i);
        }

        // Independent reference: the ordinary one-shot entry on exactly this
        // document's bytes. A clone is parsed because parsing rewrites in place.
        let mut reference_buf = line.clone();
        let reference = to_owned_value(&mut reference_buf);

        stream.extend_from_slice(&line);
        stream.push(b'\n');
        slots.push(Slot {
            ordinal: i,
            line,
            expected_position,
            reference,
        });
    }

    Fixture {
        stream,
        slots,
        line_starts,
        first_bad: first_bad.expect("schedule must contain a defect"),
    }
}

/// Converts a simd-json DOM value (owned or borrowed) to a serde value for
/// semantic comparison with the independent serde_json oracle.
#[cfg(feature = "serde_impl")]
fn to_serde<V: serde::Serialize>(value: &V) -> serde_json::Value {
    serde_json::to_value(value).expect("simd value must serialize to serde_json")
}

#[test]
fn fixed_256_stream_matches_independent_checklist_on_both_entries() {
    let fixture = build_fixture();
    assert_eq!(fixture.slots.len(), DOCUMENT_COUNT);
    assert_eq!(schedule().len(), 8);

    // ---- Owned entry -----------------------------------------------------
    let mut owned_buf = fixture.stream.clone();
    let owned = read_owned(&mut owned_buf);
    assert_eq!(owned.len(), DOCUMENT_COUNT, "one outcome per document slot");
    let owned_ordinals: Vec<usize> = owned.iter().map(|o| o.ordinal).collect();
    assert_eq!(owned_ordinals, (0..DOCUMENT_COUNT).collect::<Vec<_>>());

    // ---- Borrowed entry (separate materialization of the fixed stream) ----
    let mut borrowed_buf = fixture.stream.clone();
    let borrowed = read_borrowed(&mut borrowed_buf);
    assert_eq!(borrowed.len(), DOCUMENT_COUNT);
    let borrowed_ordinals: Vec<usize> = borrowed.iter().map(|o| o.ordinal).collect();
    assert_eq!(borrowed_ordinals, (0..DOCUMENT_COUNT).collect::<Vec<_>>());

    // ---- Per-slot checklist comparison -----------------------------------
    for (i, slot) in fixture.slots.iter().enumerate() {
        let ordinal = slot.ordinal;
        let o = &owned[i];
        let b = &borrowed[i];
        assert_eq!(o.ordinal, ordinal);
        assert_eq!(b.ordinal, ordinal);
        assert_eq!(o.start, fixture.line_starts[i], "owned start for {ordinal}");
        assert_eq!(
            b.start, fixture.line_starts[i],
            "borrowed start for {ordinal}"
        );
        assert_eq!(
            o.end - o.start,
            slot.line.len(),
            "frame length for {ordinal}"
        );

        match (&o.result, &slot.reference) {
            (Ok(got), Ok(reference)) => {
                // The stream entry must reproduce the one-shot result exactly.
                assert_eq!(got, reference, "owned value mismatch at ordinal {ordinal}");
                assert!(
                    b.is_ok(),
                    "borrowed entry must accept good ordinal {ordinal}"
                );
                // Independently cross-check the decoded semantics with
                // serde_json when the serde integration is built.
                #[cfg(feature = "serde_impl")]
                {
                    let serde_buf = slot.line.clone();
                    let serde_expected: serde_json::Value =
                        serde_json::from_slice(&serde_buf).expect("checklist line is valid");
                    assert_eq!(to_serde(got), serde_expected, "serde mismatch at {ordinal}");
                    assert_eq!(
                        to_serde(b.value().unwrap()),
                        serde_expected,
                        "borrowed serde mismatch at {ordinal}"
                    );
                }
                // Every good document keeps its own identity/keys.
                assert_eq!(got["id"].as_u64(), Some(ordinal as u64));
            }
            (Err(got), Err(reference)) => {
                let expected_pos = slot
                    .expected_position
                    .unwrap_or_else(|| panic!("bad slot {ordinal} lacks expected position"));
                // Classification and raw coordinate match the unchanged parser.
                assert_eq!(got.kind, *reference.error(), "error kind at {ordinal}");
                assert_eq!(got.raw_error(), reference, "raw error at {ordinal}");
                assert_eq!(got.raw_index(), reference.index(), "raw index at {ordinal}");
                // Stable canonical first-error position matches the manifest.
                assert_eq!(
                    got.position, expected_pos,
                    "canonical position at {ordinal}"
                );
                assert_eq!(
                    got.absolute_position,
                    fixture.line_starts[i] + expected_pos,
                    "absolute position at {ordinal}"
                );
                // The borrowed entry reports the identical first error.
                let be = b
                    .error()
                    .unwrap_or_else(|| panic!("borrowed must fail at {ordinal}"));
                assert_eq!(be.position, expected_pos, "borrowed position at {ordinal}");
                assert_eq!(be.absolute_position, got.absolute_position);
                assert_eq!(be.kind, got.kind);
                assert_eq!(be.raw_index(), got.raw_index());
                // The failed frame is exactly this slot's line.
                assert_eq!(got.start, fixture.line_starts[i]);
                assert_eq!(got.end, fixture.line_starts[i] + slot.line.len());
            }
            (Ok(_), Err(e)) => {
                panic!("stream accepted a slot the reference rejects at {ordinal}: {e}")
            }
            (Err(e), Ok(_)) => panic!("stream rejected a valid slot at {ordinal}: {e}"),
        }
    }

    // ---- First-error location across the whole fixed stream ---------------
    let first_owned = owned
        .iter()
        .find(|o| o.is_err())
        .expect("there is a first error");
    let first_borrowed = borrowed
        .iter()
        .find(|o| o.is_err())
        .expect("there is a first error");
    assert_eq!(first_owned.ordinal, fixture.first_bad);
    assert_eq!(first_borrowed.ordinal, fixture.first_bad);
    let first_slot = &fixture.slots[fixture.first_bad];
    let first_pos = first_slot.expected_position.unwrap();
    assert_eq!(first_owned.error().unwrap().position, first_pos);
    assert_eq!(first_borrowed.error().unwrap().position, first_pos);
    assert_eq!(
        first_owned.error().unwrap().absolute_position,
        fixture.line_starts[fixture.first_bad] + first_pos
    );

    // The two entries agree on every ordered outcome's classification and
    // stable first-error position.
    for (o, b) in owned.iter().zip(borrowed.iter()) {
        match (&o.result, &b.result) {
            (Ok(_), Ok(_)) => {}
            (Err(oe), Err(be)) => {
                assert_eq!(oe.ordinal, be.ordinal);
                assert_eq!(oe.position, be.position);
                assert_eq!(oe.absolute_position, be.absolute_position);
                assert_eq!(oe.kind, be.kind);
            }
            _ => panic!("entry divergence at ordinal {}", o.ordinal),
        }
    }
}

#[test]
fn bad_documents_never_pollute_later_keys_or_buffers() {
    // Repeatedly alternate a shared key shape with corrupt documents; every
    // following valid message must carry its own values, proving no key table
    // or parser buffer is reused from a failed frame.
    let mut stream = Vec::new();
    let mut expected_ids = Vec::new();
    for i in 0..40u64 {
        stream.extend_from_slice(format!(r#"{{"seq":{i},"k":"key-{i}"}}"#).as_bytes());
        stream.push(b'\n');
        expected_ids.push(i);
        if i % 4 == 1 {
            // Illegal escape inside a document that reuses the same key names.
            stream.extend_from_slice(br#"{"seq":-1,"k":"broken","bad":"\q"}"#);
            stream.push(b'\n');
        } else if i % 4 == 3 {
            // Truncation mid-document.
            stream.extend_from_slice(b"{\"seq\":");
            stream.extend_from_slice(i.to_string().as_bytes());
            stream.extend_from_slice(b",\"k\":\"cut-off");
            stream.push(b'\n');
        }
    }
    let mut buf = stream.clone();
    let outcomes = read_owned(&mut buf);

    let mut good_seqs = Vec::new();
    let mut bad_count = 0;
    for outcome in &outcomes {
        match &outcome.result {
            Ok(v) => {
                let seq = v["seq"].as_u64().expect("seq is integer");
                let k = v["k"].as_str().expect("k is string");
                assert_eq!(
                    k,
                    format!("key-{seq}"),
                    "key/value state leaked at {outcome:?}"
                );
                good_seqs.push(seq);
            }
            Err(e) => {
                bad_count += 1;
                assert!(matches!(
                    e.kind,
                    ErrorType::InvalidEscape
                        | ErrorType::Syntax
                        | ErrorType::Eof
                        | ErrorType::UnterminatedString
                ));
            }
        }
    }
    assert_eq!(good_seqs, expected_ids);
    assert_eq!(bad_count, 20, "10 illegal escapes + 10 truncations");
    assert_eq!(outcomes.len(), 60); // 40 good + 20 bad slots
}

#[test]
fn cancellation_resumes_from_last_confirmed_document_without_dup_or_skip() {
    let fixture = build_fixture();
    let full_ordinals: Vec<usize> = read_owned(&mut fixture.stream.clone())
        .into_iter()
        .map(|o| o.ordinal)
        .collect();
    assert_eq!(full_ordinals, (0..DOCUMENT_COUNT).collect::<Vec<_>>());

    // Cancel at every representative boundary, including immediately after the
    // first bad document (ordinal 17) and before it.
    for cut in [0usize, 1, 16, 17, 18, 50, 96, 177, 255, 256] {
        let mut buf = fixture.stream.clone();
        let mut reader = LogStream::open(&mut buf);

        let mut confirmed = Vec::new();
        for _ in 0..cut {
            let outcome = reader.next_doc().expect("document available before cut");
            confirmed.push(outcome.ordinal);
        }
        let checkpoint: Checkpoint = reader.checkpoint();
        drop(reader); // cancellation: the reader is abandoned here

        // A fresh reader over the same fixed stream restores the checkpoint and
        // continues from the next complete document.
        let mut resumed = LogStream::from_checkpoint(&mut buf, checkpoint);
        let mut rest = Vec::new();
        while let Some(outcome) = resumed.next_doc() {
            rest.push(outcome.ordinal);
        }

        let mut combined = confirmed;
        combined.extend(rest);
        assert_eq!(
            combined,
            (0..DOCUMENT_COUNT).collect::<Vec<_>>(),
            "cut={cut}: resume skipped or replayed a document"
        );

        // The checkpoint ordinal/offset contract points exactly at document cut.
        assert_eq!(checkpoint.ordinal, cut, "cut={cut}");
        if cut < DOCUMENT_COUNT {
            assert_eq!(
                checkpoint.offset, fixture.line_starts[cut],
                "cut={cut}: offset"
            );
        } else {
            assert_eq!(
                checkpoint.offset,
                fixture.stream.len(),
                "cut=256: EOF offset"
            );
        }
    }
}

#[test]
fn batched_checkpoint_chain_delivers_every_document_once() {
    // Simulate a consumer that processes a batch, checkpoints, cancels, and
    // resumes with a brand-new reader repeatedly over the same buffer.
    let fixture = build_fixture();
    let mut buf = fixture.stream.clone();
    let mut delivered = Vec::new();
    let mut cp = Checkpoint::new(0, 0);
    let batch = 37usize;

    loop {
        let mut reader = LogStream::from_checkpoint(&mut buf, cp);
        let mut in_batch = 0;
        while in_batch < batch {
            let Some(outcome) = reader.next_doc() else {
                break;
            };
            delivered.push(outcome.ordinal);
            in_batch += 1;
        }
        cp = reader.checkpoint();
        if cp.ordinal >= DOCUMENT_COUNT {
            break;
        }
    }

    let mut sorted = delivered.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..DOCUMENT_COUNT).collect::<Vec<_>>(), "no skip");
    let unique: std::collections::HashSet<usize> = delivered.iter().copied().collect();
    assert_eq!(unique.len(), DOCUMENT_COUNT, "no replay");
    assert_eq!(delivered.len(), DOCUMENT_COUNT);
}

#[test]
fn explicit_framing_modes_keep_order_and_first_error() {
    // Newline framing on a CRLF + blank-line log.
    let mut nl = b"{\"a\":1}\r\n\r\n{\"bad\":\"\\q\"}\r\n{\"c\":3}\r\n".to_vec();
    let outcomes = read_owned(&mut nl);
    assert_eq!(outcomes.len(), 3);
    assert_eq!(outcomes[0].ordinal, 0);
    assert!(outcomes[0].is_ok());
    assert_eq!(outcomes[1].ordinal, 1);
    let err = outcomes[1].error().unwrap();
    // Line is `{"bad":"\q"}`; the `\q` backslash is at offset 8.
    assert_eq!(err.position, 8);
    assert!(outcomes[2].is_ok());

    // Boundary framing on back-to-back roots, bad first.
    let mut glued = br#"{"x":"\q"}{"ok":true}[1,2]"#.to_vec();
    let outcomes = LogStream::with_framing(&mut glued, Framing::Boundaries).collect::<Vec<_>>();
    assert_eq!(outcomes.len(), 3);
    assert!(outcomes[0].is_err());
    assert_eq!(outcomes[0].error().unwrap().position, 6);
    assert!(outcomes[1].is_ok());
    assert_eq!(outcomes[1].value().unwrap()["ok"], true);
    assert!(outcomes[2].is_ok());

    // Auto detects the newline in the first buffer and the glued shape second.
    let mut auto_nl = b"{\"a\":1}\n{\"b\":2}\n".to_vec();
    assert_eq!(LogStream::open(&mut auto_nl).count(), 2);
    let mut auto_glued = br#"{"a":1}{"b":2}"#.to_vec();
    assert_eq!(LogStream::open(&mut auto_glued).count(), 2);

    // The borrowed entry with explicit line framing agrees on positions.
    let mut borrowed_buf = b"{\"a\":1}\n{\"bad\":\"\\q\"}\n".to_vec();
    let borrowed = read_borrowed(&mut borrowed_buf);
    assert_eq!(borrowed[1].error().unwrap().position, 8);
}

#[cfg(feature = "serde_impl")]
#[test]
fn typed_serde_entry_isolates_documents() {
    #[derive(serde::Deserialize, PartialEq, Debug)]
    struct Msg {
        id: u64,
        #[serde(default)]
        name: String,
    }

    let mut stream =
        b"{\"id\":1,\"name\":\"a\"}\n{\"id\":2,\"bad\":\"\\q\"}\n{\"id\":3,\"name\":\"c\"}\n"
            .to_vec();
    let outcomes = simd_json::logstream::read_typed::<Msg>(&mut stream);
    assert_eq!(outcomes.len(), 3);
    assert_eq!(outcomes[0].value().unwrap().id, 1);
    assert!(outcomes[1].is_err());
    assert_eq!(outcomes[2].value().unwrap().id, 3);
    assert_eq!(outcomes[2].value().unwrap().name, "c");
}
