//! Acceptance gate for per-document error isolation in multi-root log streams
//! (`simd_json::logstream`).
//!
//! Builds the fixed stream from the task specification: exactly 256
//! high-density small JSON messages in line framing, with truncation, illegal
//! escapes (including a malformed `\u` sequence) and valid messages inserted at
//! fixed ordinals. It then checks both required gates:
//!
//! 1. **Functional correctness and compatibility** - the owned and borrowed
//!    entry points both yield 256 ordered outcomes; every good document
//!    matches its own identity and every bad document reports the manifest's
//!    first-error position (document-relative and absolute); the first error
//!    is at the fixed ordinal/offset.
//! 2. **State lifecycle** - cancellation at a checkpoint and repeated
//!    batch/checkpoint resume over the same buffer deliver every document
//!    exactly once, continuing from the last confirmed boundary.
//!
//! Run with `cargo run --example logstream_gate` (add `--release` for timing
//! measurements). The process exits non-zero if any gate fails.

use std::process::ExitCode;

use simd_json::logstream::{Checkpoint, LogStream, read_borrowed, read_owned};
use simd_json::prelude::*;

const DOCUMENTS: usize = 256;

#[derive(Clone, Copy)]
enum Defect {
    Truncated(usize),
    IllegalEscape,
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

fn defective_line(i: usize, defect: Defect) -> (Vec<u8>, usize) {
    match defect {
        Defect::Truncated(cut) => {
            let full = good_line(i);
            let cut = cut.min(full.len());
            (full.as_bytes()[..cut].to_vec(), cut)
        }
        Defect::IllegalEscape | Defect::BadUnicode => {
            let mut line = String::new();
            line.push_str("{\"id\":");
            line.push_str(&i.to_string());
            line.push_str(",\"note\":\"");
            let backslash = line.len();
            line.push('\\');
            match defect {
                Defect::BadUnicode => line.push_str("u12G4"),
                _ => line.push('q'),
            }
            line.push_str("\",\"ok\":true,\"tail\":[1,2,{\"k\":\"v\"}]}");
            (line.into_bytes(), backslash)
        }
    }
}

struct Fixture {
    stream: Vec<u8>,
    line_starts: Vec<usize>,
    expected_bad_positions: Vec<Option<usize>>,
    first_bad: usize,
}

fn build_fixture() -> Fixture {
    let defects = schedule();
    let mut stream = Vec::with_capacity(DOCUMENTS * 170);
    let mut line_starts = Vec::with_capacity(DOCUMENTS);
    let mut expected = Vec::with_capacity(DOCUMENTS);
    let mut first_bad = None;

    for i in 0..DOCUMENTS {
        line_starts.push(stream.len());
        let defect = defects.iter().find(|(ord, _)| *ord == i).map(|(_, d)| *d);
        let (line, pos) = match defect {
            None => (good_line(i).into_bytes(), None),
            Some(d) => {
                let (line, pos) = defective_line(i, d);
                (line, Some(pos))
            }
        };
        if defect.is_some() && first_bad.is_none() {
            first_bad = Some(i);
        }
        stream.extend_from_slice(&line);
        stream.push(b'\n');
        expected.push(pos);
    }

    Fixture {
        stream,
        line_starts,
        expected_bad_positions: expected,
        first_bad: first_bad.unwrap(),
    }
}

fn fail(message: impl Into<String>) -> String {
    message.into()
}

fn run() -> Result<(), String> {
    let fixture = build_fixture();
    let bad_slots: Vec<usize> = fixture
        .expected_bad_positions
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.map(|_| i))
        .collect();
    println!(
        "Fixed stream: {} documents ({} bytes), {} corrupted slots at {:?}; first error ordinal {}",
        DOCUMENTS,
        fixture.stream.len(),
        bad_slots.len(),
        bad_slots,
        fixture.first_bad
    );

    // ---- Gate 1: both entries reproduce the independent manifest ----------
    let mut owned_buf = fixture.stream.clone();
    let owned = read_owned(&mut owned_buf);
    let mut borrowed_buf = fixture.stream.clone();
    let borrowed = read_borrowed(&mut borrowed_buf);

    if owned.len() != DOCUMENTS || borrowed.len() != DOCUMENTS {
        return Err(fail(format!(
            "expected {DOCUMENTS} outcomes per entry, got owned={} borrowed={}",
            owned.len(),
            borrowed.len()
        )));
    }

    let mut ok_count = 0usize;
    let mut err_count = 0usize;
    for i in 0..DOCUMENTS {
        let o = &owned[i];
        let b = &borrowed[i];
        if o.ordinal != i || b.ordinal != i {
            return Err(fail(format!("ordinal order broken at index {i}")));
        }
        match (&o.result, &b.result, fixture.expected_bad_positions[i]) {
            (Ok(v), Ok(bv), None) => {
                ok_count += 1;
                if v["id"].as_u64() != Some(i as u64) {
                    return Err(fail(format!("owned value identity mismatch at {i}")));
                }
                if bv["id"].as_u64() != Some(i as u64) {
                    return Err(fail(format!("borrowed value identity mismatch at {i}")));
                }
                if o.start != fixture.line_starts[i] || b.start != fixture.line_starts[i] {
                    return Err(fail(format!("frame start mismatch at {i}")));
                }
            }
            (Err(oe), Err(be), Some(expected_pos)) => {
                err_count += 1;
                if oe.position != expected_pos || be.position != expected_pos {
                    return Err(fail(format!(
                        "first-error position mismatch at ordinal {i}: \
                         owned={} borrowed={} manifest={expected_pos}",
                        oe.position, be.position
                    )));
                }
                let absolute = fixture.line_starts[i] + expected_pos;
                if oe.absolute_position != absolute || be.absolute_position != absolute {
                    return Err(fail(format!("absolute position mismatch at ordinal {i}")));
                }
                if oe.kind != be.kind {
                    return Err(fail(format!("error kind divergence at ordinal {i}")));
                }
            }
            _ => {
                return Err(fail(format!(
                    "entry/manifest classification disagreement at ordinal {i}"
                )));
            }
        }
    }

    let first = owned
        .iter()
        .find(|o| o.is_err())
        .ok_or_else(|| fail("no first error found"))?
        .error()
        .unwrap();
    let expected_first_pos = fixture.expected_bad_positions[fixture.first_bad].unwrap();
    if first.ordinal != fixture.first_bad || first.position != expected_first_pos {
        return Err(fail(format!(
            "first-error location wrong: ordinal={} pos={} (expected ordinal={} pos={expected_first_pos})",
            first.ordinal, first.position, fixture.first_bad
        )));
    }
    println!(
        "GATE 1 functional correctness & compatibility: PASS  ({ok_count} valid, {err_count} isolated bad; \
         first error at ordinal {} doc-offset {} / stream-offset {}; owned+borrowed agree)",
        fixture.first_bad, first.position, first.absolute_position
    );

    // ---- Gate 2: cancellation / checkpoint resume, no dup or skip --------
    // Single cancellation right after the first corrupted document.
    let cut = fixture.first_bad + 1; // confirm documents 0..=first_bad
    let mut buf = fixture.stream.clone();
    let mut reader = LogStream::open(&mut buf);
    let mut confirmed = Vec::with_capacity(cut);
    for _ in 0..cut {
        confirmed.push(
            reader
                .next_doc()
                .ok_or_else(|| fail("unexpected EOF during confirm"))?
                .ordinal,
        );
    }
    let cp: Checkpoint = reader.checkpoint();
    drop(reader);
    if cp.ordinal != cut || cp.offset != fixture.line_starts[cut] {
        return Err(fail(format!("bad checkpoint after cancel: {cp:?}")));
    }
    let mut resumed = LogStream::from_checkpoint(&mut buf, cp);
    let mut rest = Vec::new();
    while let Some(o) = resumed.next_doc() {
        rest.push(o.ordinal);
    }
    let mut single = confirmed;
    single.extend(rest);
    if single != (0..DOCUMENTS).collect::<Vec<_>>() {
        return Err(fail("single cancel/resume produced a skip or replay"));
    }

    // Repeated batch checkpoints with fresh readers over one buffer.
    let mut buf = fixture.stream.clone();
    let mut delivered = Vec::new();
    let mut cp = Checkpoint::new(0, 0);
    let batch = 37usize;
    loop {
        let mut reader = LogStream::from_checkpoint(&mut buf, cp);
        let mut n = 0;
        while n < batch {
            let Some(o) = reader.next_doc() else { break };
            delivered.push(o.ordinal);
            n += 1;
        }
        cp = reader.checkpoint();
        if cp.ordinal >= DOCUMENTS {
            break;
        }
    }
    let unique: std::collections::HashSet<usize> = delivered.iter().copied().collect();
    if delivered.len() != DOCUMENTS || unique.len() != DOCUMENTS {
        return Err(fail(format!(
            "batch resume lifecycle broken: delivered={} unique={}",
            delivered.len(),
            unique.len()
        )));
    }
    let mut ordered = delivered.clone();
    ordered.sort_unstable();
    if ordered != (0..DOCUMENTS).collect::<Vec<_>>() {
        return Err(fail("batch resume order/coverage mismatch"));
    }
    println!(
        "GATE 2 state lifecycle: PASS  (cancel at ordinal boundary {cut}; \
         checkpoint resume and 37-doc batch chain delivered {DOCUMENTS} documents exactly once)"
    );

    println!("ALL ACCEPTANCE GATES PASSED");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("LOGSTREAM GATE FAILED: {message}");
            ExitCode::FAILURE
        }
    }
}
