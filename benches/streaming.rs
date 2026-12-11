//! Criterion benchmark for the strict chunk-safe streaming validator
//! (`simd_json::streaming`).
//!
//! Mirrors the acceptance measurement in `examples/streaming_gate.rs`:
//! a fixed 64 KiB escape-dense document is fed in 128-byte chunks, plus a
//! larger stream of documents that each contain a surrogate pair and a BMP
//! escape, so the chunk-boundary escape/UTF-8 state machine is exercised.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use simd_json::streaming::StreamingValidator;

/// Fixed chunk size from the acceptance gate.
const CHUNK: usize = 128;

/// The exact 64 KiB high-density escaped document used by the gate:
/// `["` + 10922 * `A` + `"]` == 65536 bytes.
fn dense_64k() -> Vec<u8> {
    const UNITS: usize = 10_922;
    let mut out = Vec::with_capacity(65_536);
    out.extend_from_slice(b"[\"");
    for _ in 0..UNITS {
        out.extend_from_slice(b"\\u0041");
    }
    out.extend_from_slice(b"\"]");
    assert_eq!(out.len(), 65_536);
    out
}

/// A stream of `count` compact documents, each mixing a valid surrogate pair
/// and a BMP unicode escape, newline-separated.
fn dense_document_stream(count: usize) -> Vec<u8> {
    let document = br#"["\uD83D\uDE00\u00e9"]"#; // U+1F600 surrogate pair + e-acute
    let mut out = Vec::with_capacity(count * (document.len() + 1));
    for _ in 0..count {
        out.extend_from_slice(document);
        out.push(b'\n');
    }
    out
}

/// Feeds `input` in fixed [`CHUNK`]-sized pieces and asserts the expected
/// number of documents validated.
fn feed_chunked(input: &[u8], expected_documents: usize) {
    let mut validator = StreamingValidator::new();
    for chunk in input.chunks(CHUNK) {
        validator.push(chunk).unwrap();
    }
    validator.finish().unwrap();
    assert_eq!(validator.documents().len(), expected_documents);
}

fn streaming_bench(c: &mut Criterion) {
    let gate_input = dense_64k();
    let mut gate_group = c.benchmark_group("streaming_gate");
    gate_group.throughput(Throughput::Bytes(gate_input.len() as u64));
    gate_group.bench_function("dense_64k_escape_128b_chunks", |b| {
        b.iter(|| feed_chunked(&gate_input, 1));
    });
    gate_group.finish();

    let stream = dense_document_stream(20_000);
    let mut stream_group = c.benchmark_group("streaming_docs");
    stream_group.throughput(Throughput::Bytes(stream.len() as u64));
    stream_group.bench_function("20k_surrogate_docs_128b_chunks", |b| {
        b.iter(|| feed_chunked(&stream, 20_000));
    });
    stream_group.finish();
}

criterion_group!(benches, streaming_bench);
criterion_main!(benches);
