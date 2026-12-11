//! Criterion benchmark for the bounded, chunked audit reader.
//!
//! Mirrors the acceptance measurement in `examples/audit_gate.rs`: a high
//! density NDJSON stream is fed through `AuditReader` in fixed-size chunks,
//! exercising string/escape/UTF-8 boundary handling and the reusable buffers.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use simd_json::audit::AuditReader;

const RECORDS: usize = 400_000;
const CHUNK: usize = 4096;

fn build_stream() -> Vec<u8> {
    let mut out = Vec::with_capacity(RECORDS * 64);
    for i in 0..RECORDS {
        let line = format!(
            "{{\"id\":{i},\"ev\":\"login\\nok\",\"u\":\"用户{i}\",\"v\":{{\"f\":{i}.5,\"b\":true,\"n\":null}}}}\n"
        );
        out.extend_from_slice(line.as_bytes());
    }
    out
}

fn audit_bench(c: &mut Criterion) {
    let stream = build_stream();
    let mut group = c.benchmark_group("audit_chunked");
    group.throughput(Throughput::Bytes(stream.len() as u64));
    group.bench_function("audit_400k_records_4k_chunks", |b| {
        b.iter(|| {
            let mut reader = AuditReader::new();
            let mut count = 0_u64;
            for chunk in stream.chunks(CHUNK) {
                reader.push(chunk).unwrap();
                while let Some(record) = reader.try_next().unwrap() {
                    count += 1;
                    reader.reclaim(record);
                }
            }
            reader.finish().unwrap();
            assert_eq!(count, RECORDS as u64);
        });
    });
    group.finish();
}

criterion_group!(benches, audit_bench);
criterion_main!(benches);
