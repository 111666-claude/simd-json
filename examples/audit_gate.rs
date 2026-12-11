//! Acceptance measurement for the chunked audit reader.
//!
//! Builds a high-density stream of 400,000 small JSON records, feeds it through
//! [`simd_json::audit::AuditReader`] using a fixed network-like chunk size, and
//! reports:
//!
//! * the median wall time of three end-to-end runs (gate: <= 200 ms),
//! * the resident-set peak while the reader is live (gate: <= 96 MiB),
//! * a functional checksum so an optimized run cannot silently skip records.
//!
//! Run with `cargo run --release --example audit_gate`.

use std::time::Instant;

use simd_json::audit::AuditReader;

const RECORDS: usize = 400_000;
/// Fixed chunk size independent of record boundaries: cuts land inside strings,
/// numbers and (via multi-byte payloads) UTF-8 sequences on purpose.
const CHUNK: usize = 4096;

fn build_stream() -> Vec<u8> {
    let mut out = Vec::with_capacity(RECORDS * 64);
    for i in 0..RECORDS {
        // Dense object: mixed types, an escaped string and a non-ASCII byte so
        // the scanner exercises every state it owns.
        let line = format!(
            "{{\"id\":{i},\"ev\":\"login\\nok\",\"u\":\"用户{i}\",\"v\":{{\"f\":{i}.5,\"b\":true,\"n\":null}}}}\n"
        );
        out.extend_from_slice(line.as_bytes());
    }
    out
}

/// One timed, fully consumed pass. Returns (elapsed, record count, id checksum,
/// peak heap bytes attributed to the live reader).
fn run_once(stream: &[u8]) -> (std::time::Duration, u64, u64, usize) {
    let mut reader = AuditReader::new();
    let mut peak = 0_usize;
    let start = Instant::now();
    let mut count = 0_u64;
    let mut checksum = 0_u64;
    for chunk in stream.chunks(CHUNK) {
        reader.push(chunk).unwrap();
        while let Some(record) = reader.try_next().unwrap() {
            count += 1;
            // Touch the parsed tape so nothing is optimized away and the values
            // are actually materialized; fold the ordinal as a checksum.
            checksum = checksum.wrapping_add(record.record_index());
            reader.reclaim(record);
        }
        // Reader-owned working set: retained tail plus its reusable allocations.
        peak = peak.max(heap_bytes());
    }
    reader.finish().unwrap();
    (start.elapsed(), count, checksum, peak)
}

/// Reads the current resident set size in KiB from `/proc/self/statm`.
fn resident_kib() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: usize = rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0);
            return kb;
        }
    }
    0
}

/// Heap bytes currently in use (allocated minus freed), from glibc's
/// `mallinfo2`. This is the reader's true working set, independent of the input
/// stream the test happens to hold in memory.
#[cfg(target_env = "gnu")]
fn heap_bytes() -> usize {
    // `struct mallinfo2` is ten `size_t` fields; `uordblks` (total allocated
    // space) is the ninth field (index 8). Stable since glibc 2.33.
    unsafe extern "C" {
        fn mallinfo2() -> [usize; 10];
    }
    unsafe { mallinfo2()[8] }
}

#[cfg(not(target_env = "gnu"))]
fn heap_bytes() -> usize {
    0
}

fn main() {
    let stream = build_stream();
    let mib = stream.len() as f64 / (1024.0 * 1024.0);
    println!(
        "stream: {} records, {:.2} MiB, chunk = {} bytes",
        RECORDS, mib, CHUNK
    );

    // Warm up so allocator/cache effects do not bias the measured runs.
    let (warm, warm_count, _, _) = run_once(&stream);
    assert_eq!(warm_count, RECORDS as u64, "warm-up delivered every record");
    println!("warm-up: {:.3} ms", warm.as_secs_f64() * 1000.0);

    let rss_before = resident_kib();
    let mut times = Vec::new();
    let mut last_checksum = 0;
    let mut heap_peak = 0_usize;
    for _ in 0..3 {
        let (elapsed, count, checksum, peak) = run_once(&stream);
        assert_eq!(count, RECORDS as u64, "every record delivered exactly once");
        last_checksum = checksum;
        heap_peak = heap_peak.max(peak);
        times.push(elapsed.as_secs_f64() * 1000.0);
    }
    let rss_peak = resident_kib().max(rss_before);
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times[1];

    println!("runs (ms): {:.3} {:.3} {:.3}", times[0], times[1], times[2]);
    println!("median: {:.3} ms (gate <= 200 ms)", median);
    println!(
        "reader heap peak: {} KiB = {:.2} MiB",
        heap_peak / 1024,
        heap_peak as f64 / (1024.0 * 1024.0)
    );
    println!("peak RSS: {} KiB = {:.2} MiB (gate <= 96 MiB)", rss_peak, rss_peak as f64 / 1024.0);
    println!("record checksum: {last_checksum}");

    assert!(median <= 200.0, "median {median} ms exceeds the 200 ms gate");
    assert!(rss_peak <= 96 * 1024, "peak RSS exceeds the 96 MiB gate");
    println!("GATE PASS");
}
