//! Runnable acceptance gate for the duplicate-key audit.
//!
//! Encodes the two mandatory gates from the task specification with the fixed
//! fixture that combines duplicate keys, an illegal truncated tail and ordinary
//! unique keys, plus the adjacent regression samples (unique object, empty
//! object, truncated object).
//!
//! Run with:
//!
//! ```sh
//! cargo run --example duplicate_audit_gate
//! ```
//!
//! The process exits non-zero (via a panic from an assertion) if either gate
//! fails.

use simd_json::audit::{DuplicateKeyAuditor, audit_duplicate_keys};
use simd_json::prelude::*;
use simd_json::to_owned_value;

/// Fixed valid object: repeated `dup` and `flags`, ordinary unique keys.
const FIXTURE: &[u8] =
    br#"{"id":42,"name":"audit","dup":"first","ok":true,"dup":"second","score":42.5,"tags":["a","b"],"flags":1,"flags":2,"note":null}"#;

/// Fixed failure object: duplicates + unique keys + illegal truncated tail.
const TRUNCATED_FIXTURE: &[u8] =
    br#"{"id":42,"name":"audit","dup":"first","ok":true,"dup":"second","tail":{"x":1,"broken":"#;

fn gate_functional_correctness() {
    println!("Gate 1: functional correctness and compatibility");

    // Adjacent regression samples first.
    let empty = audit_duplicate_keys(b"{}").expect("empty object audits");
    assert!(
        empty.is_clean() && empty.pair_count == 0,
        "empty object must be clean"
    );
    println!("  empty object: clean report");

    let unique =
        audit_duplicate_keys(br#"{"id":1,"name":"only","ok":true}"#).expect("unique object");
    assert!(unique.is_clean(), "unique object must be clean");
    let mut unique_bytes = br#"{"id":1,"name":"only","ok":true}"#.to_vec();
    let unique_value = to_owned_value(&mut unique_bytes).expect("unique parses");
    assert_eq!(
        unique.document, unique_value,
        "audit document matches parse"
    );
    assert_eq!(
        unique.document.get("name").and_then(|v| v.as_str()),
        Some("only")
    );
    println!("  unique object: values preserved");

    // The fixed duplicate object: every position, every value, final = last.
    let report = audit_duplicate_keys(FIXTURE).expect("fixed fixture parses");
    assert_eq!(
        report.signature(),
        vec![
            ("dup".to_string(), vec![24, 48]),
            ("flags".to_string(), vec![93, 103])
        ],
        "conflict order and positions"
    );
    let dup = report.conflict("dup").expect("dup group");
    assert_eq!(dup.positions(), vec![24, 48]);
    assert_eq!(dup.occurrences[0].value.as_str(), Some("first"));
    assert_eq!(dup.occurrences[1].value.as_str(), Some("second"));
    assert_eq!(dup.final_value.as_str(), Some("second"));

    let flags = report.conflict("flags").expect("flags group");
    assert_eq!(flags.positions(), vec![93, 103]);
    assert_eq!(flags.final_value.as_u64(), Some(2));

    // The audit's adopted values must match the regular parse result under the
    // object's existing last-wins override rule (small object, vec backend).
    let mut parsed = FIXTURE.to_vec();
    let value = to_owned_value(&mut parsed).expect("fixture parses");
    assert_eq!(value.as_object().unwrap().len(), 8, "unique key count");
    assert_eq!(value.get("dup").and_then(|v| v.as_str()), Some("second"));
    assert_eq!(value.get("flags").and_then(|v| v.as_u64()), Some(2));
    assert_eq!(report.document, value);
    println!("{report}");
    println!("  Gate 1 PASS: all positions/values reported; final values match parsing");
}

fn gate_state_lifecycle() {
    println!("Gate 2: state lifecycle (no partial publication, stable retry)");

    // The combined fixture with the illegal truncated tail must fail.
    let first = audit_duplicate_keys(TRUNCATED_FIXTURE).unwrap_err();
    println!(
        "  truncated fixture rejected at byte {} ({:?})",
        first.index(),
        first.error()
    );

    // A fresh auditor never publishes the half-collected list.
    let mut auditor = DuplicateKeyAuditor::new();
    let error = auditor.audit(TRUNCATED_FIXTURE).unwrap_err();
    assert_eq!(error.index(), first.index());
    assert_eq!(error.error(), first.error());
    assert!(auditor.report().is_none(), "no report after failure");
    assert!(auditor.take_report().is_none());

    // Retries are deterministic and still publish nothing.
    for _ in 0..3 {
        let retry = auditor.audit(TRUNCATED_FIXTURE).unwrap_err();
        assert_eq!(retry.index(), first.index(), "retry position stable");
        assert_eq!(retry.error(), first.error(), "retry error stable");
        assert!(auditor.report().is_none());
    }
    println!(
        "  failed retries: same error at byte {}, no published report",
        first.index()
    );

    // A warm cache keeps the last good report when a later audit fails, and a
    // successful retry reproduces the identical order.
    let mut warm = DuplicateKeyAuditor::new();
    let good = warm.audit(FIXTURE).expect("good fixture").clone();
    let failure = warm.audit(TRUNCATED_FIXTURE).unwrap_err();
    assert_eq!(failure.index(), first.index());
    let cached = warm.report().expect("last good report retained");
    assert_eq!(cached.signature(), good.signature());
    assert_eq!(warm.audit(FIXTURE).expect("retry good").clone(), good);
    println!("  warm cache: good report retained across failure; good retry identical");

    // Pure truncation samples behave the same way.
    for sample in [
        br#"{"a":1,"b":"# as &[u8],
        br#"{"a":"abc"#,
        br#"{"a":{"b":1"#,
    ] {
        assert!(audit_duplicate_keys(sample).is_err());
        let mut cache = DuplicateKeyAuditor::new();
        assert!(cache.audit(sample).is_err());
        assert!(cache.report().is_none());
    }
    println!("  adjacent truncated samples: rejected without reports");
    println!("  Gate 2 PASS: no half conflict list published; retry order stable");
}

fn main() {
    gate_functional_correctness();
    gate_state_lifecycle();
    println!("GATE PASS");
}
