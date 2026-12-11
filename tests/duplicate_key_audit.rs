//! Acceptance tests for the duplicate-key audit
//! (`simd_json::audit` / `simd_json::duplicate_key_audit`).
//!
//! The two mandatory gates from the task specification are covered here:
//!
//! 1. Functional correctness and compatibility: ordinary objects keep their
//!    values; a repeated key is reported at every occurrence position with
//!    every value in appearance order, and the adopted final value matches the
//!    object's existing last-wins override rule and the regular parse result.
//! 2. State lifecycle: a truncated or otherwise failing parse publishes no
//!    half-collected conflict report; the reusable auditor keeps the last good
//!    report, and retries reproduce the same error/order.
//!
//! Adjacent regression samples: a unique-key object, an empty object and a
//! truncated object.

use simd_json::audit::{DuplicateKeyAuditor, audit_duplicate_keys};
use simd_json::prelude::*;
use simd_json::{ErrorType, OwnedValue, to_borrowed_value, to_owned_value};

/// The fixed valid object: two repeated keys (`dup` twice, `flags` twice),
/// ordinary unique keys and mixed value types. Byte offsets below are exact
/// (verified against the literal).
const FIXTURE: &[u8] =
    br#"{"id":42,"name":"audit","dup":"first","ok":true,"dup":"second","score":42.5,"tags":["a","b"],"flags":1,"flags":2,"note":null}"#;

/// The fixed failure object: the same duplicate and unique keys followed by an
/// illegal truncated tail (an unterminated nested object / key). Parsing it
/// must fail and no partial conflict list may be published.
const TRUNCATED_FIXTURE: &[u8] =
    br#"{"id":42,"name":"audit","dup":"first","ok":true,"dup":"second","tail":{"x":1,"broken":"#;

/// Parses a JSON byte literal into an owned value with the regular engine.
fn value_of(bytes: &[u8]) -> OwnedValue {
    to_owned_value(&mut bytes.to_vec()).expect("test literal must be valid JSON")
}

/// The deterministic `(key, positions)` signature of [`FIXTURE`].
fn fixture_signature() -> Vec<(String, Vec<usize>)> {
    vec![
        ("dup".to_string(), vec![24, 48]),
        ("flags".to_string(), vec![93, 103]),
    ]
}

#[test]
fn fixed_object_reports_all_positions_order_and_each_value() {
    let report = audit_duplicate_keys(FIXTURE).expect("fixed fixture is valid JSON");

    // Top-level counts.
    assert_eq!(report.pair_count, 10, "ten root key/value pairs");
    assert_eq!(report.conflict_key_count, 2);
    assert_eq!(report.duplicate_occurrence_count, 4);
    assert!(report.input_len == FIXTURE.len());
    assert_eq!(report.signature(), fixture_signature());

    // Group order is first-appearance order: `dup` (pair 2) before `flags`
    // (pair 7), even though `flags`'s repeats sit near the end.
    let keys: Vec<&str> = report.conflicts.iter().map(|c| c.key.as_str()).collect();
    assert_eq!(keys, vec!["dup", "flags"]);

    let dup = report.conflict("dup").expect("dup conflict group");
    assert_eq!(dup.count, 2);
    assert_eq!(dup.positions(), vec![24, 48]);
    assert_eq!(dup.final_key_offset, 48);
    assert_eq!(dup.final_value_offset, 54); // `"second"` value opening quote

    // First occurrence: pair index 2, per-key ordinal 0, value "first".
    let first = &dup.occurrences[0];
    assert_eq!(first.key, "dup");
    assert_eq!(first.pair_index, 2);
    assert_eq!(first.occurrence_index, 0);
    assert_eq!(first.key_offset, 24);
    assert_eq!(&FIXTURE[first.key_offset..first.key_end], b"\"dup\"");
    assert_eq!(first.value.as_str(), Some("first"));
    assert_eq!(first.value_span(), (30, 37)); // `"first"` token

    // Second occurrence: pair index 4 (the `ok` pair sits between), ordinal 1,
    // value "second" - the value the map adopts.
    let second = &dup.occurrences[1];
    assert_eq!(second.pair_index, 4);
    assert_eq!(second.occurrence_index, 1);
    assert_eq!(second.key_offset, 48);
    assert_eq!(&FIXTURE[second.key_offset..second.key_end], b"\"dup\"");
    assert_eq!(second.value.as_str(), Some("second"));
    assert_eq!(second.value_span(), (54, 62)); // `"second"` token

    // The conflict's final value is the last occurrence's value and the exact
    // value the canonical parsed document map carries.
    assert_eq!(dup.final_value, second.value);
    let document_dup = report.document.get("dup").expect("document has dup");
    assert_eq!(document_dup, &dup.final_value);
    assert_eq!(dup.final_value.as_str(), Some("second"));

    let flags = report.conflict("flags").expect("flags conflict group");
    assert_eq!(flags.positions(), vec![93, 103]);
    assert_eq!(flags.occurrences[0].pair_index, 7);
    assert_eq!(flags.occurrences[1].pair_index, 8);
    assert_eq!(flags.occurrences[0].value.as_u64(), Some(1));
    assert_eq!(flags.occurrences[1].value.as_u64(), Some(2));
    assert_eq!(flags.final_value.as_u64(), Some(2));
    assert_eq!(
        report.document.get("flags").and_then(|v| v.as_u64()),
        Some(2)
    );

    // Every located value span re-parses to exactly the reported value and
    // every key span is the quoted key token.
    for conflict in &report.conflicts {
        for occurrence in &conflict.occurrences {
            assert_eq!(
                value_of(&FIXTURE[occurrence.value_offset..occurrence.value_end]),
                occurrence.value,
                "value span at {} for key {}",
                occurrence.value_offset,
                conflict.key
            );
            assert!(occurrence.key_end <= occurrence.value_offset);
        }
    }

    // The flattened occurrence list is in global source order.
    let flat_positions: Vec<usize> = report
        .duplicate_occurrences
        .iter()
        .map(|o| o.key_offset)
        .collect();
    assert_eq!(flat_positions, vec![24, 48, 93, 103]);
}

#[test]
fn audit_final_values_agree_with_both_dom_parse_entry_points() {
    // Small object (<= 32 pairs) exercises the vector-backed map path that
    // previously retained duplicate entries and returned the first value.
    let small = br#"{"a":1,"a":2,"b":"x","b":"y"}"#;
    let report = audit_duplicate_keys(small).unwrap();
    let a = report.conflict("a").unwrap();
    assert_eq!(a.positions(), vec![1, 7]);
    assert_eq!(a.final_value.as_u64(), Some(2));
    assert_eq!(
        a.occurrences
            .iter()
            .map(|o| o.value.as_u64())
            .collect::<Vec<_>>(),
        vec![Some(1), Some(2)]
    );
    let b = report.conflict("b").unwrap();
    assert_eq!(b.positions(), vec![13, 21]);
    assert_eq!(b.final_value.as_str(), Some("y"));

    // Owned DOM: last write wins, unique key count.
    let mut owned_bytes = small.to_vec();
    let owned = to_owned_value(&mut owned_bytes).unwrap();
    assert_eq!(owned.as_object().unwrap().len(), 2);
    assert_eq!(owned.get("a").and_then(|v| v.as_u64()), Some(2));
    assert_eq!(owned.get("b").and_then(|v| v.as_str()), Some("y"));
    assert_eq!(owned.get("a").cloned().unwrap(), a.final_value);
    assert_eq!(owned.get("b").cloned().unwrap(), b.final_value);

    // Borrowed DOM follows the same rule.
    let mut borrowed_bytes = small.to_vec();
    let borrowed = to_borrowed_value(&mut borrowed_bytes).unwrap();
    assert_eq!(borrowed.as_object().unwrap().len(), 2);
    assert_eq!(borrowed.get("a").and_then(|v| v.as_u64()), Some(2));
    assert_eq!(borrowed.get("b").and_then(|v| v.as_str()), Some("y"));
}

#[test]
fn unique_key_object_is_clean_and_values_unchanged() {
    const UNIQUE: &[u8] =
        br#"{"id":1,"name":"only","flag":true,"none":null,"ratio":1.5,"arr":[1,2,3],"obj":{"k":"v"}}"#;
    let report = audit_duplicate_keys(UNIQUE).expect("valid");
    assert!(report.is_clean());
    assert!(report.conflicts.is_empty());
    assert!(report.duplicate_occurrences.is_empty());
    assert_eq!(report.pair_count, 7);
    assert_eq!(report.signature(), Vec::<(String, Vec<usize>)>::new());

    let parsed = value_of(UNIQUE);
    // The audit's canonical document is the ordinary parse result.
    assert_eq!(report.document, parsed);
    assert_eq!(report.document.get("id").and_then(|v| v.as_u64()), Some(1));
    assert_eq!(
        report.document.get("name").and_then(|v| v.as_str()),
        Some("only")
    );
    assert_eq!(
        report.document.get("flag").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert!(report.document.get("none").unwrap().is_null());
    assert_eq!(
        report.document.get("ratio").and_then(|v| v.as_f64()),
        Some(1.5)
    );
    assert_eq!(
        report
            .document
            .get("arr")
            .and_then(|v| v.as_array())
            .map(|a| a.len()),
        Some(3)
    );
    assert_eq!(
        report
            .document
            .get("obj")
            .and_then(|v| v.get("k"))
            .and_then(|v| v.as_str()),
        Some("v")
    );
}

#[test]
fn empty_object_is_a_clean_regression_sample() {
    for input in [
        b"{}".as_slice(),
        b"{ }".as_slice(),
        b"\n\t{\r\n}\n".as_slice(),
    ] {
        let report = audit_duplicate_keys(input).expect("empty object valid");
        assert!(report.is_clean(), "input {input:?}");
        assert_eq!(report.pair_count, 0);
        assert_eq!(report.document.as_object().unwrap().len(), 0);
        assert!(report.conflicts.is_empty());

        let mut auditor = DuplicateKeyAuditor::new();
        let cached = auditor.audit(input).expect("auditor accepts empty object");
        assert!(cached.is_clean());
        assert!(auditor.report().is_some());
    }
}

#[test]
fn non_object_roots_are_reported_cleanly() {
    let inputs: &[&[u8]] = &[
        br#"[1, 2, {"a":1}]"#,
        b"42",
        b"true",
        b"null",
        br#""string""#,
    ];
    for input in inputs {
        let report = audit_duplicate_keys(input).expect("valid root value");
        assert!(report.is_clean(), "input {input:?}");
        assert_eq!(report.pair_count, 0);
    }
}

#[test]
fn truncated_combined_fixture_publishes_nothing_and_retries_stable() {
    // Fresh stateless entry point fails on the truncated fixed object.
    let first_error = audit_duplicate_keys(TRUNCATED_FIXTURE).unwrap_err();
    assert!(matches!(
        first_error.error(),
        ErrorType::Syntax | ErrorType::Eof | ErrorType::UnterminatedString
    ));
    assert!(first_error.index() <= TRUNCATED_FIXTURE.len());

    // Fresh auditor: the failed audit must not publish the collected half list.
    let mut auditor = DuplicateKeyAuditor::new();
    let audit_error = auditor.audit(TRUNCATED_FIXTURE).unwrap_err();
    assert_eq!(audit_error.index(), first_error.index());
    assert_eq!(audit_error.error(), first_error.error());
    assert_eq!(
        auditor.report(),
        None,
        "no report may be published after failure"
    );
    assert_eq!(auditor.take_report(), None);
    assert!(!auditor.has_report());

    // Repeated retries fail at the same position with the same error and never
    // expose a partial report.
    for _ in 0..4 {
        let error = auditor.audit(TRUNCATED_FIXTURE).unwrap_err();
        assert_eq!(error.index(), first_error.index(), "retry position stable");
        assert_eq!(error.error(), first_error.error(), "retry error stable");
        assert_eq!(auditor.report(), None);
    }

    // The stateless function is equally deterministic across retries.
    for _ in 0..3 {
        let error = audit_duplicate_keys(TRUNCATED_FIXTURE).unwrap_err();
        assert_eq!(error.index(), first_error.index());
        assert_eq!(error.error(), first_error.error());
    }
}

#[test]
fn failed_audit_keeps_last_good_report_and_retry_order_is_identical() {
    let mut auditor = DuplicateKeyAuditor::new();

    // First a successful audit publishes the complete report.
    let good_first = auditor.audit(FIXTURE).expect("good fixture").clone();
    assert_eq!(good_first.signature(), fixture_signature());
    let cached_before_failure = auditor.report().expect("published").clone();

    // The truncated fixture fails; the warm cache must keep the good report
    // instead of the half-collected conflict list.
    let failure = auditor.audit(TRUNCATED_FIXTURE).unwrap_err();
    let cached_after_failure = auditor.report().expect("previous good report retained");
    assert_eq!(cached_after_failure, &cached_before_failure);
    assert_eq!(cached_after_failure.signature(), fixture_signature());
    assert_eq!(cached_after_failure.conflicts[0].positions(), vec![24, 48]);

    // Retrying the bad input any number of times changes nothing.
    for _ in 0..3 {
        let error = auditor.audit(TRUNCATED_FIXTURE).unwrap_err();
        assert_eq!(error.index(), failure.index());
        assert_eq!(auditor.report().unwrap(), &good_first);
    }

    // A successful retry of the good document reproduces the exact same order
    // and values.
    let good_second = auditor.audit(FIXTURE).expect("good retry").clone();
    assert_eq!(good_first, good_second);
    assert_eq!(good_second.signature(), fixture_signature());

    // take_report/clear lifecycle.
    let taken = auditor.take_report().expect("report available");
    assert_eq!(taken, good_second);
    assert_eq!(auditor.report(), None);
    auditor.clear();
    assert_eq!(auditor.take_report(), None);
}

#[test]
fn adjacent_truncated_samples_all_fail_without_reports() {
    let truncated_samples: &[&[u8]] = &[
        br#"{"a":1,"b":"#,
        br#"{"a":"abc"#,
        br#"{"a":1,"b":[1,2"#,
        br#"{"a":{"b":1"#,
        b"{\"a\": 1, \"b\": ",
    ];
    for sample in truncated_samples {
        assert!(
            audit_duplicate_keys(sample).is_err(),
            "truncated sample must fail: {sample:?}"
        );
        let mut auditor = DuplicateKeyAuditor::new();
        assert!(auditor.audit(sample).is_err());
        assert_eq!(auditor.report(), None, "sample {sample:?}");
        // A later valid audit still works on the same reusable auditor.
        let report = auditor.audit(b"{}").unwrap();
        assert!(report.is_clean());
    }
}

#[test]
fn escaped_keys_and_absolute_offsets_with_leading_whitespace() {
    // The key contains a JSON escape (`\n` = backslash + n in the source),
    // which decodes to a real newline in the reported key.
    const ESCAPED: &[u8] = br#"{"a\nb":1,"a\nb":2,"z":3}"#;
    let report = audit_duplicate_keys(ESCAPED).unwrap();
    let conflict = report.conflict("a\nb").expect("escaped key group");
    assert_eq!(conflict.positions(), vec![1, 10]);
    assert_eq!(conflict.occurrences[0].key, "a\nb");
    assert_eq!(conflict.final_value.as_u64(), Some(2));

    // Leading whitespace shifts every absolute offset but does not change order.
    let mut spaced: Vec<u8> = vec![b'\n', b' ', b' '];
    spaced.extend_from_slice(br#"{"id":42,"dup":"first","dup":"second"}"#);
    let spaced_report = audit_duplicate_keys(&spaced).unwrap();
    let spaced_dup = spaced_report.conflict("dup").unwrap();
    assert_eq!(spaced_dup.positions(), vec![12, 26]);
    for occurrence in &spaced_dup.occurrences {
        assert_eq!(
            &spaced[occurrence.key_offset..occurrence.key_end],
            b"\"dup\""
        );
    }

    // The API borrows the input immutably; a mutable byte buffer following the
    // crate's usual `&mut [u8]` convention coerces to `&[u8]` at the call.
    let mutable = FIXTURE.to_vec();
    let via_mut = audit_duplicate_keys(&mutable).unwrap();
    assert_eq!(via_mut.signature(), fixture_signature());
}

#[test]
fn large_object_over_32_pairs_still_reports_and_last_wins() {
    // 41 pairs total (> 32): the decoder uses the hash-backed map path while
    // the audit scanner is backend-independent.
    let mut large = String::from("{\"k\":0");
    for i in 0..39u64 {
        large.push_str(&format!(",\"u{i}\":{i}"));
    }
    large.push_str(",\"k\":99}");
    let bytes = large.into_bytes();

    let report = audit_duplicate_keys(&bytes).expect("large fixture valid");
    assert_eq!(report.pair_count, 41);
    let k = report.conflict("k").expect("k repeated");
    assert_eq!(k.count, 2);
    assert_eq!(k.positions()[0], 1);
    assert_eq!(*k.positions().last().unwrap(), bytes.len() - 7);
    assert_eq!(k.occurrences[0].value.as_u64(), Some(0));
    assert_eq!(k.occurrences[1].value.as_u64(), Some(99));
    assert_eq!(k.final_value.as_u64(), Some(99));

    let mut parsed = bytes.clone();
    let value = to_owned_value(&mut parsed).unwrap();
    assert_eq!(value.as_object().unwrap().len(), 40); // k + 39 unique u*
    assert_eq!(value.get("k").and_then(|v| v.as_u64()), Some(99));
    assert_eq!(report.document, value);
}

#[test]
fn multiple_entry_paths_and_aliases_agree() {
    let via_main = audit_duplicate_keys(FIXTURE).unwrap();
    let via_audit_fn = simd_json::audit::audit(FIXTURE).unwrap();
    let via_alias_module = simd_json::duplicate_key_audit::audit_duplicate_keys(FIXTURE).unwrap();
    let via_conflicts = simd_json::audit::audit_conflicts(FIXTURE).unwrap();
    let via_alias_fn = simd_json::audit::duplicate_key_audit(FIXTURE).unwrap();

    assert_eq!(via_main, via_audit_fn);
    assert_eq!(via_main, via_alias_module);
    assert_eq!(via_main, via_conflicts);
    assert_eq!(via_main, via_alias_fn);

    // The auditor cache alias types are the same lifecycle object.
    let mut cache: simd_json::audit::AuditCache = DuplicateKeyAuditor::new();
    assert!(cache.audit(FIXTURE).is_ok());
    assert!(cache.report().is_some());
}

#[test]
fn report_display_contains_positions_and_final_value() {
    let report = audit_duplicate_keys(FIXTURE).unwrap();
    let text = report.to_string();
    assert!(text.contains("dup"));
    assert!(text.contains("24"));
    assert!(text.contains("48"));
    assert!(text.contains("second"));

    let clean = audit_duplicate_keys(b"{}").unwrap();
    assert!(clean.to_string().contains("no duplicate keys"));
}
