//! Property-based differential checks for the duplicate-key audit.
//!
//! Generated flat objects mix a small key pool (so duplicates occur often) with
//! random scalar values. For every document the audit report is checked against
//! an independent in-test model: group order, occurrence counts/order/values,
//! positions pointing at the right key tokens, and the adopted final value
//! matching the regular parsed document.
//!
//! A second property cuts a valid object at every byte boundary and checks the
//! lifecycle gate: a truncated prefix either audits successfully (only the
//! complete document does) or fails without any published report, and retries
//! are deterministic.

use proptest::prelude::*;
use simd_json::audit::{DuplicateKeyAuditor, audit_duplicate_keys};
use simd_json::prelude::*;
use simd_json::to_owned_value;

/// A safe scalar JSON value as canonical bytes plus the same text for the model.
fn scalar() -> impl Strategy<Value = String> {
    prop_oneof![
        (0u64..1000).prop_map(|n| n.to_string()),
        any::<bool>().prop_map(|b| b.to_string()),
        Just("null".to_string()),
        "[a-z0-9]{0,8}".prop_map(|s| format!("\"{s}\"")),
    ]
}

/// Generates a flat object whose keys are drawn from a small pool, together
/// with the ordered model of `(key, value-json-text)` pairs.
fn object_with_model() -> impl Strategy<Value = (Vec<u8>, Vec<(String, String)>)> {
    let key_pool = prop::sample::select(vec!["k", "dup", "a", "b", "id"]);
    prop::collection::vec((key_pool, scalar()), 1..24).prop_map(|pairs| {
        let mut bytes = Vec::with_capacity(pairs.len() * 12);
        bytes.push(b'{');
        let mut model = Vec::with_capacity(pairs.len());
        for (i, (key, value)) in pairs.into_iter().enumerate() {
            if i > 0 {
                bytes.push(b',');
            }
            let key = key.to_string();
            bytes.push(b'"');
            bytes.extend_from_slice(key.as_bytes());
            bytes.push(b'"');
            bytes.push(b':');
            bytes.extend_from_slice(value.as_bytes());
            model.push((key, value));
        }
        bytes.push(b'}');
        (bytes, model)
    })
}

fn parsed(value_json: &str) -> simd_json::OwnedValue {
    to_owned_value(&mut value_json.as_bytes().to_vec()).expect("generated scalar is valid")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn report_matches_independent_model((bytes, model) in object_with_model()) {
        let report = audit_duplicate_keys(&bytes).expect("generated object is valid");

        prop_assert_eq!(report.pair_count, model.len());

        // Expected conflict groups in first-appearance order.
        let mut first_seen: Vec<String> = Vec::new();
        let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for (key, _) in &model {
            if !counts.contains_key(key) {
                first_seen.push(key.clone());
            }
            *counts.entry(key.clone()).or_insert(0) += 1;
        }
        let expected_conflicts: Vec<String> = first_seen
            .into_iter()
            .filter(|k| counts[k] >= 2)
            .collect();
        let actual_order: Vec<String> = report.conflicts.iter().map(|c| c.key.clone()).collect();
        prop_assert!(actual_order == expected_conflicts, "group order");
        prop_assert_eq!(report.conflict_key_count, expected_conflicts.len());

        for conflict in &report.conflicts {
            let key = &conflict.key;
            let expected_pairs: Vec<&(String, String)> =
                model.iter().filter(|(k, _)| k == key).collect();
            prop_assert_eq!(conflict.count, expected_pairs.len());
            prop_assert!(conflict.count >= 2);

            // Occurrences preserve source order and every value matches the
            // model parsed through the regular engine.
            for (occurrence, (_, value_json)) in conflict.occurrences.iter().zip(expected_pairs.iter()) {
                prop_assert_eq!(&occurrence.key, key);
                prop_assert_eq!(&occurrence.value, &parsed(value_json));
                // Position is the opening quote of the exact key token.
                let token = format!("\"{key}\"");
                prop_assert_eq!(
                    &bytes[occurrence.key_offset..occurrence.key_end],
                    token.as_bytes(),
                    "key token at {}",
                    occurrence.key_offset
                );
                prop_assert!(occurrence.key_offset < occurrence.key_end);
                prop_assert!(occurrence.value_offset >= occurrence.key_end);
                prop_assert!(occurrence.value_end <= bytes.len());
            }

            // Positions are strictly increasing in appearance order.
            let positions = conflict.positions();
            for w in positions.windows(2) {
                prop_assert!(w[0] < w[1], "positions ordered: {positions:?}");
            }

            // The adopted final value is the last model value and agrees with
            // the canonical parsed document.
            let last_value = parsed(&expected_pairs.last().unwrap().1);
            prop_assert_eq!(&conflict.final_value, &last_value);
            let document_value = report.document.get(key).expect("document keeps key");
            prop_assert_eq!(document_value, &conflict.final_value);
        }

        // The audit's canonical document is exactly the ordinary parse result.
        let mut parse_buffer = bytes.clone();
        let document = to_owned_value(&mut parse_buffer).expect("valid");
        prop_assert_eq!(report.document, document);

        // Flattened duplicate occurrences are globally source ordered.
        let flat: Vec<usize> = report.duplicate_occurrences.iter().map(|o| o.key_offset).collect();
        for w in flat.windows(2) {
            prop_assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn unique_key_objects_are_clean((bytes, model) in object_with_model()
        .prop_map(|(bytes, mut model)| {
            // Rewrite every key to a unique name while keeping values/order.
            let mut out = Vec::with_capacity(bytes.len());
            out.push(b'{');
            let mut new_model = Vec::new();
            for (i, (_, value)) in model.drain(..).enumerate() {
                if i > 0 { out.push(b','); }
                let key = format!("uniq_{i}");
                out.push(b'"'); out.extend_from_slice(key.as_bytes()); out.push(b'"');
                out.push(b':'); out.extend_from_slice(value.as_bytes());
                new_model.push((key, value));
            }
            out.push(b'}');
            (out, new_model)
        }))
    {
        let report = audit_duplicate_keys(&bytes).expect("unique object valid");
        prop_assert!(report.is_clean());
        prop_assert_eq!(report.pair_count, model.len());
        let mut parse_buffer = bytes.clone();
        prop_assert_eq!(report.document, to_owned_value(&mut parse_buffer).unwrap());
    }

    #[test]
    fn every_truncation_prefix_is_lifecycle_safe((bytes, _model) in object_with_model()) {
        for cut in 0..=bytes.len() {
            let prefix = &bytes[..cut];
            let mut auditor = DuplicateKeyAuditor::new();
            match audit_duplicate_keys(prefix) {
                Ok(report) => {
                    // Only the complete document is a valid root object.
                    prop_assert_eq!(cut, bytes.len());
                    prop_assert!(auditor.audit(prefix).is_ok());
                    prop_assert!(auditor.report().is_some());
                    prop_assert_eq!(auditor.report().unwrap().signature(), report.signature());
                }
                Err(_) => {
                    // Failure must not publish a partial report, and retrying
                    // the same prefix keeps failing deterministically.
                    prop_assert!(auditor.audit(prefix).is_err());
                    prop_assert_eq!(auditor.report(), None);
                    let again = audit_duplicate_keys(prefix).unwrap_err();
                    let first = audit_duplicate_keys(prefix).unwrap_err();
                    prop_assert_eq!(again.index(), first.index());
                    prop_assert_eq!(again.error(), first.error());
                }
            }
        }
    }
}
