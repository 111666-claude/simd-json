//! End-to-end acceptance tests for the reversible non-finite float lifecycle.
//!
//! These exercise only the public API, mirroring the two acceptance gates:
//! 1. finite output is unchanged while NaN and +/-Infinity use reversible,
//!    standard-JSON labels;
//! 2. encode -> read -> re-encode is semantically stable, and a failed encode
//!    never overwrites the previous valid snapshot.

use simd_json::prelude::*;
use simd_json::{OwnedValue, StaticNode, to_owned_value};

#[test]
fn gate1_finite_output_is_unchanged_and_non_finite_is_labeled() {
    // Finite values keep their ordinary numeric (unquoted) spelling.
    assert_eq!(OwnedValue::from(42.5_f64).encode(), "42.5");
    assert_eq!(OwnedValue::from(f64::MAX).encode(), "1.7976931348623157e308");
    assert_eq!(OwnedValue::from(f64::MIN).encode(), "-1.7976931348623157e308");
    // Integers, strings and booleans are unaffected neighbors.
    assert_eq!(OwnedValue::from(7_i64).encode(), "7");
    assert_eq!(OwnedValue::from("text").encode(), r#""text""#);
    assert_eq!(OwnedValue::from(true).encode(), "true");

    // The three non-finite values get three distinct, reversible labels.
    assert_eq!(OwnedValue::from(f64::NAN).encode(), r#""NaN""#);
    assert_eq!(OwnedValue::from(f64::INFINITY).encode(), r#""Infinity""#);
    assert_eq!(
        OwnedValue::from(f64::NEG_INFINITY).encode(),
        r#""-Infinity""#
    );
}

#[test]
fn gate1_output_is_valid_json_consumable_by_other_clients() {
    let encoded = OwnedValue::from(f64::INFINITY).encode();
    // serde_json is a strict, independent JSON client: the label must parse as
    // a plain string rather than an invalid bare token.
    let parsed: serde_json::Value = serde_json::from_str(&encoded).expect("standard JSON");
    assert_eq!(parsed, serde_json::Value::String("Infinity".to_owned()));
}

#[test]
fn all_three_non_finite_values_and_finite_extremes_round_trip_in_one_object() {
    let mut metrics = OwnedValue::object();
    metrics.insert("nan", f64::NAN).unwrap();
    metrics.insert("pos_inf", f64::INFINITY).unwrap();
    metrics.insert("neg_inf", f64::NEG_INFINITY).unwrap();
    metrics.insert("max", f64::MAX).unwrap();
    metrics.insert("min", f64::MIN).unwrap();
    metrics.insert("note", "ordinary").unwrap();
    metrics
        .insert("nested", {
            let mut o = OwnedValue::object();
            o.insert("deep", f64::INFINITY).unwrap();
            o
        })
        .unwrap();

    let encoded = metrics.encode();
    let mut bytes = encoded.into_bytes();
    let decoded = to_owned_value(&mut bytes).expect("reparse");

    assert!(decoded["nan"].as_f64().expect("float").is_nan());
    assert_eq!(decoded["pos_inf"].as_f64(), Some(f64::INFINITY));
    assert_eq!(decoded["neg_inf"].as_f64(), Some(f64::NEG_INFINITY));
    assert_eq!(decoded["max"].as_f64(), Some(f64::MAX));
    assert_eq!(decoded["min"].as_f64(), Some(f64::MIN));
    assert_eq!(decoded["note"].as_str(), Some("ordinary"));
    assert_eq!(decoded["nested"]["deep"].as_f64(), Some(f64::INFINITY));
}

#[test]
fn gate2_encode_read_reencode_is_textually_stable() {
    for f in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        f64::MIN,
        -0.0,
        1.0,
    ] {
        let first = OwnedValue::from(f).encode();
        let mut b1 = first.clone().into_bytes();
        let decoded = to_owned_value(&mut b1).expect("first read");
        let second = decoded.encode();
        assert_eq!(first, second, "re-encode differs for {f}");

        let mut b2 = second.into_bytes();
        let again = to_owned_value(&mut b2).expect("second read");
        match (decoded.as_f64(), again.as_f64()) {
            (Some(a), Some(b)) => {
                #[allow(clippy::float_cmp)]
                let equal = a == b;
                assert!(equal || (a.is_nan() && b.is_nan()));
            }
            _ => panic!("lost float type for {f}"),
        }
    }
}

#[test]
fn gate2_failed_encode_preserves_last_valid_snapshot() {
    let mut snapshot = String::new();
    simd_json::nonfinite::encode_snapshot(&mut snapshot, &OwnedValue::from(f64::INFINITY))
        .expect("first encode");
    assert_eq!(snapshot, r#""Infinity""#);

    // A map whose key is not a string is rejected before any snapshot update.
    let mut bad = std::collections::HashMap::new();
    bad.insert([0u8], 1u8);
    assert!(simd_json::nonfinite::encode_snapshot(&mut snapshot, &bad).is_err());
    assert_eq!(snapshot, r#""Infinity""#, "valid snapshot must survive failure");

    // A subsequent good write replaces it.
    simd_json::nonfinite::encode_snapshot(&mut snapshot, &OwnedValue::from(f64::NAN))
        .expect("recovery encode");
    assert_eq!(snapshot, r#""NaN""#);
}

#[test]
fn labels_decode_to_distinct_static_float_nodes() {
    for (label, expected) in [
        ("NaN", f64::NAN),
        ("Infinity", f64::INFINITY),
        ("-Infinity", f64::NEG_INFINITY),
    ] {
        let json = format!(r#"{{"v":{label:?}}}"#);
        let mut bytes = json.into_bytes();
        let v = to_owned_value(&mut bytes).expect("parse");
        match &v["v"] {
            OwnedValue::Static(StaticNode::F64(n)) => {
                let n = f64::from(*n);
                #[allow(clippy::float_cmp)]
                let equal = n == expected;
                assert!(equal || (expected.is_nan() && n.is_nan()));
            }
            other => panic!("expected F64 static node, got {other:?}"),
        }
    }
}

#[test]
fn object_keys_matching_labels_are_not_decoded_as_floats() {
    let mut bytes = br#"{"NaN":"Infinity"}"#.to_vec();
    let v = to_owned_value(&mut bytes).expect("parse");
    let obj = v.as_object().expect("object");
    // The key stays a string key; the value is restored to a float.
    assert!(obj.contains_key("NaN"));
    assert_eq!(obj["NaN"].as_f64(), Some(f64::INFINITY));
}
