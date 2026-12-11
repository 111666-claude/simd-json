//! Reversible, standard-JSON encoding of the three non-finite `f64` values.
//!
//! JSON has no grammar for `NaN`, `Infinity` or `-Infinity`. Writing them as
//! the bare tokens `NaN` / `Infinity` produces text every strict JSON reader
//! rejects, and writing them as `null` is lossy: the reader can no longer tell
//! the three values apart, nor distinguish them from an actual `null`.
//!
//! Instead each non-finite value is carried by a JSON **string** whose text is
//! the conventional JavaScript spelling of the value:
//!
//! | Rust value      | JSON text           |
//! |-----------------|---------------------|
//! | `f64::NAN`      | `"NaN"`             |
//! | `f64::INFINITY` | `"Infinity"`        |
//! | `f64::NEG_INFINITY` | `"-Infinity"`   |
//!
//! The output stays valid JSON that every ordinary JSON client can parse; such
//! a client simply sees a string. A simd-json reader recognizes these three
//! exact strings and restores the original float, so the encode/decode
//! lifecycle is reversible.
//!
//! A user string that happens to equal one of the three spellings is
//! indistinguishable from a tagged float once it is on the wire — this is the
//! unavoidable trade-off of any in-band label. The labels are deliberately
//! short, conventional spellings rather than exotic sentinels, so plain JSON
//! clients display something meaningful instead of an opaque marker.

use value_trait::StaticNode;
use value_trait::generator::BaseGenerator;

/// JSON string spelling of [`f64::NAN`].
pub const NAN_TAG: &str = "NaN";
/// JSON string spelling of [`f64::INFINITY`].
pub const INFINITY_TAG: &str = "Infinity";
/// JSON string spelling of [`f64::NEG_INFINITY`].
pub const NEG_INFINITY_TAG: &str = "-Infinity";

/// Returns the JSON string label that carries `num` when `num` is non-finite,
/// or `None` when `num` is finite and must be encoded as a regular number.
///
/// Finite numbers are never tagged, so their output is unchanged.
#[must_use]
pub fn tag_for(num: f64) -> Option<&'static str> {
    if num.is_nan() {
        Some(NAN_TAG)
    } else if num == f64::INFINITY {
        Some(INFINITY_TAG)
    } else if num == f64::NEG_INFINITY {
        Some(NEG_INFINITY_TAG)
    } else {
        None
    }
}

/// Decodes a string label back into its non-finite `f64`.
///
/// Returns `None` for every string that is not one of the three exact labels,
/// so ordinary strings pass through untouched.
#[must_use]
pub fn float_from_tag(tag: &str) -> Option<f64> {
    match tag {
        NAN_TAG => Some(f64::NAN),
        INFINITY_TAG => Some(f64::INFINITY),
        NEG_INFINITY_TAG => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

/// If `node` is a string node holding one of the non-finite labels, returns the
/// `StaticNode::F64` it stands for; otherwise returns `node` unchanged.
///
/// Object keys never go through this conversion: only string *values* on the
/// tape are eligible, and the call sites below feed value nodes only.
#[must_use]
pub fn restore_node(node: crate::Node<'_>) -> crate::Node<'_> {
    if let crate::Node::String(s) = node
        && let Some(f) = float_from_tag(s)
    {
        return crate::Node::Static(StaticNode::from(f));
    }
    node
}

/// Writes an `f64` to a JSON generator, routing non-finite values through their
/// reversible string labels while leaving every finite value to the generator's
/// regular float path (so finite output is byte-for-byte unchanged).
///
/// # Errors
/// Propagates any I/O error from the generator's writer.
pub fn write_f64<G: BaseGenerator + ?Sized>(g: &mut G, num: f64) -> std::io::Result<()> {
    match tag_for(num) {
        Some(tag) => g.write_string(tag),
        None => g.write_float(num),
    }
}

/// Encodes a serializable value into a fresh buffer and only swaps it into
/// `snapshot` once encoding finished successfully.
///
/// A failed encode (for example an I/O error or a value the serializer rejects)
/// leaves the previous `snapshot` untouched, so a valid snapshot can never be
/// overwritten by partial output. On success the returned `&str` is a view of
/// the new snapshot.
///
/// The produced text is standard JSON, including the reversible non-finite
/// labels from this module.
///
/// # Errors
/// Returns the serializer's error without touching `snapshot` on failure.
#[cfg(feature = "serde_impl")]
pub fn encode_snapshot<'a, T>(snapshot: &'a mut String, value: &T) -> crate::Result<&'a str>
where
    T: serde::Serialize + ?Sized,
{
    let next = crate::serde::to_string(value)?;
    snapshot.clear();
    snapshot.push_str(&next);
    Ok(snapshot.as_str())
}

/// Like [`encode_snapshot`], but keeps the result as bytes.
///
/// # Errors
/// Returns the serializer's error without touching `snapshot` on failure.
#[cfg(feature = "serde_impl")]
pub fn encode_snapshot_vec<'a, T>(snapshot: &'a mut Vec<u8>, value: &T) -> crate::Result<&'a [u8]>
where
    T: serde::Serialize + ?Sized,
{
    let next = crate::serde::to_vec(value)?;
    snapshot.clear();
    snapshot.extend_from_slice(&next);
    Ok(snapshot.as_slice())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;
    use crate::{OwnedValue, StaticNode, to_owned_value};

    #[test]
    fn finite_numbers_have_no_tag() {
        for f in [0.0, -0.0, 1.5, f64::MIN, f64::MAX, f64::MIN_POSITIVE] {
            assert_eq!(tag_for(f), None, "{f}");
        }
    }

    #[test]
    fn non_finite_values_have_distinct_tags() {
        assert_eq!(tag_for(f64::NAN), Some(NAN_TAG));
        assert_eq!(tag_for(f64::INFINITY), Some(INFINITY_TAG));
        assert_eq!(tag_for(f64::NEG_INFINITY), Some(NEG_INFINITY_TAG));
        assert_ne!(NAN_TAG, INFINITY_TAG);
        assert_ne!(NAN_TAG, NEG_INFINITY_TAG);
        assert_ne!(INFINITY_TAG, NEG_INFINITY_TAG);
    }

    #[test]
    fn tags_round_trip() {
        for f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let restored =
                float_from_tag(tag_for(f).expect("non-finite has a tag")).expect("tag decodes");
            assert!(restored.to_bits() == f.to_bits() || (f.is_nan() && restored.is_nan()));
        }
    }

    #[test]
    fn ordinary_strings_are_not_labels() {
        for s in [
            "nan",
            "NAN",
            " infinity",
            "Infinity ",
            "+",
            "null",
            "1e999",
            "",
        ] {
            assert_eq!(float_from_tag(s), None, "{s:?}");
        }
    }

    // Gate 1: finite output is unchanged; the three non-finite values each get
    // a distinct, reversible label, and everything stays valid JSON text.
    #[test]
    fn finite_output_unchanged_and_non_finite_labeled() {
        // Finite extremes and ordinary numbers keep their regular JSON spelling
        // (the generator's ryu path, not a quoted label).
        assert_eq!(
            OwnedValue::from(f64::MAX).encode(),
            "1.7976931348623157e308"
        );
        assert_eq!(
            OwnedValue::from(f64::MIN).encode(),
            "-1.7976931348623157e308"
        );
        assert_eq!(OwnedValue::from(42.5).encode(), "42.5");
        assert!(OwnedValue::from(f64::MAX).encode().parse::<f64>().is_ok());

        assert_eq!(OwnedValue::from(f64::NAN).encode(), r#""NaN""#);
        assert_eq!(OwnedValue::from(f64::INFINITY).encode(), r#""Infinity""#);
        assert_eq!(
            OwnedValue::from(f64::NEG_INFINITY).encode(),
            r#""-Infinity""#
        );
    }

    // The three non-finite values and the finite extremes live in the same
    // object, next to a plain string and a nested object, and all round trip.
    #[test]
    fn mixed_object_round_trips_through_owned_value() {
        let mut metrics = OwnedValue::object();
        metrics.insert("nan", f64::NAN).expect("insert");
        metrics.insert("pos_inf", f64::INFINITY).expect("insert");
        metrics
            .insert("neg_inf", f64::NEG_INFINITY)
            .expect("insert");
        metrics.insert("max", f64::MAX).expect("insert");
        metrics.insert("min", f64::MIN).expect("insert");
        metrics.insert("label_text", "NaN").expect("insert");
        metrics
            .insert("nested", OwnedValue::object())
            .expect("insert");

        let encoded = metrics.encode();

        // Standard JSON: every label is a quoted string, no bare NaN/Infinity.
        assert!(!encoded.contains(":NaN"), "bare NaN token: {encoded}");
        assert!(
            !encoded.contains(":Infinity"),
            "bare Infinity token: {encoded}"
        );

        let mut bytes = encoded.into_bytes();
        let decoded = to_owned_value(&mut bytes).expect("labels decode as valid JSON");

        let nan = decoded["nan"].as_f64().expect("nan is a float");
        assert!(nan.is_nan(), "expected NaN, got {nan}");
        assert_eq!(decoded["pos_inf"].as_f64(), Some(f64::INFINITY));
        assert_eq!(decoded["neg_inf"].as_f64(), Some(f64::NEG_INFINITY));
        assert_eq!(decoded["max"].as_f64(), Some(f64::MAX));
        assert_eq!(decoded["min"].as_f64(), Some(f64::MIN));
        assert!(decoded["nested"].is_object());

        // The in-band label is inherently ambiguous: a user string that is
        // byte-identical to a label is read back as the labeled float. Document
        // that trade-off explicitly so it cannot change by accident.
        let label_text = decoded["label_text"]
            .as_f64()
            .expect("label restores to float");
        assert!(label_text.is_nan());
        // An ordinary, non-label string keeps its type and contents.
        metrics.insert("plain", "ordinary text").expect("insert");
        let mut bytes = metrics.encode().into_bytes();
        let decoded = to_owned_value(&mut bytes).expect("reparse");
        assert_eq!(decoded["plain"].as_str(), Some("ordinary text"));
    }

    // Gate 2: encode -> read -> encode yields the same semantics, for every
    // non-finite value and for finite values.
    #[test]
    fn encode_read_reencode_is_stable() {
        for f in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
            1.25,
        ] {
            let first = OwnedValue::from(f).encode();
            let mut bytes = first.clone().into_bytes();
            let decoded = to_owned_value(&mut bytes).expect("parse first encoding");
            let second = decoded.encode();
            assert_eq!(first, second, "re-encode differs for {f}");

            let mut bytes2 = second.into_bytes();
            let again = to_owned_value(&mut bytes2).expect("parse second encoding");
            match (decoded.as_f64(), again.as_f64()) {
                (Some(a), Some(b)) => {
                    #[allow(clippy::float_cmp)]
                    let equal = a == b;
                    assert!(equal || (a.is_nan() && b.is_nan()), "{f} semantics changed");
                }
                _ => panic!("decoded value lost its float type for {f}"),
            }
        }
    }

    #[test]
    fn labels_restore_through_borrowed_value() {
        for (label, expected) in [
            ("NaN", f64::NAN),
            ("Infinity", f64::INFINITY),
            ("-Infinity", f64::NEG_INFINITY),
        ] {
            let json = format!(r#"{{"m":{label:?}}}"#);
            let mut bytes = json.into_bytes();
            let v = crate::to_borrowed_value(&mut bytes).expect("parse");
            let got = v["m"].as_f64().expect("restored to float");
            #[allow(clippy::float_cmp)]
            let equal = got == expected;
            assert!(equal || (expected.is_nan() && got.is_nan()), "{label}");
        }
    }

    #[test]
    fn object_keys_that_match_labels_stay_strings() {
        let mut bytes = br#"{"NaN":1,"Infinity":2,"-Infinity":3}"#.to_vec();
        let v = to_owned_value(&mut bytes).expect("parse");
        let obj = v.as_object().expect("object");
        assert_eq!(obj.get("NaN").and_then(ValueAsScalar::as_i64), Some(1));
        assert_eq!(obj.get("Infinity").and_then(ValueAsScalar::as_i64), Some(2));
        assert_eq!(
            obj.get("-Infinity").and_then(ValueAsScalar::as_i64),
            Some(3)
        );
    }

    #[test]
    fn label_nodes_become_f64_static_nodes() {
        let node = crate::Node::String(NAN_TAG);
        match restore_node(node) {
            crate::Node::Static(StaticNode::F64(n)) => assert!(n.is_nan()),
            other => panic!("expected F64 node, got {other:?}"),
        }
        let ordinary = crate::Node::String("plain");
        assert!(matches!(
            restore_node(ordinary),
            crate::Node::String("plain")
        ));
    }

    #[cfg(feature = "serde_impl")]
    mod serde_path {
        use crate::prelude::*;
        use crate::{OwnedValue, StaticNode};

        #[test]
        fn serde_float_struct_round_trips() {
            #[derive(serde::Serialize, serde::Deserialize, Debug)]
            struct Metrics {
                nan: f64,
                pos_inf: f64,
                neg_inf: f64,
                finite: f64,
            }

            let m = Metrics {
                nan: f64::NAN,
                pos_inf: f64::INFINITY,
                neg_inf: f64::NEG_INFINITY,
                finite: f64::MAX,
            };
            let encoded = crate::to_string(&m).expect("encode");
            assert!(encoded.starts_with('{'));
            assert!(encoded.contains(r#""nan":"NaN""#));
            assert!(encoded.contains(r#""pos_inf":"Infinity""#));
            assert!(encoded.contains(r#""neg_inf":"-Infinity""#));
            assert!(encoded.contains(r#""finite":1.7976931348623157e308"#));

            let mut bytes = encoded.into_bytes();
            let back: Metrics = crate::from_slice(&mut bytes).expect("decode");
            assert!(back.nan.is_nan());
            assert_eq!(back.pos_inf, f64::INFINITY);
            assert_eq!(back.neg_inf, f64::NEG_INFINITY);
            assert_eq!(back.finite, f64::MAX);
        }

        #[test]
        fn dom_and_serde_share_the_same_labels() {
            for f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let dom = OwnedValue::from(f).encode();
                let ser = crate::to_string(&f).expect("serde encode");
                assert_eq!(dom, ser);
                assert!(matches!(
                    OwnedValue::from(f),
                    OwnedValue::Static(StaticNode::F64(_))
                ));
            }
        }

        // A failing encode must leave the previous good snapshot in place.
        #[test]
        fn failed_encode_keeps_last_good_snapshot() {
            // A map with a non-string key is rejected by the serializer.
            let mut bad = std::collections::HashMap::new();
            bad.insert([1u8, 2u8].as_slice(), 1u8);

            let good: OwnedValue = OwnedValue::object();
            let mut snapshot = String::new();
            let first = super::encode_snapshot(&mut snapshot, &good)
                .expect("first encode succeeds")
                .to_owned();
            assert_eq!(first, "{}");

            let err = super::encode_snapshot(&mut snapshot, &bad);
            assert!(err.is_err(), "bad input should fail encoding");
            assert_eq!(snapshot, "{}", "valid snapshot must not be overwritten");

            // And the next good write replaces it normally.
            let again = super::encode_snapshot(&mut snapshot, &OwnedValue::from(f64::NAN))
                .expect("encode recovers");
            assert_eq!(again, r#""NaN""#);
            assert_eq!(snapshot, r#""NaN""#);
        }

        #[test]
        fn vec_snapshot_is_protected_too() {
            let mut snapshot = Vec::new();
            super::encode_snapshot_vec(&mut snapshot, &OwnedValue::from(7.0)).expect("ok");
            assert_eq!(snapshot, b"7.0");

            let mut bad = std::collections::HashMap::new();
            bad.insert([1u8], 1u8);
            assert!(super::encode_snapshot_vec(&mut snapshot, &bad).is_err());
            assert_eq!(snapshot, b"7.0");
        }

        // The label is only decoded to a float when the target type asks for
        // one. A typed `String` field keeps the text, as an ordinary JSON
        // client would see it.
        #[test]
        fn label_text_keeps_its_type_for_typed_string_fields() {
            #[derive(serde::Deserialize, Debug)]
            struct Holder {
                note: String,
            }

            let mut bytes = br#"{"note":"NaN"}"#.to_vec();
            let h: Holder = crate::from_slice(&mut bytes).expect("decode into String field");
            assert_eq!(h.note, "NaN");
        }

        #[test]
        fn label_decodes_when_target_is_a_float() {
            #[derive(serde::Deserialize, Debug)]
            struct Holder {
                a: f64,
                b: f32,
                c: f64,
            }

            let mut bytes = br#"{"a":"NaN","b":"Infinity","c":"-Infinity"}"#.to_vec();
            let h: Holder = crate::from_slice(&mut bytes).expect("decode into float fields");
            assert!(h.a.is_nan());
            assert_eq!(h.b, f32::INFINITY);
            assert_eq!(h.c, f64::NEG_INFINITY);
        }

        #[test]
        fn non_label_string_asked_for_float_is_still_an_error() {
            let mut bytes = br#""plain""#.to_vec();
            let r: Result<f64, _> = crate::from_slice(&mut bytes);
            assert!(r.is_err());
        }

        #[test]
        fn serde_json_value_clients_see_plain_strings() {
            // An ordinary JSON client (here serde_json) parses the labels as
            // ordinary strings, never as bare invalid tokens.
            for label in [r#""NaN""#, r#""Infinity""#, r#""-Infinity""#] {
                let v: serde_json::Value = serde_json::from_str(label).expect("standard JSON");
                assert_eq!(
                    v,
                    serde_json::Value::String(label.trim_matches('"').to_owned())
                );
            }
        }

        #[test]
        fn full_serde_lifecycle_is_stable_for_mixed_object() {
            #[derive(serde::Serialize, serde::Deserialize)]
            struct Metrics {
                nan: f64,
                pos_inf: f64,
                neg_inf: f64,
                max: f64,
            }

            let metrics = Metrics {
                nan: f64::NAN,
                pos_inf: f64::INFINITY,
                neg_inf: f64::NEG_INFINITY,
                max: f64::MAX,
            };

            let first = crate::to_string(&metrics).expect("encode");
            let mut bytes = first.clone().into_bytes();
            let decoded: Metrics = crate::from_slice(&mut bytes).expect("decode");
            let second = crate::to_string(&decoded).expect("re-encode");
            assert_eq!(first, second, "re-encode must be identical text");

            let mut b2 = second.into_bytes();
            let again: Metrics = crate::from_slice(&mut b2).expect("decode 2");
            assert!(again.nan.is_nan());
            assert_eq!(again.pos_inf, f64::INFINITY);
            assert_eq!(again.neg_inf, f64::NEG_INFINITY);
            assert_eq!(again.max, f64::MAX);
        }
    }
}
