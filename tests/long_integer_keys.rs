//! Acceptance tests for UID 398: precise identity of ultra-long integer object
//! keys across chunk boundaries and parser entries, first-position errors from
//! the independent key table, and transactional state lifecycle.
//!
//! The fixed sample matrix is:
//! * zero (`"0"`);
//! * positive/negative extremes of the common 64-bit range;
//! * 128-bit extremes and a 38-digit key beyond the 64-bit range;
//! * genuinely out-of-bounds 100-digit keys (positive and negative).
//!
//! Chunk boundaries are swept through the middle of the key digits, and the
//! full-document entry is compared with the chunk/reader entries.

#![cfg(feature = "serde_impl")]

use std::collections::{BTreeMap, HashMap};
use std::io::Read;

use simd_json::key_table::{self, KeyBound, KeyTable, KeyTableStream, read_key_table};
use simd_json::{
    Buffers, ErrorType, from_reader, from_slice, prelude::*, serde::from_slice_with_buffers,
    to_borrowed_value, to_owned_value, to_tape,
};

const K_ZERO: &str = "0";
const K_U64_MAX: &str = "18446744073709551615"; // 20 digits, u64::MAX
const K_I64_MIN: &str = "-9223372036854775808"; // 20 chars, i64::MIN
const K_U128_MAX: &str = "340282366920938463463374607431768211455"; // 39 digits, u128::MAX
const K_I128_MIN: &str = "-170141183460469231731687303715884105728"; // 40 chars, i128::MIN
/// 38 digits, ~1.23e37: beyond the 64-bit range but inside the 128 envelope.
const K_BEYOND_64: &str = "12345678901234567890123456789012345678";

fn k_oob_positive() -> String {
    "9".repeat(100)
}

fn k_oob_negative() -> String {
    format!("-{}", "9".repeat(100))
}

/// A `Read` adapter that delivers the document in fixed-size chunks.
struct ChunkReader<'a> {
    data: &'a [u8],
    at: usize,
    chunk: usize,
}

impl<'a> ChunkReader<'a> {
    fn new(data: &'a [u8], chunk: usize) -> Self {
        Self {
            data,
            at: 0,
            chunk: chunk.max(1),
        }
    }
}

impl<'a> Read for ChunkReader<'a> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.at >= self.data.len() || buf.is_empty() {
            return Ok(0);
        }
        let n = self.chunk.min(buf.len()).min(self.data.len() - self.at);
        buf[..n].copy_from_slice(&self.data[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// Quote offset of `"key"` inside `doc` (the position the key table reports).
fn quote_position(doc: &str, key: &str) -> usize {
    doc.find(&format!("\"{key}\""))
        .unwrap_or_else(|| panic!("key {key} not found in {doc}"))
}

fn keys_of_owned(doc: &[u8]) -> Vec<String> {
    let mut bytes = doc.to_vec();
    let value = to_owned_value(&mut bytes).expect("owned value parses");
    value
        .as_object()
        .expect("object")
        .keys()
        .map(|k| k.to_string())
        .collect()
}

fn keys_of_borrowed(doc: &[u8]) -> Vec<String> {
    let mut bytes = doc.to_vec();
    let value = to_borrowed_value(&mut bytes).expect("borrowed value parses");
    value
        .as_object()
        .expect("object")
        .keys()
        .map(|k| k.as_ref().to_string())
        .collect()
}

fn keys_of_tape(doc: &[u8]) -> Vec<String> {
    let mut bytes = doc.to_vec();
    let tape = to_tape(&mut bytes).expect("tape parses");
    tape.as_value()
        .as_object()
        .expect("object")
        .keys()
        .map(str::to_owned)
        .collect()
}

#[test]
fn fixed_samples_keep_verbatim_decimal_identity() {
    let valid: [&str; 6] = [
        K_ZERO,
        K_U64_MAX,
        K_I64_MIN,
        K_U128_MAX,
        K_I128_MIN,
        K_BEYOND_64,
    ];
    for key in valid {
        let doc = format!(r#"{{"{key}":7}}"#);
        let table = KeyTable::scan(doc.as_bytes());
        assert_eq!(table.len(), 1, "one key for {key}");
        let record = &table.records()[0];
        // The raw decimal identity is preserved character-for-character.
        assert_eq!(record.as_str(), key, "verbatim identity for {key}");
        assert_eq!(record.quote_offset, quote_position(&doc, key));
        let identity = record.decimal().expect("decimal classification");
        assert!(identity.json_integer_syntax);
        assert!(
            identity.integer.is_some(),
            "{key} must fit the 128 envelope"
        );

        // The atomic full-document entry accepts every fixed valid sample.
        let table = key_table::parse_key_table(doc.as_bytes(), KeyBound::Precise128)
            .unwrap_or_else(|e| panic!("valid sample {key} rejected: {e}"));
        assert_eq!(table.records()[0].key, key);
    }

    for key in [k_oob_positive(), k_oob_negative()] {
        let doc = format!(r#"{{"{key}":7}}"#);
        let error = key_table::parse_key_table(doc.as_bytes(), KeyBound::Precise128)
            .expect_err("truly out-of-bounds key must fail");
        assert_eq!(error.kind, key_table::KeyErrorKind::Overflow);
        assert_eq!(error.position, quote_position(&doc, &key));
        assert_eq!(error.content_position, error.position + 1);
        assert_eq!(error.key, key);
    }
}

#[test]
fn large_keys_preserved_across_dom_and_string_entries_with_order() {
    // Deliberately interleaved small, extreme and out-of-common-range keys and
    // an ordinary string key; the parser must keep this exact order.
    let doc = format!(
        r#"{{"1":1,"0":0,"{K_U64_MAX}":2,"-7":3,"{K_BEYOND_64}":4,"name":"ok","{K_I128_MIN}":5,"{K_U128_MAX}":6}}"#
    );
    let expected_order: Vec<&str> = vec![
        "1",
        "0",
        K_U64_MAX,
        "-7",
        K_BEYOND_64,
        "name",
        K_I128_MIN,
        K_U128_MAX,
    ];

    assert_eq!(keys_of_tape(doc.as_bytes()), expected_order);
    assert_eq!(keys_of_owned(doc.as_bytes()), expected_order);
    assert_eq!(keys_of_borrowed(doc.as_bytes()), expected_order);
}

#[test]
fn large_keys_in_string_maps_and_value_encode_roundtrip() {
    let doc = format!(r#"{{"a":1,"{K_BEYOND_64}":2,"{K_U64_MAX}":3,"{K_U128_MAX}":4}}"#);

    let mut bytes = doc.as_bytes().to_vec();
    let map: HashMap<String, i64> = from_slice(&mut bytes).expect("hashmap string keys");
    assert_eq!(map[K_BEYOND_64], 2);
    assert_eq!(map[K_U64_MAX], 3);
    assert_eq!(map[K_U128_MAX], 4);

    let mut bytes = doc.as_bytes().to_vec();
    let btree: BTreeMap<String, i64> = from_slice(&mut bytes).expect("btree string keys");
    assert_eq!(btree[K_BEYOND_64], 2);
    assert_eq!(btree[K_U128_MAX], 4);

    // The DOM re-encodes the exact decimal key text.
    let mut bytes = doc.as_bytes().to_vec();
    let value = to_owned_value(&mut bytes).expect("owned value");
    let encoded = value.encode();
    assert!(encoded.contains(K_BEYOND_64), "encoded: {encoded}");
    assert!(encoded.contains(K_U128_MAX), "encoded: {encoded}");
    assert_eq!(
        encoded,
        format!(r#"{{"a":1,"{K_BEYOND_64}":2,"{K_U64_MAX}":3,"{K_U128_MAX}":4}}"#)
    );
}

#[test]
fn typed_128_maps_accept_beyond_64_and_reject_oob_at_table_position() {
    let positive = format!(r#"{{"0":0,"1":1,"{K_U64_MAX}":2,"{K_BEYOND_64}":4,"{K_U128_MAX}":6}}"#);
    let mut bytes = positive.as_bytes().to_vec();
    let map: BTreeMap<u128, i64> = from_slice(&mut bytes).expect("u128 map accepts 38-digit key");
    assert_eq!(map[&0], 0);
    assert_eq!(map[&1], 1);
    assert_eq!(map[&K_U64_MAX.parse::<u128>().unwrap()], 2);
    assert_eq!(map[&K_BEYOND_64.parse::<u128>().unwrap()], 4);
    assert_eq!(map[&K_U128_MAX.parse::<u128>().unwrap()], 6);

    // The same 38-digit key is beyond a u64 target and must be rejected there.
    let mut bytes = positive.as_bytes().to_vec();
    let err = from_slice::<BTreeMap<u64, i64>>(&mut bytes).expect_err("38-digit key overflows u64");
    assert_eq!(*err.error(), ErrorType::InvalidNumber);
    assert_eq!(err.index(), quote_position(&positive, K_BEYOND_64));

    let negative = format!(r#"{{"-7":3,"{K_I64_MIN}":5,"{K_I128_MIN}":7}}"#);
    let mut bytes = negative.as_bytes().to_vec();
    let map: BTreeMap<i128, i64> = from_slice(&mut bytes).expect("i128 map accepts negatives");
    assert_eq!(map[&-7], 3);
    assert_eq!(map[&K_I64_MIN.parse::<i128>().unwrap()], 5);
    assert_eq!(map[&K_I128_MIN.parse::<i128>().unwrap()], 7);

    // Truly out of bounds through the text entry: position must equal the
    // independent table's first violation position.
    let oob = k_oob_positive();
    let doc = format!(r#"{{"1":1,"{oob}":2,"9":3}}"#);
    let table = KeyTable::scan(doc.as_bytes());
    let table_error = table
        .first_violation(KeyBound::Precise128)
        .expect("table flags the 100-digit key");
    let mut bytes = doc.as_bytes().to_vec();
    let err =
        from_slice::<BTreeMap<u128, i64>>(&mut bytes).expect_err("100-digit key must be rejected");
    assert_eq!(*err.error(), ErrorType::InvalidNumber);
    assert_eq!(err.index(), table_error.position);
    assert_eq!(err.index(), quote_position(&doc, &oob));

    // Negative out-of-bounds key is attributed the same way.
    let oob_neg = k_oob_negative();
    let doc = format!(r#"{{"{oob_neg}":1}}"#);
    let mut bytes = doc.as_bytes().to_vec();
    let err = from_slice::<BTreeMap<i128, i64>>(&mut bytes).expect_err("negative 100-digit key");
    assert_eq!(err.index(), quote_position(&doc, &oob_neg));
}

#[test]
fn chunk_sweeps_of_key_table_match_one_shot_including_mid_digit_cuts() {
    let docs: Vec<String> = vec![
        format!(r#"{{"{K_ZERO}":1}}"#),
        format!(r#"{{"{K_U64_MAX}":1}}"#),
        format!(r#"{{"{K_I64_MIN}":1}}"#),
        format!(r#"{{"{K_U128_MAX}":1}}"#),
        format!(r#"{{"{K_I128_MIN}":1}}"#),
        format!(r#"{{"{K_BEYOND_64}":1}}"#),
        format!(
            r#"{{"1":1,"0":0,"{K_U64_MAX}":2,"-7":3,"{K_BEYOND_64}":4,"name":"x","{K_U128_MAX}":6}}"#
        ),
        format!(r#"{{"a":1,"{K_BEYOND_64}":2,"{K_U64_MAX}":3}}"#),
    ];

    for doc in &docs {
        let source = doc.as_bytes();
        let expected = KeyTable::scan(source);
        // Every possible chunk size, from one byte up to the whole document.
        for chunk_size in 1..=source.len() {
            let chunked = KeyTable::from_chunks(source.chunks(chunk_size));
            assert_eq!(
                chunked, expected,
                "table mismatch at chunk {chunk_size} for {doc}"
            );

            let mut stream = KeyTableStream::new(KeyBound::Precise128);
            for chunk in source.chunks(chunk_size) {
                stream.push(chunk);
            }
            let streamed = stream.finish().expect("valid sample must pass all bounds");
            assert_eq!(streamed, expected, "stream mismatch at chunk {chunk_size}");

            let via_read = read_key_table(
                ChunkReader::new(source, chunk_size),
                chunk_size,
                KeyBound::Precise128,
            )
            .expect("read_key_table succeeds");
            assert_eq!(via_read, expected, "reader mismatch at chunk {chunk_size}");
        }
    }

    // Out-of-bounds documents fail at the same first position for every chunking.
    for key in [k_oob_positive(), k_oob_negative()] {
        let doc = format!(r#"{{"1":1,"{key}":2,"9":3}}"#);
        let source = doc.as_bytes();
        let expected_pos = KeyTable::scan(source)
            .first_violation(KeyBound::Precise128)
            .expect("overflow")
            .position;
        for chunk_size in 1..=source.len() {
            let mut stream = KeyTableStream::new(KeyBound::Precise128);
            for chunk in source.chunks(chunk_size) {
                stream.push(chunk);
            }
            let err = stream.finish().expect_err("chunked OOB must fail");
            assert_eq!(err.position, expected_pos, "stream chunk {chunk_size}");

            let err = read_key_table(
                ChunkReader::new(source, chunk_size),
                chunk_size,
                KeyBound::Precise128,
            )
            .expect_err("reader OOB must fail");
            assert_eq!(err.index(), expected_pos, "reader chunk {chunk_size}");
        }
    }
}

#[test]
fn streaming_reader_entry_matches_full_document_entry() {
    // String-keyed map: ordinary string key plus extreme decimal keys.
    let string_doc = format!(r#"{{"a":1,"{K_BEYOND_64}":2,"{K_U64_MAX}":3,"{K_U128_MAX}":4}}"#);
    // Integer-keyed map: every key must be a canonical integer in the envelope.
    let int_doc = format!(r#"{{"0":0,"1":1,"{K_BEYOND_64}":2,"{K_U64_MAX}":3,"{K_U128_MAX}":4}}"#);
    let oob = k_oob_positive();
    let invalid = format!(r#"{{"1":1,"{oob}":2}}"#);

    for chunk_size in 1..=string_doc.len().max(1) {
        let mut one_shot = string_doc.as_bytes().to_vec();
        let full: BTreeMap<String, i64> = from_slice(&mut one_shot).unwrap();
        let streamed: BTreeMap<String, i64> =
            from_reader(ChunkReader::new(string_doc.as_bytes(), chunk_size)).unwrap();
        assert_eq!(streamed, full, "string map chunk {chunk_size}");
    }

    for chunk_size in 1..=int_doc.len().max(1) {
        let mut one_shot = int_doc.as_bytes().to_vec();
        let full: BTreeMap<u128, i64> = from_slice(&mut one_shot).unwrap();
        let streamed: BTreeMap<u128, i64> =
            from_reader(ChunkReader::new(int_doc.as_bytes(), chunk_size)).unwrap();
        assert_eq!(streamed, full, "u128 map chunk {chunk_size}");
    }

    // Failure parity: same error type and same first-key position at every cut.
    let expected_pos = quote_position(&invalid, &oob);
    for chunk_size in 1..=invalid.len() {
        let mut one_shot = invalid.as_bytes().to_vec();
        let full_err = from_slice::<BTreeMap<u128, i64>>(&mut one_shot).unwrap_err();
        assert_eq!(*full_err.error(), ErrorType::InvalidNumber);
        assert_eq!(full_err.index(), expected_pos);

        let reader_err = from_reader::<ChunkReader<'_>, BTreeMap<u128, i64>>(ChunkReader::new(
            invalid.as_bytes(),
            chunk_size,
        ))
        .unwrap_err();
        assert_eq!(*reader_err.error(), ErrorType::InvalidNumber);
        assert_eq!(
            reader_err.index(),
            expected_pos,
            "reader chunk {chunk_size}"
        );
    }
}

#[test]
fn error_uses_earliest_table_key_when_multiple_bad_keys() {
    // 45-digit key overflows the 128 envelope; a later 100-digit key is also bad.
    // The preceding key is a valid integer so the typed entry reaches the same
    // first offending key as the independent table.
    let first_bad = "9".repeat(45);
    let second_bad = "8".repeat(100);
    let doc = format!(r#"{{"1":1,"{first_bad}":2,"{second_bad}":3}}"#);

    let table = KeyTable::scan(doc.as_bytes());
    let first = table.first_violation(KeyBound::Precise128).unwrap();
    assert_eq!(first.key, first_bad);
    assert_eq!(first.position, quote_position(&doc, &first_bad));

    let mut bytes = doc.as_bytes().to_vec();
    let err = from_slice::<BTreeMap<u128, i64>>(&mut bytes).unwrap_err();
    assert_eq!(err.index(), first.position);

    // A non-integer-syntax key requested as an integer map is also attributed
    // to its own token position (not document offset zero).
    let doc = r#"{"1":1,"01":2,"9":3}"#;
    let mut bytes = doc.as_bytes().to_vec();
    let err = from_slice::<BTreeMap<i64, i64>>(&mut bytes).unwrap_err();
    assert_eq!(*err.error(), ErrorType::InvalidNumber);
    assert_eq!(err.index(), 7, "position of the \"01\" key quote: {err:?}");
}

#[test]
fn failed_parse_publishes_no_map_and_retry_is_isolated() {
    // 1. Stateless retry: the failing input yields only an Err (no map value),
    //    and the corrected document parses on the next call.
    let bad = format!(r#"{{"1":1,"{}":2}}"#, k_oob_positive());
    let mut bad_bytes = bad.as_bytes().to_vec();
    assert!(from_slice::<BTreeMap<u128, i64>>(&mut bad_bytes).is_err());

    let corrected = format!(r#"{{"1":1,"{K_BEYOND_64}":2}}"#);
    let mut good_bytes = corrected.as_bytes().to_vec();
    let map: BTreeMap<u128, i64> = from_slice(&mut good_bytes).expect("corrected retry");
    assert_eq!(map[&1], 1);
    assert_eq!(map[&K_BEYOND_64.parse::<u128>().unwrap()], 2);

    // 2. The stateful chunk stream never publishes a table on failure; after
    //    reset it accepts the corrected document and then an unrelated next doc.
    let mut stream = KeyTableStream::new(KeyBound::Precise128);
    stream.push(&bad.as_bytes()[..17]);
    stream.push(&bad.as_bytes()[17..]);
    assert!(stream.finish().is_err());
    stream.reset();

    for chunk in corrected.as_bytes().chunks(3) {
        stream.push(chunk);
    }
    let table = stream.finish().expect("stream retry after reset");
    assert_eq!(table.len(), 2);

    stream.reset();
    stream.push(br#"{"totally":"different","doc":[1,2,3]}"#);
    let next = stream.finish().expect("next document isolated");
    assert_eq!(
        next.records()
            .iter()
            .map(|r| r.key.as_str())
            .collect::<Vec<_>>(),
        vec!["totally", "doc"]
    );

    // 3. Reusable parser buffers carry no state across a failed parse, a
    //    corrected retry and a following document.
    let mut buffers = Buffers::new(256);
    let mut bad_bytes = bad.as_bytes().to_vec();
    assert!(from_slice_with_buffers::<BTreeMap<u128, i64>>(&mut bad_bytes, &mut buffers).is_err());
    let mut good_bytes = corrected.as_bytes().to_vec();
    let map: BTreeMap<u128, i64> =
        from_slice_with_buffers(&mut good_bytes, &mut buffers).expect("buffered retry");
    assert_eq!(map.len(), 2);

    let mut next_bytes = br#"{"x":1,"y":2}"#.to_vec();
    let next_map: BTreeMap<String, i64> =
        from_slice_with_buffers(&mut next_bytes, &mut buffers).expect("next doc with buffers");
    assert_eq!(
        next_map,
        BTreeMap::from([("x".to_string(), 1), ("y".to_string(), 2)])
    );
}

#[test]
fn existing_small_integer_key_mappings_and_order_unchanged() {
    // Canonical small unsigned integer keys keep mapping to u8.
    let unsigned_doc = br#"{"0":0,"1":1,"127":127,"255":255}"#.to_vec();
    let mut bytes = unsigned_doc.clone();
    let u8map: HashMap<u8, u8> = from_slice(&mut bytes).expect("HashMap<u8,u8>");
    assert_eq!(u8map[&0], 0);
    assert_eq!(u8map[&1], 1);
    assert_eq!(u8map[&127], 127);
    assert_eq!(u8map[&255], 255);

    // Signed small keys map to i8, including the negative extreme.
    let signed_doc = br#"{"-7":-7,"127":127,"-128":-128}"#.to_vec();
    let mut bytes = signed_doc.clone();
    let i8map: BTreeMap<i8, i8> = from_slice(&mut bytes).expect("BTreeMap<i8,i8>");
    assert_eq!(i8map[&-7], -7);
    assert_eq!(i8map[&127], 127);
    assert_eq!(i8map[&-128], -128);

    // Document order is unchanged for a small object mixing integer and string keys.
    let doc = br#"{"first":1,"2":2,"third":3,"0":0}"#.to_vec();
    assert_eq!(keys_of_tape(&doc), vec!["first", "2", "third", "0"]);
    assert_eq!(keys_of_owned(&doc), vec!["first", "2", "third", "0"]);
    assert_eq!(keys_of_borrowed(&doc), vec!["first", "2", "third", "0"]);

    // Non-canonical numeric-looking keys remain ordinary string keys.
    let mut bytes = br#"{"01":2,"-0":3}"#.to_vec();
    let strings: BTreeMap<String, i64> = from_slice(&mut bytes).expect("string keys");
    assert_eq!(strings["01"], 2);
    assert_eq!(strings["-0"], 3);
}
