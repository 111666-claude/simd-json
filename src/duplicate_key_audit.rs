//! Duplicate-key audit entry point.
//!
//! This module is a naming alias for [`crate::audit`], which contains the
//! position-aware duplicate-key conflict report and the transactional
//! [`crate::audit::DuplicateKeyAuditor`] cache.
//!
//! ```
//! use simd_json::duplicate_key_audit::audit_duplicate_keys;
//!
//! let report = audit_duplicate_keys(br#"{"a":1,"a":2}"#).unwrap();
//! assert_eq!(report.conflicts[0].positions(), vec![1, 7]);
//! ```

pub use crate::audit::*;
