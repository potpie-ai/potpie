//! Connectors: what each outside provider can do, and how its data becomes
//! import candidates.
//!
//! **Owns:** connector capabilities, the mapping of provider requests and
//! responses, the intake of verified events, stable source identities and
//! typed import candidates or explicit skips.
//!
//! **May depend on:** `potpie-core`.
//!
//! **Must never touch:** a public listener, secret storage, the choice of tenant
//! or pot, approvals, engine calls or database writes. A connector starts from
//! an envelope that its host has already verified, and its host submits the
//! candidates to the engine.
//!
//! No connector is ported yet. The Python package `potpie/integrations` and the
//! Event Ledger still do this work.

#![forbid(unsafe_code)]
