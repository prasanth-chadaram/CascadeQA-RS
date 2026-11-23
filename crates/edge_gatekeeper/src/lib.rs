//! Shared pipeline for both binaries. One image: SHA-256, Stage-1 score,
//! optional Stage-2 verdict, then a ledger block and a metrics update.

pub mod config;
pub mod gatekeeper;
pub mod ledger;
pub mod metrics;
pub mod types;
pub mod vlm;
