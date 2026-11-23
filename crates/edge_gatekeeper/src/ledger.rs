//! Stage 3: append-only SQLite audit ledger.
//!
//! Chain invariant:
//!   H_n = SHA256(seq | ts | image_sha256 | score | decision | vlm_json | H_n-1)
//!
//! SQL triggers block UPDATE/DELETE; the hash chain exposes offline edits.
//! This is tamper-evident, not tamper-proof: an attacker with file access can
//! recompute the chain. Real deployments should sign the head hash or mirror
//! it to WORM storage.

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};
use std::path::Path;

const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

pub struct AuditLedger {
    conn: Connection,
}

#[derive(Debug, Clone)]
pub struct ChainReport {
    pub blocks: usize,
    pub first_ts: Option<String>,
    pub last_ts: Option<String>,
    pub head_hash: String,
    pub errors: Vec<String>,
}

impl ChainReport {
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }
}

impl AuditLedger {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("opening ledger {}", path.display()))?;
        // FULL sync: each committed block must survive a power loss on the
        // edge box. WAL keeps concurrent readers (the verify CLI) non-blocking.
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=FULL;
             PRAGMA foreign_keys=ON;
             CREATE TABLE IF NOT EXISTS events (
                 seq          INTEGER PRIMARY KEY AUTOINCREMENT,
                 ts_utc       TEXT    NOT NULL,
                 image_sha256 TEXT    NOT NULL,
                 stage1_score REAL    NOT NULL,
                 decision     TEXT    NOT NULL,
                 stage2_json  TEXT    NOT NULL,
                 prev_hash    TEXT    NOT NULL,
                 hash         TEXT    NOT NULL
             );
             CREATE TRIGGER IF NOT EXISTS ledger_no_update
                 BEFORE UPDATE ON events BEGIN
                 SELECT RAISE(ABORT, 'audit ledger is append-only');
             END;
             CREATE TRIGGER IF NOT EXISTS ledger_no_delete
                 BEFORE DELETE ON events BEGIN
                 SELECT RAISE(ABORT, 'audit ledger is append-only');
             END;",
        )?;
        Ok(Self { conn })
    }

    /// Append one block atomically: read head, compute hash, insert, commit.
    pub fn append(
        &mut self,
        ts_utc: &str,
        image_sha256: &str,
        stage1_score: f32,
        decision: &str,
        stage2_json: &str,
    ) -> Result<String> {
        let tx = self.conn.transaction()?;
        let prev_hash: String = tx
            .query_row("SELECT hash FROM events ORDER BY seq DESC LIMIT 1", [], |r| r.get(0))
            .optional()?
            .unwrap_or_else(|| GENESIS.to_string());
        let seq: i64 = tx.query_row("SELECT COALESCE(MAX(seq), 0) + 1 FROM events", [], |r| r.get(0))?;

        let hash = block_hash(
            seq,
            ts_utc,
            image_sha256,
            stage1_score,
            decision,
            stage2_json,
            &prev_hash,
        );

        tx.execute(
            "INSERT INTO events (seq, ts_utc, image_sha256, stage1_score, decision, stage2_json, prev_hash, hash)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![seq, ts_utc, image_sha256, stage1_score, decision, stage2_json, prev_hash, hash],
        )?;
        tx.commit()?;
        Ok(hash)
    }

    pub fn block_count(&self) -> Result<usize> {
        Ok(self.conn.query_row("SELECT COUNT(*) FROM events", [], |r| r.get(0))?)
    }

    /// Full chain verification: schema continuity + every hash link.
    pub fn verify(&self) -> Result<ChainReport> {
        let mut stmt = self.conn.prepare(
            "SELECT seq, ts_utc, image_sha256, stage1_score, decision, stage2_json, prev_hash, hash
             FROM events ORDER BY seq ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, f64>(3)? as f32,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
                r.get::<_, String>(7)?,
            ))
        })?;

        let mut report = ChainReport {
            blocks: 0,
            first_ts: None,
            last_ts: None,
            head_hash: GENESIS.to_string(),
            errors: Vec::new(),
        };
        let mut expected_prev = GENESIS.to_string();
        let mut expected_seq: i64 = 1;

        for row in rows {
            let (seq, ts, sha, score, decision, vlm_json, prev, hash) = row?;
            report.blocks += 1;
            if report.first_ts.is_none() {
                report.first_ts = Some(ts.clone());
            }
            report.last_ts = Some(ts.clone());

            if seq != expected_seq {
                report.errors.push(format!("seq gap/order: expected {}, got {}", expected_seq, seq));
            }
            if prev != expected_prev {
                report
                    .errors
                    .push(format!("block {}: prev_hash break (expected {}, got {})", seq, expected_prev, prev));
            }
            let recomputed = block_hash(seq, &ts, &sha, score, &decision, &vlm_json, &prev);
            if recomputed != hash {
                report.errors.push(format!(
                    "block {}: hash mismatch (stored {}, recomputed {})",
                    seq, hash, recomputed
                ));
            }
            expected_prev = hash.clone();
            expected_seq += 1;
            report.head_hash = hash;
        }

        if report.blocks == 0 {
            report.errors.push("ledger is empty".into());
        }
        Ok(report)
    }
}

/// Canonical serialization used for both append and verify. Formatting the
/// score to 6 decimals avoids float text drift between runs/versions.
fn block_hash(
    seq: i64,
    ts: &str,
    sha: &str,
    score: f32,
    decision: &str,
    vlm_json: &str,
    prev_hash: &str,
) -> String {
    let preimage = format!(
        "{}|{}|{}|{:.6}|{}|{}|{}",
        seq, ts, sha, score, decision, vlm_json, prev_hash
    );
    hex::encode(Sha256::digest(preimage.as_bytes()))
}

/// Guard for `verify-chain`: refuse to silently create an empty ledger.
pub fn ensure_exists(path: &Path) -> Result<()> {
    if !path.exists() {
        bail!("ledger {} does not exist", path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db() -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "cqa_ledger_{}_{}.db",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ))
    }

    #[test]
    fn chain_appends_and_detects_tampering() {
        let path = temp_db();
        let mut ledger = AuditLedger::open(&path).unwrap();
        let h1 = ledger.append("2026-01-01T00:00:00Z", "aa", 0.1, "PASS", "").unwrap();
        let h2 = ledger.append("2026-01-01T00:00:01Z", "bb", 0.9, "REJECT", "{}").unwrap();
        assert_ne!(h1, h2);
        assert!(ledger.verify().unwrap().ok());

        // Simulate an attacker who dropped the triggers and edited a row.
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("DROP TRIGGER ledger_no_update; DROP TRIGGER ledger_no_delete;").unwrap();
        conn.execute("UPDATE events SET stage1_score = 0.5 WHERE seq = 1", []).unwrap();
        drop(conn);

        let report = AuditLedger::open(&path).unwrap().verify().unwrap();
        assert!(!report.ok());
        assert!(report.errors.iter().any(|e| e.contains("hash mismatch")));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn sql_update_is_blocked_by_trigger() {
        let path = temp_db();
        let mut ledger = AuditLedger::open(&path).unwrap();
        ledger.append("2026-01-01T00:00:00Z", "aa", 0.1, "PASS", "").unwrap();
        assert!(ledger
            .conn
            .execute("UPDATE events SET decision = 'REJECT'", [])
            .is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
