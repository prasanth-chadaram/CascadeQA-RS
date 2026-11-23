//! Ledger integrity check. Exit 0 = chain intact, 1 = tampering or corruption.

use anyhow::Result;
use cascadeqa::ledger::{AuditLedger, ensure_exists};
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "cascadeqa-verify", about = "Verify the CascadeQA append-only audit hash chain")]
struct Args {
    #[arg(default_value = "audit_ledger.db")]
    ledger: PathBuf,
    #[arg(long)]
    json: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure_exists(&args.ledger)?;
    let ledger = AuditLedger::open(&args.ledger)?;
    let report = ledger.verify()?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "ok": report.ok(),
            "blocks": report.blocks,
            "first_ts": report.first_ts,
            "last_ts": report.last_ts,
            "head_hash": report.head_hash,
            "errors": report.errors,
        }))?);
    } else {
        println!("Audit ledger: {}", args.ledger.display());
        println!("  Blocks ......... {}", report.blocks);
        println!("  First event .... {:?}", report.first_ts);
        println!("  Last event ..... {:?}", report.last_ts);
        println!("  Head hash ...... {}", report.head_hash);
        if report.ok() {
            println!("  Chain .......... OK");
        } else {
            println!("  Chain .......... FAILED");
            for e in &report.errors {
                println!("    ! {}", e);
            }
        }
    }

    if report.ok() {
        Ok(())
    } else {
        std::process::exit(1);
    }
}
