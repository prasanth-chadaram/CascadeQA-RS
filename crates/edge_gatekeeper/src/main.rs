//! CascadeQA inspection binary. See README.md for build and run commands.

use anyhow::{Context, Result, bail};
use cascadeqa::config::{Config, VlmBackend};
use cascadeqa::gatekeeper::{Gatekeeper, crop_roi};
use cascadeqa::ledger::AuditLedger;
use cascadeqa::metrics::Metrics;
use cascadeqa::types::Decision;
use cascadeqa::vlm::{VlmClient, decide};
use chrono::{SecondsFormat, Utc};
use clap::Parser;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

struct EventOutput {
    plain: String,
    json: serde_json::Value,
}

#[derive(Parser, Debug)]
#[command(name = "cascadeqa", version, about = "Three-stage offline quality inspection cascade")]
struct Cli {
    /// JSON config file merged over built-in defaults
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    input: Option<PathBuf>,
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    mock_onnx: bool,
    /// Backend: "mock", "llama", or a direct base URL such as
    /// http://127.0.0.1:8080 (the llama-server root; /v1/chat/completions is appended)
    #[arg(long)]
    vlm: Option<String>,
    #[arg(long)]
    endpoint: Option<String>,
    #[arg(long)]
    ledger: Option<PathBuf>,
    #[arg(long)]
    threshold: Option<f32>,
    #[arg(long)]
    watch: bool,
    #[arg(long, default_value_t = 250)]
    poll_ms: u64,
    #[arg(long)]
    dashboard_every: Option<u64>,
    /// Emit one machine-readable JSON line per inspection
    #[arg(long)]
    json: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut cfg = Config::load(cli.config.as_deref())?;
    apply_overrides(&mut cfg, &cli);

    std::fs::create_dir_all(&cfg.input_dir)?;
    let mut gate = Gatekeeper::new(cfg.clone())?;
    let vlm = VlmClient::new(&cfg)?;
    let mut ledger = AuditLedger::open(&cfg.ledger_path)?;
    let mut metrics = Metrics::new();

    let model_bytes = cfg
        .model_path
        .as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0);

    eprintln!(
        "CascadeQA-RS: stage1={} stage2={} ledger={}",
        if cfg.mock_onnx { "mock" } else { "onnx" },
        match cfg.vlm_backend {
            VlmBackend::Mock { .. } => "mock",
            VlmBackend::LlamaServer { .. } => "llama-server",
        },
        cfg.ledger_path.display()
    );

    let mut processed: HashSet<PathBuf> = HashSet::new();
    let mut since_dashboard = 0u64;

    loop {
        let mut files = Vec::new();
        collect_images(&cfg.input_dir, &mut files)?;
        for path in files {
            if processed.contains(&path) {
                continue;
            }
            let event = inspect_one(&path, &mut gate, &vlm, &mut ledger, &mut metrics, &cfg)?;
            processed.insert(path);
            if cli.json {
                println!("{}", serde_json::to_string(&event.json)?);
            } else {
                println!("{}", event.plain);
            }
            since_dashboard += 1;
            if !cli.json && since_dashboard >= cfg.dashboard_every {
                metrics.print_live();
                since_dashboard = 0;
            }
        }

        if !cfg.watch {
            break;
        }
        std::thread::sleep(Duration::from_millis(cfg.poll_ms));
    }

    if !cli.json {
        metrics.print_summary(ledger.block_count()?, model_bytes);
        let report = ledger.verify()?;
        if report.ok() {
            println!(
                "verify-chain: OK  ({} blocks, head {})",
                report.blocks,
                &report.head_hash[..16]
            );
        } else {
            println!("verify-chain: FAILED");
            for e in &report.errors {
                println!("  ! {}", e);
            }
            bail!("audit ledger integrity check failed");
        }
    }
    Ok(())
}

fn apply_overrides(cfg: &mut Config, cli: &Cli) {
    if let Some(p) = &cli.input { cfg.input_dir = p.clone(); }
    if let Some(p) = &cli.model { cfg.model_path = Some(p.clone()); }
    if cli.mock_onnx { cfg.mock_onnx = true; }
    if let Some(t) = &cli.threshold { cfg.defect_threshold = *t; }
    if let Some(l) = &cli.ledger { cfg.ledger_path = l.clone(); }
    if cli.watch { cfg.watch = true; }
    cfg.poll_ms = cli.poll_ms;
    if let Some(n) = cli.dashboard_every { cfg.dashboard_every = n; }
    let endpoint = cli.endpoint.clone().unwrap_or_else(|| "http://127.0.0.1:8080/v1/chat/completions".into());
    match cli.vlm.as_deref() {
        Some("mock") => cfg.vlm_backend = VlmBackend::Mock { seed: 42 },
        Some("llama") => {
            cfg.vlm_backend = VlmBackend::LlamaServer { endpoint, model_alias: None };
        }
        Some(url) if url.starts_with("http://") || url.starts_with("https://") => {
            // Accept a base URL and append the chat-completions path.
            let base = url.trim_end_matches('/').to_string();
            let endpoint = if base.ends_with("/v1/chat/completions") {
                base
            } else {
                format!("{}/v1/chat/completions", base)
            };
            cfg.vlm_backend = VlmBackend::LlamaServer { endpoint, model_alias: None };
        }
        _ => {}
    }
    if cfg.mock_onnx && cfg.model_path.is_none() {
        cfg.model_path = None;
    }
}

fn is_image(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(),
        Some("png") | Some("jpg") | Some("jpeg") | Some("bmp")
    )
}

fn collect_images(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return Ok(()),
    };
    for entry in entries {
        let p = entry?.path();
        if p.is_dir() {
            collect_images(&p, out)?;
        } else if is_image(&p) {
            out.push(p);
        }
    }
    out.sort();
    Ok(())
}

/// One full inspection through the cascade. Returns a human line plus a
/// machine-readable record; the chain itself lives in SQLite.
fn inspect_one(
    path: &Path,
    gate: &mut Gatekeeper,
    vlm: &VlmClient,
    ledger: &mut AuditLedger,
    metrics: &mut Metrics,
    cfg: &Config,
) -> Result<EventOutput> {
    let t_start = Instant::now();
    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let sha = hex::encode(Sha256::digest(&raw));
    let img = image::load_from_memory(&raw).with_context(|| format!("decoding {}", path.display()))?;

    let gate_result = gate.inspect(&img, &raw)?;
    let trigger = cfg.should_trigger_vlm(gate_result.score);

    let (decision, stage2_json, s2_ms) = if trigger {
        let roi = crop_roi(&img, gate_result.bbox, cfg.roi_max_side);
        let (verdict, ms) = vlm
            .triage(&roi)
            .with_context(|| format!("VLM triage failed for {}", path.display()))?;
        let decision = decide(&verdict, gate_result.score, cfg.defect_threshold);
        let json = serde_json::to_string(&verdict)?;
        (decision, json, ms)
    } else {
        (Decision::Pass, String::new(), 0.0)
    };

    let ts = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
    let ledger_hash = ledger.append(
        &ts,
        &sha,
        gate_result.score,
        decision.as_str(),
        &stage2_json,
    )?;

    let e2e_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    if trigger {
        metrics.record_trigger(
            gate_result.latency_ms,
            s2_ms,
            e2e_ms,
            decision == Decision::Reject,
            decision == Decision::Review,
        );
    } else {
        metrics.record_bypass(gate_result.latency_ms);
    }

    let verdict_summary = if stage2_json.is_empty() {
        "bypass".to_string()
    } else {
        stage2_json.chars().take(90).collect()
    };
    let line = format!(
        "{} score={:.3} s1={:.2}ms s2={:.2}ms {} {}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
        gate_result.score,
        gate_result.latency_ms,
        s2_ms,
        decision.as_str(),
        verdict_summary
    );
    metrics.push_recent(line.clone());
    let verdict_value: serde_json::Value = if stage2_json.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::from_str(&stage2_json)?
    };
    let json = serde_json::json!({
        "path": path.to_string_lossy(),
        "ts_utc": ts,
        "image_sha256": sha,
        "stage1_score": gate_result.score,
        "borderline": gate_result.borderline,
        "vlm_dispatched": trigger,
        "stage1_ms": gate_result.latency_ms,
        "stage2_ms": s2_ms,
        "decision": decision.as_str(),
        "vlm_verdict": verdict_value,
        "ledger_hash": ledger_hash,
    });
    Ok(EventOutput { plain: line, json })
}
