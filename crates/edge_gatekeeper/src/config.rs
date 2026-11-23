//! Config and JSON overrides. Defaults use two ORT intra-op threads so the
//! remaining cores can host llama-server.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VlmBackend {
    /// llama-server exposing an OpenAI-compatible /v1/chat/completions route.
    LlamaServer {
        endpoint: String,
        /// Optional `model` field in the request (harmless for most servers).
        model_alias: Option<String>,
    },
    /// Deterministic, allocation-light mock. No network, no GPU, <2 GB RAM.
    Mock { seed: u64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub input_dir: PathBuf,
    pub model_path: Option<PathBuf>,
    /// Skip ONNX entirely and derive a reproducible score from image bytes.
    /// Useful for exercising the cascade on a laptop before flashing the edge box.
    pub mock_onnx: bool,
    /// Detector mode parses [x1,y1,x2,y2,conf,cls] output; classifier mode
    /// parses a 2-element logit vector and takes softmax.
    pub detector_mode: bool,

    pub input_size: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub defect_class_index: usize,

    /// Score >= defect_threshold => definite defect => dispatch to VLM.
    pub defect_threshold: f32,
    /// |score - 0.5| <= borderline_band => low-confidence => also dispatch.
    /// Effective trigger = (score >= defect_threshold) || borderline.
    pub borderline_band: f32,

    pub vlm_backend: VlmBackend,
    pub vlm_timeout_ms: u64,
    pub vlm_max_tokens: u32,
    pub roi_max_side: u32,

    pub ledger_path: PathBuf,
    pub watch: bool,
    pub poll_ms: u64,
    pub dashboard_every: u64,
    pub threads: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            input_dir: PathBuf::from("incoming"),
            model_path: None,
            mock_onnx: false,
            detector_mode: false,
            input_size: 224,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            defect_class_index: 1,
            defect_threshold: 0.60,
            borderline_band: 0.12,
            vlm_backend: VlmBackend::Mock { seed: 42 },
            vlm_timeout_ms: 30_000,
            vlm_max_tokens: 256,
            roi_max_side: 384,
            ledger_path: PathBuf::from("audit_ledger.db"),
            watch: false,
            poll_ms: 250,
            dashboard_every: 50,
            threads: 2,
        }
    }
}

impl Config {
    /// Load JSON defaults, deep-merging over the built-in defaults so a config
    /// file only needs to mention the fields it overrides.
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let base = serde_json::to_value(Self::default())?;
        let merged = match path {
            None => base,
            Some(p) => {
                let text = std::fs::read_to_string(p)
                    .with_context(|| format!("reading config {}", p.display()))?;
                let override_value: serde_json::Value = serde_json::from_str(&text)
                    .with_context(|| format!("parsing config {}", p.display()))?;
                deep_merge(base, override_value)
            }
        };
        serde_json::from_value(merged).context("deserializing merged configuration")
    }

    /// True when Stage 1 must hand this frame to Stage 2.
    pub fn should_trigger_vlm(&self, score: f32) -> bool {
        let borderline = (score - 0.5).abs() <= self.borderline_band;
        score >= self.defect_threshold || borderline
    }
}

/// Recursive JSON object merge; scalars from `over` win.
fn deep_merge(base: serde_json::Value, over: serde_json::Value) -> serde_json::Value {
    match (base, over) {
        (serde_json::Value::Object(mut b), serde_json::Value::Object(o)) => {
            for (k, v) in o {
                let previous = b.remove(&k);
                let merged = match previous {
                    Some(old) => deep_merge(old, v),
                    None => v,
                };
                b.insert(k, merged);
            }
            serde_json::Value::Object(b)
        }
        (_, over) => over,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_override_merges_over_defaults() {
        let path = std::env::temp_dir().join(format!("cqa_cfg_{}.json", std::process::id()));
        std::fs::write(&path, r#"{"defect_threshold": 0.42}"#).unwrap();
        let cfg = Config::load(Some(&path)).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(cfg.defect_threshold, 0.42);
        // Untouched fields keep their defaults.
        assert_eq!(cfg.input_size, 224);
        assert_eq!(cfg.borderline_band, 0.12);
    }

    #[test]
    fn trigger_is_threshold_or_borderline() {
        let cfg = Config::default();
        assert!(!cfg.should_trigger_vlm(0.10));   // clear pass
        assert!(cfg.should_trigger_vlm(0.50));    // borderline
        assert!(cfg.should_trigger_vlm(0.90));    // clear defect
        assert!(!cfg.should_trigger_vlm(0.30));   // outside both bands
    }
}
