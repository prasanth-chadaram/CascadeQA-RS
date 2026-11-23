//! Stage 2: local VLM triage, called only for frames Stage 1 could not clear.
//! Two backends return the same strict `VlmVerdict`: llama-server over
//! `/v1/chat/completions` with a base64 ROI, and a deterministic mock for
//! tests without a server.

use crate::config::{Config, VlmBackend};
use crate::types::VlmVerdict;
use anyhow::{Context, Result};
use base64::Engine;
use image::{DynamicImage, ImageFormat};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::io::Cursor;
use std::time::{Duration, Instant};

pub struct VlmClient {
    backend: VlmBackend,
    agent: ureq::Agent,
    max_tokens: u32,
}

impl VlmClient {
    pub fn new(cfg: &Config) -> Result<Self> {
        let agent = ureq::config::Config::builder()
            .timeout_global(Some(Duration::from_millis(cfg.vlm_timeout_ms)))
            .build()
            .new_agent();
        Ok(Self {
            backend: cfg.vlm_backend.clone(),
            agent,
            max_tokens: cfg.vlm_max_tokens,
        })
    }

    /// Returns the verdict and the wall-clock dispatch latency in ms.
    pub fn triage(&self, roi: &DynamicImage) -> Result<(VlmVerdict, f64)> {
        // Encode once, outside the timed backend call, so both modes pay the
        // same realistic preprocessing cost.
        let mut png = Vec::with_capacity(64 * 1024);
        roi.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)?;

        let t0 = Instant::now();
        let verdict = match &self.backend {
            VlmBackend::Mock { seed } => mock_verdict(&png, *seed)?,
            VlmBackend::LlamaServer { endpoint, model_alias } => {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
                self.llama_triage(endpoint, model_alias.as_deref(), &b64)?
            }
        };
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((verdict, latency_ms))
    }

    fn llama_triage(&self, endpoint: &str, model_alias: Option<&str>, b64: &str) -> Result<VlmVerdict> {
        let system = "You are an industrial magnetic-tile quality inspector. \
            Respond with ONLY one JSON object, no markdown and no commentary. \
            Exactly four keys: defect_type, severity, probable_root_cause, recommended_action. \
            defect_type MUST be a short defect noun: blowhole, crack, break, fray, uneven, \
            scratch, porosity, contamination, dent, or none. Never put a severity word in defect_type. \
            severity MUST be exactly one of: none, minor, major, critical.";
        let user = "Look at the magnetic tile crop. Name the surface defect you see, then rate it. \
            Return only the JSON object.";

        let mut payload = json!({
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": [
                    { "type": "text", "text": user },
                    { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{}", b64) } }
                ]}
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens
        });
        if let Some(alias) = model_alias {
            payload["model"] = json!(alias);
        }
        // llama.cpp understands response_format; some forks reject it. Try the
        // strict form first, then fall back to a plain completion.
        payload["response_format"] = json!({ "type": "json_object" });

        let text = match self.post_payload(endpoint, &payload) {
            Ok(t) => t,
            Err(first_err) => {
                let mut relaxed = payload.clone();
                relaxed.as_object_mut().context("payload is an object")?.remove("response_format");
                self.post_payload(endpoint, &relaxed)
                    .with_context(|| format!("strict request failed ({}); relaxed retry also failed", first_err))?
            }
        };

        let raw_json = extract_json_object(&text)
            .context("VLM returned no JSON object")?;
        // SmolVLM emits leading spaces in keys (`" probable_root_cause"`);
        // normalize key spelling before the strict schema check.
        let normalized = normalize_keys(raw_json)?;
        let verdict: VlmVerdict = serde_json::from_str(&normalized)
            .with_context(|| format!("VLM JSON failed strict schema: {}", raw_json))?;
        verdict.validate()?;
        Ok(verdict)
    }

    fn post_payload(&self, endpoint: &str, payload: &Value) -> Result<String> {
        let mut response = self
            .agent
            .post(endpoint)
            .send_json(payload)
            .with_context(|| format!("POST {} failed", endpoint))?;
        let body = response
            .body_mut()
            .read_to_string()
            .context("reading VLM response body")?;
        let parsed: Value = serde_json::from_str(&body).context("VLM response is not JSON")?;
        let content = parsed["choices"][0]["message"]["content"]
            .as_str()
            .context("missing choices[0].message.content in VLM response")?;
        Ok(content.to_string())
    }
}

/// Trim and lowercase top-level JSON keys before strict deserialization.
fn normalize_keys(raw: &str) -> Result<String> {
    let mut value: Value = serde_json::from_str(raw).context("VLM JSON is malformed")?;
    if let Some(obj) = value.as_object_mut() {
        let cleaned: Map<String, Value> = obj
            .iter()
            .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.clone()))
            .collect();
        *obj = cleaned;
    }
    Ok(serde_json::to_string(&value)?)
}

/// Find the first balanced `{...}` block. Small VLMs sometimes wrap JSON in a
/// sentence; this lets us recover without weakening the schema check itself.
fn extract_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, ch) in s[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let end = start + i + ch.len_utf8();
                    return Some(&s[start..end]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Deterministic mock verdict. The octets of the cropped ROI drive both the
/// defect class and severity, so a fixed input folder produces a reproducible
/// ledger. `seed` lets you shift the distribution without recompiling.
fn mock_verdict(png: &[u8], seed: u64) -> Result<VlmVerdict> {
    let mut h = Sha256::digest(png).to_vec();
    h.extend_from_slice(&seed.to_le_bytes());
    let digest = Sha256::digest(&h);
    let pick = digest[0] as usize % 5;

    let (defect_type, severity, cause, action) = match pick {
        0 => (
            "surface_scratch",
            "minor",
            "Abrasive transfer from worn conveyor guide",
            "Inspect guide wear; polish part or scrap if depth exceeds 0.05 mm",
        ),
        1 => (
            "porosity",
            "major",
            "Trapped gas from inconsistent casting pour temperature",
            "Quarantine lot; review pour temperature log and re-run X-ray sample",
        ),
        2 => (
            "micro_crack",
            "critical",
            "Thermal stress from rapid cooling after sintering",
            "Stop line; reject part and escalate to process engineering",
        ),
        3 => (
            "contamination",
            "minor",
            "Residual machining coolant on part surface",
            "Re-clean with IPA and re-inspect before packaging",
        ),
        _ => (
            "none",
            "none",
            "No actionable anomaly; Stage 1 borderline frame",
            "Log for trend analysis; no physical action required",
        ),
    };

    let verdict = VlmVerdict {
        defect_type: defect_type.into(),
        severity: severity.into(),
        probable_root_cause: cause.into(),
        recommended_action: action.into(),
    };
    verdict.validate()?;
    Ok(verdict)
}

/// Map the VLM explanation to a line disposition. A VLM "none" on a frame the
/// gatekeeper flagged as a definite defect is a disagreement, which we route
/// to human review rather than silently passing.
pub fn decide(verdict: &VlmVerdict, gate_score: f32, defect_threshold: f32) -> crate::types::Decision {
    use crate::types::Decision;
    match verdict.severity.to_ascii_lowercase().as_str() {
        "critical" => Decision::Reject,
        "major" | "minor" => Decision::Review,
        "none" if gate_score >= defect_threshold => Decision::Review,
        _ => Decision::Pass,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_balanced_json_from_chatty_output() {
        let text = "Sure! {\"a\":{\"b\":1}, \"s\":\"}\"} hope this helps";
        let obj = extract_json_object(text).unwrap();
        let value: Value = serde_json::from_str(obj).unwrap();
        assert_eq!(value["a"]["b"], 1);
    }

    #[test]
    fn normalizes_smolvlm_spaced_keys() {
        let raw = "{\"defect_type\":\"crack\",\"severity\":\"major\", \
                   \" probable_root_cause\":\"wear\",\" recommended_action\":\"scrap\"}";
        let clean = normalize_keys(raw).unwrap();
        let v: VlmVerdict = serde_json::from_str(&clean).unwrap();
        assert_eq!(v.probable_root_cause, "wear");
        assert_eq!(v.recommended_action, "scrap");
    }
}
