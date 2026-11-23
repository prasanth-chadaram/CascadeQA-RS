//! Shared value types for the three-stage cascade.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Final disposition stored in the audit ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Decision {
    Pass,
    Review,
    Reject,
}

impl Decision {
    pub fn as_str(self) -> &'static str {
        match self {
            Decision::Pass => "PASS",
            Decision::Review => "REVIEW",
            Decision::Reject => "REJECT",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verdict(severity: &str) -> VlmVerdict {
        VlmVerdict {
            defect_type: "scratch".into(),
            severity: severity.into(),
            probable_root_cause: "tool wear".into(),
            recommended_action: "inspect tool".into(),
        }
    }

    #[test]
    fn controlled_vocabulary_is_enforced() {
        assert!(verdict("critical").validate().is_ok());
        assert!(verdict("catastrophic").validate().is_err());
    }

    #[test]
    fn extra_keys_are_rejected() {
        let json = r#"{"defect_type":"x","severity":"minor","probable_root_cause":"y","recommended_action":"z","extra":1}"#;
        assert!(serde_json::from_str::<VlmVerdict>(json).is_err());
    }

    #[test]
    fn severity_is_not_accepted_as_defect_type() {
        let mut v = verdict("critical");
        v.defect_type = "critical".into();
        assert!(v.validate().is_err());
    }
}

/// Stage 2 contract. `deny_unknown_fields` makes extra VLM commentary a hard
/// failure: this record is compliance-relevant, so fail closed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct VlmVerdict {
    pub defect_type: String,
    pub severity: String,
    pub probable_root_cause: String,
    pub recommended_action: String,
}

impl VlmVerdict {
    /// Enforce the controlled vocabulary expected by the downstream MES.
    pub fn validate(&self) -> Result<()> {
        const SEVERITIES: [&str; 4] = ["none", "minor", "major", "critical"];
        let severity = self.severity.trim().to_ascii_lowercase();
        if !SEVERITIES.contains(&severity.as_str()) {
            bail!(
                "VLM severity '{}' outside controlled vocabulary {:?}",
                self.severity,
                SEVERITIES
            );
        }
        if self.defect_type.trim().is_empty() {
            bail!("VLM defect_type is empty");
        }
        if severity != "none" && SEVERITIES.contains(&self.defect_type.trim().to_ascii_lowercase().as_str()) {
            bail!("VLM defect_type names a severity ('{}'), not a defect", self.defect_type);
        }
        if severity != "none" && self.probable_root_cause.trim().is_empty() {
            bail!("VLM probable_root_cause is empty for a real defect");
        }
        if self.recommended_action.trim().is_empty() {
            bail!("VLM recommended_action is empty");
        }
        Ok(())
    }
}

/// Result of Stage 1. Latency is measured inside the gatekeeper (preprocess +
/// ONNX Runtime call) so the dashboard number is the real hot-path cost.
#[derive(Debug, Clone)]
pub struct GateResult {
    /// Defect probability in [0, 1] after softmax/sigmoid (or mock equivalent).
    pub score: f32,
    /// True when |score - 0.5| <= borderline_band: the classifier is unsure.
    pub borderline: bool,
    /// Bounding box in original-image pixel coordinates, when detector mode
    /// is enabled; otherwise None and the full image is used as the ROI.
    pub bbox: Option<[f32; 4]>,
    pub latency_ms: f64,
}
