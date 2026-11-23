//! Stage 1: resize, one ORT call, softmax, threshold.
//!
//! The `ort::Session` is built once and reused; creating it per frame would
//! repeat graph optimization and blow the latency budget. Input tensors wrap
//! Rust-owned ndarray buffers (ORT borrows them for the duration of `run`),
//! outputs stay in ORT's arena and only the two logits are copied out.

use crate::config::Config;
use crate::types::GateResult;
use anyhow::{Context, Result, bail};
use image::{DynamicImage, GenericImageView, imageops::FilterType};
use ndarray::Array4;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use sha2::{Digest, Sha256};
use std::time::Instant;

pub struct Gatekeeper {
    session: Option<Session>,
    cfg: Config,
}

impl Gatekeeper {
    pub fn new(cfg: Config) -> Result<Self> {
        let session = if cfg.mock_onnx {
            None
        } else {
            let model = cfg
                .model_path
                .as_ref()
                .context("model_path is required unless --mock-onnx is set")?;

            // ort allows exactly one Environment per process. Telemetry is off
            // because this box never touches the network by design.
            let env = ort::init().with_name("cascadeqa-gate").with_telemetry(false).build()?;

            // Builder errors carry a non-Send SessionBuilder; stringify at this boundary.
            let session = Session::builder(&env)
                .map_err(|e| anyhow::anyhow!("{}", e))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow::anyhow!("{}", e))?
                .with_intra_threads(cfg.threads)
                .map_err(|e| anyhow::anyhow!("{}", e))?
                .with_inter_threads(1)
                .map_err(|e| anyhow::anyhow!("{}", e))?
                .commit_from_file(model)?;

            Some(session)
        };

        Ok(Self { session, cfg })
    }

    /// NCHW f32, ImageNet normalization. QDQ INT8 graphs still take FP32 input.
    fn preprocess(&self, img: &DynamicImage) -> Result<Array4<f32>> {
        let (iw, ih) = (self.cfg.input_size, self.cfg.input_size);
        let rgb = img.resize_exact(iw, ih, FilterType::Lanczos3).to_rgb8();
        let mut arr = Array4::<f32>::zeros([1, 3, ih as usize, iw as usize]);
        for y in 0..ih as usize {
            for x in 0..iw as usize {
                let p = rgb.get_pixel(x as u32, y as u32);
                for c in 0..3 {
                    let v = p.0[c] as f32 / 255.0;
                    arr[[0, c, y, x]] = (v - self.cfg.mean[c]) / self.cfg.std[c];
                }
            }
        }
        Ok(arr)
    }

    /// Score, borderline flag and optional box. Latency covers preprocess and
    /// inference, not decode (decode is shared with the SHA-256 ingest step).
    pub fn inspect(&mut self, img: &DynamicImage, raw: &[u8]) -> Result<GateResult> {
        let t0 = Instant::now();
        let detector_mode = self.cfg.detector_mode;
        let defect_idx = self.cfg.defect_class_index;
        let borderline_band = self.cfg.borderline_band;

        // Preprocess before taking the mutable Session borrow: input is ours, output is ORT's.
        let (score, bbox) = if self.session.is_some() {
            let input = Tensor::from_array(self.preprocess(img)?)?;
            let session = self.session.as_mut().expect("checked above");
            let outputs = session.run(ort::inputs![input])?;
            let out = &outputs[0];
            let (shape, data) = out
                .try_extract_tensor::<f32>()
                .context("Stage 1 output is not an f32 tensor (expected QDQ-dequantized logits)")?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();

            if detector_mode {
                parse_detections(data, &dims, img.width(), img.height())?
            } else {
                (parse_classifier(data, defect_idx)?, None)
            }
        } else {
            (mock_score(raw), None)
        };

        Ok(GateResult {
            score,
            borderline: (score - 0.5).abs() <= borderline_band,
            bbox,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Softmax over a [1, C] logit tensor. Handles the common single-logit sigmoid
/// fallback too, so a freshly exported 1-class regression head still works.
fn parse_classifier(data: &[f32], defect_idx: usize) -> Result<f32> {
    if data.is_empty() {
        bail!("empty classifier output");
    }
    if data.len() == 1 {
        return Ok(sigmoid(data[0]));
    }
    if defect_idx >= data.len() {
        bail!(
            "defect_class_index {} out of range for {} logits",
            defect_idx,
            data.len()
        );
    }
    let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let denom: f32 = data.iter().map(|v| (v - max).exp()).sum();
    Ok((data[defect_idx] - max).exp() / denom)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// YOLO-style [1, N, 6]: x1, y1, x2, y2, object_conf, class_conf (normalized).
/// Returns the best box; adapt here if your exporter differs.
fn parse_detections(data: &[f32], dims: &[usize], img_w: u32, img_h: u32) -> Result<(f32, Option<[f32; 4]>)> {
    if data.len() < 6 || data.len() % 6 != 0 {
        bail!(
            "detector output must be a multiple of 6 values, got {:?} ({} values)",
            dims,
            data.len()
        );
    }
    let mut best: Option<(f32, [f32; 4])> = None;
    for row in data.chunks_exact(6) {
        let (x1, y1, x2, y2, obj, cls) = (row[0], row[1], row[2], row[3], row[4], row[5]);
        let score = obj * sigmoid(cls);
        let box_px = [
            x1 * img_w as f32,
            y1 * img_h as f32,
            x2 * img_w as f32,
            y2 * img_h as f32,
        ];
        if best.map_or(true, |(s, _)| score > s) {
            best = Some((score, box_px));
        }
    }
    match best {
        Some((s, b)) => Ok((s, Some(b))),
        None => Ok((0.0, None)),
    }
}

/// Reproducible stand-in for the ONNX score: same image bytes always produce
/// the same score, so cascade thresholds can be studied without a model.
fn mock_score(raw: &[u8]) -> f32 {
    let h = Sha256::digest(raw);
    let u = u32::from_be_bytes([h[0], h[1], h[2], h[3]]);
    (u as f64 / u32::MAX as f64) as f32
}

/// Crop the defect ROI. Classifier mode has no box, so we hand the VLM the
/// full frame; detector mode crops (with a small margin) the predicted box.
pub fn crop_roi(img: &DynamicImage, bbox: Option<[f32; 4]>, max_side: u32) -> DynamicImage {
    let cropped = match bbox {
        Some([x1, y1, x2, y2]) => {
            let margin = 8.0_f32;
            let x = (x1 - margin).max(0.0) as u32;
            let y = (y1 - margin).max(0.0) as u32;
            let right = (x2 + margin).min(img.width() as f32) as u32;
            let bottom = (y2 + margin).min(img.height() as f32) as u32;
            if right > x && bottom > y {
                // image 0.25's DynamicImage::crop takes &mut self; clone so the
                // caller can keep using the decoded frame.
                let mut owned = img.clone();
                owned.crop(x, y, right - x, bottom - y)
            } else {
                img.clone()
            }
        }
        None => img.clone(),
    };
    let (w, h) = cropped.dimensions();
    if w.max(h) <= max_side {
        return cropped;
    }
    let scale = max_side as f32 / w.max(h) as f32;
    let nw = (w as f32 * scale).round().max(1.0) as u32;
    let nh = (h as f32 * scale).round().max(1.0) as u32;
    cropped.resize_exact(nw, nh, FilterType::Triangle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_picks_defect_class() {
        let p = parse_classifier(&[2.0, 4.0], 1).unwrap();
        assert!((p - 0.8808).abs() < 0.001);
        assert!((parse_classifier(&[1.0], 0).unwrap() - sigmoid(1.0)).abs() < 1e-6);
    }

    #[test]
    fn detector_parses_best_box() {
        let data = [0.0, 0.0, 0.5, 0.5, 0.9, 1.0, 0.1, 0.1, 0.2, 0.2, 0.4, 0.0];
        let (score, bbox) = parse_detections(&data, &[1, 2, 6], 100, 80).unwrap();
        assert!(score > 0.5);
        assert_eq!(bbox.unwrap(), [0.0, 0.0, 50.0, 40.0]);
    }
}
