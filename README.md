# CascadeQA-RS

Running a VLM on every factory part is too slow for an edge CPU. This pipeline
puts a Rust INT8 gatekeeper in front of it: the gate scores every image in
~9 ms and screens normal parts immediately. Only flagged parts wake a local
VLM, and every decision lands in a tamper-evident SQLite hash chain.

![MTD defect examples](assets/mtd_defect_examples.jpg)

Normal tile plus blowhole, crack, break, fray and uneven defects from the
Magnetic Tile Defects dataset.

A 20-second [terminal demo](assets/cascadeqa_demo.mp4) shows the 50-image batch
in mock-VLM mode, then a clean ledger check (exit 0) and a tampered one (exit 1).

## Verified results

Measured on the target-class CPU (i3-1005G1, 2C/4T, no GPU) with the real MTD
model and a live SmolVLM server. Full run: `reports/real_mtd_run.md`.

| Measure | Result |
| --- | --- |
| Held-out tiles | 268 (190 normal, 78 defective) |
| INT8 defect recall | 97.44% (76/78), FPR 12.63% |
| FP32 defect recall | 97.44% (same threshold) |
| INT8 vs FP32 decision agreement | 97.39% |
| Stage-1 latency | 9.10 ms avg, 18.30 ms max |
| 50-unit batch bypass | 88.0% (44/50), all 5 planted defects caught |
| Stage-2 latency (live VLM) | 7021 ms avg per dispatched part |
| RAM | ~700 MiB total: 42.1 MiB Rust + 658.2 MiB llama-server |
| Ledger check | clean DB exit 0, edited verdict exit 1 (hash mismatch) |
| Model size | 3.86 MiB INT8 QDQ vs 5.81 MiB FP32 |

## Honest Findings & Production Limits

SmolVLM-500M-Instruct Q8_0 held up on the interface side: all six dispatched
frames returned the exact four-key JSON schema on the first try, with no
retries, on CPU. It did not hold up semantically. Every crop, including crack,
break, fray and uneven tiles, came back labelled `blowhole` / `minor`. The
root-cause text was generic and sometimes wrong.

That is why the pipeline maps a VLM verdict to `REVIEW` rather than a blind
auto-reject: the gatekeeper's score decides whether a human needs to look, and
the VLM only supplies an explanation. Treating its label as ground truth would
be a mistake. The backend is isolated behind one client module, so the upgrade
path is a drop-in: LoRA-tune the 500M model on MTD defect classes, or point the
same endpoint at a LAN-hosted 3B VLM such as Qwen2.5-VL-3B. No change to the
Rust gatekeeper, preprocessing thresholds or ledger is needed.

Other limits: the detector output parser assumes one YOLO-style layout; the
watcher deduplicates by path in memory only; the ledger is tamper-evident, not
tamper-proof (sign the head hash or mirror to WORM storage for audit use).

## Architecture

```
 images
   |
   v
 Stage 1  Rust + ort   resize -> INT8 ONNX -> softmax -> threshold
   |                     9.10 ms, scores below 0.1982 exit here
   v  (12% of frames)
 Stage 2  local VLM    ROI as base64 PNG -> /v1/chat/completions -> strict JSON
   |
   v
 Stage 3  ledger       SHA-256(image) + score + verdict + prev hash -> SQLite
```

The ONNX session is created once. Input tensors wrap Rust-owned ndarray
buffers; ORT borrows them for the duration of `run` and output logits stay in
ORT's arena until the two class scores are copied out. Two intra-op threads
leave the remaining cores for llama-server. SQLite triggers block UPDATE and
DELETE; `cascadeqa-verify` recomputes the whole hash chain and exits 1 on a
broken link.

## Build and run

From the repo root:

```bash
cargo build --release
cargo test
```

Stage 1 only, no server required:

```bash
cargo run --release --bin cascadeqa -- \
  --input "$DATA_DIR/mtd_eval_batch" \
  --model "$MODEL_DIR/mtd_mobilenetv3_int8.onnx" \
  --vlm mock --threshold 0.1982 --ledger "$LEDGER"
```

Full cascade with llama-server on localhost:

```bash
LLAMA_CACHE="$MODEL_DIR/gguf" llama-server \
  -hf ggml-org/SmolVLM-500M-Instruct-GGUF:Q8_0 \
  --host 127.0.0.1 --port 8080 -t 4 -c 2048 --mmproj-auto
# wait for /health to return 200

cargo run --release --bin cascadeqa -- \
  --input "$DATA_DIR/mtd_eval_batch" \
  --model "$MODEL_DIR/mtd_mobilenetv3_int8.onnx" \
  --vlm http://127.0.0.1:8080 \
  --threshold 0.1982 --ledger "$LEDGER"

cargo run --release --bin cascadeqa-verify -- "$LEDGER"
```

`--vlm` takes `mock`, `llama` or a base URL. `--json` emits one record per
image; `--watch` polls the input directory. Defaults live in
`config/default.json` and can be overridden with `--config`.

## Training the gatekeeper

```bash
DATA_DIR=/path/to/datasets/mtd \
MODEL_DIR=/path/to/models \
TORCH_HOME=/path/to/torch-cache \
.venv/bin/python scripts/export_int8_onnx.py \
  --epochs 6 --warmup-epochs 1 --batch-size 16 --threads 2
```

The script expects the MTD layout under `$DATA_DIR`: one `MT_*` folder per
class with an `Imgs/` subfolder. `MT_Free` is Normal (0); the five defect
folders are Defective (1). It dedupes the paired `.jpg`/`.png` files, ignores
`_mask.png`, makes a seeded 80/20 stratified split, fine-tunes an
ImageNet-pretrained MobileNetV3-Small, exports FP32 ONNX, then quantizes to
static QDQ INT8.

Two details came out of measurement rather than theory: quantizing the final
Gemm/logits inverted the class order, and the first 30 BN-folded convolutions
had the same effect on ranking correlation. Those layers stay FP32; the
remaining 22 convolutions are INT8. A logit-mean bias correction is fitted on
calibration images. `--verify` runs the ONNX checker and a CPU smoke test;
`--dummy` emits a small graph for unit tests only.

## Layout

```
crates/edge_gatekeeper/src/   gatekeeper, VLM client, ledger, metrics, CLI
scripts/export_int8_onnx.py   MTD loading, training, INT8 export, verification
reports/real_mtd_run.md       complete verified run, confusion matrices, transcripts
assets/                       defect preview image
config/default.json           configuration defaults
```

Licensed under MIT; see `LICENSE`.
