# CascadeQA-RS — Real MTD end-to-end verification

Run date: 2026-11-23. All numbers below are captured from the real run, not
from the earlier dummy-model demo.

## Environment and storage

- CPU: Intel Core i3-1005G1 class, 2C/4T, AVX2/VNNI, CPU-only.
- OS: Pop!_OS Linux.
- HDD root: `$DATA_DIR` (1 TB, `/dev/sda1`). The `/mnt/data` mount point was
  root-owned on this host, so the writable HDD mount was used instead.
- Dataset: `git clone --depth 1 https://github.com/abin24/Magnetic-tile-defect-datasets.`
  into `$DATA_DIR/mtd` (trailing dot in the URL preserved).
- GGUF cache: `$MODEL_DIR/gguf` via `LLAMA_CACHE`.
- llama.cpp: CPU-only prebuilt `b12648` under `tools/llama.cpp`.

## Dataset layout discovered

| Folder | Images | Label |
| --- | ---: | --- |
| MT_Free | 952 | Normal (0) |
| MT_Blowhole | 115 | Defective (1) |
| MT_Break | 85 | Defective (1) |
| MT_Crack | 57 | Defective (1) |
| MT_Fray | 32 | Defective (1) |
| MT_Uneven | 103 | Defective (1) |

Each class ships images in `Imgs/` as paired `.jpg` and `.png`; the loader
dedupes by stem (prefers `.jpg`), accepts `.jpg`/`.jpeg`/`.png`, and rejects
`*_mask.png` ground-truth files. After dedupe: 1344 images.

## Commands executed

```bash
# venv with CPU-only wheels
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install onnx onnxruntime numpy pillow

# training / INT8 export
OMP_NUM_THREADS=2 \
.venv/bin/python scripts/export_int8_onnx.py --dataset mtd \
  --dataset-root $DATA_DIR/mtd \
  --output $MODEL_DIR/mtd_mobilenetv3_int8.onnx \
  --epochs 6 --warmup-epochs 1 --batch-size 16 --threads 2 --unfreeze-lr 0.0003

# VLM server (GGUF and cache on HDD)
LLAMA_CACHE=$MODEL_DIR/gguf \
llama-server \
  -hf ggml-org/SmolVLM-500M-Instruct-GGUF:Q8_0 \
  --host 127.0.0.1 --port 8080 -t 4 -c 2048 --mmproj-auto
# /health returned 200 before inference

# factory batch: 45 held-out normals + 5 held-out defects
./target/release/cascadeqa \
  --input $DATA_DIR/mtd_eval_batch \
  --model $MODEL_DIR/mtd_mobilenetv3_int8.onnx \
  --vlm http://127.0.0.1:8080 \
  --ledger $LEDGER --threshold 0.1982 --dashboard-every 100
```

## Held-out Stage-1 metrics

Seeded 80/20 stratified split: train 968, val 108 (threshold selection only),
test 268 (190 normal / 78 defective). Selected operating threshold: **0.1982**.
Training, ORT verification and the Rust gatekeeper all use LANCZOS 224x224
resize plus ImageNet normalization.

| Model | TP | FN | FP | TN | Defect recall | FPR | Precision | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 ONNX (test) | 76 | 2 | 21 | 169 | **97.44%** | 11.05% | 78.35% | 91.42% |
| QDQ INT8 ONNX (test) | 76 | 2 | 24 | 166 | **97.44%** | 12.63% | 76.00% | 90.30% |
| Validation (val) | 30 | 0 | 15 | 63 | 100% | 19.23% | 66.67% | 86.11% |

FP32/INT8 decision agreement on test: **97.39%**.
Size: FP32 6094002 bytes, QDQ INT8 3952802 bytes (35% smaller).

Quantization note: the first 30 BN-folded convolutions stay in FP32. With all
52 convolutions quantized, the two logits inverted on this small fine-tuned
model (measured ranking correlation near zero). Keeping the first 30 FP32 and
quantizing the remaining 22 restores 97.44% INT8 recall. A logit-mean bias
correction is fitted on calibration images. Raw data: `reports/mtd_metrics.json`.

## Terminal metrics dashboard (exact output)

```
  CascadeQA-RS  |  edge inspection summary
--------------------------------------------------------
  Total inspected ......................... 50
  VLM bypassed (Stage 1 only) ............ 44 (88.0%)
  VLM dispatched .......................... 6
  Stage-1 latency ......................... 9.10 ms avg / 18.30 ms max
  Stage-2 dispatch ........................ 7021.24 ms avg / 11551.61 ms max
  Stage-2 trigger path (E2E) .............. 7043.15 ms avg
  Dispositions ............................ 0 reject / 6 review
  Ledger blocks ........................... 50
  Model file .............................. 3860.2 KiB
  RSS (this process) ...................... 42.1 MiB
  System RAM in use (incl. VLM) ........... 4129.1 MiB
========================================================
verify-chain: OK  (50 blocks, head a6f8ca92cb92ef43)
```

Sample per-frame lines from the same run:

```
defect_MT_Crack.jpg score=0.961 s1=10.11ms s2=5926.89ms REVIEW {"defect_type":"blowhole",...
normal_003.jpg score=0.004 s1=12.95ms s2=0.00ms PASS bypass
normal_041.jpg score=0.320 s1=5.78ms s2=5670.62ms REVIEW {"defect_type":"blowhole",...
```

Stage-1 is 9.10 ms average (single-digit to low-double-digit), comfortably
inside the 30 ms gate budget. The 88% VLM bypass rate sits inside the requested
85-92% band: all 5 planted defects triggered, plus 1 normal false positive.

## Sample real SmolVLM JSON verdicts

All six dispatched frames returned the exact four-key schema; no retries or
schema repairs were needed. Full records from the ledger:

```json
// defect_MT_Crack.jpg, Stage-1 score 0.961
{
  "defect_type": "blowhole",
  "severity": "minor",
  "probable_root_cause": "The blowhole is too small to be a problem.",
  "recommended_action": "Do nothing"
}
```

```json
// defect_MT_Break.jpg, Stage-1 score 0.872
{
  "defect_type": "blowhole",
  "severity": "minor",
  "probable_root_cause": "unstable foundation",
  "recommended_action": "replace foundation"
}
```

```json
// defect_MT_Fray.jpg, Stage-1 score 0.747
{
  "defect_type": "blowhole",
  "severity": "minor",
  "probable_root_cause": "The blowhole is not properly sealed.",
  "recommended_action": "Replace the blowhole with a properly sealed one."
}
```

```json
// normal_041.jpg (false positive), Stage-1 score 0.320
{
  "defect_type": "blowhole",
  "severity": "minor",
  "probable_root_cause": "The blowhole is too small and not big enough to support the weight of the equipment.",
  "recommended_action": "Replace the blowhole with a larger one"
}
```

Honest model-quality note: the 500M Q8_0 VLM labels every crop `blowhole` and
`minor` despite the prompt listing all six MTD classes. The output contract is
valid and machine-consumable, but the semantic verdict is not trustworthy for
production triage without a larger VLM or fine-tuning. Consequently all six
dispositions were `REVIEW`, none `REJECT`.

## Tamper audit transcript

Clean ledger:

```
$ cascadeqa-verify $LEDGER
Audit ledger: $LEDGER
  Blocks ......... 50
  First event .... Some("2026-11-23T04:56:32.704Z")
  Last event ..... Some("2026-11-23T04:57:04.051Z")
  Head hash ...... a6f8ca92cb92ef43259f2c287772d01eeb81246af40e806714ec320b62145e13
  Chain .......... OK
exit=0
```

Tampered copy: the append-only triggers were dropped and one byte of block 1's
stored verdict was changed (`"minor"` to `"manor"`), simulating an attacker
who edited the record directly at the file/SQL level:

```
$ cp $LEDGER $LEDGER.tampered
$ # DROP TRIGGER ledger_no_update; DROP TRIGGER ledger_no_delete;
$ # UPDATE events SET stage2_json=replace(stage2_json,'"minor"','"manor"') WHERE seq=1;
$ cascadeqa-verify $LEDGER.tampered
Audit ledger: $LEDGER.tampered
  Blocks ......... 50
  First event .... Some("2026-11-23T04:56:32.704Z")
  Last event ..... Some("2026-11-23T04:57:04.051Z")
  Head hash ...... a6f8ca92cb92ef43259f2c287772d01eeb81246af40e806714ec320b62145e13
  Chain .......... FAILED
    ! block 1: hash mismatch (stored 3ef12223470673e226c744149bf5cc2d0469669693725e54b16d9c4c4482b7fc, recomputed 78f8db34af9dca751e1679dd98e88023a457b698730f40d3380d8af9b59be410)
exit=1
```

## RAM footprint

| Process | RSS |
| --- | ---: |
| `cascadeqa` (Rust gatekeeper + ledger) | 42.1 MiB |
| `llama-server` (SmolVLM-500M Q8_0 + mmproj) | 658.2 MiB |
| **Cascade total** | **~700 MiB** |

Well under the 3.5 GB ceiling. The dashboard's "System RAM in use" of 4129 MiB
is whole-machine usage including the desktop session, not the two cascade
processes. `llama-server` was stopped with SIGTERM after the run; `/health`
then refused connections.
