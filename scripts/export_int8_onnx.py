#!/usr/bin/env python3
"""Train and export the Stage-1 INT8 gate from the MTD dataset.

Reads <DATA_DIR>/{MT_Free,MT_Blowhole,MT_Break,MT_Crack,MT_Fray,MT_Uneven}/Imgs.
MT_Free is Normal (0); the other five folders are Defective (1). Mask files and
duplicate .jpg/.png pairs are skipped. A seeded 80/20 stratified split is saved
next to the model so later runs use the same held-out set.

Modes: --dataset mtd (default), --dummy (tiny test graph), --verify (ONNX check
and CPU smoke test), --quantize-only (re-quantize an existing FP32 export).

Example:
    DATA_DIR=/path/to/datasets/mtd MODEL_DIR=/path/to/models \
    TORCH_HOME=/path/to/torch-cache \
    .venv/bin/python scripts/export_int8_onnx.py \
      --epochs 6 --warmup-epochs 1 --batch-size 16 --threads 2
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MTD_CLASSES = [
    "MT_Blowhole", "MT_Break", "MT_Crack", "MT_Fray", "MT_Free", "MT_Uneven",
]
DEFECT_CLASSES = [c for c in MTD_CLASSES if c != "MT_Free"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Dataset discovery and splitting
# ---------------------------------------------------------------------------
def is_image_file(path: Path) -> bool:
    """Accept jpg/jpeg/png, reject ground-truth masks and hidden files."""
    name = path.name.lower()
    return (
        path.suffix.lower() in IMAGE_EXTS
        and not name.startswith(".")
        and not name.endswith("_mask.png")
        and "_mask" not in name
    )


def list_mtd_images(root: Path) -> list[tuple[str, int, str]]:
    """Return (path, label, class_name) tuples; one file per image stem."""
    items: list[tuple[str, int, str]] = []
    for cls in MTD_CLASSES:
        folder = root / cls
        if not folder.is_dir():
            raise SystemExit(f"MTD class folder missing: {folder}")
        img_dir = folder / "Imgs" if (folder / "Imgs").is_dir() else folder
        by_stem: dict[str, Path] = {}
        for p in sorted(img_dir.rglob("*")):
            if not p.is_file() or not is_image_file(p):
                continue
            stem = p.stem
            # MTD ships both formats; prefer .jpg and keep one sample per stem.
            if stem not in by_stem or p.suffix.lower() == ".jpg":
                by_stem[stem] = p
        label = 0 if cls == "MT_Free" else 1
        for p in sorted(by_stem.values()):
            items.append((str(p), label, cls))
    if not items:
        raise SystemExit(f"no images found under {root}")
    return items


def stratified_split(items, test_frac: float, seed: int):
    rng = random.Random(seed)
    buckets: dict[int, list] = {0: [], 1: []}
    for item in items:
        buckets[item[1]].append(item)
    train, test = [], []
    for label, bucket in buckets.items():
        rng.shuffle(bucket)
        n_test = max(1, round(len(bucket) * test_frac))
        test.extend(bucket[:n_test])
        train.extend(bucket[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def write_split_json(path: Path, root: Path, train, test, val) -> None:
    def records(rows):
        return [
            {"path": str(Path(p).relative_to(root)), "label": label, "class": cls}
            for p, label, cls in rows
        ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "root": str(root),
        "classes": MTD_CLASSES,
        "label_map": {"MT_Free": 0, **{c: 1 for c in DEFECT_CLASSES}},
        "val_fraction_of_train": True,
        "train": records(train),
        "val": records(val),
        "test": records(test),
    }, indent=2))


def require(module: str, hint: str):
    try:
        return __import__(module)
    except ImportError as exc:
        raise SystemExit(f"Missing {module}. {hint}") from exc


# ---------------------------------------------------------------------------
# PyTorch dataset / training
# ---------------------------------------------------------------------------
def build_transforms(img_size: int, train: bool):
    tv = require("torchvision", "pip install torchvision")
    # LANCZOS matches the Rust gatekeeper's FilterType::Lanczos3.
    ops = [tv.transforms.Resize(
        (img_size, img_size), interpolation=tv.transforms.InterpolationMode.LANCZOS
    )]
    if train:
        ops += [
            tv.transforms.RandomHorizontalFlip(),
            tv.transforms.RandomVerticalFlip(),
            tv.transforms.RandomRotation(5),
        ]
    ops += [tv.transforms.ToTensor(), tv.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return tv.transforms.Compose(ops)


class TileDataset:
    def __init__(self, rows, img_size: int, train: bool):
        self.rows = rows
        self.transform = build_transforms(img_size, train)
        require("PIL", "pip install pillow")
        from PIL import Image

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image

        path, label, _ = self.rows[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


def build_model(img_size: int, num_classes: int = 2):
    tv = require("torchvision", "pip install torchvision")
    from torch import nn

    weights = tv.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = tv.models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def predict(model, rows, img_size: int, batch_size: int, threads: int):
    """Return (probabilities, true_labels) with one forward pass per image."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        TileDataset(rows, img_size, train=False),
        batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )
    probs, labels = [], []
    model.eval()
    with torch.inference_mode():
        for images, ys in loader:
            out = model(images)
            p = torch.softmax(out, dim=1)[:, 1].numpy()
            probs.extend(p.tolist())
            labels.extend(ys.tolist())
    return np.asarray(probs, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def binary_metrics(probs, labels, threshold: float) -> dict:
    pred = probs >= threshold
    tp = int(((pred) & (labels == 1)).sum())
    fn = int(((~pred) & (labels == 1)).sum())
    fp = int(((pred) & (labels == 0)).sum())
    tn = int(((~pred) & (labels == 0)).sum())
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    precision = tp / max(1, tp + fp)
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": round(float(recall), 4),
        "fpr": round(float(fpr), 4),
        "precision": round(float(precision), 4),
        "accuracy": round(float((tp + tn) / max(1, tp + tn + fp + fn)), 4),
    }


def select_threshold(probs, labels, target_recall: float = 0.98) -> float:
    """Pick the lowest-FPR threshold on validation that hits target recall."""
    import numpy as np

    candidates = np.unique(np.concatenate([probs, [0.0, 1.0]]))
    best = None
    for t in candidates:
        m = binary_metrics(probs, labels, float(t))
        if m["recall"] >= target_recall:
            key = (m["fpr"], -m["recall"])
            if best is None or key < best[0]:
                best = (key, float(t), m)
    if best is not None:
        return best[1]
    # Fallback: maximize recall with a mild FPR penalty.
    scored = [(binary_metrics(probs, labels, float(t)), float(t)) for t in candidates]
    return max(scored, key=lambda pair: pair[0]["recall"] - 0.3 * pair[0]["fpr"])[1]


def separation_score(probs, labels) -> float:
    """Threshold-free checkpoint score: recall achievable at FPR <= 0.15."""
    import numpy as np

    best = 0.0
    for t in np.unique(np.concatenate([probs, [0.0, 1.0]])):
        m = binary_metrics(probs, labels, float(t))
        if m["fpr"] <= 0.15:
            best = max(best, m["recall"] - 0.1 * m["fpr"])
    return best


def train_binary(args) -> dict:
    import numpy as np
    import onnx
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    rows = list_mtd_images(args.dataset_root)
    train_all, test = stratified_split(rows, args.test_frac, args.seed)
    val_n = max(1, round(len(train_all) * args.val_frac))
    val = train_all[:val_n]
    train = train_all[val_n:]
    write_split_json(args.split_json, args.dataset_root, train, test, val)
    print(
        f"[data] total={len(rows)} train={len(train)} val={len(val)} test={len(test)} "
        f"(test defect={sum(r[1] for r in test)}, normal={sum(1 - r[1] for r in test)})"
    )

    model = build_model(args.img_size)
    n_normal = sum(1 - r[1] for r in train)
    n_defect = sum(r[1] for r in train)
    weights = torch.tensor([1.0, n_normal / max(1, n_defect)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    loader = DataLoader(
        TileDataset(train, args.img_size, train=True),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
    )

    # Phase 1: frozen backbone warmup, train only the binary head.
    for p in model.features.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4
    )
    best_state = None
    best_score = -1.0
    for epoch in range(args.warmup_epochs):
        run_epoch(model, loader, criterion, optimizer, epoch, "warmup")

    # Phase 2: short unfreeze with cosine decay; lower LR underfit this dataset.
    for p in model.features.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.unfreeze_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    for epoch in range(args.epochs):
        run_epoch(model, loader, criterion, optimizer, epoch, "unfrozen")
        scheduler.step()
        vp, vl = predict(model, val, args.img_size, args.batch_size, args.threads)
        score = separation_score(vp, vl)
        m = binary_metrics(vp, vl, 0.5)
        print(f"[val] epoch {epoch + 1}: recall@0.5={m['recall']:.3f} fpr={m['fpr']:.3f} sep_score={score:.3f}")
        if score > best_score:
            best_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    vp, vl = predict(model, val, args.img_size, args.batch_size, args.threads)
    threshold = args.threshold if args.threshold is not None else select_threshold(vp, vl)
    val_metrics = binary_metrics(vp, vl, threshold)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fp32 = args.output.with_name(args.output.stem + "_fp32.onnx")
    try:
        torch.onnx.export(
            model, torch.randn(1, 3, args.img_size, args.img_size), fp32,
            input_names=["input"], output_names=["logits"],
            opset_version=13, do_constant_folding=True, dynamo=False,
        )
    except TypeError:  # older torch without the dynamo flag
        torch.onnx.export(
            model, torch.randn(1, 3, args.img_size, args.img_size), fp32,
            input_names=["input"], output_names=["logits"],
            opset_version=13, do_constant_folding=True,
        )
    print(f"[export] FP32 ONNX -> {fp32} ({fp32.stat().st_size / 1024:.0f} KiB)")

    tp, tl = predict(model, test, args.img_size, args.batch_size, args.threads)
    fp32_metrics = binary_metrics(tp, tl, threshold)

    quantize_static(
        fp32, args.output, args.dataset_root, args.img_size, args.calib_samples,
        rows=train, calib_method=args.calib_method,
        nodes_to_exclude=[
            n.name for n in onnx.load(fp32).graph.node if n.op_type == "Conv"
        ][:args.exclude_early_convs],
    )
    bias_correct_int8(fp32, args.output, train, args.img_size, args.calib_samples)
    ip, il = predict_onnx(args.output, test, args.img_size, args.batch_size)
    int8_metrics = binary_metrics(ip, il, threshold)
    pred_fp = np.asarray(tp) >= threshold
    pred_int8 = np.asarray(ip) >= threshold
    agreement = float((pred_fp == pred_int8).mean())

    result = {
        "dataset_root": str(args.dataset_root),
        "classes": MTD_CLASSES,
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "threshold": round(float(threshold), 6),
        "val": val_metrics,
        "test_fp32": fp32_metrics,
        "test_int8": int8_metrics,
        "fp32_int8_prediction_agreement": round(agreement, 4),
        "fp32_bytes": fp32.stat().st_size,
        "int8_bytes": args.output.stat().st_size,
    }
    metrics_path = args.output.with_name("mtd_metrics.json")
    metrics_path.write_text(json.dumps(result, indent=2))
    print(f"[result] threshold={threshold:.4f}")
    print(f"[result] val    {val_metrics}")
    print(f"[result] FP32   {fp32_metrics}")
    print(f"[result] INT8   {int8_metrics}")
    print(f"[result] FP32/INT8 decision agreement={agreement:.4f}, metrics -> {metrics_path}")
    return result


def run_epoch(model, loader, criterion, optimizer, epoch: int, phase: str) -> None:
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for images, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch = labels.size(0)
        loss_sum += loss.item() * batch
        correct += (logits.argmax(1) == labels).sum().item()
        total += batch
    print(f"[{phase}] epoch {epoch + 1}: loss={loss_sum / total:.4f} acc={correct / total:.3f}")


def predict_onnx(path: Path, rows, img_size: int, batch_size: int):
    """ORT inference over a held-out split, returning defect probabilities."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    probs, labels = [], []
    for p, label, _ in rows:
        with Image.open(p) as image:
            arr = np.asarray(
                image.convert("RGB").resize((img_size, img_size), Image.Resampling.LANCZOS),
                dtype=np.float32,
            ) / 255.0
        arr = (arr - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
        x = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        logits = session.run(None, {name: x})[0][0]
        e = np.exp(logits - logits.max())
        probs.append(float(e[1] / e.sum()))
        labels.append(label)
    return np.asarray(probs, dtype=np.float32), np.asarray(labels, dtype=np.int64)


# ---------------------------------------------------------------------------
# Dummy graph (unit tests only) and static INT8 quantization
# ---------------------------------------------------------------------------
def build_dummy_onnx(output: Path, img_size: int) -> None:
    try:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as exc:
        raise SystemExit("Dummy export needs numpy and onnx: pip install numpy onnx") from exc

    rng = np.random.default_rng(7)
    conv_w = rng.normal(0.0, 0.5, size=(8, 3, 3, 3)).astype(np.float32)
    conv_b = rng.normal(0.0, 0.1, size=(8,)).astype(np.float32)
    pooled_side = max(1, (img_size + 27) // 28)
    fc_w = rng.normal(0.0, 1.0, size=(8 * pooled_side * pooled_side, 2)).astype(np.float32)
    fc_b = np.array([0.0, 2.5], dtype=np.float32)
    scale = np.float32(0.0078)

    initializers = [
        numpy_helper.from_array(conv_w, name="conv_w"),
        numpy_helper.from_array(conv_b, name="conv_b"),
        numpy_helper.from_array(fc_w, name="fc_w"),
        numpy_helper.from_array(fc_b, name="fc_b"),
        numpy_helper.from_array(scale, name="conv_scale"),
        helper.make_tensor("conv_zp", TensorProto.INT8, [], [0]),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["conv_w", "conv_scale", "conv_zp"], ["conv_w_q"]),
        helper.make_node("DequantizeLinear", ["conv_w_q", "conv_scale", "conv_zp"], ["conv_w_dq"]),
        helper.make_node("Conv", ["input", "conv_w_dq", "conv_b"], ["conv_out"]),
        helper.make_node("Relu", ["conv_out"], ["relu_out"]),
        helper.make_node("AveragePool", ["relu_out"], ["pool_out"], kernel_shape=[28, 28], strides=[28, 28], ceil_mode=1),
        helper.make_node("Flatten", ["pool_out"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "cascadeqa_dummy_gate",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, img_size, img_size])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])],
        initializer=initializers,
    )
    model = helper.make_model(graph, producer_name="cascadeqa-dummy", opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    print(f"[dummy] wrote {output} ({output.stat().st_size / 1024:.1f} KiB) - not used in the primary demo")


class CalibrationReader:
    """Feeds representative normalized NCHW images to ORT's static quantizer."""

    def __init__(self, files, input_name: str, img_size: int, limit: int):
        self.files = files[:limit]
        self.input_name = input_name
        self.img_size = img_size
        self.index = 0

    def get_next(self):
        import numpy as np
        from PIL import Image

        if self.index >= len(self.files):
            return None
        path = self.files[self.index]
        self.index += 1
        with Image.open(path) as image:
            arr = np.asarray(
                image.convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.LANCZOS),
                dtype=np.float32,
            ) / 255.0
        arr = (arr - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
        return {self.input_name: np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)}


def quantize_static(fp32: Path, int8: Path, root: Path, img_size: int, calib_samples: int, rows=None, op_types=None, calib_method="Percentile", nodes_to_exclude=None, per_channel=True, reduce_range=False, weight_type=None, activation_type=None) -> None:
    onnx = require("onnx", "pip install onnx")
    require("onnxruntime", "pip install onnxruntime")
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    try:
        from onnxruntime.quantization import CalibrateMethod as CalibrationMethod
    except ImportError:
        from onnxruntime.quantization import CalibrationMethod

    model = onnx.load(fp32)
    input_name = model.graph.input[0].name
    files = [r[0] for r in rows] if rows else [str(p) for p in sorted(root.rglob("*")) if is_image_file(p)]
    if not files:
        raise SystemExit(f"no calibration images under {root}")
    reader = CalibrationReader(files, input_name, img_size, calib_samples)

    int8.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        fp32, int8, reader,
        quant_format=QuantFormat.QDQ,
        calibrate_method=getattr(CalibrationMethod, calib_method),
        activation_type=activation_type or QuantType.QInt8,
        weight_type=weight_type or QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=reduce_range,
        # Conv only: quantizing the final Gemm/logits inverted class order here.
        # The 2x1024 head is cheap to keep in FP32.
        op_types_to_quantize=op_types or ["Conv"],
        nodes_to_exclude=nodes_to_exclude or [],
    )
    print(f"[int8] wrote {int8}: {int8.stat().st_size / 1024:.0f} KiB (FP32 {fp32.stat().st_size / 1024:.0f} KiB)")


def verify(path: Path) -> None:
    onnx = require("onnx", "pip install onnx")
    model = onnx.load(path)
    onnx.checker.check_model(model)
    ops = sorted({n.op_type for n in model.graph.node})
    print(f"[verify] {path}: valid ONNX, ops={ops}")
    try:
        import numpy as np
        import onnxruntime as ort

        size = model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = session.run(None, {"input": np.zeros((1, 3, size, size), dtype=np.float32)})
        print(f"[verify] CPU inference OK, output shape={out[0].shape}")
    except ImportError:
        print("[verify] onnxruntime not installed; skipped inference smoke test")


def bias_correct_int8(fp32: Path, int8: Path, rows, img_size: int, limit: int) -> None:
    """Fold the calibration-set logit offset into the final Gemm bias."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper
    from PIL import Image

    sf = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    si = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    offsets = []
    for path, _, _ in rows[:limit]:
        with Image.open(path) as image:
            arr = np.asarray(
                image.convert("RGB").resize((img_size, img_size), Image.Resampling.LANCZOS),
                dtype=np.float32,
            ) / 255.0
        arr = (arr - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
        x = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        a = sf.run(None, {"input": x})[0][0]
        b = si.run(None, {"input": x})[0][0]
        offsets.append(a - b)
    delta = np.mean(offsets, axis=0)

    model = onnx.load(int8)
    gemm = next(n for n in model.graph.node if n.op_type == "Gemm" and any(
        o == "logits" or o.endswith("logits") for o in n.output))
    bias_name = gemm.input[2]
    bias_init = next(i for i in model.graph.initializer if i.name == bias_name)
    corrected = numpy_helper.to_array(bias_init) + delta
    bias_init.CopyFrom(numpy_helper.from_array(corrected.astype(np.float32), name=bias_name))
    onnx.save(model, int8)
    print(f"[int8] logit-mean bias correction: {np.round(delta, 4).tolist()}")


def quantize_only(args) -> dict:
    """Re-quantize an already exported FP32 model and re-evaluate both."""
    import numpy as np

    onnx = require("onnx", "pip install onnx")
    from onnxruntime.quantization import QuantType

    split = json.loads(args.split_json.read_text())
    root = Path(split["root"])

    def rows(key):
        return [(str(root / r["path"]), r["label"], r["class"]) for r in split[key]]

    fp32 = args.output.with_name(args.output.stem + "_fp32.onnx")
    if not fp32.exists():
        raise SystemExit(f"FP32 model missing: {fp32}")
    excluded = []
    if args.exclude_early_convs:
        model = onnx.load(fp32)
        convs = [n.name for n in model.graph.node if n.op_type == "Conv"]
        excluded.extend(convs[:args.exclude_early_convs])
        print(f"[int8] keeping first {len(excluded)} BN-folded convolutions in FP32")
    if args.exclude_se:
        model = onnx.load(fp32)
        excluded = [
            n.name for n in model.graph.node
            if any(tag in n.name for tag in ("fc1", "fc2", "HardSigmoid", "/Mul", "Mul_output"))
        ]
        print(f"[int8] keeping {len(excluded)} squeeze-excite nodes in FP32")
    if args.exclude_last_stages:
        model = onnx.load(fp32)
        excluded = [
            n.name for n in model.graph.node
            if any(stage in n.name for stage in ("features.10", "features.11", "features.12"))
        ]
        print(f"[int8] keeping {len(excluded)} final-stage nodes in FP32")
    quantize_static(
        fp32, args.output, root, args.img_size, args.calib_samples,
        rows=rows("train"), calib_method=args.calib_method,
        nodes_to_exclude=excluded,
        per_channel=not args.no_per_channel,
        reduce_range=args.reduce_range,
        weight_type=QuantType.QUInt8 if args.weight_type == "QUInt8" else QuantType.QInt8,
        activation_type=QuantType.QUInt8 if args.activation_type == "QUInt8" else QuantType.QInt8,
    )
    bias_correct_int8(fp32, args.output, rows("train"), args.img_size, args.calib_samples)

    vp, vl = predict_onnx(fp32, rows("val"), args.img_size, args.batch_size)
    threshold = args.threshold if args.threshold is not None else select_threshold(vp, vl)
    tp, tl = predict_onnx(fp32, rows("test"), args.img_size, args.batch_size)
    ip, il = predict_onnx(args.output, rows("test"), args.img_size, args.batch_size)
    fp32_metrics = binary_metrics(tp, tl, threshold)
    int8_metrics = binary_metrics(ip, il, threshold)
    agreement = float(((np.asarray(tp) >= threshold) == (np.asarray(ip) >= threshold)).mean())
    result = {
        "dataset_root": str(root),
        "splits": {k: len(v) for k, v in split.items() if isinstance(v, list)},
        "threshold": round(float(threshold), 6),
        "val": binary_metrics(vp, vl, threshold),
        "test_fp32": fp32_metrics,
        "test_int8": int8_metrics,
        "fp32_int8_prediction_agreement": round(agreement, 4),
        "fp32_bytes": fp32.stat().st_size,
        "int8_bytes": args.output.stat().st_size,
    }
    args.output.with_name("mtd_metrics.json").write_text(json.dumps(result, indent=2))
    print(f"[result] threshold={threshold:.4f}")
    print(f"[result] val    {result['val']}")
    print(f"[result] FP32   {fp32_metrics}")
    print(f"[result] INT8   {int8_metrics}")
    print(f"[result] agreement={agreement:.4f}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quantize-only", action="store_true", help="re-quantize existing FP32 ONNX and re-evaluate")
    parser.add_argument("--dummy", action="store_true", help="emit a tiny QDQ test model (not used in primary demo)")
    parser.add_argument("--verify", action="store_true", help="check an existing ONNX model and run a CPU smoke test")
    parser.add_argument("--output", type=Path,
                        default=Path(os.environ.get("MODEL_DIR", "models")) / "mtd_mobilenetv3_int8.onnx")
    parser.add_argument("--dataset", choices=["mtd", "folder"], default="mtd")
    parser.add_argument("--dataset-root", "--data-dir", dest="dataset_root", type=Path,
                        default=Path(os.environ.get("DATA_DIR", "datasets/mtd")))
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=6, help="unfrozen epochs")
    parser.add_argument("--warmup-epochs", type=int, default=1, help="frozen-backbone epochs")
    parser.add_argument("--unfreeze-lr", type=float, default=3e-4, help="peak LR after unfreezing")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=None, help="override selected operating threshold")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--calib-samples", type=int, default=200)
    parser.add_argument("--calib-method", choices=["Percentile", "MinMax", "Entropy", "Distribution"], default="MinMax")
    parser.add_argument("--exclude-last-stages", action="store_true", help="keep final MobileNet stages in FP32 to preserve logit fidelity")
    parser.add_argument("--exclude-se", action="store_true", help="keep squeeze-excite blocks in FP32 (their hard-sigmoid ranges break int8 calibration)")
    parser.add_argument("--exclude-early-convs", type=int, default=30, help="keep the first N BN-folded convolutions in FP32 (30 preserves logit ranking)")
    parser.add_argument("--no-per-channel", action="store_true")
    parser.add_argument("--reduce-range", action="store_true")
    parser.add_argument("--weight-type", choices=["QInt8", "QUInt8"], default="QInt8")
    parser.add_argument("--activation-type", choices=["QInt8", "QUInt8"], default="QInt8")
    args = parser.parse_args()

    if args.split_json is None:
        args.split_json = args.output.with_name("mtd_split.json")

    if args.verify:
        verify(args.output)
        return
    if args.quantize_only:
        quantize_only(args)
        return
    if args.dummy:
        build_dummy_onnx(args.output, args.img_size)
        return
    if args.dataset == "mtd":
        train_binary(args)
        return

    # Backward-compatible ImageFolder path (no stratified split bookkeeping).
    raise SystemExit("--dataset folder is deprecated; use --dataset mtd with the MTD layout")


if __name__ == "__main__":
    main()
