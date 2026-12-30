#!/usr/bin/env python3
"""NVIDIA Jetson Orin Nano Super TensorRT 10.x profiling script for RG-MixNet.

Profiles exported ONNX models with TensorRT (FP16 with automatic FP32 fallback
under a 60-sample ONNX Runtime parity guard), CUDA Graphs (100 warmup + 500
timing runs), synchronous E2E latency (100 runs), single-threaded host Pillow
preprocessing, 3-rail INA3221 power telemetry at 20 Hz, and optional 120 s
open-bench thermal soak.

Usage (on Jetson Orin Nano Super):
    sudo bash setup_jetson_clocks.sh 15W
    python3 benchmark_jetson.py \
        --onnx ../outputs/onnx/rg_mixnet_224x224.onnx \
        --test-dir ../data/jujube_ours_test \
        --precision fp16 \
        --soak-seconds 120
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import jetson_core as jc  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PARITY_AGREE_MIN_PCT = 98.0


def decode_jujube_u8(img_path: Path, size: int = 224) -> np.ndarray:
    """Exact evaluation preprocessing: bilinear Resize(short=256) -> CenterCrop(224)."""
    img = Image.open(img_path).convert("RGB")
    short_side = int(size * 256 / 224)
    w, h = img.size
    if w < h:
        nw, nh = short_side, int(round(h * short_side / w))
    else:
        nh, nw = short_side, int(round(w * short_side / h))
    img = img.resize((nw, nh), Image.BILINEAR)
    left = (nw - size) // 2
    top = (nh - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def u8_to_tensor(rgb_u8: np.ndarray) -> np.ndarray:
    arr = (rgb_u8.astype(np.float32) * (1.0 / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...], dtype=np.float32)


def load_test_samples(test_dir: Path) -> Tuple[List[Tuple[Path, int]], List[str]]:
    classes = sorted([d.name for d in test_dir.iterdir() if d.is_dir()])
    if not classes:
        raise RuntimeError(f"No class subdirectories found in {test_dir}")
    samples: List[Tuple[Path, int]] = []
    for idx, cls in enumerate(classes):
        for p in sorted((test_dir / cls).iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                samples.append((p, idx))
    return samples, classes


def select_stratified(labels: List[int], num_classes: int, max_total: int = 60) -> List[int]:
    by_cls: Dict[int, List[int]] = {c: [] for c in range(num_classes)}
    for i, lbl in enumerate(labels):
        by_cls[lbl].append(i)
    per_cls = max(1, max_total // num_classes)
    chosen: List[int] = []
    for c in range(num_classes):
        idxs = by_cls[c]
        if not idxs:
            continue
        step = max(1, len(idxs) // per_cls)
        chosen.extend(idxs[::step][:per_cls])
    return sorted(chosen)


def eval_parity_and_metrics(
    sess: jc.TRTSession,
    onnx_path: str,
    cached_u8: List[np.ndarray],
    labels: List[int],
    num_classes: int,
    check_indices: set,
) -> Tuple[Dict, Dict, bool]:
    y_pred: List[int] = []
    saved: Dict[int, np.ndarray] = {}
    has_nonfinite = False
    for i, rgb_u8 in enumerate(cached_u8):
        out = sess.infer_one(u8_to_tensor(rgb_u8)).ravel()
        if not np.all(np.isfinite(out)):
            has_nonfinite = True
        if i in check_indices:
            saved[i] = out.copy()
        y_pred.append(int(np.argmax(out)))

    cls_m = jc.compute_multiclass_metrics(labels, y_pred, num_classes)
    fid = {"fidelity_n": 0, "logit_mae": "", "logit_max_diff": "", "pred_agree_pct": ""}
    if saved:
        idxs = sorted(saved.keys())
        ort_wrap = jc.ORTSessionWrapper(onnx_path, prefer_cuda=True)
        try:
            maes, max_d, agree = [], 0.0, 0
            for i in idxs:
                ref = ort_wrap.infer_one(u8_to_tensor(cached_u8[i])).ravel()
                a = saved[i]
                if int(np.argmax(a)) == int(np.argmax(ref)):
                    agree += 1
                d = np.abs(a - ref)
                maes.append(float(np.mean(d)))
                max_d = max(max_d, float(np.max(d)))
            fid = {
                "fidelity_n": len(idxs),
                "logit_mae": round(float(np.mean(maes)), 6),
                "logit_max_diff": round(max_d, 6),
                "pred_agree_pct": round(100.0 * agree / len(idxs), 2),
            }
        finally:
            ort_wrap.close()
    return cls_m, fid, has_nonfinite


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark ONNX models on NVIDIA Jetson Orin Nano Super")
    p.add_argument("--onnx", type=str, required=True, help="Path to exported ONNX model")
    p.add_argument("--test-dir", type=str, default=None, help="Optional ImageFolder test directory for accuracy & parity")
    p.add_argument("--size", type=int, default=224, help="Input resolution (default: 224)")
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--runs", type=int, default=500)
    p.add_argument("--e2e-runs", type=int, default=100)
    p.add_argument("--power-duration", type=float, default=3.0)
    p.add_argument("--soak-seconds", type=int, default=0, help="Optional thermal soak duration in seconds (e.g. 120)")
    p.add_argument("--cache-dir", type=str, default=str(SCRIPT_DIR / "engines"))
    p.add_argument("--output-dir", type=str, default=str(SCRIPT_DIR / "results"))
    p.add_argument("--rebuild-engines", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    onnx_path = Path(args.onnx).resolve()
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tc_path = str(cache_dir / "timing_cache.bin")

    idle_w = jc.measure_idle_power(duration_s=3.0)
    print(f"[INFO] Measured idle board power: {idle_w} W")

    cached_u8: List[np.ndarray] = []
    labels: List[int] = []
    classes: List[str] = []
    pre_fn = None
    sample_x = np.random.default_rng(0).standard_normal((1, 3, args.size, args.size)).astype(np.float32)

    if args.test_dir:
        test_dir = Path(args.test_dir).resolve()
        samples, classes = load_test_samples(test_dir)
        cached_u8 = [decode_jujube_u8(p, args.size) for p, _ in samples]
        labels = [lbl for _, lbl in samples]
        first_img = samples[0][0]
        sample_x = u8_to_tensor(cached_u8[0])
        pre_fn = lambda: u8_to_tensor(decode_jujube_u8(first_img, args.size))
        print(f"[INFO] Loaded {len(samples)} test images across {len(classes)} classes.")

    attempts = [args.precision] if args.precision == "fp32" else ["fp16", "fp32"]
    chosen_prec = args.precision
    cls_m: Optional[Dict] = None
    fid: Optional[Dict] = None
    hw: Optional[Dict] = None

    for prec in attempts:
        eng_path = str(cache_dir / f"{onnx_path.stem}_{prec}.engine")
        with jc.TRTSession(
            str(onnx_path), eng_path, precision=prec,
            timing_cache_path=tc_path, rebuild=args.rebuild_engines,
        ) as sess:
            if cached_u8:
                check_idxs = set(select_stratified(labels, len(classes), max_total=60))
                cls_m, fid, has_nf = eval_parity_and_metrics(
                    sess, str(onnx_path), cached_u8, labels, len(classes), check_idxs
                )
                if prec == "fp16" and (has_nf or float(fid.get("pred_agree_pct") or 100.0) < PARITY_AGREE_MIN_PCT):
                    print(f"[WARN] FP16 parity check failed (agree={fid.get('pred_agree_pct')}%) -> falling back to FP32")
                    continue

            chosen_prec = prec
            hw = sess.benchmark_hardware(
                sample_x, warmup=args.warmup, runs=args.runs,
                e2e_runs=args.e2e_runs, power_duration_s=args.power_duration,
                idle_power_w=idle_w, pre_fn=pre_fn,
            )
            if args.soak_seconds > 0:
                soak = jc.run_thermal_soak(
                    sess, sample_x, duration_s=float(args.soak_seconds), interval_s=10.0,
                    out_csv_path=str(out_dir / f"thermal_soak_{onnx_path.stem}_{prec}.csv"),
                )
                jc.save_json(str(out_dir / f"thermal_soak_{onnx_path.stem}_{prec}.json"), soak)
                print(
                    f"[SOAK {args.soak_seconds}s] FPS={soak['fps_start']}->{soak['fps_end']} "
                    f"(drift={soak['fps_drift_pct']:+.2f}%) | T_max={soak['gpu_temp_max_c']}C | "
                    f"throttled={soak['any_throttled']}"
                )
            break

    report = {
        "onnx": onnx_path.name,
        "precision": chosen_prec.upper(),
        "classification": cls_m,
        "parity": fid,
        "hardware": hw,
    }
    out_json = out_dir / f"{onnx_path.stem}_{chosen_prec}_benchmark.json"
    jc.save_json(str(out_json), report)
    print(f"[OK] Saved benchmark report -> {out_json}")


if __name__ == "__main__":
    main()
