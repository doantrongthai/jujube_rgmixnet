#!/usr/bin/env python3
"""Unified A*/Q1 Checkpoint Evaluator & Benchmark Table Generator.

Loads ALREADY-TRAINED checkpoints (`best.pth`, `runs/` directories, or `.zip`
weight archives) without retraining, applies unified deployment re-parameterization
to every re-parameterizable model (JuFormer, MobileOne, RepVGG, FastViT,
RepGhostNet, ...), evaluates on the exact fixed test split (`SPLIT_SEED=42`),
measures deploy Params / GMACs / FP32 & FP16 latency on the same hardware,
computes paired statistical significance tests vs a reference model, and exports
CSV + Markdown + LaTeX tables.

Examples:
    # Evaluate all models in runs/jujube_ours (require 5 seeds):
    python eval.py --dataset jujube_ours --runs-dir runs/jujube_ours --reference juformer

    # Evaluate seed-0 ablation screening results:
    python eval.py --dataset jujube_ours --runs-dir runs/jujube_ours --min-seeds 1 --only-prefix juformer

    # Evaluate directly from a folder of saved .zip weight archives (existing 25 baselines + juformer):
    python eval.py --dataset jujube_ours --zips-dir "/content/Weight zip" --reference juformer

    # Evaluate a single zip archive:
    python eval.py --dataset jujube_ours --zip JuMixNet_5seeds_weights.zip --model juformer
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from data import create_dataloaders
from download_data import ensure_dataset
from models import build_model, list_models
from train import DATASET_CONFIGS, SPLIT_SEED, benchmark_inference, evaluate, get_device, load_config
from utils import (
    collect_environment,
    get_flops_gmacs,
    reparameterize_for_deploy,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Unified A*/Q1 evaluator for saved checkpoints and weight zips",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dataset", required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--runs-dir", type=str, default=None,
                   help="Directory structured as <runs-dir>/<model>/<loss>/seed_*/best.pth")
    p.add_argument("--zips-dir", type=str, default=None,
                   help="Directory containing per-model .zip weight archives")
    p.add_argument("--zip", type=str, nargs="+", default=None,
                   help="One or more specific .zip weight archives to evaluate")
    p.add_argument("--model", type=str, default=None,
                   help="Optional model name override (used with --zip if checkpoint lacks config.model)")
    p.add_argument("--loss", type=str, default="cross_entropy")
    p.add_argument("--only-prefix", type=str, default=None,
                   help="Only evaluate models starting with this prefix (e.g. 'juformer')")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="Optional seed filter (e.g. --seeds 0 or --seeds 1 2 3 4 5)")
    p.add_argument("--min-seeds", type=int, default=5,
                   help="Minimum required seeds to be marked ACCEPTED (default: 5; use 1 for seed-0 ablation)")
    p.add_argument("--reference", type=str, default="juformer",
                   help="Reference model name for paired statistical significance tests")
    p.add_argument("--output-dir", type=str, default="eval_results",
                   help="Directory for CSV, Markdown, LaTeX, and JSON benchmark reports")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--num-workers", type=int, default=None,
                   help="Override DataLoader num_workers (defaults to 0 on Windows, config value on Linux)")
    p.add_argument("--no-benchmark", action="store_true")
    p.add_argument("--benchmark-warmup", type=int, default=50)
    p.add_argument("--benchmark-runs", type=int, default=200)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Checkpoint discovery (runs/ directories & .zip archives)
# ---------------------------------------------------------------------------

def _extract_seed_num(path_str: str) -> Optional[int]:
    m = re.search(r"seed_(\d+)", path_str)
    return int(m.group(1)) if m else None


def _load_ckpt_from_source(source: Tuple[str, str, Optional[str]]) -> Dict:
    kind, outer_path, inner_member = source
    if kind == "file":
        return torch.load(outer_path, map_location="cpu", weights_only=False)
    if kind == "zip":
        with zipfile.ZipFile(outer_path, "r") as zf:
            raw = zf.read(inner_member)
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    raise ValueError(f"Unknown checkpoint source kind: {kind}")


def discover_checkpoints(args) -> Dict[str, List[Tuple[int, Tuple[str, str, Optional[str]]]]]:
    """Return mapping: model_name -> sorted list of (seed, source_descriptor)."""
    found: Dict[str, Dict[int, Tuple[str, str, Optional[str]]]] = {}

    if args.runs_dir:
        root = Path(args.runs_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"runs-dir not found: {root}")
        for pth in sorted(root.rglob("best.pth")):
            rel = pth.relative_to(root).as_posix()
            seed = _extract_seed_num(rel)
            if seed is None:
                continue
            parts = rel.split("/")
            model_name = parts[0]
            if args.loss and len(parts) >= 3 and parts[1] != args.loss:
                continue
            found.setdefault(model_name, {})[seed] = ("file", str(pth), None)

    zip_paths: List[Path] = []
    if args.zips_dir:
        zroot = Path(args.zips_dir)
        if not zroot.is_dir():
            raise FileNotFoundError(f"zips-dir not found: {zroot}")
        zip_paths.extend(sorted(zroot.glob("*.zip")))
    if args.zip:
        for z in args.zip:
            zp = Path(z)
            if not zp.is_file():
                raise FileNotFoundError(f"zip not found: {zp}")
            zip_paths.append(zp)

    for zp in zip_paths:
        with zipfile.ZipFile(zp, "r") as zf:
            members = sorted(m for m in zf.namelist() if m.endswith(".pth"))
            if not members:
                continue
            # Peek first checkpoint to get canonical model name
            first_ckpt = torch.load(io.BytesIO(zf.read(members[0])), map_location="cpu", weights_only=False)
            cfg_meta = first_ckpt.get("config", {}) if isinstance(first_ckpt, dict) else {}
            model_name = args.model if (args.zip and len(args.zip) == 1 and args.model) else cfg_meta.get("model")
            if not model_name:
                model_name = zp.stem.replace("_5seeds_weights", "").strip()
            for mem in members:
                seed = _extract_seed_num(mem)
                if seed is None:
                    ck = torch.load(io.BytesIO(zf.read(mem)), map_location="cpu", weights_only=False)
                    seed = int(ck.get("seed", 0)) if isinstance(ck, dict) else 0
                found.setdefault(model_name, {})[seed] = ("zip", str(zp), mem)

    allowed_seeds = set(args.seeds) if args.seeds is not None else None
    out: Dict[str, List[Tuple[int, Tuple[str, str, Optional[str]]]]] = {}
    for m, seed_map in sorted(found.items()):
        if args.only_prefix and not m.startswith(args.only_prefix):
            continue
        items = sorted(seed_map.items(), key=lambda kv: kv[0])
        if allowed_seeds is not None:
            items = [(s, src) for s, src in items if s in allowed_seeds]
        if items:
            out[m] = items
    return out


# ---------------------------------------------------------------------------
# Statistical tests (paired t-test, Wilcoxon signed-rank, McNemar)
# ---------------------------------------------------------------------------

def _paired_stats(vals_a: List[float], vals_b: List[float]) -> Dict[str, Optional[float]]:
    if len(vals_a) != len(vals_b) or len(vals_a) < 2:
        return {"ttest_p": None, "wilcoxon_p": None}
    diff = np.asarray(vals_a, dtype=float) - np.asarray(vals_b, dtype=float)
    if np.allclose(diff, 0.0):
        return {"ttest_p": 1.0, "wilcoxon_p": 1.0}
    try:
        from scipy import stats
        t_res = stats.ttest_rel(vals_a, vals_b)
        ttest_p = float(t_res.pvalue) if not np.isnan(t_res.pvalue) else None
        try:
            w_res = stats.wilcoxon(vals_a, vals_b, zero_method="wilcox")
            wilcox_p = float(w_res.pvalue) if not np.isnan(w_res.pvalue) else None
        except Exception:
            wilcox_p = None
        return {"ttest_p": round(ttest_p, 6) if ttest_p is not None else None,
                "wilcoxon_p": round(wilcox_p, 6) if wilcox_p is not None else None}
    except ImportError:
        return {"ttest_p": None, "wilcoxon_p": None}


def _mcnemar_p(y_true: List[int], pred_a: List[int], pred_b: List[int]) -> Optional[float]:
    if not (len(y_true) == len(pred_a) == len(pred_b)) or len(y_true) == 0:
        return None
    yt = np.asarray(y_true)
    ca = (np.asarray(pred_a) == yt)
    cb = (np.asarray(pred_b) == yt)
    n01 = int(np.sum((~ca) & cb))
    n10 = int(np.sum(ca & (~cb)))
    n = n01 + n10
    if n == 0:
        return 1.0
    try:
        from scipy import stats
        res = stats.binomtest(min(n01, n10), n=n, p=0.5, alternative="two-sided")
        return round(float(res.pvalue), 6)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Export helpers (CSV, Markdown, LaTeX)
# ---------------------------------------------------------------------------

def _fmt_pm(mean: float, std: float, n: int) -> str:
    return f"{mean:.2f} ± {std:.2f}" if n > 1 else f"{mean:.2f}"


def write_reports(records: List[Dict], out_dir: Path, dataset: str, ref_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sort: ACCEPTED first, then Macro-F1 descending
    records.sort(key=lambda r: (r["status"] != "ACCEPTED", -r["f1_macro_mean"]))

    # 1. JSON
    with open(out_dir / "benchmark_detailed.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": dataset,
                "reference": ref_name,
                "environment": collect_environment(),
                "models": records,
            },
            f,
            indent=2,
        )

    # 2. CSV
    fieldnames = [
        "model", "status", "n_seeds", "seeds",
        "params_train_M", "params_deploy_M", "size_deploy_MB", "gmacs_deploy",
        "reparam_method", "reparam_max_diff",
        "acc_mean", "acc_std", "f1_macro_mean", "f1_macro_std",
        "prec_macro_mean", "rec_macro_mean", "f1_weighted_mean",
        "kappa_mean", "mcc_mean", "mold_f1_mean",
        "lat_fp32_ms", "fps_fp32_bs1", "fps_fp32_bs32",
        "lat_fp16_ms", "fps_fp16_bs1", "fps_fp16_bs32",
        "delta_f1_vs_ref", "ttest_p_vs_ref", "wilcoxon_p_vs_ref", "mcnemar_p_vs_ref",
    ]
    with open(out_dir / "benchmark_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            row = {k: r.get(k) for k in fieldnames}
            row["seeds"] = ",".join(map(str, r["seeds"]))
            w.writerow(row)

    # 3. Markdown
    md_lines = [
        f"# Unified A*/Q1 Benchmark Report (`{dataset}`)",
        "",
        "| # | Model | Status | Seeds | Params (M) | GMACs | Acc (%) | Macro-F1 (%) | ΔF1 vs Ref | p (t-test) | Lat FP32 (ms) | FPS FP32 | Lat FP16 (ms) | FPS FP16 | Reparam |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(records, 1):
        acc_s = _fmt_pm(r["acc_mean"], r["acc_std"], r["n_seeds"])
        f1_s = _fmt_pm(r["f1_macro_mean"], r["f1_macro_std"], r["n_seeds"])
        gmacs = f"{r['gmacs_deploy']:.4f}" if r["gmacs_deploy"] is not None else "N/A"
        df1 = f"{r['delta_f1_vs_ref']:+.2f}" if r["delta_f1_vs_ref"] is not None else "-"
        pval = f"{r['ttest_p_vs_ref']:.4f}" if r["ttest_p_vs_ref"] is not None else "-"
        l32 = f"{r['lat_fp32_ms']:.2f}" if r["lat_fp32_ms"] is not None else "-"
        f32 = f"{r['fps_fp32_bs1']:.1f}" if r["fps_fp32_bs1"] is not None else "-"
        l16 = f"{r['lat_fp16_ms']:.2f}" if r["lat_fp16_ms"] is not None else "-"
        f16 = f"{r['fps_fp16_bs1']:.1f}" if r["fps_fp16_bs1"] is not None else "-"
        md_lines.append(
            f"| {i} | `{r['model']}` | {r['status']} | {r['n_seeds']} | "
            f"{r['params_deploy_M']:.3f} | {gmacs} | {acc_s} | **{f1_s}** | "
            f"{df1} | {pval} | {l32} | {f32} | {l16} | {f16} | `{r['reparam_method']}` |"
        )
    with open(out_dir / "benchmark_table.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # 4. LaTeX (booktabs, ACCEPTED models only)
    accepted = [r for r in records if r["status"] == "ACCEPTED"]
    tex_lines = [
        r"\begin{table*}[t]",
        r"  \centering",
        f"  \\caption{{Unified deployment-reparameterized benchmark on \\texttt{{{dataset.replace('_', r'\_')}}} (mean $\\pm$ std).}}",
        f"  \\label{{tab:benchmark_{dataset}}}",
        r"  \begin{tabular}{lccccccc}",
        r"    \toprule",
        r"    \textbf{Model} & \textbf{Params (M)} $\downarrow$ & \textbf{GMACs} $\downarrow$ & \textbf{Acc (\%)} $\uparrow$ & \textbf{Macro-F1 (\%)} $\uparrow$ & \textbf{Lat FP32 (ms)} $\downarrow$ & \textbf{FPS (bs=1)} $\uparrow$ & \textbf{$p$-val} \\",
        r"    \midrule",
    ]
    for r in accepted:
        m_esc = r["model"].replace("_", r"\_")
        if r["model"] == ref_name:
            m_esc = rf"\textbf{{{m_esc}}}"
        gmacs = f"{r['gmacs_deploy']:.3f}" if r["gmacs_deploy"] is not None else "--"
        acc_s = f"${r['acc_mean']:.2f} \\pm {r['acc_std']:.2f}$" if r["n_seeds"] > 1 else f"${r['acc_mean']:.2f}$"
        f1_s = f"${r['f1_macro_mean']:.2f} \\pm {r['f1_macro_std']:.2f}$" if r["n_seeds"] > 1 else f"${r['f1_macro_mean']:.2f}$"
        l32 = f"{r['lat_fp32_ms']:.2f}" if r["lat_fp32_ms"] is not None else "--"
        f32 = f"{r['fps_fp32_bs1']:.1f}" if r["fps_fp32_bs1"] is not None else "--"
        pv = f"{r['ttest_p_vs_ref']:.3f}" if r["ttest_p_vs_ref"] is not None else "--"
        tex_lines.append(
            f"    {m_esc} & {r['params_deploy_M']:.2f} & {gmacs} & {acc_s} & {f1_s} & {l32} & {f32} & {pv} \\\\"
        )
    tex_lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"])
    with open(out_dir / "benchmark_table.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")


def main() -> None:
    args = parse_args()
    cfg = load_config(DATASET_CONFIGS[args.dataset])
    if args.data_root:
        cfg["data_root"] = args.data_root
    if args.num_workers is not None:
        cfg["num_workers"] = args.num_workers
    elif os.name == "nt":
        cfg["num_workers"] = 0
    cfg["data_root"] = ensure_dataset(args.dataset, cfg["data_root"])

    device = get_device(args.device)
    loaders = create_dataloaders(cfg, split_seed=SPLIT_SEED, loader_seed=SPLIT_SEED)
    class_names = loaders["class_names"]
    num_classes = loaders["num_classes"]
    input_size = cfg["input_size"]
    in_channels = cfg.get("in_channels", 3)

    discovered = discover_checkpoints(args)
    if not discovered:
        raise SystemExit("ERROR: No checkpoints found. Provide --runs-dir, --zips-dir, or --zip.")

    print(f"\n{'='*72}")
    print(f"  Unified A*/Q1 Benchmark Evaluation")
    print(f"  Dataset      : {args.dataset} ({num_classes} classes, test={loaders['split_sizes']['test']})")
    print(f"  Split SHA256 : {loaders['split_sha256'][:16]}...")
    print(f"  Device       : {device}")
    print(f"  Models found : {len(discovered)}  |  min_seeds={args.min_seeds}")
    print(f"{'='*72}\n")

    criterion = nn.CrossEntropyLoss().to(device)
    records: List[Dict] = []
    per_model_seed_f1: Dict[str, Dict[int, float]] = {}
    per_model_preds: Dict[str, Dict[int, Tuple[List[int], List[int]]]] = {}

    valid_models = set(list_models())
    for model_name, seed_entries in discovered.items():
        if model_name not in valid_models:
            print(f"⏭ Skipping unregistered/custom model '{model_name}' (not in models/).")
            continue
        print(f"▶ Evaluating {model_name} ({len(seed_entries)} seeds: {[s for s, _ in seed_entries]})...")
        seed_metrics: List[Dict] = []
        seed_f1_map: Dict[int, float] = {}
        seed_pred_map: Dict[int, Tuple[List[int], List[int]]] = {}
        deploy_info_ref: Optional[Dict] = None
        gmacs_val: Optional[float] = None
        bench_fp32: Optional[Dict] = None
        bench_fp16: Optional[Dict] = None

        for idx, (seed, src) in enumerate(seed_entries):
            ckpt = _load_ckpt_from_source(src)
            sd = ckpt["model_state_dict"] if (isinstance(ckpt, dict) and "model_state_dict" in ckpt) else ckpt

            model = build_model(
                model_name, num_classes=num_classes, in_channels=in_channels, pretrained=False
            ).to(device)
            model.load_state_dict(sd, strict=True)
            model.eval()

            deploy_model, d_info = reparameterize_for_deploy(
                model, input_size=input_size, in_channels=in_channels, verify=True
            )
            if d_info["reparam_verify_max_diff"] is not None and d_info["reparam_verify_max_diff"] > 1e-3:
                print(f"  [WARNING] {model_name} seed_{seed}: reparam max_diff={d_info['reparam_verify_max_diff']}")

            metrics, tracker = evaluate(
                deploy_model, loaders["test"], criterion, device, num_classes, class_names, use_amp=False
            )
            pc = tracker.per_class_metrics()
            mold_f1 = pc["mold"]["f1"] if "mold" in pc else None

            seed_metrics.append({"seed": seed, **metrics, "mold_f1": mold_f1})
            seed_f1_map[seed] = metrics["f1_macro"]
            seed_pred_map[seed] = (tracker.all_labels, tracker.all_preds)

            if idx == 0:
                deploy_info_ref = d_info
                gmacs_val = get_flops_gmacs(deploy_model, input_size, in_channels)
                if not args.no_benchmark:
                    bench_fp32 = benchmark_inference(
                        deploy_model, input_size=input_size, in_channels=in_channels,
                        device=device, warmup=args.benchmark_warmup, runs=args.benchmark_runs, use_amp=False,
                    )
                    if device.type == "cuda":
                        bench_fp16 = benchmark_inference(
                            deploy_model, input_size=input_size, in_channels=in_channels,
                            device=device, warmup=args.benchmark_warmup, runs=args.benchmark_runs, use_amp=True,
                        )

        per_model_seed_f1[model_name] = seed_f1_map
        per_model_preds[model_name] = seed_pred_map

        n = len(seed_metrics)
        ddof = 1 if n > 1 else 0
        accs = [m["accuracy"] for m in seed_metrics]
        f1s = [m["f1_macro"] for m in seed_metrics]
        precs = [m["precision_macro"] for m in seed_metrics]
        recs = [m["recall_macro"] for m in seed_metrics]
        f1w = [m["f1_weighted"] for m in seed_metrics]
        kappas = [m["kappa"] for m in seed_metrics]
        mccs = [m["mcc"] for m in seed_metrics]
        molds = [m["mold_f1"] for m in seed_metrics if m["mold_f1"] is not None]

        status = "ACCEPTED" if n >= args.min_seeds else f"INCOMPLETE ({n}/{args.min_seeds})"
        rec = {
            "model": model_name,
            "status": status,
            "n_seeds": n,
            "seeds": [m["seed"] for m in seed_metrics],
            "params_train_M": deploy_info_ref["params_train_M"],
            "params_deploy_M": deploy_info_ref["params_deploy_M"],
            "size_deploy_MB": deploy_info_ref["model_size_deploy_mb"],
            "gmacs_deploy": gmacs_val,
            "reparam_method": deploy_info_ref["reparam_method"],
            "reparam_max_diff": deploy_info_ref["reparam_verify_max_diff"],
            "acc_mean": round(float(np.mean(accs)), 4),
            "acc_std": round(float(np.std(accs, ddof=ddof)), 4),
            "f1_macro_mean": round(float(np.mean(f1s)), 4),
            "f1_macro_std": round(float(np.std(f1s, ddof=ddof)), 4),
            "prec_macro_mean": round(float(np.mean(precs)), 4),
            "rec_macro_mean": round(float(np.mean(recs)), 4),
            "f1_weighted_mean": round(float(np.mean(f1w)), 4),
            "kappa_mean": round(float(np.mean(kappas)), 4),
            "mcc_mean": round(float(np.mean(mccs)), 4),
            "mold_f1_mean": round(float(np.mean(molds)), 4) if molds else None,
            "lat_fp32_ms": bench_fp32["batch1_latency_mean_ms"] if bench_fp32 else None,
            "fps_fp32_bs1": bench_fp32["batch1_fps"] if bench_fp32 else None,
            "fps_fp32_bs32": bench_fp32["batch32_fps"] if bench_fp32 else None,
            "lat_fp16_ms": bench_fp16["batch1_latency_mean_ms"] if bench_fp16 else None,
            "fps_fp16_bs1": bench_fp16["batch1_fps"] if bench_fp16 else None,
            "fps_fp16_bs32": bench_fp16["batch32_fps"] if bench_fp16 else None,
            "per_seed": seed_metrics,
            "delta_f1_vs_ref": None,
            "ttest_p_vs_ref": None,
            "wilcoxon_p_vs_ref": None,
            "mcnemar_p_vs_ref": None,
        }
        records.append(rec)
        print(f"   → [{status}] Acc={_fmt_pm(rec['acc_mean'], rec['acc_std'], n)}% | "
              f"F1={_fmt_pm(rec['f1_macro_mean'], rec['f1_macro_std'], n)}% | "
              f"Params={rec['params_deploy_M']:.3f}M | GMACs={gmacs_val} | reparam={rec['reparam_method']}")

    # Paired statistical significance tests vs reference model
    ref_rec = next((r for r in records if r["model"] == args.reference), None)
    if ref_rec is not None:
        ref_f1_map = per_model_seed_f1[args.reference]
        ref_pred_map = per_model_preds[args.reference]
        for r in records:
            m = r["model"]
            r["delta_f1_vs_ref"] = round(r["f1_macro_mean"] - ref_rec["f1_macro_mean"], 4)
            if m == args.reference:
                continue
            common_seeds = sorted(set(per_model_seed_f1[m]) & set(ref_f1_map))
            if len(common_seeds) >= 2:
                va = [per_model_seed_f1[m][s] for s in common_seeds]
                vb = [ref_f1_map[s] for s in common_seeds]
                st = _paired_stats(va, vb)
                r["ttest_p_vs_ref"] = st["ttest_p"]
                r["wilcoxon_p_vs_ref"] = st["wilcoxon_p"]
            if common_seeds:
                yt_all, pa_all, pb_all = [], [], []
                for s in common_seeds:
                    yt, pa = per_model_preds[m][s]
                    _, pb = ref_pred_map[s]
                    yt_all.extend(yt)
                    pa_all.extend(pa)
                    pb_all.extend(pb)
                r["mcnemar_p_vs_ref"] = _mcnemar_p(yt_all, pa_all, pb_all)

    out_dir = Path(args.output_dir)
    write_reports(records, out_dir, args.dataset, args.reference)
    print(f"\nReports written to: {out_dir.resolve()}")
    print("  - benchmark_summary.csv")
    print("  - benchmark_table.md")
    print("  - benchmark_table.tex")
    print("  - benchmark_detailed.json")


if __name__ == "__main__":
    main()
