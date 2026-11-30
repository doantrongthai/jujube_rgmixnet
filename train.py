#!/usr/bin/env python3
from __future__ import annotations

import os

# Must be set BEFORE importing torch/CUDA so cuBLAS deterministic kernels activate properly.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from data import create_dataloaders
from download_data import ensure_dataset
from loss import build_loss
from models import build_model, list_models
from utils import (
    MetricTracker, MultiSeedLogger, TrainingLogger,
    collect_environment, count_parameters, get_flops_gmacs,
    get_model_size_mb, reparameterize_for_deploy, seed_everything,
    plot_confusion_matrix, plot_per_class_metrics, plot_training_curves,
)

DATASET_CONFIGS = {
    "jujube":         str(PROJECT_ROOT / "configs" / "jujube.yaml"),
    "jujube_ours":    str(PROJECT_ROOT / "configs" / "jujube_ours.yaml"),
    "fruitvision":    str(PROJECT_ROOT / "configs" / "fruitvision.yaml"),
    "sapota":         str(PROJECT_ROOT / "configs" / "sapota.yaml"),
    "jujube_healthy": str(PROJECT_ROOT / "configs" / "jujube_healthy.yaml"),
    "mango_dhds":     str(PROJECT_ROOT / "configs" / "mango_dhds.yaml"),
}
SPLIT_SEED = 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train JuFormer and standard baselines on jujube/fruit datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python train.py --dataset jujube_ours --model juformer --seed 1 2 3 4 5\n"
            "  python train.py --dataset jujube_ours --model juformer_x_gem --seed 0\n"
            "  python train.py --dataset jujube_ours --model edgenext_xx_small --seed 1 2 3 4 5\n"
            "  python train.py --dataset jujube --model juformer --seed 1 2 3 4 5\n"
        ),
    )
    p.add_argument("--dataset", required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument("--model", required=True,
                   help=f"Model name. Available: {list_models()}")
    p.add_argument("--loss", default="cross_entropy",
                   choices=["cross_entropy"])
    p.add_argument("--seed", type=int, nargs="+", required=True,
                   help="One or more training seeds (e.g. --seed 0 or --seed 1 2 3 4 5)")
    p.add_argument("--no-pretrained", action="store_true",
                   help="Disable ImageNet pretrained weights for torchvision/timm baselines")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--no-benchmark", action="store_true",
                   help="Skip inference benchmark (faster CI / ablation screening)")
    p.add_argument("--benchmark-warmup", type=int, default=50,
                   help="Warmup iterations before latency measurement")
    p.add_argument("--benchmark-runs", type=int, default=200,
                   help="Measurement iterations for latency benchmark")
    return p.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def get_run_dir(dataset: str, model: str, loss: str, seed: int) -> str:
    return os.path.join("runs", dataset, model, loss, f"seed_{seed}")


def write_json(path: str, data: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def build_optimizer(model: nn.Module, cfg: Dict):
    opt_name = cfg.get("optimizer", "adamw").lower()
    lr = cfg.get("lr", 1e-3)
    wd = cfg.get("weight_decay", 1e-4)
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unknown optimizer: {opt_name}")


def build_scheduler(optimizer, cfg: Dict, epochs: int):
    sched = cfg.get("lr_scheduler", "cosine").lower()
    warmup = cfg.get("warmup_epochs", 5)
    if sched == "cosine":
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs - warmup, 1), eta_min=1e-6
        )
        if warmup > 0:
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                [torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=0.1, total_iters=warmup), cos],
                milestones=[warmup],
            )
        return cos
    if sched == "step":
        milestones = cfg.get("step_milestones",
                             [int(epochs * 0.6), int(epochs * 0.85)])
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=0.1)
    if sched == "none":
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda e: 1.0)
    raise ValueError(f"Unknown scheduler: {sched}")


def train_one_epoch(model: nn.Module, loader, criterion, optimizer,
                    device: torch.device, num_classes: int,
                    class_names: List[str],
                    epoch: int = 0, total_epochs: int = 0,
                    scaler: Optional[torch.amp.GradScaler] = None) -> Dict:
    model.train()
    tracker = MetricTracker(num_classes, class_names)
    use_amp = scaler is not None and device.type == "cuda"

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        preds = outputs.argmax(dim=1)
        tracker.update(preds, labels, float(loss.item()), len(labels), logits=outputs)

    return tracker.summary()


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion, device: torch.device,
             num_classes: int, class_names: List[str],
             desc: str = "  Eval ",
             use_amp: bool = False) -> Tuple[Dict, MetricTracker]:
    model.eval()
    tracker = MetricTracker(num_classes, class_names)
    _amp = use_amp and device.type == "cuda"

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.amp.autocast("cuda", enabled=_amp):
            outputs = model(images)
            loss = criterion(outputs.float(), labels)
        preds = outputs.argmax(dim=1)
        tracker.update(preds, labels, float(loss.item()), len(labels), logits=outputs.float())

    return tracker.summary(), tracker


# ---------------------------------------------------------------------------
# Unified Edge AI efficiency benchmark (deployed / re-parameterized model)
# ---------------------------------------------------------------------------

def benchmark_inference(
    model: nn.Module,
    input_size: int,
    in_channels: int = 3,
    device: Optional[torch.device] = None,
    warmup: int = 50,
    runs: int = 200,
    use_amp: bool = False,
) -> Dict:
    """Measure bs=1 latency and bs=32 throughput under explicit precision."""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    use_cuda = device.type == "cuda"
    _amp_enabled = use_amp and use_cuda

    x1 = torch.randn(1, in_channels, input_size, input_size, device=device)
    x32 = torch.randn(32, in_channels, input_size, input_size, device=device)

    def _time_batch(x: torch.Tensor, n: int) -> List[float]:
        times = []
        if use_cuda:
            for _ in range(n):
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=_amp_enabled):
                        model(x)
                end_evt.record()
                torch.cuda.synchronize()
                times.append(start_evt.elapsed_time(end_evt))
        else:
            for _ in range(n):
                t0 = time.perf_counter()
                with torch.inference_mode():
                    model(x)
                times.append((time.perf_counter() - t0) * 1000.0)
        return times

    _time_batch(x1, warmup)
    times1 = sorted(_time_batch(x1, runs))
    mean1 = float(np.mean(times1))
    std1 = float(np.std(times1, ddof=1)) if len(times1) > 1 else 0.0
    p95_1 = float(np.percentile(times1, 95))
    fps1 = round(1000.0 / mean1, 1) if mean1 > 0 else 0.0

    _time_batch(x32, warmup)
    times32 = _time_batch(x32, max(runs // 4, 50))
    mean32 = float(np.mean(times32))
    fps32 = round(32 * 1000.0 / mean32, 1) if mean32 > 0 else 0.0

    if use_cuda:
        device_name = torch.cuda.get_device_name(device)
    else:
        import platform
        device_name = f"CPU ({platform.processor() or platform.machine()})"

    peak_mem_mb: Optional[float] = None
    if use_cuda:
        try:
            torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode():
                with torch.amp.autocast("cuda", enabled=_amp_enabled):
                    model(x1)
            torch.cuda.synchronize(device)
            peak_bytes = torch.cuda.max_memory_allocated(device)
            peak_mem_mb = round(peak_bytes / (1024 ** 2), 2)
        except Exception:
            peak_mem_mb = None

    return {
        "device": device_name,
        "input_size": input_size,
        "warmup_iters": warmup,
        "measurement_iters": runs,
        "inference_dtype": "fp16 (AMP)" if _amp_enabled else "fp32",
        "batch1_latency_mean_ms": round(mean1, 3),
        "batch1_latency_std_ms": round(std1, 3),
        "batch1_latency_p95_ms": round(p95_1, 3),
        "batch1_fps": fps1,
        "batch32_fps": fps32,
        "peak_gpu_mem_mb": peak_mem_mb,
        "meets_realtime_30fps": fps1 >= 30.0,
    }


def print_efficiency_report(eff: Dict) -> None:
    print(f"\n{'='*65}")
    print("  Edge AI Efficiency Metrics (Deploy / Reparameterized)")
    print(f"{'='*65}")
    if eff.get("params_train") and eff["params_train"] != eff["params_deploy"]:
        print(f"  Params (train)  : {eff['params_train']:,} ({eff['params_train_M']:.4f} M)")
    print(f"  Params (deploy) : {eff['params_deploy']:,} ({eff['params_deploy_M']:.4f} M)")
    print(f"  Reparam method  : {eff.get('reparam_method', 'none')} "
          f"(max_diff={eff.get('reparam_verify_max_diff')})")
    print(f"  Model size      : {eff['model_size_mb']:.3f} MB")
    if eff.get("flops_gmacs") is not None:
        print(f"  FLOPs (deploy)  : {eff['flops_gmacs']:.4f} G MACs")
    else:
        print("  FLOPs (deploy)  : N/A (install ptflops or thop)")

    for label, key in [("FP32", "benchmark_fp32"), ("FP16 (AMP)", "benchmark_fp16")]:
        if key in eff:
            b = eff[key]
            rt = "YES" if b["meets_realtime_30fps"] else "NO"
            print(f"  [{label:10s}]   : {b['batch1_latency_mean_ms']:.2f} ± "
                  f"{b['batch1_latency_std_ms']:.2f} ms (p95={b['batch1_latency_p95_ms']:.2f}) | "
                  f"{b['batch1_fps']:.1f} FPS (bs=1) | {b['batch32_fps']:.1f} FPS (bs=32) | RT={rt}")
    print(f"{'='*65}")


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def compute_class_weights(loader, num_classes: int,
                          device: torch.device) -> torch.Tensor:
    """Inverse-frequency class weights w_c = N / (C * n_c) from training subset."""
    subset = loader.dataset
    targets = [subset.dataset.targets[i] for i in subset.indices]
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for t in targets:
        counts[int(t)] += 1
    total = counts.sum()
    weights = torch.zeros(num_classes, dtype=torch.float32)
    nonzero = counts > 0
    weights[nonzero] = total / (num_classes * counts[nonzero])
    print(f"  Class weights: {weights.tolist()}")
    return weights.to(device)


def print_model_info(model_name: str, model: nn.Module, cfg: Dict, pretrained: bool) -> None:
    params = count_parameters(model, trainable_only=True)
    print(f"\n  Model     : {model_name} (pretrained={pretrained})")
    print(f"  Params    : {params:,} ({params / 1e6:.4f} M)")
    print(f"  Input     : {cfg['input_size']}x{cfg['input_size']}")
    print(f"  Classes   : {cfg['num_classes']} ({cfg['class_names']})")


def run_seed(seed: int, cfg: Dict, args,
             device: torch.device,
             class_weights: Optional[torch.Tensor] = None) -> Dict:
    num_classes = cfg["num_classes"]
    epochs = cfg["epochs"]
    input_size = cfg["input_size"]
    in_channels = cfg.get("in_channels", 3)
    pretrained = not args.no_pretrained

    run_dir = get_run_dir(args.dataset, args.model, args.loss, seed)
    os.makedirs(run_dir, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  Seed {seed} | dataset={args.dataset} "
          f"model={args.model} loss={args.loss}")
    print(f"  Run dir: {run_dir}")
    print(f"{'='*65}")

    seed_everything(seed)

    loaders = create_dataloaders(cfg, split_seed=SPLIT_SEED, loader_seed=seed)
    class_names = loaders["class_names"]

    model = build_model(
        args.model, num_classes, in_channels=in_channels, pretrained=pretrained
    ).to(device)

    if seed == args.seed[0]:
        print_model_info(args.model, model, cfg, pretrained)

    loss_cfg = cfg.get("loss", {})
    loss_cfg_clean = {k: v for k, v in loss_cfg.items() if k != "name"}
    if class_weights is not None:
        loss_cfg_clean["class_weights"] = class_weights
    criterion = build_loss("cross_entropy", num_classes=num_classes,
                           loss_cfg=loss_cfg_clean).to(device)

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, epochs)

    logger = TrainingLogger(run_dir, seed)
    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_val_f1 = -float("inf")
    best_val_acc = 0.0

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    print(f"\n  Training for {epochs} epochs...")
    logger.start_training()
    epoch_bar = tqdm(range(1, epochs + 1), desc=f"  Seed {seed}", unit="ep",
                     dynamic_ncols=True, file=sys.stderr)
    for epoch in epoch_bar:
        train_metrics = train_one_epoch(
            model, loaders["train"], criterion, optimizer,
            device, num_classes, class_names,
            epoch=epoch, total_epochs=epochs, scaler=scaler)
        val_metrics, _ = evaluate(
            model, loaders["val"], criterion, device, num_classes, class_names,
            desc=f"  Val   {epoch:>3}/{epochs}")
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        is_best = logger.log_epoch(epoch, train_metrics, val_metrics, current_lr)
        epoch_bar.set_postfix(
            tr_acc=f"{train_metrics['accuracy']:.1f}%",
            val_f1=f"{val_metrics.get('f1_macro', 0):.1f}%",
            val_acc=f"{val_metrics['accuracy']:.1f}%",
            lr=f"{current_lr:.1e}",
            best=" *" if is_best else "",
            refresh=True,
        )
        if is_best:
            best_state = copy.deepcopy(model.state_dict())
            best_val_loss = val_metrics["loss"]
            best_val_f1 = val_metrics.get("f1_macro", 0.0)
            best_val_acc = val_metrics["accuracy"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": best_state,
                "val_f1_macro": best_val_f1,
                "val_loss": best_val_loss,
                "seed": seed,
                "config": {
                    "model": args.model,
                    "dataset": args.dataset,
                    "num_classes": num_classes,
                    "input_size": input_size,
                    "pretrained": pretrained,
                },
            }, os.path.join(run_dir, "best.pth"))

    logger.save_history()
    epoch_bar.close()
    history = logger.get_history()
    plot_training_curves(
        history, save_path=os.path.join(run_dir, "training_curves.png"))

    train_summary = logger.training_summary()
    print(f"\n  Best epoch       : {train_summary['best_epoch']}  "
          f"(val macro F1 = {train_summary['best_val_f1']:.2f}%  "
          f"val loss = {train_summary['best_val_loss']:.6f})")
    print(f"  Total train time : {train_summary['total_train_time_min']:.1f} min  "
          f"({train_summary['mean_epoch_time_s']:.1f} s/epoch)")

    print(f"\n  Best val macro F1: {best_val_f1:.2f}%  "
          f"acc: {best_val_acc:.2f}%  (checkpoint loaded for test)")
    model.load_state_dict(best_state)

    # -----------------------------------------------------------------------
    # Reparameterize a clean deploy copy for fair A*/Q1 evaluation & benchmark
    # (original best.pth remains canonical / unfused for strict checkpoint loading)
    # -----------------------------------------------------------------------
    deploy_model, deploy_info = reparameterize_for_deploy(
        model, input_size=input_size, in_channels=in_channels, verify=True
    )

    test_criterion = nn.CrossEntropyLoss().to(device)
    test_metrics, test_tracker = evaluate(
        deploy_model, loaders["test"], test_criterion, device,
        num_classes, class_names, use_amp=False,
    )
    test_tracker.print_report(split=f"Test FP32 (seed={seed})")

    test_metrics_fp16: Optional[Dict] = None
    if device.type == "cuda":
        test_metrics_fp16, _ = evaluate(
            deploy_model, loaders["test"], test_criterion, device,
            num_classes, class_names, use_amp=True,
        )

    # Save per-sample predictions for paired statistical significance tests (McNemar)
    write_json(
        os.path.join(run_dir, "test_predictions.json"),
        {
            "seed": seed,
            "class_names": class_names,
            "y_true": test_tracker.all_labels,
            "y_pred": test_tracker.all_preds,
        },
    )

    cm = test_tracker.confusion_matrix()
    plot_confusion_matrix(
        cm, class_names,
        save_path=os.path.join(run_dir, "confusion_matrix.png"))
    plot_per_class_metrics(
        test_tracker.per_class_metrics(),
        save_path=os.path.join(run_dir, "per_class_metrics.png"))

    efficiency: Dict = {
        "params": deploy_info["params_deploy"],
        "params_M": deploy_info["params_deploy_M"],
        "params_train": deploy_info["params_train"],
        "params_train_M": deploy_info["params_train_M"],
        "params_deploy": deploy_info["params_deploy"],
        "params_deploy_M": deploy_info["params_deploy_M"],
        "reparam_method": deploy_info["reparam_method"],
        "reparam_verify_max_diff": deploy_info["reparam_verify_max_diff"],
        "model_size_mb": deploy_info["model_size_deploy_mb"],
        "flops_gmacs": get_flops_gmacs(deploy_model, input_size, in_channels),
    }

    if not args.no_benchmark:
        bench_fp32 = benchmark_inference(
            deploy_model,
            input_size=input_size,
            in_channels=in_channels,
            device=device,
            warmup=args.benchmark_warmup,
            runs=args.benchmark_runs,
            use_amp=False,
        )
        efficiency["benchmark_fp32"] = bench_fp32
        efficiency["benchmark"] = bench_fp32  # matched with primary FP32 test metrics
        if device.type == "cuda":
            efficiency["benchmark_fp16"] = benchmark_inference(
                deploy_model,
                input_size=input_size,
                in_channels=in_channels,
                device=device,
                warmup=args.benchmark_warmup,
                runs=args.benchmark_runs,
                use_amp=True,
            )

    print_efficiency_report(efficiency)

    result = {
        "seed": seed,
        "best_val_f1": round(best_val_f1, 4),
        "best_val_acc": round(best_val_acc, 4),
        "training": train_summary,
        "test": test_metrics,
        "test_fp16": test_metrics_fp16,
        "per_class": test_tracker.per_class_metrics(),
        "efficiency": efficiency,
    }
    write_json(os.path.join(run_dir, "test_results.json"), result)

    return test_metrics


def main() -> None:
    args = parse_args()

    config_path = DATASET_CONFIGS[args.dataset]
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    cfg = load_config(config_path)
    if args.data_root:
        cfg["data_root"] = args.data_root
    if args.epochs:
        cfg["epochs"] = args.epochs

    device = get_device(args.device)

    print(f"\n{'='*65}")
    print(f"  Fruit / Jujube Classification")
    print(f"  Dataset : {args.dataset}")
    print(f"  Model   : {args.model}")
    print(f"  Loss    : {args.loss}")
    print(f"  Seeds   : {args.seed}")
    print(f"  Device  : {device}")
    print(f"  Epochs  : {cfg['epochs']}")
    print(f"  Split   : 70/15/15 (seed={SPLIT_SEED}, fixed)")
    print(f"{'='*65}")

    cfg["data_root"] = ensure_dataset(args.dataset, cfg["data_root"])

    print(f"\n  Creating 70/15/15 stratified split (seed={SPLIT_SEED})...")
    _meta_loaders = create_dataloaders(cfg, split_seed=SPLIT_SEED)
    sizes = _meta_loaders["split_sizes"]
    print(f"  Train: {sizes['train']} | Val: {sizes['val']} | Test: {sizes['test']}")
    print(f"  Split SHA-256: {_meta_loaders['split_sha256'][:16]}...")

    cfg["num_classes"] = _meta_loaders["num_classes"]
    cfg["class_names"] = _meta_loaders["class_names"]
    print(f"  Classes ({cfg['num_classes']}): {cfg['class_names']}")

    write_json(
        os.path.join("runs", args.dataset, args.model, args.loss, "split_info.json"),
        {
            "split_seed": SPLIT_SEED,
            "split_sha256": _meta_loaders["split_sha256"],
            "sizes": sizes,
            "class_names": _meta_loaders["class_names"],
            "files": _meta_loaders["split_files"],
        },
    )

    class_weights = compute_class_weights(
        _meta_loaders["train"], cfg["num_classes"], device
    )

    multi_logger = MultiSeedLogger()

    for seed in args.seed:
        test_metrics = run_seed(seed, cfg, args, device, class_weights=class_weights)
        multi_logger.add(seed, test_metrics)

    if len(args.seed) > 1:
        multi_logger.print_summary(args.model, args.loss, args.dataset)

    summary_path = os.path.join(
        "runs", args.dataset, args.model, args.loss, "summary.json"
    )
    multi_logger.save(summary_path, args.model, args.loss, args.dataset)
    print(f"  Summary saved → {summary_path}")

    env = collect_environment()
    write_json(
        os.path.join("runs", args.dataset, args.model, args.loss, "environment.json"),
        env,
    )


if __name__ == "__main__":
    main()
