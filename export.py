#!/usr/bin/env python3
"""Export RG-MixNet and benchmark baselines to self-contained ONNX (opset 13).

Automatically applies analytical structural re-parameterization (MRDW / RepVGG)
before ONNX export, verifies graph validity via ``onnx.checker``, and checks
numerical parity against PyTorch FP32 via ONNX Runtime when installed.

Examples:
    python export.py --model rg_mixnet --weights runs/jujube_ours/rg_mixnet/cross_entropy/seed_1/best.pth
    python export.py --model rg_mixnet --num-classes 6 --output outputs/onnx/rg_mixnet_j12k.onnx
    python export.py --export-all --num-classes 5
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from models import build_model, list_archs
from utils.deploy import reparameterize_for_deploy


def export_single_onnx(
    model_name: str,
    weights_path: Optional[str] = None,
    output_path: Optional[str] = None,
    input_size: int = 224,
    num_classes: int = 5,
    opset: int = 13,
    pretrained: bool = False,
) -> Optional[str]:
    if output_path is None:
        os.makedirs("outputs/onnx", exist_ok=True)
        output_path = f"outputs/onnx/{model_name}_{input_size}x{input_size}.onnx"
    else:
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    print("=" * 70)
    print("ONNX EXPORTER - JETSON ORIN NANO DEPLOYMENT")
    print("=" * 70)
    print(f"Model Architecture : {model_name}")
    print(f"Weights Checkpoint : {weights_path if weights_path else 'None (Profiling mode)'}")
    print(f"Input Resolution   : 1x3x{input_size}x{input_size} ({num_classes} classes)")
    print(f"Output ONNX Path   : {output_path}")
    print(f"ONNX Opset         : {opset}")
    print("=" * 70)

    if weights_path:
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict):
            ckpt_nc = checkpoint.get("config", {}).get("num_classes")
            if ckpt_nc is not None:
                num_classes = int(ckpt_nc)
            state_dict = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint

        model = build_model(model_name, num_classes=num_classes, pretrained=False)
        clean_sd = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }
        model.load_state_dict(clean_sd, strict=True)
        print(f"[OK] Checkpoint loaded (strict=True, num_classes={num_classes}).")
    else:
        model = build_model(model_name, num_classes=num_classes, pretrained=pretrained)
        print("[WARN] No --weights provided; exporting initialized weights (profiling only).")

    model.eval()
    deploy_model, info = reparameterize_for_deploy(
        model, input_size=input_size, in_channels=3, verify=True
    )
    print(
        f"[OK] Deploy graph ready | method={info['reparam_method']} | "
        f"params={info['params_deploy']:,} ({info['params_deploy_M']:.4f} M) | "
        f"fusion_max_diff={info['reparam_verify_max_diff']}"
    )

    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    try:
        import onnx

        data_file = output_path + ".data"
        if os.path.exists(data_file):
            os.remove(data_file)

        torch.onnx.export(
            deploy_model,
            dummy,
            output_path,
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamo=False,
        )

        # Ensure single self-contained ONNX file (no external .onnx.data sidecar)
        onnx_model = onnx.load(output_path, load_external_data=True)
        if os.path.exists(data_file):
            os.remove(data_file)
        onnx.save_model(onnx_model, output_path, save_as_external_data=False)
        onnx.checker.check_model(output_path)
        print(f"[OK] Self-contained ONNX verified with onnx.checker: {output_path}")

        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
            probe = torch.rand(
                1, 3, input_size, input_size,
                generator=torch.Generator().manual_seed(0),
            )
            with torch.no_grad():
                ref = deploy_model(probe).numpy()
            out = sess.run(None, {sess.get_inputs()[0].name: probe.numpy()})[0]
            max_diff = float(abs(ref - out).max())
            mae = float(abs(ref - out).mean())
            print(f"[OK] PyTorch vs ONNX Runtime FP32: max_diff={max_diff:.2e}, mae={mae:.2e}")
        except ImportError:
            print("[INFO] onnxruntime not installed; numerical parity check skipped.")

        size_kb = os.path.getsize(output_path) / 1024.0
        print(f"ONNX File Size     : {size_kb:.2f} KB ({size_kb / 1024.0:.2f} MB)\n")
        return output_path

    except Exception as exc:
        print(f"[ERROR] ONNX export failed for {model_name}: {exc}")
        return None


def export_all_models(
    output_dir: str = "outputs/onnx",
    input_size: int = 224,
    num_classes: int = 5,
    opset: int = 13,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    archs = sorted(list_archs())
    print(f"\n[INFO] Exporting {len(archs)} core architectures: {archs}\n")
    results = {}
    for name in archs:
        out_path = os.path.join(output_dir, f"{name}_{input_size}x{input_size}.onnx")
        p = export_single_onnx(
            model_name=name,
            weights_path=None,
            output_path=out_path,
            input_size=input_size,
            num_classes=num_classes,
            opset=opset,
        )
        results[name] = "SUCCESS" if p else "FAILED"

    print("=" * 70)
    print("BATCH EXPORT SUMMARY")
    print("=" * 70)
    for k, v in results.items():
        print(f"  {k:24s}: {v}")
    print("=" * 70)


def main() -> None:
    p = argparse.ArgumentParser(description="Export RG-MixNet and baselines to ONNX")
    p.add_argument("--model", type=str, default="rg_mixnet", help="Model name (e.g. rg_mixnet, efficientnet_b0)")
    p.add_argument("--weights", type=str, default=None, help="Path to trained best.pth checkpoint")
    p.add_argument("--size", type=int, default=224, help="Input resolution (default: 224)")
    p.add_argument("--num-classes", type=int, default=5, help="Number of output classes (5 or 6)")
    p.add_argument("--output", type=str, default=None, help="Target ONNX output file path")
    p.add_argument("--opset", type=int, default=13, help="ONNX opset version (default: 13)")
    p.add_argument("--export-all", action="store_true", help="Batch export all 17 core architectures")
    args = p.parse_args()

    if args.export_all:
        export_all_models(input_size=args.size, num_classes=args.num_classes, opset=args.opset)
    else:
        path = export_single_onnx(
            model_name=args.model,
            weights_path=args.weights,
            output_path=args.output,
            input_size=args.size,
            num_classes=args.num_classes,
            opset=args.opset,
        )
        if path is None:
            sys.exit(1)


if __name__ == "__main__":
    main()
