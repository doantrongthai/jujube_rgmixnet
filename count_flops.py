#!/usr/bin/env python3
"""Count post-fusion parameters and FLOPs/MACs for all registered models."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from models import build_model, list_archs, list_variants
from utils.deploy import get_flops_gmacs, reparameterize_for_deploy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count deployed model parameters and FLOPs")
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--in-channels", type=int, default=3)
    parser.add_argument("--num-classes", type=int, default=5)
    parser.add_argument("--include-ablations", action="store_true",
                        help="Also profile all 11 RG-MixNet ablation variants")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 84)
    print(f"  Post-Fusion Complexity at {args.in_channels}x{args.input_size}x{args.input_size} ({args.num_classes} classes)")
    print("=" * 84)
    print(f"  {'Model':<26} {'Params':>11} {'Params (M)':>11} {'FLOPs (M)':>11} {'Reparam':>10}")
    print("-" * 84)

    for arch_name in list_archs():
        variants = list_variants(arch_name)
        if arch_name == "rg_mixnet" and not args.include_ablations:
            variants = ["rg_mixnet"]
        for name in variants:
            model = build_model(name, num_classes=args.num_classes, in_channels=args.in_channels, pretrained=False)
            deploy_model, info = reparameterize_for_deploy(
                model, input_size=args.input_size, in_channels=args.in_channels, verify=False
            )
            gmacs = get_flops_gmacs(deploy_model, args.input_size, args.in_channels)
            flops_m = f"{gmacs * 2000.0:.1f}" if gmacs is not None else "N/A"
            reparam = "fused" if info["reparam_method"] != "none" else "none"
            print(
                f"  {name:<26} {info['params_deploy']:>11,} "
                f"{info['params_deploy_M']:>11.4f} {flops_m:>11} {reparam:>10}"
            )
    print("=" * 84)


if __name__ == "__main__":
    main()
