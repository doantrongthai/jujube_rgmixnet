#!/usr/bin/env python3
"""Count parameters and MACs/FLOPs for every registered model variant."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from models import build_model, list_archs, list_variants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count registered model complexity")
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--in-channels", type=int, default=3)
    parser.add_argument("--num-classes", type=int, default=5)
    return parser.parse_args()


def require_ptflops():
    try:
        import ptflops
    except ImportError as exc:
        raise SystemExit("ptflops is required: pip install ptflops") from exc
    return ptflops


def parse_gmacs(macs_str: str) -> float:
    parts = macs_str.split()
    value = float(parts[0])
    unit = parts[1] if len(parts) > 1 else ""
    if "G" in unit:
        return value
    if "M" in unit:
        return value / 1_000.0
    if "K" in unit:
        return value / 1_000_000.0
    return value / 1_000_000_000.0


def analyze(arch_name: str, variants: list, input_size: int, in_channels: int,
            num_classes: int, ptflops_module):
    print(f"\n{'=' * 72}")
    print(f"  {arch_name}")
    print(f"{'=' * 72}")
    results = []
    for name in variants:
        model = build_model(name, num_classes=num_classes, in_channels=in_channels)
        model.eval()
        params = sum(p.numel() for p in model.parameters())

        macs_str, _ = ptflops_module.get_model_complexity_info(
            model,
            input_res=(in_channels, input_size, input_size),
            verbose=False,
            print_per_layer_stat=False,
        )
        gmacs = parse_gmacs(macs_str)
        results.append((name, params, gmacs, macs_str))
        print(
            f"  {name:<22} params: {params:>10,} "
            f"({params * 4 / 1024:>8.1f} KB) | "
            f"MACs: {macs_str:<12} GMACs: {gmacs:.4f}"
        )
    return results


def main() -> None:
    args = parse_args()
    ptflops_module = require_ptflops()

    print("=" * 72)
    print(
        f"  Model complexity at {args.in_channels}x"
        f"{args.input_size}x{args.input_size}"
    )
    print("=" * 72)

    for arch_name in list_archs():
        variants = list_variants(arch_name)
        analyze(
            arch_name, variants,
            args.input_size, args.in_channels, args.num_classes,
            ptflops_module,
        )


if __name__ == "__main__":
    main()
