"""Model registry for RG-MixNet and all 16 benchmark baselines.

Scans all model modules in ``models/`` and exposes a unified factory API
supporting canonical paper names, ablation variants, and legacy checkpoint aliases.

Example usage:
    --model rg_mixnet              Proposed RG-MixNet (83.9 K deployed params)
    --model rg_mixnet_no_gcm       Ablation: without GCM
    --model efficientnet_b0        ImageNet-1K pretrained CNN baseline
    --model ju_lite_mobile_att     Jujube-specific baseline
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import List, Optional

_VARIANTS: dict = {}
_MODULES: dict = {}
_ALIASES: dict = {}


def _scan() -> None:
    models_dir = Path(__file__).parent
    for f in sorted(models_dir.glob("*.py")):
        if f.name.startswith("_"):
            continue
        try:
            mod = import_module(f"models.{f.stem}")
        except Exception as exc:
            print(f"[models] skip {f.name}: {exc}")
            continue

        if not (hasattr(mod, "ARCH_NAME")
                and hasattr(mod, "build_model")
                and hasattr(mod, "MODEL_CONFIGS")):
            continue

        arch = mod.ARCH_NAME
        _MODULES[arch] = mod

        for variant in mod.MODEL_CONFIGS:
            _VARIANTS[variant] = mod

        default = getattr(mod, "DEFAULT_VARIANT", list(mod.MODEL_CONFIGS)[-1])
        for key in (arch, arch.lower()):
            _ALIASES.setdefault(key, default)
        for alias in getattr(mod, "ARCH_ALIASES", []):
            _ALIASES.setdefault(alias, default)
        for legacy, target in getattr(mod, "LEGACY_ALIASES", {}).items():
            _ALIASES.setdefault(legacy, target)


_scan()


def build_model(
    name: str,
    num_classes: int,
    in_channels: int = 3,
    **kwargs,
):
    """Build a model by canonical variant name or alias."""
    if name in _VARIANTS:
        return _VARIANTS[name].build_model(
            name=name, num_classes=num_classes,
            in_channels=in_channels, **kwargs,
        )
    if name in _ALIASES:
        variant = _ALIASES[name]
        return _VARIANTS[variant].build_model(
            name=variant, num_classes=num_classes,
            in_channels=in_channels, **kwargs,
        )
    raise ValueError(
        f"Model '{name}' not found.\n"
        f"  Available variants: {sorted(_VARIANTS)}\n"
        f"  Available aliases : {sorted(_ALIASES)}"
    )


def get_model(
    name: str,
    num_classes: int = 5,
    in_channels: int = 3,
    **kwargs,
):
    """Convenience alias matching FloodEdgeNet's ``get_model`` API."""
    return build_model(name=name, num_classes=num_classes, in_channels=in_channels, **kwargs)


def list_models(include_aliases: bool = False) -> List[str]:
    """Return canonical registered variant names (and optional aliases)."""
    if include_aliases:
        return sorted(set(_VARIANTS) | set(_ALIASES))
    return sorted(_VARIANTS)


def list_archs() -> List[str]:
    """One entry per registered model architecture file."""
    return sorted(_MODULES)


def list_variants(arch_name: str) -> List[str]:
    """All canonical variant names belonging to *arch_name*."""
    mod = _MODULES.get(arch_name)
    if mod is None:
        return []
    return [v for v, m in _VARIANTS.items() if m is mod]


def model_params_M(name: str) -> Optional[float]:
    if name in _VARIANTS:
        mod, key = _VARIANTS[name], name
    elif name in _ALIASES:
        key = _ALIASES[name]
        mod = _VARIANTS.get(key)
    else:
        return None
    return mod.MODEL_CONFIGS.get(key, {}).get("params_M")
