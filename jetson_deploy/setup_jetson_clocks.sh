#!/usr/bin/env bash
# setup_jetson_clocks.sh — Lock Jetson Orin Nano Super power mode, clocks & fan
# Usage:
#   bash setup_jetson_clocks.sh [MAXN|15W|25W]

set -euo pipefail

REQ_MODE="${1:-MAXN}"
CONF="/etc/nvpmodel.conf"

echo "================================================================================"
echo "  NVIDIA Jetson Orin Nano Super — Clock & Power Mode Setup (Requested: ${REQ_MODE})"
echo "================================================================================"

if [ -r /proc/device-tree/model ]; then
    echo "  Board   : $(tr -d '\0' < /proc/device-tree/model)"
fi
if [ -r /etc/nv_tegra_release ]; then
    echo "  L4T     : $(head -n 1 /etc/nv_tegra_release)"
fi

if command -v nvpmodel >/dev/null 2>&1 && [ -r "${CONF}" ]; then
    MODE_ID=""
    case "${REQ_MODE^^}" in
        MAXN|MAXN_SUPER)
            MODE_ID=$(grep -E '< POWER_MODEL ID=[0-9]+ NAME=.*MAXN_SUPER' "${CONF}" | head -n 1 | sed -E 's/.*ID=([0-9]+).*/\1/' || true)
            if [ -z "${MODE_ID}" ]; then
                MODE_ID=$(grep -E '< POWER_MODEL ID=[0-9]+ NAME=.*MAXN' "${CONF}" | head -n 1 | sed -E 's/.*ID=([0-9]+).*/\1/' || true)
            fi
            ;;
        25W)
            MODE_ID=$(grep -E '< POWER_MODEL ID=[0-9]+ NAME=.*25W' "${CONF}" | head -n 1 | sed -E 's/.*ID=([0-9]+).*/\1/' || true)
            ;;
        15W)
            MODE_ID=$(grep -E '< POWER_MODEL ID=[0-9]+ NAME=.*15W' "${CONF}" | head -n 1 | sed -E 's/.*ID=([0-9]+).*/\1/' || true)
            ;;
    esac

    if [ -n "${MODE_ID}" ]; then
        echo "  Applying: sudo nvpmodel -m ${MODE_ID}"
        sudo nvpmodel -m "${MODE_ID}" || echo "  [WARN] nvpmodel -m ${MODE_ID} returned non-zero (continuing)"
    else
        echo "  [WARN] Could not match power mode '${REQ_MODE}' in ${CONF}; keeping current mode."
    fi
    echo "  Active  : $(nvpmodel -q 2>/dev/null | tr '\n' ' ' || true)"
else
    echo "  [WARN] nvpmodel not available on this host."
fi

if command -v jetson_clocks >/dev/null 2>&1; then
    echo "  Locking clocks: sudo jetson_clocks"
    sudo jetson_clocks || echo "  [WARN] jetson_clocks failed (continuing)"
    sudo jetson_clocks --fan >/dev/null 2>&1 || true
    echo "  Clocks locked & fan maximized."
else
    echo "  [WARN] jetson_clocks not available."
fi

echo "--------------------------------------------------------------------------------"
echo "  Disk / RAM / Swap status:"
df -h . | tail -n 1 | awk '{print "  Disk Free : " $4 " / " $2 " (" $5 " used)"}'
free -h | awk 'NR==2{print "  RAM       : " $2 " total, " $7 " available"} NR==3{print "  Swap      : " $2 " total, " $4 " free"}'

echo "--------------------------------------------------------------------------------"
echo "  Checking Python + TensorRT + CUDA runtime visibility:"
python3 - <<'PY'
import sys, os
for m in (10, 11, 12, 13):
    p = f"/usr/lib/python3.{m}/dist-packages"
    if os.path.isdir(p) and p not in sys.path:
        sys.path.append(p)
import numpy as np
print(f"  Python    : {sys.version.split()[0]} | NumPy: {np.__version__}")
try:
    import tensorrt as trt
    print(f"  TensorRT  : {trt.__version__}")
except Exception as e:
    print(f"  [ERROR] TensorRT import failed: {e}")
    sys.exit(1)
try:
    import onnxruntime as ort
    print(f"  ORT       : {ort.__version__} ({ort.get_available_providers()})")
except Exception:
    print("  ORT       : not installed (optional; TensorRT native will run)")
try:
    import cv2
    print(f"  OpenCV    : {cv2.__version__}")
except Exception:
    print("  OpenCV    : not installed (will use PIL fallback)")
PY
echo "================================================================================"
