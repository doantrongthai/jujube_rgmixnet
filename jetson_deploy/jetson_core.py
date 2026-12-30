#!/usr/bin/env python3
"""
jetson_core.py — Zero-PyCUDA NVIDIA Jetson Orin Nano Super TensorRT (8.x & 10.x)
and ONNX Runtime deployment & benchmarking engine for RG-MixNet.

Metric coverage:
  - 6-stage E2E pipeline breakdown: Pre, H2D, GPU Compute, D2H, Post, Full-Pipeline E2E + FPS.
  - Tail-latency determinism: Mean, Std, CV%, P50, P90, P95, P99, Jitter (P99/P50), GPU/E2E/Pipeline FPS.
  - Full 3-rail INA3221 power (`VDD_IN`, `VDD_CPU_GPU_CV`, `VDD_SOC`), idle baseline, net dynamic power,
    and per-image energy (mJ).
  - Memory & Cold-Start: ONNX MB, Engine MB, Workspace MB, VRAM Delta MB, Host RAM RSS MB, Load ms.
  - Thermal stability: GPU/CPU/Tj temperatures, throttling flag (>=85C), and sustained thermal soak helper.
  - Numerical deployment fidelity: direct TensorRT vs ONNX Runtime FP32 logit MAE, max diff, and top-1 agreement.
  - Engine caching: cached `.engine` files and shared `timing_cache.bin` are reused unless `--rebuild-engines` is set.
"""

from __future__ import annotations

import csv
import ctypes
import ctypes.util
import gc
import glob
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


# ─────────────────────────────────────────────────────────────────────────────
# 1. System Path Bootstrap (expose system TensorRT inside Python venvs)
# ─────────────────────────────────────────────────────────────────────────────

def ensure_system_tensorrt_path() -> None:
    """Append Debian/Ubuntu JetPack dist-packages so `import tensorrt` works inside venvs."""
    candidates = []
    for minor in (10, 11, 12, 13, 14):
        candidates.append(f"/usr/lib/python3.{minor}/dist-packages")
        candidates.append(f"/usr/local/lib/python3.{minor}/dist-packages")
    candidates.append("/usr/lib/python3/dist-packages")
    for p in candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.append(p)


ensure_system_tensorrt_path()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Safe System Readers, RAM RSS, Thermal & Environment Snapshot
# ─────────────────────────────────────────────────────────────────────────────

def read_text_safe(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip().replace("\x00", "")
    except Exception:
        return None


def read_process_rss_mb() -> Optional[float]:
    """Read current Linux process Resident Set Size (VmRSS) in MB (zero dependencies)."""
    txt = read_text_safe("/proc/self/status")
    if not txt:
        return None
    for line in txt.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return round(float(parts[1]) / 1024.0, 2)
                except ValueError:
                    return None
    return None


def run_shell_capture(cmd: List[str], timeout: float = 5.0) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=timeout)
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return None


def read_thermal_snapshot() -> Dict[str, Any]:
    """Read live temperatures from Jetson thermal zones (/sys/devices/virtual/thermal)."""
    zones: Dict[str, float] = {}
    for t_path in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*/type")):
        zdir = os.path.dirname(t_path)
        ztype = (read_text_safe(t_path) or "").strip()
        temp_str = read_text_safe(os.path.join(zdir, "temp"))
        if not ztype or temp_str is None:
            continue
        try:
            temp_c = float(temp_str) / 1000.0
            if 0.0 < temp_c < 130.0:
                zones[ztype] = round(temp_c, 1)
        except ValueError:
            continue

    def _pick(prefixes: Sequence[str]) -> Optional[float]:
        for pref in prefixes:
            for k, v in zones.items():
                if pref in k.lower():
                    return v
        return None

    gpu_c = _pick(("gpu-therm", "gpu"))
    cpu_c = _pick(("cpu-therm", "cpu"))
    tj_c = _pick(("tj-therm", "tj"))
    soc_vals = [v for k, v in zones.items() if "soc" in k.lower()]
    soc_max_c = round(max(soc_vals), 1) if soc_vals else None
    max_c = round(max(zones.values()), 1) if zones else None

    ref_t = tj_c if tj_c is not None else (gpu_c if gpu_c is not None else max_c)
    throttled = bool(ref_t is not None and ref_t >= 85.0)

    return {
        "gpu_temp_c": gpu_c,
        "cpu_temp_c": cpu_c,
        "tj_temp_c": tj_c,
        "soc_max_c": soc_max_c,
        "max_temp_c": max_c,
        "thermal_throttled": throttled,
        "zones": zones,
    }


def collect_environment_info(idle_power_w: Optional[float] = None,
                             power_rail: Optional[str] = None) -> Dict[str, Any]:
    """Collect reproducible hardware & software environment metadata."""
    info: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "os": platform.platform(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "board_model": read_text_safe("/proc/device-tree/model") or platform.processor() or "unknown",
        "l4t_release": read_text_safe("/etc/nv_tegra_release") or "unknown",
        "nvpmodel": run_shell_capture(["nvpmodel", "-q"]) or "unknown",
        "jetson_clocks": run_shell_capture(["jetson_clocks", "--show"]) or "unavailable",
        "nvcc": run_shell_capture(["nvcc", "--version"]) or "unavailable",
        "idle_power_w": round(float(idle_power_w), 4) if idle_power_w is not None else None,
        "power_rail": power_rail,
        "thermal_initial": read_thermal_snapshot(),
    }

    for pkg in ("tensorrt", "torch", "onnxruntime", "onnx", "cv2", "PIL"):
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            if pkg == "torch":
                ver = f"{ver} (cuda={mod.cuda.is_available()})"
            elif pkg == "onnxruntime":
                ver = f"{ver} (providers={mod.get_available_providers()})"
            info[f"pkg_{pkg}"] = ver
        except Exception:
            info[f"pkg_{pkg}"] = "not_installed"

    return info


# ─────────────────────────────────────────────────────────────────────────────
# 3. INA3221 3-Rail Power Monitor (20 Hz sysfs) + tegrastats Fallback
# ─────────────────────────────────────────────────────────────────────────────

class JetsonPowerMonitor:
    """
    Background 20 Hz multi-rail power sampler for NVIDIA Jetson (INA3221 + tegrastats fallback).
    Records:
      - Total Module Power (`VDD_IN` on Orin Nano/NX)
      - Per-rail breakdown (`VDD_CPU_GPU_CV`, `VDD_SOC`, etc.) for A*/Q1 Board vs SoC reporting.
    Drops initial 20% warmup samples (>=10 samples) for steady-state precision.
    """

    MASTER_RAILS = ("VDD_IN", "POM_5V_IN", "VDD_SYS_5V0")
    AGX_ORIN_SUM_RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0", "VDDQ_VDD2_1V8AO")

    def __init__(self, sample_interval_s: float = 0.05):
        self.interval = sample_interval_s
        self.all_rails = self._discover_rails()
        self.total_rails, self.total_label = self._select_total_rails(self.all_rails)
        self.use_tegrastats = (len(self.total_rails) == 0) and (shutil.which("tegrastats") is not None)
        if self.use_tegrastats:
            self.total_label = "VDD_IN (tegrastats)"

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self.samples_total_w: List[float] = []
        self.samples_by_rail_w: Dict[str, List[float]] = {}

    def _discover_rails(self) -> List[Tuple[str, str, str, Optional[str]]]:
        rails: List[Tuple[str, str, str, Optional[str]]] = []
        seen_hwmons = set()

        candidate_hwmons = (
            sorted(glob.glob("/sys/class/hwmon/hwmon*"))
            + sorted(glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*"))
        )
        for hwmon in candidate_hwmons:
            real = os.path.realpath(hwmon)
            if real in seen_hwmons:
                continue
            name = (read_text_safe(os.path.join(hwmon, "name")) or "").lower()
            if "ina3221" not in name:
                continue
            seen_hwmons.add(real)
            for label_path in sorted(glob.glob(os.path.join(hwmon, "in*_label"))):
                idx = os.path.basename(label_path).replace("in", "").replace("_label", "")
                v_path = os.path.join(hwmon, f"in{idx}_input")
                c_path = os.path.join(hwmon, f"curr{idx}_input")
                if os.path.exists(v_path) and os.path.exists(c_path):
                    if read_text_safe(v_path) is not None and read_text_safe(c_path) is not None:
                        label = (read_text_safe(label_path) or f"rail_{idx}").strip()
                        rails.append(("hwmon_vi", label, v_path, c_path))

        if not rails:
            for p_path in sorted(glob.glob("/sys/bus/i2c/drivers/ina3221x/*/iio:device*/in_power*_input")):
                if read_text_safe(p_path) is None:
                    continue
                rail_dir = os.path.dirname(p_path)
                idx = os.path.basename(p_path).replace("in_power", "").replace("_input", "")
                lbl_path = os.path.join(rail_dir, f"rail_name_{idx}")
                label = (read_text_safe(lbl_path) or f"power_{idx}").strip()
                rails.append(("iio_mw", label, p_path, None))

        return rails

    def _select_total_rails(
        self, rails: List[Tuple[str, str, str, Optional[str]]]
    ) -> Tuple[List[Tuple[str, str, str, Optional[str]]], Optional[str]]:
        if not rails:
            return [], None
        for key in self.MASTER_RAILS:
            matched = [r for r in rails if key in r[1].upper()]
            if matched:
                return [matched[0]], matched[0][1]
        agx_matched = [r for r in rails if any(k in r[1].upper() for k in self.AGX_ORIN_SUM_RAILS)]
        if agx_matched:
            lbl = "SUM(" + "+".join(r[1] for r in agx_matched) + ")"
            return agx_matched, lbl
        return [rails[0]], rails[0][1]

    @property
    def available(self) -> bool:
        return len(self.total_rails) > 0 or self.use_tegrastats

    def _read_rail_w(self, rail: Tuple[str, str, str, Optional[str]]) -> Optional[float]:
        kind, _, p1, p2 = rail
        try:
            if kind == "hwmon_vi":
                mv = float(read_text_safe(p1) or "")
                ma = float(read_text_safe(p2) or "")
                return (mv * ma) / 1e6
            mw = float(read_text_safe(p1) or "")
            return mw / 1e3
        except Exception:
            return None

    def start(self) -> None:
        if not self.available:
            return
        self.samples_total_w = []
        self.samples_by_rail_w = {r[1]: [] for r in self.all_rails}
        self._stop.clear()
        if self.use_tegrastats:
            self._thread = threading.Thread(target=self._loop_tegrastats, daemon=True)
        else:
            self._thread = threading.Thread(target=self._loop_sysfs, daemon=True)
        self._thread.start()

    def _loop_sysfs(self) -> None:
        while not self._stop.is_set():
            rail_vals: Dict[str, float] = {}
            for r in self.all_rails:
                v = self._read_rail_w(r)
                if v is not None and v >= 0.0:
                    rail_vals[r[1]] = v
                    self.samples_by_rail_w[r[1]].append(v)
            tot_vals = [rail_vals[r[1]] for r in self.total_rails if r[1] in rail_vals]
            if len(tot_vals) == len(self.total_rails):
                tot = sum(tot_vals)
                if tot > 0.0:
                    self.samples_total_w.append(tot)
            time.sleep(self.interval)

    def _loop_tegrastats(self) -> None:
        try:
            self._proc = subprocess.Popen(
                ["tegrastats", "--interval", "100"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            pat_in = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+)mW/")
            pat_cg = re.compile(r"VDD_CPU_GPU_CV\s+(\d+)mW/")
            pat_soc = re.compile(r"VDD_SOC\s+(\d+)mW/")
            self.samples_by_rail_w.setdefault("VDD_CPU_GPU_CV", [])
            self.samples_by_rail_w.setdefault("VDD_SOC", [])
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._stop.is_set():
                    break
                m = pat_in.search(line)
                if m:
                    w = float(m.group(1)) / 1000.0
                    if w > 0.0:
                        self.samples_total_w.append(w)
                m2 = pat_cg.search(line)
                if m2:
                    self.samples_by_rail_w["VDD_CPU_GPU_CV"].append(float(m2.group(1)) / 1000.0)
                m3 = pat_soc.search(line)
                if m3:
                    self.samples_by_rail_w["VDD_SOC"].append(float(m3.group(1)) / 1000.0)
        except Exception:
            pass
        finally:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None

    def stop(self, trim_warmup_frac: float = 0.2) -> Dict[str, Any]:
        if not self.available or self._thread is None:
            return {
                "power_w": None,
                "power_std_w": None,
                "n_samples": 0,
                "rail": self.total_label,
                "per_rail_w": {},
                "vdd_cpu_gpu_cv_w": None,
                "vdd_soc_w": None,
            }
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        self._thread.join(timeout=2.0)
        self._thread = None

        arr = self.samples_total_w
        if not arr:
            return {
                "power_w": None,
                "power_std_w": None,
                "n_samples": 0,
                "rail": self.total_label,
                "per_rail_w": {},
                "vdd_cpu_gpu_cv_w": None,
                "vdd_soc_w": None,
            }

        if len(arr) >= 10 and trim_warmup_frac > 0.0:
            drop = int(len(arr) * trim_warmup_frac)
            steady = arr[drop:] if drop < len(arr) - 3 else arr
        else:
            steady = arr

        rail_means: Dict[str, float] = {}
        for k, vals in self.samples_by_rail_w.items():
            if vals:
                d = int(len(vals) * trim_warmup_frac) if len(vals) >= 10 else 0
                sub = vals[d:] if d < len(vals) - 3 else vals
                rail_means[k] = round(float(np.mean(sub)), 4)

        def _match_rail(substr: str) -> Optional[float]:
            for rk, rv in rail_means.items():
                if substr in rk.upper():
                    return rv
            return None

        return {
            "power_w": round(float(np.mean(steady)), 4),
            "power_std_w": round(float(np.std(steady)), 4),
            "n_samples": len(steady),
            "rail": self.total_label,
            "per_rail_w": rail_means,
            "vdd_cpu_gpu_cv_w": _match_rail("CPU_GPU_CV") or _match_rail("GPU_SOC"),
            "vdd_soc_w": _match_rail("VDD_SOC"),
        }


def measure_idle_power(duration_s: float = 2.5) -> Tuple[Optional[float], Optional[str]]:
    pmon = JetsonPowerMonitor()
    if not pmon.available or duration_s <= 0:
        return None, pmon.total_label
    pmon.start()
    time.sleep(duration_s)
    res = pmon.stop(trim_warmup_frac=0.2)
    return res["power_w"], res["rail"]


# ─────────────────────────────────────────────────────────────────────────────
# 4. Native libcudart.so Wrapper (Zero-Dependency CUDA Runtime for Jetson)
# ─────────────────────────────────────────────────────────────────────────────

class _CudaRT:
    """Thin, ABI-verified ctypes wrapper for CUDA 11/12/13 libcudart.so."""

    H2D = 1
    D2H = 2

    def __init__(self) -> None:
        lib_candidates = (
            [ctypes.util.find_library("cudart")]
            + ["libcudart.so"]
            + sorted(glob.glob("/usr/local/cuda/lib64/libcudart.so*"))
            + sorted(glob.glob("/usr/local/cuda*/lib64/libcudart.so*"))
            + sorted(glob.glob("/usr/lib/aarch64-linux-gnu/libcudart.so*"))
            + sorted(glob.glob("/usr/lib/x86_64-linux-gnu/libcudart.so*"))
        )
        lib = None
        for cand in lib_candidates:
            if not cand:
                continue
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("Could not load libcudart.so")
        self.lib = lib

        lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        if hasattr(lib, "cudaGetLastError"):
            lib.cudaGetLastError.argtypes = []
            lib.cudaGetLastError.restype = ctypes.c_int
        lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.cudaMalloc.restype = ctypes.c_int
        lib.cudaFree.argtypes = [ctypes.c_void_p]
        lib.cudaFree.restype = ctypes.c_int
        lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.cudaMemcpy.restype = ctypes.c_int
        lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        ]
        lib.cudaMemcpyAsync.restype = ctypes.c_int
        lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cudaStreamCreate.restype = ctypes.c_int
        lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        lib.cudaStreamSynchronize.restype = ctypes.c_int
        lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        lib.cudaStreamDestroy.restype = ctypes.c_int
        lib.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cudaEventCreate.restype = ctypes.c_int
        lib.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.cudaEventRecord.restype = ctypes.c_int
        lib.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
        lib.cudaEventSynchronize.restype = ctypes.c_int
        lib.cudaEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p
        ]
        lib.cudaEventElapsedTime.restype = ctypes.c_int
        lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]
        lib.cudaEventDestroy.restype = ctypes.c_int

        self.has_mem_info = hasattr(lib, "cudaMemGetInfo")
        if self.has_mem_info:
            lib.cudaMemGetInfo.argtypes = [
                ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
            ]
            lib.cudaMemGetInfo.restype = ctypes.c_int

        self.has_host_reg = hasattr(lib, "cudaHostRegister") and hasattr(lib, "cudaHostUnregister")
        if self.has_host_reg:
            lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            lib.cudaHostRegister.restype = ctypes.c_int
            lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            lib.cudaHostUnregister.restype = ctypes.c_int

        self.has_graph = (
            hasattr(lib, "cudaStreamBeginCapture")
            and hasattr(lib, "cudaStreamEndCapture")
            and hasattr(lib, "cudaGraphInstantiateWithFlags")
            and hasattr(lib, "cudaGraphLaunch")
            and hasattr(lib, "cudaGraphExecDestroy")
            and hasattr(lib, "cudaGraphDestroy")
        )
        if self.has_graph:
            lib.cudaStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.cudaStreamBeginCapture.restype = ctypes.c_int
            lib.cudaStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            lib.cudaStreamEndCapture.restype = ctypes.c_int
            lib.cudaGraphInstantiateWithFlags.argtypes = [
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_ulonglong
            ]
            lib.cudaGraphInstantiateWithFlags.restype = ctypes.c_int
            lib.cudaGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.cudaGraphLaunch.restype = ctypes.c_int
            lib.cudaGraphExecDestroy.argtypes = [ctypes.c_void_p]
            lib.cudaGraphExecDestroy.restype = ctypes.c_int
            lib.cudaGraphDestroy.argtypes = [ctypes.c_void_p]
            lib.cudaGraphDestroy.restype = ctypes.c_int

    def chk(self, err: int) -> None:
        if err != 0:
            msg = self.lib.cudaGetErrorString(err)
            text = msg.decode("utf-8", "ignore") if msg else ""
            raise RuntimeError(f"CUDA error {err}: {text}")

    def mem_get_info_mb(self) -> Tuple[Optional[float], Optional[float]]:
        if not self.has_mem_info:
            return None, None
        free_b = ctypes.c_size_t()
        total_b = ctypes.c_size_t()
        err = self.lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
        if err != 0:
            return None, None
        return float(free_b.value) / (1024 * 1024), float(total_b.value) / (1024 * 1024)


_CUDART_SINGLETON: Optional[_CudaRT] = None


def get_cudart() -> _CudaRT:
    global _CUDART_SINGLETON
    if _CUDART_SINGLETON is None:
        _CUDART_SINGLETON = _CudaRT()
    return _CUDART_SINGLETON


# ─────────────────────────────────────────────────────────────────────────────
# 5. TensorRT Helpers, ONNX Inspector, INT8 Calibrator & TRTSession
# ─────────────────────────────────────────────────────────────────────────────

def trt_dtype_to_np(dt: Any) -> Any:
    """NumPy 2.x-safe TensorRT DataType -> numpy dtype mapping."""
    import tensorrt as trt

    mapping = {
        trt.DataType.FLOAT: np.float32,
        trt.DataType.HALF: np.float16,
        trt.DataType.INT32: np.int32,
        trt.DataType.INT8: np.int8,
        trt.DataType.BOOL: np.bool_,
    }
    if hasattr(trt.DataType, "INT64"):
        mapping[trt.DataType.INT64] = np.int64
    if hasattr(trt.DataType, "UINT8"):
        mapping[trt.DataType.UINT8] = np.uint8
    if dt in mapping:
        return mapping[dt]
    return trt.nptype(dt)


def inspect_onnx_info(onnx_path: str) -> Dict[str, Any]:
    """Return ONNX size, node count, opset, and exotic ops without heavy loading."""
    info: Dict[str, Any] = {
        "exists": os.path.isfile(onnx_path),
        "onnx_mb": round(os.path.getsize(onnx_path) / (1024 * 1024), 3) if os.path.isfile(onnx_path) else 0.0,
        "nodes": None,
        "opset": None,
        "exotic_ops": [],
    }
    if not info["exists"]:
        return info
    try:
        import onnx

        model = onnx.load(onnx_path, load_external_data=False)
        info["nodes"] = len(model.graph.node)
        if model.opset_import:
            info["opset"] = int(model.opset_import[0].version)
        exotic_set = {
            "Einsum", "Loop", "If", "Scan", "NonZero", "TopK",
            "ScatterND", "GridSample", "ATen", "ScaledDotProductAttention",
        }
        ops = sorted({n.op_type for n in model.graph.node if n.op_type in exotic_set})
        info["exotic_ops"] = ops
    except Exception:
        pass
    return info


def build_int8_calibrator(calib_arrays: List[np.ndarray], cache_path: str):
    """Create a pycuda-free TensorRT IInt8EntropyCalibrator2 backed by libcudart.so."""
    import tensorrt as trt

    cudart = get_cudart()

    class _NoPyCUDAEntropyCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self, batches: List[np.ndarray], cpath: str):
            super().__init__()
            self.batches = [np.ascontiguousarray(b, dtype=np.float32) for b in batches]
            self.cache_path = cpath
            self.idx = 0
            self.d_buf = ctypes.c_void_p()
            if self.batches:
                cudart.chk(cudart.lib.cudaMalloc(ctypes.byref(self.d_buf), self.batches[0].nbytes))

        def get_batch_size(self) -> int:
            return int(self.batches[0].shape[0]) if self.batches else 1

        def get_batch(self, names: List[str]) -> Optional[List[int]]:
            if self.idx >= len(self.batches):
                return None
            b = self.batches[self.idx]
            self.idx += 1
            cudart.chk(
                cudart.lib.cudaMemcpy(
                    self.d_buf, ctypes.c_void_p(b.ctypes.data), b.nbytes, _CudaRT.H2D
                )
            )
            return [int(self.d_buf.value)]

        def read_calibration_cache(self):
            if self.cache_path and os.path.exists(self.cache_path):
                with open(self.cache_path, "rb") as f:
                    return f.read()
            return None

        def write_calibration_cache(self, cache) -> None:
            if self.cache_path:
                os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
                with open(self.cache_path, "wb") as f:
                    f.write(cache)

        def free(self) -> None:
            if self.d_buf.value:
                try:
                    cudart.lib.cudaFree(self.d_buf)
                except Exception:
                    pass
                self.d_buf = ctypes.c_void_p()

    return _NoPyCUDAEntropyCalibrator(calib_arrays, cache_path)


def summarize_latencies(times_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr))
    p50_ms = float(np.percentile(arr, 50))
    p99_ms = float(np.percentile(arr, 99))
    cv_pct = (100.0 * std_ms / mean_ms) if mean_ms > 0 else 0.0
    jitter = (p99_ms / p50_ms) if p50_ms > 0 else 1.0
    return {
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(std_ms, 4),
        "cv_pct": round(cv_pct, 2),
        "p50_ms": round(p50_ms, 4),
        "p90_ms": round(float(np.percentile(arr, 90)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(p99_ms, 4),
        "jitter_p99_p50": round(jitter, 3),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "fps": round(float(1000.0 / mean_ms), 2) if mean_ms > 0 else 0.0,
    }


# Unified list of hardware columns exported by benchmark_hardware() for all 4 papers
HW_METRIC_FIELDS = [
    "cuda_graph", "build_time_s", "cold_start_load_ms",
    "engine_size_mb", "workspace_mb", "mem_footprint_mb", "vram_delta_mb", "ram_rss_mb",
    "pre_ms", "h2d_ms", "gpu_mean_ms", "gpu_std_ms", "gpu_cv_pct",
    "gpu_p50_ms", "gpu_p90_ms", "gpu_p95_ms", "gpu_p99_ms", "jitter_p99_p50", "gpu_fps",
    "d2h_ms", "post_ms",
    "e2e_mean_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms", "e2e_fps",
    "pipeline_e2e_ms", "pipeline_fps",
    "idle_power_w", "power_w", "power_std_w", "power_net_w",
    "vdd_cpu_gpu_cv_w", "vdd_soc_w", "power_rail",
    "energy_mj", "dynamic_energy_mj", "energy_e2e_mj",
    "fps_per_w", "e2e_fps_per_w", "edp_mj_ms",
    "gpu_temp_start_c", "gpu_temp_c", "gpu_temp_delta_c",
    "cpu_temp_c", "tj_temp_c", "thermal_throttled",
]


class TRTSession:
    """
    Production TensorRT 8.x & 10.x runtime session with:
      - Shared `timing_cache.bin` + adaptive `builder_optimization_level` (fast Mamba builds!)
      - Strict cached engine reuse (NEVER rebuilds existing `.engine` unless `rebuild=True`)
      - Native `libcudart.so` CUDA Graph capture & replay
      - True 6-stage E2E profiling (`Pre / H2D / GPU / D2H / Post / Pipeline E2E`)
      - 3-rail INA3221 power, dynamic energy, EDP, RSS RAM, before/after thermal stability
    """

    def __init__(
        self,
        onnx_path: str,
        engine_path: str,
        precision: str = "fp16",
        timing_cache_path: Optional[str] = None,
        rebuild: bool = False,
        workspace_mb: int = 1024,
        calib_batches: Optional[List[np.ndarray]] = None,
        calib_cache_path: Optional[str] = None,
        use_cuda_graph: bool = True,
        builder_opt_level: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        import tensorrt as trt

        self.trt = trt
        self.onnx_path = str(onnx_path)
        self.engine_path = str(engine_path)
        self.precision = precision.lower()
        self.use_cuda_graph = use_cuda_graph

        self.logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = None
        self.context = None
        self.build_time_s: float = 0.0
        self.was_rebuilt: bool = False
        self.cold_start_load_ms: float = 0.0
        self.engine_size_mb: float = 0.0
        self.workspace_mb: Optional[float] = None
        self.mem_footprint_mb: Optional[float] = None
        self.vram_delta_mb: Optional[float] = None
        self.cuda_graph_active: bool = False

        self.cudart = get_cudart()
        self._d_in = ctypes.c_void_p()
        self._d_out = ctypes.c_void_p()
        self._stream = ctypes.c_void_p()
        self._graph = ctypes.c_void_p()
        self._graph_exec = ctypes.c_void_p()
        self._h_in: Optional[np.ndarray] = None
        self._h_out: Optional[np.ndarray] = None
        self._h_in_pinned = False
        self._h_out_pinned = False
        self._bindings: Optional[List[int]] = None

        free_before_mb: Optional[float] = None
        engine_bytes: Optional[bytes] = None
        if os.path.exists(self.engine_path) and not rebuild:
            free_before_mb, _ = self.cudart.mem_get_info_mb()
            t0 = time.perf_counter()
            with open(self.engine_path, "rb") as f:
                engine_bytes = f.read()
            self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
            if self.engine is not None:
                self.context = self.engine.create_execution_context()
                self.cold_start_load_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                print(f"  [TRT] Reusing cached engine: {os.path.basename(self.engine_path)} ({self.cold_start_load_ms:.1f} ms)")
            else:
                print(f"  [TRT] Cached engine incompatible with current TRT; rebuilding {os.path.basename(self.engine_path)} ...")

        if self.engine is None or self.context is None:
            self.was_rebuilt = True
            engine_bytes = self._build_engine(
                timing_cache_path=timing_cache_path,
                workspace_mb=workspace_mb,
                calib_batches=calib_batches,
                calib_cache_path=calib_cache_path,
                builder_opt_level=builder_opt_level,
            )
            free_before_mb, _ = self.cudart.mem_get_info_mb()
            t0 = time.perf_counter()
            self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
            if self.engine is None:
                raise RuntimeError(f"Failed to deserialize newly built engine: {self.engine_path}")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f"Failed to create execution context: {self.engine_path}")
            self.cold_start_load_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self.engine_size_mb = round(os.path.getsize(self.engine_path) / (1024 * 1024), 3)
        if hasattr(self.engine, "device_memory_size_v2"):
            self.workspace_mb = round(float(self.engine.device_memory_size_v2) / (1024 * 1024), 3)
        elif hasattr(self.engine, "device_memory_size"):
            self.workspace_mb = round(float(self.engine.device_memory_size) / (1024 * 1024), 3)
        if self.workspace_mb is not None:
            self.mem_footprint_mb = round(self.engine_size_mb + self.workspace_mb, 3)

        self.use_v3 = hasattr(self.context, "execute_async_v3") and hasattr(self.engine, "num_io_tensors")
        if self.use_v3:
            self.in_name: Optional[str] = None
            self.out_name: Optional[str] = None
            for i in range(self.engine.num_io_tensors):
                tname = self.engine.get_tensor_name(i)
                if self.engine.get_tensor_mode(tname) == trt.TensorIOMode.INPUT:
                    if self.in_name is None:
                        self.in_name = tname
                else:
                    if self.out_name is None:
                        self.out_name = tname
            if self.in_name is None or self.out_name is None:
                raise RuntimeError(f"Could not detect input/output tensors in {self.engine_path}")
            self.in_shape = tuple(int(d) for d in self.engine.get_tensor_shape(self.in_name))
            self.out_shape = tuple(int(d) for d in self.engine.get_tensor_shape(self.out_name))
            self.in_dtype = trt_dtype_to_np(self.engine.get_tensor_dtype(self.in_name))
            self.out_dtype = trt_dtype_to_np(self.engine.get_tensor_dtype(self.out_name))
        else:
            self.in_idx: Optional[int] = None
            self.out_idx: Optional[int] = None
            for i in range(self.engine.num_bindings):
                if self.engine.binding_is_input(i):
                    if self.in_idx is None:
                        self.in_idx = i
                else:
                    if self.out_idx is None:
                        self.out_idx = i
            if self.in_idx is None or self.out_idx is None:
                raise RuntimeError(f"Could not detect input/output bindings in {self.engine_path}")
            self.in_name = self.engine.get_binding_name(self.in_idx)
            self.out_name = self.engine.get_binding_name(self.out_idx)
            self.in_shape = tuple(int(d) for d in self.engine.get_binding_shape(self.in_idx))
            self.out_shape = tuple(int(d) for d in self.engine.get_binding_shape(self.out_idx))
            self.in_dtype = trt_dtype_to_np(self.engine.get_binding_dtype(self.in_idx))
            self.out_dtype = trt_dtype_to_np(self.engine.get_binding_dtype(self.out_idx))

        if any(d <= 0 for d in self.in_shape):
            self.in_shape = tuple(1 if d <= 0 else d for d in self.in_shape)
            if self.use_v3 and hasattr(self.context, "set_input_shape"):
                self.context.set_input_shape(self.in_name, self.in_shape)
                self.out_shape = tuple(int(d) for d in self.context.get_tensor_shape(self.out_name))

        self._init_cuda_resources()

        free_after_mb, _ = self.cudart.mem_get_info_mb()
        if free_before_mb is not None and free_after_mb is not None:
            self.vram_delta_mb = round(max(0.0, free_before_mb - free_after_mb), 2)

    def _build_engine(
        self,
        timing_cache_path: Optional[str],
        workspace_mb: int,
        calib_batches: Optional[List[np.ndarray]],
        calib_cache_path: Optional[str],
        builder_opt_level: Optional[int],
    ) -> bytes:
        trt = self.trt
        os.makedirs(os.path.dirname(self.engine_path) or ".", exist_ok=True)
        t_build = time.perf_counter()

        builder = trt.Builder(self.logger)
        trt_major = int(trt.__version__.split(".")[0])
        if trt_major >= 10:
            network = builder.create_network(0)
        else:
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            network = builder.create_network(flags)

        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse_from_file(self.onnx_path):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            del parser, network, builder
            raise RuntimeError(f"TRT OnnxParser failed for {self.onnx_path}:\n" + "\n".join(errs))

        config = builder.create_builder_config()
        ws_bytes = int(workspace_mb) << 20
        if hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws_bytes)
        else:
            config.max_workspace_size = ws_bytes

        # Adaptive optimization level: fast level=2 for massive >1500-layer Mamba graphs (2x-3x faster build)
        if hasattr(config, "builder_optimization_level"):
            if builder_opt_level is not None:
                config.builder_optimization_level = int(builder_opt_level)
            elif network.num_layers >= 1500:
                config.builder_optimization_level = 2

        if timing_cache_path and hasattr(config, "create_timing_cache"):
            tc_bytes = b""
            if os.path.exists(timing_cache_path):
                try:
                    with open(timing_cache_path, "rb") as f:
                        tc_bytes = f.read()
                except Exception:
                    tc_bytes = b""
            try:
                tcache = config.create_timing_cache(tc_bytes)
                config.set_timing_cache(tcache, ignore_mismatch=False)
            except Exception:
                pass

        calibrator = None
        if self.precision == "fp16":
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            else:
                print("  [WARN] Platform reports no fast FP16; falling back to FP32.")
        elif self.precision == "int8":
            if not builder.platform_has_fast_int8:
                raise RuntimeError("Platform reports no fast INT8 support.")
            config.set_flag(trt.BuilderFlag.INT8)
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            if not calib_batches:
                raise ValueError("INT8 precision requires non-empty `calib_batches`.")
            calibrator = build_int8_calibrator(calib_batches, calib_cache_path or "")
            config.int8_calibrator = calibrator
        elif self.precision != "fp32":
            raise ValueError(f"Unsupported TRT precision: {self.precision}")

        has_dynamic = False
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            if any(d < 0 for d in inp.shape):
                has_dynamic = True
                break
        if has_dynamic:
            profile = builder.create_optimization_profile()
            for i in range(network.num_inputs):
                inp = network.get_input(i)
                fixed = tuple(1 if d < 0 else int(d) for d in inp.shape)
                profile.set_shape(inp.name, fixed, fixed, fixed)
            config.add_optimization_profile(profile)

        print(f"  [TRT] Building {self.precision.upper()} engine from {os.path.basename(self.onnx_path)} (layers={network.num_layers}) ...")
        serialized = builder.build_serialized_network(network, config)
        if serialized is None and hasattr(config, "builder_optimization_level") and config.builder_optimization_level < 3:
            print("  [TRT] Retrying build with builder_optimization_level=3 (bypasses TRT 10.16 KTM bug) ...")
            config.builder_optimization_level = 3
            serialized = builder.build_serialized_network(network, config)
        if calibrator is not None:
            calibrator.free()
        if serialized is None:
            del config, parser, network, builder
            raise RuntimeError(f"TRT build_serialized_network returned None for {self.onnx_path}")

        if timing_cache_path and hasattr(config, "get_timing_cache"):
            try:
                tc_out = config.get_timing_cache()
                if tc_out is not None:
                    os.makedirs(os.path.dirname(timing_cache_path) or ".", exist_ok=True)
                    with open(timing_cache_path, "wb") as f:
                        f.write(bytes(tc_out.serialize()))
            except Exception:
                pass

        engine_bytes = bytes(serialized)
        with open(self.engine_path, "wb") as f:
            f.write(engine_bytes)

        self.build_time_s = round(time.perf_counter() - t_build, 2)
        del serialized, config, parser, network, builder
        gc.collect()
        return engine_bytes

    def _init_cuda_resources(self) -> None:
        self._h_in = np.ascontiguousarray(np.zeros(self.in_shape, dtype=self.in_dtype))
        self._h_out = np.ascontiguousarray(np.zeros(self.out_shape, dtype=self.out_dtype))

        if self.cudart.has_host_reg:
            try:
                err_in = self.cudart.lib.cudaHostRegister(
                    ctypes.c_void_p(self._h_in.ctypes.data), self._h_in.nbytes, 0
                )
                if err_in == 0:
                    self._h_in_pinned = True
                elif hasattr(self.cudart.lib, "cudaGetLastError"):
                    self.cudart.lib.cudaGetLastError()

                err_out = self.cudart.lib.cudaHostRegister(
                    ctypes.c_void_p(self._h_out.ctypes.data), self._h_out.nbytes, 0
                )
                if err_out == 0:
                    self._h_out_pinned = True
                elif hasattr(self.cudart.lib, "cudaGetLastError"):
                    self.cudart.lib.cudaGetLastError()
            except Exception:
                if hasattr(self.cudart.lib, "cudaGetLastError"):
                    self.cudart.lib.cudaGetLastError()

        self.cudart.chk(self.cudart.lib.cudaMalloc(ctypes.byref(self._d_in), self._h_in.nbytes))
        self.cudart.chk(self.cudart.lib.cudaMalloc(ctypes.byref(self._d_out), self._h_out.nbytes))
        self.cudart.chk(self.cudart.lib.cudaStreamCreate(ctypes.byref(self._stream)))

        if self.use_v3:
            self.context.set_tensor_address(self.in_name, int(self._d_in.value))
            self.context.set_tensor_address(self.out_name, int(self._d_out.value))
            self._bindings = None
        else:
            self._bindings = [0] * self.engine.num_bindings
            self._bindings[self.in_idx] = int(self._d_in.value)
            self._bindings[self.out_idx] = int(self._d_out.value)

        self.cudart.chk(
            self.cudart.lib.cudaMemcpyAsync(
                self._d_in, ctypes.c_void_p(self._h_in.ctypes.data),
                self._h_in.nbytes, _CudaRT.H2D, self._stream
            )
        )
        self._launch_raw()
        self.cudart.chk(self.cudart.lib.cudaStreamSynchronize(self._stream))

        if self.use_cuda_graph and self.cudart.has_graph:
            try:
                self.cudart.chk(self.cudart.lib.cudaStreamBeginCapture(self._stream, 0))
                self._launch_raw()
                self.cudart.chk(self.cudart.lib.cudaStreamEndCapture(self._stream, ctypes.byref(self._graph)))
                self.cudart.chk(
                    self.cudart.lib.cudaGraphInstantiateWithFlags(
                        ctypes.byref(self._graph_exec), self._graph, 0
                    )
                )
                self.cuda_graph_active = True
            except Exception as e:
                print(f"  [WARN] CUDA Graph capture skipped ({e}); using async stream.")
                self._graph = ctypes.c_void_p()
                self._graph_exec = ctypes.c_void_p()
                self.cuda_graph_active = False

    def _launch_raw(self) -> None:
        if self.use_v3:
            ok = self.context.execute_async_v3(stream_handle=int(self._stream.value))
        else:
            ok = self.context.execute_async_v2(bindings=self._bindings, stream_handle=int(self._stream.value))
        if not ok:
            raise RuntimeError(f"TensorRT execution failed for {os.path.basename(self.engine_path)}")

    def _exec_once(self) -> None:
        if self.cuda_graph_active:
            self.cudart.chk(self.cudart.lib.cudaGraphLaunch(self._graph_exec, self._stream))
        else:
            self._launch_raw()

    def infer_one(self, x: np.ndarray) -> np.ndarray:
        """Run exact single-sample (B=1) inference and return float32 numpy output copy."""
        assert self._h_in is not None and self._h_out is not None
        x_arr = np.asarray(x, dtype=self.in_dtype)
        if x_arr.shape != self.in_shape:
            x_arr = x_arr.reshape(self.in_shape)
        np.copyto(self._h_in, x_arr)
        self.cudart.chk(
            self.cudart.lib.cudaMemcpyAsync(
                self._d_in, ctypes.c_void_p(self._h_in.ctypes.data),
                self._h_in.nbytes, _CudaRT.H2D, self._stream
            )
        )
        self._exec_once()
        self.cudart.chk(
            self.cudart.lib.cudaMemcpyAsync(
                ctypes.c_void_p(self._h_out.ctypes.data), self._d_out,
                self._h_out.nbytes, _CudaRT.D2H, self._stream
            )
        )
        self.cudart.chk(self.cudart.lib.cudaStreamSynchronize(self._stream))
        return np.array(self._h_out, dtype=np.float32, copy=True)

    def benchmark_hardware(
        self,
        sample_x: np.ndarray,
        warmup: int = 100,
        runs: int = 500,
        e2e_runs: int = 100,
        power_duration_s: float = 3.0,
        idle_power_w: Optional[float] = None,
        pre_fn: Optional[Callable[[], np.ndarray]] = None,
        post_fn: Optional[Callable[[np.ndarray], Any]] = None,
    ) -> Dict[str, Any]:
        """
        Full A*/Q1 hardware benchmark protocol (B=1):
          1. Pre-load thermal snapshot (`gpu_temp_start_c`)
          2. Warmup (`warmup` launches)
          3. Pure GPU compute latency (`runs` CUDA-event timed launches, sync outside loop)
          4. 6-Stage E2E breakdown (`Pre`, `H2D`, `GPU`, `D2H`, `Post`, `Device E2E`, `Full-Pipeline E2E`)
          5. Sustained active power sampling (`power_duration_s` @ 20 Hz 3-rail INA3221)
          6. Peak active thermal snapshot (`gpu_temp_c`, `gpu_temp_delta_c`, `tj_temp_c`, throttle flag)
        """
        assert self._h_in is not None and self._h_out is not None
        therm_start = read_thermal_snapshot()
        x_arr = np.asarray(sample_x, dtype=self.in_dtype).reshape(self.in_shape)
        np.copyto(self._h_in, x_arr)
        self.cudart.chk(
            self.cudart.lib.cudaMemcpyAsync(
                self._d_in, ctypes.c_void_p(self._h_in.ctypes.data),
                self._h_in.nbytes, _CudaRT.H2D, self._stream
            )
        )
        self.cudart.chk(self.cudart.lib.cudaStreamSynchronize(self._stream))

        # 1. Warmup
        for _ in range(warmup):
            self._exec_once()
        self.cudart.chk(self.cudart.lib.cudaStreamSynchronize(self._stream))

        # 2. Pure GPU compute latency (pre-allocated CUDA events, single sync outside loop)
        start_evts = [ctypes.c_void_p() for _ in range(runs)]
        end_evts = [ctypes.c_void_p() for _ in range(runs)]
        for i in range(runs):
            self.cudart.chk(self.cudart.lib.cudaEventCreate(ctypes.byref(start_evts[i])))
            self.cudart.chk(self.cudart.lib.cudaEventCreate(ctypes.byref(end_evts[i])))

        for i in range(runs):
            self.cudart.chk(self.cudart.lib.cudaEventRecord(start_evts[i], self._stream))
            self._exec_once()
            self.cudart.chk(self.cudart.lib.cudaEventRecord(end_evts[i], self._stream))
        self.cudart.chk(self.cudart.lib.cudaStreamSynchronize(self._stream))

        gpu_times_ms: List[float] = []
        ms_val = ctypes.c_float()
        for i in range(runs):
            self.cudart.chk(
                self.cudart.lib.cudaEventElapsedTime(ctypes.byref(ms_val), start_evts[i], end_evts[i])
            )
            gpu_times_ms.append(float(ms_val.value))
            self.cudart.lib.cudaEventDestroy(start_evts[i])
            self.cudart.lib.cudaEventDestroy(end_evts[i])

        gpu_stats = summarize_latencies(gpu_times_ms)

        # 3. Single-frame Device E2E + exact H2D / D2H stage breakdown via CUDA events
        e0, e1, e2, e3 = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        for ev in (e0, e1, e2, e3):
            self.cudart.chk(self.cudart.lib.cudaEventCreate(ctypes.byref(ev)))

        e2e_times_ms: List[float] = []
        h2d_times_ms: List[float] = []
        d2h_times_ms: List[float] = []
        for _ in range(e2e_runs):
            t0 = time.perf_counter()
            self.cudart.chk(self.cudart.lib.cudaEventRecord(e0, self._stream))
            self.cudart.chk(
                self.cudart.lib.cudaMemcpyAsync(
                    self._d_in, ctypes.c_void_p(self._h_in.ctypes.data),
                    self._h_in.nbytes, _CudaRT.H2D, self._stream
                )
            )
            self.cudart.chk(self.cudart.lib.cudaEventRecord(e1, self._stream))
            self._exec_once()
            self.cudart.chk(self.cudart.lib.cudaEventRecord(e2, self._stream))
            self.cudart.chk(
                self.cudart.lib.cudaMemcpyAsync(
                    ctypes.c_void_p(self._h_out.ctypes.data), self._d_out,
                    self._h_out.nbytes, _CudaRT.D2H, self._stream
                )
            )
            self.cudart.chk(self.cudart.lib.cudaEventRecord(e3, self._stream))
            self.cudart.chk(self.cudart.lib.cudaStreamSynchronize(self._stream))
            e2e_times_ms.append((time.perf_counter() - t0) * 1000.0)

            self.cudart.chk(self.cudart.lib.cudaEventElapsedTime(ctypes.byref(ms_val), e0, e1))
            h2d_times_ms.append(float(ms_val.value))
            self.cudart.chk(self.cudart.lib.cudaEventElapsedTime(ctypes.byref(ms_val), e2, e3))
            d2h_times_ms.append(float(ms_val.value))

        for ev in (e0, e1, e2, e3):
            self.cudart.lib.cudaEventDestroy(ev)

        e2e_stats = summarize_latencies(e2e_times_ms)
        h2d_ms = round(float(np.mean(h2d_times_ms)), 4)
        d2h_ms = round(float(np.mean(d2h_times_ms)), 4)

        # 4. CPU Preprocessing & Postprocessing stage timings
        pre_ms: Optional[float] = None
        if pre_fn is not None:
            pre_t = []
            for _ in range(30):
                t0 = time.perf_counter()
                _ = pre_fn()
                pre_t.append((time.perf_counter() - t0) * 1000.0)
            pre_ms = round(float(np.mean(pre_t)), 4)

        out_sample = np.array(self._h_out, dtype=np.float32, copy=True)
        post_t = []
        for _ in range(100):
            t0 = time.perf_counter()
            if post_fn is not None:
                _ = post_fn(out_sample)
            elif out_sample.ndim == 4:
                _ = (out_sample > 0.0)
            elif out_sample.size == 1:
                _ = int(float(out_sample.ravel()[0]) >= 0.0)
            else:
                _ = int(np.argmax(out_sample))
            post_t.append((time.perf_counter() - t0) * 1000.0)
        post_ms = round(float(np.mean(post_t)), 4)

        # 5. Sustained active power sampling (3-rail INA3221)
        pmon = JetsonPowerMonitor()
        power_res = {
            "power_w": None, "power_std_w": None, "n_samples": 0,
            "rail": pmon.total_label, "per_rail_w": {},
            "vdd_cpu_gpu_cv_w": None, "vdd_soc_w": None,
        }
        if pmon.available and power_duration_s > 0:
            batch_launch = 25 if gpu_stats["mean_ms"] < 5.0 else (10 if gpu_stats["mean_ms"] < 20.0 else 3)
            pmon.start()
            t_end = time.perf_counter() + power_duration_s
            while time.perf_counter() < t_end:
                for _ in range(batch_launch):
                    self._exec_once()
                self.cudart.chk(self.cudart.lib.cudaStreamSynchronize(self._stream))
            power_res = pmon.stop(trim_warmup_frac=0.2)

        # 6. Live thermal snapshot & process RAM RSS immediately after sustained load
        therm_end = read_thermal_snapshot()
        ram_rss_mb = read_process_rss_mb()

        gpu_t_start = therm_start["gpu_temp_c"]
        gpu_t_end = therm_end["gpu_temp_c"]
        gpu_t_delta = (
            round(gpu_t_end - gpu_t_start, 1)
            if (gpu_t_start is not None and gpu_t_end is not None)
            else None
        )

        power_w = power_res["power_w"]
        gpu_mean = gpu_stats["mean_ms"]
        e2e_mean = e2e_stats["mean_ms"]
        gpu_fps = gpu_stats["fps"]
        e2e_fps = e2e_stats["fps"]

        pipeline_e2e_ms = round((pre_ms or 0.0) + e2e_mean + post_ms, 4)
        pipeline_fps = round(1000.0 / pipeline_e2e_ms, 2) if pipeline_e2e_ms > 0 else 0.0

        power_net_w = (
            round(power_w - idle_power_w, 4)
            if (power_w is not None and idle_power_w is not None)
            else None
        )
        energy_mj = round(power_w * gpu_mean, 4) if power_w is not None else None
        dynamic_energy_mj = (
            round(max(0.0, power_net_w) * gpu_mean, 4)
            if power_net_w is not None
            else None
        )
        energy_e2e_mj = round(power_w * e2e_mean, 4) if power_w is not None else None
        fps_per_w = round(gpu_fps / power_w, 3) if (power_w is not None and power_w > 0) else None
        e2e_fps_per_w = round(e2e_fps / power_w, 3) if (power_w is not None and power_w > 0) else None
        edp_mj_ms = round(energy_mj * gpu_mean, 4) if energy_mj is not None else None

        return {
            "backend": f"TensorRT-{self.precision.upper()}",
            "cuda_graph": self.cuda_graph_active,
            "build_time_s": self.build_time_s,
            "cold_start_load_ms": self.cold_start_load_ms,
            "engine_size_mb": self.engine_size_mb,
            "workspace_mb": self.workspace_mb,
            "mem_footprint_mb": self.mem_footprint_mb,
            "vram_delta_mb": self.vram_delta_mb,
            "ram_rss_mb": ram_rss_mb,
            "pre_ms": pre_ms,
            "h2d_ms": h2d_ms,
            "gpu_mean_ms": gpu_stats["mean_ms"],
            "gpu_std_ms": gpu_stats["std_ms"],
            "gpu_cv_pct": gpu_stats["cv_pct"],
            "gpu_p50_ms": gpu_stats["p50_ms"],
            "gpu_p90_ms": gpu_stats["p90_ms"],
            "gpu_p95_ms": gpu_stats["p95_ms"],
            "gpu_p99_ms": gpu_stats["p99_ms"],
            "jitter_p99_p50": gpu_stats["jitter_p99_p50"],
            "gpu_fps": gpu_stats["fps"],
            "d2h_ms": d2h_ms,
            "post_ms": post_ms,
            "e2e_mean_ms": e2e_stats["mean_ms"],
            "e2e_p50_ms": e2e_stats["p50_ms"],
            "e2e_p95_ms": e2e_stats["p95_ms"],
            "e2e_p99_ms": e2e_stats["p99_ms"],
            "e2e_fps": e2e_stats["fps"],
            "pipeline_e2e_ms": pipeline_e2e_ms,
            "pipeline_fps": pipeline_fps,
            "idle_power_w": round(float(idle_power_w), 4) if idle_power_w is not None else None,
            "power_w": power_w,
            "power_std_w": power_res["power_std_w"],
            "power_net_w": power_net_w,
            "vdd_cpu_gpu_cv_w": power_res["vdd_cpu_gpu_cv_w"],
            "vdd_soc_w": power_res["vdd_soc_w"],
            "power_rail": power_res["rail"],
            "energy_mj": energy_mj,
            "dynamic_energy_mj": dynamic_energy_mj,
            "energy_e2e_mj": energy_e2e_mj,
            "fps_per_w": fps_per_w,
            "e2e_fps_per_w": e2e_fps_per_w,
            "edp_mj_ms": edp_mj_ms,
            "gpu_temp_start_c": gpu_t_start,
            "gpu_temp_c": gpu_t_end,
            "gpu_temp_delta_c": gpu_t_delta,
            "cpu_temp_c": therm_end["cpu_temp_c"],
            "tj_temp_c": therm_end["tj_temp_c"],
            "thermal_throttled": therm_end["thermal_throttled"],
        }

    def close(self) -> None:
        try:
            if self._graph_exec.value and self.cudart.has_graph:
                self.cudart.lib.cudaGraphExecDestroy(self._graph_exec)
                self._graph_exec = ctypes.c_void_p()
        except Exception:
            pass
        try:
            if self._graph.value and self.cudart.has_graph:
                self.cudart.lib.cudaGraphDestroy(self._graph)
                self._graph = ctypes.c_void_p()
        except Exception:
            pass
        try:
            if self._stream.value:
                self.cudart.lib.cudaStreamDestroy(self._stream)
                self._stream = ctypes.c_void_p()
        except Exception:
            pass
        try:
            if self._d_in.value:
                self.cudart.lib.cudaFree(self._d_in)
                self._d_in = ctypes.c_void_p()
        except Exception:
            pass
        try:
            if self._d_out.value:
                self.cudart.lib.cudaFree(self._d_out)
                self._d_out = ctypes.c_void_p()
        except Exception:
            pass
        try:
            if self._h_in_pinned and self._h_in is not None and self.cudart.has_host_reg:
                self.cudart.lib.cudaHostUnregister(ctypes.c_void_p(self._h_in.ctypes.data))
                self._h_in_pinned = False
            if self._h_out_pinned and self._h_out is not None and self.cudart.has_host_reg:
                self.cudart.lib.cudaHostUnregister(ctypes.c_void_p(self._h_out.ctypes.data))
                self._h_out_pinned = False
        except Exception:
            pass

        self._h_in = None
        self._h_out = None
        self._bindings = None

        if self.context is not None:
            del self.context
            self.context = None
        if self.engine is not None:
            del self.engine
            self.engine = None
        if self.runtime is not None:
            del self.runtime
            self.runtime = None
        if self.logger is not None:
            del self.logger
            self.logger = None
        gc.collect()

    def __enter__(self) -> "TRTSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ─────────────────────────────────────────────────────────────────────────────
# 6. ONNXRuntime Wrapper, Numerical Fidelity Check & Thermal Soak Test
# ─────────────────────────────────────────────────────────────────────────────

class ORTSessionWrapper:
    """Clean ONNXRuntime runner (prefers CUDAExecutionProvider -> CPUExecutionProvider)."""

    def __init__(self, onnx_path: str, prefer_cuda: bool = True) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = []
        if prefer_cuda and "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t0 = time.perf_counter()
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        self.cold_start_load_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.active_provider = self.sess.get_providers()[0]
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        self.onnx_size_mb = round(os.path.getsize(onnx_path) / (1024 * 1024), 3)

    def infer_one(self, x: np.ndarray) -> np.ndarray:
        x32 = np.ascontiguousarray(x, dtype=np.float32)
        out = self.sess.run([self.out_name], {self.in_name: x32})[0]
        return np.asarray(out, dtype=np.float32)

    def benchmark_hardware(
        self,
        sample_x: np.ndarray,
        warmup: int = 20,
        runs: int = 150,
        power_duration_s: float = 3.0,
        idle_power_w: Optional[float] = None,
        pre_fn: Optional[Callable[[], np.ndarray]] = None,
    ) -> Dict[str, Any]:
        therm_start = read_thermal_snapshot()
        x32 = np.ascontiguousarray(sample_x, dtype=np.float32)
        for _ in range(warmup):
            self.sess.run([self.out_name], {self.in_name: x32})

        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            self.sess.run([self.out_name], {self.in_name: x32})
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        stats = summarize_latencies(times_ms)

        pre_ms = None
        if pre_fn is not None:
            pt = []
            for _ in range(30):
                t0 = time.perf_counter()
                _ = pre_fn()
                pt.append((time.perf_counter() - t0) * 1000.0)
            pre_ms = round(float(np.mean(pt)), 4)

        pmon = JetsonPowerMonitor()
        power_res = {
            "power_w": None, "power_std_w": None, "rail": pmon.total_label,
            "vdd_cpu_gpu_cv_w": None, "vdd_soc_w": None,
        }
        if pmon.available and power_duration_s > 0:
            pmon.start()
            t_end = time.perf_counter() + power_duration_s
            while time.perf_counter() < t_end:
                self.sess.run([self.out_name], {self.in_name: x32})
            power_res = pmon.stop(trim_warmup_frac=0.2)

        therm_end = read_thermal_snapshot()
        pw = power_res["power_w"]
        pnet = round(pw - idle_power_w, 4) if (pw is not None and idle_power_w is not None) else None
        emj = round(pw * stats["mean_ms"], 4) if pw is not None else None
        dyn_emj = round(max(0.0, pnet) * stats["mean_ms"], 4) if pnet is not None else None
        fpw = round(stats["fps"] / pw, 3) if (pw is not None and pw > 0) else None
        edp = round(emj * stats["mean_ms"], 4) if emj is not None else None
        pipe_ms = round((pre_ms or 0.0) + stats["mean_ms"], 4)
        pipe_fps = round(1000.0 / pipe_ms, 2) if pipe_ms > 0 else 0.0
        gt_s, gt_e = therm_start["gpu_temp_c"], therm_end["gpu_temp_c"]
        gt_d = round(gt_e - gt_s, 1) if (gt_s is not None and gt_e is not None) else None

        ep_short = "CUDA" if "CUDA" in self.active_provider else "CPU"
        return {
            "backend": f"ORT-{ep_short}",
            "cuda_graph": False,
            "build_time_s": 0.0,
            "cold_start_load_ms": self.cold_start_load_ms,
            "engine_size_mb": self.onnx_size_mb,
            "workspace_mb": None,
            "mem_footprint_mb": self.onnx_size_mb,
            "vram_delta_mb": None,
            "ram_rss_mb": read_process_rss_mb(),
            "pre_ms": pre_ms,
            "h2d_ms": None,
            "gpu_mean_ms": stats["mean_ms"],
            "gpu_std_ms": stats["std_ms"],
            "gpu_cv_pct": stats["cv_pct"],
            "gpu_p50_ms": stats["p50_ms"],
            "gpu_p90_ms": stats["p90_ms"],
            "gpu_p95_ms": stats["p95_ms"],
            "gpu_p99_ms": stats["p99_ms"],
            "jitter_p99_p50": stats["jitter_p99_p50"],
            "gpu_fps": stats["fps"],
            "d2h_ms": None,
            "post_ms": 0.0,
            "e2e_mean_ms": stats["mean_ms"],
            "e2e_p50_ms": stats["p50_ms"],
            "e2e_p95_ms": stats["p95_ms"],
            "e2e_p99_ms": stats["p99_ms"],
            "e2e_fps": stats["fps"],
            "pipeline_e2e_ms": pipe_ms,
            "pipeline_fps": pipe_fps,
            "idle_power_w": round(float(idle_power_w), 4) if idle_power_w is not None else None,
            "power_w": pw,
            "power_std_w": power_res["power_std_w"],
            "power_net_w": pnet,
            "vdd_cpu_gpu_cv_w": power_res["vdd_cpu_gpu_cv_w"],
            "vdd_soc_w": power_res["vdd_soc_w"],
            "power_rail": power_res["rail"],
            "energy_mj": emj,
            "dynamic_energy_mj": dyn_emj,
            "energy_e2e_mj": emj,
            "fps_per_w": fpw,
            "e2e_fps_per_w": fpw,
            "edp_mj_ms": edp,
            "gpu_temp_start_c": gt_s,
            "gpu_temp_c": gt_e,
            "gpu_temp_delta_c": gt_d,
            "cpu_temp_c": therm_end["cpu_temp_c"],
            "tj_temp_c": therm_end["tj_temp_c"],
            "thermal_throttled": therm_end["thermal_throttled"],
        }

    def close(self) -> None:
        self.sess = None
        gc.collect()


def measure_trt_vs_onnx_fidelity(
    onnx_path: str,
    trt_outputs: Sequence[np.ndarray],
    sample_inputs: Sequence[np.ndarray],
    task: str = "multiclass",
) -> Dict[str, Any]:
    """
    Fast (<0.1s) direct numerical fidelity comparison between TensorRT outputs and ONNX FP32.
    Returns `logit_mae`, `logit_max_diff`, `pred_agree_pct`, `fidelity_n`.
    Gracefully returns empty values if `onnxruntime` is not installed.
    """
    if not trt_outputs or not sample_inputs:
        return {"fidelity_n": 0, "logit_mae": "", "logit_max_diff": "", "pred_agree_pct": ""}
    try:
        ort_wrap = ORTSessionWrapper(onnx_path, prefer_cuda=True)
    except Exception:
        return {"fidelity_n": 0, "logit_mae": "", "logit_max_diff": "", "pred_agree_pct": ""}

    maes: List[float] = []
    max_d = 0.0
    agree_num = 0.0
    agree_den = 0.0
    try:
        for trt_out, x in zip(trt_outputs, sample_inputs):
            ref_out = ort_wrap.infer_one(x)
            a = np.asarray(trt_out, dtype=np.float32).ravel()
            b = np.asarray(ref_out, dtype=np.float32).ravel()
            diff = np.abs(a - b)
            maes.append(float(np.mean(diff)))
            md = float(np.max(diff))
            if md > max_d:
                max_d = md
            if task == "seg":
                agree_num += float(np.sum((a > 0.0) == (b > 0.0)))
                agree_den += float(a.size)
            elif task == "binary":
                agree_num += float((float(a[0]) >= 0.0) == (float(b[0]) >= 0.0))
                agree_den += 1.0
            else:
                agree_num += float(int(np.argmax(a)) == int(np.argmax(b)))
                agree_den += 1.0
    finally:
        ort_wrap.close()

    agree_pct = round(100.0 * agree_num / agree_den, 3) if agree_den > 0 else 0.0
    return {
        "fidelity_n": len(trt_outputs),
        "logit_mae": round(float(np.mean(maes)), 6),
        "logit_max_diff": round(max_d, 6),
        "pred_agree_pct": agree_pct,
    }


def run_thermal_soak(
    sess: TRTSession,
    sample_x: np.ndarray,
    duration_s: float = 120.0,
    interval_s: float = 10.0,
    out_csv_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Sustained thermal stability & FPS drift soak test (A*/Q1 standard for Proposed Model).
    Reuses the already-loaded TRTSession (0 extra engine builds!).
    """
    assert sess._h_in is not None
    x_arr = np.asarray(sample_x, dtype=sess.in_dtype).reshape(sess.in_shape)
    np.copyto(sess._h_in, x_arr)
    sess.cudart.chk(
        sess.cudart.lib.cudaMemcpyAsync(
            sess._d_in, ctypes.c_void_p(sess._h_in.ctypes.data),
            sess._h_in.nbytes, _CudaRT.H2D, sess._stream
        )
    )
    sess.cudart.chk(sess.cudart.lib.cudaStreamSynchronize(sess._stream))

    rows: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    t_end = t_start + duration_s
    step = 0
    while time.perf_counter() < t_end:
        step += 1
        win_start = time.perf_counter()
        win_end = min(t_end, win_start + interval_s)
        pmon = JetsonPowerMonitor()
        if pmon.available:
            pmon.start()
        frames = 0
        while time.perf_counter() < win_end:
            for _ in range(25):
                sess._exec_once()
            sess.cudart.chk(sess.cudart.lib.cudaStreamSynchronize(sess._stream))
            frames += 25
        elapsed = time.perf_counter() - win_start
        p_res = pmon.stop(trim_warmup_frac=0.1) if pmon.available else {"power_w": None}
        th = read_thermal_snapshot()
        rows.append({
            "step": step,
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "fps": round(frames / elapsed, 2) if elapsed > 0 else 0.0,
            "power_w": p_res["power_w"],
            "gpu_temp_c": th["gpu_temp_c"],
            "cpu_temp_c": th["cpu_temp_c"],
            "tj_temp_c": th["tj_temp_c"],
            "thermal_throttled": th["thermal_throttled"],
        })

    if out_csv_path and rows:
        os.makedirs(os.path.dirname(out_csv_path) or ".", exist_ok=True)
        with open(out_csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    fps_vals = [r["fps"] for r in rows] if rows else [0.0]
    gpu_ts = [r["gpu_temp_c"] for r in rows if r["gpu_temp_c"] is not None]
    fps_first = fps_vals[0] if fps_vals else 0.0
    fps_last = fps_vals[-1] if fps_vals else 0.0
    fps_drift_pct = round(100.0 * (fps_last - fps_first) / fps_first, 2) if fps_first > 0 else 0.0
    return {
        "duration_s": duration_s,
        "intervals": len(rows),
        "fps_start": fps_first,
        "fps_end": fps_last,
        "fps_mean": round(float(np.mean(fps_vals)), 2),
        "fps_drift_pct": fps_drift_pct,
        "gpu_temp_start_c": gpu_ts[0] if gpu_ts else None,
        "gpu_temp_max_c": max(gpu_ts) if gpu_ts else None,
        "gpu_temp_end_c": gpu_ts[-1] if gpu_ts else None,
        "any_throttled": any(r["thermal_throttled"] for r in rows),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. Exact Evaluation Metrics (Zero sklearn/scipy Dependencies)
# ─────────────────────────────────────────────────────────────────────────────

def compute_multiclass_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> Dict[str, Any]:
    """Compute exact Top-1 Acc, Balanced Acc, Macro P/R/F1/Specificity (in %)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n = int(len(yt))
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(yt, yp):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    acc = 100.0 * float(np.trace(cm)) / n if n > 0 else 0.0
    precs, recs, f1s, specs = [], [], [], []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        tn = int(n - tp - fp - fn)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        s = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f)
        specs.append(s)

    return {
        "n_samples": n,
        "acc_pct": round(acc, 2),
        "bal_acc_pct": round(100.0 * float(np.mean(recs)), 2),
        "macro_precision_pct": round(100.0 * float(np.mean(precs)), 2),
        "macro_recall_pct": round(100.0 * float(np.mean(recs)), 2),
        "macro_f1_pct": round(100.0 * float(np.mean(f1s)), 2),
        "macro_specificity_pct": round(100.0 * float(np.mean(specs)), 2),
        "confusion_matrix": cm.tolist(),
    }


def compute_binary_cls_metrics(logits: Sequence[float], y_true: Sequence[int]) -> Dict[str, Any]:
    """Exact binary classification metrics (GroundFloodNet contract: pos_label=1, logit>=0 -> 1)."""
    arr = np.asarray(logits, dtype=np.float64).ravel()
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    probs = 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))
    yp = (probs >= 0.5).astype(np.int32)

    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bal_acc = 0.5 * (rec + spec)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / len(yt) if len(yt) > 0 else 0.0

    return {
        "n_samples": int(len(yt)),
        "accuracy": round(float(acc), 4),
        "bal_acc": round(float(bal_acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "specificity": round(float(spec), 4),
        "f1": round(float(f1), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _erode3x3_bool(mask: np.ndarray) -> np.ndarray:
    """Exact 3x3 binary erosion in pure NumPy (zero SciPy dependency)."""
    m = mask.astype(bool)
    p = np.pad(m, 1, mode="constant", constant_values=False)
    return (
        p[0:-2, 0:-2] & p[0:-2, 1:-1] & p[0:-2, 2:]
        & p[1:-1, 0:-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
        & p[2:,   0:-2] & p[2:,   1:-1] & p[2:,   2:]
    )


def _boundary_dist_metrics(pb: np.ndarray, gb: np.ndarray, tol_px: float = 2.0) -> Tuple[float, Optional[float]]:
    """Compute per-image BF-Score (tol_px) and HD95 (px) using fast cv2.distanceTransform."""
    has_p = bool(np.any(pb))
    has_g = bool(np.any(gb))
    if not has_p and not has_g:
        return 1.0, 0.0
    if not has_p or not has_g:
        return 0.0, None

    if HAS_CV2:
        dt_g = cv2.distanceTransform((~gb).astype(np.uint8), cv2.DIST_L2, 5)
        dt_p = cv2.distanceTransform((~pb).astype(np.uint8), cv2.DIST_L2, 5)
        d_p2g = dt_g[pb]
        d_g2p = dt_p[gb]
    else:
        pts_p = np.argwhere(pb).astype(np.float32)
        pts_g = np.argwhere(gb).astype(np.float32)
        # Chunked pairwise L2 distance (tiny for 128x128 boundaries)
        diff = pts_p[:, None, :] - pts_g[None, :, :]
        dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))
        d_p2g = np.min(dist_mat, axis=1)
        d_g2p = np.min(dist_mat, axis=0)

    prec = float(np.mean(d_p2g <= tol_px))
    rec = float(np.mean(d_g2p <= tol_px))
    bf = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    hd95 = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))
    return bf, hd95


class BinarySegAccumulator:
    """Pooled binary semantic segmentation accumulator (FloodEdgeNet A*/Q1 parity + BF-Score + HD95)."""

    def __init__(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self.b_inter = 0
        self.b_union = 0
        self.bf_scores: List[float] = []
        self.hd95_vals: List[float] = []
        self.n_images = 0

    def update(self, pred_logits_or_mask: np.ndarray, gt_mask_bool: np.ndarray, is_logits: bool = True) -> None:
        if is_logits:
            pred = (np.asarray(pred_logits_or_mask, dtype=np.float32).squeeze() > 0.0)
        else:
            pred = np.asarray(pred_logits_or_mask).squeeze().astype(bool)
        gt = np.asarray(gt_mask_bool).squeeze().astype(bool)

        self.tp += int(np.sum(pred & gt))
        self.fp += int(np.sum(pred & (~gt)))
        self.fn += int(np.sum((~pred) & gt))
        self.tn += int(np.sum((~pred) & (~gt)))

        pb = pred ^ _erode3x3_bool(pred)
        gb = gt ^ _erode3x3_bool(gt)
        self.b_inter += int(np.sum(pb & gb))
        self.b_union += int(np.sum(pb | gb))

        bf, hd95 = _boundary_dist_metrics(pb, gb, tol_px=2.0)
        self.bf_scores.append(bf)
        if hd95 is not None:
            self.hd95_vals.append(hd95)
        self.n_images += 1

    def compute(self) -> Dict[str, Any]:
        eps = 1e-12
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        total = tp + fp + fn + tn

        flood_iou = tp / (tp + fp + fn + eps)
        bg_iou = tn / (tn + fp + fn + eps)
        macro_miou = 0.5 * (flood_iou + bg_iou)
        dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
        pixel_acc = (tp + tn) / (total + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        specificity = tn / (tn + fp + eps)
        fwiou = ((tp + fn) * flood_iou + (tn + fp) * bg_iou) / (total + eps)
        boundary_iou = self.b_inter / (self.b_union + eps) if self.b_union > 0 else 0.0
        bf_2px = 100.0 * float(np.mean(self.bf_scores)) if self.bf_scores else 0.0
        hd95_px = float(np.mean(self.hd95_vals)) if self.hd95_vals else None

        return {
            "n_images": self.n_images,
            "flood_iou_pct": round(100.0 * flood_iou, 2),
            "dice_pct": round(100.0 * dice, 2),
            "macro_miou_pct": round(100.0 * macro_miou, 2),
            "pixel_acc_pct": round(100.0 * pixel_acc, 2),
            "precision_pct": round(100.0 * precision, 2),
            "recall_pct": round(100.0 * recall, 2),
            "specificity_pct": round(100.0 * specificity, 2),
            "fwiou_pct": round(100.0 * fwiou, 2),
            "boundary_iou_pct": round(100.0 * boundary_iou, 2),
            "bf_score_2px_pct": round(bf_2px, 2),
            "hd95_px": round(hd95_px, 2) if hd95_px is not None else "",
        }


# ─────────────────────────────────────────────────────────────────────────────
# 8. Resume-Safe CSV / JSON / LaTeX Booktabs Exporters
# ─────────────────────────────────────────────────────────────────────────────

def load_csv_rows(csv_path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(csv_path):
        return []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def get_completed_keys(csv_path: str, key_fields: Sequence[str], ok_status_col: str = "status") -> set:
    done = set()
    for row in load_csv_rows(csv_path):
        if ok_status_col in row and row[ok_status_col] not in (
            "OK", "OK_FP32_FALLBACK", "OK_ORT_FALLBACK", "OK_SECONDARY_ORT"
        ):
            continue
        done.add(tuple(str(row.get(k, "")) for k in key_fields))
    return done


def upsert_csv_row(
    csv_path: str,
    row: Dict[str, Any],
    fieldnames: Sequence[str],
    key_fields: Sequence[str],
) -> None:
    """Atomically upsert a single row into CSV by composite key (resume-safe)."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    existing = load_csv_rows(csv_path)
    target_key = tuple(str(row.get(k, "")) for k in key_fields)

    formatted = {}
    for col in fieldnames:
        val = row.get(col, "")
        formatted[col] = "" if val is None else val

    updated = False
    new_rows = []
    for r in existing:
        rkey = tuple(str(r.get(k, "")) for k in key_fields)
        if rkey == target_key:
            new_rows.append(formatted)
            updated = True
        else:
            new_rows.append({col: r.get(col, "") for col in fieldnames})
    if not updated:
        new_rows.append(formatted)

    tmp_path = csv_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, csv_path)


def save_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = str(path) + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, str(path))


def _tex_escape(val: Any) -> str:
    s = "" if val is None else str(val)
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_latex_booktabs(
    path: str,
    caption: str,
    label: str,
    columns: Sequence[Tuple[str, str, str]],
    rows: Sequence[Dict[str, Any]],
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    col_spec = "".join(c[2] for c in columns)
    header = " & ".join(f"\\textbf{{{c[1]}}}" for c in columns) + r" \\"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for r in rows:
        vals = []
        for key, _, _ in columns:
            v = r.get(key, "")
            vals.append("--" if (v is None or v == "") else _tex_escape(v))
        lines.append(" & ".join(vals) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def safe_remove(path: Optional[str]) -> None:
    if path and os.path.isfile(path):
        try:
            os.remove(path)
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# 9. Exact OpenCV-Compatible Image Load & Resize (Zero-cv2 NumPy 2.x Safe!)
# ─────────────────────────────────────────────────────────────────────────────

def load_rgb_cv2_compat(img_path: Any) -> np.ndarray:
    """
    Load RGB uint8 image matching `cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)` bit-for-bit,
    including EXIF orientation transpose when OpenCV is unavailable (e.g. NumPy 2.x on Jetson).
    """
    if HAS_CV2:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    from PIL import Image, ImageOps
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def load_gray_cv2_compat(mask_path: Any) -> np.ndarray:
    """Load grayscale uint8 mask matching `cv2.imread(p, cv2.IMREAD_GRAYSCALE)` (with EXIF transpose)."""
    if HAS_CV2:
        m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            return m
    from PIL import Image, ImageOps
    with Image.open(mask_path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        return np.asarray(im, dtype=np.uint8)


def resize_linear_cv2_compat(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """
    Exact OpenCV `cv2.resize(img, (out_w, out_h), INTER_LINEAR)` replica in pure NumPy.
    Prevents the ~2%-4% mIoU drop caused by PIL.BILINEAR antialiasing on 128x128/256x256 downscaling.
    """
    in_h, in_w = img.shape[:2]
    if in_h == out_h and in_w == out_w:
        return img.copy()
    if HAS_CV2:
        return cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    scale_x = in_w / float(out_w)
    scale_y = in_h / float(out_h)
    fx = (np.arange(out_w, dtype=np.float32) + 0.5) * scale_x - 0.5
    fy = (np.arange(out_h, dtype=np.float32) + 0.5) * scale_y - 0.5
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    dx = np.where((x0 < 0) | (x0 >= in_w - 1), 0.0, fx - x0).astype(np.float32)
    dy = np.where((y0 < 0) | (y0 >= in_h - 1), 0.0, fy - y0).astype(np.float32)

    x0_c = np.clip(x0, 0, in_w - 1)
    x1_c = np.clip(x0 + 1, 0, in_w - 1)
    y0_c = np.clip(y0, 0, in_h - 1)
    y1_c = np.clip(y0 + 1, 0, in_h - 1)

    img_f = img.astype(np.float32)
    if img.ndim == 3:
        dx = dx[None, :, None]
        dy = dy[:, None, None]
    else:
        dx = dx[None, :]
        dy = dy[:, None]

    top = img_f[y0_c][:, x0_c] * (1.0 - dx) + img_f[y0_c][:, x1_c] * dx
    bot = img_f[y1_c][:, x0_c] * (1.0 - dx) + img_f[y1_c][:, x1_c] * dx
    out = top * (1.0 - dy) + bot * dy
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def resize_nearest_cv2_compat(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Exact OpenCV `cv2.resize(img, (out_w, out_h), INTER_NEAREST)` replica in pure NumPy."""
    in_h, in_w = img.shape[:2]
    if in_h == out_h and in_w == out_w:
        return img.copy()
    if HAS_CV2:
        return cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    xs = np.minimum((np.arange(out_w, dtype=np.float64) * (in_w / float(out_w))).astype(np.int32), in_w - 1)
    ys = np.minimum((np.arange(out_h, dtype=np.float64) * (in_h / float(out_h))).astype(np.int32), in_h - 1)
    return img[ys][:, xs]

