"""Python bindings for the C++17 ORBIT Layout Engine (liborbit_layout_engine.so).

Provides zero-copy direct-to-BO multi-threaded host packing, hardware DMA BD
legality pre-checks (VEK280 / NPU1 / NPU2), and CLI orchestration helpers.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import subprocess
from typing import Sequence

import numpy as np

ORBIT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD_DIR = Path(__file__).resolve().parent / "build"


def ensure_built(build_dir: Path = DEFAULT_BUILD_DIR) -> tuple[Path, Path]:
    """Build liborbit_layout_engine.so and orbit-layout-engine CLI if absent."""
    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    lib_path = build_dir / "liborbit_layout_engine.so"
    cli_path = build_dir / "orbit-layout-engine"

    sources = [
        ORBIT_ROOT / "lib/Taskflow/LinearLayout.cpp",
        ORBIT_ROOT / "lib/Taskflow/PhysicalLayout.cpp",
        ORBIT_ROOT / "lib/Taskflow/AccessPatternLayout.cpp",
        ORBIT_ROOT / "lib/Taskflow/DataLayoutSearch.cpp",
        ORBIT_ROOT / "lib/Taskflow/LayoutEngine.cpp",
        ORBIT_ROOT / "lib/Taskflow/LayoutEngineCAPI.cpp",
    ]
    cli_src = ORBIT_ROOT / "tools/orbit-layout-engine/orbit-layout-engine.cpp"
    newest_src = max(p.stat().st_mtime for p in [*sources, cli_src, ORBIT_ROOT / "include/Taskflow/LayoutEngine.h"])

    if not lib_path.is_file() or lib_path.stat().st_mtime < newest_src:
        subprocess.run(
            [
                "g++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC",
                "-pthread", f"-I{ORBIT_ROOT / 'include'}",
                *[str(s) for s in sources],
                "-o", str(lib_path),
            ],
            check=True,
        )
    if not cli_path.is_file() or cli_path.stat().st_mtime < newest_src:
        subprocess.run(
            [
                "g++", "-std=c++17", "-O3", "-march=native", "-pthread",
                f"-I{ORBIT_ROOT / 'include'}",
                *[str(s) for s in sources], str(cli_src),
                "-o", str(cli_path),
            ],
            check=True,
        )
    return lib_path, cli_path


class _NativeLib:
    def __init__(self, lib_path: Path):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.orbit_layout_compile_transform.argtypes = [
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.orbit_layout_compile_transform.restype = ctypes.c_void_p

        self.lib.orbit_layout_exec_transform.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.orbit_layout_exec_transform.restype = ctypes.c_int

        self.lib.orbit_layout_transform_inner_bytes.argtypes = [ctypes.c_void_p]
        self.lib.orbit_layout_transform_inner_bytes.restype = ctypes.c_size_t

        self.lib.orbit_layout_destroy_transform.argtypes = [ctypes.c_void_p]
        self.lib.orbit_layout_destroy_transform.restype = None

        self.lib.orbit_layout_check_dma_bd.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.orbit_layout_check_dma_bd.restype = ctypes.c_int


_CACHED_LIB: _NativeLib | None = None


def _get_lib(build_dir: Path = DEFAULT_BUILD_DIR) -> _NativeLib:
    global _CACHED_LIB
    if _CACHED_LIB is None:
        lib_path, _ = ensure_built(build_dir)
        _CACHED_LIB = _NativeLib(lib_path)
    return _CACHED_LIB


class CompiledPacker:
    """Reusable compiled C++ layout packer with zero-intermediate direct-to-BO writes."""

    def __init__(
        self,
        logical_shape: Sequence[int],
        axis_factors: Sequence[Sequence[int]],
        axis_order: Sequence[int],
        element_bytes: int = 2,
        direction: str = "pack",
        build_dir: Path = DEFAULT_BUILD_DIR,
    ):
        if len(logical_shape) != len(axis_factors):
            raise ValueError("logical_shape and axis_factors must have the same length")
        flat = [int(x) for group in axis_factors for x in group]
        if len(axis_order) != len(flat):
            raise ValueError("axis_order length must match the flattened axis_factors length")
        if direction not in ("pack", "unpack"):
            raise ValueError("direction must be 'pack' or 'unpack'")
        if element_bytes <= 0:
            raise ValueError("element_bytes must be positive")
        values = [*logical_shape, *(x for group in axis_factors for x in group), *axis_order]
        if any(not isinstance(value, (int, np.integer)) or value < 0 for value in values):
            raise ValueError("shape, factor, and axis_order values must be non-negative integers")

        self._native = _get_lib(build_dir)
        shape_arr = (ctypes.c_uint64 * len(logical_shape))(*logical_shape)
        counts_arr = (ctypes.c_uint32 * len(axis_factors))(*(len(f) for f in axis_factors))
        flat_arr = (ctypes.c_uint64 * len(flat))(*flat)
        order_arr = (ctypes.c_uint32 * len(axis_order))(*axis_order)
        err = ctypes.create_string_buffer(512)
        dir_code = 0 if direction == "pack" else 1
        handle = self._native.lib.orbit_layout_compile_transform(
            len(logical_shape), shape_arr, counts_arr, flat_arr,
            len(flat), order_arr, element_bytes, dir_code, err, len(err),
        )
        if not handle:
            raise ValueError(f"Failed to compile layout transform: {err.value.decode()}")
        self._handle = handle
        self.inner_contiguous_bytes = int(
            self._native.lib.orbit_layout_transform_inner_bytes(handle)
        )

    def execute_into(self, src: np.ndarray, dst: np.ndarray, num_threads: int = 0) -> None:
        """Pack/unpack directly from contiguous src into dst (e.g. mapped XRT BO)."""
        if self._handle is None:
            raise RuntimeError("Layout transform is closed")
        if not dst.flags["WRITEABLE"]:
            raise ValueError("dst array must be writable")
        if not src.flags["C_CONTIGUOUS"] or not dst.flags["C_CONTIGUOUS"]:
            raise ValueError("src and dst arrays must be C-contiguous")
        err = ctypes.create_string_buffer(512)
        rc = self._native.lib.orbit_layout_exec_transform(
            self._handle,
            ctypes.c_void_p(src.ctypes.data),
            src.nbytes,
            ctypes.c_void_p(dst.ctypes.data),
            dst.nbytes,
            int(num_threads),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"Layout transform failed: {err.value.decode()}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._native.lib.orbit_layout_destroy_transform(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def check_dma_bd(
    target: str,
    tile: str,
    element_bytes: int,
    offset: int,
    sizes: Sequence[int],
    strides: Sequence[int],
    build_dir: Path = DEFAULT_BUILD_DIR,
) -> dict:
    """Microsecond hardware DMA BD legality check against VEK280 / NPU1 / NPU2."""
    native = _get_lib(build_dir)
    tile_map = {"shim": 0, "shim_noc": 0, "mem": 1, "mem_tile": 1, "core": 2, "core_tile": 2}
    if tile not in tile_map:
        raise ValueError(f"Unknown tile kind: {tile}")
    if len(sizes) != len(strides):
        raise ValueError("sizes and strides must have the same length")
    if len(sizes) == 0:
        raise ValueError("sizes and strides must not be empty")
    if element_bytes <= 0:
        raise ValueError("element_bytes must be positive")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    if any(not isinstance(value, (int, np.integer)) or value < 0 for value in (*sizes, *strides)):
        raise ValueError("sizes and strides must be non-negative integers")
    sz_arr = (ctypes.c_uint64 * len(sizes))(*sizes)
    st_arr = (ctypes.c_uint64 * len(strides))(*strides)
    req_bds = ctypes.c_uint64(0)
    runs = ctypes.c_uint64(0)
    burst = ctypes.c_uint64(0)
    err = ctypes.create_string_buffer(512)
    rc = native.lib.orbit_layout_check_dma_bd(
        target.encode(),
        tile_map[tile],
        int(element_bytes),
        int(offset),
        len(sizes),
        sz_arr,
        st_arr,
        ctypes.byref(req_bds),
        ctypes.byref(runs),
        ctypes.byref(burst),
        err,
        len(err),
    )
    if rc == -2:
        raise ValueError(err.value.decode())
    return {
        "fits_single_bd": rc == 1,
        "legal_multi_bd": rc >= 0,
        "required_bds": int(req_bds.value),
        "contiguous_runs": int(runs.value),
        "effective_burst_bytes": int(burst.value),
        "failure_reason": err.value.decode(),
    }


def plan_qwen_down_vek280(
    cols: int = 8,
    prefill_calls: int = 1,
    decode_calls: int = 255,
    budget_mb: int = 2048,
    target: str = "vek280",
    build_dir: Path = DEFAULT_BUILD_DIR,
) -> dict:
    """Invoke the C++ layout engine CLI and return the parsed JSON plan."""
    _, cli_path = ensure_built(build_dir)
    proc = subprocess.run(
        [
            str(cli_path), "plan-qwen-down",
            "--target", target,
            "--cols", str(cols),
            "--prefill-calls", str(prefill_calls),
            "--decode-calls", str(decode_calls),
            "--budget-mb", str(budget_mb),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)
