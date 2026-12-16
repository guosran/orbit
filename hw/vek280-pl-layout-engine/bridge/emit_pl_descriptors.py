#!/usr/bin/env python3
"""Emit VEK280 PL Hardware Layout Engine AXI4-Lite register descriptors from ORBIT plans.

Maps ORBIT's Tensor/Task tiling directly to:
  - VEK280's 26 ShimPL columns (keeping all 12 ShimNOC columns free!)
  - Exact 48-bit AXI4-Lite descriptor registers for orbit_pl_layout_engine_top
"""
from __future__ import annotations

import json
from pathlib import Path

# Upstream MLIR-AIE VE2802TargetModel (VEK280): 38 columns total.
VEK280_SHIM_NOC_COLS = [2, 3, 6, 7, 14, 15, 22, 23, 30, 31, 34, 35]
VEK280_SHIM_PL_COLS = [c for c in range(38) if c not in VEK280_SHIM_NOC_COLS]


def emit_qwen_down_pl_descriptor(
    base_ddr_addr: int = 0x0001_0000_0000,
    N: int = 2048,
    K: int = 11008,
    cols: int = 8,
    n_tile: int = 32,
    k_tile: int = 256,
    plio_freq_mhz: float = 312.5,
) -> dict:
    """Zero-copy PL descriptor for Qwen2.5-3B down_proj (eliminates 1.62 GiB CPU pack)."""
    assert N % (cols * n_tile) == 0 and K % k_tile == 0 and k_tile % 8 == 0
    ng = N // (cols * n_tile)
    kg = K // k_tile
    inner_beats = k_tile // 8  # 128-bit = 8 BF16 elements -> 32 beats = 512B/burst
    st0 = K * 2                # byte stride across n_tile rows
    st1 = k_tile * 2           # byte stride across k_tile groups
    st2 = cols * n_tile * K * 2  # 5,636,096 B (2,818,048 BF16 -> exceeds 20-bit AIE ShimNOC!)
    st3 = n_tile * K * 2       # column offset

    total_bytes = N * K * 2
    # 128-bit PLIO @ 312.5 MHz = 5.0 GB/s per lane -> 8 lanes = 40 GB/s
    per_lane_gbs = 16.0 * plio_freq_mhz / 1000.0
    agg_plio_gbs = per_lane_gbs * cols
    est_stream_ms = (total_bytes / 1e9) / (min(agg_plio_gbs, 40.0) * 1e-3)

    return {
        "schema": "orbit.vek280-pl-layout-descriptor.v1",
        "workload": "qwen2.5-3b-down_proj-zero-copy-pl",
        "target": "vek280_xcve2802_pl_plus_aieml",
        "mode": "MODE_DIRECT_SG (0)",
        "assigned_shim_pl_columns": VEK280_SHIM_PL_COLS[:cols],
        "preserved_free_shim_noc_columns": VEK280_SHIM_NOC_COLS,
        "bypasses_aie2_shim_noc_20bit_stride_limit": True,
        "extra_dram_bytes_required": 0,
        "cpu_packing_ms": 0.0,
        "axi4_lite_registers": {
            "0x04_BASE_ADDR_LO": hex(base_ddr_addr & 0xFFFFFFFF),
            "0x08_BASE_ADDR_HI": hex(base_ddr_addr >> 32),
            "0x0C_BURST_CFG": hex((3 << 24) | (cols << 16) | inner_beats),
            "0x10_DIM0_SIZE_n_tile": n_tile,
            "0x14_DIM1_SIZE_kg": kg,
            "0x18_DIM2_SIZE_ng": ng,
            "0x1C_DIM3_SIZE_cols": cols,
            "0x20_DIM0_STRIDE_BYTES": st0,
            "0x28_DIM1_STRIDE_BYTES": st1,
            "0x30_DIM2_STRIDE_BYTES": st2,
            "0x38_DIM3_STRIDE_BYTES": st3,
            "0x00_CTRL_START": "0x00000001",
        },
        "hardware_envelope": {
            "layer_weight_bytes": total_bytes,
            "qwen_36_layers_saved_dram_bytes": total_bytes * 36,
            "axi4_burst_bytes": inner_beats * 16,
            "plio_clock_mhz": plio_freq_mhz,
            "aggregate_plio_bandwidth_GBs": round(agg_plio_gbs, 2),
            "ideal_stream_time_per_layer_ms": round(est_stream_ms, 3),
        },
    }


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "vek280-pl-qwen-down-desc.json"
    desc = emit_qwen_down_pl_descriptor()
    out_path.write_text(json.dumps(desc, indent=2) + "\n")
    print(json.dumps(desc, indent=2))
