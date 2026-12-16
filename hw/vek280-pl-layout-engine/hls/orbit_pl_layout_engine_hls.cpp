// ORBIT VEK280 PL Hardware Layout Engine - Vitis HLS C++ Kernel
// Target: AMD Versal AI Edge VEK280 (xcve2802-vsvh1760-2MP-e-S)
// Compile: v++ -c --mode hls --part xcve2802-vsvh1760-2MP-e-S ...
//
// Runtime-programmable PL data-layout engine bridging Versal NoC AXI4-MM DDR
// directly to AIE-ML ShimPL 128-bit AXI4-Stream (PLIO) ports:
//   mode 0: Direct 4D Nested 48-bit Scatter/Gather -> multi-lane PLIO (bypasses
//           AIE2 ShimNOC 20-bit BD stride limit with zero extra DDR & zero CPU pack)
//   mode 1: Ping-Pong URAM 8-bank II=1 BF16 2D Tile Transposer -> PLIO
//   mode 2: Ping-Pong URAM II=1 F2 XOR Bank-Conflict-Free Swizzler -> PLIO
//   mode 3: Streaming Decode Zero-Padding (M=1 -> M=32/64, 32x less DDR reads)

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int DATA_W = 128; // 8 x BF16 per 128-bit AIE-ML PLIO beat
static constexpr int NUM_LANES = 8;
static constexpr int MAX_TILE_ROWS = 64;
static constexpr int MAX_TILE_COLS_BEATS = 32; // up to 256 BF16 cols per tile

using beat_t = ap_uint<DATA_W>;
using plio_pkt_t = ap_axiu<DATA_W, 0, 0, 0>;

static void emit_to_lane(
    int lane,
    const beat_t &data,
    bool last,
    hls::stream<plio_pkt_t> &plio0,
    hls::stream<plio_pkt_t> &plio1,
    hls::stream<plio_pkt_t> &plio2,
    hls::stream<plio_pkt_t> &plio3,
    hls::stream<plio_pkt_t> &plio4,
    hls::stream<plio_pkt_t> &plio5,
    hls::stream<plio_pkt_t> &plio6,
    hls::stream<plio_pkt_t> &plio7) {
#pragma HLS INLINE
  plio_pkt_t pkt;
  pkt.data = data;
  pkt.keep = -1;
  pkt.strb = -1;
  pkt.last = last ? 1 : 0;
  switch (lane & 7) {
  case 0: plio0.write(pkt); break;
  case 1: plio1.write(pkt); break;
  case 2: plio2.write(pkt); break;
  case 3: plio3.write(pkt); break;
  case 4: plio4.write(pkt); break;
  case 5: plio5.write(pkt); break;
  case 6: plio6.write(pkt); break;
  default: plio7.write(pkt); break;
  }
}

extern "C" void orbit_pl_layout_engine_hls(
    const beat_t *ddr_in,
    hls::stream<plio_pkt_t> &m_axis_plio_0,
    hls::stream<plio_pkt_t> &m_axis_plio_1,
    hls::stream<plio_pkt_t> &m_axis_plio_2,
    hls::stream<plio_pkt_t> &m_axis_plio_3,
    hls::stream<plio_pkt_t> &m_axis_plio_4,
    hls::stream<plio_pkt_t> &m_axis_plio_5,
    hls::stream<plio_pkt_t> &m_axis_plio_6,
    hls::stream<plio_pkt_t> &m_axis_plio_7,
    uint32_t mode,
    uint64_t base_beat_offset,
    uint32_t inner_beats,
    uint32_t active_lanes,
    uint32_t lane_dim_sel,
    uint32_t dim0_size, uint64_t dim0_beat_stride,
    uint32_t dim1_size, uint64_t dim1_beat_stride,
    uint32_t dim2_size, uint64_t dim2_beat_stride,
    uint32_t dim3_size, uint64_t dim3_beat_stride,
    uint32_t tile_rows,
    uint32_t tile_cols_beats,
    uint32_t swizzle_mask,
    uint32_t swizzle_shift) {
#pragma HLS INTERFACE m_axi port=ddr_in offset=slave bundle=gmem0 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE axis port=m_axis_plio_0
#pragma HLS INTERFACE axis port=m_axis_plio_1
#pragma HLS INTERFACE axis port=m_axis_plio_2
#pragma HLS INTERFACE axis port=m_axis_plio_3
#pragma HLS INTERFACE axis port=m_axis_plio_4
#pragma HLS INTERFACE axis port=m_axis_plio_5
#pragma HLS INTERFACE axis port=m_axis_plio_6
#pragma HLS INTERFACE axis port=m_axis_plio_7
#pragma HLS INTERFACE s_axilite port=ddr_in bundle=control
#pragma HLS INTERFACE s_axilite port=mode bundle=control
#pragma HLS INTERFACE s_axilite port=base_beat_offset bundle=control
#pragma HLS INTERFACE s_axilite port=inner_beats bundle=control
#pragma HLS INTERFACE s_axilite port=active_lanes bundle=control
#pragma HLS INTERFACE s_axilite port=lane_dim_sel bundle=control
#pragma HLS INTERFACE s_axilite port=dim0_size bundle=control
#pragma HLS INTERFACE s_axilite port=dim0_beat_stride bundle=control
#pragma HLS INTERFACE s_axilite port=dim1_size bundle=control
#pragma HLS INTERFACE s_axilite port=dim1_beat_stride bundle=control
#pragma HLS INTERFACE s_axilite port=dim2_size bundle=control
#pragma HLS INTERFACE s_axilite port=dim2_beat_stride bundle=control
#pragma HLS INTERFACE s_axilite port=dim3_size bundle=control
#pragma HLS INTERFACE s_axilite port=dim3_beat_stride bundle=control
#pragma HLS INTERFACE s_axilite port=tile_rows bundle=control
#pragma HLS INTERFACE s_axilite port=tile_cols_beats bundle=control
#pragma HLS INTERFACE s_axilite port=swizzle_mask bundle=control
#pragma HLS INTERFACE s_axilite port=swizzle_shift bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  // 8-way row-banked on-chip BRAM/URAM tile buffer for II=1 BF16 transpose & F2 swizzle.
  beat_t tile_buf[8][MAX_TILE_ROWS / 8][MAX_TILE_COLS_BEATS];
#pragma HLS ARRAY_PARTITION variable=tile_buf complete dim=1
#pragma HLS BIND_STORAGE variable=tile_buf type=ram_2p impl=bram

  const uint32_t s0 = dim0_size ? dim0_size : 1;
  const uint32_t s1 = dim1_size ? dim1_size : 1;
  const uint32_t s2 = dim2_size ? dim2_size : 1;
  const uint32_t s3 = dim3_size ? dim3_size : 1;
  const uint32_t ib = inner_beats ? inner_beats : 1;

  if (mode == 0 || mode == 3) {
    // Mode 0: Direct 4D Scatter/Gather Stream (e.g. Qwen down_proj 48-bit stride)
    // Mode 3: Valid-row prefix followed by on-the-fly PL zero-padding
    for (uint32_t i3 = 0; i3 < s3; ++i3) {
      for (uint32_t i2 = 0; i2 < s2; ++i2) {
        for (uint32_t i1 = 0; i1 < s1; ++i1) {
          for (uint32_t i0 = 0; i0 < s0; ++i0) {
            uint64_t addr = base_beat_offset +
                            uint64_t(i3) * dim3_beat_stride +
                            uint64_t(i2) * dim2_beat_stride +
                            uint64_t(i1) * dim1_beat_stride +
                            uint64_t(i0) * dim0_beat_stride;
            uint32_t lane = 0;
            if (active_lanes > 1) {
              if (lane_dim_sel == 0) lane = i0;
              else if (lane_dim_sel == 1) lane = i1;
              else if (lane_dim_sel == 2) lane = i2;
              else lane = i3;
            }
            bool last_outer = (i3 + 1 == s3) && (i2 + 1 == s2) &&
                              (i1 + 1 == s1) && (i0 + 1 == s0);
            for (uint32_t b = 0; b < ib; ++b) {
#pragma HLS PIPELINE II=1
              bool last = (mode == 0) && last_outer && (b + 1 == ib);
              beat_t val = ddr_in[addr + b];
              emit_to_lane(lane, val, last, m_axis_plio_0, m_axis_plio_1,
                           m_axis_plio_2, m_axis_plio_3, m_axis_plio_4,
                           m_axis_plio_5, m_axis_plio_6, m_axis_plio_7);
            }
          }
        }
      }
    }
    if (mode == 3 && tile_cols_beats > tile_rows) {
      uint32_t zero_beats = (tile_cols_beats - tile_rows) * ib;
      beat_t zero = 0;
      for (uint32_t z = 0; z < zero_beats; ++z) {
#pragma HLS PIPELINE II=1
        emit_to_lane(0, zero, (z + 1 == zero_beats), m_axis_plio_0,
                     m_axis_plio_1, m_axis_plio_2, m_axis_plio_3,
                     m_axis_plio_4, m_axis_plio_5, m_axis_plio_6,
                     m_axis_plio_7);
      }
    }
  } else {
    // Mode 1 (BF16 Tile Transpose) & Mode 2 (F2 XOR Bank Swizzle)
    const uint32_t raw_rows = tile_rows ? tile_rows : 8u;
    const uint32_t raw_cols = tile_cols_beats ? tile_cols_beats : 1u;
    const uint32_t rows = (raw_rows <= MAX_TILE_ROWS) ? raw_rows : MAX_TILE_ROWS;
    const uint32_t cols_b = (raw_cols <= MAX_TILE_COLS_BEATS) ? raw_cols : MAX_TILE_COLS_BEATS;
    const uint32_t row_groups = (rows + 7u) >> 3;
    for (uint32_t i3 = 0; i3 < s3; ++i3) {
      for (uint32_t i2 = 0; i2 < s2; ++i2) {
        uint32_t lane = 0;
        if (active_lanes > 1)
          lane = (lane_dim_sel == 3) ? i3 : i2;
        bool last_tile = (i3 + 1 == s3) && (i2 + 1 == s2);

        // Load contiguous DDR tile into 8-bank on-chip SRAM at II=1.
        for (uint32_t r = 0; r < rows; ++r) {
          uint64_t row_addr = base_beat_offset +
                              uint64_t(i3) * dim3_beat_stride +
                              uint64_t(i2) * dim2_beat_stride +
                              uint64_t(r) * dim0_beat_stride;
          for (uint32_t c = 0; c < cols_b; ++c) {
#pragma HLS PIPELINE II=1
            tile_buf[r & 7][r >> 3][c] = ddr_in[row_addr + c];
          }
        }

        // Emit reordered stream at II=1.
        if (mode == 1) {
          for (uint32_t c = 0; c < cols_b; ++c) {
            for (uint32_t sub = 0; sub < 8; ++sub) {
              for (uint32_t rg = 0; rg < row_groups; ++rg) {
#pragma HLS PIPELINE II=1
                beat_t out_w = 0;
                for (int b = 0; b < 8; ++b) {
#pragma HLS UNROLL
                  out_w.range(b * 16 + 15, b * 16) =
                      tile_buf[b][rg][c].range(sub * 16 + 15, sub * 16);
                }
                bool last = last_tile && (c + 1 == cols_b) && (sub == 7) &&
                            (rg + 1 == row_groups);
                emit_to_lane(lane, out_w, last, m_axis_plio_0, m_axis_plio_1,
                             m_axis_plio_2, m_axis_plio_3, m_axis_plio_4,
                             m_axis_plio_5, m_axis_plio_6, m_axis_plio_7);
              }
            }
          }
        } else {
          for (uint32_t r = 0; r < rows; ++r) {
            uint32_t xor_val = (r & swizzle_mask) << swizzle_shift;
            for (uint32_t c = 0; c < cols_b; ++c) {
#pragma HLS PIPELINE II=1
              uint32_t sc = c ^ xor_val;
              beat_t out_w = (sc < cols_b) ? tile_buf[r & 7][r >> 3][sc] : beat_t(0);
              bool last = last_tile && (r + 1 == rows) && (c + 1 == cols_b);
              emit_to_lane(lane, out_w, last, m_axis_plio_0, m_axis_plio_1,
                           m_axis_plio_2, m_axis_plio_3, m_axis_plio_4,
                           m_axis_plio_5, m_axis_plio_6, m_axis_plio_7);
            }
          }
        }
      }
    }
  }
}
