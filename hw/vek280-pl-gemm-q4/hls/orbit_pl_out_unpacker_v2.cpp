// ORBIT VEK280 8-Lane PL Output Unpacker v2 (M_TILE=32, 300 MHz, II=1)
// Drains 8 parallel 128-bit AIE-ML output streams (each emitting [32, 32] BF16
// in 4x8 micro-tile order = 128 beats/tile), unpacks back into standard row-major
// C[M, N] BF16 in LPDDR4, and records exact 300 MHz hardware clock cycles.

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int DATA_W = 128;
using beat_t = ap_uint<DATA_W>;
using plio_pkt_t = ap_axiu<DATA_W, 0, 0, 0>;

extern "C" void orbit_pl_out_unpacker_v2(
    hls::stream<plio_pkt_t> &s_axis_c0,
    hls::stream<plio_pkt_t> &s_axis_c1,
    hls::stream<plio_pkt_t> &s_axis_c2,
    hls::stream<plio_pkt_t> &s_axis_c3,
    hls::stream<plio_pkt_t> &s_axis_c4,
    hls::stream<plio_pkt_t> &s_axis_c5,
    hls::stream<plio_pkt_t> &s_axis_c6,
    hls::stream<plio_pkt_t> &s_axis_c7,
    beat_t *ddr_c,
    uint64_t *telemetry_out,
    uint32_t m_tiles,
    uint32_t n_blocks,
    uint32_t valid_m,
    uint32_t n_beats) {
#pragma HLS INTERFACE axis port=s_axis_c0
#pragma HLS INTERFACE axis port=s_axis_c1
#pragma HLS INTERFACE axis port=s_axis_c2
#pragma HLS INTERFACE axis port=s_axis_c3
#pragma HLS INTERFACE axis port=s_axis_c4
#pragma HLS INTERFACE axis port=s_axis_c5
#pragma HLS INTERFACE axis port=s_axis_c6
#pragma HLS INTERFACE axis port=s_axis_c7
#pragma HLS INTERFACE m_axi port=ddr_c offset=slave bundle=gmem_c max_write_burst_length=64 num_write_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=telemetry_out offset=slave bundle=gmem_tel max_write_burst_length=16 num_write_outstanding=4
#pragma HLS INTERFACE s_axilite port=ddr_c bundle=control
#pragma HLS INTERFACE s_axilite port=telemetry_out bundle=control
#pragma HLS INTERFACE s_axilite port=m_tiles bundle=control
#pragma HLS INTERFACE s_axilite port=n_blocks bundle=control
#pragma HLS INTERFACE s_axilite port=valid_m bundle=control
#pragma HLS INTERFACE s_axilite port=n_beats bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  // Unpack tile buffer: 32 rows x 32 beats (256 BF16 cols) = 16 KiB
  beat_t c_buf[32][32];
#pragma HLS BIND_STORAGE variable=c_buf type=ram_2p impl=bram

  uint64_t total_cycles = 0;
  uint64_t total_beats = 0;

  for (uint32_t m_blk = 0; m_blk < m_tiles; ++m_blk) {
    uint64_t base_row_m = uint64_t(m_blk) * 32ULL;
    uint32_t cur_valid_rows = 0;
    if (base_row_m < uint64_t(valid_m)) {
      uint64_t rem = uint64_t(valid_m) - base_row_m;
      cur_valid_rows = (rem >= 32ULL) ? 32u : uint32_t(rem);
    }

    for (uint32_t n_blk = 0; n_blk < n_blocks; ++n_blk) {
      uint16_t cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma HLS ARRAY_PARTITION variable=cnt complete dim=1

      // Non-blocking drain of 8 x 128 = 1,024 beats per [32, 256] output tile
      uint32_t recvd = 0;
      while (recvd < 1024) {
#pragma HLS PIPELINE II=1
        total_cycles++;
        plio_pkt_t pkt;
        int hit = -1;
        if (cnt[0] < 128 && s_axis_c0.read_nb(pkt)) hit = 0;
        else if (cnt[1] < 128 && s_axis_c1.read_nb(pkt)) hit = 1;
        else if (cnt[2] < 128 && s_axis_c2.read_nb(pkt)) hit = 2;
        else if (cnt[3] < 128 && s_axis_c3.read_nb(pkt)) hit = 3;
        else if (cnt[4] < 128 && s_axis_c4.read_nb(pkt)) hit = 4;
        else if (cnt[5] < 128 && s_axis_c5.read_nb(pkt)) hit = 5;
        else if (cnt[6] < 128 && s_axis_c6.read_nb(pkt)) hit = 6;
        else if (cnt[7] < 128 && s_axis_c7.read_nb(pkt)) hit = 7;

        if (hit >= 0) {
          uint32_t idx = cnt[hit];
          uint32_t mi = (idx >> 4) & 7;
          uint32_t ni = (idx >> 2) & 3;
          uint32_t r  = idx & 3;
          uint32_t row = (mi << 2) + r;
          uint32_t col = (uint32_t(hit) << 2) + ni;
          c_buf[row][col] = pkt.data;
          cnt[hit]++;
          recvd++;
          total_beats++;
        }
      }

      uint64_t base_col = uint64_t(n_blk) * 32ULL;
      for (uint32_t r = 0; r < cur_valid_rows; ++r) {
        uint64_t row_addr = (base_row_m + r) * uint64_t(n_beats) + base_col;
        for (uint32_t c = 0; c < 32; ++c) {
#pragma HLS PIPELINE II=1
          total_cycles++;
          ddr_c[row_addr + c] = c_buf[r][c];
        }
      }
    }
  }

  telemetry_out[0] = total_beats;
  telemetry_out[1] = total_cycles;
}
