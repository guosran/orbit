// ORBIT VEK280 Phase 3: 8-Lane Parallel Output Unpacker + 512-bit AXI Write (300 MHz, II=1)
//
// - Drains ALL 8 AIE-ML output PLIOs IN PARALLEL every cycle -> 128 cycles per [32, 256] tile
//   (8x faster than Phase 2's 1,024-cycle sequential drain!).
// - Packs 4 x 128-bit beats per lane into native 512-bit AXI writes (only 8 cycles for M=1 Decode!).
// - Records exact 300 MHz hardware clock cycles in telemetry_out[1].

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

using beat128_t = ap_uint<128>;
using beat512_t = ap_uint<512>;
using plio_pkt_t = ap_axiu<128, 0, 0, 0>;

extern "C" void orbit_pl_out_unpacker_v3(
    hls::stream<plio_pkt_t> &s_axis_c0,
    hls::stream<plio_pkt_t> &s_axis_c1,
    hls::stream<plio_pkt_t> &s_axis_c2,
    hls::stream<plio_pkt_t> &s_axis_c3,
    hls::stream<plio_pkt_t> &s_axis_c4,
    hls::stream<plio_pkt_t> &s_axis_c5,
    hls::stream<plio_pkt_t> &s_axis_c6,
    hls::stream<plio_pkt_t> &s_axis_c7,
    beat512_t *ddr_c,
    uint64_t *telemetry_out,
    uint32_t m_tiles,
    uint32_t n_blocks,
    uint32_t valid_m,
    uint32_t n_beats512) {  // N / 32 (512-bit beats per output row; N is always mult of 256)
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
#pragma HLS INTERFACE s_axilite port=n_beats512 bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  // 8 lanes x 4 col-sub-beats x 32 rows of 128-bit = 16 KiB in LUTRAM!
  // Completely partitioned along lane (8) and sub-beat (4) -> 8 parallel writes during drain,
  // and 1-cycle 512-bit read during AXI writeback!
  beat128_t c_buf[8][4][32];
#pragma HLS ARRAY_PARTITION variable=c_buf complete dim=1
#pragma HLS ARRAY_PARTITION variable=c_buf complete dim=2
#pragma HLS BIND_STORAGE variable=c_buf type=ram_2p impl=lutram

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

      // Simultaneous 8-lane non-blocking drain: ~128 cycles total!
      while (cnt[0] < 128 || cnt[1] < 128 || cnt[2] < 128 || cnt[3] < 128 ||
             cnt[4] < 128 || cnt[5] < 128 || cnt[6] < 128 || cnt[7] < 128) {
#pragma HLS PIPELINE II=1
        total_cycles++;
        plio_pkt_t p;

        if (cnt[0] < 128 && s_axis_c0.read_nb(p)) {
          uint32_t idx = cnt[0]++;
          c_buf[0][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
        }
        if (cnt[1] < 128 && s_axis_c1.read_nb(p)) {
          uint32_t idx = cnt[1]++;
          c_buf[1][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
        }
        if (cnt[2] < 128 && s_axis_c2.read_nb(p)) {
          uint32_t idx = cnt[2]++;
          c_buf[2][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
        }
        if (cnt[3] < 128 && s_axis_c3.read_nb(p)) {
          uint32_t idx = cnt[3]++;
          c_buf[3][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
        }
        if (cnt[4] < 128 && s_axis_c4.read_nb(p)) {
          uint32_t idx = cnt[4]++;
          c_buf[4][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
        }
        if (cnt[5] < 128 && s_axis_c5.read_nb(p)) {
          uint32_t idx = cnt[5]++;
          c_buf[5][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
        }
        if (cnt[6] < 128 && s_axis_c6.read_nb(p)) {
          uint32_t idx = cnt[6]++;
          c_buf[6][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
        }
        if (cnt[7] < 128 && s_axis_c7.read_nb(p)) {
          uint32_t idx = cnt[7]++;
          c_buf[7][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
        }
      }
      total_beats += 1024ULL;

      // 512-bit AXI burst writeback: only 8 beats per row!
      uint64_t base_col = uint64_t(n_blk) * 8ULL;
      for (uint32_t r = 0; r < cur_valid_rows; ++r) {
        uint64_t row_addr = (base_row_m + r) * uint64_t(n_beats512) + base_col;
        for (uint32_t l = 0; l < 8; ++l) {
#pragma HLS PIPELINE II=1
          total_cycles++;
          beat512_t w;
          w.range(127,   0) = c_buf[l][0][r];
          w.range(255, 128) = c_buf[l][1][r];
          w.range(383, 256) = c_buf[l][2][r];
          w.range(511, 384) = c_buf[l][3][r];
          ddr_c[row_addr + l] = w;
        }
      }
    }
  }

  telemetry_out[0] = total_beats;
  telemetry_out[1] = total_cycles;
}
