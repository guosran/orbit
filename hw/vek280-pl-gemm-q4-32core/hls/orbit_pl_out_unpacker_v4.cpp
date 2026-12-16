// ORBIT VEK280 Phase 5: Persistent Command-Queue + Dual-Mode (M=4 GEMV / M=32 GEMM) Output Unpacker
//
// Fixes TWO Phase-3 shortcuts:
//   1. Drains only 16 beats/lane when m_tile_rows == 4 (8x faster drain for Decode M=1!)
//      instead of waiting for 128 beats (124 beats of zeros).
//   2. Persistent Command Queue (num_cmds descriptors): executes multiple consecutive GEMMs
//      under 1 xrtRunStart, eliminating 145x CPU stop/start & IRQ overhead.

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

using beat128_t = ap_uint<128>;
using beat512_t = ap_uint<512>;
using plio_pkt_t = ap_axiu<128, 0, 0, 0>;

struct OutCmdDesc {
  uint32_t out_beat512_offset; // start offset in ddr_c (in 512-bit beats)
  uint32_t m_tiles;            // ceil(valid_m / m_tile_rows)
  uint32_t n_blocks;           // N / 256
  uint32_t valid_m;            // actual valid rows
  uint32_t n_beats512;         // N / 32
  uint32_t m_tile_rows;        // 4 (Decode GEMV) or 32 (Prefill GEMM)
  uint32_t reserved0;
  uint32_t reserved1;
};

extern "C" void orbit_pl_out_unpacker_v4(
    hls::stream<plio_pkt_t> &s_axis_c0,
    hls::stream<plio_pkt_t> &s_axis_c1,
    hls::stream<plio_pkt_t> &s_axis_c2,
    hls::stream<plio_pkt_t> &s_axis_c3,
    hls::stream<plio_pkt_t> &s_axis_c4,
    hls::stream<plio_pkt_t> &s_axis_c5,
    hls::stream<plio_pkt_t> &s_axis_c6,
    hls::stream<plio_pkt_t> &s_axis_c7,
    beat512_t *ddr_c,
    const OutCmdDesc *cmd_queue,
    uint64_t *telemetry_out,
    uint32_t num_cmds) {
#pragma HLS INTERFACE axis port=s_axis_c0
#pragma HLS INTERFACE axis port=s_axis_c1
#pragma HLS INTERFACE axis port=s_axis_c2
#pragma HLS INTERFACE axis port=s_axis_c3
#pragma HLS INTERFACE axis port=s_axis_c4
#pragma HLS INTERFACE axis port=s_axis_c5
#pragma HLS INTERFACE axis port=s_axis_c6
#pragma HLS INTERFACE axis port=s_axis_c7
#pragma HLS INTERFACE m_axi port=ddr_c offset=slave bundle=gmem_c max_write_burst_length=64 num_write_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=cmd_queue offset=slave bundle=gmem_tel max_read_burst_length=16 num_read_outstanding=4 max_write_burst_length=16 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=telemetry_out offset=slave bundle=gmem_tel max_read_burst_length=16 num_read_outstanding=4 max_write_burst_length=16 num_write_outstanding=4
#pragma HLS INTERFACE s_axilite port=ddr_c bundle=control
#pragma HLS INTERFACE s_axilite port=cmd_queue bundle=control
#pragma HLS INTERFACE s_axilite port=telemetry_out bundle=control
#pragma HLS INTERFACE s_axilite port=num_cmds bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  beat128_t c_buf[8][4][32];
#pragma HLS ARRAY_PARTITION variable=c_buf complete dim=1
#pragma HLS ARRAY_PARTITION variable=c_buf complete dim=2
#pragma HLS BIND_STORAGE variable=c_buf type=ram_2p impl=lutram

  uint64_t total_cycles = 0;
  uint64_t total_beats = 0;

  // Preload up to 256 descriptors into on-chip BRAM ONCE (shares gmem_tel -> 0 extra NoC NMUs!)
  OutCmdDesc cmd_buf[256];
  const uint32_t safe_cmds = (num_cmds <= 256u) ? num_cmds : 256u;
  for (uint32_t cid = 0; cid < safe_cmds; ++cid) {
#pragma HLS PIPELINE II=1
    cmd_buf[cid] = cmd_queue[cid];
  }

  for (uint32_t cid = 0; cid < safe_cmds; ++cid) {
    OutCmdDesc cmd = cmd_buf[cid];
    const uint32_t tile_rows = (cmd.m_tile_rows == 4u) ? 4u : 32u;
    const uint16_t beats_per_lane = (tile_rows == 4u) ? 16u : 128u;

    for (uint32_t m_blk = 0; m_blk < cmd.m_tiles; ++m_blk) {
      uint64_t base_row_m = uint64_t(m_blk) * uint64_t(tile_rows);
      uint32_t cur_valid_rows = 0;
      if (base_row_m < uint64_t(cmd.valid_m)) {
        uint64_t rem = uint64_t(cmd.valid_m) - base_row_m;
        cur_valid_rows = (rem >= uint64_t(tile_rows)) ? tile_rows : uint32_t(rem);
      }

      for (uint32_t n_blk = 0; n_blk < cmd.n_blocks; ++n_blk) {
        uint16_t cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma HLS ARRAY_PARTITION variable=cnt complete dim=1

        while (cnt[0] < beats_per_lane || cnt[1] < beats_per_lane ||
               cnt[2] < beats_per_lane || cnt[3] < beats_per_lane ||
               cnt[4] < beats_per_lane || cnt[5] < beats_per_lane ||
               cnt[6] < beats_per_lane || cnt[7] < beats_per_lane) {
#pragma HLS PIPELINE II=1
          total_cycles++;
          plio_pkt_t p;

          if (cnt[0] < beats_per_lane && s_axis_c0.read_nb(p)) {
            uint32_t idx = cnt[0]++;
            c_buf[0][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
          }
          if (cnt[1] < beats_per_lane && s_axis_c1.read_nb(p)) {
            uint32_t idx = cnt[1]++;
            c_buf[1][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
          }
          if (cnt[2] < beats_per_lane && s_axis_c2.read_nb(p)) {
            uint32_t idx = cnt[2]++;
            c_buf[2][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
          }
          if (cnt[3] < beats_per_lane && s_axis_c3.read_nb(p)) {
            uint32_t idx = cnt[3]++;
            c_buf[3][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
          }
          if (cnt[4] < beats_per_lane && s_axis_c4.read_nb(p)) {
            uint32_t idx = cnt[4]++;
            c_buf[4][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
          }
          if (cnt[5] < beats_per_lane && s_axis_c5.read_nb(p)) {
            uint32_t idx = cnt[5]++;
            c_buf[5][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
          }
          if (cnt[6] < beats_per_lane && s_axis_c6.read_nb(p)) {
            uint32_t idx = cnt[6]++;
            c_buf[6][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
          }
          if (cnt[7] < beats_per_lane && s_axis_c7.read_nb(p)) {
            uint32_t idx = cnt[7]++;
            c_buf[7][(idx >> 2) & 3][((idx >> 4) << 2) | (idx & 3)] = p.data;
          }
        }
        total_beats += uint64_t(beats_per_lane) * 8ULL;

        uint64_t base_col = uint64_t(n_blk) * 8ULL;
        for (uint32_t r = 0; r < cur_valid_rows; ++r) {
#pragma HLS LOOP_FLATTEN off
          beat512_t *row_ptr = ddr_c + uint64_t(cmd.out_beat512_offset) +
                               (base_row_m + r) * uint64_t(cmd.n_beats512) + base_col;
          for (uint32_t l = 0; l < 8; ++l) {
#pragma HLS PIPELINE II=1
            total_cycles++;
            beat512_t w;
            w.range(127,   0) = c_buf[l][0][r];
            w.range(255, 128) = c_buf[l][1][r];
            w.range(383, 256) = c_buf[l][2][r];
            w.range(511, 384) = c_buf[l][3][r];
            row_ptr[l] = w;
          }
        }
      }
    }
  }

  telemetry_out[0] = total_beats;
  telemetry_out[1] = total_cycles;
}
