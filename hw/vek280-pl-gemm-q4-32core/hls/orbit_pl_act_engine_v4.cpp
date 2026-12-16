// ORBIT VEK280 Phase 5: Persistent Command-Queue + Dual-Mode (M=4 GEMV / M=32 GEMM) Activation Engine
//
// Fixes TWO Phase-3 shortcuts:
//   1. No longer hardcodes 256 beats (M=32) per k_step on Decode M=1:
//      m_tile_rows == 4 emits only 32 beats/k_step (8x less PLIO + AIE traffic!).
//   2. Persistent Command Queue (num_cmds descriptors): 1 xrtRunStart executes
//      multiple consecutive GEMMs seamlessly without 145x CPU stop/start bubbles!

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int DATA_W = 128; // 8 x BF16 per beat
using beat_t = ap_uint<DATA_W>;
using plio_pkt_t = ap_axiu<DATA_W, 0, 0, 0>;
using cfg_pkt_t = ap_axiu<32, 0, 0, 0>;

// 8 x uint32_t (32 bytes) per activation command descriptor in DDR
struct ActCmdDesc {
  uint32_t act_beat_offset; // start offset in ddr_a (in 128-bit beats)
  uint32_t m_tiles;         // ceil(valid_m / m_tile_rows)
  uint32_t n_blocks;        // N / 256
  uint32_t k_steps;         // K / 256
  uint32_t valid_m;         // actual valid rows
  uint32_t k_beats;         // K / 8
  uint32_t m_tile_rows;     // 4 (Decode GEMV) or 32 (Prefill GEMM)
  uint32_t reserved;
};

extern "C" void orbit_pl_act_engine_v4(
    const beat_t *ddr_a,
    const ActCmdDesc *cmd_queue,
    hls::stream<plio_pkt_t> &m_axis_a0,
    hls::stream<plio_pkt_t> &m_axis_a1,
    hls::stream<plio_pkt_t> &m_axis_a2,
    hls::stream<plio_pkt_t> &m_axis_a3,
    hls::stream<cfg_pkt_t> &m_axis_cfg0,
    hls::stream<cfg_pkt_t> &m_axis_cfg1,
    hls::stream<cfg_pkt_t> &m_axis_cfg2,
    hls::stream<cfg_pkt_t> &m_axis_cfg3,
    uint32_t num_cmds) {
#pragma HLS INTERFACE m_axi port=ddr_a offset=slave bundle=gmem_a max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=cmd_queue offset=slave bundle=gmem_a max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE axis port=m_axis_a0
#pragma HLS INTERFACE axis port=m_axis_a1
#pragma HLS INTERFACE axis port=m_axis_a2
#pragma HLS INTERFACE axis port=m_axis_a3
#pragma HLS INTERFACE axis port=m_axis_cfg0
#pragma HLS INTERFACE axis port=m_axis_cfg1
#pragma HLS INTERFACE axis port=m_axis_cfg2
#pragma HLS INTERFACE axis port=m_axis_cfg3
#pragma HLS INTERFACE s_axilite port=ddr_a bundle=control
#pragma HLS INTERFACE s_axilite port=cmd_queue bundle=control
#pragma HLS INTERFACE s_axilite port=num_cmds bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  beat_t a_cache[4][32 * 512];
#pragma HLS ARRAY_PARTITION variable=a_cache complete dim=1
#pragma HLS BIND_STORAGE variable=a_cache type=ram_2p impl=uram

  // Preload up to 256 descriptors into on-chip BRAM ONCE (0 extra NoC NMUs, 0 contention!)
  ActCmdDesc cmd_buf[256];
  const uint32_t safe_cmds = (num_cmds <= 256u) ? num_cmds : 256u;
  for (uint32_t cid = 0; cid < safe_cmds; ++cid) {
#pragma HLS PIPELINE II=1
    cmd_buf[cid] = cmd_queue[cid];
  }

  for (uint32_t cid = 0; cid < safe_cmds; ++cid) {
    ActCmdDesc cmd = cmd_buf[cid];
    const uint32_t tile_rows = (cmd.m_tile_rows == 4u) ? 4u : 32u;
    const uint32_t beats_per_k = (tile_rows == 4u) ? 32u : 256u;

    for (uint32_t m_blk = 0; m_blk < cmd.m_tiles; ++m_blk) {
      uint64_t base_row_m = uint64_t(m_blk) * uint64_t(tile_rows);
      uint32_t cur_valid_rows = 0;
      if (base_row_m < uint64_t(cmd.valid_m)) {
        uint64_t rem = uint64_t(cmd.valid_m) - base_row_m;
        cur_valid_rows = (rem >= uint64_t(tile_rows)) ? tile_rows : uint32_t(rem);
      }

      // 1. Load A[cur_valid_rows, K] into URAM once per m_blk (LOOP_FLATTEN off enables AXI burst!)
      // Guard against k_beats > 2048 (512 beats/bank = K <= 16384) to prevent URAM overflow.
      const uint32_t safe_k_beats = (cmd.k_beats <= 2048u) ? cmd.k_beats : 2048u;
      for (uint32_t r = 0; r < cur_valid_rows; ++r) {
#pragma HLS LOOP_FLATTEN off
        const beat_t *row_ptr = ddr_a + uint64_t(cmd.act_beat_offset) +
                                (base_row_m + r) * uint64_t(cmd.k_beats);
        for (uint32_t c = 0; c < safe_k_beats; ++c) {
#pragma HLS PIPELINE II=1
          beat_t w = row_ptr[c];
          uint32_t s = (c >> 3) & 3;
          uint32_t col_s = ((c >> 5) << 3) | (c & 7);
          uint32_t idx = (r << 9) | col_s;
          if (s == 0) a_cache[0][idx] = w;
          else if (s == 1) a_cache[1][idx] = w;
          else if (s == 2) a_cache[2][idx] = w;
          else a_cache[3][idx] = w;
        }
      }

      // 2. Stream n_blocks x k_steps (32 beats/k_step for M=4 GEMV, 256 for M=32 GEMM)
      for (uint32_t n_blk = 0; n_blk < cmd.n_blocks; ++n_blk) {
        cfg_pkt_t cpkt;
        cpkt.data = cmd.k_steps;
        cpkt.keep = 0xF;
        cpkt.strb = 0xF;
        cpkt.last = 1;
        m_axis_cfg0.write(cpkt);
        m_axis_cfg1.write(cpkt);
        m_axis_cfg2.write(cpkt);
        m_axis_cfg3.write(cpkt);

        for (uint32_t k_blk = 0; k_blk < cmd.k_steps; ++k_blk) {
          for (uint32_t t = 0; t < beats_per_k; ++t) {
#pragma HLS PIPELINE II=1
            uint32_t mi  = (t >> 5) & 7;
            uint32_t ki  = (t >> 2) & 7;
            uint32_t rr  = t & 3;
            uint32_t row = (mi << 2) + rr;
            uint32_t idx = (row << 9) | ((k_blk & 63u) << 3) | ki;
            bool row_ok = (row < cur_valid_rows) && (k_blk < 64u);
            uint32_t c0 = (k_blk << 5) | ki;
            uint32_t c1 = c0 | 8u;
            uint32_t c2 = c0 | 16u;
            uint32_t c3 = c0 | 24u;

            plio_pkt_t p0, p1, p2, p3;
            p0.data = (row_ok && c0 < safe_k_beats) ? a_cache[0][idx] : beat_t(0);
            p1.data = (row_ok && c1 < safe_k_beats) ? a_cache[1][idx] : beat_t(0);
            p2.data = (row_ok && c2 < safe_k_beats) ? a_cache[2][idx] : beat_t(0);
            p3.data = (row_ok && c3 < safe_k_beats) ? a_cache[3][idx] : beat_t(0);
            ap_uint<1> is_last = (t == beats_per_k - 1u) ? 1 : 0;
            p0.keep = -1; p0.strb = -1; p0.last = is_last;
            p1.keep = -1; p1.strb = -1; p1.last = is_last;
            p2.keep = -1; p2.strb = -1; p2.last = is_last;
            p3.keep = -1; p3.strb = -1; p3.last = is_last;

            m_axis_a0.write(p0);
            m_axis_a1.write(p1);
            m_axis_a2.write(p2);
            m_axis_a3.write(p3);
          }
        }
      }
    }
  }
}
