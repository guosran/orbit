// ORBIT VEK280 PL Activation Layout Engine v2 (M_TILE=32, 300 MHz, II=1)
// - Broadcasts dynamic k_steps on 32-bit m_axis_cfg (ZERO RTP locks!)
// - On-the-fly 32x Decode zero-padding (valid_m=1 -> reads only 128B/K-tile!)
// - On-the-fly 4x8 AIE-ML micro-tile repacking in ping-pong BRAM (256 cycles/K-step,
//   exact 1:1 cycle match with 38.4 GB/s 4-port PL Q4 weight dequantizer!)

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int DATA_W = 128; // 8 x BF16 per beat
using beat_t = ap_uint<DATA_W>;
using plio_pkt_t = ap_axiu<DATA_W, 0, 0, 0>;
using cfg_pkt_t = ap_axiu<32, 0, 0, 0>;

extern "C" void orbit_pl_act_engine_v2(
    const beat_t *ddr_a,
    hls::stream<plio_pkt_t> &m_axis_a,
    hls::stream<cfg_pkt_t> &m_axis_cfg,
    uint32_t m_tiles,     // ceil(valid_m / 32)
    uint32_t n_blocks,    // N / 256
    uint32_t k_steps,     // K / 64
    uint32_t valid_m,     // actual valid rows in A (e.g. 1 for Decode -> 32x less DDR!)
    uint32_t k_beats) {   // row stride of A in 128-bit beats (= K / 8)
#pragma HLS INTERFACE m_axi port=ddr_a offset=slave bundle=gmem_a max_read_burst_length=64 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE axis port=m_axis_a
#pragma HLS INTERFACE axis port=m_axis_cfg
#pragma HLS INTERFACE s_axilite port=ddr_a bundle=control
#pragma HLS INTERFACE s_axilite port=m_tiles bundle=control
#pragma HLS INTERFACE s_axilite port=n_blocks bundle=control
#pragma HLS INTERFACE s_axilite port=k_steps bundle=control
#pragma HLS INTERFACE s_axilite port=valid_m bundle=control
#pragma HLS INTERFACE s_axilite port=k_beats bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  // Ping-pong BRAM: 2 x [32 rows x 8 beats/row] = 2 x 4 KiB
  beat_t buf[2][32][8];
#pragma HLS ARRAY_PARTITION variable=buf complete dim=1
#pragma HLS BIND_STORAGE variable=buf type=ram_2p impl=bram

  const uint32_t total_tiles = m_tiles * n_blocks * k_steps;
  uint32_t m_blk = 0, n_blk = 0, k_blk = 0;
  uint32_t prev_valid_rows = 0;

  for (uint32_t step = 0; step <= total_tiles; ++step) {
    const int wr_pp = step & 1;
    const int rd_pp = 1 - wr_pp;
    const bool do_load = (step < total_tiles);
    const bool do_emit = (step > 0);

    // Emit 1 dynamic k_steps config word at the start of every (m_blk, n_blk) output tile
    if (do_load && k_blk == 0) {
      cfg_pkt_t cpkt;
      cpkt.data = k_steps;
      cpkt.keep = 0xF;
      cpkt.strb = 0xF;
      cpkt.last = 1;
      m_axis_cfg.write(cpkt);
    }

    uint32_t cur_valid_rows = 0;
    uint64_t base_row_m = uint64_t(m_blk) * 32ULL;
    uint64_t base_k_col = uint64_t(k_blk) * 8ULL;
    if (do_load) {
      if (base_row_m < uint64_t(valid_m)) {
        uint64_t rem = uint64_t(valid_m) - base_row_m;
        cur_valid_rows = (rem >= 32ULL) ? 32u : uint32_t(rem);
      }
    }

    // Overlapped II=1 load (wr_pp) + 4x8 micro-tile emit (rd_pp): 256 cycles/tile!
    for (uint32_t t = 0; t < 256; ++t) {
#pragma HLS PIPELINE II=1
      if (do_load) {
        uint32_t lr = t >> 3; // 0..31
        uint32_t lc = t & 7;  // 0..7
        if (lr < cur_valid_rows) {
          uint64_t addr = (base_row_m + lr) * uint64_t(k_beats) + base_k_col + lc;
          buf[wr_pp][lr][lc] = ddr_a[addr];
        }
      }
      if (do_emit) {
        // Exact AIE-ML mmul<4,8,8> inA micro-tile order: [mi=0..7][ki=0..7][r=0..3]
        uint32_t mi = (t >> 5) & 7;
        uint32_t ki = (t >> 2) & 7;
        uint32_t r  = t & 3;
        uint32_t row = (mi << 2) + r;
        plio_pkt_t pkt;
        pkt.data = (row < prev_valid_rows) ? buf[rd_pp][row][ki] : beat_t(0);
        pkt.keep = -1;
        pkt.strb = -1;
        pkt.last = (t == 255) ? 1 : 0;
        m_axis_a.write(pkt);
      }
    }

    prev_valid_rows = cur_valid_rows;
    if (do_load) {
      if (k_blk + 1 < k_steps) {
        k_blk++;
      } else {
        k_blk = 0;
        if (n_blk + 1 < n_blocks) {
          n_blk++;
        } else {
          n_blk = 0;
          m_blk++;
        }
      }
    }
  }
}
