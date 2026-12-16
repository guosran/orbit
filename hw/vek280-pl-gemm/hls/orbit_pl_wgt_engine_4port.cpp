// ORBIT VEK280 4-Port Parallel PL Weight Layout Engine (512-bit equiv = 19.2 GB/s @ 300 MHz)
// Reads raw row-major B[K, N] BF16 directly from LPDDR4 across 4 independent
// 128-bit Versal NoC AXI4-MM ports (ZERO CPU pre-packing, full 48-bit strides),
// repacks on-the-fly into AIE-ML mmul<4,8,8> 8x8 micro-tiles in ping-pong BRAM
// at II=1, and drives all 8 AIE-ML ShimPL 128-bit weight PLIO ports concurrently!

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int DATA_W = 128; // 8 x BF16 per beat
using beat_t = ap_uint<DATA_W>;
using plio_pkt_t = ap_axiu<DATA_W, 0, 0, 0>;

template <int PORT_ID>
static void weight_port_worker(
    const beat_t *ddr_b,
    hls::stream<plio_pkt_t> &m_axis_even,
    hls::stream<plio_pkt_t> &m_axis_odd,
    uint32_t m_tiles,
    uint32_t n_blocks,
    uint32_t k_steps,
    uint32_t n_beats) { // row stride of B in 128-bit beats (= N / 8)
#pragma HLS INLINE off

  // Ping-pong BRAM per port: 2 x [64 rows x 8 beats/row] = 2 x 8 KiB
  beat_t buf[2][64][8];
#pragma HLS ARRAY_PARTITION variable=buf complete dim=1
#pragma HLS BIND_STORAGE variable=buf type=ram_2p impl=bram

  const uint32_t total_tiles = m_tiles * n_blocks * k_steps;
  uint32_t m_blk = 0, n_blk = 0, k_blk = 0;

  for (uint32_t step = 0; step <= total_tiles; ++step) {
    const int wr_pp = step & 1;
    const int rd_pp = 1 - wr_pp;
    const bool do_load = (step < total_tiles);
    const bool do_emit = (step > 0);

    const uint64_t base_k_row = uint64_t(k_blk) * 64ULL;
    const uint64_t base_n_col = uint64_t(n_blk) * 32ULL + uint64_t(PORT_ID) * 8ULL;

    // Overlapped II=1 load (512 beats from LPDDR4) + dual-lane 8x8 micro-tile emit
    // (256 beats to even lane + 256 beats to odd lane, interleaved every cycle)!
    for (uint32_t t = 0; t < 512; ++t) {
#pragma HLS PIPELINE II=1
      if (do_load) {
        uint32_t lr = t >> 3; // 0..63
        uint32_t lc = t & 7;  // 0..7 (cols 0..3 -> even lane, cols 4..7 -> odd lane)
        uint64_t addr = (base_k_row + lr) * uint64_t(n_beats) + base_n_col + lc;
        buf[wr_pp][lr][lc] = ddr_b[addr];
      }
      if (do_emit) {
        // Interleave even/odd AIE-ML lanes every cycle so both fill concurrently.
        // Per-lane micro-tile order matching aie_bf16_gemm_core: [ki=0..7][ni=0..3][r=0..7]
        uint32_t lane = t & 1;
        uint32_t idx  = t >> 1; // 0..255
        uint32_t ki   = (idx >> 5) & 7;
        uint32_t ni   = (idx >> 3) & 3;
        uint32_t r    = idx & 7;
        uint32_t row  = (ki << 3) + r;
        uint32_t col  = (lane == 0) ? ni : (4u + ni);

        plio_pkt_t pkt;
        pkt.data = buf[rd_pp][row][col];
        pkt.keep = -1;
        pkt.strb = -1;
        pkt.last = (idx == 255) ? 1 : 0;
        if (lane == 0)
          m_axis_even.write(pkt);
        else
          m_axis_odd.write(pkt);
      }
    }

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

extern "C" void orbit_pl_wgt_engine_4port(
    const beat_t *ddr_b0,
    const beat_t *ddr_b1,
    const beat_t *ddr_b2,
    const beat_t *ddr_b3,
    hls::stream<plio_pkt_t> &m_axis_b0,
    hls::stream<plio_pkt_t> &m_axis_b1,
    hls::stream<plio_pkt_t> &m_axis_b2,
    hls::stream<plio_pkt_t> &m_axis_b3,
    hls::stream<plio_pkt_t> &m_axis_b4,
    hls::stream<plio_pkt_t> &m_axis_b5,
    hls::stream<plio_pkt_t> &m_axis_b6,
    hls::stream<plio_pkt_t> &m_axis_b7,
    uint32_t m_tiles,
    uint32_t n_blocks,
    uint32_t k_steps,
    uint32_t n_beats) {
#pragma HLS INTERFACE m_axi port=ddr_b0 offset=slave bundle=gmem_b0 max_read_burst_length=64 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_b1 offset=slave bundle=gmem_b1 max_read_burst_length=64 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_b2 offset=slave bundle=gmem_b2 max_read_burst_length=64 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_b3 offset=slave bundle=gmem_b3 max_read_burst_length=64 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE axis port=m_axis_b0
#pragma HLS INTERFACE axis port=m_axis_b1
#pragma HLS INTERFACE axis port=m_axis_b2
#pragma HLS INTERFACE axis port=m_axis_b3
#pragma HLS INTERFACE axis port=m_axis_b4
#pragma HLS INTERFACE axis port=m_axis_b5
#pragma HLS INTERFACE axis port=m_axis_b6
#pragma HLS INTERFACE axis port=m_axis_b7
#pragma HLS INTERFACE s_axilite port=ddr_b0 bundle=control
#pragma HLS INTERFACE s_axilite port=ddr_b1 bundle=control
#pragma HLS INTERFACE s_axilite port=ddr_b2 bundle=control
#pragma HLS INTERFACE s_axilite port=ddr_b3 bundle=control
#pragma HLS INTERFACE s_axilite port=m_tiles bundle=control
#pragma HLS INTERFACE s_axilite port=n_blocks bundle=control
#pragma HLS INTERFACE s_axilite port=k_steps bundle=control
#pragma HLS INTERFACE s_axilite port=n_beats bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

#pragma HLS DATAFLOW
  weight_port_worker<0>(ddr_b0, m_axis_b0, m_axis_b1, m_tiles, n_blocks, k_steps, n_beats);
  weight_port_worker<1>(ddr_b1, m_axis_b2, m_axis_b3, m_tiles, n_blocks, k_steps, n_beats);
  weight_port_worker<2>(ddr_b2, m_axis_b4, m_axis_b5, m_tiles, n_blocks, k_steps, n_beats);
  weight_port_worker<3>(ddr_b3, m_axis_b6, m_axis_b7, m_tiles, n_blocks, k_steps, n_beats);
}
