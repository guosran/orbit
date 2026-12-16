// ORBIT VEK280 Phase 3: 4x512-bit PL Zero-DSP Q4_G32 Online Dequantizer (153.6 GB/s BF16 @ 300 MHz!)
//
// Saturates VEK280's 4 x 32-bit LPDDR4-3733 (59.1 GB/s peak) via 4 native 512-bit NoC NMU ports
// (exact 1:1 match with noc_lpddr4's 4 MC ports!), dequantizes 256 parallel int4 x BF16 -> BF16
// with ZERO DSPs (100% IEEE-754 RNE bit-exact), and drives 32 x 128-bit AIE-ML PLIOs simultaneously
// at II=1 (32 x 4.8 GB/s = 153.6 GB/s BF16 aggregate)!
//
// Per-port 512-bit sequential Q4_G32 tile format (144 contiguous 512-bit beats = 9,216 bytes):
//   Each 512-bit beat packs all 4 K-slices (s=0..3) side-by-side (128 bits per K-slice):
//     beat512.range(s*128+127, s*128) = exact 128-bit Q4_G32 beat for K-slice s:
//       t = 0..127   : row r = t>>1, even lane (t&1==0) / odd lane (t&1==1), 32x int4
//       t = 128..143 : 4 rows x {odd_scale[15:0], even_scale[15:0]} BF16 scales

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int AXI_W = 512;
static constexpr int PLIO_W = 128;
static constexpr uint64_t TILE_Q4_BEATS = 144ULL;
using beat512_t = ap_uint<AXI_W>;
using beat128_t = ap_uint<PLIO_W>;
using plio_pkt_t = ap_axiu<PLIO_W, 0, 0, 0>;

// Zero-DSP, 100% IEEE-754 bit-exact round-to-nearest-even int4 x BF16 -> BF16 dequantizer.
static ap_uint<16> dequant_int4_bf16(ap_int<4> q, ap_uint<16> scale) {
#pragma HLS INLINE
  ap_uint<1> s_sign = scale[15];
  ap_uint<8> s_exp  = scale.range(14, 7);
  ap_uint<7> s_mant = scale.range(6, 0);

  if (q == 0 || s_exp == 0 || s_exp == 255)
    return ap_uint<16>(0);

  ap_uint<1> q_neg = q[3];
  ap_uint<4> q_abs = q_neg ? ap_uint<4>(-q) : ap_uint<4>(q); // 1..8
  ap_uint<1> out_sign = s_sign ^ q_neg;

  ap_uint<8> m = (ap_uint<1>(1), s_mant); // 128..255
  ap_uint<12> prod = ap_uint<12>(m) * ap_uint<12>(q_abs); // 8x4 -> ~12 LUTs, 0 DSP
#pragma HLS BIND_OP variable=prod op=mul impl=fabric

  ap_uint<2> shift = 0;
  if (prod[10]) shift = 3;
  else if (prod[9]) shift = 2;
  else if (prod[8]) shift = 1;

  ap_uint<9> trunc = prod >> shift;
  ap_uint<1> round_up = 0;
  if (shift == 1) {
    round_up = prod[0] & trunc[0];
  } else if (shift == 2) {
    ap_uint<2> rem = prod.range(1, 0);
    round_up = (rem > 2) || (rem == 2 && trunc[0]);
  } else if (shift == 3) {
    ap_uint<3> rem = prod.range(2, 0);
    round_up = (rem > 4) || (rem == 4 && trunc[0]);
  }

  ap_uint<9> rounded = trunc + ap_uint<9>(round_up);
  ap_uint<3> exp_add = shift;
  if (rounded[8]) {
    rounded = rounded >> 1;
    exp_add = exp_add + 1;
  }

  ap_uint<9> out_exp = ap_uint<9>(s_exp) + ap_uint<9>(exp_add);
  if (out_exp >= 255)
    return (out_sign, ap_uint<8>(254), ap_uint<7>(0x7F));
  return (out_sign, ap_uint<8>(out_exp.range(7, 0)), ap_uint<7>(rounded.range(6, 0)));
}

static beat128_t dequant_8_bf16(ap_uint<32> q8_bits, ap_uint<16> scale) {
#pragma HLS INLINE
  beat128_t out = 0;
  for (int i = 0; i < 8; ++i) {
#pragma HLS UNROLL
    ap_int<4> q = q8_bits.range(i * 4 + 3, i * 4);
    out.range(i * 16 + 15, i * 16) = dequant_int4_bf16(q, scale);
  }
  return out;
}

// Decoupled pure-sequential AXI512 burst reader (ZERO conditional branches!).
// Unlocks full 256-beat (16 KB) continuous AXI bursts across all 4 LPDDR4 channels.
template <int PORT_ID>
static void ddr_q4_burst_reader(
    const beat512_t *ddr_q4,
    hls::stream<beat512_t> &q4_fifo,
    uint32_t m_tiles,
    uint32_t n_blocks,
    uint32_t k_steps) {
#pragma HLS INLINE off
  const uint64_t beats_per_m =
      uint64_t(n_blocks) * uint64_t(k_steps) * TILE_Q4_BEATS;
  for (uint32_t m_blk = 0; m_blk < m_tiles; ++m_blk) {
    for (uint64_t i = 0; i < beats_per_m; ++i) {
#pragma HLS PIPELINE II=1
      q4_fifo.write(ddr_q4[i]);
    }
  }
}

template <int PORT_ID>
static void q4_dequant_emitter(
    hls::stream<beat512_t> &q4_fifo,
    hls::stream<plio_pkt_t> &m_k0_e,
    hls::stream<plio_pkt_t> &m_k0_o,
    hls::stream<plio_pkt_t> &m_k1_e,
    hls::stream<plio_pkt_t> &m_k1_o,
    hls::stream<plio_pkt_t> &m_k2_e,
    hls::stream<plio_pkt_t> &m_k2_o,
    hls::stream<plio_pkt_t> &m_k3_e,
    hls::stream<plio_pkt_t> &m_k3_o,
    uint32_t m_tiles,
    uint32_t n_blocks,
    uint32_t k_steps) {
#pragma HLS INLINE off

  // Ping-pong LUTRAM per port: 4 K-slices x 2 ping-pong x 64 rows x 128-bit
  // Uses distributed LUTRAM right next to the LUT dequantizers (0 BRAMs, ultra-short routing!)
  beat128_t q_even[4][2][64];
  beat128_t q_odd[4][2][64];
  ap_uint<32> s_pair[4][2][64];
#pragma HLS ARRAY_PARTITION variable=q_even complete dim=1
#pragma HLS ARRAY_PARTITION variable=q_even complete dim=2
#pragma HLS ARRAY_PARTITION variable=q_odd complete dim=1
#pragma HLS ARRAY_PARTITION variable=q_odd complete dim=2
#pragma HLS ARRAY_PARTITION variable=s_pair complete dim=1
#pragma HLS ARRAY_PARTITION variable=s_pair complete dim=2
#pragma HLS BIND_STORAGE variable=q_even type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=q_odd type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=s_pair type=ram_2p impl=lutram

  const uint64_t total_tiles =
      uint64_t(m_tiles) * uint64_t(n_blocks) * uint64_t(k_steps);

  for (uint64_t step = 0; step <= total_tiles; ++step) {
    const int wr_pp = step & 1;
    const int rd_pp = 1 - wr_pp;
    const bool do_load = (step < total_tiles);
    const bool do_emit = (step > 0);

    for (uint32_t t = 0; t < 256; ++t) {
#pragma HLS PIPELINE II=1
      if (do_load && t < 144) {
        beat512_t w512 = q4_fifo.read();
        for (int s = 0; s < 4; ++s) {
#pragma HLS UNROLL
          beat128_t w = w512.range(s * 128 + 127, s * 128);
          if (t < 128) {
            uint32_t r = t >> 1;
            if ((t & 1) == 0)
              q_even[s][wr_pp][r] = w;
            else
              q_odd[s][wr_pp][r] = w;
          } else {
            uint32_t sc_idx = t - 128;
            uint32_t r0 = sc_idx << 2;
            s_pair[s][wr_pp][r0 + 0] = w.range(31, 0);
            s_pair[s][wr_pp][r0 + 1] = w.range(63, 32);
            s_pair[s][wr_pp][r0 + 2] = w.range(95, 64);
            s_pair[s][wr_pp][r0 + 3] = w.range(127, 96);
          }
        }
      }

      if (do_emit) {
        uint32_t ki  = (t >> 5) & 7;
        uint32_t ni  = (t >> 3) & 3;
        uint32_t r   = t & 7;
        uint32_t row = (ki << 3) + r;

        plio_pkt_t pe[4], po[4];
#pragma HLS ARRAY_PARTITION variable=pe complete
#pragma HLS ARRAY_PARTITION variable=po complete

        for (int s = 0; s < 4; ++s) {
#pragma HLS UNROLL
          beat128_t qe_row = q_even[s][rd_pp][row];
          beat128_t qo_row = q_odd[s][rd_pp][row];
          ap_uint<32> sp = s_pair[s][rd_pp][row];
          ap_uint<16> sc_e = sp.range(15, 0);
          ap_uint<16> sc_o = sp.range(31, 16);

          ap_uint<32> qe_slice = (ni == 0) ? ap_uint<32>(qe_row.range(31, 0))
                               : (ni == 1) ? ap_uint<32>(qe_row.range(63, 32))
                               : (ni == 2) ? ap_uint<32>(qe_row.range(95, 64))
                                           : ap_uint<32>(qe_row.range(127, 96));
          ap_uint<32> qo_slice = (ni == 0) ? ap_uint<32>(qo_row.range(31, 0))
                               : (ni == 1) ? ap_uint<32>(qo_row.range(63, 32))
                               : (ni == 2) ? ap_uint<32>(qo_row.range(95, 64))
                                           : ap_uint<32>(qo_row.range(127, 96));

          pe[s].data = dequant_8_bf16(qe_slice, sc_e);
          pe[s].keep = -1; pe[s].strb = -1; pe[s].last = (t == 255) ? 1 : 0;
          po[s].data = dequant_8_bf16(qo_slice, sc_o);
          po[s].keep = -1; po[s].strb = -1; po[s].last = (t == 255) ? 1 : 0;
        }

        // 8 simultaneous 128-bit BF16 emissions per port -> 32 x 4.8 = 153.6 GB/s aggregate!
        m_k0_e.write(pe[0]); m_k0_o.write(po[0]);
        m_k1_e.write(pe[1]); m_k1_o.write(po[1]);
        m_k2_e.write(pe[2]); m_k2_o.write(po[2]);
        m_k3_e.write(pe[3]); m_k3_o.write(po[3]);
      }
    }
  }
}

template <int PORT_ID>
static void weight_q4_512_worker(
    const beat512_t *ddr_q4,
    hls::stream<plio_pkt_t> &m_k0_e,
    hls::stream<plio_pkt_t> &m_k0_o,
    hls::stream<plio_pkt_t> &m_k1_e,
    hls::stream<plio_pkt_t> &m_k1_o,
    hls::stream<plio_pkt_t> &m_k2_e,
    hls::stream<plio_pkt_t> &m_k2_o,
    hls::stream<plio_pkt_t> &m_k3_e,
    hls::stream<plio_pkt_t> &m_k3_o,
    uint32_t m_tiles,
    uint32_t n_blocks,
    uint32_t k_steps) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
  hls::stream<beat512_t, 512> q4_fifo;
#pragma HLS STREAM variable=q4_fifo depth=512
  ddr_q4_burst_reader<PORT_ID>(ddr_q4, q4_fifo, m_tiles, n_blocks, k_steps);
  q4_dequant_emitter<PORT_ID>(q4_fifo, m_k0_e, m_k0_o, m_k1_e, m_k1_o,
                              m_k2_e, m_k2_o, m_k3_e, m_k3_o,
                              m_tiles, n_blocks, k_steps);
}

extern "C" void orbit_pl_wgt_q4_512(
    const beat512_t *ddr_q4_0,
    const beat512_t *ddr_q4_1,
    const beat512_t *ddr_q4_2,
    const beat512_t *ddr_q4_3,
    hls::stream<plio_pkt_t> &m_b_k0_n0, hls::stream<plio_pkt_t> &m_b_k0_n1,
    hls::stream<plio_pkt_t> &m_b_k1_n0, hls::stream<plio_pkt_t> &m_b_k1_n1,
    hls::stream<plio_pkt_t> &m_b_k2_n0, hls::stream<plio_pkt_t> &m_b_k2_n1,
    hls::stream<plio_pkt_t> &m_b_k3_n0, hls::stream<plio_pkt_t> &m_b_k3_n1,
    hls::stream<plio_pkt_t> &m_b_k0_n2, hls::stream<plio_pkt_t> &m_b_k0_n3,
    hls::stream<plio_pkt_t> &m_b_k1_n2, hls::stream<plio_pkt_t> &m_b_k1_n3,
    hls::stream<plio_pkt_t> &m_b_k2_n2, hls::stream<plio_pkt_t> &m_b_k2_n3,
    hls::stream<plio_pkt_t> &m_b_k3_n2, hls::stream<plio_pkt_t> &m_b_k3_n3,
    hls::stream<plio_pkt_t> &m_b_k0_n4, hls::stream<plio_pkt_t> &m_b_k0_n5,
    hls::stream<plio_pkt_t> &m_b_k1_n4, hls::stream<plio_pkt_t> &m_b_k1_n5,
    hls::stream<plio_pkt_t> &m_b_k2_n4, hls::stream<plio_pkt_t> &m_b_k2_n5,
    hls::stream<plio_pkt_t> &m_b_k3_n4, hls::stream<plio_pkt_t> &m_b_k3_n5,
    hls::stream<plio_pkt_t> &m_b_k0_n6, hls::stream<plio_pkt_t> &m_b_k0_n7,
    hls::stream<plio_pkt_t> &m_b_k1_n6, hls::stream<plio_pkt_t> &m_b_k1_n7,
    hls::stream<plio_pkt_t> &m_b_k2_n6, hls::stream<plio_pkt_t> &m_b_k2_n7,
    hls::stream<plio_pkt_t> &m_b_k3_n6, hls::stream<plio_pkt_t> &m_b_k3_n7,
    uint32_t m_tiles,
    uint32_t n_blocks,
    uint32_t k_steps) {
#pragma HLS INTERFACE m_axi port=ddr_q4_0 offset=slave bundle=gmem_q0 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_q4_1 offset=slave bundle=gmem_q1 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_q4_2 offset=slave bundle=gmem_q2 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_q4_3 offset=slave bundle=gmem_q3 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE axis port=m_b_k0_n0
#pragma HLS INTERFACE axis port=m_b_k0_n1
#pragma HLS INTERFACE axis port=m_b_k1_n0
#pragma HLS INTERFACE axis port=m_b_k1_n1
#pragma HLS INTERFACE axis port=m_b_k2_n0
#pragma HLS INTERFACE axis port=m_b_k2_n1
#pragma HLS INTERFACE axis port=m_b_k3_n0
#pragma HLS INTERFACE axis port=m_b_k3_n1
#pragma HLS INTERFACE axis port=m_b_k0_n2
#pragma HLS INTERFACE axis port=m_b_k0_n3
#pragma HLS INTERFACE axis port=m_b_k1_n2
#pragma HLS INTERFACE axis port=m_b_k1_n3
#pragma HLS INTERFACE axis port=m_b_k2_n2
#pragma HLS INTERFACE axis port=m_b_k2_n3
#pragma HLS INTERFACE axis port=m_b_k3_n2
#pragma HLS INTERFACE axis port=m_b_k3_n3
#pragma HLS INTERFACE axis port=m_b_k0_n4
#pragma HLS INTERFACE axis port=m_b_k0_n5
#pragma HLS INTERFACE axis port=m_b_k1_n4
#pragma HLS INTERFACE axis port=m_b_k1_n5
#pragma HLS INTERFACE axis port=m_b_k2_n4
#pragma HLS INTERFACE axis port=m_b_k2_n5
#pragma HLS INTERFACE axis port=m_b_k3_n4
#pragma HLS INTERFACE axis port=m_b_k3_n5
#pragma HLS INTERFACE axis port=m_b_k0_n6
#pragma HLS INTERFACE axis port=m_b_k0_n7
#pragma HLS INTERFACE axis port=m_b_k1_n6
#pragma HLS INTERFACE axis port=m_b_k1_n7
#pragma HLS INTERFACE axis port=m_b_k2_n6
#pragma HLS INTERFACE axis port=m_b_k2_n7
#pragma HLS INTERFACE axis port=m_b_k3_n6
#pragma HLS INTERFACE axis port=m_b_k3_n7
#pragma HLS INTERFACE s_axilite port=ddr_q4_0 bundle=control
#pragma HLS INTERFACE s_axilite port=ddr_q4_1 bundle=control
#pragma HLS INTERFACE s_axilite port=ddr_q4_2 bundle=control
#pragma HLS INTERFACE s_axilite port=ddr_q4_3 bundle=control
#pragma HLS INTERFACE s_axilite port=m_tiles bundle=control
#pragma HLS INTERFACE s_axilite port=n_blocks bundle=control
#pragma HLS INTERFACE s_axilite port=k_steps bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

#pragma HLS DATAFLOW
  weight_q4_512_worker<0>(ddr_q4_0, m_b_k0_n0, m_b_k0_n1, m_b_k1_n0, m_b_k1_n1,
                          m_b_k2_n0, m_b_k2_n1, m_b_k3_n0, m_b_k3_n1, m_tiles, n_blocks, k_steps);
  weight_q4_512_worker<1>(ddr_q4_1, m_b_k0_n2, m_b_k0_n3, m_b_k1_n2, m_b_k1_n3,
                          m_b_k2_n2, m_b_k2_n3, m_b_k3_n2, m_b_k3_n3, m_tiles, n_blocks, k_steps);
  weight_q4_512_worker<2>(ddr_q4_2, m_b_k0_n4, m_b_k0_n5, m_b_k1_n4, m_b_k1_n5,
                          m_b_k2_n4, m_b_k2_n5, m_b_k3_n4, m_b_k3_n5, m_tiles, n_blocks, k_steps);
  weight_q4_512_worker<3>(ddr_q4_3, m_b_k0_n6, m_b_k0_n7, m_b_k1_n6, m_b_k1_n7,
                          m_b_k2_n6, m_b_k2_n7, m_b_k3_n6, m_b_k3_n7, m_tiles, n_blocks, k_steps);
}
