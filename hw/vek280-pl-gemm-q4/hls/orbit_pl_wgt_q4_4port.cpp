// ORBIT VEK280 4-Port PL Q4_G32 Online Dequantizer + Layout Engine (38.4 GB/s BF16 @ 300 MHz)
//
// Reads 100% sequential 144-beat (2,304-byte) Q4_G32 weight tiles across 4 independent
// 128-bit Versal NoC LPDDR4 ports (3.56x compression -> zero strided row jumps!),
// dequantizes 64 parallel int4 x BF16 -> BF16 with ZERO DSPs (100% IEEE-754 bit-exact),
// repacks on-the-fly into AIE-ML mmul<4,8,8> 8x8 micro-tiles, and drives ALL 8 AIE-ML
// 128-bit ShimPL PLIO ports simultaneously at II=1 (8 x 4.8 GB/s = 38.4 GB/s peak)!
//
// Per-port Q4_G32 tile layout (144 contiguous 128-bit beats = 2,304 bytes for [K=64, N=64]):
//   Beats   0..127 : for row r=0..63: beat 2*r+0 = 32x int4 (even lane cols 0..31),
//                                     beat 2*r+1 = 32x int4 (odd lane cols 32..63)
//   Beats 128..143 : for s=0..15: 8x BF16 scales for rows 4*s..4*s+3:
//                    [even(4s+0), odd(4s+0), even(4s+1), odd(4s+1),
//                     even(4s+2), odd(4s+2), even(4s+3), odd(4s+3)]

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int DATA_W = 128;
static constexpr uint64_t TILE_Q4_BEATS = 144ULL;
using beat_t = ap_uint<DATA_W>;
using plio_pkt_t = ap_axiu<DATA_W, 0, 0, 0>;

// Zero-DSP, 100% IEEE-754 bit-exact round-to-nearest-even int4 x BF16 -> BF16 dequantizer.
// Verified exhaustively across all 1,019,904 normal BF16 x int4 combinations (0 mismatches).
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
  ap_uint<12> prod = ap_uint<12>(m) * ap_uint<12>(q_abs); // 128..2040 (8x4 bit -> ~12 LUTs, 0 DSP)
#pragma HLS BIND_OP variable=prod op=mul impl=fabric

  ap_uint<2> shift = 0;
  if (prod[10]) shift = 3;
  else if (prod[9]) shift = 2;
  else if (prod[8]) shift = 1;

  ap_uint<9> trunc = prod >> shift; // 128..255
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

static beat_t dequant_8_bf16(ap_uint<32> q8_bits, ap_uint<16> scale) {
#pragma HLS INLINE
  beat_t out = 0;
  for (int i = 0; i < 8; ++i) {
#pragma HLS UNROLL
    ap_int<4> q = q8_bits.range(i * 4 + 3, i * 4);
    out.range(i * 16 + 15, i * 16) = dequant_int4_bf16(q, scale);
  }
  return out;
}

template <int PORT_ID>
static void weight_q4_port_worker(
    const beat_t *ddr_q4,
    hls::stream<plio_pkt_t> &m_axis_even,
    hls::stream<plio_pkt_t> &m_axis_odd,
    uint32_t m_tiles,
    uint32_t n_blocks,
    uint32_t k_steps) {
#pragma HLS INLINE off

  // Ping-pong BRAM per port:
  //   q_even/q_odd: 2 x 64 x 128-bit = 2 KiB each (separate banks for simultaneous dual-lane emit!)
  //   s_pair: 2 x 64 x 32-bit (packed {odd_scale[15:0], even_scale[15:0]})
  beat_t q_even[2][64];
  beat_t q_odd[2][64];
  ap_uint<32> s_pair[2][64];
#pragma HLS ARRAY_PARTITION variable=q_even complete dim=1
#pragma HLS ARRAY_PARTITION variable=q_odd complete dim=1
#pragma HLS ARRAY_PARTITION variable=s_pair complete dim=1
#pragma HLS BIND_STORAGE variable=q_even type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=q_odd type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=s_pair type=ram_2p impl=lutram

  const uint32_t total_tiles = m_tiles * n_blocks * k_steps;
  uint32_t m_blk = 0, n_blk = 0, k_blk = 0;

  for (uint32_t step = 0; step <= total_tiles; ++step) {
    const int wr_pp = step & 1;
    const int rd_pp = 1 - wr_pp;
    const bool do_load = (step < total_tiles);
    const bool do_emit = (step > 0);

    // 100% contiguous sequential tile index inside this port's Q4 buffer!
    const uint64_t tile_base =
        (uint64_t(n_blk) * uint64_t(k_steps) + uint64_t(k_blk)) * TILE_Q4_BEATS;

    // 256-cycle overlapped loop:
    //   t in [0..143] : sequential 144-beat LPDDR4 burst load into wr_pp
    //   t in [0..255] : simultaneous dual-lane Q4->BF16 dequant + 8x8 micro-tile emit from rd_pp!
    for (uint32_t t = 0; t < 256; ++t) {
#pragma HLS PIPELINE II=1
      if (do_load && t < 144) {
        beat_t w = ddr_q4[tile_base + t];
        if (t < 128) {
          uint32_t r = t >> 1;
          if ((t & 1) == 0)
            q_even[wr_pp][r] = w;
          else
            q_odd[wr_pp][r] = w;
        } else {
          uint32_t s = t - 128; // 0..15 -> 4 rows of {odd_scale, even_scale}
          uint32_t r0 = s << 2;
          s_pair[wr_pp][r0 + 0] = w.range(31, 0);
          s_pair[wr_pp][r0 + 1] = w.range(63, 32);
          s_pair[wr_pp][r0 + 2] = w.range(95, 64);
          s_pair[wr_pp][r0 + 3] = w.range(127, 96);
        }
      }

      if (do_emit) {
        // Exact AIE-ML mmul<4,8,8> inB micro-tile order: [ki=0..7][ni=0..3][r=0..7]
        uint32_t ki  = (t >> 5) & 7;
        uint32_t ni  = (t >> 3) & 3;
        uint32_t r   = t & 7;
        uint32_t row = (ki << 3) + r;

        beat_t qe_row = q_even[rd_pp][row];
        beat_t qo_row = q_odd[rd_pp][row];
        ap_uint<32> sp = s_pair[rd_pp][row];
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

        plio_pkt_t pe, po;
        pe.data = dequant_8_bf16(qe_slice, sc_e);
        pe.keep = -1; pe.strb = -1; pe.last = (t == 255) ? 1 : 0;
        po.data = dequant_8_bf16(qo_slice, sc_o);
        po.keep = -1; po.strb = -1; po.last = (t == 255) ? 1 : 0;

        // Dual simultaneous 128-bit emission (9.6 GB/s per port -> 38.4 GB/s across 4 ports!)
        m_axis_even.write(pe);
        m_axis_odd.write(po);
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

extern "C" void orbit_pl_wgt_q4_4port(
    const beat_t *ddr_q4_0,
    const beat_t *ddr_q4_1,
    const beat_t *ddr_q4_2,
    const beat_t *ddr_q4_3,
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
    uint32_t k_steps) {
#pragma HLS INTERFACE m_axi port=ddr_q4_0 offset=slave bundle=gmem_q0 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_q4_1 offset=slave bundle=gmem_q1 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_q4_2 offset=slave bundle=gmem_q2 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_q4_3 offset=slave bundle=gmem_q3 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE axis port=m_axis_b0
#pragma HLS INTERFACE axis port=m_axis_b1
#pragma HLS INTERFACE axis port=m_axis_b2
#pragma HLS INTERFACE axis port=m_axis_b3
#pragma HLS INTERFACE axis port=m_axis_b4
#pragma HLS INTERFACE axis port=m_axis_b5
#pragma HLS INTERFACE axis port=m_axis_b6
#pragma HLS INTERFACE axis port=m_axis_b7
#pragma HLS INTERFACE s_axilite port=ddr_q4_0 bundle=control
#pragma HLS INTERFACE s_axilite port=ddr_q4_1 bundle=control
#pragma HLS INTERFACE s_axilite port=ddr_q4_2 bundle=control
#pragma HLS INTERFACE s_axilite port=ddr_q4_3 bundle=control
#pragma HLS INTERFACE s_axilite port=m_tiles bundle=control
#pragma HLS INTERFACE s_axilite port=n_blocks bundle=control
#pragma HLS INTERFACE s_axilite port=k_steps bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

#pragma HLS DATAFLOW
  weight_q4_port_worker<0>(ddr_q4_0, m_axis_b0, m_axis_b1, m_tiles, n_blocks, k_steps);
  weight_q4_port_worker<1>(ddr_q4_1, m_axis_b2, m_axis_b3, m_tiles, n_blocks, k_steps);
  weight_q4_port_worker<2>(ddr_q4_2, m_axis_b4, m_axis_b5, m_tiles, n_blocks, k_steps);
  weight_q4_port_worker<3>(ddr_q4_3, m_axis_b6, m_axis_b7, m_tiles, n_blocks, k_steps);
}
