// ORBIT VEK280 Phase 5: Persistent Command-Queue 4x512-bit Q4_G32 Weight Engine
//
// Reads a descriptor table of num_cmds GEMMs from DDR under ONE single xrtRunStart,
// streaming weights seamlessly back-to-back across all 4x 512-bit LPDDR4 ports
// (zero CPU stop/start bubbles between QKV, O, GateUp, Down!).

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

// 64-byte aligned (8 x uint64_t = 512 bits) so gmem_cmd reads 1 descriptor/cycle at II=1!
struct WgtCmdDesc {
  uint64_t beat512_offset[4]; // per-port starting offset in ddr_q4_0..3
  uint32_t m_tiles;
  uint32_t n_blocks;
  uint32_t k_steps;
  uint32_t reserved0;
  uint64_t reserved1;
  uint64_t reserved2;
};

static ap_uint<16> dequant_int4_bf16(ap_int<4> q, ap_uint<16> scale) {
#pragma HLS INLINE
  ap_uint<1> s_sign = scale[15];
  ap_uint<8> s_exp  = scale.range(14, 7);
  ap_uint<7> s_mant = scale.range(6, 0);
  if (q == 0 || s_exp == 0 || s_exp == 255) return ap_uint<16>(0);
  ap_uint<1> q_neg = q[3];
  ap_uint<4> q_abs = q_neg ? ap_uint<4>(-q) : ap_uint<4>(q);
  ap_uint<1> out_sign = s_sign ^ q_neg;
  ap_uint<8> m = (ap_uint<1>(1), s_mant);
  ap_uint<12> prod = ap_uint<12>(m) * ap_uint<12>(q_abs);
#pragma HLS BIND_OP variable=prod op=mul impl=fabric
  ap_uint<2> shift = 0;
  if (prod[10]) shift = 3;
  else if (prod[9]) shift = 2;
  else if (prod[8]) shift = 1;
  ap_uint<9> trunc = prod >> shift;
  ap_uint<1> round_up = 0;
  if (shift == 1) round_up = prod[0] & trunc[0];
  else if (shift == 2) {
    ap_uint<2> rem = prod.range(1, 0);
    round_up = (rem > 2) || (rem == 2 && trunc[0]);
  } else if (shift == 3) {
    ap_uint<3> rem = prod.range(2, 0);
    round_up = (rem > 4) || (rem == 4 && trunc[0]);
  }
  ap_uint<9> rounded = trunc + ap_uint<9>(round_up);
  ap_uint<3> exp_add = shift;
  if (rounded[8]) { rounded = rounded >> 1; exp_add = exp_add + 1; }
  ap_uint<9> out_exp = ap_uint<9>(s_exp) + ap_uint<9>(exp_add);
  if (out_exp >= 255) return (out_sign, ap_uint<8>(254), ap_uint<7>(0x7F));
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

static void wgt_cmd_broadcaster(
    const WgtCmdDesc cmd_buf[256],
    hls::stream<WgtCmdDesc> &c0,
    hls::stream<WgtCmdDesc> &c1,
    hls::stream<WgtCmdDesc> &c2,
    hls::stream<WgtCmdDesc> &c3,
    uint32_t num_cmds) {
#pragma HLS INLINE off
  for (uint32_t cid = 0; cid < num_cmds; ++cid) {
#pragma HLS PIPELINE II=1
    WgtCmdDesc cmd = cmd_buf[cid];
    c0.write(cmd);
    c1.write(cmd);
    c2.write(cmd);
    c3.write(cmd);
  }
}

template <int PORT_ID>
static void ddr_q4_batch_reader(
    const beat512_t *ddr_q4,
    hls::stream<WgtCmdDesc> &cmd_fifo,
    hls::stream<beat512_t> &q4_fifo,
    uint32_t num_cmds) {
#pragma HLS INLINE off
  for (uint32_t cid = 0; cid < num_cmds; ++cid) {
#pragma HLS LOOP_FLATTEN off
    WgtCmdDesc cmd = cmd_fifo.read();
    const beat512_t *base_ptr = ddr_q4 + cmd.beat512_offset[PORT_ID];
    const uint64_t beats_per_m =
        uint64_t(cmd.n_blocks) * uint64_t(cmd.k_steps) * TILE_Q4_BEATS;
    for (uint32_t m_blk = 0; m_blk < cmd.m_tiles; ++m_blk) {
#pragma HLS LOOP_FLATTEN off
      for (uint64_t i = 0; i < beats_per_m; ++i) {
#pragma HLS PIPELINE II=1
        q4_fifo.write(base_ptr[i]);
      }
    }
  }
}

template <int PORT_ID>
static void q4_dequant_batch_emitter(
    hls::stream<beat512_t> &q4_fifo,
    hls::stream<plio_pkt_t> &m_k0_e, hls::stream<plio_pkt_t> &m_k0_o,
    hls::stream<plio_pkt_t> &m_k1_e, hls::stream<plio_pkt_t> &m_k1_o,
    hls::stream<plio_pkt_t> &m_k2_e, hls::stream<plio_pkt_t> &m_k2_o,
    hls::stream<plio_pkt_t> &m_k3_e, hls::stream<plio_pkt_t> &m_k3_o,
    uint32_t total_tiles_all_cmds) {
#pragma HLS INLINE off
  beat128_t q_even[4][2][64], q_odd[4][2][64];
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

  for (uint32_t step = 0; step <= total_tiles_all_cmds; ++step) {
    const int wr_pp = step & 1;
    const int rd_pp = 1 - wr_pp;
    const bool do_load = (step < total_tiles_all_cmds);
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
            if ((t & 1) == 0) q_even[s][wr_pp][r] = w;
            else q_odd[s][wr_pp][r] = w;
          } else {
            uint32_t r0 = (t - 128) << 2;
            s_pair[s][wr_pp][r0 + 0] = w.range(31, 0);
            s_pair[s][wr_pp][r0 + 1] = w.range(63, 32);
            s_pair[s][wr_pp][r0 + 2] = w.range(95, 64);
            s_pair[s][wr_pp][r0 + 3] = w.range(127, 96);
          }
        }
      }
      if (do_emit) {
        uint32_t ki = (t >> 5) & 7;
        uint32_t ni = (t >> 3) & 3;
        uint32_t r  = (ki << 3) | (t & 7);
        ap_uint<1> is_last = (t == 255) ? 1 : 0;
        plio_pkt_t pe[4], po[4];
#pragma HLS ARRAY_PARTITION variable=pe complete
#pragma HLS ARRAY_PARTITION variable=po complete
        for (int s = 0; s < 4; ++s) {
#pragma HLS UNROLL
          ap_uint<32> sp = s_pair[s][rd_pp][r];
          pe[s].data = dequant_8_bf16(q_even[s][rd_pp][r].range(ni * 32 + 31, ni * 32), sp.range(15, 0));
          po[s].data = dequant_8_bf16(q_odd[s][rd_pp][r].range(ni * 32 + 31, ni * 32), sp.range(31, 16));
          pe[s].keep = -1; pe[s].strb = -1; pe[s].last = is_last;
          po[s].keep = -1; po[s].strb = -1; po[s].last = is_last;
        }
        m_k0_e.write(pe[0]); m_k0_o.write(po[0]);
        m_k1_e.write(pe[1]); m_k1_o.write(po[1]);
        m_k2_e.write(pe[2]); m_k2_o.write(po[2]);
        m_k3_e.write(pe[3]); m_k3_o.write(po[3]);
      }
    }
  }
}

static void wgt_dataflow_body(
    const beat512_t *ddr_q4_0, const beat512_t *ddr_q4_1,
    const beat512_t *ddr_q4_2, const beat512_t *ddr_q4_3,
    const WgtCmdDesc cmd_buf[256],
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
    uint32_t safe_cmds,
    uint32_t total_tiles_all_cmds) {
#pragma HLS DATAFLOW

  hls::stream<WgtCmdDesc> cmd_fifo_0("cmd_fifo_0");
  hls::stream<WgtCmdDesc> cmd_fifo_1("cmd_fifo_1");
  hls::stream<WgtCmdDesc> cmd_fifo_2("cmd_fifo_2");
  hls::stream<WgtCmdDesc> cmd_fifo_3("cmd_fifo_3");
#pragma HLS STREAM variable=cmd_fifo_0 depth=32
#pragma HLS STREAM variable=cmd_fifo_1 depth=32
#pragma HLS STREAM variable=cmd_fifo_2 depth=32
#pragma HLS STREAM variable=cmd_fifo_3 depth=32

  hls::stream<beat512_t> q4_fifo_0("q4_fifo_0");
  hls::stream<beat512_t> q4_fifo_1("q4_fifo_1");
  hls::stream<beat512_t> q4_fifo_2("q4_fifo_2");
  hls::stream<beat512_t> q4_fifo_3("q4_fifo_3");
#pragma HLS STREAM variable=q4_fifo_0 depth=512
#pragma HLS STREAM variable=q4_fifo_1 depth=512
#pragma HLS STREAM variable=q4_fifo_2 depth=512
#pragma HLS STREAM variable=q4_fifo_3 depth=512

  wgt_cmd_broadcaster(cmd_buf, cmd_fifo_0, cmd_fifo_1, cmd_fifo_2, cmd_fifo_3, safe_cmds);

  ddr_q4_batch_reader<0>(ddr_q4_0, cmd_fifo_0, q4_fifo_0, safe_cmds);
  ddr_q4_batch_reader<1>(ddr_q4_1, cmd_fifo_1, q4_fifo_1, safe_cmds);
  ddr_q4_batch_reader<2>(ddr_q4_2, cmd_fifo_2, q4_fifo_2, safe_cmds);
  ddr_q4_batch_reader<3>(ddr_q4_3, cmd_fifo_3, q4_fifo_3, safe_cmds);

  q4_dequant_batch_emitter<0>(q4_fifo_0, m_b_k0_n0, m_b_k0_n1, m_b_k1_n0, m_b_k1_n1,
                              m_b_k2_n0, m_b_k2_n1, m_b_k3_n0, m_b_k3_n1, total_tiles_all_cmds);
  q4_dequant_batch_emitter<1>(q4_fifo_1, m_b_k0_n2, m_b_k0_n3, m_b_k1_n2, m_b_k1_n3,
                              m_b_k2_n2, m_b_k2_n3, m_b_k3_n2, m_b_k3_n3, total_tiles_all_cmds);
  q4_dequant_batch_emitter<2>(q4_fifo_2, m_b_k0_n4, m_b_k0_n5, m_b_k1_n4, m_b_k1_n5,
                              m_b_k2_n4, m_b_k2_n5, m_b_k3_n4, m_b_k3_n5, total_tiles_all_cmds);
  q4_dequant_batch_emitter<3>(q4_fifo_3, m_b_k0_n6, m_b_k0_n7, m_b_k1_n6, m_b_k1_n7,
                              m_b_k2_n6, m_b_k2_n7, m_b_k3_n6, m_b_k3_n7, total_tiles_all_cmds);
}

extern "C" void orbit_pl_wgt_q4_512_batch(
    const beat512_t *ddr_q4_0, const beat512_t *ddr_q4_1,
    const beat512_t *ddr_q4_2, const beat512_t *ddr_q4_3,
    const WgtCmdDesc *cmd_queue,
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
    uint32_t num_cmds,
    uint32_t total_tiles_all_cmds) {
#pragma HLS INTERFACE m_axi port=ddr_q4_0 offset=slave bundle=gmem_q4_0 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_q4_1 offset=slave bundle=gmem_q4_1 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_q4_2 offset=slave bundle=gmem_q4_2 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=ddr_q4_3 offset=slave bundle=gmem_q4_3 max_read_burst_length=256 num_read_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=cmd_queue offset=slave bundle=gmem_q4_0 max_read_burst_length=256 num_read_outstanding=16 latency=64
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
#pragma HLS INTERFACE s_axilite port=cmd_queue bundle=control
#pragma HLS INTERFACE s_axilite port=num_cmds bundle=control
#pragma HLS INTERFACE s_axilite port=total_tiles_all_cmds bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  // Preload up to 256 descriptors into on-chip BRAM ONCE before starting 4-port dataflow
  // (shares gmem_q4_0 -> ZERO extra NoC NMUs, ZERO contention during weight streaming!)
  // Recompute safe_total_tiles from the actually loaded descriptors so reader and emitter
  // can never disagree and deadlock if num_cmds > 256 or host passes a mismatched count.
  WgtCmdDesc cmd_buf[256];
  const uint32_t safe_cmds = (num_cmds <= 256u) ? num_cmds : 256u;
  uint64_t safe_total_tiles = 0;
  for (uint32_t cid = 0; cid < safe_cmds; ++cid) {
#pragma HLS PIPELINE II=1
    WgtCmdDesc d = cmd_queue[cid];
    cmd_buf[cid] = d;
    safe_total_tiles +=
        uint64_t(d.m_tiles) * uint64_t(d.n_blocks) * uint64_t(d.k_steps);
  }
  (void)total_tiles_all_cmds;

  wgt_dataflow_body(
      ddr_q4_0, ddr_q4_1, ddr_q4_2, ddr_q4_3, cmd_buf,
      m_b_k0_n0, m_b_k0_n1, m_b_k1_n0, m_b_k1_n1,
      m_b_k2_n0, m_b_k2_n1, m_b_k3_n0, m_b_k3_n1,
      m_b_k0_n2, m_b_k0_n3, m_b_k1_n2, m_b_k1_n3,
      m_b_k2_n2, m_b_k2_n3, m_b_k3_n2, m_b_k3_n3,
      m_b_k0_n4, m_b_k0_n5, m_b_k1_n4, m_b_k1_n5,
      m_b_k2_n4, m_b_k2_n5, m_b_k3_n4, m_b_k3_n5,
      m_b_k0_n6, m_b_k0_n7, m_b_k1_n6, m_b_k1_n7,
      m_b_k2_n6, m_b_k2_n7, m_b_k3_n6, m_b_k3_n7,
      safe_cmds, uint32_t(safe_total_tiles));
}
