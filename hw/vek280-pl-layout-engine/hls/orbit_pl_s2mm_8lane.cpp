// ORBIT VEK280 PL 8-Lane Non-Blocking S2MM Verifier & Bandwidth Sink Kernel
// Drains 8 parallel 128-bit AIE-ML ShimPL PLIO streams concurrently without
// deadlock regardless of lane interleaving or active-lane subset.
//
// Modes:
//   write_back == 1: writes every 128-bit beat to ddr_out[lane * lane_stride + cnt[lane]]
//                    for bit-exact verification against ORBIT C++ PhysicalLayout/LinearLayout.
//   write_back == 0: pure-sink streaming benchmark (zero DDR write traffic during run);
//                    computes per-lane beat counts, 64-bit hardware checksum, and exact
//                    300 MHz PL clock cycles from first beat to last beat!

#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int DATA_W = 128;
using beat_t = ap_uint<DATA_W>;
using plio_pkt_t = ap_axiu<DATA_W, 0, 0, 0>;

extern "C" void orbit_pl_s2mm_8lane(
    hls::stream<plio_pkt_t> &s_axis_plio_0,
    hls::stream<plio_pkt_t> &s_axis_plio_1,
    hls::stream<plio_pkt_t> &s_axis_plio_2,
    hls::stream<plio_pkt_t> &s_axis_plio_3,
    hls::stream<plio_pkt_t> &s_axis_plio_4,
    hls::stream<plio_pkt_t> &s_axis_plio_5,
    hls::stream<plio_pkt_t> &s_axis_plio_6,
    hls::stream<plio_pkt_t> &s_axis_plio_7,
    beat_t *ddr_out,
    uint64_t *summary_out,
    uint32_t total_beats,
    uint32_t lane_stride_beats,
    uint32_t write_back) {
#pragma HLS INTERFACE axis port=s_axis_plio_0
#pragma HLS INTERFACE axis port=s_axis_plio_1
#pragma HLS INTERFACE axis port=s_axis_plio_2
#pragma HLS INTERFACE axis port=s_axis_plio_3
#pragma HLS INTERFACE axis port=s_axis_plio_4
#pragma HLS INTERFACE axis port=s_axis_plio_5
#pragma HLS INTERFACE axis port=s_axis_plio_6
#pragma HLS INTERFACE axis port=s_axis_plio_7
#pragma HLS INTERFACE m_axi port=ddr_out offset=slave bundle=gmem1 max_write_burst_length=64 num_write_outstanding=16 latency=64
#pragma HLS INTERFACE m_axi port=summary_out offset=slave bundle=gmem2 max_write_burst_length=16 num_write_outstanding=4
#pragma HLS INTERFACE s_axilite port=ddr_out bundle=control
#pragma HLS INTERFACE s_axilite port=summary_out bundle=control
#pragma HLS INTERFACE s_axilite port=total_beats bundle=control
#pragma HLS INTERFACE s_axilite port=lane_stride_beats bundle=control
#pragma HLS INTERFACE s_axilite port=write_back bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  uint64_t lane_cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint64_t lane_chk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma HLS ARRAY_PARTITION variable=lane_cnt complete dim=1
#pragma HLS ARRAY_PARTITION variable=lane_chk complete dim=1

  uint32_t recvd = 0;
  uint64_t active_cycles = 0;
  bool started = false;

  if (write_back) {
    // Bit-exact verification path: store every beat per lane into LPDDR.
    while (recvd < total_beats) {
#pragma HLS PIPELINE II=1
      plio_pkt_t pkt;
      int hit = -1;
      if (s_axis_plio_0.read_nb(pkt)) hit = 0;
      else if (s_axis_plio_1.read_nb(pkt)) hit = 1;
      else if (s_axis_plio_2.read_nb(pkt)) hit = 2;
      else if (s_axis_plio_3.read_nb(pkt)) hit = 3;
      else if (s_axis_plio_4.read_nb(pkt)) hit = 4;
      else if (s_axis_plio_5.read_nb(pkt)) hit = 5;
      else if (s_axis_plio_6.read_nb(pkt)) hit = 6;
      else if (s_axis_plio_7.read_nb(pkt)) hit = 7;

      if (started)
        active_cycles++;
      if (hit >= 0) {
        if (!started) {
          started = true;
          active_cycles = 1;
        }
        uint64_t idx = uint64_t(hit) * uint64_t(lane_stride_beats) + lane_cnt[hit];
        ddr_out[idx] = pkt.data;
        uint64_t lo = pkt.data.range(63, 0);
        uint64_t hi = pkt.data.range(127, 64);
        uint64_t mix = (lo ^ (hi << 13) ^ (hi >> 7)) + lane_cnt[hit];
        lane_chk[hit] ^= mix;
        lane_cnt[hit]++;
        recvd++;
      }
    }
  } else {
    // Pure-sink high-speed path: zero DDR write contention, 100% II=1 drain.
    while (recvd < total_beats) {
#pragma HLS PIPELINE II=1
      plio_pkt_t pkt;
      int hit = -1;
      if (s_axis_plio_0.read_nb(pkt)) hit = 0;
      else if (s_axis_plio_1.read_nb(pkt)) hit = 1;
      else if (s_axis_plio_2.read_nb(pkt)) hit = 2;
      else if (s_axis_plio_3.read_nb(pkt)) hit = 3;
      else if (s_axis_plio_4.read_nb(pkt)) hit = 4;
      else if (s_axis_plio_5.read_nb(pkt)) hit = 5;
      else if (s_axis_plio_6.read_nb(pkt)) hit = 6;
      else if (s_axis_plio_7.read_nb(pkt)) hit = 7;

      if (started)
        active_cycles++;
      if (hit >= 0) {
        if (!started) {
          started = true;
          active_cycles = 1;
        }
        uint64_t lo = pkt.data.range(63, 0);
        uint64_t hi = pkt.data.range(127, 64);
        uint64_t mix = (lo ^ (hi << 13) ^ (hi >> 7)) + lane_cnt[hit];
        lane_chk[hit] ^= mix;
        lane_cnt[hit]++;
        recvd++;
      }
    }
  }

  // Write hardware telemetry summary (20 x uint64_t):
  //   [0..7]  : per-lane beat count
  //   [8..15] : per-lane 64-bit mixing checksum
  //   [16]    : total beats received
  //   [17]    : active PL clock cycles (first beat -> last beat @ 300 MHz)
  for (int i = 0; i < 8; ++i) {
#pragma HLS PIPELINE II=1
    summary_out[i] = lane_cnt[i];
  }
  for (int i = 0; i < 8; ++i) {
#pragma HLS PIPELINE II=1
    summary_out[8 + i] = lane_chk[i];
  }
  summary_out[16] = uint64_t(recvd);
  summary_out[17] = active_cycles;
}
