#pragma once
#include "aie_lane_kernel.h"
#include <adf.h>

// 8-lane AIE-ML ShimPL PLIO Graph for ORBIT VEK280 PL Layout Engine.
// Pinned strictly to ShimPL columns {0, 1, 4, 5, 8, 9, 10, 11}, leaving all
// 12 VEK280 ShimNOC columns {2,3,6,7,14,15,22,23,30,31,34,35} completely free!
class OrbitPlioVerifyGraph : public adf::graph {
public:
  static constexpr int kNumLanes = 8;
  adf::input_plio plio_in[kNumLanes];
  adf::output_plio plio_out[kNumLanes];
  adf::kernel k_lane[kNumLanes];

  OrbitPlioVerifyGraph() {
    const char *kInNames[kNumLanes] = {
        "plio_b_col0", "plio_b_col1", "plio_b_col2", "plio_b_col3",
        "plio_b_col4", "plio_b_col5", "plio_b_col6", "plio_b_col7"};
    const char *kOutNames[kNumLanes] = {
        "plio_out_col0", "plio_out_col1", "plio_out_col2", "plio_out_col3",
        "plio_out_col4", "plio_out_col5", "plio_out_col6", "plio_out_col7"};

    for (int i = 0; i < kNumLanes; ++i) {
      plio_in[i] = adf::input_plio::create(
          kInNames[i], adf::plio_128_bits,
          "data/in_" + std::to_string(i) + ".txt", 300.0);
      plio_out[i] = adf::output_plio::create(
          kOutNames[i], adf::plio_128_bits,
          "data/out_" + std::to_string(i) + ".txt", 300.0);
      k_lane[i] = adf::kernel::create(aie_plio_lane_pass);

      adf::source(k_lane[i]) = "aie_lane_kernel.cc";
      adf::runtime<adf::ratio>(k_lane[i]) = 0.9;

      adf::connect<adf::stream>(plio_in[i].out[0], k_lane[i].in[0]);
      adf::connect<adf::stream>(k_lane[i].out[0], plio_out[i].in[0]);
    }
  }
};
