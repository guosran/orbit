#include "aie_lane_kernel.h"
#include <aie_api/aie.hpp>

// Free-running II=1 128-bit/PL-cycle AIE-ML vector stream passthrough.
// Each PLIO lane runs at 128-bit @ 300 MHz on the PL side and 32-bit @ 1.2 GHz
// on the AIE-ML side (exact 4x width/frequency match).
void aie_plio_lane_pass(input_stream<int32> *__restrict in,
                        output_stream<int32> *__restrict out) {
  while (true)
    chess_prepare_for_pipelining
    chess_loop_range(16, ) {
      aie::vector<int32, 4> v = readincr_v<4>(in);
      writeincr(out, v);
    }
}
