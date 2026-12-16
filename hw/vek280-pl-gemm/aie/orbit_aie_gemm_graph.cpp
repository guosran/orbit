#include "orbit_aie_gemm_graph.h"

OrbitAieGemmGraph orbit_gemm_graph;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(void) {
  orbit_gemm_graph.init();
  for (int i = 0; i < OrbitAieGemmGraph::kNumCores; ++i)
    orbit_gemm_graph.update(orbit_gemm_graph.rtp_k_steps[i], 1);
  orbit_gemm_graph.run(1);
  orbit_gemm_graph.end();
  return 0;
}
#endif
