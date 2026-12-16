#include "orbit_aie_gemm_q4_graph.h"

OrbitAieGemmQ4Graph orbit_gemm_q4_graph;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(void) {
  orbit_gemm_q4_graph.init();
  orbit_gemm_q4_graph.run(1);
  orbit_gemm_q4_graph.end();
  return 0;
}
#endif
