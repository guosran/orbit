#include "orbit_aie_gemm_q4_32core_graph.h"

OrbitAieGemmQ432CoreGraph orbit_gemm_q4_32core_graph;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(void) {
  orbit_gemm_q4_32core_graph.init();
  orbit_gemm_q4_32core_graph.run(1);
  orbit_gemm_q4_32core_graph.end();
  return 0;
}
#endif
