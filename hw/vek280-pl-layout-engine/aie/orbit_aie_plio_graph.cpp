#include "orbit_aie_plio_graph.h"

OrbitPlioVerifyGraph orbit_plio_graph;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(void) {
  orbit_plio_graph.init();
  orbit_plio_graph.run(1);
  orbit_plio_graph.end();
  return 0;
}
#endif
