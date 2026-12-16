#ifndef ORBIT_TASKFLOW_VEK280_CODEGEN_H
#define ORBIT_TASKFLOW_VEK280_CODEGEN_H

#include "Taskflow/ProgramHeterogeneousSearch.h"
#include <string>

namespace orbit::taskflow {

// Automatically emits a complete, build-ready AMD Versal AI Edge VEK280
// project directory from an ORBIT N-domain search result:
//   - generated_aie_graph.h      (2D KxN cascade GEMM + vector AIE-ML graph +
//                                 non-overlapping 38x8 core floorplan)
//   - generated_system.cfg       (Vitis 2024.2 PLIO & LPDDR4 connectivity)
//   - generated_host_schedule.h  (C++17 ARM host schedule & 1-Graph/Token meta)
//   - Makefile                   (Vitis 2024.2.2 + aarch64-g++ build targets)
bool emitVEK280Project(const StaticConfig &target,
                       const HeterogeneousDomainSearchProblem &problem,
                       const HeterogeneousDomainSearchResult &result,
                       const std::string &outputDir, std::string &error);

} // namespace orbit::taskflow

#endif
