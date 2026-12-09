#ifndef ORBIT_TASKFLOW_PROGRAM_REPLICA_PLACEMENT_H
#define ORBIT_TASKFLOW_PROGRAM_REPLICA_PLACEMENT_H
#include "Taskflow/ProgramMapping.h"
namespace orbit::taskflow {
// Source scopes are actual unions of compute/local-memory owners. Sibling
// unions must be disjoint by ancestry and physical coordinate identity; an LCA
// alone neither proves nor disproves independence of those resource sets.
bool checkProgramReplicaHierarchy(const GenericAnalysis &, const StaticConfig &,
                                  llvm::ArrayRef<MappingTaskPlacement>,
                                  std::string &error);
} // namespace orbit::taskflow
#endif
