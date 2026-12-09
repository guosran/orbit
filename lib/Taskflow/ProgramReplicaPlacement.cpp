#include "Taskflow/ProgramReplicaPlacement.h"
#include "Taskflow/ProgramTargetBinding.h"
#include "Taskflow/TaskflowReplica.h"
#include <map>
#include <set>
using namespace orbit::taskflow;
namespace {
using Path = std::vector<std::pair<std::string, int64_t>>;
struct Scope {
  std::set<std::string> owners;
  std::string stageOwner;
};
struct Family {
  int64_t count = 0;
  std::map<int64_t, Path> children;
};
bool reject(std::string &error, llvm::StringRef message) {
  error = ("replica physical hierarchy: " + message).str();
  return false;
}
// Coordinate identity includes real ancestor coordinates. Equal row numbers
// under different physical columns are distinct; aliases with different domain
// names but the same physical coordinate remain overlapping resources.
bool coordinateAlias(const StaticConfig &target, const std::string &a,
                     const std::string &b) {
  const auto *ad = programDomain(target, a), *bd = programDomain(target, b);
  if (!ad || !bd || ad->kind != bd->kind)
    return false;
  auto signature = [&](std::string name) {
    std::pair<std::string, std::map<std::string, int64_t>> result;
    std::set<std::string> visited;
    while (!name.empty() && visited.insert(name).second) {
      const auto *domain = programDomain(target, name);
      if (!domain)
        break;
      result.first = name;
      for (const auto &coordinate : domain->coordinates)
        result.second.insert(coordinate);
      name = domain->parent;
    }
    return result;
  };
  const auto ac = signature(a), bc = signature(b);
  return !ac.second.empty() && ac == bc;
}
bool overlapsOwner(const StaticConfig &target, const std::string &a,
                   const std::string &b) {
  if (programDomainContains(target, a, b) ||
      programDomainContains(target, b, a))
    return true;
  auto aliasesAncestor = [&](const std::string &owner, std::string descendant) {
    std::set<std::string> visited;
    while (!descendant.empty() && visited.insert(descendant).second) {
      if (coordinateAlias(target, owner, descendant))
        return true;
      const auto *domain = programDomain(target, descendant);
      if (!domain)
        break;
      descendant = domain->parent;
    }
    return false;
  };
  return aliasesAncestor(a, b) || aliasesAncestor(b, a);
}
} // namespace
bool orbit::taskflow::checkProgramReplicaHierarchy(
    const GenericAnalysis &source, const StaticConfig &target,
    llvm::ArrayRef<MappingTaskPlacement> choices, std::string &error) {
  std::map<size_t, const MappingTaskPlacement *> placements;
  for (const auto &choice : choices)
    if (choice.task >= source.tasks.size() ||
        !placements.emplace(choice.task, &choice).second)
      return reject(error, "repeated or invalid source placement");
  std::map<Path, Scope> scopes;
  std::map<std::pair<Path, std::string>, Family> families;
  for (size_t task = 0; task < source.tasks.size(); ++task) {
    std::vector<TaskflowReplicaLevel> levels;
    if (mlir::failed(readTaskflowReplicaHierarchy(source.tasks[task].operation,
                                                  levels, error)))
      return false;
    if (levels.empty())
      continue;
    auto found = placements.find(task);
    if (found == placements.end())
      return reject(error, "replica source stage has no concrete placement");
    const auto &choice = *found->second;
    if (choice.resourceCount != 1 ||
        (!choice.resourceShape.empty() &&
         choice.resourceShape != std::vector<int64_t>{1, 1}))
      return reject(
          error,
          "hierarchy stage must bind one actual expanded compute resource");
    std::string owner, memoryOwner;
    if (!programResourceOwner(target, choice.resource, owner, error) ||
        !programMemoryOwner(target, choice.memory, memoryOwner, error))
      return false;
    if (owner.empty() || owner != memoryOwner)
      return reject(
          error, "stage compute and local memory must have one actual owner");
    Path path;
    for (const auto &level : levels) {
      auto &family = families[{path, level.owner}];
      if (family.count && family.count != level.count)
        return reject(error, "source sibling scope counts disagree");
      family.count = level.count;
      path.emplace_back(level.owner, level.instance);
      family.children.emplace(level.instance, path);
      scopes[path].owners.insert(owner);
    }
    // Multiple sequential stages at the same source path share one concrete
    // resource. Splitting them across owners changes the source obligation.
    auto &stageOwner = scopes[path].stageOwner;
    if (!stageOwner.empty() && stageOwner != owner)
      return reject(error,
                    "one source instance has stages on different owners");
    stageOwner = owner;
  }
  // Each scope is the union of the actual resource owners of its stages
  // and descendants. Do not replace that set with its LCA: two disjoint
  // subsets can legitimately share a chip/column ancestor.
  for (const auto &[key, family] : families) {
    if (family.count < 2 || family.children.size() != uint64_t(family.count))
      return reject(error,
                    "source hierarchy does not cover every sibling instance");
    for (auto first = family.children.begin(); first != family.children.end();
         ++first) {
      auto second = first;
      for (++second; second != family.children.end(); ++second) {
        const auto &a = scopes.at(first->second).owners;
        const auto &b = scopes.at(second->second).owners;
        for (const auto &ownerA : a)
          for (const auto &ownerB : b)
            if (overlapsOwner(target, ownerA, ownerB))
              return reject(error, "sibling source scopes overlap actual "
                                   "compute/local-memory owners");
      }
    }
  }
  return true;
}
