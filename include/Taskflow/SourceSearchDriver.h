//===- SourceSearchDriver.h - Common source-search integration -*- C++ -*-===//
#ifndef ORBIT_TASKFLOW_SOURCE_SEARCH_DRIVER_H
#define ORBIT_TASKFLOW_SOURCE_SEARCH_DRIVER_H
#include <string>
namespace orbit::taskflow {
struct SearchOptions;
// Dispatch the public source-action protocol when requested by target config.
// An unhandled request leaves the existing search protocols unchanged.
bool tryRunSourceSearch(const SearchOptions &, bool &handled,
                        std::string &error);
} // namespace orbit::taskflow
#endif
