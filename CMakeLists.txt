cmake_minimum_required(VERSION 3.13.4)
project(AMOEBAMLIRProject VERSION 0.1.0)

# Avoid cmake generate unknown warnings
cmake_policy(SET CMP0116 NEW)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)

add_compile_options(-g)

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)

option(ORBIT_ENABLE_AIR "Build standalone direct Taskflow-to-AIR backend" OFF)
option(ORBIT_ENABLE_ORTOOLS "Enable optional native C++ CP-SAT optimization" OFF)
option(ORBIT_ENABLE_SCIP "Enable optional native C++ joint MILP optimization" OFF)
if(ORBIT_ENABLE_ORTOOLS)
  find_package(ortools CONFIG REQUIRED)
endif()
if(ORBIT_ENABLE_SCIP)
  find_package(SCIP CONFIG REQUIRED)
endif()
add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
