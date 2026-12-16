# Target-specific hardware codegen backends live outside core MLIRTaskflowStructured.
add_mlir_library(ORBITBackendVEK280
  VEK280/VEK280Codegen.cpp
  PARTIAL_SOURCES_INTENDED
  LINK_LIBS PUBLIC MLIRTaskflowStructured LLVMSupport)

add_mlir_library(ORBITBackendNPU1
  NPU1/NPU1Codegen.cpp
  PARTIAL_SOURCES_INTENDED
  LINK_LIBS PUBLIC MLIRTaskflowStructured MLIRParser MLIRIR MLIRFuncDialect MLIRArithDialect MLIRMemRefDialect LLVMSupport)
