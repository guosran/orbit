# Semantic dialect and verifier are independent of every backend.
add_mlir_dialect_library(MLIRTaskflow
  Taskflow.cpp TaskflowOps.cpp ../Taskflow/OutputCoordinateProof.cpp
  PARTIAL_SOURCES_INTENDED
  DEPENDS MLIRTaskflowIncGen MLIRTaskflowTransformsIncGen
  LINK_LIBS PUBLIC MLIRIR MLIRSupport MLIRInferTypeOpInterface
                   MLIRArithDialect MLIRAffineDialect MLIRMemRefDialect MLIRSCFDialect
                   MLIRSideEffectInterfaces)

add_subdirectory(Transforms)
