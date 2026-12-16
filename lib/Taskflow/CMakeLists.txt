add_mlir_library(MLIRTaskflowStructured StructuredProgram.cpp Search.cpp TaskTiling.cpp TaskPlacement.cpp TaskflowFission.cpp TaskflowTiling.cpp TaskflowReplica.cpp TaskflowFusion.cpp SourceActions.cpp TaskflowSourceNormalization.cpp SourceSearch.cpp SourceDataSearch.cpp SourceSearchDriver.cpp SourceMappingActions.cpp ProgramAllSearch.cpp ProgramAllHeterogeneousCost.cpp ProgramMatrixImplementation.cpp ProgramBeamSearch.cpp ProgramRegionSearch.cpp ProgramGraphSearch.cpp
  ProgramDataRetention.cpp ProgramDataLayoutSearch.cpp MemoryArchitecture.cpp ProgramTargetBinding.cpp ProgramOperatorSource.cpp ProgramOperatorMapping.cpp ProgramGraph.cpp ProgramResourceSchedule.cpp ProgramJointDomain.cpp ProgramJointSolver.cpp ProgramJointMILPSolver.cpp ProgramJointPlan.cpp AmoebaMapping.cpp HeterogeneousMapping.cpp HeterogeneousImplementation.cpp HeterogeneousSearch.cpp ProgramHeterogeneousSearch.cpp MechanismCost.cpp ProgramTiming.cpp ProgramInvocationCost.cpp ProgramRegionCompositeCost.cpp ProgramInvocationEvaluation.cpp ProgramMechanismCost.cpp GenericMechanismTiming.cpp GenericProgramTiming.cpp GenericNativeCompositeTiming.cpp
  ProgramStateSequence.cpp ProgramPhysicalMapping.cpp ProgramNativeProjection.cpp ProgramReplicaPlacement.cpp ProgramEventTransform.cpp TaskflowSpecialization.cpp TaskflowDeferredPlan.cpp TaskflowInvocation.cpp
  GenericAnalysis.cpp GenericReuse.cpp GenericConstraintSearch.cpp GenericMapping.cpp GenericCommunication.cpp ProgramDataOrganization.cpp ProgramPartition.cpp NativeTransforms.cpp PARTIAL_SOURCES_INTENDED
  LINK_LIBS PUBLIC MLIRTaskflow LLVMSupport MLIRAffineDialect MLIRArithDialect
  MLIRSCFDialect MLIRUBDialect MLIRSideEffectInterfaces MLIRMathDialect MLIRMemRefDialect MLIRFuncDialect MLIRParser MLIRPass MLIRTransforms MLIRIR MLIRSupport)
# Optional solver library remains independent of MLIR and available as a stub.
add_library(ORBITConstraintSearch STATIC ConstraintSearch.cpp NPUConstraintSchedule.cpp ProgramSearch.cpp AnalyticalCostModel.cpp)
target_include_directories(ORBITConstraintSearch PUBLIC ${PROJECT_SOURCE_DIR}/include)
if(ORBIT_ENABLE_ORTOOLS)
  target_link_libraries(ORBITConstraintSearch PUBLIC ortools::ortools)
  target_compile_definitions(ORBITConstraintSearch PRIVATE ORBIT_HAS_ORTOOLS=1)
endif()
if(ORBIT_ENABLE_SCIP)
  target_link_libraries(MLIRTaskflowStructured PUBLIC SCIP::libscip)
  target_link_libraries(obj.MLIRTaskflowStructured PRIVATE SCIP::libscip)
  set_source_files_properties(ProgramJointMILPSolver.cpp PROPERTIES
    COMPILE_DEFINITIONS ORBIT_HAS_SCIP=1 COMPILE_OPTIONS "-fexceptions")
endif()
target_link_libraries(MLIRTaskflowStructured PUBLIC ORBITConstraintSearch)

if(ORBIT_ENABLE_ORTOOLS)
  target_link_libraries(obj.MLIRTaskflowStructured PRIVATE ortools::ortools)
  set_source_files_properties(ProgramJointSolver.cpp PROPERTIES COMPILE_DEFINITIONS ORBIT_HAS_ORTOOLS=1 COMPILE_OPTIONS "-fexceptions")
endif()

# Typed dense layouts and bounded local data-choice search do not require MLIR
# or a commercial/optional solver. Backend registration remains independent.
find_package(Threads REQUIRED)
add_library(ORBITPhysicalData STATIC LinearLayout.cpp PhysicalLayout.cpp DataLayoutSearch.cpp AccessPatternLayout.cpp LayoutEngineDma.cpp LayoutEngineTransform.cpp LayoutEnginePlanner.cpp LayoutEngineCAPI.cpp)
target_include_directories(ORBITPhysicalData PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ORBITPhysicalData PUBLIC Threads::Threads)
set_source_files_properties(PhysicalLayout.cpp LayoutEngineDma.cpp LayoutEngineTransform.cpp LayoutEnginePlanner.cpp LayoutEngineCAPI.cpp PROPERTIES COMPILE_OPTIONS "-fexceptions")
target_link_libraries(MLIRTaskflowStructured PUBLIC ORBITPhysicalData)
