find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_executable(orbit-graph-search orbit-graph-search.cpp)
target_link_libraries(orbit-graph-search PRIVATE MLIRTaskflowStructured MLIRParser)
add_executable(orbit-source-data-search-test EXCLUDE_FROM_ALL
  ../../test/TaskflowGeneric/source-data-search.cpp)
target_link_libraries(orbit-source-data-search-test PRIVATE MLIRTaskflowStructured MLIRParser)
add_executable(orbit-data-reuse-domain-test EXCLUDE_FROM_ALL
  ../../test/TaskflowGeneric/data-reuse-domain.cpp)
target_link_libraries(orbit-data-reuse-domain-test PRIVATE MLIRTaskflowStructured MLIRParser)
add_executable(orbit-source-data-real-graph-test EXCLUDE_FROM_ALL
  ../../test/TaskflowGeneric/source-data-real-graph.cpp)
target_link_libraries(orbit-source-data-real-graph-test PRIVATE MLIRTaskflowStructured MLIRParser)
add_executable(orbit-program-proposal-policy-test EXCLUDE_FROM_ALL
  ../../test/TaskflowGeneric/program-proposal-policy.cpp)
target_link_libraries(orbit-program-proposal-policy-test PRIVATE ORBITConstraintSearch LLVMSupport)
add_executable(orbit-program-proposal-policy-review-test EXCLUDE_FROM_ALL
  ../../test/TaskflowGeneric/program-proposal-policy-review.cpp)
target_link_libraries(orbit-program-proposal-policy-review-test PRIVATE ORBITConstraintSearch LLVMSupport)
add_custom_target(check-orbit-unified-search
  COMMAND $<TARGET_FILE:orbit-source-data-search-test>
    ${PROJECT_SOURCE_DIR}/test/TaskflowGeneric/fixtures/tiling-task-public-factors.mlir
  COMMAND $<TARGET_FILE:orbit-data-reuse-domain-test>
  COMMAND $<TARGET_FILE:orbit-source-data-real-graph-test>
  COMMAND $<TARGET_FILE:orbit-program-proposal-policy-test>
  COMMAND $<TARGET_FILE:orbit-program-proposal-policy-review-test>
  COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/TaskflowGeneric/graph_search_cli_test.py
    --tool $<TARGET_FILE:orbit-graph-search>
  DEPENDS orbit-source-data-search-test orbit-data-reuse-domain-test orbit-source-data-real-graph-test
    orbit-program-proposal-policy-test orbit-program-proposal-policy-review-test orbit-graph-search
  COMMENT "Checking combined Task/data search, replay and shared budgets")

# Analytical ranking is separate from the evaluator's verified costs.
add_executable(orbit-analytical-cost-model-test EXCLUDE_FROM_ALL
  ../../test/TaskflowGeneric/analytical-cost-model.cpp)
target_link_libraries(orbit-analytical-cost-model-test PRIVATE ORBITConstraintSearch LLVMSupport)
add_custom_target(check-orbit-analytical-cost-model
  COMMAND $<TARGET_FILE:orbit-analytical-cost-model-test>
  DEPENDS orbit-analytical-cost-model-test)
