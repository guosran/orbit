# A production ProgramSearch client with a full executable-plan evaluator.
add_executable(orbit-layout-search orbit-layout-search.cpp
  ../../lib/Taskflow/ProgramDataLayoutSearch.cpp)
target_link_libraries(orbit-layout-search PRIVATE ORBITPhysicalData ORBITConstraintSearch LLVMSupport)

add_executable(orbit-access-pattern-layout-test EXCLUDE_FROM_ALL
  ../../test/TaskflowGeneric/access-pattern-layout.cpp)
target_link_libraries(orbit-access-pattern-layout-test PRIVATE ORBITPhysicalData)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_custom_target(check-orbit-access-layout
  COMMAND $<TARGET_FILE:orbit-access-pattern-layout-test>
  COMMAND ${Python3_EXECUTABLE} -B
    ${PROJECT_SOURCE_DIR}/test/TaskflowGeneric/access-layout-cli.py
    --tool $<TARGET_FILE:orbit-layout-search>
  DEPENDS orbit-access-pattern-layout-test orbit-layout-search
  COMMENT "Checking access-derived layouts and full-plan search (no device calls)")
