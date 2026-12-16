add_executable(orbit-layout-engine orbit-layout-engine.cpp)
target_link_libraries(orbit-layout-engine PRIVATE ORBITPhysicalData)
set_source_files_properties(orbit-layout-engine.cpp PROPERTIES COMPILE_OPTIONS "-fexceptions")
