add_library(npu_telemetry STATIC
    telemetry.cpp
)

target_include_directories(npu_telemetry PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_telemetry PUBLIC npu_core npu_runtime_lib)
