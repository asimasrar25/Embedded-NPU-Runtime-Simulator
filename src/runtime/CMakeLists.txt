add_library(npu_runtime_lib STATIC
    execution_engine.cpp
)

target_include_directories(npu_runtime_lib PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_runtime_lib PUBLIC npu_core npu_scheduler npu_memory npu_dma npu_graph)
