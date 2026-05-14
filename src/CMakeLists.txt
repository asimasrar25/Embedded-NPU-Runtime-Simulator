add_subdirectory(core)
add_subdirectory(memory)
add_subdirectory(dma)
add_subdirectory(graph)
add_subdirectory(scheduler)
add_subdirectory(runtime)
add_subdirectory(profiler)
add_subdirectory(telemetry)
add_subdirectory(parser)

add_executable(npu_runtime main.cpp)
target_link_libraries(npu_runtime PRIVATE
    npu_core
    npu_memory
    npu_dma
    npu_graph
    npu_scheduler
    npu_runtime_lib
    npu_profiler
    npu_telemetry
    npu_parser
    spdlog::spdlog
    nlohmann_json::nlohmann_json
)
