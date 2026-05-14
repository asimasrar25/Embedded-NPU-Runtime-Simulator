include(GoogleTest)

add_executable(npu_tests
    test_memory.cpp
    test_graph.cpp
    test_scheduler.cpp
    test_dma.cpp
    test_execution.cpp
    test_parser.cpp
    test_profiler.cpp
)

target_include_directories(npu_tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_tests PRIVATE
    npu_core
    npu_memory
    npu_dma
    npu_graph
    npu_scheduler
    npu_runtime_lib
    npu_profiler
    npu_telemetry
    npu_parser
    GTest::gtest_main
    spdlog::spdlog
    nlohmann_json::nlohmann_json
)

gtest_discover_tests(npu_tests)
