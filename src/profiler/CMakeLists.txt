add_library(npu_profiler STATIC
    profiler.cpp
)

target_include_directories(npu_profiler PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_profiler PUBLIC npu_core)
