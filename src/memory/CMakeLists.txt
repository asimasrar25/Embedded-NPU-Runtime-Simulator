add_library(npu_memory STATIC
    memory.cpp
)

target_include_directories(npu_memory PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_memory PUBLIC npu_core)
