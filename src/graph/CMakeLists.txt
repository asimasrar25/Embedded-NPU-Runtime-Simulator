add_library(npu_graph STATIC
    graph.cpp
)

target_include_directories(npu_graph PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_graph PUBLIC npu_core)
