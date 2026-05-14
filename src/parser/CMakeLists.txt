add_library(npu_parser STATIC
    parser.cpp
)

target_include_directories(npu_parser PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_parser PUBLIC npu_core npu_graph)
