add_library(npu_dma STATIC
    dma.cpp
)

target_include_directories(npu_dma PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_dma PUBLIC npu_core)
