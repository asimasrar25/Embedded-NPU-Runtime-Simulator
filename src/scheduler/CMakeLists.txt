add_library(npu_scheduler STATIC
    scheduler.cpp
)

target_include_directories(npu_scheduler PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_scheduler PUBLIC npu_core)
