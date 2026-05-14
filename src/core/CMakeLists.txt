add_library(npu_core STATIC
    core.cpp
)

target_include_directories(npu_core PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(npu_core PUBLIC spdlog::spdlog nlohmann_json::nlohmann_json)
