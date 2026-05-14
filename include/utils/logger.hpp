#pragma once

#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <memory>

namespace npu {

class Logger {
public:
    static std::shared_ptr<spdlog::logger>& get() {
        static auto logger = [] {
            auto l = spdlog::stdout_color_mt("npu_runtime");
            l->set_level(spdlog::level::info);
            l->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [%n] %v");
            return l;
        }();
        return logger;
    }

    static void set_level(spdlog::level::level_enum level) {
        get()->set_level(level);
    }
};

#define NPU_LOG_TRACE(...)    ::npu::Logger::get()->trace(__VA_ARGS__)
#define NPU_LOG_DEBUG(...)    ::npu::Logger::get()->debug(__VA_ARGS__)
#define NPU_LOG_INFO(...)     ::npu::Logger::get()->info(__VA_ARGS__)
#define NPU_LOG_WARN(...)     ::npu::Logger::get()->warn(__VA_ARGS__)
#define NPU_LOG_ERROR(...)    ::npu::Logger::get()->error(__VA_ARGS__)
#define NPU_LOG_CRITICAL(...) ::npu::Logger::get()->critical(__VA_ARGS__)

}  // namespace npu
