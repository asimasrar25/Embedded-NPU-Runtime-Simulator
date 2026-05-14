#pragma once

#include <stdexcept>
#include <string>

namespace npu {

class RuntimeError : public std::runtime_error {
public:
    explicit RuntimeError(const std::string& msg)
        : std::runtime_error(msg) {}
};

class MemoryError : public RuntimeError {
public:
    using RuntimeError::RuntimeError;
};

class GraphError : public RuntimeError {
public:
    using RuntimeError::RuntimeError;
};

class SchedulerError : public RuntimeError {
public:
    using RuntimeError::RuntimeError;
};

class DMAError : public RuntimeError {
public:
    using RuntimeError::RuntimeError;
};

class ConfigError : public RuntimeError {
public:
    using RuntimeError::RuntimeError;
};

}  // namespace npu
