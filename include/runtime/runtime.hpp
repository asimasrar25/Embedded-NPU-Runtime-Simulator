#pragma once

#include "core/config.hpp"
#include "runtime/execution_engine.hpp"
#include "parser/graph_parser.hpp"
#include "graph/graph_validator.hpp"
#include "graph/graph_optimizer.hpp"
#include "profiler/profiler.hpp"
#include "telemetry/metrics_collector.hpp"
#include "telemetry/telemetry_exporter.hpp"
#include "utils/logger.hpp"
#include <memory>
#include <string>

namespace npu {

class Runtime {
public:
    explicit Runtime(RuntimeConfig config = {})
        : config_(std::move(config)),
          engine_(std::make_unique<ExecutionEngine>(config_)),
          profiler_(std::make_unique<Profiler>(config_.profiling_enabled)) {
        optimizer_.register_pass("fuse_relu", GraphOptimizer::fuse_relu_pass());
        optimizer_.register_pass("constant_folding", GraphOptimizer::constant_folding_pass());
        optimizer_.register_pass("dead_node_elimination", GraphOptimizer::dead_node_elimination_pass());
    }

    bool load_graph(const std::string& path) {
        try {
            graph_ = GraphParser::parse_file(path);
            NPU_LOG_INFO("Loaded graph from: {}", path);
            return compile_graph();
        } catch (const std::exception& e) {
            NPU_LOG_ERROR("Failed to load graph: {}", e.what());
            return false;
        }
    }

    bool load_graph_string(const std::string& json_str, const std::string& name = "inline") {
        try {
            graph_ = GraphParser::parse_string(json_str, name);
            return compile_graph();
        } catch (const std::exception& e) {
            NPU_LOG_ERROR("Failed to parse graph: {}", e.what());
            return false;
        }
    }

    ExecutionResult run() {
        if (!graph_) {
            NPU_LOG_ERROR("No graph loaded");
            return ExecutionResult{.success = false};
        }

        NPU_LOG_INFO("Starting execution with {} scheduler on {} cores",
                    scheduler_mode_to_string(config_.scheduler_mode), config_.num_cores);

        auto result = engine_->execute_graph(*graph_);

        if (config_.profiling_enabled) {
            collect_telemetry(result);
        }

        NPU_LOG_INFO("Execution complete: {} tasks in {} cycles",
                    result.tasks_executed, result.total_cycles);
        return result;
    }

    bool profile(const std::string& output_path = "") {
        std::string path = output_path.empty() ? config_.profile_export_path : output_path;
        return profiler_->export_to_file(path);
    }

    bool export_telemetry(const std::string& output_path = "") {
        std::string path = output_path.empty() ? config_.telemetry_export_path : output_path;
        return exporter_.export_json(path);
    }

    bool export_telemetry_csv(const std::string& output_path) {
        return exporter_.export_csv(output_path);
    }

    void cancel() { engine_->cancel(); }

    [[nodiscard]] const RuntimeConfig& config() const { return config_; }
    [[nodiscard]] GraphPtr graph() const { return graph_; }
    [[nodiscard]] Profiler& profiler() { return *profiler_; }
    [[nodiscard]] ExecutionEngine& engine() { return *engine_; }
    [[nodiscard]] const TelemetryExporter& telemetry() const { return exporter_; }

    void reset() {
        engine_->reset();
        profiler_->clear();
        metrics_.clear();
        graph_.reset();
    }

private:
    bool compile_graph() {
        GraphValidator validator;
        auto result = validator.validate(*graph_);

        if (!result.valid) {
            for (const auto& err : result.errors) {
                NPU_LOG_ERROR("Graph validation: {}", err);
            }
            return false;
        }

        for (const auto& warn : result.warnings) {
            NPU_LOG_WARN("Graph validation: {}", warn);
        }

        size_t passes_applied = optimizer_.optimize(*graph_);
        NPU_LOG_INFO("Graph compiled: {} optimization passes applied", passes_applied);
        return true;
    }

    void collect_telemetry(const ExecutionResult& result) {
        for (const auto& core_metric : result.core_metrics) {
            metrics_.record_task_latency(
                static_cast<double>(core_metric.busy_cycles));
        }

        exporter_.collect_runtime_stats(
            engine_->cores(), engine_->scheduler(),
            engine_->allocator(), engine_->dma_engine(),
            metrics_, result.total_cycles);
    }

    RuntimeConfig config_;
    std::unique_ptr<ExecutionEngine> engine_;
    std::unique_ptr<Profiler> profiler_;
    GraphOptimizer optimizer_;
    MetricsCollector metrics_;
    TelemetryExporter exporter_;
    GraphPtr graph_;
};

}  // namespace npu
