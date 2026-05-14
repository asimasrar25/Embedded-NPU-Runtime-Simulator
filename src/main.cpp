#include "runtime/runtime.hpp"
#include "utils/logger.hpp"
#include <iostream>
#include <string>
#include <vector>
#include <cstring>

namespace {

struct CLIOptions {
    std::string graph_file;
    uint32_t num_cores = 4;
    std::string scheduler_mode = "adaptive_hybrid";
    size_t sram_size_kb = 2048;
    size_t dram_size_mb = 512;
    std::string telemetry_path = "telemetry.json";
    std::string profile_path = "profile.json";
    bool profiling = true;
    bool verbose = false;
    bool help = false;
};

void print_usage() {
    std::cout << "NPU Runtime Simulator\n"
              << "=====================\n\n"
              << "Usage: npu_runtime [options]\n\n"
              << "Options:\n"
              << "  --graph <file>        Input graph JSON file (required)\n"
              << "  --cores <n>           Number of NPU cores (default: 4)\n"
              << "  --scheduler <mode>    Scheduler mode: edf, fixed_priority, weighted_fairness, adaptive_hybrid\n"
              << "  --sram <kb>           SRAM size in KB (default: 2048)\n"
              << "  --dram <mb>           DRAM size in MB (default: 512)\n"
              << "  --telemetry <path>    Telemetry export path (default: telemetry.json)\n"
              << "  --profile <path>      Profile export path (default: profile.json)\n"
              << "  --no-profile          Disable profiling\n"
              << "  --verbose             Enable verbose logging\n"
              << "  --help                Show this help\n";
}

CLIOptions parse_args(int argc, char* argv[]) {
    CLIOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            opts.help = true;
        } else if (arg == "--graph" && i + 1 < argc) {
            opts.graph_file = argv[++i];
        } else if (arg == "--cores" && i + 1 < argc) {
            opts.num_cores = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--scheduler" && i + 1 < argc) {
            opts.scheduler_mode = argv[++i];
        } else if (arg == "--sram" && i + 1 < argc) {
            opts.sram_size_kb = std::stoull(argv[++i]);
        } else if (arg == "--dram" && i + 1 < argc) {
            opts.dram_size_mb = std::stoull(argv[++i]);
        } else if (arg == "--telemetry" && i + 1 < argc) {
            opts.telemetry_path = argv[++i];
        } else if (arg == "--profile" && i + 1 < argc) {
            opts.profile_path = argv[++i];
        } else if (arg == "--no-profile") {
            opts.profiling = false;
        } else if (arg == "--verbose" || arg == "-v") {
            opts.verbose = true;
        }
    }
    return opts;
}

void print_results(const npu::ExecutionResult& result) {
    std::cout << "\n=== Execution Results ===\n";
    std::cout << "Status:           " << (result.success ? "SUCCESS" : "FAILED") << "\n";
    std::cout << "Total Cycles:     " << result.total_cycles << "\n";
    std::cout << "Tasks Executed:   " << result.tasks_executed << "\n";
    std::cout << "Deadlines Met:    " << result.deadlines_met << "\n";
    std::cout << "Deadlines Missed: " << result.deadlines_missed << "\n";

    std::cout << "\n--- Core Utilization ---\n";
    for (size_t i = 0; i < result.core_metrics.size(); ++i) {
        const auto& cm = result.core_metrics[i];
        std::cout << "  Core " << i << ": "
                  << std::fixed << std::setprecision(1)
                  << (cm.utilization() * 100.0) << "% utilization, "
                  << cm.tasks_completed << " tasks, "
                  << cm.stall_cycles << " stall cycles\n";
    }

    std::cout << "\n--- Scheduler Metrics ---\n";
    std::cout << "  Dispatched:        " << result.scheduler_metrics.total_dispatched << "\n";
    std::cout << "  Completed:         " << result.scheduler_metrics.total_completed << "\n";
    std::cout << "  Avg Wait Time:     " << std::fixed << std::setprecision(1)
              << result.scheduler_metrics.average_wait_time << " cycles\n";
    std::cout << "  Avg Turnaround:    " << std::fixed << std::setprecision(1)
              << result.scheduler_metrics.average_turnaround_time << " cycles\n";
    std::cout << "  Starvation Events: " << result.scheduler_metrics.total_starvation_events << "\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    auto opts = parse_args(argc, argv);

    if (opts.help) {
        print_usage();
        return 0;
    }

    if (opts.graph_file.empty()) {
        std::cerr << "Error: --graph option is required\n\n";
        print_usage();
        return 1;
    }

    if (opts.verbose) {
        npu::Logger::set_level(spdlog::level::debug);
    }

    npu::RuntimeConfig config;
    config.num_cores = opts.num_cores;
    config.scheduler_mode = npu::string_to_scheduler_mode(opts.scheduler_mode);
    config.sram_size_bytes = opts.sram_size_kb * 1024;
    config.dram_size_bytes = opts.dram_size_mb * 1024 * 1024;
    config.profiling_enabled = opts.profiling;
    config.telemetry_export_path = opts.telemetry_path;
    config.profile_export_path = opts.profile_path;

    npu::Runtime runtime(config);

    std::cout << "NPU Runtime Simulator v1.0\n";
    std::cout << "Configuration:\n";
    std::cout << "  Cores:     " << config.num_cores << "\n";
    std::cout << "  Scheduler: " << npu::scheduler_mode_to_string(config.scheduler_mode) << "\n";
    std::cout << "  SRAM:      " << opts.sram_size_kb << " KB\n";
    std::cout << "  DRAM:      " << opts.dram_size_mb << " MB\n";
    std::cout << "  Profiling: " << (config.profiling_enabled ? "enabled" : "disabled") << "\n";
    std::cout << "  Graph:     " << opts.graph_file << "\n\n";

    if (!runtime.load_graph(opts.graph_file)) {
        std::cerr << "Error: Failed to load graph\n";
        return 1;
    }

    auto result = runtime.run();
    print_results(result);

    if (opts.profiling) {
        runtime.export_telemetry(opts.telemetry_path);
        runtime.profile(opts.profile_path);
        std::cout << "\nTelemetry exported to: " << opts.telemetry_path << "\n";
        std::cout << "Profile exported to:   " << opts.profile_path << "\n";
    }

    return result.success ? 0 : 1;
}
