# Embedded AI Accelerator Runtime Simulator

A production-grade C++20 simulation of a Neural Processing Unit (NPU) runtime stack, modeling the software infrastructure used in AI accelerator firmware teams (NVIDIA, Qualcomm, Intel).

## Architecture

```
Application Layer (CLI / Runtime API)
         │
    Runtime API
         │
   Graph Compiler (Parser + Validator + Optimizer)
         │
  Dependency Resolver (Topological Sort)
         │
   Task Scheduler (EDF / Priority / Fairness / Hybrid)
         │
    DMA Engine (Async transfers, bandwidth simulation)
         │
  Tensor Memory Manager (SRAM/DRAM/Cache, arena allocation)
         │
   Virtual NPU Cores (Multi-core, cycle-accurate)
         │
  Execution Engine (Task dispatch, completion tracking)
         │
  Profiler + Telemetry (Chrome trace, JSON/CSV export)
```

## Building

### Prerequisites

- C++20 compiler (GCC 12+, Clang 15+, MSVC 19.30+)
- CMake 3.20+
- Internet access (for FetchContent dependencies)

### Build

```bash
mkdir build && cd build
cmake ..
cmake --build . --config Release --parallel
```

### Run Tests

```bash
cd build
ctest --config Release
# or directly:
./tests/Release/npu_tests
```

### Run Simulator

```bash
./src/Release/npu_runtime --graph ../examples/cnn_graph.json --cores 4 --scheduler adaptive_hybrid
```

## CLI Options

| Flag | Description | Default |
|------|-------------|---------|
| `--graph <file>` | Input graph JSON | (required) |
| `--cores <n>` | NPU core count | 4 |
| `--scheduler <mode>` | edf, fixed_priority, weighted_fairness, adaptive_hybrid | adaptive_hybrid |
| `--sram <kb>` | SRAM size (KB) | 2048 |
| `--dram <mb>` | DRAM size (MB) | 512 |
| `--telemetry <path>` | Telemetry JSON output | telemetry.json |
| `--profile <path>` | Profile trace output | profile.json |
| `--no-profile` | Disable profiling | |
| `--verbose` | Debug-level logging | |

## Scheduler Modes

- **EDF** (Earliest Deadline First): Prioritizes tasks by deadline urgency
- **Fixed Priority**: Strict priority ordering
- **Weighted Fairness**: Priority + aging to prevent starvation
- **Adaptive Hybrid**: Multi-factor scoring (deadline urgency, priority, age)

## Example Workloads

- `examples/cnn_graph.json` — CNN inference: Conv→ReLU→Pool→Conv→ReLU→FC→Softmax
- `examples/yolo_graph.json` — YOLO detection backbone
- `examples/transformer_graph.json` — Transformer attention block with parallel projections
- `examples/multi_stream.json` — 3 concurrent inference streams merging

## Visualization

```bash
pip install matplotlib numpy
python scripts/visualize_metrics.py --telemetry build/telemetry.json --profile build/profile.json
```

Generates: core utilization, latency distribution, system summary, execution timeline plots.

## Project Structure

```
include/          — Public headers (core, scheduler, memory, dma, graph, runtime, profiler, telemetry, parser)
src/              — Implementation + CLI entry point
tests/            — GoogleTest unit tests (75 tests)
examples/         — JSON graph workloads
scripts/          — Python visualization tools
docs/             — Architecture and design documentation
```

## Dependencies (auto-fetched via CMake)

- [spdlog](https://github.com/gabime/spdlog) v1.12.0 — Structured logging
- [nlohmann/json](https://github.com/nlohmann/json) v3.11.3 — JSON serialization
- [GoogleTest](https://github.com/google/googletest) v1.14.0 — Unit testing

## Key Design Decisions

- **Header-centric modules**: Each subsystem is a self-contained header with minimal .cpp — enables easy integration and testing
- **Lock-free where possible**: Atomic state for tasks, mutex only at boundaries
- **Configurable via `RuntimeConfig`**: Single struct drives all subsystem parameters
- **Chrome Trace compatible**: Profile output viewable in `chrome://tracing`
- **Policy pattern for scheduling**: Swap algorithms at runtime without recompilation

## Documentation

See `docs/` for detailed design documentation:
- [Architecture Overview](docs/architecture.md)
- [Scheduler Design](docs/scheduler.md)
- [Memory Model](docs/memory.md)
- [DMA Engine](docs/dma.md)
- [Execution Engine](docs/execution_engine.md)
- [Profiling System](docs/profiling.md)
