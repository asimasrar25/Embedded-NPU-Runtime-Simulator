# Profiling System

## Overview

The profiling system provides two complementary views:

1. **Profiler** — Timeline tracing with per-event granularity (Chrome Trace format)
2. **Telemetry** — Aggregate metrics with statistical analysis (JSON/CSV export)

## Profiler (Timeline Tracing)

### Event Types

| Type | Category | Description |
|------|----------|-------------|
| TaskDispatch | scheduler | Task assigned to a core |
| TaskStart | execution | Task begins executing |
| TaskComplete | execution | Task finishes (duration event) |
| DMAStart | dma | DMA transfer begins |
| DMAComplete | dma | DMA transfer finishes |
| MemoryAlloc | memory | Tensor allocated |
| MemoryFree | memory | Tensor deallocated |
| CoreStall | stall | Core stalled (pipeline bubble) |
| SchedulerDecision | scheduler | Scheduling decision point |

### Chrome Trace Format

Output is compatible with `chrome://tracing` and Perfetto. Each event maps to:

```json
{
  "name": "conv1",
  "cat": "execution",
  "ph": "X",           // X = duration, i = instant
  "pid": 1,
  "tid": 0,            // maps to core_id
  "ts": 100,           // start cycle
  "dur": 2000,         // duration in cycles
  "args": {"task_id": 1}
}
```

### Usage

```cpp
Profiler profiler(true);  // enabled
profiler.record_task_complete(task_id, core_id, start_cycle, end_cycle, name);
profiler.export_to_file("profile.json");
```

Open `profile.json` in Chrome → `chrome://tracing` → Load.

## Telemetry (Aggregate Metrics)

### MetricsCollector

Collects raw samples:
- Task latencies (cycles from dispatch to completion)
- Queue depths (sampled per dispatch round)
- Throughput samples (tasks/second)

### Statistical Analysis

`compute_latency_stats()` returns:
- Min, Max, Mean
- P50, P90, P99 percentiles
- Standard deviation

### TelemetryExporter

Aggregates all subsystem metrics into a single `RuntimeStats`:

| Metric | Source |
|--------|--------|
| Latency percentiles | MetricsCollector |
| Throughput | MetricsCollector |
| Memory utilization | TensorAllocator |
| DMA bandwidth utilization | DMAEngine |
| Core utilizations | NPUCore::metrics() |
| Queue depth | MetricsCollector |
| Scheduler efficiency | Scheduler::metrics() |
| Total cycles | ExecutionEngine |

### Export Formats

**JSON** (`telemetry.json`):
```json
{
  "total_cycles": 5568,
  "total_tasks": 8,
  "throughput_tasks_per_sec": 1437.0,
  "latency": {"min_ns": 50, "p50_ns": 696, "p99_ns": 2000},
  "core_utilizations": [0.99, 0.68, 0.68, 0.0]
}
```

**CSV** (`telemetry.csv`):
```
metric,value
total_cycles,5568
total_tasks,8
core_0_util,0.998
```

## Visualization

The `scripts/visualize_metrics.py` tool generates matplotlib plots:

1. **Core Utilization** — Bar chart with average line
2. **Latency Distribution** — Percentile bars (min/p50/p90/p99/max)
3. **System Summary** — 4-panel dashboard (memory, DMA, metrics, efficiency)
4. **Execution Timeline** — Gantt chart of task execution across cores

## Performance Overhead

- Profiler is toggle-able via `set_enabled(false)` — zero overhead when disabled
- Events stored in a `vector<TraceEvent>` — single allocation, no per-event heap pressure
- Mutex-protected for thread safety (one lock per event batch)

## Integration with Tracy

The profiler is designed with Tracy hook points in mind. When `NPU_ENABLE_PROFILING` is set:
- Zone markers map to `record_task_start` / `record_task_complete`
- Frame markers map to dispatch cycles
- Custom plots map to telemetry samples
