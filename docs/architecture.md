# Architecture Overview

## System Layers

The NPU Runtime Simulator is organized as a layered architecture where each layer communicates only with its immediate neighbors:

```
┌─────────────────────────────────────────────┐
│           Application / CLI Layer            │
├─────────────────────────────────────────────┤
│              Runtime API                     │
│   (loadGraph, run, profile, export)          │
├─────────────────────────────────────────────┤
│           Graph Compiler                     │
│   (Parser → Validator → Optimizer)           │
├─────────────────────────────────────────────┤
│        Dependency Resolver                   │
│   (Topological ordering, DAG analysis)       │
├─────────────────────────────────────────────┤
│           Task Scheduler                     │
│   (EDF / Priority / Fairness / Hybrid)       │
├──────────────────┬──────────────────────────┤
│   DMA Engine     │  Tensor Memory Manager    │
│  (transfers)     │  (SRAM/DRAM/Cache)        │
├──────────────────┴──────────────────────────┤
│          Virtual NPU Cores                   │
│   (Multi-core cycle-accurate execution)      │
├─────────────────────────────────────────────┤
│         Execution Engine                     │
│   (Dispatch, completion, backpressure)       │
├─────────────────────────────────────────────┤
│       Profiler + Telemetry                   │
│   (Timeline tracing, metrics collection)     │
└─────────────────────────────────────────────┘
```

## Module Dependencies

```
core ──────────────► (all modules depend on core)
     │
     ├── memory ────► tensor_allocator, memory_arena, profiler
     ├── dma ───────► dma_engine, interrupt_controller
     ├── graph ─────► node, graph, validator, optimizer, executor
     ├── scheduler ─► task, dispatch_policy, load_balancer, scheduler
     ├── runtime ───► npu_core, execution_engine, runtime (API)
     ├── profiler ──► timeline tracing
     ├── telemetry ─► metrics_collector, telemetry_exporter
     └── parser ────► graph_parser (JSON → Graph)
```

## Data Flow

1. **Graph Loading**: JSON file → `GraphParser` → `Graph` (DAG of `Node` objects)
2. **Compilation**: `GraphValidator` checks DAG invariants → `GraphOptimizer` applies passes (fusion, folding)
3. **Task Creation**: Each `Node` becomes a `Task` with dependencies derived from graph edges
4. **Scheduling**: `Scheduler` uses configured `DispatchPolicy` to order tasks, `LoadBalancer` selects target core
5. **Execution**: `NPUCore` instances consume tasks from their queues, simulating cycle-accurate compute
6. **Memory**: `TensorAllocator` places tensors in SRAM/DRAM/Cache with configurable policies
7. **DMA**: `DMAEngine` simulates bandwidth-constrained data movement between memory regions
8. **Profiling**: Events recorded throughout → exported as Chrome Trace JSON
9. **Telemetry**: Aggregate statistics (latency percentiles, utilization, throughput) → JSON/CSV

## Design Principles

- **RAII everywhere**: All resources managed via smart pointers and RAII wrappers
- **Const correctness**: Mutable state explicitly marked; query methods are const
- **Thread safety at boundaries**: Mutexes protect shared state (scheduler queue, memory arena, profiler)
- **Zero-cost abstraction**: Template-heavy in hot paths, virtual dispatch only at policy boundaries
- **Testability**: Every module can be instantiated and tested independently
- **No global state**: All configuration flows through `RuntimeConfig`; all state owned by module instances

## Extension Points

- **Custom operators**: Register new `NodeExecutor` callbacks via `GraphExecutor::register_op_handler`
- **Scheduling policies**: Implement `DispatchPolicy` interface for custom scheduling algorithms
- **Optimization passes**: Register `OptimizationPass` lambdas with `GraphOptimizer`
- **Memory policies**: Choose between FirstFit, BestFit, LifetimeAwareReuse per allocation
- **Interrupt handlers**: Register callbacks on `DMAEngine::interrupt_controller()`
