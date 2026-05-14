# Execution Engine

## Overview

The execution engine orchestrates the complete simulation loop. It ties together the scheduler, NPU cores, DMA engine, and memory allocator into a cohesive cycle-by-cycle execution model.

## Simulation Loop

```
for each cycle until all tasks complete:
    1. scheduler.dispatch(current_cycle)
       → returns [(task, core_id), ...]

    2. for each (task, core_id):
       → core[core_id].enqueue_task(task)

    3. for each core:
       → core.tick(1)   // advance one cycle

    4. dma_engine.tick(1)

    5. current_cycle++
```

## NPU Core Model

Each `NPUCore` is a state machine:

```
         enqueue_task
              │
    ┌─────── ▼ ──────┐
    │      Idle       │◄──────── complete
    └────────┬────────┘
             │ task available
    ┌────────▼────────┐
    │    Executing    │
    └───┬────────┬────┘
        │        │
   stall│        │ cycles exhausted
        │        │
    ┌───▼────┐   │
    │Stalled │───┘ (after stall resolves)
    └────────┘
```

### Core Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `frequency_mhz` | Clock frequency | 1000 MHz |
| `throughput` | Operations retired per cycle | 4 |
| `max_queue_depth` | Task backlog limit | 16 |

### Metrics per Core

- `total_cycles`: Wall clock cycles since start
- `busy_cycles`: Cycles spent executing
- `stall_cycles`: Cycles waiting (e.g., data dependency)
- `idle_cycles`: Cycles with no work
- `tasks_completed`: Finished task count
- `instructions_retired`: Total ops (cycles × throughput)
- `utilization()`: busy_cycles / total_cycles

## Task-to-Core Assignment

The execution engine creates tasks from graph nodes:

1. Topological sort determines execution order
2. Each node becomes a `Task` with:
   - `compute_estimate` from `Node::compute_cost_estimate()`
   - `dependencies` from graph edge predecessors
   - `priority` from operation type (Conv2D/MatMul = 10, ReLU = 5, etc.)

The scheduler's `LoadBalancer` selects cores to minimize `pending_cycles` imbalance.

## Backpressure

When a core's queue reaches `max_queue_depth`, `is_saturated()` returns true. The scheduler can use this signal to defer dispatch to that core. This models real hardware where dispatch stalls when execution units are full.

## Stall Simulation

Stalls represent pipeline bubbles caused by:
- Memory access latency (waiting for DMA)
- Instruction dependencies
- Resource conflicts

Inject stalls via `core.inject_stall(cycles)`. The core transitions to `Stalled` state and resumes execution after the stall duration elapses.

## Completion Propagation

When a core completes a task:
1. Core invokes its `completion_callback`
2. Callback calls `scheduler.notify_completion(task_id, cycle)`
3. Scheduler updates metrics and promotes dependent tasks from Pending to Ready
4. Next dispatch cycle can now schedule dependent tasks

## Termination Conditions

Execution ends when:
- All submitted tasks reach `Completed` state
- Maximum cycle limit reached (10,000,000 cycles — safety bound)
- `cancel()` called externally

## Result

`ExecutionResult` contains:
- `success`: True if all tasks completed without cancellation
- `total_cycles`: Simulation wall time
- `tasks_executed`: Number of completed tasks
- `deadlines_met` / `deadlines_missed`: Deadline compliance
- `core_metrics`: Per-core utilization and counters
- `scheduler_metrics`: Aggregate scheduling statistics
