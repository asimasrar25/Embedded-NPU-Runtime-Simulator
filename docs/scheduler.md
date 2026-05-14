# Scheduler Design

## Overview

The scheduler is the central coordination component. It receives tasks (derived from graph nodes), resolves dependencies, applies a dispatch policy, and assigns work to NPU cores via the load balancer.

## Architecture

```
                    ┌───────────────┐
                    │  submit_task  │
                    └──────┬────────┘
                           │
              ┌────────────▼────────────┐
              │     Pending Queue       │
              │  (waiting on deps)      │
              └────────────┬────────────┘
                           │ dependencies met?
              ┌────────────▼────────────┐
              │      Ready Queue        │
              │  (eligible for dispatch)│
              └────────────┬────────────┘
                           │ DispatchPolicy::sort
              ┌────────────▼────────────┐
              │    Load Balancer         │
              │  (select target core)   │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │    NPU Core Queues      │
              └─────────────────────────┘
```

## Scheduling Algorithms

### Earliest Deadline First (EDF)

Tasks sorted by `deadline_cycle` ascending. Optimal for hard real-time workloads where meeting deadlines is paramount. No aging — low-priority tasks may starve under heavy load.

### Fixed Priority

Tasks sorted by `priority` descending. Simple and predictable. Used when task importance is statically known. Risk of starvation for low-priority tasks.

### Weighted Fairness

Tasks sorted by `effective_priority = base_priority + age`. Each dispatch round increments the age counter for all waiting tasks. Guarantees eventual execution for every task regardless of base priority.

### Adaptive Hybrid (Default)

Multi-factor scoring function:

```
score = 0.3 * effective_priority
      + 0.5 * deadline_urgency
      + 0.2 * age

deadline_urgency = {
    100.0,              if slack <= 0 (already late)
    1000.0 / slack,     otherwise
}

slack = deadline - current_cycle - compute_estimate
```

This balances urgency, importance, and fairness. Tasks approaching their deadline get exponentially higher scores. Aging prevents starvation.

## Task Lifecycle

```
Pending → Ready → Dispatched → Running → Completed
                                       → Failed
                               → Cancelled
```

- **Pending**: Dependencies not yet met
- **Ready**: All dependencies satisfied, eligible for dispatch
- **Dispatched**: Assigned to a core, in core's queue
- **Running**: Actively executing on a core
- **Completed**: Finished successfully
- **Failed**: Encountered an error
- **Cancelled**: Aborted by user or timeout

## Load Balancer

The load balancer tracks per-core load:
- `pending_cycles`: Sum of compute estimates for queued tasks
- `queued_tasks`: Number of tasks in core's queue

Selection: always picks the core with fewest `pending_cycles`. On tie, picks fewest `queued_tasks`.

## Metrics Collected

- `total_dispatched`: Tasks sent to cores
- `total_completed`: Tasks finished
- `total_starvation_events`: Tasks exceeding age threshold (100 rounds)
- `deadlines_met` / `deadlines_missed`: Deadline compliance
- `average_wait_time`: Mean cycles between dispatch and start
- `average_turnaround_time`: Mean cycles between dispatch and completion
- `throughput`: Tasks completed per unit time

## Anti-Starvation Mechanism

Tasks in the ready queue for more than 100 dispatch rounds trigger a starvation warning. In WeightedFairness and AdaptiveHybrid modes, the aging mechanism ensures these tasks receive increasing effective priority until they are dispatched.

## Dependency Resolution

Tasks specify dependencies as a list of `TaskId` values. A task transitions from Pending to Ready only when all dependencies are in the `completed_set`. Promotion is checked at the start of each dispatch cycle.
