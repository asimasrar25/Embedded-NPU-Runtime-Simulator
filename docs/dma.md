# DMA Engine Design

## Overview

The DMA (Direct Memory Access) engine simulates hardware DMA controllers found in AI accelerators. It models asynchronous, bandwidth-constrained data movement between memory regions without CPU/NPU core involvement.

## Architecture

```
┌──────────────────────────────────────┐
│           Submit Interface            │
│  (TransferDescriptor → DMA Queue)    │
├──────────────────────────────────────┤
│         Priority Queue               │
│  (ordered by TransferPriority)       │
├──────────────────────────────────────┤
│        Active Transfer               │
│  (one transfer executing at a time)  │
├──────────────────────────────────────┤
│      Completion Handler              │
│  (callback + interrupt fire)         │
└──────────────────────────────────────┘
```

## Transfer Descriptor

Each DMA transfer is described by:

| Field | Type | Description |
|-------|------|-------------|
| `src_region` | MemoryRegion | Source memory tier |
| `src_offset` | size_t | Byte offset in source region |
| `dst_region` | MemoryRegion | Destination memory tier |
| `dst_offset` | size_t | Byte offset in destination region |
| `size` | size_t | Transfer size in bytes |
| `priority` | TransferPriority | Low / Normal / High / Critical |
| `completion_callback` | function | Called when transfer completes |
| `blocking` | bool | Whether to block until complete |

## Timing Model

Transfer duration is computed as:

```
transfer_cycles = base_latency + (size / bandwidth_bytes_per_cycle)

if (src_region != dst_region):
    transfer_cycles += base_latency   // cross-region penalty
```

Default parameters:
- Bandwidth: 32 bytes/cycle
- Base latency: 10 cycles
- Queue depth: 64 entries

## Priority Levels

| Priority | Value | Use Case |
|----------|-------|----------|
| Low | 0 | Prefetch, background movement |
| Normal | 1 | Standard tensor transfers |
| High | 2 | Latency-sensitive paths |
| Critical | 3 | Stall-avoidance, deadline-critical |

Higher priority transfers are dequeued before lower ones.

## Interrupt Controller

On transfer completion:
1. Transfer state set to `Completed`
2. Completion callback invoked (if registered)
3. Interrupt fired to all registered handlers

This models hardware interrupt lines that notify the runtime when DMA operations finish, enabling non-blocking scheduling.

## Features

### Async Transfers
Submit a transfer and continue execution. The completion callback fires when the transfer finishes.

### Transfer Cancellation
Active transfers can be cancelled mid-flight. Useful for timeout handling or priority preemption.

### Queue Saturation
When the queue reaches `max_queue_depth`, further submits throw `DMAError`. The scheduler should back-pressure task dispatch when DMA is saturated.

### Bandwidth Utilization Tracking
The engine tracks total bytes transferred vs. theoretical maximum bandwidth:

```
utilization = total_bytes_transferred / (current_cycle * bandwidth_per_cycle)
```

## Metrics

- `total_submitted`: Total transfers queued
- `total_completed`: Successfully finished
- `total_cancelled`: Cancelled mid-transfer
- `total_bytes_transferred`: Cumulative data moved
- `bandwidth_utilization`: 0.0 to 1.0 efficiency
- `interrupt_count`: Completion interrupts fired
