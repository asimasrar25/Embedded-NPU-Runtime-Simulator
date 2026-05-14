# Memory Model

## Overview

The tensor memory manager simulates a three-tier memory hierarchy typical of AI accelerators:

```
┌─────────────────────────────────┐
│         Cache (256 KB)          │  ← Fastest, smallest
├─────────────────────────────────┤
│         SRAM  (2 MB)            │  ← Fast on-chip memory
├─────────────────────────────────┤
│         DRAM  (512 MB)          │  ← Large off-chip memory
└─────────────────────────────────┘
```

## Memory Arena

Each region is managed by a `MemoryArena` — a custom arena allocator that tracks:

- Free block map (offset → size)
- Allocation records (offset → metadata)
- Peak usage
- Fragmentation metrics

### Allocation Policies

| Policy | Strategy | Best For |
|--------|----------|----------|
| **FirstFit** | First free block ≥ requested size | Low overhead, simple workloads |
| **BestFit** | Smallest free block ≥ requested size | Minimizing fragmentation |
| **LifetimeAwareReuse** | Reuse previous allocation for same tensor | Streaming/iterative workloads |

### Alignment

All allocations are aligned to a configurable boundary (default: 64 bytes). This models hardware DMA alignment requirements and cache line boundaries typical in accelerator memory controllers.

### Coalescing

On deallocation, adjacent free blocks are coalesced into a single larger block. This prevents artificial fragmentation from alternating alloc/free patterns.

```
Before:  [FREE:128] [FREE:256]
After:   [FREE:384]
```

## Tensor Allocator

`TensorAllocator` wraps three `MemoryArena` instances (SRAM, DRAM, Cache) and implements fallback logic:

```
Preferred: SRAM → if full → DRAM
Preferred: Cache → if full → SRAM → if full → DRAM
Preferred: DRAM → (no fallback)
```

Each tensor placement is tracked in a `TensorPlacement` record with region, offset, and size.

## Fragmentation Detection

Fragmentation ratio is computed as:

```
fragmentation = 1.0 - (largest_free_block / total_free_space)
```

A ratio of 0 means all free space is contiguous. A ratio approaching 1 means free space is scattered into many small blocks.

## Memory Profiler

`MemoryProfiler` captures periodic snapshots of memory state:

- Used bytes per region
- Peak bytes per region
- Fragmentation ratios

Snapshots are timestamped with the simulation cycle and exportable as JSON for visualization.

## Zero-Copy Support

Tensors allocated in the same memory region can reference the same underlying buffer at different offsets, enabling zero-copy data sharing between operators that don't modify their inputs.

## Statistics Reported

- Allocation count / Deallocation count
- Peak usage per region
- Current usage per region
- Fragment count
- Fragmentation ratio
