#!/usr/bin/env python3
"""
NPU Runtime Simulator - Metrics Visualization

Generates performance plots from telemetry and profile JSON exports.
Requires: matplotlib, numpy

Usage:
    python visualize_metrics.py --telemetry telemetry.json --profile profile.json
"""

import argparse
import json
import sys
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
except ImportError:
    print("Error: matplotlib and numpy required. Install with:")
    print("  pip install matplotlib numpy")
    sys.exit(1)


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def plot_core_utilization(telemetry: dict, output_dir: Path):
    utils = telemetry.get("core_utilizations", [])
    if not utils:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    cores = list(range(len(utils)))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(utils)))

    bars = ax.bar(cores, [u * 100 for u in utils], color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Core ID")
    ax.set_ylabel("Utilization (%)")
    ax.set_title("NPU Core Utilization")
    ax.set_ylim(0, 105)
    ax.set_xticks(cores)
    ax.axhline(y=np.mean(utils) * 100, color="red", linestyle="--", label=f"Average: {np.mean(utils)*100:.1f}%")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, utils):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val*100:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / "core_utilization.png", dpi=150)
    plt.close()
    print(f"  Generated: core_utilization.png")


def plot_latency_distribution(telemetry: dict, output_dir: Path):
    latency = telemetry.get("latency", {})
    if not latency:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    percentiles = ["min_ns", "p50_ns", "p90_ns", "p99_ns", "max_ns"]
    labels = ["Min", "P50", "P90", "P99", "Max"]
    values = [latency.get(p, 0) for p in percentiles]

    colors = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c", "#8e44ad"]
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Percentile")
    ax.set_ylabel("Latency (cycles)")
    ax.set_title("Task Latency Distribution")
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / "latency_distribution.png", dpi=150)
    plt.close()
    print(f"  Generated: latency_distribution.png")


def plot_system_summary(telemetry: dict, output_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Memory utilization gauge
    ax = axes[0, 0]
    mem_util = telemetry.get("memory_utilization_percent", 0)
    ax.barh(["Memory"], [mem_util], color="#3498db", edgecolor="black")
    ax.barh(["Memory"], [100 - mem_util], left=[mem_util], color="#ecf0f1", edgecolor="black")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Utilization (%)")
    ax.set_title("Memory Utilization")

    # DMA bandwidth
    ax = axes[0, 1]
    dma_util = telemetry.get("dma_bandwidth_utilization", 0) * 100
    ax.barh(["DMA"], [dma_util], color="#e74c3c", edgecolor="black")
    ax.barh(["DMA"], [100 - dma_util], left=[dma_util], color="#ecf0f1", edgecolor="black")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Bandwidth Utilization (%)")
    ax.set_title("DMA Bandwidth")

    # Scheduler efficiency
    ax = axes[1, 0]
    metrics = {
        "Total Cycles": telemetry.get("total_cycles", 0),
        "Tasks": telemetry.get("total_tasks", 0),
        "Avg Queue Depth": telemetry.get("average_queue_depth", 0),
    }
    y_pos = range(len(metrics))
    ax.barh(list(metrics.keys()), list(metrics.values()), color="#9b59b6", edgecolor="black")
    ax.set_title("Key Metrics")

    # Efficiency pie
    ax = axes[1, 1]
    efficiency = telemetry.get("scheduler_efficiency", 0)
    if efficiency > 0:
        ax.pie([efficiency, 1 - efficiency],
               labels=["Completed", "Overhead"],
               colors=["#2ecc71", "#e74c3c"],
               autopct="%1.1f%%", startangle=90)
    ax.set_title("Scheduler Efficiency")

    plt.suptitle("NPU Runtime - System Summary", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "system_summary.png", dpi=150)
    plt.close()
    print(f"  Generated: system_summary.png")


def plot_timeline(profile: dict, output_dir: Path):
    events = profile.get("traceEvents", [])
    if not events:
        return

    duration_events = [e for e in events if e.get("ph") == "X"]
    if not duration_events:
        return

    fig, ax = plt.subplots(figsize=(14, 6))

    category_colors = {
        "execution": "#3498db",
        "dma": "#e74c3c",
        "memory": "#2ecc71",
        "stall": "#f39c12",
        "scheduler": "#9b59b6",
    }

    max_tid = max(e.get("tid", 0) for e in duration_events)
    for event in duration_events:
        tid = event.get("tid", 0)
        ts = event.get("ts", 0)
        dur = event.get("dur", 0)
        cat = event.get("cat", "other")
        color = category_colors.get(cat, "#95a5a6")

        ax.barh(tid, dur, left=ts, height=0.6, color=color, edgecolor="black", linewidth=0.3)

    ax.set_xlabel("Cycle")
    ax.set_ylabel("Core ID")
    ax.set_title("Execution Timeline")
    ax.set_yticks(range(int(max_tid) + 1))
    ax.grid(axis="x", alpha=0.3)

    patches = [mpatches.Patch(color=c, label=l) for l, c in category_colors.items()]
    ax.legend(handles=patches, loc="upper right")

    plt.tight_layout()
    plt.savefig(output_dir / "execution_timeline.png", dpi=150)
    plt.close()
    print(f"  Generated: execution_timeline.png")


def main():
    parser = argparse.ArgumentParser(description="NPU Runtime Metrics Visualization")
    parser.add_argument("--telemetry", default="telemetry.json", help="Telemetry JSON file")
    parser.add_argument("--profile", default="profile.json", help="Profile JSON file")
    parser.add_argument("--output", default=".", help="Output directory for plots")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("NPU Runtime - Metrics Visualization")
    print("=" * 40)

    if Path(args.telemetry).exists():
        print(f"\nLoading telemetry: {args.telemetry}")
        telemetry = load_json(args.telemetry)
        plot_core_utilization(telemetry, output_dir)
        plot_latency_distribution(telemetry, output_dir)
        plot_system_summary(telemetry, output_dir)
    else:
        print(f"Warning: Telemetry file not found: {args.telemetry}")

    if Path(args.profile).exists():
        print(f"\nLoading profile: {args.profile}")
        profile = load_json(args.profile)
        plot_timeline(profile, output_dir)
    else:
        print(f"Warning: Profile file not found: {args.profile}")

    print(f"\nDone. Plots saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
