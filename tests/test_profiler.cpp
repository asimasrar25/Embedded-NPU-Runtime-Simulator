#include <gtest/gtest.h>
#include "profiler/profiler.hpp"
#include "telemetry/metrics_collector.hpp"
#include "telemetry/telemetry_exporter.hpp"

using namespace npu;

TEST(ProfilerTest, RecordEvents) {
    Profiler profiler(true);
    profiler.record_task_dispatch(1, 0, 100, "task1");
    profiler.record_task_start(1, 0, 105, "task1");
    profiler.record_task_complete(1, 0, 105, 200, "task1");

    EXPECT_EQ(profiler.event_count(), 3u);
}

TEST(ProfilerTest, DisabledProfiler) {
    Profiler profiler(false);
    profiler.record_task_dispatch(1, 0, 100, "task1");
    EXPECT_EQ(profiler.event_count(), 0u);
}

TEST(ProfilerTest, ChromeTraceFormat) {
    Profiler profiler(true);
    profiler.record_task_complete(1, 0, 100, 200, "conv1");
    profiler.record_dma_transfer(1, 50, 80, 1024);

    auto trace = profiler.export_chrome_trace();
    EXPECT_TRUE(trace.contains("traceEvents"));
    EXPECT_EQ(trace["traceEvents"].size(), 2u);

    auto& event = trace["traceEvents"][0];
    EXPECT_EQ(event["name"], "conv1");
    EXPECT_EQ(event["ph"], "X");
    EXPECT_EQ(event["dur"], 100);
}

TEST(ProfilerTest, RecordDMA) {
    Profiler profiler(true);
    profiler.record_dma_transfer(42, 0, 100, 2048);

    auto trace = profiler.export_chrome_trace();
    auto& event = trace["traceEvents"][0];
    EXPECT_EQ(event["cat"], "dma");
    EXPECT_EQ(event["args"]["bytes"], 2048);
}

TEST(ProfilerTest, RecordMemory) {
    Profiler profiler(true);
    profiler.record_memory_alloc(1, 4096, MemoryRegion::SRAM, 50);

    EXPECT_EQ(profiler.event_count(), 1u);
}

TEST(ProfilerTest, RecordStall) {
    Profiler profiler(true);
    profiler.record_stall(2, 500, 30);

    auto trace = profiler.export_chrome_trace();
    EXPECT_EQ(trace["traceEvents"][0]["cat"], "stall");
}

TEST(MetricsCollectorTest, LatencyPercentiles) {
    MetricsCollector collector;
    for (int i = 1; i <= 100; ++i) {
        collector.record_task_latency(static_cast<double>(i));
    }

    auto stats = collector.compute_latency_stats();
    EXPECT_DOUBLE_EQ(stats.min_ns, 1.0);
    EXPECT_DOUBLE_EQ(stats.max_ns, 100.0);
    EXPECT_NEAR(stats.mean_ns, 50.5, 0.01);
    EXPECT_NEAR(stats.p50_ns, 50.5, 0.6);
    EXPECT_NEAR(stats.p90_ns, 90.1, 1.0);
    EXPECT_NEAR(stats.p99_ns, 99.01, 1.0);
}

TEST(MetricsCollectorTest, EmptyStats) {
    MetricsCollector collector;
    auto stats = collector.compute_latency_stats();
    EXPECT_DOUBLE_EQ(stats.min_ns, 0.0);
    EXPECT_DOUBLE_EQ(stats.mean_ns, 0.0);
}

TEST(MetricsCollectorTest, QueueDepth) {
    MetricsCollector collector;
    collector.record_queue_depth(4.0);
    collector.record_queue_depth(8.0);
    collector.record_queue_depth(6.0);

    EXPECT_NEAR(collector.average_queue_depth(), 6.0, 0.01);
}

TEST(TelemetryExporterTest, JSONExport) {
    TelemetryExporter exporter;
    auto json = exporter.to_json();
    EXPECT_TRUE(json.contains("total_cycles"));
    EXPECT_TRUE(json.contains("latency"));
    EXPECT_TRUE(json.contains("core_utilizations"));
}

TEST(TelemetryExporterTest, CSVExport) {
    TelemetryExporter exporter;
    auto csv = exporter.to_csv();
    EXPECT_TRUE(csv.find("metric,value") != std::string::npos);
    EXPECT_TRUE(csv.find("total_cycles") != std::string::npos);
}
