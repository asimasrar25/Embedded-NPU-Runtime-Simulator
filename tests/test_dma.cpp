#include <gtest/gtest.h>
#include "dma/dma_engine.hpp"

using namespace npu;

class DMATest : public ::testing::Test {
protected:
    RuntimeConfig config{
        .dma_bandwidth_bytes_per_cycle = 32,
        .dma_latency_cycles = 10,
        .dma_queue_depth = 8
    };
    DMAEngine engine{config};
};

TEST_F(DMATest, SubmitTransfer) {
    TransferDescriptor desc{
        .src_region = MemoryRegion::DRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 0,
        .size = 1024
    };

    auto id = engine.submit_transfer(desc);
    EXPECT_EQ(id, 1u);
    EXPECT_EQ(engine.total_submitted(), 1u);
}

TEST_F(DMATest, TransferCompletion) {
    TransferDescriptor desc{
        .src_region = MemoryRegion::DRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 0,
        .size = 320
    };

    engine.submit_transfer(desc);

    // Tick until completion: latency(10) + size/bw(10) + cross-region(10) = 30
    for (int i = 0; i < 50; ++i) {
        engine.tick(1);
    }

    EXPECT_EQ(engine.total_completed(), 1u);
    EXPECT_EQ(engine.total_bytes_transferred(), 320u);
}

TEST_F(DMATest, AsyncTransfer) {
    bool completed = false;
    TransferDescriptor desc{
        .src_region = MemoryRegion::SRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 1024,
        .size = 64,
        .completion_callback = [&completed](const TransferDescriptor&) { completed = true; }
    };

    engine.submit_transfer(desc);
    EXPECT_FALSE(completed);

    for (int i = 0; i < 100; ++i) {
        engine.tick(1);
        if (completed) break;
    }
    EXPECT_TRUE(completed);
}

TEST_F(DMATest, TransferCancellation) {
    TransferDescriptor desc{
        .src_region = MemoryRegion::DRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 0,
        .size = 10000
    };

    auto id = engine.submit_transfer(desc);
    engine.tick(1);  // Start the transfer

    EXPECT_TRUE(engine.cancel_transfer(id));
    EXPECT_EQ(engine.total_cancelled(), 1u);
}

TEST_F(DMATest, QueueSaturation) {
    for (size_t i = 0; i < 8; ++i) {
        TransferDescriptor desc{
            .src_region = MemoryRegion::DRAM,
            .src_offset = i * 1024,
            .dst_region = MemoryRegion::SRAM,
            .dst_offset = i * 1024,
            .size = 512
        };
        engine.submit_transfer(desc);
    }

    TransferDescriptor overflow{
        .src_region = MemoryRegion::DRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 0,
        .size = 64
    };

    EXPECT_THROW(engine.submit_transfer(overflow), DMAError);
}

TEST_F(DMATest, PriorityOrdering) {
    TransferDescriptor low{
        .src_region = MemoryRegion::DRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 0,
        .size = 64,
        .priority = TransferPriority::Low
    };

    TransferDescriptor high{
        .src_region = MemoryRegion::DRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 512,
        .size = 64,
        .priority = TransferPriority::Critical
    };

    engine.submit_transfer(low);
    engine.submit_transfer(high);

    // Tick to process - high priority should complete first
    for (int i = 0; i < 200; ++i) {
        engine.tick(1);
    }

    EXPECT_EQ(engine.total_completed(), 2u);
    auto& completed = engine.completed_transfers();
    ASSERT_GE(completed.size(), 2u);
    EXPECT_EQ(completed[0].priority, TransferPriority::Critical);
}

TEST_F(DMATest, InterruptCallback) {
    uint64_t received_id = 0;
    engine.interrupt_controller().register_handler([&received_id](uint64_t id) {
        received_id = id;
    });

    TransferDescriptor desc{
        .src_region = MemoryRegion::SRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 256,
        .size = 64
    };

    auto id = engine.submit_transfer(desc);
    for (int i = 0; i < 100; ++i) {
        engine.tick(1);
    }

    EXPECT_EQ(received_id, id);
}

TEST_F(DMATest, BandwidthUtilization) {
    TransferDescriptor desc{
        .src_region = MemoryRegion::SRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 1024,
        .size = 1024
    };

    engine.submit_transfer(desc);
    for (int i = 0; i < 200; ++i) {
        engine.tick(1);
    }

    EXPECT_GT(engine.bandwidth_utilization(), 0.0);
    EXPECT_LE(engine.bandwidth_utilization(), 1.0);
}

TEST_F(DMATest, IdleState) {
    EXPECT_TRUE(engine.is_idle());

    TransferDescriptor desc{
        .src_region = MemoryRegion::SRAM,
        .src_offset = 0,
        .dst_region = MemoryRegion::SRAM,
        .dst_offset = 256,
        .size = 64
    };
    engine.submit_transfer(desc);
    EXPECT_FALSE(engine.is_idle());
}
