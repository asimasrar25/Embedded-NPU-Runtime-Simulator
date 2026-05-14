#include <gtest/gtest.h>
#include "memory/memory_arena.hpp"
#include "memory/tensor_allocator.hpp"
#include "memory/memory_profiler.hpp"
#include "core/tensor.hpp"

using namespace npu;

class MemoryArenaTest : public ::testing::Test {
protected:
    MemoryArena arena{MemoryRegion::SRAM, 4096, 64};
};

TEST_F(MemoryArenaTest, BasicAllocation) {
    auto result = arena.allocate(128, 1);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->offset, 0u);
    EXPECT_GE(result->size, 128u);
}

TEST_F(MemoryArenaTest, MultipleAllocations) {
    auto a1 = arena.allocate(128, 1);
    auto a2 = arena.allocate(256, 2);
    auto a3 = arena.allocate(64, 3);

    ASSERT_TRUE(a1.has_value());
    ASSERT_TRUE(a2.has_value());
    ASSERT_TRUE(a3.has_value());

    EXPECT_NE(a1->offset, a2->offset);
    EXPECT_NE(a2->offset, a3->offset);
}

TEST_F(MemoryArenaTest, AllocationFailsWhenFull) {
    auto a1 = arena.allocate(4096, 1);
    ASSERT_TRUE(a1.has_value());

    auto a2 = arena.allocate(64, 2);
    EXPECT_FALSE(a2.has_value());
}

TEST_F(MemoryArenaTest, Deallocation) {
    auto a1 = arena.allocate(128, 1);
    ASSERT_TRUE(a1.has_value());

    EXPECT_TRUE(arena.deallocate(a1->offset));
    EXPECT_EQ(arena.used_bytes(), 0u);
}

TEST_F(MemoryArenaTest, ReuseAfterFree) {
    auto a1 = arena.allocate(128, 1);
    ASSERT_TRUE(a1.has_value());
    size_t offset1 = a1->offset;

    arena.deallocate(offset1);
    auto a2 = arena.allocate(128, 2);
    ASSERT_TRUE(a2.has_value());
    EXPECT_EQ(a2->offset, offset1);
}

TEST_F(MemoryArenaTest, FirstFitPolicy) {
    (void)arena.allocate(128, 1, AllocationPolicy::FirstFit);
    auto a2 = arena.allocate(64, 2, AllocationPolicy::FirstFit);
    (void)arena.allocate(128, 3, AllocationPolicy::FirstFit);

    arena.deallocate(a2->offset);
    auto a4 = arena.allocate(64, 4, AllocationPolicy::FirstFit);
    ASSERT_TRUE(a4.has_value());
    EXPECT_EQ(a4->offset, a2->offset);
}

TEST_F(MemoryArenaTest, BestFitPolicy) {
    // Layout: [a1=512][a2=128][a3=256][a4=128] to prevent end-coalescing
    auto a1 = arena.allocate(512, 1);
    auto a2 = arena.allocate(128, 2);
    auto a3 = arena.allocate(256, 3);
    auto a4_block = arena.allocate(128, 4);

    arena.deallocate(a1->offset);   // free 512-byte block
    arena.deallocate(a3->offset);   // free 256-byte block (not coalesced with end)

    // Best fit for 192 (200 aligned to 64) should pick the 256-byte hole (tighter)
    auto result = arena.allocate(200, 5, AllocationPolicy::BestFit);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->offset, a3->offset);

    (void)a2;
    (void)a4_block;
}

TEST_F(MemoryArenaTest, FragmentationDetection) {
    auto a1 = arena.allocate(1024, 1);
    auto a2 = arena.allocate(1024, 2);
    auto a3 = arena.allocate(1024, 3);

    arena.deallocate(a1->offset);
    arena.deallocate(a3->offset);

    EXPECT_GT(arena.fragmentation_ratio(), 0.0);
    EXPECT_LE(arena.fragmentation_ratio(), 1.0);
}

TEST_F(MemoryArenaTest, Coalescing) {
    auto a1 = arena.allocate(128, 1);
    auto a2 = arena.allocate(128, 2);

    arena.deallocate(a1->offset);
    arena.deallocate(a2->offset);

    EXPECT_EQ(arena.fragment_count(), 1u);
}

TEST_F(MemoryArenaTest, PeakTracking) {
    auto a1 = arena.allocate(1024, 1);
    auto a2 = arena.allocate(1024, 2);
    size_t peak = arena.peak_bytes();

    arena.deallocate(a1->offset);
    EXPECT_EQ(arena.peak_bytes(), peak);
}

TEST_F(MemoryArenaTest, AlignmentEnforced) {
    auto result = arena.allocate(1, 1);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->size % 64, 0u);
}

class TensorAllocatorTest : public ::testing::Test {
protected:
    RuntimeConfig config{.sram_size_bytes = 8192, .dram_size_bytes = 65536, .cache_size_bytes = 2048};
    TensorAllocator allocator{config};
};

TEST_F(TensorAllocatorTest, AllocateSmallTensorInSRAM) {
    auto tensor = std::make_shared<Tensor>(1, "test", Shape{{4, 4}}, DataType::Float32);
    EXPECT_TRUE(allocator.allocate_tensor(tensor, MemoryRegion::SRAM));

    auto placement = allocator.get_placement(1);
    ASSERT_TRUE(placement.has_value());
    EXPECT_EQ(placement->region, MemoryRegion::SRAM);
}

TEST_F(TensorAllocatorTest, FallbackToDRAM) {
    auto big_tensor = std::make_shared<Tensor>(1, "big", Shape{{64, 64}}, DataType::Float32);
    EXPECT_TRUE(allocator.allocate_tensor(big_tensor, MemoryRegion::SRAM));

    auto placement = allocator.get_placement(1);
    ASSERT_TRUE(placement.has_value());
    EXPECT_EQ(placement->region, MemoryRegion::DRAM);
}

TEST_F(TensorAllocatorTest, DeallocateTensor) {
    auto tensor = std::make_shared<Tensor>(1, "test", Shape{{4, 4}}, DataType::Float32);
    (void)allocator.allocate_tensor(tensor);
    EXPECT_TRUE(allocator.deallocate_tensor(1));
    EXPECT_FALSE(allocator.get_placement(1).has_value());
}

TEST(MemoryProfilerTest, CaptureSnapshot) {
    RuntimeConfig config{.sram_size_bytes = 4096, .dram_size_bytes = 16384};
    TensorAllocator allocator(config);
    MemoryProfiler profiler;

    auto tensor = std::make_shared<Tensor>(1, "t", Shape{{4, 4}}, DataType::Float32);
    (void)allocator.allocate_tensor(tensor);

    profiler.capture(allocator, 100);
    EXPECT_EQ(profiler.snapshots().size(), 1u);
    EXPECT_EQ(profiler.snapshots()[0].cycle, 100u);
}
