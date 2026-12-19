// Copyright 2026 The Cobalt Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "media/starboard/starboard_memory_allocator.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <vector>

#include "base/test/gtest_util.h"
#include "build/build_config.h"
#include "media/base/decoder_buffer.h"
#include "media/base/demuxer_stream.h"
#include "media/starboard/decoder_buffer_allocator.h"
#include "media/starboard/media_pool_direct_map.h"
#include "starboard/common/bidirectional_fit_reuse_allocator.h"
#include "starboard/common/embedded_metadata_reuse_allocator_base.h"
#include "starboard/common/external_metadata_reuse_allocator_base.h"
#include "testing/gtest/include/gtest/gtest.h"

namespace media {
namespace {

// The media pool's allocation increment on Android.
constexpr size_t kPoolIncrement = 4 * 1024 * 1024;

class StarboardMemoryAllocatorTest : public ::testing::TestWithParam<bool> {
 protected:
  StarboardMemoryAllocatorTest() : allocator_(GetParam(), GetParam()) {}
  StarboardMemoryAllocator allocator_;
};

TEST_P(StarboardMemoryAllocatorTest, AllocateAndFree) {
  void* p = allocator_.Allocate(1024);
  EXPECT_NE(p, nullptr);
  // Write to the memory to ensure it's valid.
  memset(p, 0xAB, 1024);
  allocator_.Free(p);
}

TEST_P(StarboardMemoryAllocatorTest, AllocateZeroSize) {
  void* p = allocator_.Allocate(0);
  // Allocate(0) can return a nullptr or a unique non-null pointer.
  // In either case, it should be possible to free it.
  if (p) {
    allocator_.Free(p);
  }
}

TEST_P(StarboardMemoryAllocatorTest, AllocateWithAlignment) {
  const size_t alignment = 256;
  void* p = allocator_.Allocate(1024, alignment);
  EXPECT_NE(p, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % alignment, 0U);
  allocator_.Free(p);
}

TEST_P(StarboardMemoryAllocatorTest, AllocateWithZeroAlignment) {
  const size_t alignment = 0;
  void* p = allocator_.Allocate(1024, alignment);
  EXPECT_NE(p, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % sizeof(void*), 0U);
  allocator_.Free(p);
}

TEST_P(StarboardMemoryAllocatorTest, GetCapacityAndAllocatedShouldBeZero) {
  EXPECT_EQ(allocator_.GetCapacity(), 0U);
  EXPECT_EQ(allocator_.GetAllocated(), 0U);
  void* p = allocator_.Allocate(1024);
  EXPECT_NE(p, nullptr);
  // Should still be zero as this allocator doesn't track allocations.
  EXPECT_EQ(allocator_.GetCapacity(), 0U);
  EXPECT_EQ(allocator_.GetAllocated(), 0U);
  allocator_.Free(p);
}

INSTANTIATE_TEST_SUITE_P(EnableDecommit,
                         StarboardMemoryAllocatorTest,
                         ::testing::Bool());

TEST(StarboardMemoryAllocatorDecommitSpecificTest,
     AllocateForAlignmentUpdatesSizeWhenDecommitEnabled) {
  // These check the posix_memalign() path, which keeps the exact size.
  MediaPoolDirectMap::SetEnabledForTesting(false);
  StarboardMemoryAllocator allocator(/*enable_decommit=*/true,
                                     /*enable_page_alignment=*/true);

  const size_t page_size = sysconf(_SC_PAGESIZE);
  const size_t initial_size = page_size / 2;  // A size smaller than page size

  size_t size = initial_size;
  size_t alignment = 1;
  void* ptr = allocator.AllocateForAlignment(&size, alignment);

  EXPECT_NE(ptr, nullptr);
  EXPECT_EQ(size, page_size);  // Should be aligned up to page size

  allocator.Free(ptr);
  MediaPoolDirectMap::SetEnabledForTesting(std::nullopt);
}

TEST(StarboardMemoryAllocatorDecommitSpecificTest,
     AllocateForAlignmentDoesNotUpdateSizeWhenDecommitDisabled) {
  // These check the posix_memalign() path, which keeps the exact size.
  MediaPoolDirectMap::SetEnabledForTesting(false);
  StarboardMemoryAllocator allocator(/*enable_decommit=*/false,
                                     /*enable_page_alignment=*/false);

  const size_t page_size = sysconf(_SC_PAGESIZE);
  const size_t initial_size = page_size / 2;

  size_t size = initial_size;
  size_t alignment = 1;
  void* ptr = allocator.AllocateForAlignment(&size, alignment);

  EXPECT_NE(ptr, nullptr);
  EXPECT_EQ(size, initial_size);  // Should remain unchanged

  allocator.Free(ptr);
  MediaPoolDirectMap::SetEnabledForTesting(std::nullopt);
}

TEST(StarboardMemoryAllocatorContiguityTest,
     CanAllocateContiguouslyIsTrueWithoutSoftFail) {
  MediaPoolDirectMap::SetEnabledForTesting(false);
  StarboardMemoryAllocator allocator(/*enable_decommit=*/false,
                                     /*enable_page_alignment=*/false);
  EXPECT_TRUE(allocator.CanAllocateContiguously());
  MediaPoolDirectMap::SetEnabledForTesting(std::nullopt);
}

class StarboardMemoryAllocatorSoftFailTest : public ::testing::Test {
 protected:
  static constexpr size_t kMaxBucketedSize = 983040;

  void SetUp() override { MediaPoolDirectMap::SetEnabledForTesting(true); }
  void TearDown() override {
    MediaPoolDirectMap::SetMapFailAboveForTesting(std::nullopt);
    MediaPoolDirectMap::SetMapFailForTesting(false);
    MediaPoolDirectMap::SetEnabledForTesting(std::nullopt);
    DecoderBufferAllocator::SetReleaseIdleBlocksForTesting(std::nullopt);
    DecoderBufferAllocator::SetAppConcealed(false);
  }
};

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       CanAllocateContiguouslyIsFalseUnderSoftFail) {
  StarboardMemoryAllocator allocator(/*enable_decommit=*/false,
                                     /*enable_page_alignment=*/false);
  EXPECT_FALSE(allocator.CanAllocateContiguously());
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       SmallAndLargeBlocksBothRouteThroughMediaPoolDirectMap) {
  StarboardMemoryAllocator allocator(/*enable_decommit=*/false,
                                     /*enable_page_alignment=*/false,
                                     /*max_step_size=*/kPoolIncrement);
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));

  // Unrestricted MediaPoolDirectMap: a 64 KiB request steps up to the largest
  // mid-size block (2 MiB) so a degraded pool doesn't map one block per frame.
  size_t small_stepped_size = 64 * 1024;
  void* small_stepped_ptr =
      allocator.AllocateForAlignment(&small_stepped_size, 1);
  ASSERT_NE(small_stepped_ptr, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(small_stepped_ptr) % page_size, 0u);
  EXPECT_EQ(small_stepped_size, size_t{2} << 20);
  memset(small_stepped_ptr, 0x11, 4096);
  EXPECT_EQ(static_cast<const uint8_t*>(small_stepped_ptr)[0], 0x11);
  static_cast<uint8_t*>(small_stepped_ptr)[small_stepped_size - 1] = 0x12;
  EXPECT_EQ(
      static_cast<const uint8_t*>(small_stepped_ptr)[small_stepped_size - 1],
      0x12);
  EXPECT_TRUE(MediaPoolDirectMap::Unmap(small_stepped_ptr));

  // A 4 MiB request exceeds all step-down sizes and maps 4 MiB directly.
  size_t large_size = 4 * 1024 * 1024;
  void* large_ptr = allocator.AllocateForAlignment(&large_size, page_size);
  ASSERT_NE(large_ptr, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(large_ptr) % page_size, 0u);
  EXPECT_EQ(large_size, 4u * 1024 * 1024);
  memset(large_ptr, 0x22, 4096);
  EXPECT_EQ(static_cast<const uint8_t*>(large_ptr)[0], 0x22);
  EXPECT_TRUE(MediaPoolDirectMap::Unmap(large_ptr));
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       StepDownSelectsLargestFittingMidSizeBlock) {
  StarboardMemoryAllocator allocator(/*enable_decommit=*/false,
                                     /*enable_page_alignment=*/false,
                                     /*max_step_size=*/kPoolIncrement);
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));

  // Ceiling at 1 MiB: 2 MiB fails, 1 MiB succeeds.
  MediaPoolDirectMap::SetMapFailAboveForTesting(size_t{1} << 20);
  size_t size_1m = 64 * 1024;
  void* ptr_1m = allocator.AllocateForAlignment(&size_1m, 1);
  ASSERT_NE(ptr_1m, nullptr);
  EXPECT_EQ(size_1m, size_t{1} << 20);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr_1m) % page_size, 0u);
  static_cast<uint8_t*>(ptr_1m)[size_1m - 1] = 0xA1;
  EXPECT_EQ(static_cast<const uint8_t*>(ptr_1m)[size_1m - 1], 0xA1);
  EXPECT_TRUE(MediaPoolDirectMap::Unmap(ptr_1m));

  // Ceiling at 512 KiB: 2 MiB and 1 MiB fail, 512 KiB succeeds.
  MediaPoolDirectMap::SetMapFailAboveForTesting(size_t{512} << 10);
  size_t size_512k = 64 * 1024;
  void* ptr_512k = allocator.AllocateForAlignment(&size_512k, 1);
  ASSERT_NE(ptr_512k, nullptr);
  EXPECT_EQ(size_512k, size_t{512} << 10);
  EXPECT_TRUE(MediaPoolDirectMap::Unmap(ptr_512k));

  // Ceiling at 256 KiB: all step-down sizes fail; falls back to the exact
  // requested 64 KiB (page-aligned).
  MediaPoolDirectMap::SetMapFailAboveForTesting(size_t{256} << 10);
  size_t size_64k = 64 * 1024;
  void* ptr_64k = allocator.AllocateForAlignment(&size_64k, 1);
  ASSERT_NE(ptr_64k, nullptr);
  EXPECT_EQ(size_64k, ((64u * 1024 + page_size - 1) / page_size) * page_size);
  EXPECT_TRUE(MediaPoolDirectMap::Unmap(ptr_64k));

  // Unaligned request under 256 KiB ceiling rounds up to a whole page.
  size_t unaligned_size = 64 * 1024 + 1;
  const size_t expected_rounded =
      ((unaligned_size + page_size - 1) / page_size) * page_size;
  void* ptr_unaligned = allocator.AllocateForAlignment(&unaligned_size, 1);
  ASSERT_NE(ptr_unaligned, nullptr);
  EXPECT_EQ(unaligned_size, expected_rounded);
  EXPECT_TRUE(MediaPoolDirectMap::Unmap(ptr_unaligned));

  // Request of 1.5 MiB with ceiling at 1.6 MiB: 2 MiB fails, 1 MiB and 512 KiB
  // are skipped because they are <= *size, and MediaPoolDirectMap(1.5 MiB)
  // succeeds.
  MediaPoolDirectMap::SetMapFailAboveForTesting(1600 * 1024);
  size_t size_1500k = 1500 * 1024;
  const size_t expected_1500k =
      ((size_1500k + page_size - 1) / page_size) * page_size;
  void* ptr_1500k = allocator.AllocateForAlignment(&size_1500k, 1);
  ASSERT_NE(ptr_1500k, nullptr);
  EXPECT_EQ(size_1500k, expected_1500k);
  EXPECT_TRUE(MediaPoolDirectMap::Unmap(ptr_1500k));
}

TEST_F(StarboardMemoryAllocatorSoftFailTest, StepUpNeverExceedsMaxStepSize) {
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));

  // A pool growing in 1 MiB units never gets a 2 MiB step.
  StarboardMemoryAllocator one_mib(/*enable_decommit=*/false,
                                   /*enable_page_alignment=*/false,
                                   /*max_step_size=*/size_t{1} << 20);
  size_t size = 64 * 1024;
  void* p = one_mib.AllocateForAlignment(&size, 1);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(size, size_t{1} << 20);
  one_mib.Free(p);

  // Without a step size, the block is the page-rounded request.
  StarboardMemoryAllocator exact(/*enable_decommit=*/false,
                                 /*enable_page_alignment=*/false);
  size = 64 * 1024 + 1;
  p = exact.AllocateForAlignment(&size, 1);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(size, ((64u * 1024 + 1 + page_size - 1) / page_size) * page_size);
  exact.Free(p);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       FreeUnmapsDirectBlocksWithSoftFailAlone) {
  StarboardMemoryAllocator allocator(/*enable_decommit=*/true,
                                     /*enable_page_alignment=*/true,
                                     /*max_step_size=*/kPoolIncrement);
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));

  // A 64 KiB request steps up to a 2 MiB block; 4 MiB maps as is.
  for (size_t req : {size_t{64 * 1024}, size_t{4 * 1024 * 1024}}) {
    size_t size = req;
    void* ptr = allocator.AllocateForAlignment(&size, 1);
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(size, std::max(req, size_t{2} << 20));
    EXPECT_EQ(msync(ptr, page_size, MS_ASYNC), 0);

    allocator.Free(ptr);

    // Both the user range and its guard pages must be unmapped.
    errno = 0;
    EXPECT_EQ(
        msync(static_cast<uint8_t*>(ptr) - page_size, page_size, MS_ASYNC), -1);
    EXPECT_EQ(errno, ENOMEM);
    errno = 0;
    EXPECT_EQ(msync(ptr, page_size, MS_ASYNC), -1);
    EXPECT_EQ(errno, ENOMEM);
    errno = 0;
    EXPECT_EQ(msync(static_cast<uint8_t*>(ptr) + size, page_size, MS_ASYNC),
              -1);
    EXPECT_EQ(errno, ENOMEM);
    EXPECT_FALSE(MediaPoolDirectMap::Unmap(ptr));
  }

  // Also test freeing a non-stepped exact small block (ceiling 256 KiB).
  MediaPoolDirectMap::SetMapFailAboveForTesting(size_t{256} << 10);
  size_t exact_small = 64 * 1024;
  void* small_ptr = allocator.AllocateForAlignment(&exact_small, 1);
  ASSERT_NE(small_ptr, nullptr);
  EXPECT_EQ(exact_small, 64u * 1024);
  allocator.Free(small_ptr);
  EXPECT_FALSE(MediaPoolDirectMap::Unmap(small_ptr));
  MediaPoolDirectMap::SetMapFailAboveForTesting(std::nullopt);

  // Foreign / non-direct pointers still fall through to free().
  void* heap_ptr = malloc(256);
  ASSERT_NE(heap_ptr, nullptr);
  allocator.Free(heap_ptr);

  size_t over_size = 64 * 1024;
  void* overaligned = allocator.AllocateForAlignment(&over_size, 4 * page_size);
  ASSERT_NE(overaligned, nullptr);
  EXPECT_FALSE(MediaPoolDirectMap::Unmap(overaligned));
  allocator.Free(overaligned);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       MediaPoolDirectMapFailureReturnsNullptrForBothSmallAndLarge) {
  {
    MediaPoolDirectMap::SetMapFailForTesting(true);

    // With step-ups enabled, every step fails too.
    StarboardMemoryAllocator allocator(/*enable_decommit=*/false,
                                       /*enable_page_alignment=*/false,
                                       /*max_step_size=*/kPoolIncrement);
    const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));

    size_t small_size = 64 * 1024;
    EXPECT_EQ(allocator.AllocateForAlignment(&small_size, 1), nullptr);

    size_t limit_size = kMaxBucketedSize;
    EXPECT_EQ(allocator.AllocateForAlignment(&limit_size, 1), nullptr);

    size_t boundary_size = kMaxBucketedSize + 1;
    EXPECT_EQ(allocator.AllocateForAlignment(&boundary_size, 1), nullptr);

    size_t large_size = 4 * 1024 * 1024;
    EXPECT_EQ(allocator.AllocateForAlignment(&large_size, page_size), nullptr);
  }
}

TEST_F(
    StarboardMemoryAllocatorSoftFailTest,
    ReuseAllocatorRetryStepsDownThroughMediaPoolDirectMapWhenIncrementFails) {
  constexpr size_t kInitialCapacity = 4 * 1024 * 1024;
  constexpr size_t kSmallThreshold = 512;
  constexpr size_t kAllocationIncrement = 4 * 1024 * 1024;
  constexpr size_t kSmallRequest = 64 * 1024;

  const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();
  {
    StarboardMemoryAllocator fallback(/*enable_decommit=*/false,
                                      /*enable_page_alignment=*/false,
                                      /*max_step_size=*/kPoolIncrement);
    starboard::BidirectionalFitReuseAllocator<
        starboard::EmbeddedMetadataReuseAllocatorBase>
        pool(&fallback, kInitialCapacity, kSmallThreshold,
             kAllocationIncrement);
    ASSERT_EQ(pool.GetCapacity(), kInitialCapacity);
    ASSERT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 1);

    // Fill almost the entire initial 4 MiB block so the next 64 KiB allocation
    // triggers ExpandToFit().
    void* filler = pool.Allocate(kInitialCapacity - 1024);
    ASSERT_NE(filler, nullptr);

    // With a 1 MiB ceiling, the 4 MiB increment fails and ExpandToFit's retry
    // (~64 KiB + metadata) steps down to a 1 MiB MediaPoolDirectMap block.
    MediaPoolDirectMap::SetMapFailAboveForTesting(size_t{1} << 20);
    void* small = pool.Allocate(kSmallRequest);
    ASSERT_NE(small, nullptr);
    memset(small, 0xC7, kSmallRequest);
    EXPECT_EQ(static_cast<const uint8_t*>(small)[0], 0xC7);
    EXPECT_EQ(static_cast<const uint8_t*>(small)[kSmallRequest - 1], 0xC7);
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 2);
    EXPECT_EQ(pool.GetCapacity() - kInitialCapacity, size_t{1} << 20);

    // Exhaust the 1 MiB stepped block, then drop the ceiling below 512 KiB so
    // all step-down sizes fail and the retry maps only the page-rounded
    // request size.
    void* small_filler =
        pool.Allocate((size_t{1} << 20) - kSmallRequest - 1024);
    ASSERT_NE(small_filler, nullptr);
    const size_t cap_before_tiny = pool.GetCapacity();

    MediaPoolDirectMap::SetMapFailAboveForTesting(256 * 1024);
    void* tiny_retry = pool.Allocate(kSmallRequest);
    ASSERT_NE(tiny_retry, nullptr);
    memset(tiny_retry, 0x3A, kSmallRequest);
    EXPECT_EQ(static_cast<const uint8_t*>(tiny_retry)[kSmallRequest - 1], 0x3A);
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 3);
    const size_t tiny_growth = pool.GetCapacity() - cap_before_tiny;
    EXPECT_GE(tiny_growth, kSmallRequest);
    EXPECT_LT(tiny_growth, 256u * 1024);

    EXPECT_TRUE(pool.TryFree(tiny_retry));
    EXPECT_TRUE(pool.TryFree(small_filler));
    EXPECT_TRUE(pool.TryFree(small));
    EXPECT_TRUE(pool.TryFree(filler));
    EXPECT_EQ(pool.GetAllocated(), 0u);
  }
  // All three MediaPoolDirectMap blocks were unmapped when `pool` was
  // destroyed.
  EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       ExpandToFitSkipsTopUpBlockWhenSoftFailEnabled) {
  constexpr size_t kInitialCapacity = 4 * 1024 * 1024;
  constexpr size_t kSmallThreshold = 512;
  constexpr size_t kAllocationIncrement = 4 * 1024 * 1024;
  constexpr size_t kLeaveFreeTarget = 512 * 1024;
  constexpr size_t kRequest = 640 * 1024;

  const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();
  {
    StarboardMemoryAllocator fallback(/*enable_decommit=*/false,
                                      /*enable_page_alignment=*/false,
                                      /*max_step_size=*/kPoolIncrement);
    ASSERT_FALSE(fallback.CanAllocateContiguously());

    starboard::BidirectionalFitReuseAllocator<
        starboard::EmbeddedMetadataReuseAllocatorBase>
        pool(&fallback, kInitialCapacity, kSmallThreshold,
             kAllocationIncrement);
    ASSERT_EQ(pool.GetCapacity(), kInitialCapacity);
    ASSERT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 1);

    // Leave a substantial (~512 KiB) free block at the end of `pool`, so
    // `free_blocks_` is non-empty. A top-up allocation for `kRequest` (640 KiB)
    // would only need ~128 KiB, which is well below the 512 KiB ceiling below.
    void* filler = pool.Allocate(kInitialCapacity - kLeaveFreeTarget);
    ASSERT_NE(filler, nullptr);
    const size_t remaining_free = pool.GetCapacity() - pool.GetAllocated();
    ASSERT_GT(remaining_free, 256u * 1024);
    ASSERT_LT(remaining_free, kRequest);

    // Fail both 4 MiB increment and 640 KiB request, while allowing blocks up
    // to 512 KiB. If ExpandToFit attempted its third "top-up" step
    // (~128 KiB <= 512 KiB), MediaPoolDirectMap would succeed and strand an
    // extra block.
    MediaPoolDirectMap::SetMapFailAboveForTesting(512 * 1024);
    EXPECT_EQ(pool.Allocate(kRequest), nullptr);
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 1);
    EXPECT_EQ(pool.GetCapacity(), kInitialCapacity);

    EXPECT_TRUE(pool.TryFree(filler));
    EXPECT_EQ(pool.GetAllocated(), 0u);
  }
  EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks);
}

TEST_F(
    StarboardMemoryAllocatorSoftFailTest,
    DecoderBufferAllocatorTryAllocateReturnsInvalidHandleWhenMediaPoolDirectMapFails) {
  MediaPoolDirectMap::SetMapFailForTesting(true);
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/true,
                                   /*initial_capacity=*/0,
                                   /*allocation_unit=*/4 * 1024 * 1024);

  auto handle = allocator.TryAllocate(DemuxerStream::VIDEO, 64 * 1024);
  EXPECT_EQ(handle, DecoderBuffer::Allocator::kInvalidHandle);
}

TEST_F(
    StarboardMemoryAllocatorSoftFailTest,
    DecoderBufferAllocatorNonZeroInitialCapacityTryAllocateWhenMediaPoolDirectMapFails) {
  // Start with a live 4 MiB pool, exhaust it, then make MediaPoolDirectMap
  // always fail.
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/true,
                                   /*initial_capacity=*/4 * 1024 * 1024,
                                   /*allocation_unit=*/4 * 1024 * 1024);
  constexpr size_t kFillSize = 4 * 1024 * 1024 - 1024;
  auto filler = allocator.TryAllocate(DemuxerStream::VIDEO, kFillSize);
  ASSERT_NE(filler, DecoderBuffer::Allocator::kInvalidHandle);

  MediaPoolDirectMap::SetMapFailForTesting(true);
  auto failed = allocator.TryAllocate(DemuxerStream::VIDEO, 64 * 1024);
  EXPECT_EQ(failed, DecoderBuffer::Allocator::kInvalidHandle);

  allocator.Free(DemuxerStream::VIDEO, filler, kFillSize);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       FailedTryAllocateReleasesIdleOnDemandPool) {
  const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/true,
                                   /*initial_capacity=*/kPoolIncrement,
                                   /*allocation_unit=*/kPoolIncrement);
  // The pool's initial block maps, but the larger frame can't, so no handle
  // comes back and nothing would ever free the initial block.
  MediaPoolDirectMap::SetMapFailAboveForTesting(kPoolIncrement);
  EXPECT_EQ(allocator.TryAllocate(DemuxerStream::VIDEO, 2 * kPoolIncrement),
            DecoderBuffer::Allocator::kInvalidHandle);
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 0u);
  EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       HeadroomCountsFreeSpaceWithoutAllocating) {
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/false,
                                   /*initial_capacity=*/kPoolIncrement,
                                   /*allocation_unit=*/kPoolIncrement);
  constexpr size_t kLive = 1024 * 1024;
  auto live = allocator.TryAllocate(DemuxerStream::VIDEO, kLive);
  ASSERT_NE(live, DecoderBuffer::Allocator::kInvalidHandle);
  const size_t allocated = allocator.GetAllocatedMemory();
  const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();

  // About 3 MiB of the 4 MiB block is free: 2 MiB fits without growing, and
  // nothing is allocated from the pool to find out.
  MediaPoolDirectMap::SetMapFailForTesting(true);
  EXPECT_TRUE(allocator.TryEnsureHeadroom(2 * 1024 * 1024));
  EXPECT_EQ(allocator.GetAllocatedMemory(), allocated);
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), kPoolIncrement);
  // 4 MiB would need another block, which can't be mapped.
  EXPECT_FALSE(allocator.TryEnsureHeadroom(kPoolIncrement));
  EXPECT_EQ(allocator.GetAllocatedMemory(), allocated);
  EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks);
  MediaPoolDirectMap::SetMapFailForTesting(false);

  allocator.Free(DemuxerStream::VIDEO, live, kLive);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest, HeadroomCountsSmallFreeHoles) {
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/false,
                                   /*initial_capacity=*/kPoolIncrement,
                                   /*allocation_unit=*/kPoolIncrement);
  // Fill the block with 256 KiB frames, then free every other one: the free
  // space is 2 MiB, in holes no larger than 256 KiB.
  constexpr size_t kFrame = 256 * 1024 - 64;
  constexpr int kFrames = 16;
  DecoderBuffer::Allocator::Handle frames[kFrames];
  for (auto& frame : frames) {
    frame = allocator.TryAllocate(DemuxerStream::VIDEO, kFrame);
    ASSERT_NE(frame, DecoderBuffer::Allocator::kInvalidHandle);
  }
  for (int i = 0; i < kFrames; i += 2) {
    allocator.Free(DemuxerStream::VIDEO, frames[i], kFrame);
  }
  MediaPoolDirectMap::SetMapFailForTesting(true);
  EXPECT_TRUE(allocator.TryEnsureHeadroom(1024 * 1024));
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), kPoolIncrement);
  MediaPoolDirectMap::SetMapFailForTesting(false);
  for (int i = 1; i < kFrames; i += 2) {
    allocator.Free(DemuxerStream::VIDEO, frames[i], kFrame);
  }
}

TEST_F(StarboardMemoryAllocatorSoftFailTest, HeadroomGrowsOnlyForShortfall) {
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/false,
                                   /*initial_capacity=*/kPoolIncrement,
                                   /*allocation_unit=*/kPoolIncrement);
  constexpr size_t kLive = kPoolIncrement - 512 * 1024;
  auto live = allocator.TryAllocate(DemuxerStream::VIDEO, kLive);
  ASSERT_NE(live, DecoderBuffer::Allocator::kInvalidHandle);
  const size_t allocated = allocator.GetAllocatedMemory();

  // About 512 KiB is free, so 1 MiB of headroom needs one more block.
  EXPECT_TRUE(allocator.TryEnsureHeadroom(1024 * 1024));
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 2 * kPoolIncrement);
  // Asking again needs nothing new.
  EXPECT_TRUE(allocator.TryEnsureHeadroom(1024 * 1024));
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 2 * kPoolIncrement);
  // 9 MiB grows block by block until it fits.
  EXPECT_TRUE(allocator.TryEnsureHeadroom(9 * 1024 * 1024));
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 4 * kPoolIncrement);
  EXPECT_EQ(allocator.GetAllocatedMemory(), allocated);

  allocator.Free(DemuxerStream::VIDEO, live, kLive);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest, HeadroomStepsDownToSmallerBlocks) {
  // When the largest hole is smaller than the pool's 4 MiB increment, the
  // headroom check grows the pool with smaller blocks instead of failing.
  for (size_t ceiling : {size_t{2} << 20, size_t{1} << 20, size_t{512} << 10}) {
    DecoderBufferAllocator allocator(
        /*is_memory_pool_allocated_on_demand=*/false,
        /*initial_capacity=*/kPoolIncrement,
        /*allocation_unit=*/kPoolIncrement);
    constexpr size_t kLive = kPoolIncrement - 1024;
    auto live = allocator.TryAllocate(DemuxerStream::VIDEO, kLive);
    ASSERT_NE(live, DecoderBuffer::Allocator::kInvalidHandle);
    const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();

    MediaPoolDirectMap::SetMapFailAboveForTesting(ceiling);
    constexpr size_t kNeeded = 3 * 1024 * 1024;
    EXPECT_TRUE(allocator.TryEnsureHeadroom(kNeeded)) << ceiling;
    // About 1 KiB was free, so this takes ceil(3 MiB / ceiling) blocks.
    const size_t blocks = (kNeeded + ceiling - 1) / ceiling;
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting() - base_blocks, blocks)
        << ceiling;
    EXPECT_EQ(allocator.GetCurrentMemoryCapacity(),
              kPoolIncrement + blocks * ceiling)
        << ceiling;
    MediaPoolDirectMap::SetMapFailAboveForTesting(std::nullopt);

    allocator.Free(DemuxerStream::VIDEO, live, kLive);
  }

  // Below 512 KiB, the last try is a block of exactly the shortfall.
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/false,
                                   /*initial_capacity=*/kPoolIncrement,
                                   /*allocation_unit=*/kPoolIncrement);
  constexpr size_t kLive = kPoolIncrement - 1024;
  auto live = allocator.TryAllocate(DemuxerStream::VIDEO, kLive);
  ASSERT_NE(live, DecoderBuffer::Allocator::kInvalidHandle);
  const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();
  MediaPoolDirectMap::SetMapFailAboveForTesting(size_t{256} << 10);
  constexpr size_t kNeeded = 200 * 1024;
  EXPECT_TRUE(allocator.TryEnsureHeadroom(kNeeded));
  EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting() - base_blocks, 1u);
  const size_t grown = allocator.GetCurrentMemoryCapacity() - kPoolIncrement;
  EXPECT_GE(grown, kNeeded - 1024);
  EXPECT_LE(grown, kNeeded);
  MediaPoolDirectMap::SetMapFailAboveForTesting(std::nullopt);
  allocator.Free(DemuxerStream::VIDEO, live, kLive);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       HeadroomStepsDownWithExternalMetadata) {
  StarboardMemoryAllocator fallback(/*enable_decommit=*/false,
                                    /*enable_page_alignment=*/false,
                                    /*max_step_size=*/kPoolIncrement);
  starboard::BidirectionalFitReuseAllocator<
      starboard::ExternalMetadataReuseAllocatorBase>
      pool(&fallback, kPoolIncrement, /*small_allocation_threshold=*/512,
           kPoolIncrement);
  void* live = pool.Allocate(kPoolIncrement - 1024);
  ASSERT_NE(live, nullptr);

  MediaPoolDirectMap::SetMapFailAboveForTesting(size_t{1} << 20);
  EXPECT_TRUE(pool.EnsureHeadroom(3 * 1024 * 1024));
  EXPECT_EQ(pool.GetCapacity(), kPoolIncrement + 3 * 1024 * 1024);
  // Without any mapping, more than the pool has free fails.
  MediaPoolDirectMap::SetMapFailForTesting(true);
  EXPECT_FALSE(pool.EnsureHeadroom(4 * 1024 * 1024));
  EXPECT_EQ(pool.GetCapacity(), kPoolIncrement + 3 * 1024 * 1024);
  MediaPoolDirectMap::SetMapFailForTesting(false);
  MediaPoolDirectMap::SetMapFailAboveForTesting(std::nullopt);

  pool.Free(live);
}

// Counts the decommits of idle blocks.
class DecommitCountingAllocator : public StarboardMemoryAllocator {
 public:
  using StarboardMemoryAllocator::StarboardMemoryAllocator;
  void Decommit(void* memory, size_t size, DecommitMode mode) override {
    ++decommits_;
    StarboardMemoryAllocator::Decommit(memory, size, mode);
  }
  int decommits() const { return decommits_; }

 private:
  int decommits_ = 0;
};

TEST_F(StarboardMemoryAllocatorSoftFailTest, FailedHeadroomKeepsIdleBlockIdle) {
  DecommitCountingAllocator fallback(/*enable_decommit=*/true,
                                     /*enable_page_alignment=*/false,
                                     /*max_step_size=*/kPoolIncrement);
  starboard::BidirectionalFitReuseAllocator<
      starboard::EmbeddedMetadataReuseAllocatorBase>
      pool(&fallback, kPoolIncrement, /*small_allocation_threshold=*/512,
           kPoolIncrement, /*enable_decommit_on_idle=*/false,
           /*retain_blocks=*/0, /*conservative_decommit_blocks=*/0,
           /*aggressive_decommit_on_suspend=*/false,
           /*memset_on_reclaim=*/false, /*mark_as_cold_on_reclaim=*/false,
           /*enable_decommit_only_on_memory_pressure=*/true);
  // Make the pool idle: its block goes back to the idle blocks.
  void* p = pool.Allocate(1024);
  ASSERT_NE(p, nullptr);
  pool.Free(p);

  // The idle block counts as free; more than that fails, and the idle block
  // must stay idle so that memory pressure can still release it.
  MediaPoolDirectMap::SetMapFailForTesting(true);
  EXPECT_TRUE(pool.EnsureHeadroom(kPoolIncrement));
  EXPECT_FALSE(pool.EnsureHeadroom(2 * kPoolIncrement));
  MediaPoolDirectMap::SetMapFailForTesting(false);
  pool.DecommitAllDecommitableBlocks(/*include_retained_blocks=*/true);
  EXPECT_EQ(fallback.decommits(), 1);
}

// mincore() and Linux MADV_DONTNEED semantics (dropped pages read back as
// zero).
#if BUILDFLAG(IS_LINUX) || BUILDFLAG(IS_ANDROID)
// Returns how many pages of the page-aligned range [`start`, `start` + `size`)
// are resident.
size_t ResidentPages(const void* start, size_t size) {
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  std::vector<unsigned char> residency((size + page_size - 1) / page_size);
  int result;
  do {
    result = mincore(const_cast<void*>(start), size, residency.data());
  } while (result != 0 && errno == EAGAIN);
  if (result != 0) {
    ADD_FAILURE() << "mincore() failed: " << strerror(errno);
    return 0;
  }
  return static_cast<size_t>(
      std::count_if(residency.begin(), residency.end(),
                    [](unsigned char page) { return (page & 1) != 0; }));
}

// The decommit strategies (DecoderBuffer.EnableConfigurableDecommitStrategyV3,
// kCobaltDecoderBufferDecommitOnMemoryPressure) madvise() idle pool blocks
// through StarboardMemoryAllocator::Decommit(). That must work on
// MediaPoolDirectMap blocks, and must leave them mapped and tracked.
TEST_F(StarboardMemoryAllocatorSoftFailTest,
       DecommitReleasesMediaPoolDirectMapPages) {
  StarboardMemoryAllocator allocator(/*enable_decommit=*/true,
                                     /*enable_page_alignment=*/true,
                                     /*max_step_size=*/kPoolIncrement);
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();

  size_t size = kPoolIncrement;
  uint8_t* block =
      static_cast<uint8_t*>(allocator.AllocateForAlignment(&size, 1));
  ASSERT_NE(block, nullptr);
  ASSERT_EQ(size, kPoolIncrement);
  ASSERT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 1);
  const size_t pages = size / page_size;

  memset(block, 0x5A, size);
  // Memory pressure could reclaim a few pages already.
  EXPECT_GE(ResidentPages(block, size), pages / 2);

  // kCold only ages the pages; their contents stay.
  allocator.Decommit(block, size, DecommitMode::kCold);
  EXPECT_EQ(block[0], 0x5A);
  EXPECT_EQ(block[size - 1], 0x5A);

  // kAggressive (MADV_DONTNEED) drops every page, which then reads as zero.
  allocator.Decommit(block, size, DecommitMode::kAggressive);
  EXPECT_EQ(ResidentPages(block, size), 0u);
  EXPECT_EQ(block[0], 0);
  EXPECT_EQ(block[size - 1], 0);

  // The block stays writable, and an unaligned range keeps its partial first
  // and last pages.
  memset(block, 0x6B, size);
  allocator.Decommit(block + 1, size - 2, DecommitMode::kAggressive);
  EXPECT_LE(ResidentPages(block, size), 2u);
  EXPECT_EQ(block[0], 0x6B);
  EXPECT_EQ(block[page_size - 1], 0x6B);
  EXPECT_EQ(block[size - page_size], 0x6B);
  EXPECT_EQ(block[size - 1], 0x6B);
  EXPECT_EQ(block[page_size], 0);

  // kConservative (MADV_FREE, or MADV_DONTNEED where the kernel lacks it)
  // leaves the block usable.
  memset(block, 0x7C, size);
  allocator.Decommit(block, size, DecommitMode::kConservative);
  block[0] = 0x01;
  block[size - 1] = 0x02;
  EXPECT_EQ(block[0], 0x01);
  EXPECT_EQ(block[size - 1], 0x02);

  // None of this unmapped the block: Free() still finds and unmaps it.
  EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 1);
  allocator.Free(block);
  EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks);
}

// Records the decommits of idle blocks.
class DecommitRecordingAllocator : public StarboardMemoryAllocator {
 public:
  struct Decommitted {
    void* memory;
    size_t size;
    DecommitMode mode;
  };

  using StarboardMemoryAllocator::StarboardMemoryAllocator;
  void Decommit(void* memory, size_t size, DecommitMode mode) override {
    decommits_.push_back({memory, size, mode});
    StarboardMemoryAllocator::Decommit(memory, size, mode);
  }
  const std::vector<Decommitted>& decommits() const { return decommits_; }

 private:
  std::vector<Decommitted> decommits_;
};

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       DecommitOnIdleStrategyDecommitsMediaPoolDirectMapBlocks) {
  constexpr size_t kFrameSize = 3 * 1024 * 1024;
  const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();
  {
    // As the V3 decommit strategy configures the pool (decommit on idle,
    // page-aligned blocks), keeping one block, lazily freeing the next and
    // dropping the rest.
    DecommitRecordingAllocator fallback(/*enable_decommit=*/true,
                                        /*enable_page_alignment=*/true,
                                        /*max_step_size=*/kPoolIncrement);
    starboard::BidirectionalFitReuseAllocator<
        starboard::EmbeddedMetadataReuseAllocatorBase>
        pool(&fallback, /*initial_capacity=*/0,
             /*small_allocation_threshold=*/512, kPoolIncrement,
             /*enable_decommit_on_idle=*/true, /*retain_blocks=*/1,
             /*conservative_decommit_blocks=*/1,
             /*aggressive_decommit_on_suspend=*/false,
             /*memset_on_reclaim=*/false, /*mark_as_cold_on_reclaim=*/false,
             /*enable_decommit_only_on_memory_pressure=*/false);

    // Three frames that each need a block of their own.
    void* frames[3];
    for (void*& frame : frames) {
      frame = pool.Allocate(kFrameSize);
      ASSERT_NE(frame, nullptr);
      memset(frame, 0x5A, kFrameSize);
    }
    ASSERT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 3);
    for (void* frame : frames) {
      pool.Free(frame);
    }
    ASSERT_EQ(pool.GetAllocated(), 0u);

    // The periodic decommit task, past its grace delay: the newest block is
    // dropped, then the middle one is lazily freed.
    pool.TryToDecommitOneBlock(std::numeric_limits<int64_t>::max());
    pool.TryToDecommitOneBlock(std::numeric_limits<int64_t>::max());
    ASSERT_EQ(fallback.decommits().size(), 2u);
    const auto& dropped = fallback.decommits()[0];
    EXPECT_EQ(dropped.mode, DecommitMode::kAggressive);
    EXPECT_EQ(dropped.size, kPoolIncrement);
    EXPECT_EQ(ResidentPages(dropped.memory, dropped.size), 0u);
    EXPECT_EQ(fallback.decommits()[1].mode, DecommitMode::kConservative);

    // Memory pressure drops the rest, the retained block included.
    pool.DecommitAllDecommitableBlocks(/*include_retained_blocks=*/true);
    ASSERT_EQ(fallback.decommits().size(), 4u);
    for (size_t i = 2; i < 4; ++i) {
      const auto& decommitted = fallback.decommits()[i];
      EXPECT_EQ(decommitted.mode, DecommitMode::kAggressive);
      EXPECT_EQ(ResidentPages(decommitted.memory, decommitted.size), 0u);
    }

    // The blocks stay mapped, and the pool reuses them without growing.
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 3);
    const size_t capacity = pool.GetCapacity();
    void* frame = pool.Allocate(kFrameSize);
    ASSERT_NE(frame, nullptr);
    memset(frame, 0x6B, kFrameSize);
    EXPECT_EQ(static_cast<const uint8_t*>(frame)[kFrameSize - 1], 0x6B);
    EXPECT_EQ(pool.GetCapacity(), capacity);
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 3);
    pool.Free(frame);
  }
  // Destroying the pool unmapped its blocks.
  EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks);
}
#endif  // BUILDFLAG(IS_LINUX) || BUILDFLAG(IS_ANDROID)

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       InitialCapacityFailureStartsEmptyAndGrowsLater) {
  // With soft failure, a pool whose initial block can't be mapped starts
  // empty (no DCHECK) and grows once mapping works again.
  MediaPoolDirectMap::SetMapFailForTesting(true);
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/false,
                                   /*initial_capacity=*/4 * 1024 * 1024,
                                   /*allocation_unit=*/4 * 1024 * 1024);
  EXPECT_EQ(allocator.TryAllocate(DemuxerStream::VIDEO, 64 * 1024),
            DecoderBuffer::Allocator::kInvalidHandle);
  MediaPoolDirectMap::SetMapFailForTesting(false);
  auto handle = allocator.TryAllocate(DemuxerStream::VIDEO, 64 * 1024);
  ASSERT_NE(handle, DecoderBuffer::Allocator::kInvalidHandle);
  allocator.Free(DemuxerStream::VIDEO, handle, 64 * 1024);
}

template <typename ReuseAllocatorBase>
void ExpectReleaseIdleBlocksKeepsFirstBlocks() {
  const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();
  {
    StarboardMemoryAllocator fallback(/*enable_decommit=*/false,
                                      /*enable_page_alignment=*/false,
                                      /*max_step_size=*/kPoolIncrement);
    starboard::BidirectionalFitReuseAllocator<ReuseAllocatorBase> pool(
        &fallback, kPoolIncrement, /*small_allocation_threshold=*/512,
        kPoolIncrement);
    // Grow the pool to four blocks with one live allocation per block.
    void* frames[4];
    for (auto& frame : frames) {
      frame = pool.Allocate(kPoolIncrement - 1024);
      ASSERT_NE(frame, nullptr);
    }
    ASSERT_EQ(pool.GetCapacity(), 4 * kPoolIncrement);
    ASSERT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 4);

    // Nothing is released while anything is allocated.
    for (int i = 0; i < 3; ++i) {
      pool.Free(frames[i]);
    }
    EXPECT_EQ(pool.ReleaseIdleBlocks(2), 0u);
    EXPECT_EQ(pool.GetCapacity(), 4 * kPoolIncrement);

    // Once idle, all but the first two blocks are unmapped.
    pool.Free(frames[3]);
    ASSERT_EQ(pool.GetAllocated(), 0u);
    EXPECT_EQ(pool.ReleaseIdleBlocks(2), 2 * kPoolIncrement);
    EXPECT_EQ(pool.GetCapacity(), 2 * kPoolIncrement);
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 2);
    EXPECT_EQ(pool.ReleaseIdleBlocks(2), 0u);

    // The kept blocks serve allocations again, and the pool grows anew.
    void* a = pool.Allocate(kPoolIncrement - 1024);
    void* b = pool.Allocate(kPoolIncrement - 1024);
    void* c = pool.Allocate(kPoolIncrement - 1024);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);
    memset(c, 0x5A, kPoolIncrement - 1024);
    EXPECT_EQ(pool.GetCapacity(), 3 * kPoolIncrement);
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 3);
    pool.Free(a);
    pool.Free(b);
    pool.Free(c);

    // Keeping zero blocks empties the pool.
    ASSERT_EQ(pool.GetAllocated(), 0u);
    EXPECT_EQ(pool.ReleaseIdleBlocks(0), 3 * kPoolIncrement);
    EXPECT_EQ(pool.GetCapacity(), 0u);
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks);
    void* d = pool.Allocate(64 * 1024);
    ASSERT_NE(d, nullptr);
    pool.Free(d);
  }
  EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       EmbeddedMetadataPoolReleasesIdleBlocksBeyondKept) {
  ExpectReleaseIdleBlocksKeepsFirstBlocks<
      starboard::EmbeddedMetadataReuseAllocatorBase>();
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       ExternalMetadataPoolReleasesIdleBlocksBeyondKept) {
  ExpectReleaseIdleBlocksKeepsFirstBlocks<
      starboard::ExternalMetadataReuseAllocatorBase>();
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       DecoderBufferAllocatorReleasesIdleBlocksOnLastFree) {
  DecoderBufferAllocator::SetReleaseIdleBlocksForTesting(2);
  {
    DecoderBufferAllocator allocator(
        /*is_memory_pool_allocated_on_demand=*/false,
        /*initial_capacity=*/kPoolIncrement,
        /*allocation_unit=*/kPoolIncrement);
    const size_t base_blocks = MediaPoolDirectMap::BlockCountForTesting();
    constexpr size_t kFrame = kPoolIncrement - 1024;
    DecoderBuffer::Allocator::Handle frames[4];
    for (auto& frame : frames) {
      frame = allocator.TryAllocate(DemuxerStream::VIDEO, kFrame);
      ASSERT_NE(frame, DecoderBuffer::Allocator::kInvalidHandle);
    }
    ASSERT_EQ(allocator.GetCurrentMemoryCapacity(), 4 * kPoolIncrement);
    ASSERT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 3);

    // The player is destroyed while its buffers are still being freed.
    for (int i = 0; i < 3; ++i) {
      allocator.Free(DemuxerStream::VIDEO, frames[i], kFrame);
    }
    allocator.NotifyPlayerDestroyed();
    EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 4 * kPoolIncrement);
    allocator.Free(DemuxerStream::VIDEO, frames[3], kFrame);
    EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 2 * kPoolIncrement);
    EXPECT_EQ(MediaPoolDirectMap::BlockCountForTesting(), base_blocks + 1);

    // The next playback grows the pool again; emptying it without a player
    // teardown (e.g. a seek) keeps the blocks.
    auto big = allocator.TryAllocate(DemuxerStream::VIDEO, 2 * kPoolIncrement);
    ASSERT_NE(big, DecoderBuffer::Allocator::kInvalidHandle);
    allocator.Free(DemuxerStream::VIDEO, big, 2 * kPoolIncrement);
    // (The 8 MiB frame needed its own block, slightly over 8 MiB.)
    EXPECT_GT(allocator.GetCurrentMemoryCapacity(), 4 * kPoolIncrement);

    // A teardown of an already empty pool releases at once.
    allocator.NotifyPlayerDestroyed();
    EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 2 * kPoolIncrement);
  }
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       DecommitModePoolsDontReleaseIdleBlocks) {
  for (bool only_on_memory_pressure : {false, true}) {
    StarboardMemoryAllocator fallback(/*enable_decommit=*/true,
                                      /*enable_page_alignment=*/false,
                                      /*max_step_size=*/kPoolIncrement);
    starboard::BidirectionalFitReuseAllocator<
        starboard::EmbeddedMetadataReuseAllocatorBase>
        pool(&fallback, kPoolIncrement, /*small_allocation_threshold=*/512,
             kPoolIncrement,
             /*enable_decommit_on_idle=*/!only_on_memory_pressure,
             /*retain_blocks=*/0, /*conservative_decommit_blocks=*/0,
             /*aggressive_decommit_on_suspend=*/false,
             /*memset_on_reclaim=*/false, /*mark_as_cold_on_reclaim=*/false,
             only_on_memory_pressure);
    void* a = pool.Allocate(kPoolIncrement - 1024);
    void* b = pool.Allocate(kPoolIncrement - 1024);
    void* c = pool.Allocate(kPoolIncrement - 1024);
    ASSERT_NE(c, nullptr);
    pool.Free(a);
    pool.Free(b);
    pool.Free(c);
    ASSERT_EQ(pool.GetAllocated(), 0u);
    EXPECT_EQ(pool.ReleaseIdleBlocks(1), 0u) << only_on_memory_pressure;
    EXPECT_EQ(pool.GetCapacity(), 3 * kPoolIncrement);
  }
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       DecoderBufferAllocatorAllocationCancelsPendingRelease) {
  DecoderBufferAllocator::SetReleaseIdleBlocksForTesting(1);
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/false,
                                   /*initial_capacity=*/kPoolIncrement,
                                   /*allocation_unit=*/kPoolIncrement);
  constexpr size_t kFrame = kPoolIncrement - 1024;
  auto old_a = allocator.TryAllocate(DemuxerStream::VIDEO, kFrame);
  auto old_b = allocator.TryAllocate(DemuxerStream::VIDEO, kFrame);
  ASSERT_NE(old_b, DecoderBuffer::Allocator::kInvalidHandle);
  // The old player is destroyed, but the next one allocates before the old
  // buffers are gone: the pool's later emptying isn't a teardown.
  allocator.NotifyPlayerDestroyed();
  auto next = allocator.TryAllocate(DemuxerStream::VIDEO, kFrame);
  ASSERT_NE(next, DecoderBuffer::Allocator::kInvalidHandle);
  allocator.Free(DemuxerStream::VIDEO, old_a, kFrame);
  allocator.Free(DemuxerStream::VIDEO, old_b, kFrame);
  allocator.Free(DemuxerStream::VIDEO, next, kFrame);
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 3 * kPoolIncrement);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       DecoderBufferAllocatorReleasesOnlyWhileVisible) {
  DecoderBufferAllocator::SetReleaseIdleBlocksForTesting(1);
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/false,
                                   /*initial_capacity=*/kPoolIncrement,
                                   /*allocation_unit=*/kPoolIncrement);
  constexpr size_t kFrame = kPoolIncrement - 1024;
  DecoderBuffer::Allocator::Handle frames[3];
  auto allocate_all = [&] {
    for (auto& frame : frames) {
      frame = allocator.TryAllocate(DemuxerStream::VIDEO, kFrame);
      ASSERT_NE(frame, DecoderBuffer::Allocator::kInvalidHandle);
    }
    ASSERT_EQ(allocator.GetCurrentMemoryCapacity(), 3 * kPoolIncrement);
  };

  // A teardown while hidden doesn't arm the release.
  ASSERT_NO_FATAL_FAILURE(allocate_all());
  DecoderBufferAllocator::SetAppConcealed(true);
  for (auto& frame : frames) {
    allocator.Free(DemuxerStream::VIDEO, frame, kFrame);
  }
  allocator.NotifyPlayerDestroyed();
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 3 * kPoolIncrement);

  // Nor does one while hidden whose buffers are freed after the app is
  // visible again.
  ASSERT_NO_FATAL_FAILURE(allocate_all());
  allocator.Free(DemuxerStream::VIDEO, frames[0], kFrame);
  allocator.Free(DemuxerStream::VIDEO, frames[1], kFrame);
  allocator.NotifyPlayerDestroyed();
  DecoderBufferAllocator::SetAppConcealed(false);
  allocator.Free(DemuxerStream::VIDEO, frames[2], kFrame);
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 3 * kPoolIncrement);

  // A teardown while visible does.
  allocator.NotifyPlayerDestroyed();
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), kPoolIncrement);

  // A release armed while visible doesn't fire if the pool empties while
  // hidden.
  ASSERT_NO_FATAL_FAILURE(allocate_all());
  allocator.Free(DemuxerStream::VIDEO, frames[0], kFrame);
  allocator.Free(DemuxerStream::VIDEO, frames[1], kFrame);
  allocator.NotifyPlayerDestroyed();
  DecoderBufferAllocator::SetAppConcealed(true);
  allocator.Free(DemuxerStream::VIDEO, frames[2], kFrame);
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 3 * kPoolIncrement);
}

TEST_F(StarboardMemoryAllocatorSoftFailTest,
       DecoderBufferAllocatorKeepsIdleBlocksByDefault) {
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/false,
                                   /*initial_capacity=*/kPoolIncrement,
                                   /*allocation_unit=*/kPoolIncrement);
  constexpr size_t kFrame = kPoolIncrement - 1024;
  auto a = allocator.TryAllocate(DemuxerStream::VIDEO, kFrame);
  auto b = allocator.TryAllocate(DemuxerStream::VIDEO, kFrame);
  auto c = allocator.TryAllocate(DemuxerStream::VIDEO, kFrame);
  ASSERT_NE(c, DecoderBuffer::Allocator::kInvalidHandle);
  allocator.Free(DemuxerStream::VIDEO, a, kFrame);
  allocator.Free(DemuxerStream::VIDEO, b, kFrame);
  allocator.Free(DemuxerStream::VIDEO, c, kFrame);
  allocator.NotifyPlayerDestroyed();
  EXPECT_EQ(allocator.GetCurrentMemoryCapacity(), 3 * kPoolIncrement);
}

using StarboardMemoryAllocatorSoftFailDeathTest =
    StarboardMemoryAllocatorSoftFailTest;

TEST_F(StarboardMemoryAllocatorSoftFailDeathTest,
       DecoderBufferAllocatorAllocateChecksWhenMediaPoolDirectMapAlwaysFails) {
  MediaPoolDirectMap::SetMapFailForTesting(true);
  DecoderBufferAllocator allocator(/*is_memory_pool_allocated_on_demand=*/true,
                                   /*initial_capacity=*/0,
                                   /*allocation_unit=*/4 * 1024 * 1024);

  EXPECT_CHECK_DEATH(allocator.Allocate(DemuxerStream::VIDEO, 64 * 1024));
}

}  // namespace
}  // namespace media
