// Copyright 2017 The Cobalt Authors. All Rights Reserved.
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

#include "media/starboard/decoder_buffer_allocator.h"

#include <sys/mman.h>  // For MADV_COLD

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <ostream>

#include "base/feature_list.h"
#include "base/functional/bind.h"
#include "base/logging.h"
#include "base/metrics/histogram_functions.h"
#include "base/types/expected.h"
#include "build/build_config.h"
#include "media/base/media_switches.h"
#include "media/base/starboard/sbmedia_histograms.h"
#include "media/base/starboard/sbmedia_interface.h"
#include "media/starboard/bidirectional_fit_decoder_buffer_allocator_strategy.h"
#include "media/starboard/media_pool_direct_map.h"
#include "starboard/common/allocator.h"
#include "starboard/common/embedded_metadata_reuse_allocator_base.h"
#include "starboard/common/log.h"

namespace media {

namespace {

constexpr base::TimeDelta kDefaultPeriodicDecommitInterval = base::Seconds(5);
constexpr int kMaxBufferAllocationUnitMiB = 32;

// The current default AllocatorStrategy is EmbeddedMetadataReuseAllocatorBase.
// To see more context as to why this is the case, see b/487332929.
using DefaultReuseAllocatorStrategy =
    BidirectionalFitDecoderBufferAllocatorStrategy<
        starboard::EmbeddedMetadataReuseAllocatorBase>;

const char* ToString(bool value) {
  return value ? "enabled" : "disabled";
}

std::optional<size_t> g_release_idle_keep_blocks_for_testing;

// See DecoderBufferAllocator::SetAppConcealed().
std::atomic<bool> g_app_concealed{false};
// LOCAL ONLY (lab): free address space between consecutive mappings before
// [vectors]/[vsyscall] (the lab harness's UMA region, squeeze holes included),
// as " gap_kb=<largest hole> slots5=<sum of floor(hole / 5 MiB)>
// free_kb_ge1m=<free KB in holes >= 1 MiB> holes_ge5m=<holes >= 5 MiB>".
// Reads /proc/self/maps with read() into a stack buffer: no heap allocation.
struct LabFreeSpace {
  char text[112];
};
std::ostream& operator<<(std::ostream& os, const LabFreeSpace& f) {
  return os << f.text;
}
LabFreeSpace LabFreeSpaceFields() {
  constexpr uintptr_t kMiB = 1024 * 1024;
  uintptr_t prev_end = 0;
  uintptr_t best = 0;
  uintptr_t slots5 = 0;
  uintptr_t free_ge1m = 0;
  uintptr_t holes_ge5m = 0;
  const int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    char buf[4096];
    size_t have = 0;
    bool done = false;
    while (!done) {
      const ssize_t n = read(fd, buf + have, sizeof(buf) - 1 - have);
      if (n <= 0) {
        break;
      }
      have += static_cast<size_t>(n);
      buf[have] = '\0';
      char* line = buf;
      char* nl;
      while ((nl = strchr(line, '\n')) != nullptr) {
        *nl = '\0';
        if (strstr(line, "[vectors]") || strstr(line, "[vsyscall]")) {
          done = true;
          break;
        }
        char* end = nullptr;
        const unsigned long a = strtoul(line, &end, 16);
        if (end && *end == '-') {
          const unsigned long b = strtoul(end + 1, nullptr, 16);
          if (prev_end > 0 && a > prev_end) {
            const uintptr_t hole = a - prev_end;
            best = std::max(best, hole);
            slots5 += hole / (5 * kMiB);
            if (hole >= kMiB) {
              free_ge1m += hole;
            }
            if (hole >= 5 * kMiB) {
              ++holes_ge5m;
            }
          }
          if (b > prev_end) {
            prev_end = b;
          }
        }
        line = nl + 1;
      }
      // Keep the partial last line for the next read.
      have = strlen(line);
      memmove(buf, line, have);
      if (have >= sizeof(buf) - 1) {
        have = 0;  // A line longer than the buffer: drop it.
      }
    }
    close(fd);
  }
  LabFreeSpace out;
  snprintf(out.text, sizeof(out.text),
           " gap_kb=%lu slots5=%lu free_kb_ge1m=%lu holes_ge5m=%lu",
           static_cast<unsigned long>(best / 1024),
           static_cast<unsigned long>(slots5),
           static_cast<unsigned long>(free_ge1m / 1024),
           static_cast<unsigned long>(holes_ge5m));
  return out;
}

}  // namespace

DecoderBufferAllocator::DecoderBufferAllocator()
    : DecoderBufferAllocator(
          GetSbMediaInterface()->IsBufferPoolAllocateOnDemand(),
          GetSbMediaInterface()->GetInitialBufferCapacity(),
          GetSbMediaInterface()->GetBufferAllocationUnit()) {}

DecoderBufferAllocator::DecoderBufferAllocator(
    bool is_memory_pool_allocated_on_demand,
    int initial_capacity,
    int allocation_unit)
    : is_memory_pool_allocated_on_demand_(is_memory_pool_allocated_on_demand),
      initial_capacity_(initial_capacity),
      allocation_unit_(allocation_unit) {
  if (g_release_idle_keep_blocks_for_testing) {
    release_idle_blocks_ = true;
    release_idle_keep_blocks_ = *g_release_idle_keep_blocks_for_testing;
  } else {
#if defined(ARCH_CPU_32_BITS)
    // Requires CobaltMediaPoolSoftFail: without it, every released block
    // would come back as a fatal posix_memalign() on the next playback.
    // Reading the param would also activate the feature's field trial, so
    // read it only when the feature is in effect.
    release_idle_blocks_ =
        MediaPoolDirectMap::IsEnabled() &&
        base::FeatureList::IsEnabled(kCobaltMediaPoolReleaseIdleBlocks);
    if (release_idle_blocks_) {
      release_idle_keep_blocks_ = static_cast<size_t>(
          std::max(0, kCobaltMediaPoolReleaseIdleBlocksKeepBlocks.Get()));
    }
#endif  // defined(ARCH_CPU_32_BITS)
  }
  if (base::FeatureList::IsEnabled(
          media::kCobaltDisableDecoderBufferAllocator)) {
    LOG(INFO) << "DecoderBufferAllocator is disabled via feature flag.";
    return;
  }

  DCHECK_GE(initial_capacity_, 0);
  DCHECK_GE(allocation_unit_, 0);

  base::UmaHistogramBoolean(kIsBufferPoolAllocateOnDemandHistogram,
                            is_memory_pool_allocated_on_demand_);
  base::UmaHistogramExactLinear(kBufferAllocationUnitHistogram,
                                BytesToHistogramMiB(allocation_unit_),
                                kMaxBufferAllocationUnitMiB + 1);
  base::UmaHistogramSparse(kInitialBufferCapacityHistogram,
                           BytesToHistogramMiB(initial_capacity_));

  if (base::FeatureList::IsEnabled(
          media::kCobaltDecoderBufferDecommitOnMemoryPressure)) {
    // The allocator is owned by MediaClient and lives for the lifetime of the
    // process, and the listener is destroyed first in the destructor, so
    // base::Unretained() is safe.
    memory_pressure_listener_ = std::make_unique<base::MemoryPressureListener>(
        FROM_HERE,
        base::BindRepeating(&DecoderBufferAllocator::OnMemoryPressure,
                            base::Unretained(this)));
    LOG(INFO) << "DecoderBufferAllocator decommits idle blocks on memory "
                 "pressure.";
  }

  if (is_memory_pool_allocated_on_demand_) {
    LOG(INFO) << "Allocated decoder buffer pool on demand.";
    return;
  }

  base::AutoLock scoped_lock(mutex_);
  EnsureStrategyIsCreated();
}

DecoderBufferAllocator::~DecoderBufferAllocator() {
  memory_pressure_listener_.reset();
  StopPeriodicDecommitLoop();

  base::AutoLock scoped_lock(mutex_);

  if (strategy_) {
    DCHECK_EQ(strategy_->GetAllocated(), 0u);
    strategy_.reset();
  }
}

// static
void DecoderBufferAllocator::SetReleaseIdleBlocksForTesting(
    std::optional<size_t> keep_blocks) {
  g_release_idle_keep_blocks_for_testing = keep_blocks;
}

void DecoderBufferAllocator::NotifyPlayerDestroyed() {
  if (!release_idle_blocks_) {
    return;
  }
  if (g_app_concealed.load(std::memory_order_acquire)) {
    return;
  }
  base::AutoLock scoped_lock(mutex_);
  release_on_idle_pending_ = true;
  MaybeReleaseIdleBlocks_Locked();
}

// static
void DecoderBufferAllocator::SetAppConcealed(bool concealed) {
  const bool was_concealed =
      g_app_concealed.exchange(concealed, std::memory_order_acq_rel);
  // LOCAL ONLY (lab).
  if (was_concealed != concealed) {
    LOG(INFO) << "ASPOOL " << (concealed ? "conceal" : "reveal")
              << LabFreeSpaceFields();
  }
}

// static
bool DecoderBufferAllocator::IsAppConcealedForTesting() {
  return g_app_concealed.load(std::memory_order_acquire);
}

// static
void DecoderBufferAllocator::LogLabPoolState(const char* event) {
  DecoderBufferAllocator* self = Get();
  const size_t allocated = self ? self->GetAllocatedMemory() : 0;
  const size_t capacity = self ? self->GetCurrentMemoryCapacity() : 0;
  LOG(INFO) << "ASPOOL " << event << " alloc_kb=" << allocated / 1024
            << " cap_kb=" << capacity / 1024
            << LabFreeSpaceFields();
}

// static
DecoderBufferAllocator* DecoderBufferAllocator::Get() {
  return static_cast<DecoderBufferAllocator*>(DecoderBuffer::Allocator::Get());
}

void DecoderBufferAllocator::SetSuspended(bool is_suspended) {
  if (!decommit_on_suspend_enabled_.load(std::memory_order_acquire)) {
    return;
  }
  base::AutoLock scoped_lock(mutex_);
  if (is_suspended_ == is_suspended) {
    return;
  }
  is_suspended_ = is_suspended;
  LOG(INFO) << "DecoderBufferAllocator suspend state changed to "
            << (is_suspended ? "suspended." : "resumed.");
  // Skip forwarding while a Finch memory-pressure strategy is still draining a
  // pending switch to V3.
  if (strategy_ && !is_decommit_on_pressure_strategy_) {
    strategy_->SetSuspended(is_suspended);
  }
}

DecoderBuffer::Allocator::Handle DecoderBufferAllocator::Allocate(
    DemuxerStream::Type type,
    size_t size) {
  // DecoderBuffer::Allocator::Allocate() must not fail (DecoderBuffer copies
  // into the result unconditionally), so failure stays fatal here.
  Handle handle = TryAllocate(type, size);
  CHECK_NE(handle, kInvalidHandle);
  return handle;
}

DecoderBuffer::Allocator::Handle DecoderBufferAllocator::TryAllocate(
    DemuxerStream::Type type,
    size_t size) {
  base::AutoLock scoped_lock(mutex_);

  EnsureStrategyIsCreated();

  void* p = strategy_->Allocate(type, size);
  if (!p) {
    // Only reachable with kCobaltMediaPoolSoftFail; otherwise the pool's
    // fallback allocator (posix_memalign) crashes before returning null.
    // An idle on-demand pool may have just mapped its initial block; release
    // it as the last Free() would, since no handle will come back.
    MaybeResetStrategy_Locked();
    MaybeReleaseIdleBlocks_Locked();
    return kInvalidHandle;
  }

  // A new player is filling the pool: a later emptying isn't a teardown.
  release_on_idle_pending_ = false;

#if !BUILDFLAG(COBALT_IS_RELEASE_BUILD)
  if (starboard::Allocator::ExtraLogLevel() >= 2) {
    ++pending_allocation_operations_count_;
    pending_allocation_operations_ << " a " << p << " " << type << " " << size;
    TryFlushAllocationLog_Locked();
  }
#endif  // !BUILDFLAG(COBALT_IS_RELEASE_BUILD)

  return reinterpret_cast<Handle>(p);
}

void DecoderBufferAllocator::Free(DemuxerStream::Type type,
                                  Handle handle,
                                  size_t size) {
  void* p = reinterpret_cast<void*>(handle);

  if (p == nullptr) {
    DCHECK_EQ(size, 0u);
    return;
  }

  base::AutoLock scoped_lock(mutex_);

  DCHECK(strategy_);

  strategy_->Free(type, p);

#if !BUILDFLAG(COBALT_IS_RELEASE_BUILD)
  if (starboard::Allocator::ExtraLogLevel() >= 2) {
    ++pending_allocation_operations_count_;
    pending_allocation_operations_ << " f " << p;
    TryFlushAllocationLog_Locked();
  }
#endif  // !BUILDFLAG(COBALT_IS_RELEASE_BUILD)

  // LOCAL ONLY (lab): log every emptying by the last Free(), in every arm.
  if (strategy_ && strategy_->GetAllocated() == 0) {
    LOG(INFO) << "ASPOOL empty cap_kb=" << strategy_->GetCapacity() / 1024
              << LabFreeSpaceFields();
  }
  MaybeResetStrategy_Locked();
  MaybeReleaseIdleBlocks_Locked();
}

void DecoderBufferAllocator::MaybeReleaseIdleBlocks_Locked() {
  mutex_.AssertAcquired();
  if (!release_on_idle_pending_ || !strategy_ ||
      strategy_->GetAllocated() != 0) {
    return;
  }
  release_on_idle_pending_ = false;
  // A release armed in the foreground doesn't fire while the app is hidden.
  if (g_app_concealed.load(std::memory_order_acquire)) {
    return;
  }
  const size_t released =
      strategy_->ReleaseIdleBlocks(release_idle_keep_blocks_);
  if (released > 0) {
    // LOCAL ONLY (lab).
    LOG(INFO) << "ASPOOL release freed_kb=" << released / 1024
              << " cap_kb=" << strategy_->GetCapacity() / 1024
              << LabFreeSpaceFields();
    VLOG(1) << "Released " << released << " bytes of idle media pool blocks; "
            << strategy_->GetCapacity() << " bytes remain.";
  }
}

void DecoderBufferAllocator::MaybeResetStrategy_Locked() {
  mutex_.AssertAcquired();
  bool should_reset_strategy =
      is_strategy_switch_pending_ || is_memory_pool_allocated_on_demand_;

  if (should_reset_strategy && strategy_->GetAllocated() == 0) {
    // `strategy_->PrintAllocations()` will be called inside the dtor when
    // supported, so it shouldn't be called here.
    LOG(INFO) << "Freeing " << strategy_->GetCapacity()
              << " bytes of decoder buffer pool.";
    strategy_.reset();
    release_on_idle_pending_ = false;
  }
}

bool DecoderBufferAllocator::TryEnsureHeadroom(size_t bytes) {
  if (bytes == 0) {
    return true;
  }
  base::AutoLock scoped_lock(mutex_);
  EnsureStrategyIsCreated();
  const bool ok = strategy_->EnsureHeadroom(bytes);
  MaybeResetStrategy_Locked();
  return ok;
}

void DecoderBufferAllocator::OnMemoryPressure(
    base::MemoryPressureListener::MemoryPressureLevel level) {
  if (level == base::MemoryPressureListener::MEMORY_PRESSURE_LEVEL_NONE) {
    return;
  }
  // MODERATE releases idle blocks beyond the retain window. CRITICAL also
  // releases retained idle blocks. Blocks holding live buffers are untouched.
  const bool include_retained_blocks =
      level == base::MemoryPressureListener::MEMORY_PRESSURE_LEVEL_CRITICAL &&
      kCobaltDecoderBufferDecommitReleaseRetainedOnCritical.Get();
  base::AutoLock scoped_lock(mutex_);
  if (!strategy_ || !is_decommit_on_pressure_strategy_) {
    return;
  }
  strategy_->DecommitAllDecommitableBlocks(include_retained_blocks);
}

base::TimeDelta
DecoderBufferAllocator::GetBufferGarbageCollectionDurationThreshold() const {
  return base::Microseconds(
      GetSbMediaInterface()->GetBufferGarbageCollectionDurationThreshold());
}

size_t DecoderBufferAllocator::GetAllocatedMemory() const {
  base::AutoLock scoped_lock(mutex_);
  return strategy_ ? strategy_->GetAllocated() : 0;
}

size_t DecoderBufferAllocator::GetCurrentMemoryCapacity() const {
  base::AutoLock scoped_lock(mutex_);
  return strategy_ ? strategy_->GetCapacity() : 0;
}

size_t DecoderBufferAllocator::GetMaximumMemoryCapacity() const {
  // Always returns 0, as we no longer cap the capacity since Cobalt 25.
  //
  // base::AutoLock scoped_lock(mutex_);
  return 0;
}

void DecoderBufferAllocator::UpdateAllocatorStrategy(
    StrategyCreateCB create_cb) {
  DCHECK(!create_cb.is_null());

  base::AutoLock scoped_lock(mutex_);
  experimental_strategy_create_cb_ = std::move(create_cb);
  is_strategy_switch_pending_ = true;

  if (strategy_ && strategy_->GetAllocated() > 0) {
    LOG(INFO) << "Strategy switch pending. Waiting for memory to drain.";
    return;
  }
  if (strategy_) {
    strategy_.reset();
  }
}

// static
base::expected<void, std::string> DecoderBufferAllocator::SetSetting(
    const std::string& name,
    int value) {
  if (name == "DecoderBuffer.EnableConfigurableDecommitStrategyV3") {
    if (value <= 0) {
      // Explicitly allow non-positive values as placebo.
      return base::ok();
    }

    // The value is a 32-bit integer encoding four parts:
    // flags (8 bits), block_size (in MB), retain_blocks (count), and
    // conservative_decommit_blocks (count). For example,
    // 0x01040402 sets enable_decommit_on_suspend to true, 4 MB block size,
    // 4 retain blocks, and 2 conservative decommit blocks respectively.
    // Periodic background decommit of idle blocks is always enabled for V3.
    // Passing multiple parameters encoded within a single integer is not
    // ideal, but it simplifies experiment setup in the current framework.
    //
    // - flags (8 bits):
    //   - enable_decommit_on_suspend (bit 24): When set (bit 24 is non-zero),
    //     decommits idle blocks immediately while the app is suspended.
    //   - allocate_with_page_alignment (bit 25): When set (bit 25 is
    //     non-zero), forces new OS block allocations to be page-aligned and
    //     rounded up to page sizes. Default is true.
    //   - aggressive_decommit_on_suspend (bit 26): When set (bit 26 is
    //     non-zero), aggressively decommits all idle blocks (ignoring retain
    //     window) while suspended (implies enable_decommit_on_suspend).
    //   - memset_on_reclaim (bit 27): When set (bit 27 is non-zero),
    //     memsets reclaimed blocks to 0.
    //   - mark_as_cold_on_reclaim (bit 28): When set (bit 28 is non-zero),
    //     uses MADV_COLD on reclaimed blocks.
    // - block_size (8 bits): Specifies both the initial pool capacity and the
    //   fallback allocation increment.
    // - retain_blocks (8 bits): Specifies the first `retain_blocks` blocks of
    //   the pool are kept fully committed.
    // - conservative_decommit_blocks (8 bits): Specifies the next
    //   `conservative_decommit_blocks` blocks are conservatively decommitted
    //   (e.g. using MADV_FREE).
    // Any remaining memory beyond these two windows is aggressively decommitted
    // (e.g. MADV_DONTNEED).
    // For example, if 128 MB is allocated for the memory pool, and
    // retain_blocks is set to 4 with conservative_decommit_blocks set to 2
    // (with 4 MB block size):
    //   - The first 16 MB (4 blocks) will be retained during an idle flush.
    //   - The next 8 MB (2 blocks) will be conservatively decommitted (the OS
    //     may reclaim it if under memory pressure, but it is not freed
    //     immediately).
    //   - The remaining 104 MB (26 blocks) will be aggressively decommitted
    //   (returned
    //     to the OS immediately, with virtual memory address range retained).
    //
    // Note: A value of 0 or less will not enable this feature (handled as a
    // placebo).
    uint32_t unsigned_value = static_cast<uint32_t>(value);
    uint32_t flags = unsigned_value >> 24;

    size_t block_size_mb = (unsigned_value >> 16) & 0xFF;

    Strategy::ExperimentConfig strategy_config;
    strategy_config.initial_capacity = block_size_mb * 1024 * 1024;
    strategy_config.allocation_increment = block_size_mb * 1024 * 1024;
    strategy_config.enable_decommit_on_idle = true;
    strategy_config.retain_blocks = (unsigned_value >> 8) & 0xFF;
    strategy_config.conservative_decommit_blocks = unsigned_value & 0xFF;
    strategy_config.aggressive_decommit_on_suspend = (flags & 0x04) != 0;
    strategy_config.allocate_with_page_alignment = (flags & 0x02) != 0;
    strategy_config.memset_on_reclaim = (flags & 0x08) != 0;
    strategy_config.mark_as_cold_on_reclaim = (flags & 0x10) != 0;

    bool enable_decommit_on_suspend = (flags & 0x01) != 0;

    EnableConfigurableDecommitStrategy(strategy_config,
                                       enable_decommit_on_suspend);
    return base::ok();
  }
  return base::unexpected(name + " isn't a supported setting.");
}

// static
void DecoderBufferAllocator::OnPeriodicDecommitTask(
    scoped_refptr<PeriodicDecommitState> state) {
  state->RunIfValid([](DecoderBufferAllocator* allocator) {
    base::AutoLock scoped_lock(allocator->mutex_);
    if (allocator->strategy_) {
      allocator->strategy_->TryToDecommitOneBlock();
    }
    allocator->SchedulePeriodicDecommitTask_Locked();
  });
}

// static
void DecoderBufferAllocator::EnableConfigurableDecommitStrategy(
    Strategy::ExperimentConfig strategy_config,
    bool enable_decommit_on_suspend) {
  auto* allocator = Get();
  CHECK(allocator);
  // Checking MADV_COLD support directly here simplifies experimental setup
  // without adding extra platform abstraction layers.
#if !defined(MADV_COLD)
  if (strategy_config.mark_as_cold_on_reclaim) {
    LOG(INFO) << "mark_as_cold_on_reclaim is set, but MADV_COLD is not "
                 "defined. Resetting mark_as_cold_on_reclaim to false.";
    strategy_config.mark_as_cold_on_reclaim = false;
  }
#endif  // !defined(MADV_COLD)
  if (strategy_config.aggressive_decommit_on_suspend) {
    enable_decommit_on_suspend = true;
  }
  if (enable_decommit_on_suspend) {
    // This optimization is enable only, and isn't expected to be disabled.
    allocator->decommit_on_suspend_enabled_.store(true,
                                                  std::memory_order_release);
  }
  // TODO(b/520141273): `enable_decommit_on_idle` is always true here; clean it
  // up across the call hierarchy after the experiment concludes.
  if (strategy_config.enable_decommit_on_idle) {
    // This feature is enable only, and isn't expected to be disabled.
    allocator->EnablePeriodicDecommitLoop();
  }
  allocator->UpdateAllocatorStrategy(base::BindRepeating(
      [](const Strategy::ExperimentConfig& strategy_config,
         bool enable_decommit_on_suspend, int initial_capacity,
         int allocation_unit)
          -> std::unique_ptr<DecoderBufferAllocator::Strategy> {
        LOG(INFO)
            << "DecoderBufferAllocator is using "
               "DefaultReuseAllocatorStrategy with configurable decommit. "
            << "initial_capacity (" << initial_capacity
            << ") and allocation_unit (" << allocation_unit
            << ") are ignored. Using "
            << "initial_capacity: " << strategy_config.initial_capacity << ", "
            << "allocation_increment: " << strategy_config.allocation_increment
            << ", "
            << "retain_blocks: " << strategy_config.retain_blocks << ", "
            << "conservative_decommit_blocks: "
            << strategy_config.conservative_decommit_blocks
            << ", enable_decommit_on_suspend: "
            << ToString(enable_decommit_on_suspend)
            << ", allocate_with_page_alignment: "
            << ToString(strategy_config.allocate_with_page_alignment)
            << ", aggressive_decommit_on_suspend: "
            << ToString(strategy_config.aggressive_decommit_on_suspend)
            << ", memset_on_reclaim: "
            << ToString(strategy_config.memset_on_reclaim)
            << ", mark_as_cold_on_reclaim: "
            << ToString(strategy_config.mark_as_cold_on_reclaim);

        return std::make_unique<DefaultReuseAllocatorStrategy>(strategy_config);
      },
      strategy_config, enable_decommit_on_suspend));
}

void DecoderBufferAllocator::EnsureStrategyIsCreated() {
  mutex_.AssertAcquired();
  if (strategy_) {
    return;
  }
  CHECK(!base::FeatureList::IsEnabled(
      media::kCobaltDisableDecoderBufferAllocator));

  is_strategy_switch_pending_ = false;
  is_decommit_on_pressure_strategy_ = false;

  if (!experimental_strategy_create_cb_.is_null()) {
    strategy_ = experimental_strategy_create_cb_.Run(initial_capacity_,
                                                     allocation_unit_);
    if (strategy_) {
      if (is_suspended_) {
        strategy_->SetSuspended(true);
      }
      LOG(INFO) << "Allocated " << initial_capacity_
                << " bytes for decoder buffer pool.";
      return;
    }
    LOG(WARNING) << "Failed to create the requested DecoderBufferAllocator "
                    "strategy. Falling back to default.";
  }

  if (base::FeatureList::IsEnabled(
          media::kCobaltDecoderBufferDecommitOnMemoryPressure)) {
    // Same allocator as the default strategy, but tracking idle blocks so they
    // can be returned to the OS. Keeps the platform's pool sizing.
    Strategy::ExperimentConfig strategy_config;
    strategy_config.initial_capacity = initial_capacity_;
    strategy_config.allocation_increment = allocation_unit_;
    // Idle blocks beyond the retain window are released immediately (no
    // conservative window), so RSS drops as soon as pressure is signaled.
    strategy_config.retain_blocks = static_cast<size_t>(
        std::max(0, kCobaltDecoderBufferDecommitRetainBlocks.Get()));
    strategy_config.allocate_with_page_alignment = true;
    // Idle blocks are released only from OnMemoryPressure().
    strategy_config.enable_decommit_only_on_memory_pressure = true;
    strategy_ =
        std::make_unique<DefaultReuseAllocatorStrategy>(strategy_config);
    is_decommit_on_pressure_strategy_ = true;
    LOG(INFO)
        << "DecoderBufferAllocator is using DefaultReuseAllocatorStrategy "
           "with decommit on memory pressure. initial_capacity: "
        << initial_capacity_ << ", allocation_increment: " << allocation_unit_
        << ", retain_blocks: " << strategy_config.retain_blocks
        << ", conservative_decommit_blocks: "
        << strategy_config.conservative_decommit_blocks;
    return;
  }

  strategy_ = std::make_unique<DefaultReuseAllocatorStrategy>(initial_capacity_,
                                                              allocation_unit_);
  LOG(INFO) << "DecoderBufferAllocator is using "
               "DefaultReuseAllocatorStrategy.";

  LOG(INFO) << "Allocated " << initial_capacity_
            << " bytes for decoder buffer pool.";
}

void DecoderBufferAllocator::EnablePeriodicDecommitLoop() {
  base::AutoLock scoped_lock(mutex_);
  if (periodic_decommit_state_) {
    return;
  }
  periodic_decommit_state_ = base::MakeRefCounted<PeriodicDecommitState>(this);
  SchedulePeriodicDecommitTask_Locked();
}

void DecoderBufferAllocator::StopPeriodicDecommitLoop() {
  scoped_refptr<PeriodicDecommitState> state_to_detach;
  {
    base::AutoLock scoped_lock(mutex_);
    state_to_detach = std::move(periodic_decommit_state_);
  }
  if (state_to_detach) {
    state_to_detach->Detach();
  }
}

void DecoderBufferAllocator::SchedulePeriodicDecommitTask_Locked() {
  mutex_.AssertAcquired();

  if (!periodic_decommit_state_) {
    return;
  }

  base::ThreadPool::PostDelayedTask(
      FROM_HERE,
      {base::TaskPriority::BEST_EFFORT,
       base::TaskShutdownBehavior::SKIP_ON_SHUTDOWN},
      base::BindOnce(&DecoderBufferAllocator::OnPeriodicDecommitTask,
                     periodic_decommit_state_),
      kDefaultPeriodicDecommitInterval);
}

#if !BUILDFLAG(COBALT_IS_RELEASE_BUILD)
void DecoderBufferAllocator::TryFlushAllocationLog_Locked() {
  const int kMaxOperationsPerLog = 80;

  mutex_.AssertAcquired();

  // The allocation operations may generate a few hundred log lines per second
  // and lead to missing entries on some platforms.  Grouping them helps avoid
  // missing entries, and the log index will be verified in the processing
  // script.
  if ((allocation_operation_index_ + pending_allocation_operations_count_) %
              kMaxOperationsPerLog ==
          0 ||
      strategy_->GetAllocated() == 0) {
    SB_LOG(INFO) << " Media Allocation Log: " << allocation_operation_index_
                 << pending_allocation_operations_.str();

    allocation_operation_index_ += pending_allocation_operations_count_;
    pending_allocation_operations_count_ = 0;
    // Reset the pending log
    pending_allocation_operations_.str("");
    pending_allocation_operations_.clear();
  }
}
#endif  // !BUILDFLAG(COBALT_IS_RELEASE_BUILD)

// LOCAL ONLY (lab): for media/filters and Blink, which declare it locally
// rather than take a GN dependency on //media/starboard.
void LabLogPoolState(const std::string& event) {
  DecoderBufferAllocator::LogLabPoolState(event.c_str());
}

}  // namespace media
