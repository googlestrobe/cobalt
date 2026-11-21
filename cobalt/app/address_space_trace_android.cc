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

#include "cobalt/app/address_space_trace_android.h"

#include <android/log.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <unwind.h>

#include <algorithm>
#include <atomic>
#include <string>
#include <utility>

#include "base/command_line.h"
#include "base/strings/string_number_conversions.h"
#include "build/build_config.h"
#include "partition_alloc/address_space_randomization.h"  // nogncheck
#include "partition_alloc/partition_root.h"  // nogncheck
#include "partition_alloc/shim/allocator_shim_default_dispatch_to_partition_alloc.h"  // nogncheck

// The linker redirects every reference to mmap/mmap64/munmap/mremap inside
// libchrobalt to the __wrap_ functions below; __real_ names the libc symbol.
extern "C" {
// mmap's offset is a long in the ABI (32 bits on arm32) whatever
// _FILE_OFFSET_BITS says; mmap64's is 64 bits.
void* __real_mmap(void* addr, size_t len, int prot, int flags, int fd,
                  long off);
void* __real_mmap64(void* addr, size_t len, int prot, int flags, int fd,
                    off64_t off);
int __real_munmap(void* addr, size_t len);
void* __real_mremap(void* old_addr, size_t old_len, size_t new_len, int flags,
                    ...);
}

namespace cobalt {
namespace {

constexpr char kTraceSwitch[] = "address-space-trace";
constexpr char kSqueezeLeaveSwitch[] = "address-space-squeeze-leave-mb";
constexpr char kSqueezeChunkSwitch[] = "address-space-squeeze-chunk-mb";
// Squeeze variants (Validation Lead). "top" (default) reserves top-down
// chunks until X MB is left, which also fills PartitionAlloc's random-hint
// window [0x20000000, 0x60000000). "frag" reserves every free hole in
// --address-space-squeeze-hole-mb chunks and then releases chunks chosen at
// random (--address-space-squeeze-seed) until X MB is free, so the free space
// is scattered over the whole address space in holes of that size.
constexpr char kSqueezeModeSwitch[] = "address-space-squeeze-mode";
constexpr char kSqueezeHoleSwitch[] = "address-space-squeeze-hole-mb";
constexpr char kSqueezeSeedSwitch[] = "address-space-squeeze-seed";
constexpr uintptr_t kHintWindowLo = 0x20000000;
constexpr uintptr_t kHintWindowHi = 0x60000000;
constexpr char kTag[] = "ASTRACE";

constexpr size_t kMapThreshold = 512 * 1024;
constexpr size_t kUnmapThreshold = 64 * 1024;
constexpr int kMaxFrames = 28;
// Frames inside this file (AppendStack, LogMapping, AfterMap, __wrap_*) are
// kept, since inlining varies; the analysis drops them by symbol.
constexpr int kSkipFrames = 0;
constexpr size_t kMiB = 1024 * 1024;

std::atomic<bool> g_trace{false};
std::atomic<uint32_t> g_seq{0};
// Written once in InitAddressSpaceInstrument; read on any thread.
std::atomic<uintptr_t> g_lib_base{0};
std::atomic<uintptr_t> g_lib_end{0};

// Nothing on the logging path may call a wrapped function or allocate:
// snprintf into a stack buffer, _Unwind_Backtrace (EHABI tables, no mmap) and
// __android_log_write (a socket write) don't.

struct UnwindState {
  uintptr_t* pcs;
  int count;
  int skip;
};

_Unwind_Reason_Code UnwindCallback(_Unwind_Context* context, void* arg) {
  UnwindState* state = static_cast<UnwindState*>(arg);
  uintptr_t pc = _Unwind_GetIP(context);
  if (!pc) {
    return _URC_END_OF_STACK;
  }
  if (state->skip > 0) {
    state->skip--;
    return _URC_NO_REASON;
  }
  state->pcs[state->count++] = pc;
  return state->count >= kMaxFrames ? _URC_END_OF_STACK : _URC_NO_REASON;
}

uint32_t NowMs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint32_t>(static_cast<uint64_t>(ts.tv_sec) * 1000 +
                               ts.tv_nsec / 1000000);
}

// Appends the stack as comma-separated libchrobalt offsets ("+1a2b3c"), or
// absolute addresses ("@b6f00000") for frames outside libchrobalt.
int AppendStack(char* buf, int pos, int size) {
  uintptr_t pcs[kMaxFrames];
  UnwindState state = {pcs, 0, kSkipFrames};
  _Unwind_Backtrace(UnwindCallback, &state);
  pos += snprintf(buf + pos, size - pos, " st=");
  const uintptr_t lib_base = g_lib_base.load(std::memory_order_relaxed);
  const uintptr_t lib_end = g_lib_end.load(std::memory_order_relaxed);
  for (int i = 0; i < state.count && pos < size - 16; ++i) {
    uintptr_t pc = pcs[i];
    if (pc >= lib_base && pc < lib_end) {
      pos += snprintf(buf + pos, size - pos, "%s+%zx", i ? "," : "",
                      static_cast<size_t>(pc - lib_base));
    } else {
      pos += snprintf(buf + pos, size - pos, "%s@%zx", i ? "," : "",
                      static_cast<size_t>(pc));
    }
  }
  return pos;
}

// kind: 'M' map, 'F' failed map/remap, 'R' remap.
void LogMapping(char kind,
                void* hint,
                size_t old_len,
                size_t len,
                int prot,
                int flags,
                int fd,
                void* result,
                int err) {
  char buf[1024];
  int pos = snprintf(
      buf, sizeof(buf),
      "%c n=%u t=%u tid=%d sz=%zu old=%zu prot=%d fl=0x%x fd=%d hint=%zx "
      "addr=%zx err=%d",
      kind, g_seq.fetch_add(1, std::memory_order_relaxed), NowMs(), gettid(),
      len, old_len, prot, flags, fd, reinterpret_cast<size_t>(hint),
      result == MAP_FAILED ? 0 : reinterpret_cast<size_t>(result), err);
  AppendStack(buf, pos, sizeof(buf));
  __android_log_write(ANDROID_LOG_INFO, kTag, buf);
}

void AfterMap(void* hint,
              size_t len,
              int prot,
              int flags,
              int fd,
              void* result) {
  int saved_errno = errno;
  if (result == MAP_FAILED &&
      !((flags & 0x100000 /* MAP_FIXED_NOREPLACE */) && saved_errno == EEXIST)) {
    // Failures are logged whether or not tracing is on: they are rare and they
    // are the event under study. MAP_FIXED_NOREPLACE probes that find their
    // address taken (c1-2e stepping) are expected, not failures.
    LogMapping('F', hint, 0, len, prot, flags, fd, result, saved_errno);
  } else if (len >= kMapThreshold &&
             g_trace.load(std::memory_order_relaxed)) {
    LogMapping('M', hint, 0, len, prot, flags, fd, result, 0);
  }
  errno = saved_errno;
}

int FindLibraryEnd(struct dl_phdr_info* info, size_t, void*) {
  if (info->dlpi_addr != g_lib_base.load(std::memory_order_relaxed)) {
    return 0;
  }
  uintptr_t end = 0;
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr)& ph = info->dlpi_phdr[i];
    if (ph.p_type == PT_LOAD) {
      uintptr_t seg_end = info->dlpi_addr + ph.p_vaddr + ph.p_memsz;
      if (seg_end > end) {
        end = seg_end;
      }
    }
  }
  g_lib_end.store(end, std::memory_order_relaxed);
  return 1;
}


// Sums the gaps between mappings below the main thread's stack, which is the
// space mmap(NULL, ...) allocates from top-down.
void MeasureFreeSpace(size_t* free_bytes, size_t* largest_gap) {
  *free_bytes = 0;
  *largest_gap = 0;
  std::string maps;
  int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return;
  }
  char chunk[16384];
  ssize_t n;
  while ((n = read(fd, chunk, sizeof(chunk))) > 0) {
    maps.append(chunk, static_cast<size_t>(n));
  }
  close(fd);
  uintptr_t prev_end = 0x8000;  // mmap_min_addr on Android.
  size_t line_start = 0;
  while (line_start < maps.size()) {
    size_t line_end = maps.find('\n', line_start);
    if (line_end == std::string::npos) {
      line_end = maps.size();
    }
    const char* line = maps.c_str() + line_start;
    char* dash = nullptr;
    uintptr_t start = strtoul(line, &dash, 16);
    uintptr_t end = (dash && *dash == '-') ? strtoul(dash + 1, nullptr, 16) : 0;
    if (start > prev_end) {
      size_t gap = start - prev_end;
      *free_bytes += gap;
      if (gap > *largest_gap) {
        *largest_gap = gap;
      }
    }
    if (end > prev_end) {
      prev_end = end;
    }
    if (memmem(line, line_end - line_start, "[stack]", 7)) {
      break;
    }
    line_start = line_end + 1;
  }
}

size_t FreeInHintWindow();

// `credit` is address space already set aside but still free for the process's
// own use (the unused part of the c1 super-page regions). It counts toward
// `leave_mb`, so arms with and without regions get the same total budget.
void Squeeze(size_t leave_mb, size_t chunk_mb, size_t credit) {
  size_t free_before, largest_before;
  MeasureFreeSpace(&free_before, &largest_before);
  size_t leave = leave_mb * kMiB;
  leave = leave > credit ? leave - credit : 0;
  size_t target = free_before > leave ? free_before - leave : 0;
  size_t chunk = (chunk_mb ? chunk_mb : 8) * kMiB;
  size_t reserved = 0;
  int chunks = 0;
  while (reserved < target) {
    size_t want = chunk;
    if (target - reserved < want) {
      want = (target - reserved) & ~(static_cast<size_t>(getpagesize()) - 1);
      if (!want) {
        break;
      }
    }
    void* p = __real_mmap(nullptr, want, PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
      if (chunk <= kMiB) {
        break;
      }
      chunk /= 2;
      continue;
    }
    // PR_SET_VMA / PR_SET_VMA_ANON_NAME; ignored on kernels without it.
    prctl(0x53564d41, 0, reinterpret_cast<unsigned long>(p), want,
          reinterpret_cast<unsigned long>("as-squeeze"));
    reserved += want;
    chunks++;
  }
  size_t free_after, largest_after;
  MeasureFreeSpace(&free_after, &largest_after);
  char buf[320];
  snprintf(buf, sizeof(buf),
           "S mode=top leave_mb=%zu chunk_mb=%zu free_before_mb=%zu "
           "largest_before_mb=%zu reserved_mb=%zu chunks=%d "
           "free_after_mb=%zu largest_after_mb=%zu credit_mb=%zu window_free_mb=%zu",
           leave_mb, chunk_mb ? chunk_mb : 8, free_before / kMiB, largest_before / kMiB,
           reserved / kMiB, chunks, free_after / kMiB, largest_after / kMiB,
           credit / kMiB, FreeInHintWindow() / kMiB);
  __android_log_write(ANDROID_LOG_INFO, kTag, buf);
}

// Free bytes inside the random-hint window, from /proc/self/maps.
size_t FreeInHintWindow() {
  std::string maps;
  int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return 0;
  }
  char chunk[16384];
  ssize_t n;
  while ((n = read(fd, chunk, sizeof(chunk))) > 0) {
    maps.append(chunk, static_cast<size_t>(n));
  }
  close(fd);
  size_t free_bytes = 0;
  uintptr_t prev_end = kHintWindowLo;
  size_t line_start = 0;
  while (line_start < maps.size()) {
    size_t line_end = maps.find('\n', line_start);
    if (line_end == std::string::npos) {
      line_end = maps.size();
    }
    const char* line = maps.c_str() + line_start;
    char* dash = nullptr;
    uintptr_t start = strtoul(line, &dash, 16);
    uintptr_t end = (dash && *dash == '-') ? strtoul(dash + 1, nullptr, 16) : 0;
    uintptr_t s0 = std::max(start, kHintWindowLo);
    if (s0 > prev_end && prev_end < kHintWindowHi) {
      free_bytes += std::min(s0, kHintWindowHi) - prev_end;
    }
    if (end > prev_end) {
      prev_end = end;
    }
    if (prev_end >= kHintWindowHi) {
      break;
    }
    line_start = line_end + 1;
  }
  if (prev_end < kHintWindowHi) {
    free_bytes += kHintWindowHi - prev_end;
  }
  return free_bytes;
}

// xorshift32; deterministic per seed, no allocation.
uint32_t NextRandom(uint32_t* state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

// `credit` counts toward `leave_mb` as in Squeeze().
void SqueezeFrag(size_t leave_mb, size_t hole_mb, uint32_t seed,
                 size_t credit) {
  size_t free_before, largest_before;
  MeasureFreeSpace(&free_before, &largest_before);
  const size_t hole = (hole_mb ? hole_mb : 16) * kMiB;
  // Up to 4 GiB / 1 MiB chunks; static so nothing is allocated here.
  constexpr int kMaxChunks = 4096;
  static void* chunks[kMaxChunks];
  static size_t sizes[kMaxChunks];
  int count = 0;
  size_t reserved = 0;
  size_t want = hole;
  // Reserve everything the kernel will give, in hole-sized chunks first, then
  // halving down to 1 MiB for the remainders.
  while (count < kMaxChunks) {
    void* p = __real_mmap(nullptr, want, PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
      if (want <= kMiB) {
        break;
      }
      want /= 2;
      continue;
    }
    prctl(0x53564d41, 0, reinterpret_cast<unsigned long>(p), want,
          reinterpret_cast<unsigned long>("as-squeeze"));
    chunks[count] = p;
    sizes[count] = want;
    count++;
    reserved += want;
  }
  // Release random hole-sized chunks until leave_mb is free again.
  uint32_t state = seed ? seed : 0x9e3779b9u;
  int full = 0;
  for (int i = 0; i < count; ++i) {
    if (sizes[i] == hole) {
      chunks[full] = chunks[i];
      sizes[full] = sizes[i];
      full++;
    }
  }
  // Whatever the reservation couldn't take (sub-MiB slivers) is free already.
  size_t residual, residual_largest;
  MeasureFreeSpace(&residual, &residual_largest);
  size_t released = residual;
  size_t leave = leave_mb * kMiB;
  leave = leave > credit ? leave - credit : 0;
  int holes = 0;
  for (int i = full - 1; i >= 0 && released < leave; --i) {
    int j = static_cast<int>(NextRandom(&state) % static_cast<uint32_t>(i + 1));
    std::swap(chunks[i], chunks[j]);
    __real_munmap(chunks[i], hole);
    released += hole;
    holes++;
  }
  size_t free_after, largest_after;
  MeasureFreeSpace(&free_after, &largest_after);
  char buf[320];
  snprintf(buf, sizeof(buf),
           "S mode=frag leave_mb=%zu hole_mb=%zu seed=%u free_before_mb=%zu "
           "largest_before_mb=%zu reserved_mb=%zu chunks=%d released_holes=%d "
           "free_after_mb=%zu largest_after_mb=%zu credit_mb=%zu window_free_mb=%zu",
           leave_mb, hole / kMiB, seed, free_before / kMiB,
           largest_before / kMiB, (reserved - (released - residual)) / kMiB, count, holes,
           free_after / kMiB, largest_after / kMiB, credit / kMiB,
           FreeInHintWindow() / kMiB);
  __android_log_write(ANDROID_LOG_INFO, kTag, buf);
}

size_t SwitchAsSize(const base::CommandLine& cl, const char* name) {
  unsigned value = 0;
  if (!base::StringToUint(cl.GetSwitchValueASCII(name), &value)) {
    return 0;
  }
  return std::min<size_t>(value, 4095);  // MiB; keeps value * kMiB in range
}

}  // namespace

void InitAddressSpaceInstrument() {
  const base::CommandLine& cl = *base::CommandLine::ForCurrentProcess();
  Dl_info info;
  if (dladdr(reinterpret_cast<void*>(&InitAddressSpaceInstrument), &info) &&
      info.dli_fbase) {
    g_lib_base.store(reinterpret_cast<uintptr_t>(info.dli_fbase),
                     std::memory_order_relaxed);
    dl_iterate_phdr(FindLibraryEnd, nullptr);
  }
  bool trace = cl.HasSwitch(kTraceSwitch);
  char buf[160];
  snprintf(buf, sizeof(buf),
           "I trace=%d lib_base=%zx lib_end=%zx", trace ? 1 : 0,
           static_cast<size_t>(g_lib_base.load(std::memory_order_relaxed)),
           static_cast<size_t>(g_lib_end.load(std::memory_order_relaxed)));
  __android_log_write(ANDROID_LOG_INFO, kTag, buf);
  if (cl.HasSwitch(kSqueezeLeaveSwitch)) {
    // No pre-reserved placement regions in this build (no super-page or V8
    // page regions), so nothing to credit toward leave-mb.
    const size_t credit = 0;
    if (cl.GetSwitchValueASCII(kSqueezeModeSwitch) == "frag") {
      unsigned seed = 0;
      base::StringToUint(cl.GetSwitchValueASCII(kSqueezeSeedSwitch), &seed);
      SqueezeFrag(SwitchAsSize(cl, kSqueezeLeaveSwitch),
                  SwitchAsSize(cl, kSqueezeHoleSwitch), seed, credit);
    } else {
      Squeeze(SwitchAsSize(cl, kSqueezeLeaveSwitch),
              SwitchAsSize(cl, kSqueezeChunkSwitch), credit);
    }
  }
  g_trace.store(trace, std::memory_order_relaxed);
}

}  // namespace cobalt

extern "C" {

__attribute__((visibility("hidden"))) void* __wrap_mmap(void* addr,
                                                        size_t len,
                                                        int prot,
                                                        int flags,
                                                        int fd,
                                                        long off) {
  void* result = __real_mmap(addr, len, prot, flags, fd, off);
  cobalt::AfterMap(addr, len, prot, flags, fd, result);
  return result;
}

__attribute__((visibility("hidden"))) void* __wrap_mmap64(void* addr,
                                                          size_t len,
                                                          int prot,
                                                          int flags,
                                                          int fd,
                                                          off64_t off) {
  void* result = __real_mmap64(addr, len, prot, flags, fd, off);
  cobalt::AfterMap(addr, len, prot, flags, fd, result);
  return result;
}

__attribute__((visibility("hidden"))) int __wrap_munmap(void* addr,
                                                        size_t len) {
  int result = __real_munmap(addr, len);
  if (len >= cobalt::kUnmapThreshold &&
      cobalt::g_trace.load(std::memory_order_relaxed)) {
    int saved_errno = errno;
    char buf[128];
    snprintf(buf, sizeof(buf), "U n=%u t=%u addr=%zx sz=%zu rc=%d",
             cobalt::g_seq.fetch_add(1, std::memory_order_relaxed),
             cobalt::NowMs(), reinterpret_cast<size_t>(addr), len, result);
    __android_log_write(ANDROID_LOG_INFO, cobalt::kTag, buf);
    errno = saved_errno;
  }
  return result;
}

__attribute__((visibility("hidden"))) void* __wrap_mremap(void* old_addr,
                                                          size_t old_len,
                                                          size_t new_len,
                                                          int flags,
                                                          ...) {
  void* new_addr = nullptr;
  if (flags & MREMAP_FIXED) {
    va_list ap;
    va_start(ap, flags);
    new_addr = va_arg(ap, void*);
    va_end(ap);
  }
  void* result = __real_mremap(old_addr, old_len, new_len, flags, new_addr);
  int saved_errno = errno;
  if (result == MAP_FAILED) {
    cobalt::LogMapping('F', old_addr, old_len, new_len, -1, flags, -1, result,
                       saved_errno);
  } else if ((old_len >= cobalt::kMapThreshold ||
              new_len >= cobalt::kMapThreshold) &&
             cobalt::g_trace.load(std::memory_order_relaxed)) {
    cobalt::LogMapping('R', old_addr, old_len, new_len, -1, flags, -1, result,
                       0);
  }
  errno = saved_errno;
  return result;
}

}  // extern "C"
