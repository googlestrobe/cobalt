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

#ifndef COBALT_APP_ADDRESS_SPACE_TRACE_ANDROID_H_
#define COBALT_APP_ADDRESS_SPACE_TRACE_ANDROID_H_

// Address-space measurement instrument for 32-bit Android (LOCAL ONLY, not for
// upstream as written). libchrobalt is linked with -Wl,--wrap=mmap (and
// mmap64, munmap, mremap), so every mapping call made from code linked into
// libchrobalt passes through this file. Calls made inside other libraries
// (libc's own malloc, ART, MediaCodec, GPU drivers) are not seen.
//
// Switches (read once in BasicStartupComplete):
//   --address-space-trace
//       Logs to logcat, tag ASTRACE:
//         M  every mmap/mmap64 of >= 512 KiB, with size, flags, result and
//            the caller stack as libchrobalt offsets;
//         R  every mremap whose old or new size is >= 512 KiB;
//         U  every munmap of >= 64 KiB (to pair with M offline);
//         F  every failed mmap or mremap of any size, with stack.
//   --address-space-squeeze-leave-mb=X [--address-space-squeeze-chunk-mb=C]
//       At startup, reserves PROT_NONE chunks of C MiB (default 8) until
//       about X MiB of the process's free address space below the stack
//       remains. The chunks are named "[anon:as-squeeze]" and never freed.
//       Logs one ASTRACE S line with before and after totals.
//   b1 (no random hints) is the port's
//   CobaltPartitionAllocSuperPageRegions_no_random_hint param (bottom-up mode).

namespace cobalt {

// Reads the switches above and applies them. Call once, early, on the main
// thread, after base::CommandLine is initialized.
void InitAddressSpaceInstrument();

}  // namespace cobalt

#endif  // COBALT_APP_ADDRESS_SPACE_TRACE_ANDROID_H_
