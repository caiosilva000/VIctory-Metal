# C56 — the world-load transition fault

Task: `C56-TRANSITION-STABILITY`, base `c35441cf`, boot #179 evidence
(`.swarm/logs/c55-boot179.stdout`, read-only).

## 1. The timeline (numbers)

| event | time | value |
|---|---|---|
| last frame telemetry before the stall | `09:22:17.797795` | frame 2412, `presents=2412/0`, `submits=11874/0`, `registered=…/14943 psos` |
| first new native registration | `09:22:17.824709` | id 14944 |
| frame 2414 first-bind begins | `09:22:18.35` (`at_ms=89577`) | first of 56 `first_bind slow` lines from threads 3–7 |
| last registration before the fault | `09:22:48.087589` | id 17588 |
| title fault | `≈09:22:48.088` | `write 0x0` at `victory-image+0x23cf683` |

* Burst window: **30.263 s** (`09:22:17.8247` → `09:22:48.0876`).
* PSO delta: **2,645 ids** (`14,943` → `17,588`); 2,642 unique ids (three id
  gaps). Registered stills: 2,735 ids in the full window, but only 2,642 before
  the fault.
* Derived cost: **11.44 ms per PSO** (`30.263 s / 2,645`).
* Frames presented in the window: **zero** (the last window completed at frame
  2412; frame 2414 never finished). `first_bind slow` per call: median
  **1,105 ms**, max **1,386 ms**, 56 lines.
* Nothing else failed inside the window. The last telemetry line still reads
  `submits=11874/0 ok/refused`, `presents=2412/0`, `host_errors=0`,
  `call_failures=0`, `sessions_lost=0`, `fences_released_on_restart=0`,
  `refusals=[]`, `unknown_handle_sites=0`, `named_submit_refusals=[]`.
  The pre-existing 153 PSO refusals (`compute/translation=132`,
  `graphics/host-cannot-register=20`, `mesh/host-translation=1`) were already
  counted 30 s earlier.

**Is the 30 s burst the cause?** The burst duration is fully explained by
serialising 2,645 compiles (2,645 × 11.44 ms = 30.26 s), and the fault lands at
the end of that stall. But the burst *size* is not the trigger: the same fault
address appeared after only 541 presents and 10 pipelines (Cycle 34 boot #74),
and after 2,268 presents / 371 translations (Cycle 39 boot #94). The common
factor in every measurement is a long single-frame stall / loading transition,
not a PSO count. Treat "the serialized stall trips a title-side watchdog" as the
leading, numeric hypothesis; it is not proven because no boot may be run here.

## 2. What the fault actually is

The faulting instruction is **not** a dereference of a pointer this shim
returned. It is the title's own deliberate termination marker:

```text
RVA 0x23cf683   movl $0x4d8bd421, 0x0     ; absolute store to address 0
```

The function containing it (`[0x23cf620, 0x23cf693)` per `.pdata`) calls RVA
`0x2214950`, the title's crash-dump writer, which builds the wide strings
`D:\LocalDumps` (RVA `0x678d1ca`) and `.dmp` (RVA `0x678d242`), then falls into
the marker store. Its return address `0x2215c35` is inside the title's
crash-reporter routine `[0x2215a60, 0x2215e09)`, whose own tail is
`movl $0,0x0; int3`. The routine runs on a thread spawned once by `0x2215a20`,
whose only caller (`0x21b5ce0`) then calls `GetCurrentProcess` and
`SetProcessPriorityBoost`. The routine measures
pointer-chase latency over a 64-entry, `0x48`-stride table with
`QueryPerformanceCounter` around a 1000 µs sleep, compares elapsed time to
`2.0 ms` and **calls the crash hook when a measurement reaches `300.0 ms`**
(threshold at RVA `0x6159e20`). So the reported `write 0x0` is the title
terminating itself through its crash/WER path after its own diagnostic check
tripped; it is not a null handle from `victory-gpu`.

### The null-success candidates, tested against the log

| candidate | evidence | verdict |
|---|---|---|
| `Map` on a resource with no host backing | no `map-without-backing` warning; `call_failures=0` | not the fault |
| `Map` on a null resource | no `map-without-resource` | not the fault |
| `GetGpuVirtualAddress` returning 0 | no `zero-gpu-address` / `address-without-resource` | not the fault |
| buffer/target registration refused | one `buffer-registration-refused total=1` at `09:20:48`, answered `S_FALSE` on a valid resource | not the fault |
| `CreatePipelineState` refused PSO object | C42 fail-safe: every creation path returns a non-null COM object; `compute_dispatch_refused=0`, `draws_refused=0` | not the fault |
| `GetCachedBlob` / pipeline-library serialisation | no such call in the shim; zero `method not implemented` lines | not exercised |
| any `Create*` = `S_OK` with null | `method not implemented` count 0; `call_failures=0`; `hand_out` answers `S_FALSE`/`E_NOINTERFACE` on a null out | not observed |

The two repeating warnings are named refusals, not null successes:
`no shared xmem range for 0x44a00000+4294967296` (138 in the window) and
`title-mapped address has no host-visible backing`, plus the dropped-command
census (147 `dropped on its own`, 62 closed-list drops). They explain scene
coverage, not a null pointer.

## 3. `0x44a00000+4294967296` is the wire length cap, not arithmetic

`4294967296` is `MAX_RESOURCE_LEN = 1 << 32`, the wire's largest binding
length. An unbounded RDNA 2 `V#` (`NUM_RECORDS=0xFFFFFFFF`, stride 4) decodes to
address `0x44a00000` and length `1 << 32`; the address is composed from all 48
bits. A 32-bit truncation re-expanded with `2^32` would have reported
`0x144a00000` as the address. The exact pair is pinned by
`crates/victory-gpu/tests/c56_transition_stability.rs` and by a
`victory-hle::modules::xmem::share` unit test that proves the seam passes
`(address, len)` through as two `u64`s.

## 4. What changed

* `crates/victory-metal/src/macos/registry/binary_archive.rs` — the ADR-217
  compile gate now admits **`DEFAULT_CONCURRENT_COMPILE_SESSIONS = 2`** sessions
  at once, bounded by **`MAX_CONCURRENT_COMPILE_SESSIONS = 4`** and
  `VICTORY_METAL_COMPILE_SESSIONS` (clamped, read once). New counted fields:
  `cap`, `waited_us`; `peak_active` must be `<= cap`, and `violations` counts
  any breach. `libraries_outside_session` / `functions_outside_session` are
  unchanged and still must be `0`. The file is *not* one of the reserved
  `macos/{registry,render,device}.rs` files, so it is changed here rather than
  left as a patch; if the registry worker also edits it, take this diff as the
  `c56-transition.patch` equivalent.
* `crates/victory-metal/tests/c54_compile_stability_gpu.rs` — the ADR-217 proof
  now asserts `peak_active <= cap` and prints `cap`/`waited_ms`.
* `crates/victory-gpu/src/native_metal/telemetry.rs` — every frame telemetry
  line now carries **`null_success_refusals=[class=count; …]`**, the C55
  fail-closed census under one greppable name (empty list when clean).
* `crates/victory-gpu/src/native_metal/queue.rs` — test-only `reset()` for that
  counter.
* Tests: `crates/victory-gpu/tests/c56_transition_stability.rs` (4 tests) and
  the new `compile_gate_admits_every_session_under_its_cap` unit test.

## 5. What the next boot must show (the named proof)

1. Host shutdown line:
   `compile_gate_sessions … peak_active=2 cap=2 violations=0 … waited_ms=…`
   (pre-fix: `peak_active=1`). If `peak_active` stays `1`, the gate change is
   not live.
2. Guest frame telemetry: `null_success_refusals=[]` throughout the transition
   (the one pre-existing `buffer-registration-refused` may appear; it is not
   this fault).
3. `first_bind slow` still reports ~11 ms per PSO, but the world-load burst
   should finish in ~15 s instead of 30.26 s (`c56trans verdict: … serial_s=30.26
   cap=2 capped_s=15.13`).
4. **The decisive observation:** frames continue past 2,412 and there is no
   `first-chance exception 0xc0000005 at victory-image+0x23cf683`. If the fault
   still occurs, the serialized-compile hypothesis is falsified and the trigger
   is title-side.

## 6. The one measurement still missing (why this is PARTIAL)

The title's crash reporter writes a `victory-*.crash.log` into its data temp
directory (`…/data/7952987A/temp/`, one retained example names `Frame`,
`Streaming Requests`, `Paused`, `Game Running Time`). Boot #179's session
directory was removed, so its report is gone. The next seeded boot must run with
the launcher's `--keep-session` (or copy `t:\victory-*.crash.log` before
cleanup) and read that file: its `Frame`/`Streaming Requests`/`Paused` fields
name which subsystem invoked the fatal path. Without that file the trigger is a
strong hypothesis, not a proven predicate.
