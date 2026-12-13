# Common bare-metal benchmark runtime

This small runtime supplies the shared memory/launch contract for reviewed
FP64 benchmark kernels. It is not libc, an operating system, MPI, an OpenMP
runtime, a general C++ ABI, or a complete HPL/HPCG port.

## Build and layout

`layout.resolve_layout(code_bytes, data_bytes, threads, stack_bytes=1024,
heap_bytes=4096, guard_bytes=64)` returns a checked dictionary.
`write_linker(path, layout)` and `write_config(path, layout)` generate the
linker script and `BENCH_*` configuration header; `write_layout(directory,
layout)` writes both and a JSON manifest. Compile **every** startup/runtime/
program object with `-include` of the same generated header. Link-time
assertions reject differing participant, stack, guard, and heap dimensions.
The integrated root workflow accepts power-of-two code and data region sizes
(`memory.code_bytes`, `memory.data_bytes`) from 64 KiB through 1 MiB; its FP64
defaults are 128 KiB and 256 KiB respectively.
They do not change the separately configured LSU transaction width.

The target ABI is RV32 `ilp32d` (RVV, Carillon) or `ilp32` with the odd f registers reserved (GPU and MIMD,
which keep FP64 values in even/odd register pairs; `workloads/compiler/fp64_build.py`), without libc; every
object of one image uses the same ABI. Use `-ffreestanding
-fno-builtin -fno-pic -fno-pie -msmall-data-limit=0 -mno-relax`, disable
automatic vectorization, and disable linker relaxation. The builders pass
`-Wl,--no-check-sections`; the generated linker itself checks the code and data
region capacities and all real overlaps.
The emitted binary
must still pass the per-core ISA audit: even simple C can introduce unsupported
instructions or helper calls. The runtime deliberately uses LB/SB for byte
copies, word-sized volatile control state, and no atomics or integer multiply.

Each core has one main memory with one address space and one image
(`main_memory_map`). `.text` starts at address zero in the code region
`[0, code_bytes)`; `.rodata` is deliberately grouped into `.data` in the data
region, which starts at `DATA_BASE = max(code_bytes, data_bytes)` and has
`data_bytes` bytes; main memory is `2 × DATA_BASE` bytes. The image is the whole
ELF loaded at its addresses; startup zeros BSS but does not copy initialized
data. The fixed MMIO hole is `DATA_BASE + [0xffc0, 0x10000)` (`uart_tx`,
`fromhost`, `tohost` at `DATA_BASE + 0xffe0/0xfff0/0xfff8`). For a 64 KiB data
region, static data starts at `DATA_BASE + 0x100` and stacks end at
`DATA_BASE + 0xffc0`. For a larger data region, data starts at
`DATA_BASE + 0x10000` and stacks end at the top of the data region; its lower
64 KiB is intentionally reserved. Linker assertions prevent static
data/heap/stack collisions and disallow constructors, TLS, GOT, and PLT.

Each architectural hart has one private downward-growing stack. RVV vector
elements are **not** scalar harts: RVV normally passes `threads=1`; GPU and
Carillon use their participating scalar contexts. Stack stride includes the
bottom guard. Startup fills every stack word with `0xa5a5a5a5` before calls;
`bench_finish` checks the configured bottom guard. This detects corruption,
not every possible overflow, and is not memory protection. Static `.su`
stack-use checking remains required; the builder conservatively sums all
function frames, rejects dynamic stack records, and compares with usable
stack capacity. Only reviewed nonrecursive programs are supported; this sum
does not bound arbitrary recursive code and is not a full stack-safety proof.

## Runtime API

`startup.S` reads `mhartid`, initializes that hart's stack, invokes
`bench_bootstrap(tid)`, calls `main(unsigned tid)`, and passes its result to
`bench_finish(tid, status)`. Only hart zero writes the aggregate result to
`tohost`; all participants publish completion first. Return `BENCH_PASS` (1)
for success. Zero status, guard failure, and any worker's error cannot be
mistaken for global success. Inactive harts stop before using a stack.

`bench_barrier(tid, generation)` provides a reusable all-participant barrier:
each hart writes its own slot and waits for all slots to reach the requested
nonzero, strictly increasing generation. Callers must agree on each generation;
skips are allowed but wraparound and mismatched participation are not. No
counter is incremented jointly, so there are no atomic instructions. This
depends on the **current ordered, uncached common LSU** and compiler barriers;
it is not valid automatically under a weakly ordered/cache-bearing memory
system. The native test uses host acquire/release atomics only to test the
software protocol; it does not prove target RTL ordering. Completion uses
separate `bench_finished`/`bench_status` arrays, not barrier generations.

`bench_roi_begin/end(tid)` set the existing `measurement_start/end` word
arrays for the external harness. They are markers, not a target clock API.
The harness supplies cycle measurements; no wall-clock/MPI timer is promised.

`bench_alloc(bytes, alignment)` is a bounded, aligned arena allocator **only
for hart zero during initialization**. Zero-size, non-power-of-two alignment,
overflow, and exhaustion return NULL. There is no free, reset, or concurrent
allocation. Publish initialized pointers through a barrier, and call
`bench_arena_seal()` before parallel work. `bench_memcpy`, `bench_memmove`,
and `bench_memset` (also available under their standard symbol names) supply
only memory primitives, not a full C library. Copy overlap requires memmove.

Manifest-visible ELF symbols include `__bench_stack_top/bottom`,
`__bench_stack_bytes`, `__bench_guard_bytes`, `__bench_heap_start/end`,
`__bench_threads`, `bench_participants`, `bench_guard_pattern`,
`bench_status`, `bench_finished`, `bench_barrier_generation`, and ROI arrays.

## Checks

Run `python3 -m unittest workloads.tests.test_common_benchmark_runtime -v`.
The tests cover layout rejection, native 1/8/32-thread repeated barriers,
memory operations including high-bit bytes and overlap, allocator limits,
worker/guard failure aggregation, RV32I-compatible object/link generation,
static stack reports, ELF layout, and configuration mismatch rejection.
They do not launch RTL or EDA.

`smoke.c` is a separate RTL-integration workload, not a performance result.
It exercises all these runtime paths with eight two-phase rounds and exposes
`BENCH_SMOKE_CORRUPT_GUARD` and `BENCH_SMOKE_FAIL_LAST_THREAD` negative builds.
The first corrupts the last hart's bottom stack guard; the second makes only
that hart fail, checking that hart-zero completion cannot hide worker errors.
