"""Checked main-memory/stack layout for the common benchmark runtime.

One main memory, one address space (main_memory_map): code and read-only code-side data in
[0, code_bytes), the data region [data_base, data_base + data_bytes) above it. data_base is a
multiple of data_bytes, so every offset inside the data region keeps its low address bits.
"""
from __future__ import annotations

import json
from pathlib import Path

# Offsets inside the data region: the host words and the hole around them.
MMIO_OFFSET_START = 0xFFC0
MMIO_OFFSET_END = 0x10000
TOHOST_OFFSET, FROMHOST_OFFSET, UART_TX_OFFSET = 0xFFF8, 0xFFF0, 0xFFE0
GUARD_PATTERN = 0xA5A5A5A5
MemoryLayout = dict[str, int]


def main_memory_map(code_bytes: int, data_bytes: int) -> dict[str, int]:
    """Placement of the code and data regions in the one main memory of a core.

    data_base = max(code_bytes, data_bytes): at least the code region and a multiple of the data region;
    main_bytes is the power of two that covers both regions."""
    for name, value, minimum in (("code_bytes", code_bytes, 256), ("data_bytes", data_bytes, MMIO_OFFSET_END)):
        if type(value) is not int or value < minimum or value > 1 << 30 or value & (value - 1):
            raise ValueError(f"{name} must be a power of two in [{minimum},2^30]")
    base = max(code_bytes, data_bytes)
    return {"code_bytes": code_bytes, "data_bytes": data_bytes, "data_base": base, "main_bytes": 2 * base,
            "tohost": base + TOHOST_OFFSET, "fromhost": base + FROMHOST_OFFSET, "uart_tx": base + UART_TX_OFFSET,
            "mmio_start": base + MMIO_OFFSET_START, "mmio_end": base + MMIO_OFFSET_END}


def resolve_layout(code_bytes: int, data_bytes: int, threads: int,
                   stack_bytes: int = 1024, heap_bytes: int = 4096,
                   guard_bytes: int = 64) -> MemoryLayout:
    values = dict(code_bytes=code_bytes, data_bytes=data_bytes, threads=threads,
                  stack_bytes=stack_bytes, heap_bytes=heap_bytes, guard_bytes=guard_bytes)
    if any(type(value) is not int for value in values.values()):
        raise ValueError("Runtime dimensions must be integers, not booleans")
    m = main_memory_map(code_bytes, data_bytes)
    if not 1 <= threads <= 32:
        raise ValueError("Common runtime supports 1..32 participating harts")
    if stack_bytes < 256 or stack_bytes % 64:
        raise ValueError("Private stack bytes must be a multiple of64 and at least256")
    if guard_bytes < 16 or guard_bytes % 16 or guard_bytes >= stack_bytes:
        raise ValueError("Guard bytes must be a positive multiple of16 below stack size")
    if heap_bytes < 0 or heap_bytes % 64:
        raise ValueError("Heap bytes must be a nonnegative multiple of64")
    base = m["data_base"]
    data_start = base + (0x100 if data_bytes == MMIO_OFFSET_END else MMIO_OFFSET_END)
    stack_top = base + (MMIO_OFFSET_START if data_bytes == MMIO_OFFSET_END else data_bytes)
    stack_bottom = stack_top - threads * stack_bytes
    if stack_bottom <= data_start + heap_bytes:
        raise ValueError("Configured stacks/heap leave no room for static data")
    values.update(data_base=base, main_bytes=m["main_bytes"],
                  main_addr_bits=m["main_bytes"].bit_length()-1, main_words=m["main_bytes"]//4,
                  data_start=data_start, stack_top=stack_top, stack_bottom=stack_bottom,
                  usable_stack_bytes=stack_bytes-guard_bytes,
                  static_data_limit_bytes=stack_bottom-data_start-heap_bytes,
                  mmio_start=m["mmio_start"], mmio_end=m["mmio_end"],
                  tohost=m["tohost"], fromhost=m["fromhost"], uart_tx=m["uart_tx"],
                  guard_pattern=GUARD_PATTERN)
    return values


def checked(layout: MemoryLayout) -> MemoryLayout:
    resolved = resolve_layout(**{key: layout[key] for key in
        ("code_bytes", "data_bytes", "threads", "stack_bytes", "heap_bytes", "guard_bytes")})
    if layout != resolved:
        raise ValueError("Layout contains changed derived values or unknown fields")
    return resolved


def render_config(layout: MemoryLayout) -> str:
    layout = checked(layout)
    keys = ("threads", "stack_bytes", "guard_bytes", "heap_bytes", "code_bytes", "data_bytes", "data_base", "main_bytes")
    return ("/* Generated common benchmark configuration; use for EVERY target object. */\n"
            "#ifndef BENCHMARK_GENERATED_CONFIG_H\n#define BENCHMARK_GENERATED_CONFIG_H\n" +
            "".join(f"#define BENCH_{key.upper()} {layout[key]}\n" for key in keys) +
            "#endif\n")


def render_linker(layout: MemoryLayout) -> str:
    p = checked(layout)
    # One address space: .text from 0 in the code region, .data/.bss/heap/stacks in the data region.
    # .data is contiguous and never crosses the MMIO hole of the data region; for a data region above
    # 64 KiB its lower 64 KiB stay reserved rather than silently overlapping the hole.
    return f'''/* Generated common benchmark layout: one main memory; byte capacities are explicit. */
OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY {{
  CODE (rx) : ORIGIN = 0, LENGTH = {p['code_bytes']}
  RAM (rw) : ORIGIN = {p['data_start']}, LENGTH = {p['stack_bottom']-p['data_start']}
}}
SECTIONS {{
  .text : {{ KEEP(*(.init)) *(.text*) }} > CODE
  .data : ALIGN(64) {{
    __bench_data_start = .; __data_start = .;
    *(.rodata*) *(.srodata*) *(.data*) *(.sdata*)
    __bench_data_end = .; __data_end = .;
  }} > RAM
  .bss (NOLOAD) : ALIGN(64) {{
    __bench_bss_start = .; __bss_start = .;
    *(.bss*) *(.sbss*) *(COMMON)
    . = ALIGN(64);
    __bench_bss_end = .; __bss_end = .;
  }} > RAM
  .bench_heap (NOLOAD) : ALIGN(64) {{
    __bench_heap_start = .;
    . += {p['heap_bytes']};
    __bench_heap_end = .;
  }} > RAM
  .unsupported_runtime : {{
    *(.init_array*) *(.fini_array*) *(.ctors*) *(.dtors*) *(.tdata*) *(.tbss*) *(.got*) *(.plt*)
  }} > RAM
  __bench_threads = {p['threads']};
  __bench_stack_bytes = {p['stack_bytes']};
  __bench_guard_bytes = {p['guard_bytes']};
  __bench_guard_pattern = 0x{p['guard_pattern']:08x};
  __bench_stack_top = {p['stack_top']}; __stack_top = __bench_stack_top;
  __bench_stack_bottom = {p['stack_bottom']}; __stack_bottom = __bench_stack_bottom;
  __stack_stride = __bench_stack_bytes;
  __bench_code_bytes = {p['code_bytes']}; __bench_data_bytes = {p['data_bytes']};
  __bench_data_base = 0x{p['data_base']:x}; __bench_main_bytes = {p['main_bytes']};
  __bench_mmio_start = 0x{p['mmio_start']:x}; __bench_mmio_end = 0x{p['mmio_end']:x};
  PROVIDE(uart_tx = 0x{p['uart_tx']:x}); PROVIDE(fromhost = 0x{p['fromhost']:x}); PROVIDE(tohost = 0x{p['tohost']:x});
  ASSERT(__bench_heap_end <= __bench_stack_bottom, "static data/heap overlap private stacks")
  ASSERT(SIZEOF(.text) <= {p['code_bytes']}, "instructions exceed the configured code region")
  ASSERT(SIZEOF(.unsupported_runtime) == 0, "constructors/TLS/GOT/PLT are outside bare-metal runtime contract")
  ASSERT(__bench_data_start >= __bench_mmio_end || __bench_heap_end <= __bench_mmio_start,
         "data/heap overlaps fixed MMIO hole")
  ASSERT(__bench_stack_bottom >= __bench_mmio_end || __bench_stack_top <= __bench_mmio_start,
         "private stacks overlap fixed MMIO hole")
  ASSERT(__bench_startup_threads == __bench_threads && __bench_runtime_threads == __bench_threads,
         "startup/runtime/link participant mismatch")
  ASSERT(__bench_startup_stack_bytes == __bench_stack_bytes && __bench_runtime_stack_bytes == __bench_stack_bytes,
         "startup/runtime/link stack mismatch")
  ASSERT(__bench_startup_guard_bytes == __bench_guard_bytes && __bench_runtime_guard_bytes == __bench_guard_bytes,
         "startup/runtime/link guard mismatch")
  ASSERT(__bench_runtime_heap_bytes == {p['heap_bytes']}, "runtime/link heap mismatch")
  /DISCARD/ : {{ *(.comment) *(.note*) *(.eh_frame*) }}
}}
'''


def write_linker(path: str | Path, layout: MemoryLayout) -> Path:
    path = Path(path)
    path.write_text(render_linker(layout))
    return path


def write_config(path: str | Path, layout: MemoryLayout) -> Path:
    path = Path(path)
    path.write_text(render_config(layout))
    return path


def write_layout(directory: str | Path, layout: MemoryLayout) -> dict[str, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = {"linker": write_linker(directory/"benchmark.ld", layout),
              "config": write_config(directory/"benchmark_config.h", layout),
              "manifest": directory/"runtime_layout.json"}
    result["manifest"].write_text(json.dumps(checked(layout), indent=2)+"\n")
    return result
