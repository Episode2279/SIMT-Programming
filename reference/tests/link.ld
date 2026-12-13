/* One main memory, one address space (workloads/runtime/common/layout.py, main_memory_map): a 64 KiB
   code region from address 0 (code and read-only data) and a 64 KiB data region at 0x10000 (data, bss,
   stacks, host words at 0x1ffe0..0x1ffff). Main memory 128 KiB. The tests name the memory end only through
   __main_memory_end (an address) and the section .memory_end, which ends at it (data preloaded at the top of
   memory); they hold no copy of the address (tests/assumption1/test_memory_end_literals.py). */
OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY {
  CODE (rx)  : ORIGIN = 0x00000000, LENGTH = 64K
  DATA (rwx) : ORIGIN = 0x00010000, LENGTH = 64K
}

SECTIONS {
  .text : {
    *(.init)
    *(.text*)
    *(.rodata*)
  } > CODE

  .data : ALIGN(4) {
    __data_start = .;
    *(.data*) *(.sdata*)
    __data_end = .;
  } > DATA

  .bss (NOLOAD) : ALIGN(4) {
    __bss_start = .;
    *(.bss*) *(COMMON)
    __bss_end = .;
  } > DATA

  __main_memory_end = ORIGIN(DATA) + LENGTH(DATA);
  .memory_end (__main_memory_end - SIZEOF(.memory_end)) : {
    KEEP(*(.memory_end))
  } > DATA

  PROVIDE(uart_tx  = __main_memory_end - 0x20);
  PROVIDE(fromhost = __main_memory_end - 0x10);
  PROVIDE(tohost   = __main_memory_end - 0x8);

  __stack_top = __main_memory_end - 0x40;
  __stack_stride = 0x00000800;
}
