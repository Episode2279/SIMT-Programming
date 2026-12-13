/* One main memory, one address space (workloads/runtime/common/layout.py, main_memory_map): a 64 KiB
   code region from address 0 (code and read-only data) and a 64 KiB data region at 0x10000 (data, bss,
   stacks, host words at 0x1ffe0..0x1ffff). Main memory 128 KiB. */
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

  PROVIDE(uart_tx  = 0x0001FFE0);
  PROVIDE(fromhost = 0x0001FFF0);
  PROVIDE(tohost   = 0x0001FFF8);

  __stack_top = ORIGIN(DATA) + LENGTH(DATA) - 0x40;
  __stack_stride = 0x00000800;
}
