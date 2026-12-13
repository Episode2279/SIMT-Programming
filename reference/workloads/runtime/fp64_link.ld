/* FP64 qualification image (one main memory: 64 KiB code region at 0, 64 KiB data region at 0x10000):
   all loadable constants belong to the data region. */
OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY {
  CODE (rx)  : ORIGIN = 0x00000000, LENGTH = 64K
  DATA (rwx) : ORIGIN = 0x00010000, LENGTH = 64K
}
SECTIONS {
  .text : { *(.init) *(.text*) } > CODE
  .data : ALIGN(8) {
    __data_start = .;
    *(.data*) *(.sdata*) *(.rodata*) *(.srodata*)
    __data_end = .;
  } > DATA
  .bss (NOLOAD) : ALIGN(8) {
    __bss_start = .;
    *(.bss*) *(.sbss*) *(COMMON)
    __bss_end = .;
  } > DATA
  PROVIDE(uart_tx = 0x0001FFE0);
  PROVIDE(fromhost = 0x0001FFF0);
  PROVIDE(tohost = 0x0001FFF8);
  __stack_top = ORIGIN(DATA) + LENGTH(DATA) - 0x40;
  __stack_stride = 512;
}
