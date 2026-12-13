/* One main memory: 64 KiB code region at 0, 64 KiB data region at 0x10000 (host word 0x1fff8). */
OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY {
  CODE (rx) : ORIGIN = 0x00000000, LENGTH = 64K
  DATA (rw) : ORIGIN = 0x00010000, LENGTH = 64K
}

SECTIONS {
  .text : {
    KEEP(*(.init))
    *(.text*)
  } > CODE

  /* Data-readable constants and ABI tables, with non-null C object pointers. */
  .data 0x10100 : ALIGN(64) {
    __data_start = .;
    *(.rodata*) *(.srodata*)
    *(.data*) *(.sdata*)
    __data_end = .;
  } > DATA

  .bss (NOLOAD) : ALIGN(64) {
    __bss_start = .;
    *(.bss*) *(.sbss*) *(COMMON)
    __bss_end = .;
  } > DATA
  __stack_top = 0x1ffc0;
  __stack_bottom = __stack_top - 4096;
  ASSERT(__bss_end <= __stack_bottom, "IREE image overlaps single-hart stack")
  ASSERT(SIZEOF(.text) <= 65536, "IREE instructions exceed the code region")
  PROVIDE(tohost = 0x1fff8);
  /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
