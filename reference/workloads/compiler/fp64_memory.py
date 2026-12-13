"""Fail-closed ELF section/image-layout audit for the common benchmark runtime.

One main memory, one address space: .text in the code region from 0, the data
sections in the data region (workloads/runtime/common/layout.py). This checks what
the one-image extractor copies (every loaded section at its address), plus the
NOLOAD regions it zero-initializes/reserves. It is not a runtime bounds proof.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct

from workloads.runtime.common.layout import checked


class MemoryAuditError(ValueError):
    """ELF allocation does not match the configured image/runtime contract."""


def audit_memory_sections(elf_path, layout) -> dict:
    """Reject allocated orphan sections, truncation, overlap and stack/MMIO use.

    Nonallocated debug/symbol/architecture attributes are intentionally allowed.
    The ISA audit separately validates instruction encodings and control flow.
    """
    p = checked(layout)
    raw = Path(elf_path).read_bytes()

    def fail(message):
        raise MemoryAuditError(message)

    def span(offset, size):
        if offset < 0 or size < 0 or offset + size > len(raw):
            fail("Truncated ELF section/header payload")
        return raw[offset:offset + size]

    if len(raw) < 52 or raw[:7] != b"\x7fELF\x01\x01\x01":
        fail("Memory audit requires little-endian ELF32")
    header = struct.unpack("<HHIIIIIHHHHHH", span(16, 36))
    kind, machine, version, entry, _, shoff, _, ehsize, _, _, shsize, shnum, shstr = header
    if (kind, machine, version, ehsize, shsize) != (2, 243, 1, 52, 40):
        fail("Memory audit requires linked RISC-V ELF32 with standard section headers")
    if not shnum or not 0 < shstr < shnum:
        fail("Missing/extended ELF section table is outside the memory contract")
    headers = [struct.unpack("<IIIIIIIIII", span(shoff + i*40, 40)) for i in range(shnum)]
    names_header = headers[shstr]
    if names_header[1] != 3:
        fail("Invalid ELF section-name string table")
    names = span(names_header[4], names_header[5])

    def section_name(offset):
        if not 0 <= offset < len(names) or b"\0" not in names[offset:]:
            fail("Invalid ELF section-name offset/termination")
        try:
            return names[offset:names.index(0, offset)].decode("utf-8")
        except UnicodeDecodeError:
            fail("Invalid ELF section-name encoding")

    allowed = {".text", ".data", ".bss", ".bench_heap"}
    sections = {}
    for header in headers:
        name_offset, section_type, flags, address, offset, size, _, _, alignment, _ = header
        name = section_name(name_offset)
        if not flags & 2:  # SHF_ALLOC: metadata never enters memory images.
            if name in allowed and size:
                fail(f"Required runtime section {name} is not allocated")
            continue
        if name == ".unsupported_runtime" and size == 0:
            continue
        if name not in allowed:
            fail(f"Allocated orphan section {name!r} is not copied/reserved by the image ABI")
        if name in sections:
            fail(f"Duplicate allocated section {name}")
        if alignment and (alignment & (alignment-1) or address % alignment):
            fail(f"Invalid alignment for {name}")
        expected_type = 1 if name in (".text", ".data") else 8
        if section_type != expected_type:
            fail(f"{name} must be {'PROGBITS' if expected_type == 1 else 'NOBITS'}")
        if name == ".text":
            if flags != 6 or address != 0 or size == 0 or size % 4 or alignment < 4:
                fail(".text must be executable, nonwritable and word-aligned at address zero")
            if address + size > p["code_bytes"]:
                fail(".text exceeds the configured code region")
            if entry % 4 or not address <= entry < address+size:
                fail("ELF entry lies outside instruction image")
        else:
            if flags & ~3 or address % 4:
                fail(f"{name} must be nonexecutable, non-TLS and word-aligned")
            if name != ".data" and not flags & 1:
                fail(f"{name} must be writable runtime storage")
            if not p["data_start"] <= address <= address+size <= p["stack_bottom"]:
                fail(f"{name} overlaps reserved memory or private stacks")
            if size and address < p["mmio_end"] and address+size > p["mmio_start"]:
                fail(f"{name} overlaps the fixed MMIO hole")
            if name == ".data" and address != p["data_start"]:
                fail(".data VMA differs from the configured data start")
        if section_type != 8:
            span(offset, size)
        sections[name] = {"name": name, "type": "PROGBITS" if section_type == 1 else "NOBITS",
                          "vma": address, "end": address+size, "size_bytes": size,
                          "flags": flags, "alignment": alignment,
                          "file_offset": offset if section_type == 1 else None,
                          "image": "main.hex" if name in (".text", ".data") else None}

    for name in (".text", ".data", ".bss"):
        if name not in sections:
            fail(f"Missing required runtime section {name}")
    heap = sections.get(".bench_heap")
    if (heap["size_bytes"] if heap else 0) != p["heap_bytes"]:
        fail("ELF heap reservation differs from configured heap_bytes")
    # The data-region sections in order (.text is below data_base, checked above).
    data_order = [sections[name] for name in (".data", ".bss", ".bench_heap") if name in sections]
    for left, right in zip(data_order, data_order[1:]):
        if left["end"] > right["vma"]:
            fail(f"Data sections {left['name']} and {right['name']} overlap or are reordered")
    allocated_end = max(section["end"] for section in data_order)
    return {"status": "PASS", "profile": "fp64-main-memory-v2",
            "elf_sha256": hashlib.sha256(raw).hexdigest(),
            "code_bytes": p["code_bytes"], "data_bytes": p["data_bytes"], "main_bytes": p["main_bytes"],
            "data_base": p["data_base"], "data_start": p["data_start"], "data_allocated_end": allocated_end,
            "stack_bottom": p["stack_bottom"], "stack_top": p["stack_top"],
            "stack_clearance_bytes": p["stack_bottom"]-allocated_end,
            "sections": [sections[name] for name in (".text", ".data", ".bss", ".bench_heap")
                         if name in sections],
            "scope": "Allocated ELF sections and image offsets; not dynamic memory safety or a stack-usage proof"}
