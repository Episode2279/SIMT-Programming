"""SRAM leaf arrays of the RTL: registry for black-boxing and macro area accounting.

Convention: every storage array that may become an SRAM macro in synthesis is the whole content of a
leaf module (no submodules) whose name ends in "Sram", and no other module name ends in "Sram"
(tests/assumption1/test_sram_arrays.py checks both against the RTL). The leaf modules are
vendor-neutral behavioural models; every port, enable and write mask is on the module boundary, so a
synthesis flow can black-box exactly these modules (read_slang --blackboxed-module NAME, or a
(* blackbox *) stub with the ports listed here) and substitute a macro, a macro composition
(replication, time multiplexing) or an area model without touching the rest of the design.

default_macro says whether the main synthesis flow makes the module an SRAM macro. True: the caches'
data arrays and the TCDM banks, all of them single-port with a synchronous read. False: the cache tag
arrays (one read and one write port, combinational read), which stay flip-flops in the main flow and are
black-boxed only for comparison, and the register-file arrays (CommonRfSram), which are flip-flops or SRAM
macros by the hardware choice rf.storage ("ff" or "sram").

shape(module, params) gives the array of one instance from its module parameters (the cell parameters of
an elaborated netlist; omitted parameters take the RTL defaults listed here):
  words, bits        words of the array and bits per word;
  read_ports,        independent read and write ports, each with its own address; a single-port array
  write_ports        (shared=True) has one address per cycle used either for a read or for a write, and
                     reports 1 and 1;
  mask_bits          write-enable granularity in bits (== bits: whole-word writes only);
  read               "sync": the read data is registered at the clock edge and held until the port's next
                     read; "comb": the read data is the stored word in the same cycle, which a
                     synchronous macro cannot provide without a pipeline change, so such an array is an
                     area-only black box;
  reset_storage      True only for a simulation-only zero-reset option (a macro has no reset; synthesis
                     configurations use False).
The users listed for each module are documentation (instances and their shapes in the users'
parameters); the RTL is the authority.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping


@dataclass(frozen=True)
class Shape:
    words: int
    bits: int
    read_ports: int
    write_ports: int
    mask_bits: int
    shared: bool
    read: str
    reset_storage: bool = False

    @property
    def total_bits(self) -> int:
        return self.words * self.bits

    @property
    def ports_label(self) -> str:
        """1RW for a single-port array, otherwise <reads>R<writes>W (e.g. 1R1W, 3R2W)."""
        return "1RW" if self.shared else f"{self.read_ports}R{self.write_ports}W"

    @property
    def masks(self) -> int:
        """Write-enable groups per word (1: no partial writes)."""
        return self.bits // self.mask_bits


Geometry = Callable[[Mapping[str, int]], tuple[int, int, int, int, int, bool]]


@dataclass(frozen=True)
class SramModule:
    name: str
    file: str
    default_macro: bool                        # an SRAM macro in the main synthesis flow
    read: str                                  # "sync" or "comb"
    shared: bool                               # one shared read/write port
    defaults: Mapping[str, int]                # RTL defaults of the literal parameters
    ports: tuple[str, ...]                     # module ports, in declaration order
    geometry: Geometry                         # params -> (words, bits, reads, writes, mask bits, reset)
    users: tuple[str, ...]


def _single_port(bits: Callable[[Mapping[str, int]], int], mask: Callable[[Mapping[str, int]], int]) -> Geometry:
    return lambda p: (p["DEPTH"], bits(p), 1, 1, mask(p), False)


def _tag_array(p):
    return (p["WORDS"], p["BITS"], 1, 1, p.get("MASK_BITS", p["BITS"]), False)


_SP_PORTS = ("clk", "en", "we", "addr", "wdata", "rdata")
_SP_MASK_PORTS = ("clk", "en", "we", "addr", "wstrb", "wdata", "rdata")
_TAG_PORTS = ("clk", "rd_addr", "rd_data", "wr_en", "wr_addr", "wr_data", "wr_mask")
_RF_PORTS = ("clk", "rst_n", "rd_en", "rd_addr", "rd_data", "wr_en", "wr_addr", "wr_data", "wr_mask")

_ENTRIES = [
    SramModule(
        "CommonIcacheSram", "rtl-common/icache/CommonIcacheSram.sv", True, "sync", True,
        {"DEPTH": 16, "BITS": 256}, _SP_PORTS,
        _single_port(lambda p: p["BITS"], lambda p: p["BITS"]),
        ("CommonIcacheBank u_data: instruction-cache data array of one bank, SETS*2 words x LINE_BITS, "
         "whole-line writes",)),
    SramModule(
        "Common_dcacheSram", "rtl-common/dcache/CommonDcacheSram.sv", True, "sync", True,
        {"DEPTH": 1024, "BYTES": 16}, _SP_MASK_PORTS,
        _single_port(lambda p: 8 * p["BYTES"], lambda p: 8),
        ("Common_dcacheBank u_data: data-cache data array of one bank, SETS*WAYS*SUBS words x "
         "ACCESS_BYTES*8, byte strobes",)),
    SramModule(
        "CommonCacheTagSram", "rtl-common/sram/CommonCacheTagSram.sv", False, "comb", False,
        {"WORDS": 32, "BITS": 8}, _TAG_PORTS, _tag_array,
        ("CommonIcacheBank u_tags: instruction-cache tags of one bank, SETS words x 2*TW, per-way mask",
         "Common_dcacheBank u_tags: data-cache tags of one bank, SETS words x WAYS*TW, per-way mask")),
    SramModule(
        "Common_tcdmSram", "rtl-common/tcdm/CommonTcdmSram.sv", True, "sync", True,
        {"DEPTH": 1024, "BYTES": 4}, _SP_MASK_PORTS,
        _single_port(lambda p: 8 * p["BYTES"], lambda p: 8),
        ("Common_tcdm g_bank[b].u_sram: one TCDM bank, WORDS/BANKS words x 32, byte strobes",)),
    SramModule(
        "CommonRfSram", "rtl-common/rf/CommonRfSram.sv", False, "sync", False,
        {"WORDS": 32, "BITS": 32, "READ_PORTS": 1, "WRITE_PORTS": 1}, _RF_PORTS,
        lambda p: (p["WORDS"], p["BITS"], p["READ_PORTS"], p["WRITE_PORTS"], p.get("MASK_BITS", p["BITS"]), False),
        ("CommonRfBank u_array: one register-file bank of the common banked RF (RVV vector registers, GPU FP "
         "registers, archived Carillon), DEPTH words x 32, READ_PORTS reads, WRITE_PORTS writes, byte strobes",
         "Mimd_regFile g_sram.g_bank[0].u_array (Mimd_core u_xrf, RF_SRAM = 1): the MIMD integer file, THREADS*32 "
         "words x 32, READ_PORTS reads (2, or 4 with two issue slots), 2 writes, whole words",
         "Mimd_regFile g_sram.g_bank[w].u_array (Mimd_core u_frf, RF_SRAM = 1): word bank w of the MIMD FP file "
         "(the even or the odd words of the register pairs), THREADS*16 words x 32, READ_PORTS reads (3, or 4 with "
         "two issue slots), 2 writes, whole words",
         "Gpu_regFile g_sram.g_array[j].u_array (RF_SRAM 1): the GPU integer registers of slice j of every warp "
         "of a partition, (SLICES/BEATS)*32 words x LANES*32, two reads (rs1, rs2), one write, 32-bit lane "
         "masks; BEATS (WARP_SLICES) instances per partition")),
]
MODULES: dict[str, SramModule] = {m.name: m for m in _ENTRIES}


def _int(value) -> int:
    """A parameter value as an integer: int/bool, a decimal string, or a binary bit string (Yosys)."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text and set(text) <= {"0", "1"} and len(text) > 1:
        return int(text, 2)
    return int(text, 0)


def shape(module: str, params: Mapping[str, object] | None = None) -> Shape:
    """Shape of one instance of a registered module, from its parameters (omitted ones: RTL defaults)."""
    m = MODULES[module]
    p = dict(m.defaults)
    p.update({k: _int(v) for k, v in (params or {}).items()})
    words, bits, reads, writes, mask, reset = m.geometry(p)
    if min(words, bits, reads, writes, mask) < 1 or bits % mask:
        raise ValueError(f"{module}: unsupported parameters {p}")
    return Shape(words, bits, reads, writes, mask, m.shared, m.read, reset)


# The register-file arrays: SRAM macros when a row's rf.storage is "sram" (macro mode "sram-rf"), flip-flops otherwise.
REGISTER_FILE_MODULES = ("CommonRfSram",)
# Synthesis macro modes that black-box registered arrays (tools/lib/synth_blackbox.py MACRO_MODES without "off").
ARRAY_MODES = ("sram", "sram-rf", "all-arrays")


def macro_modules(mode: str = "sram") -> list[str]:
    """Registered modules that a synthesis run treats as SRAM: the default macros ("sram", the main flow), plus the
    register-file arrays ("sram-rf", the rows with rf.storage "sram"), or every registered array ("all-arrays", a
    comparison that also black-boxes the cache tags)."""
    if mode not in ARRAY_MODES:
        raise ValueError(f"macro mode must be one of {ARRAY_MODES}; got {mode!r}")
    return [name for name, m in MODULES.items()
            if m.default_macro or mode == "all-arrays" or (mode == "sram-rf" and name in REGISTER_FILE_MODULES)]


def blackbox_options(mode: str = "sram") -> list[str]:
    """read_slang arguments that keep the modules of macro_modules(mode) as black boxes."""
    return [arg for name in macro_modules(mode) for arg in ("--blackboxed-module", name)]
