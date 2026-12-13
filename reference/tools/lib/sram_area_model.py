"""SRAM macro area table: one replaceable source of macro areas for synthesis area accounting.

area(shape) returns the area of one array of a given shape (tools/lib/sram_arrays.Shape: words, bits,
ports, write-mask granularity). The table has two layers:

1. Measured macros (optional): a JSON file of real macro areas, keyed by shape. A shape listed there
   takes its area from the file. This is how SRAM-compiler results replace the model shape by shape.
2. The fitted model (always present), used for every shape the file does not list.

Fitted model (areas in um^2; W words, B bits per word):

  single port (1RW)   A1(W, B) = 21.06 + 2.633*B + 0.2345*W + 0.02932*W*B
  one read, one write A2(W, B) = 21.06 + 2*(2.633*B + 0.2345*W) + 1.54*0.02932*W*B
  R read ports        R * A2(W, B)            (replication: one 1R1W copy per read port)
  2 write ports       the above times 1.2

A1 is a least-squares fit of the layout sizes of the 36 single-port, 4:1 column-mux macros of the
public ASAP7 SRAM set (256/512/1024 words x 16..80 bits; maximum error 2.3%, mean 1.6%). Its terms:
0.02932 um^2 per bit is the 6T bit cell, the B term the column periphery, the W term the row periphery,
the constant the fixed overhead. A2 doubles the periphery (separate read and write sides) and scales
the bit cell by 1.54 (8T against 6T). A second write port adds 20%. The model has no term for the
write-mask granularity and none for a combinational read. Shapes outside 256..1024 words or 16..80
bits are extrapolations (in_fit_range is False): small arrays are dominated by the constant and
periphery terms, which the fit constrains weakly.

Measured-macro file (schema_version 1):

  {"schema_version": 1,
   "source": "free text: compiler, version, date",
   "macros": [{"words": 64, "bits": 256, "ports": "1RW", "mask_bits": 256, "area_um2": 1234.5,
               "source": "optional per-macro note"}, ...]}

"ports" is the Shape.ports_label ("1RW", "1R1W", "3R2W", ...); "mask_bits" is the write-enable
granularity in bits (== bits when the macro has whole-word writes only). An entry replaces the model
only for exactly that (words, bits, ports, mask_bits); duplicates are an error. Other keys are not read.

Composed macros (the configured default, defaults.synthesis.macro_area_table of experiment.json):
tools/synthesis/macro_areas_openfinram_asap7.json, written by
tools/synthesis/compose_sram_macros.py, gives every SRAM shape of the synthesis points that the
composition rule covers as the outline area of verified OpenFinRAM ASAP7 single-port macros (byte-masked
arrays from 512x8 macros, the 256-bit instruction-cache line from two 64x128 macros); the glue logic of a
composition is not included. It reaches a run as --macro-area-table (synthesis.macro_area_table); without
a table the model alone is used (a labelled sensitivity). Its entries also carry base_macro and base_macros (the composition), and the
file lists the shapes that stay on the model (model_exceptions) and the base macros; the table does not
read those keys.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from tools.lib.sram_arrays import Shape

# Coefficients of A1 (um^2).
FIXED = 21.06
PER_BIT_COLUMN = 2.633
PER_WORD_ROW = 0.2345
BIT_CELL = 0.02932
# 1R1W: periphery on both sides, 8T bit cell relative to 6T.
TWO_PORT_PERIPHERY = 2
TWO_PORT_CELL = 1.54
SECOND_WRITE_PORT = 1.2
MAX_WRITE_PORTS = 2
FIT_WORDS = (256, 1024)
FIT_BITS = (16, 80)

MODEL_NAME = "fitted ASAP7 single-port model with replicated read ports"
Key = tuple[int, int, str, int]


@dataclass(frozen=True)
class MacroArea:
    area_um2: float
    source: str              # "model" or "measured"
    in_fit_range: bool       # the model's fit range; True for a measured macro
    note: str = ""


def single_port_area(words: int, bits: int) -> float:
    """A1: one shared read/write port."""
    return FIXED + PER_BIT_COLUMN * bits + PER_WORD_ROW * words + BIT_CELL * words * bits


def two_port_area(words: int, bits: int) -> float:
    """A2: one read port and one write port."""
    return (FIXED + TWO_PORT_PERIPHERY * (PER_BIT_COLUMN * bits + PER_WORD_ROW * words)
            + TWO_PORT_CELL * BIT_CELL * words * bits)


def model_area(words: int, bits: int, read_ports: int = 1, write_ports: int = 1, shared: bool = True) -> float:
    """Fitted-model area of one array. shared: one port used for reads and writes (1RW)."""
    if min(words, bits, read_ports, write_ports) < 1:
        raise ValueError(f"array needs positive words, bits and ports; got {words}x{bits} "
                         f"{read_ports}R{write_ports}W")
    if shared:
        if (read_ports, write_ports) != (1, 1):
            raise ValueError("a shared-port array has exactly one port")
        return single_port_area(words, bits)
    if write_ports > MAX_WRITE_PORTS:
        raise ValueError(f"the model covers at most {MAX_WRITE_PORTS} write ports; got {write_ports}")
    area = read_ports * two_port_area(words, bits)
    return area * SECOND_WRITE_PORT if write_ports == 2 else area


def in_fit_range(words: int, bits: int) -> bool:
    return FIT_WORDS[0] <= words <= FIT_WORDS[1] and FIT_BITS[0] <= bits <= FIT_BITS[1]


def shape_key(shape: Shape) -> Key:
    return (shape.words, shape.bits, shape.ports_label, shape.mask_bits)


def key_label(key: Key) -> str:
    words, bits, ports, mask = key
    return f"{words}x{bits} {ports}" + ("" if mask == bits else f" mask {mask}b")


class MacroAreaTable:
    """The fitted model with an optional file of measured macros that replace it shape by shape."""

    def __init__(self, measured: Mapping[Key, tuple[float, str]] | None = None, origin: str | None = None,
                 description: str = ""):
        self.measured = dict(measured or {})
        self.origin = origin                    # path of the measured-macro file, or None
        self.description = description          # the file's "source" text

    @classmethod
    def load(cls, path: str | Path | None) -> "MacroAreaTable":
        """Table from a measured-macro file; None gives the model alone."""
        if path is None:
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("macros"), list):
            raise ValueError(f"{path}: expected schema_version 1 with a 'macros' list")
        measured: dict[Key, tuple[float, str]] = {}
        for index, entry in enumerate(data["macros"]):
            where = f"{path}: macros[{index}]"
            if not isinstance(entry, dict) or not {"words", "bits", "ports", "mask_bits", "area_um2"} <= set(entry):
                raise ValueError(f"{where}: needs words, bits, ports, mask_bits and area_um2")
            words, bits, mask = entry["words"], entry["bits"], entry["mask_bits"]
            if any(type(v) is not int or v < 1 for v in (words, bits, mask)) or bits % mask:
                raise ValueError(f"{where}: words, bits and mask_bits are positive integers, mask_bits divides bits")
            ports, area = entry["ports"], entry["area_um2"]
            if not isinstance(ports, str) or not _ports_label(ports):
                raise ValueError(f"{where}: ports is '1RW' or '<reads>R<writes>W'")
            if type(area) not in (int, float) or not area > 0:
                raise ValueError(f"{where}: area_um2 must be positive")
            key = (words, bits, ports, mask)
            if key in measured:
                raise ValueError(f"{where}: duplicate entry for {key_label(key)}")
            measured[key] = (float(area), str(entry.get("source", "")))
        return cls(measured, str(path), str(data.get("source", "")))

    def area(self, shape: Shape) -> MacroArea:
        """Area of one array of this shape: the measured macro when listed, otherwise the model."""
        key = shape_key(shape)
        if key in self.measured:
            area, note = self.measured[key]
            return MacroArea(area, "measured", True, note)
        return MacroArea(model_area(shape.words, shape.bits, shape.read_ports, shape.write_ports, shape.shared),
                         "model", in_fit_range(shape.words, shape.bits))

    def describe(self) -> dict:
        """Provenance record for reports."""
        return {"model": MODEL_NAME,
                "model_formula_um2": {"single_port": "21.06 + 2.633*B + 0.2345*W + 0.02932*W*B",
                                      "one_read_one_write": "21.06 + 2*(2.633*B + 0.2345*W) + 1.54*0.02932*W*B",
                                      "read_ports": "R * one_read_one_write", "two_write_ports": "x 1.2"},
                "model_fit_range": {"words": list(FIT_WORDS), "bits": list(FIT_BITS)},
                "measured_file": self.origin, "measured_source": self.description,
                "measured_shapes": len(self.measured)}


def _ports_label(text: str) -> bool:
    if text == "1RW":
        return True
    head, sep, tail = text.partition("R")
    return bool(sep) and head.isdigit() and int(head) >= 1 and tail.endswith("W") and tail[:-1].isdigit() \
        and int(tail[:-1]) >= 1
