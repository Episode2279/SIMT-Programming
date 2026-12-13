#!/usr/bin/env python3
"""Black boxes of the synthesis macro mode: SRAM macros and memory models.

Two kinds of module are kept out of the standard-cell netlist:

  macro   the SRAM leaf arrays that the main flow makes macros (tools/lib/sram_arrays.py,
          default_macro): cache data arrays and TCDM banks, all single-port with a synchronous read.
          Their area comes from the macro area table (tools/lib/sram_area_model.py). Mode "sram-rf"
          also black-boxes the register-file arrays (CommonRfSram): the main flow of a row whose
          rf.storage is "sram". The comparison mode "all-arrays" black-boxes every registered leaf
          array (also the cache tags, which are flip-flops in the main flow).
  model   models of memory that are instantiated next to the hardware they serve but are not hardware
          of the core (MEMORY_MODELS): the instruction-cache refill model, the data-cache backing
          model and the external-memory model of the TCDM organization. They are excluded from the
          area and listed with their instance paths.

Why per-shape stubs. read_slang --blackboxed-module keeps each instance as a cell of the module's
name with its parameters, but imports ONE black-box module per name, with the port widths of one
instance. A later `hierarchy` resizes the ports of every other instance to that module (seen with
the tag arrays: the 48-bit data-cache tags became the 8 bits of the instruction-cache tags), silently
changing the design. bind() therefore gives every (module, parameter set) its own stub module with the exact port
widths of its instances, before `hierarchy` runs:

  read_slang ... --blackboxed-module <each name>
  bind_commands()      list the black-box cells, run `synth_blackbox.py probe` (Yosys exec) and the
                       script it wrote. With black boxes that script writes the cells (type,
                       parameters, connections) as JSON, runs `synth_blackbox.py bind` and the bind
                       script: retype each group of cells to its stub, drop the parameters, read
                       the stub modules. Without black boxes it is empty.
  hierarchy -check ...
  ... synthesis ...
  final_commands()     list the stub cells left in the mapped netlist

The stubs are plain names (no '$'), so they pass the flow's "only library cells remain" checks, are
written as instances into the gate netlist and are read back from the stub Verilog. For OpenSTA,
stub_liberty() gives every stub pin a boundary budget against the stub's clock (inputs: a setup
check; outputs: launched at the clock edge), so no endpoint next to a black box is unconstrained.
That budget is an assumption, not macro timing: the memory models get the top-level I/O budget, the
SRAM macros an assumed access time and setup time of their own. A combinational-read array (the cache tags, black
boxes only in the comparison mode) is cut at its boundary, so no path through it is reported.

A design without black boxes must come out as with the macro mode off. The JSON backend sorts the
design, which changes the order in which later passes visit cells and so the result of
order-sensitive passes (opt_muxtree removed 28,432 instead of 28,296 mux ports on the RVV core, and
the mapped area moved by 0.09%). The probe therefore only lists cell names, which leaves the design
untouched, and the JSON is written only when there is something to bind.
"""
from __future__ import annotations

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from tools.lib import sram_arrays
from tools.lib.sram_area_model import MacroAreaTable, key_label, shape_key

# off: no black boxes. sram: the main flow. sram-rf: the main flow of a row with rf.storage "sram" (also the
# register-file arrays). all-arrays: comparison, every registered leaf array.
MACRO_MODES = ("off", *sram_arrays.ARRAY_MODES)
CLOCK_PORT = "clk"


@dataclass(frozen=True)
class MemoryModel:
    name: str
    file: str
    role: str


# Models of memory inside the synthesized hierarchy. Each file states in its header that it is a model
# of memory and not hardware of the core (tests/assumption1/test_synth_blackbox.py checks the modules).
MEMORY_MODELS: dict[str, MemoryModel] = {m.name: m for m in (
    MemoryModel("CommonIcacheBacking", "rtl-common/icache/CommonIcacheBacking.sv",
                "instruction-cache refill (backing-store) model"),
    MemoryModel("Common_dcacheBacking", "rtl-common/dcache/CommonDcacheBacking.sv",
                "data-cache backing-memory model"),
    MemoryModel("Common_l2Model", "rtl-common/tcdm/CommonL2Model.sv",
                "external-memory model of the TCDM organization"),
)}


def blackbox_kinds(macro_mode: str) -> dict[str, str]:
    """Module name -> "macro" or "model" for the modules a macro mode black-boxes."""
    if macro_mode not in MACRO_MODES:
        raise ValueError(f"macro mode must be one of {MACRO_MODES}; got {macro_mode!r}")
    if macro_mode == "off":
        return {}
    return {**{name: "macro" for name in sram_arrays.macro_modules(macro_mode)},
            **{name: "model" for name in MEMORY_MODELS}}


def read_slang_options(macro_mode: str) -> list[str]:
    return [arg for name in blackbox_kinds(macro_mode) for arg in ("--blackboxed-module", name)]


def paths(directory: Path, design: str) -> dict[str, Path]:
    """Files of one design's black-box handling, all in one directory."""
    return {key: directory / f"{design}_{suffix}" for key, suffix in (
        ("present", "blackbox_present.txt"), ("capture", "blackbox_capture.ys"),
        ("cells", "blackbox_cells.json"), ("bind", "blackbox_bind.ys"), ("stubs", "blackbox_stubs.v"),
        ("manifest", "blackbox_manifest.json"), ("final_script", "blackbox_final.ys"),
        ("final", "blackbox_final.txt"), ("liberty", "blackbox_stubs.lib"))}


def _exec(action: str, macro_mode: str, files: dict[str, Path], top: str) -> str:
    """Yosys exec of this module's command line for one design."""
    name = files["cells"].name
    command = [sys.executable, str(Path(__file__).resolve()), action, "--directory", str(files["cells"].parent),
               "--design", name[:-len("_blackbox_cells.json")], "--top", top, "--macro-mode", macro_mode]
    return "exec -expect-return 0 -- " + " ".join(shlex.quote(part) for part in command)


def bind_commands(macro_mode: str, files: dict[str, Path], top: str) -> list[str]:
    """Yosys commands, to run right after read_slang and before hierarchy: list the black-box cells
    (names only: the design is not touched) and run the script that the probe writes for them."""
    names = blackbox_kinds(macro_mode)
    if not names:
        return []
    return [f"tee -q -o {files['present'].as_posix()} select -list " + " ".join(f"t:{name}" for name in names),
            _exec("probe", macro_mode, files, top),
            f"script {files['capture'].as_posix()}"]


def probe(top: str, files: dict[str, Path], macro_mode: str = "sram") -> bool:
    """Write the capture script for the listed black-box cells; True when the design has any.

    With cells: capture them as JSON, bind them (the bind action) and run the bind script. Without:
    an empty script, and the outputs of an empty binding, so the design is left exactly as read."""
    listed = files["present"].read_text(encoding="utf-8").split() if files["present"].is_file() else []
    if not listed:
        files["cells"].unlink(missing_ok=True)
        bind(files["cells"], top, files, macro_mode)
        files["capture"].write_text("# No black-box cells in this design.\n", encoding="utf-8")
        return False
    files["capture"].write_text("\n".join([
        "# Auto-generated by tools/lib/synth_blackbox.py: capture and bind the black-box cells.",
        "select " + " ".join(f"t:{name}" for name in blackbox_kinds(macro_mode)),
        f"write_json -selected {files['cells'].as_posix()}", "select -clear",
        _exec("bind", macro_mode, files, top),
        f"script {files['bind'].as_posix()}", ""]), encoding="utf-8")
    return True


def final_commands(macro_mode: str, files: dict[str, Path]) -> list[str]:
    return [f"script {files['final_script'].as_posix()}"] if blackbox_kinds(macro_mode) else []


def _int(value) -> int:
    """A Yosys JSON parameter value (a bit string) as an integer."""
    text = str(value).strip()
    if text and set(text) <= {"0", "1"}:
        return int(text, 2)
    return int(text, 0)


def stub_name(module: str, kind: str, params: dict[str, int]) -> str:
    """Name of the stub module of one (module, parameter set)."""
    if kind == "macro":
        s = sram_arrays.shape(module, params)
        # Arrays with more than one read or write port also carry their port counts (two register files
        # of one module may share words x bits and differ in ports).
        many = s.read_ports > 1 or s.write_ports > 1
        return (f"{module}_{s.words}x{s.bits}" + ("" if s.mask_bits == s.bits else f"m{s.mask_bits}")
                + (f"_{s.read_ports}r{s.write_ports}w" if many else ""))
    digest = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]
    return f"{module}_cfg{digest}"


def shape_record(shape: sram_arrays.Shape) -> dict:
    return {"words": shape.words, "bits": shape.bits, "ports": shape.ports_label,
            "read_ports": shape.read_ports, "write_ports": shape.write_ports, "shared": shape.shared,
            "mask_bits": shape.mask_bits, "masks": shape.masks, "read": shape.read}


def shape_from_record(record: dict) -> sram_arrays.Shape:
    return sram_arrays.Shape(record["words"], record["bits"], record["read_ports"], record["write_ports"],
                             record["mask_bits"], record["shared"], record["read"])


def group_cells(cells_json: dict, top: str, kinds: dict[str, str]) -> list[dict]:
    """Stub groups of the captured cells: one per (module, parameter set), with ports and instances."""
    modules = cells_json.get("modules", {})
    foreign = sorted(name for name, body in modules.items() if name != top and body.get("cells"))
    if foreign:
        raise ValueError(f"black-box cells outside the flattened top {top}: {foreign}")
    groups: dict[str, dict] = {}
    for path, cell in sorted(modules.get(top, {}).get("cells", {}).items()):
        module = cell["type"].lstrip("\\")
        if module not in kinds:
            raise ValueError(f"captured cell {path} of unexpected type {module}")
        params = {name: _int(value) for name, value in sorted(cell.get("parameters", {}).items())}
        directions = cell.get("port_directions")
        if not directions:
            raise ValueError(f"{path}: no port directions for black box {module}")
        order = (sram_arrays.MODULES[module].ports if module in sram_arrays.MODULES
                 else tuple(sorted(cell["connections"])))
        if set(order) != set(cell["connections"]):
            raise ValueError(f"{path}: ports {sorted(cell['connections'])} differ from the registry's {order}")
        ports = [{"name": name, "direction": directions[name], "width": len(cell["connections"][name])}
                 for name in order]
        if any(port["direction"] not in ("input", "output") for port in ports):
            raise ValueError(f"{path}: only input and output ports are supported")
        name = stub_name(module, kinds[module], params)
        group = groups.setdefault(name, {"stub": name, "module": module, "kind": kinds[module],
                                         "parameters": params, "ports": ports, "instances": []})
        if (group["module"], group["parameters"], group["ports"]) != (module, params, ports):
            raise ValueError(f"{path}: stub {name} would cover instances with different parameters or ports")
        group["instances"].append(path)
    for group in groups.values():
        if group["kind"] == "macro":
            shape = sram_arrays.shape(group["module"], group["parameters"])
            group["shape"] = shape_record(shape)
            # A data port packs one word per port of its side (a single-port array: one word each way).
            widths = {port["name"]: port["width"] for port in group["ports"]}
            sides = {"wdata": shape.write_ports, "wr_data": shape.write_ports,
                     "rdata": shape.read_ports, "rd_data": shape.read_ports}
            data = {name: widths[name] for name in sides if name in widths}
            expected = {name: sides[name] * shape.bits for name in data}
            if data != expected:
                raise ValueError(f"{group['stub']}: data ports {data} differ from the registry's {expected} "
                                 f"({shape.ports_label}, {shape.bits} bits per word)")
        else:
            group["role"] = MEMORY_MODELS[group["module"]].role
            group["file"] = MEMORY_MODELS[group["module"]].file
    return [groups[name] for name in sorted(groups)]


def stub_verilog(groups: list[dict]) -> str:
    """Empty stub modules with the exact port widths of each group."""
    lines = ["// Auto-generated black-box stubs (tools/lib/synth_blackbox.py); one per module and parameter set.",
             "// Read with `read_verilog -lib`. They carry no behaviour and no area."]
    for group in groups:
        lines += ["", f"// {group['module']} {json.dumps(group['parameters'], sort_keys=True)}",
                  "(* blackbox *)",
                  f"module {group['stub']} ({', '.join(port['name'] for port in group['ports'])});"]
        for port in group["ports"]:
            span = f" [{port['width'] - 1}:0]" if port["width"] > 1 else ""
            lines.append(f"  {port['direction']}{span} {port['name']};")
        lines.append("endmodule")
    return "\n".join(lines) + "\n"


def bind_script(groups: list[dict], top: str, files: dict[str, Path]) -> tuple[str, dict[str, str]]:
    """The Yosys script that binds the cells to their stubs, and the selection files it reads.

    Cells are selected by exact name from a file (`select -read`): instance paths contain '[' and ']',
    which are pattern characters in a selection expression."""
    lines = ["# Auto-generated by tools/lib/synth_blackbox.py: bind black-box cells to per-shape stubs."]
    selections: dict[str, str] = {}
    for group in groups:
        selection = files["bind"].with_name(files["bind"].stem + f".{group['stub']}.sel")
        selections[str(selection)] = "".join(f"{top}/{path}\n" for path in group["instances"])
        lines += [f"select -read {selection.as_posix()}",
                  f"select -assert-count {len(group['instances'])} % t:{group['module']} %i",
                  f"chtype -set {group['stub']}"]
        if group["parameters"]:
            lines.append("setparam " + " ".join(f"-unset {name}" for name in group["parameters"]))
        lines.append("select -clear")
    for module in sorted({group["module"] for group in groups}):
        # Every instance was retyped; the frontend's one-size module must not resize anything later.
        lines += [f"select -assert-none t:{module}", f"delete ={module}"]
    if groups:
        lines.append(f"read_verilog -sv -lib {files['stubs'].as_posix()}")
    return "\n".join(lines) + "\n", selections


def final_script(groups: list[dict], files: dict[str, Path]) -> str:
    if not groups:
        return "# No black-box cells in this design.\n"
    return (f"tee -q -o {files['final'].as_posix()} select -list "
            + " ".join(f"t:{group['stub']}" for group in groups) + "\n")


def bind(cells_path: Path, top: str, files: dict[str, Path], macro_mode: str = "sram") -> dict:
    """Write the stub modules, the bind and final scripts and the manifest for captured cells."""
    cells = json.loads(cells_path.read_text(encoding="utf-8")) if cells_path.is_file() else {}
    groups = group_cells(cells, top, blackbox_kinds(macro_mode))
    script, selections = bind_script(groups, top, files)
    for path, text in selections.items():
        Path(path).write_text(text, encoding="utf-8")
    files["stubs"].write_text(stub_verilog(groups), encoding="utf-8")
    files["bind"].write_text(script, encoding="utf-8")
    files["final_script"].write_text(final_script(groups, files), encoding="utf-8")
    manifest = {"schema_version": 1, "top": top, "macro_mode": macro_mode, "stubs": groups}
    files["manifest"].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def read_final(files: dict[str, Path], top: str) -> list[str] | None:
    """Instance paths of the stub cells in the mapped netlist (None: the run did not get that far)."""
    if not files["final"].is_file():
        return None
    prefix = f"{top}/"
    return [line.strip()[len(prefix):] for line in files["final"].read_text(encoding="utf-8").splitlines()
            if line.strip().startswith(prefix)]


def _bus_type(width: int) -> str:
    return f"dlp_bus_{width}"


def stub_liberty(manifest: dict, table: MacroAreaTable, *, clk_to_out_ps: float, setup_ps: float,
                 transition_ps: float, macro_clk_to_out_ps: float | None = None,
                 macro_setup_ps: float | None = None, pin_capacitance_ff: float = 1.0,
                 library: str = "dlp_blackbox_stubs") -> str:
    """Liberty view of the stubs for OpenSTA: boundary budgets only (ps, fF, as the ASAP7 views).

    Every input has a setup check (and a zero hold check) against the stub's clock; every output is
    launched at the clock edge. Model cells use setup_ps and clk_to_out_ps; macro cells use
    macro_setup_ps and macro_clk_to_out_ps (the assumed SRAM setup and access time; the model values
    when not given). Macro cells carry the area of the macro area table; model cells have area 0."""
    def number(value: float) -> str:
        return f"{value:.6g}"

    widths = sorted({port["width"] for group in manifest["stubs"] for port in group["ports"] if port["width"] > 1})
    out = [f"library ({library}) {{",
           "  /* Auto-generated by tools/lib/synth_blackbox.py: boundary budgets, not characterized timing. */",
           "  technology (cmos);", "  delay_model : table_lookup;", '  time_unit : "1ps";',
           '  voltage_unit : "1V";', '  current_unit : "1mA";', '  pulling_resistance_unit : "1kohm";',
           '  leakage_power_unit : "1pW";', "  capacitive_load_unit (1, ff);",
           "  slew_lower_threshold_pct_rise : 10;", "  slew_upper_threshold_pct_rise : 90;",
           "  slew_lower_threshold_pct_fall : 10;", "  slew_upper_threshold_pct_fall : 90;",
           "  input_threshold_pct_rise : 50;", "  input_threshold_pct_fall : 50;",
           "  output_threshold_pct_rise : 50;", "  output_threshold_pct_fall : 50;",
           "  nom_process : 1;", "  nom_voltage : 0.7;", "  nom_temperature : 25;"]
    for width in widths:
        out += [f"  type ({_bus_type(width)}) {{", "    base_type : array;", "    data_type : bit;",
                f"    bit_width : {width};", f"    bit_from : {width - 1};", "    bit_to : 0;",
                "    downto : true;", "  }"]
    for group in manifest["stubs"]:
        area = table.area(shape_from_record(group["shape"])).area_um2 if group["kind"] == "macro" else 0.0
        has_clock = any(port["name"] == CLOCK_PORT for port in group["ports"])
        is_macro = group["kind"] == "macro"
        launch_ps = macro_clk_to_out_ps if is_macro and macro_clk_to_out_ps is not None else clk_to_out_ps
        check_ps = macro_setup_ps if is_macro and macro_setup_ps is not None else setup_ps
        out += [f"  cell ({group['stub']}) {{", f"    area : {number(area)};", "    dont_touch : true;",
                "    dont_use : true;"]
        if group["kind"] == "macro":
            out.append("    is_macro_cell : true;")
        for port in group["ports"]:
            head = (f"    bus ({port['name']}) {{\n      bus_type : {_bus_type(port['width'])};"
                    if port["width"] > 1 else f"    pin ({port['name']}) {{")
            out += [head, f"      direction : {port['direction']};"]
            if port["direction"] == "input":
                out.append(f"      capacitance : {number(pin_capacitance_ff)};")
                if port["name"] == CLOCK_PORT:
                    out.append("      clock : true;")
                elif has_clock:
                    for kind, value in (("setup_rising", check_ps), ("hold_rising", 0.0)):
                        out += ["      timing () {", f'        related_pin : "{CLOCK_PORT}";',
                                f"        timing_type : {kind};",
                                f'        rise_constraint (scalar) {{ values ("{number(value)}"); }}',
                                f'        fall_constraint (scalar) {{ values ("{number(value)}"); }}', "      }"]
            elif has_clock:
                out += ["      timing () {", f'        related_pin : "{CLOCK_PORT}";',
                        "        timing_type : rising_edge;",
                        f'        cell_rise (scalar) {{ values ("{number(launch_ps)}"); }}',
                        f'        rise_transition (scalar) {{ values ("{number(transition_ps)}"); }}',
                        f'        cell_fall (scalar) {{ values ("{number(launch_ps)}"); }}',
                        f'        fall_transition (scalar) {{ values ("{number(transition_ps)}"); }}', "      }"]
            out.append("    }")
        out.append("  }")
    out.append("}")
    return "\n".join(out) + "\n"


def area_report(manifest: dict, final_instances: list[str] | None, standard_cell_area: float | None,
                table: MacroAreaTable, model_areas: dict[str, dict] | None = None) -> dict:
    """Area accounting of one run: standard cells, macros by shape, excluded models, total.

    final_instances: the stub cells of the mapped netlist; an instance of the manifest that is not in
    it was removed by optimization (unused) and is not counted. model_areas: per model stub, the
    result of its stand-alone synthesis ({"area_um2": ..., "note": ...}), for information only."""
    kept = None if final_instances is None else set(final_instances)
    macros, models, removed = [], [], []
    for group in manifest["stubs"]:
        present = [path for path in group["instances"] if kept is None or path in kept]
        removed += [{"stub": group["stub"], "path": path} for path in group["instances"] if path not in present]
        if group["kind"] == "macro":
            shape = shape_from_record(group["shape"])
            area = table.area(shape)
            macros.append({"module": group["module"], "stub": group["stub"], **group["shape"],
                           "shape": key_label(shape_key(shape)), "count": len(present),
                           "area_each_um2": round(area.area_um2, 4),
                           "area_total_um2": round(area.area_um2 * len(present), 4),
                           "area_source": area.source, "in_model_fit_range": area.in_fit_range,
                           "area_note": area.note,
                           "timing": "area only (combinational read; path cut at the array)"
                                     if shape.read == "comb" else "assumed SRAM budget (no macro timing view)",
                           "instances": present})
        else:
            measured = (model_areas or {}).get(group["stub"], {})
            each = measured.get("area_um2")
            for path in present:
                models.append({"module": group["module"], "stub": group["stub"], "role": group["role"],
                               "path": path, "parameters": group["parameters"],
                               "standalone_area_um2": each, "standalone_note": measured.get("note", "")})
    if kept is not None:
        known = {path for group in manifest["stubs"] for path in group["instances"]}
        unknown = sorted(kept - known)
        if unknown:
            raise ValueError(f"stub cells in the netlist that the manifest does not list: {unknown}")
    macro_area = round(sum(row["area_total_um2"] for row in macros), 4)
    model_values = [row["standalone_area_um2"] for row in models]
    model_area = round(sum(model_values), 4) if models and all(v is not None for v in model_values) else None
    total = None if standard_cell_area is None else round(standard_cell_area + macro_area, 4)
    return {"schema_version": 1, "top": manifest["top"], "macro_mode": manifest["macro_mode"],
            "standard_cell_area_um2": standard_cell_area,
            "macro_table": table.describe(),
            "macros": macros, "macro_count": sum(row["count"] for row in macros), "macro_area_um2": macro_area,
            "excluded_models": models, "excluded_model_area_um2": 0.0 if not models else model_area,
            "excluded_model_area_note": "Stand-alone synthesis of each model with its instance parameters, "
                                        "for information; the models are not in the standard-cell area "
                                        "or in the total.",
            "removed_unused_instances": removed,
            "total_area_um2": total,
            "total_definition": "standard cells + macros (models excluded)",
            "mapped_netlist_checked": kept is not None}


def area_markdown(design: str, report: dict) -> list[str]:
    """Markdown section of one design's area accounting."""
    def um2(value) -> str:
        return "-" if value is None else f"{value:,.1f}"

    lines = ["", f"## Area with SRAM macros: {design} (`{report['top']}`)", "",
             "| Item | Count | Area (µm²) |", "|---|---:|---:|",
             f"| Standard cells (mapped Liberty area) | - | {um2(report['standard_cell_area_um2'])} |",
             f"| SRAM macros (macro area table) | {report['macro_count']} | {um2(report['macro_area_um2'])} |",
             f"| **Total** (standard cells + macros) | - | **{um2(report['total_area_um2'])}** |",
             f"| Excluded memory models (not in the total) | {len(report['excluded_models'])} | "
             f"{um2(report['excluded_model_area_um2'])} |"]
    if report["macros"]:
        lines += ["", "| Macro module | Shape | Read | Count | Area each (µm²) | Area total (µm²) | Area source |",
                  "|---|---|---|---:|---:|---:|---|"]
        for row in report["macros"]:
            source = row["area_source"] + ("" if row["in_model_fit_range"] else ", extrapolated")
            lines.append(f"| `{row['module']}` | {row['shape']} | {row['read']} | {row['count']} | "
                         f"{um2(row['area_each_um2'])} | {um2(row['area_total_um2'])} | {source} |")
    if report["excluded_models"]:
        lines += ["", "| Excluded model | Role | Instance path | Stand-alone area (µm²) |", "|---|---|---|---:|"]
        for row in report["excluded_models"]:
            lines.append(f"| `{row['module']}` | {row['role']} | `{row['path']}` | "
                         f"{um2(row['standalone_area_um2'])} |")
    for row in report["removed_unused_instances"]:
        lines.append(f"- Removed as unused by optimization (not counted): `{row['path']}` ({row['stub']})")
    lines += [f"- Note: {note}" for note in report.get("notes", [])]
    measured = report["macro_table"]["measured_file"]
    lines += ["", "- Macro areas: " + (f"measured macros from `{measured}` where listed, otherwise " if measured else "")
              + f"the {report['macro_table']['model']}.",
              "- The excluded models are black boxes in this netlist; their stand-alone area is reported "
              "for information and is not part of any total."]
    return lines


def declared_parameters(source: Path, module: str) -> list[str]:
    """Names of the overridable parameters in a module's header (not its localparams)."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source.read_text(encoding="utf-8"), flags=re.S)
    header = re.search(rf"\bmodule\s+{re.escape(module)}\s*#\s*\((.*?)\)\s*\(", text, re.S)
    if not header:
        return []
    names = []
    for item in re.split(r",(?![^\[]*\])", header[1]):
        match = re.match(r"\s*parameter\b[^=]*?\b([A-Za-z_]\w*)\s*=", item, re.S)
        if match:
            names.append(match[1])
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe and bind black-box cells to per-shape stubs "
                                                 "(run by the synthesis script through Yosys exec).")
    sub = parser.add_subparsers(dest="command", required=True)
    for action, text in (("probe", "write the capture script for the listed black-box cells"),
                         ("bind", "bind the captured cells to per-shape stubs")):
        action_parser = sub.add_parser(action, help=text)
        action_parser.add_argument("--directory", type=Path, required=True,
                                   help="directory of the design's black-box files")
        action_parser.add_argument("--design", required=True, help="design name (the files' prefix)")
        action_parser.add_argument("--top", required=True)
        action_parser.add_argument("--macro-mode", choices=[m for m in MACRO_MODES if m != "off"], default="sram")
    args = parser.parse_args()
    files = paths(args.directory, args.design)
    try:
        if args.command == "probe":
            found = probe(args.top, files, args.macro_mode)
            print(f"[blackbox] {'black-box cells present' if found else 'no black-box cells'}")
            return 0
        manifest = bind(files["cells"], args.top, files, args.macro_mode)
    except (ValueError, KeyError, OSError) as error:
        # Yosys exec logs only the standard output of the command.
        print(f"[blackbox] ERROR: {error}")
        return 1
    print(f"[blackbox] {len(manifest['stubs'])} stub modules, "
          f"{sum(len(group['instances']) for group in manifest['stubs'])} instances")
    return 0


if __name__ == "__main__":
    sys.exit(main())
