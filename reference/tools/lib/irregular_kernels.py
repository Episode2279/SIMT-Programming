"""The irregular kernels (gather and CSR SpMV) on the memory organizations of the three cores.

Scratchpad organization B (TCDM + DMA, core_overrides.<core>.DSIDE = 3), the double-buffered kernels of
tests/assumption1/tcdm_irregular_kernels.c (SPMD: the MIMD cluster, and the GPU core with TC_GPU) and
tcdm_irregular_kernels_rvv.c (RVV):
  gather{1024,4096,16384}tc  the data and oracle of gather{n} (kernel_images.gather_dataset); the table a resident in
                             the TCDM when it fits beside the stream buffers (moved in inside the measured window),
                             otherwise read directly from external memory (gather16384 on a 64 KiB TCDM)
  spmv{512,4096}tc           the data and oracle of dsspmv{n} (kernel_images.dsspmv_dataset); x resident, chunks of
                             rows (ending at row boundaries) of row pointers, column offsets and values streamed in
  spmv{512,4096}tcre         RVV: the same chunks with the rows mapped one per vector element (rvv_csr_rows.h)
Organization D (the private mapping, tcdm.mapping per_source / per_core: one region per request source of the MIMD
cluster and of the GPU; with tcdm.dma_broadcast, D with broadcast) runs the same SPMD kernels with every source's part
of each chunk in its own region. The operand that every thread reads (the table a, the vector x) is copied into
every region when it fits beside the region's buffers and stacks (one DMA command per source, or one broadcast
command), and is otherwise read through the external aperture (one external access per element or nonzero).
The organizations without a scratchpad (A: the LSU without a cache, A2: the data cache) run the same data with the
same inner loops on the arrays in place: gather{n} (scaling.c; every core), dsspmv{n} (desync_kernels.c; MIMD,
GPU) and spmv{n} and spmv{n}re (tests/assumption1/irregular_kernels_rvv.c; RVV: the CSR rows of rvv_csr_rows.h).
The RVV SpMV has two mappings, candidates of the same cell: row-wise (spmv{n}, spmv{n}tc: one strip per row with a
reduction) and one row per vector element (suffix re: the CSR-scalar mapping of the SPMD cores' one row per thread,
the rows of a strip in lockstep up to the strip's longest row). Both take the same data, oracle, tile rule and DMA
traffic.

This module holds the tile rule of the scratchpad kernels, their image builder (and that of spmv{n}), the analytic
DMA traffic and external accesses of their measured window, the exact FP32 FMA counts and the host oracles.
"""
import json
import re

from tools.lib import kernel_images as ki
from tools.lib.repo import ROOT, run
from tools.lib.tcdm_config import tcdm_source_lanes

GATHER_SIZES = (1024, 4096, 16384)
SPMV_SIZES = (512, 4096)
# The RVV SpMV mapped one row per vector element (rvv_csr_rows.h csr_rows_rvv_elements), on the scratchpad and on the
# arrays in place.
RVV_ROW_PER_ELEMENT_CASES = (*(f"spmv{n}tcre" for n in SPMV_SIZES), *(f"spmv{n}re" for n in SPMV_SIZES))
# The scratchpad kernels (organization B) and the cores they exist for (spmv{n}tcre: RVV only, RVV_ONLY_CASES).
TC_CASES = (tuple(f"gather{n}tc" for n in GATHER_SIZES) + tuple(f"spmv{n}tc" for n in SPMV_SIZES)
            + tuple(f"spmv{n}tcre" for n in SPMV_SIZES))
TC_CORES = ("mimd", "rvv", "gpu")
# The RVV CSR SpMV on the arrays in place, both mappings (the SPMD cores run dsspmv{n} with the same data and oracle).
RVV_SPMV_CASES = (*(f"spmv{n}" for n in SPMV_SIZES), *(f"spmv{n}re" for n in SPMV_SIZES))
# The cases of the RVV core alone: its SpMV on the arrays in place and its row-per-element mapping on the scratchpad
# (the SPMD cores run one row per thread: dsspmv{n} and spmv{n}tc).
RVV_ONLY_CASES = (*RVV_SPMV_CASES, *(f"spmv{n}tcre" for n in SPMV_SIZES))
# Every case of the comparison: the scratchpad kernels and their counterparts on the arrays in place.
CACHE_CASES = (*(f"gather{n}" for n in GATHER_SIZES), *(f"dsspmv{n}" for n in SPMV_SIZES), *RVV_SPMV_CASES)
BUILT_CASES = TC_CASES + RVV_SPMV_CASES          # the cases compile_irregular builds
# The largest chunk of the element kernels (as the AXPY chunks of kernel_images.tcdm_tile_params): a gather chunk has
# at most this many elements, a SpMV chunk about this many nonzeros (rows of the mean length).
ELEMENT_CHUNK = 1024
SPMV_MEAN_ROW = (1 + ki.DS_SPMV_MAX_ROW) // 2


def irregular_case(case):
    """(kind, n, scratchpad) of an irregular case: kind gather or spmv; ValueError for anything else."""
    match = re.fullmatch(r"(gather|dsspmv|spmv)(\d+)(tc)?(?:re)?", case)
    if not match or case not in TC_CASES + CACHE_CASES:
        raise ValueError(f"Unknown irregular case {case}")
    return ("gather" if match[1] == "gather" else "spmv"), int(match[2]), bool(match[3])


def expected_fmas(case):
    """The FP32 FMAs of an irregular case: one per gathered element, one per nonzero of the matrix."""
    kind, n, _ = irregular_case(case)
    return n if kind == "gather" else ki.dsspmv_dataset(n)[0][-1]


def spmv_chunk_nonzeros(n, rows):
    """The largest number of nonzeros in a chunk of rows consecutive rows of the dsspmv{n} matrix."""
    rowptr = ki.dsspmv_dataset(n)[0]
    return max(rowptr[r + rows] - rowptr[r] for r in range(0, n, rows))


def tile_params(kind, n, tcdm_bytes, stacks, unit, sources=None, x_external=False):
    """Compile-time parameters of the scratchpad kernels (tcdm_irregular_kernels*.c) on a TCDM of tcdm_bytes, of
    which stacks bytes are the thread stacks at the top (kernel_images.tcdm_stack_bytes); unit: the granularity of a
    chunk (whole loop trips of every thread; RVV: whole vector registers).
    gather: TC_CHUNK elements per step (double-buffered off, b, c and output: 8 * 4 * TC_CHUNK bytes), at most
    ELEMENT_CHUNK and n / 2 (at least two steps), halved until the buffers fit; TC_TABLE 1 when the table (4n bytes,
    at offset 0) fits beside them, else the chunk rule without the table and TC_TABLE 0 (the indexed loads read
    external memory).
    spmv: x resident (4n bytes at offset 0), TC_ROWS rows per chunk (at most ELEMENT_CHUNK / SPMV_MEAN_ROW and n / 2),
    three row-pointer buffers of TC_ROWS + 1 words, double-buffered col and val of TC_NZ words (the largest chunk of
    the matrix, spmv_chunk_nonzeros) and y of TC_ROWS words, halved until they fit.
    sources (the private mapping): tcdm_bytes, stacks and unit describe one private region (its size, the stacks and
    the loop trips of the source's threads); a chunk is split into sources equal parts, one per region, and the same
    rule gives the part: TC_CHUNK_SRC elements (TC_ROWS_SRC rows; TC_NZ the largest part of the matrix), at most the
    shared limits divided by sources, with TC_CHUNK = sources * TC_CHUNK_SRC (TC_ROWS). The operand every thread
    reads is copied into every region when it fits beside the part's buffers: the table as above, and x with TC_X 1;
    x_external allows TC_X 0 (the loads of x read external memory) when x does not fit."""
    parts = sources or 1
    space = (f"{tcdm_bytes}-byte private region ({stacks} B of it stacks)" if sources else
             f"{tcdm_bytes}-byte scratchpad")
    if kind == "gather":
        for resident in (1, 0):
            table = 4 * n * resident
            fits = lambda ch: 4 * 8 * ch + table + stacks <= tcdm_bytes and not n % (ch * parts) and not ch % unit
            chunk = min(ELEMENT_CHUNK, n // 2) // parts
            while chunk >= unit and not fits(chunk):
                chunk //= 2
            if chunk >= unit and fits(chunk):
                return {"TC_CHUNK": chunk * parts, **({"TC_CHUNK_SRC": chunk} if sources else {}), "TC_TABLE": resident}
        raise ValueError(f"gather{n} chunks of {unit} elements do not fit a {space}")
    if kind == "spmv":
        for resident in (1, 0) if x_external else (1,):
            def footprint(rows):
                return 4 * (n * resident + 3 * (rows + 1) + 4 * spmv_chunk_nonzeros(n, rows) + 2 * rows) + stacks
            fits = lambda rows: not n % (rows * parts) and not rows % unit and footprint(rows) <= tcdm_bytes
            rows = min(ELEMENT_CHUNK // SPMV_MEAN_ROW, n // 2) // parts
            while rows >= unit and not fits(rows):
                rows //= 2
            if rows >= unit and fits(rows):
                return {"TC_ROWS": rows * parts, "TC_NZ": spmv_chunk_nonzeros(n, rows),
                        **({"TC_ROWS_SRC": rows, "TC_X": resident} if sources else {})}
        if sources and not x_external:
            raise ValueError(f"spmv{n}: x ({4 * n} B) and chunks of {unit} rows do not fit a {space}, and a request "
                             "source of several word lanes cannot read x through the external aperture with an exact "
                             "access count (lanes of one request that read the same word share one access)")
        raise ValueError(f"spmv{n}: {'chunks' if sources else 'x and chunks'} of {unit} rows do not fit a {space}")
    raise ValueError(f"unknown irregular kernel {kind}")


def layout_bytes(kind, n, tiles):
    """Bytes of a scratchpad kernel's buffers below the stacks: in the TCDM, or with a private mapping in every
    region (the source's part of every buffer and its copy of the resident operand)."""
    if kind == "gather":
        return 4 * (8 * tiles.get("TC_CHUNK_SRC", tiles["TC_CHUNK"]) + n * tiles["TC_TABLE"])
    rows = tiles.get("TC_ROWS_SRC", tiles["TC_ROWS"])
    return 4 * (n * tiles.get("TC_X", 1) + 3 * (rows + 1) + 4 * tiles["TC_NZ"] + 2 * rows)


def operand_resident(tiles):
    """Whether the operand every thread reads (the gather table, the SpMV x) is in the TCDM (a copy in every private
    region) or read through the external aperture."""
    return bool(tiles.get("TC_TABLE", tiles.get("TC_X", 1)))


def spmd_tile_params(kind, n, threads, tcdm_bytes, sources=None, source_lanes=1):
    """The tile rule for threads SPMD threads (stacks of kernel_images.TCDM_STACK_BYTES each): every thread takes whole
    loop trips of a chunk. sources (the private mapping; None: the shared one): the rule on one of the sources private
    regions of tcdm_bytes / sources bytes, with the stacks of its threads / sources threads, which take whole loop
    trips of the source's part of a chunk. source_lanes: the word lanes of a request source (tcdm_source_lanes); only
    a source of one lane (a MIMD core) may read x through the external aperture, because the lanes of one request
    that read the same word of x share one external access (the access count of the window is then not the kernel's
    nonzeros); the gather's offsets are a permutation, so its table can be external for every source."""
    if not sources:
        return tile_params(kind, n, tcdm_bytes, ki.tcdm_stack_bytes(threads), threads)
    if threads % sources or tcdm_bytes % sources:
        raise ValueError(f"{sources} private regions need the threads and the scratchpad divisible by {sources}")
    per_source = threads // sources
    return tile_params(kind, n, tcdm_bytes // sources, ki.tcdm_stack_bytes(per_source), per_source, sources=sources,
                       x_external=source_lanes == 1)


def rvv_tile_params(kind, n, vector_elements, tcdm_bytes):
    """The tile rule for the RVV core (one stack) with VLEN = 32 * vector_elements: gather chunks of whole LMUL-8
    register groups (every strip full at any LMUL), SpMV chunks of whole groups of VLMAX(e32, m1) rows (every y store
    of the row-wise rvv_csr_rows.h a full register). The row-per-element mapping takes the same chunks (its strips
    of VLMAX(e32, LMUL) rows; the last strip of a chunk is shorter where the chunk is not a multiple)."""
    unit = 8 * vector_elements if kind == "gather" else vector_elements
    return tile_params(kind, n, tcdm_bytes, ki.tcdm_stack_bytes(1), unit)


def _header(kind, n, threads):
    """data.h lines (without the warm-up part) and the output count: the data set of gather{n} or dsspmv{n}."""
    if kind == "spmv":
        text, outputs = ki.desync_header(f"dsspmv{n}", threads)
        return text.rstrip("\n").split("\n"), outputs
    ai, bi, ci, perm, ref = ki.gather_dataset(n)
    lines = ["#define WORKLOAD 4", f"#define DATA_N {n}", f"#define MATRIX_N {n}", f"#define OUTPUTS {n}",
             ki._c_floats("a", [v / 4 for v in ai]), ki._c_floats("b", [v / 4 for v in bi]),
             ki._c_floats("c", [v / 4 for v in ci]), ki._c_words("off", [4 * p for p in perm]),
             f"uint32_t expected[{n}]={{" + ",".join(f"0x{ki.bits(v):08x}U" for v in ref) + "};",
             f"float output[{n}] __attribute__((aligned(16)))={{" + ",".join("12345.0f" for _ in ref) + "};"]
    return lines, n


def _dummy(kind, n, threads, arrays):
    """The dummy arrays of a two-pass image: valid copies of the tables that steer the accesses (gather offsets, CSR
    row pointers and column offsets), the values aliased to the region (kernel_images.warmup_header)."""
    if kind == "spmv":
        return ki._desync_dummy(f"dsspmv{n}", threads, arrays)
    return ki._scaling_dummy(arrays, 4, n)


def scratchpad_tiles(core, case, threads, tc):
    """The tile parameters of a scratchpad kernel and the record that the image keeps (tiles.json) for the scratchpad
    tc (the image parameters of a tcdm block, kernel_images.TCDM_DEFAULTS for omitted keys; MIMD and GPU with
    threads_per_core = the threads of a request source, RVV with vector_elements = VLEN / 32) and threads SPMD threads
    (RVV: 1). Double buffering only. The shared mapping: the rule on the whole scratchpad. The private mapping (SPMD
    cores with two or more request sources; with or without dma_broadcast): the rule on one region; the record then
    also has the sources, the region size and the broadcast, and its stack and footprint bytes are those of one
    region. table_resident: whether the operand every thread reads (the gather table, x) is in the TCDM or read
    through the external aperture. A case that does not fit raises ValueError with its sizes."""
    kind, n, scratchpad = irregular_case(case)
    if not scratchpad or core not in TC_CORES or (case in RVV_ONLY_CASES and core != "rvv"):
        raise ValueError(f"{case} on {core} is not a scratchpad kernel of "
                         f"{'rvv' if case in RVV_ONLY_CASES else ', '.join(TC_CORES)}")
    private = tc["mapping"] in ki.PRIVATE_TCDM_MAPPINGS
    if tc["kernel_mode"] != "double":
        raise ValueError(f"{case}: the irregular scratchpad kernels use double buffering (tcdm.kernel_mode double)")
    if (not private and tc["mapping"] != "word_interleaved") or (tc["dma_broadcast"] and not private):
        raise ValueError(f"{case}: tcdm.mapping must be word_interleaved or per_source (dma_broadcast needs "
                         "per_source)")
    capacity = tc["capacity_bytes"]
    record = {}
    if core == "rvv":
        if private:
            raise ValueError(f"{case}: the RVV core has one request source, so its irregular scratchpad kernels use "
                             "the shared mapping")
        ve = tc.get("vector_elements")
        if type(ve) is not int or ve < 4 or ve & (ve - 1):
            raise ValueError("the RVV scratchpad kernels need tcdm.vector_elements = VLEN / 32")
        tiles, stacks = rvv_tile_params(kind, n, ve, capacity), ki.tcdm_stack_bytes(1)
    else:
        per_source = tc["threads_per_core"]
        if type(per_source) is not int or per_source < 1 or threads % per_source:
            raise ValueError("tcdm.threads_per_core must be positive and divide the hart count")
        if private:
            sources = threads // per_source
            region = capacity // sources
            if sources < 2 or sources & (sources - 1) or per_source & (per_source - 1) or region & (region - 1):
                raise ValueError(f"{case}: tcdm.mapping per_source needs two or more request sources and power-of-two "
                                 "sources, threads per source and regions")
            tiles = spmd_tile_params(kind, n, threads, capacity, sources, tcdm_source_lanes(core, 4 * sources))
            stacks = ki.tcdm_stack_bytes(per_source)
            record = {"sources": sources, "region_bytes": region, "dma_broadcast": bool(tc["dma_broadcast"])}
        else:
            tiles, stacks = spmd_tile_params(kind, n, threads, capacity), ki.tcdm_stack_bytes(threads)
    return tiles, {"tiles": tiles, "scratchpad_bytes": capacity, **record, "stack_bytes": stacks,
                   "table_resident": operand_resident(tiles), "footprint_bytes": stacks + layout_bytes(kind, n, tiles)}


def compile_irregular(out, core, width, case, prefix, dmem_bytes=ki.LEGACY_DMEM, code_bytes=ki.CODE_BYTES, tcdm=None, warmup="none",
                      warmup_align=ki.WARMUP_ALIGN, warm_dcache=False):
    """Image of a scratchpad kernel (gather{n}tc, spmv{n}tc, RVV spmv{n}tcre; MIMD and GPU with TEST_THREADS =
    4 * width, RVV with TEST_LMUL = width) or of the RVV spmv{n} and spmv{n}re: data.h, the tile rule's parameters (tiles.json), compile with the flags of
    kernel_images.compile_case, the ISA, layout and stack checks, export and the negative-control image (last expected
    word with bit 0 flipped). tcdm: the scratchpad (kernel_images.TCDM_DEFAULTS for omitted keys; MIMD and GPU with
    threads_per_core = the threads of a request source, RVV with vector_elements = VLEN / 32), double buffering only;
    the SPMD cores take the shared mapping or the private one (per_source / per_core, with or without dma_broadcast:
    scratchpad_tiles), the RVV core the shared one. warmup, warmup_align as compile_case. warm_dcache must be false:
    these images do not load their data set into the data cache.
    Returns (image, outputs, stack bound)."""
    kind, n, scratchpad = irregular_case(case)
    ki.require_cold_cache(f"the irregular kernel {case}", warm_dcache)
    if case not in BUILT_CASES:
        raise ValueError(f"{case} is built by its own image builder (kernel_images)")
    if scratchpad and core not in TC_CORES:
        raise ValueError(f"{case} is a scratchpad (DSIDE=3) kernel of {', '.join(TC_CORES)}")
    if case in RVV_ONLY_CASES and core != "rvv":
        raise ValueError(f"{case} is an RVV CSR SpMV; the SPMD cores run one row per thread, dsspmv{n} and "
                         f"spmv{n}tc (the same data and oracle)")
    ki._check_warmup_mode(warmup, core)
    threads = 1 if core == "rvv" else 4 * width
    d = out / "images" / f"{core}{width}-{case}"
    d.mkdir(parents=True)
    lines, outputs = _header(kind, n, threads)
    flags = ["-DBASELINE_RVV", f"-DTEST_LMUL={width}"] if core == "rvv" else [f"-DTEST_THREADS={threads}"]
    if case in RVV_ROW_PER_ELEMENT_CASES:
        flags.append("-DCSR_ROW_PER_ELEMENT=1")
    start = ROOT / "tests/assumption1/scaling_start.s"
    record = None
    if scratchpad:
        tc = {**ki.TCDM_DEFAULTS, **(tcdm or {})}
        tiles, tile_record = scratchpad_tiles(core, case, threads, tc)
        if core == "rvv":
            source = ROOT / "tests/assumption1/tcdm_irregular_kernels_rvv.c"
        else:
            # MIMD: threads_per_core = the harts of a core; GPU: the threads of a partition (its request source).
            per_core = tc["threads_per_core"]
            flags += [f"-DTC_THREADS_PER_CORE={per_core}", *(["-DTC_GPU=1"] if core == "gpu" else [])]
            if "sources" in tile_record:
                # One private region per request source, with the stacks of its threads (scaling_start_tcdm.S).
                flags += [*ki.tcdm_region_flags(core, tile_record["sources"], per_core, tile_record["region_bytes"]),
                          *(["-DTC_BCAST=1"] if tile_record["dma_broadcast"] else [])]
            source = ROOT / "tests/assumption1/tcdm_irregular_kernels.c"
        flags += [*[f"-D{k}={v}" for k, v in tiles.items()], f"-DTCDM_BASE={tc['base']:#x}u",
                  f"-DTCDM_BYTES={tc['capacity_bytes']}u", f"-DDMA_BASE={tc['dma_base']:#x}u", *ki.tcdm_stack_flags()]
        start = ROOT / "tests/assumption1/scaling_start_tcdm.S"
        (d / "tiles.json").write_text(json.dumps(tile_record, indent=1) + "\n")
    else:
        source = ROOT / "tests/assumption1/irregular_kernels_rvv.c"
    if warmup == "dummy":
        arrays = [(m[1], int(m[2])) for m in re.finditer(r"^(?:float|uint32_t) (\w+)\[(\d+)\]", "\n".join(lines), re.M)
                  if m[1] != "expected"]
        warm_lines, record = ki.warmup_header(_dummy(kind, n, threads, arrays), warmup_align)
        lines += warm_lines
    (d / "data.h").write_text("\n".join(lines) + "\n")
    script, data_start, stack_bottom = ki._layout(d, dmem_bytes, ROOT / "tests/link.ld", rodata_in_dmem=False,
                                                  code_bytes=code_bytes)
    ki.link_image(d, [prefix + "gcc", "-march=" + (ki.RVV_MARCH if core == "rvv" else ki.SCALAR_MARCH), "-mabi=ilp32f",
                      "-O1", "-ffp-contract=off", "-fno-builtin", "-fno-tree-vectorize", "-fno-unroll-loops",
                      "-ffreestanding", "-nostdlib", "-static", "-fno-pic", "-fno-pie", "-no-pie", *ki.REPRODUCIBLE_LINK,
                      "-fstack-usage", "-I", str(d), "-I", str(ROOT / "tests/dlpbench"), *flags, str(source), str(start),
                      "-Wl,-T," + str(script), "-Wl,-Map," + str(d / "program.map"), ki.integer_runtime(d, prefix),
                      "-o", str(d / "program.elf")],
                  script, prefix, record)
    run([prefix + "objdump", "-h", str(d / "program.elf")], d / "sections.txt")
    run([prefix + "objdump", "-d", str(d / "program.elf")], d / "disassembly.txt")
    ki.check_image_isa(d / "disassembly.txt", core)
    run([prefix + "nm", "-n", str(d / "program.elf")], d / "symbols.txt")
    try:
        # No GOT, library helper or constant pool; data below the thread stacks; the deepest call chain within the
        # per-thread stack (in the TCDM for the scratchpad kernels).
        stack = ki._check_spmd_image(d, stack_bottom, threads,
                                     ki.TCDM_STACK_BYTES if scratchpad else ki.THREAD_STACK_BYTES)
    except RuntimeError as error:
        if record is not None and "collision" in str(error):
            raise ki.WarmupDoesNotFit(f"{error} (with the dummy data set of the warm-up pass)") from error
        raise
    if record is not None:
        ki.check_warmup_image(d, record)
    ki._export(d, prefix, dmem_bytes, data_start, code_bytes)
    symbols = (d / "symbols.txt").read_text()
    index = int(re.search(r"^([0-9a-f]+) [Dd] expected$", symbols, re.M)[1], 16) // 4 + outputs - 1
    words = (d / "main.hex").read_text().splitlines()
    words[index] = f"{int(words[index], 16) ^ 1:08x}"
    (d / "main_bad.hex").write_text("\n".join(words) + "\n")
    return d, outputs, stack


def dma_transfers(case, image, tiles, sources=None, broadcast=False):
    """The external side of every DMA row of a scratchpad kernel's measured pass: (external byte address, bytes), per
    chunk and, with the private mapping, per source (sources parts of every chunk, one command each). gather: the
    table (TC_TABLE), then per chunk off, b, c and the output; spmv: x (TC_X; resident on the shared mapping), then
    per chunk its row pointers (the part's rows + 1 words), its column offsets and values (no command for a part
    without nonzeros) and its y. The resident table or x crosses the external memory once on the shared mapping and
    with broadcast (one command for every region), and once per source otherwise."""
    from tools.lib.sim_results import address
    kind, n, scratchpad = irregular_case(case)
    if not scratchpad:
        raise ValueError(f"{case} has no DMA")
    parts = sources or 1
    copies = 1 if broadcast else parts
    rows = []
    if kind == "gather":
        chunk = tiles["TC_CHUNK"]
        part = chunk // parts
        if tiles["TC_TABLE"]:
            rows += [(address(image, "a"), 4 * n)] * copies
        for first in range(0, n, part):
            rows += [(address(image, name) + 4 * first, 4 * part) for name in ("off", "b", "c", "output")]
        return rows
    rowptr, per = ki.dsspmv_dataset(n)[0], tiles["TC_ROWS"] // parts
    if tiles.get("TC_X", 1):
        rows += [(address(image, "x"), 4 * n)] * copies
    for first in range(0, n, per):
        k0, k1 = rowptr[first], rowptr[first + per]
        rows.append((address(image, "rowptr") + 4 * first, 4 * (per + 1)))
        if k1 > k0:
            rows += [(address(image, "col") + 4 * k0, 4 * (k1 - k0)), (address(image, "val") + 4 * k0, 4 * (k1 - k0))]
        rows.append((address(image, "output") + 4 * first, 4 * per))
    return rows


def dma_beats(rows, beat_bytes):
    """External beats of DMA rows (Common_tcdmDma: a row moves every beat of beat_bytes that it touches)."""
    return sum((address % beat_bytes + size + beat_bytes - 1) // beat_bytes for address, size in rows)


def window_external_accesses(case, core, threads, tiles):
    """(marker stores, kernel accesses) of external memory in the measured window of a scratchpad kernel. The marker
    stores: the first start marker opens the window and every other marker store lies inside it (2 * threads - 1;
    RVV: the end marker). The kernel's own: one word load per element for the gather whose table is not resident, one
    per nonzero for the SpMV whose x is not resident (private regions too small for a copy), none otherwise (every
    operand is moved by the DMA)."""
    kind, n, _ = irregular_case(case)
    markers = 1 if core == "rvv" else 2 * threads - 1
    return markers, 0 if operand_resident(tiles) else expected_fmas(case)


def validate_tcdm_window(case, metrics, image, *, core, p, threads, beat_bytes, issue_slots=1, vector_elements=None,
                         warp_slices=None):
    """The checks of a scratchpad kernel's measured window ([measure] of the DSIDE=3 harnesses): those of
    tcdm_config.check_tcdm_window (exactly the kernel's FP32 FMAs, consistent FMA/DMA overlap and instruction counts,
    the external accesses of window_external_accesses) and the DMA beats of its transfers (dma_transfers). threads:
    the SPMD thread count (RVV: 1); vector_elements: the RVV VLEN / 32; warp_slices: the GPU's WARP_SLICES. The
    mapping comes from the image's record (tiles.json: the sources and the broadcast of a private mapping). Returns
    the checked values."""
    from tools.lib.tcdm_config import check_tcdm_window
    if core not in TC_CORES:
        raise ValueError(f"no irregular scratchpad kernel for {core}")
    record = json.loads((image / "tiles.json").read_text())
    tiles = record["tiles"]
    fmas = expected_fmas(case)
    markers, own = window_external_accesses(case, core, threads, tiles)
    check_tcdm_window(case, metrics, "double", p, fmas, issue_slots=issue_slots, core=core,
                      vector_elements=vector_elements, warp_slices=warp_slices, threads=threads, kernel_external=own)
    beats = dma_beats(dma_transfers(case, image, tiles, record.get("sources"), record.get("dma_broadcast", False)),
                      beat_bytes)
    if metrics["dma_beats"] != beats:
        raise ValueError(f"{case}: expected {beats} DMA beats of {beat_bytes} B, got {metrics['dma_beats']}")
    return {"fp32_fmas": fmas, "dma_beats": beats, "beat_bytes": beat_bytes, "marker_stores": markers,
            "kernel_external_accesses": own, "tiles": tiles}


def validate_fmas(case, metrics, gpu_kernel=None):
    """The FP32 FMAs of an irregular case in its window where the core counts them (MIMD: backend_fp32_fma_ops or,
    on the scratchpad, fp32_fma_issues of [measure]; GPU: fma_lane_ops of [gpu-kernel]). Returns the count, or None
    when the run counts no FMAs (RVV without the scratchpad)."""
    for counted in (metrics.get("backend_fp32_fma_ops"), metrics.get("fp32_fma_issues"),
                    (gpu_kernel or {}).get("fma_lane_ops")):
        if counted is not None:
            break
    else:
        return None
    expected = expected_fmas(case)
    if counted != expected:
        raise ValueError(f"{case}: expected {expected} FP32 FMAs in the window, got {counted}")
    return expected


def reference_bits(case):
    """Expected output words of a scratchpad kernel or of the RVV spmv{n}, spmv{n}re (those of gather{n} and
    dsspmv{n})."""
    kind, n, _ = irregular_case(case)
    values = ki.gather_dataset(n)[4] if kind == "gather" else ki.dsspmv_dataset(n)[4]
    return [ki.bits(v) for v in values]
