"""Read simulator results: symbols, output memory, completion lines, kernel oracles."""
import json
import math
import re
import struct

from tools.lib.kernel_images import (BATCH1_CASES, DESYNC_CASES, batch1_reference, dataset, desync_case,
                                     desync_reference, gather_dataset, gelu_dataset, gelu_exact, inputs, reference)


def address(image, name):
    """Byte address of a data/BSS symbol in an image's symbols.txt."""
    match = re.search(r"^([0-9a-f]+) [BbDd] " + re.escape(name) + r"$",
                      (image / "symbols.txt").read_text(), re.M)
    if not match:
        raise ValueError(f"Missing image symbol {name}: {image}")
    return int(match[1], 16)


symbol = address


def f32bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def output_bits(dump, image, count):
    words = [int(word, 16) for word in dump.read_text().splitlines()]
    start = address(image, "output") // 4
    result = words[start:start + count]
    if len(result) != count:
        raise ValueError("Truncated output memory")
    return result


def validate_output(case, actual):
    """Independent host oracles of the FP32 kernels (gemm, reduce, softmax, gather, axpy at any size in
    the case name, gemm32b2/b4) and of their compiler versions (*_llvm)."""
    case = case.removesuffix("_llvm")
    # The cache-blocked kernels (gemm{n}cb, axpy{n}cb) and the packed and pk6 controls (gemm{n}cbk, gemm{n}cbpk6)
    # have the data and oracle of gemm{n} and axpy{n}.
    blocked = re.fullmatch(r"((?:gemm|axpy)\d+)cb(?:k|pk6|x\d\d)?", case)
    if blocked:
        case = blocked[1]
    if case in BATCH1_CASES:
        return validate_batch1(case, actual)
    # The irregular scratchpad kernels and the RVV spmv{n}: the oracles of gather{n} and dsspmv{n}.
    from tools.lib import irregular_kernels
    if case in irregular_kernels.BUILT_CASES:
        if actual != irregular_kernels.reference_bits(case):
            raise ValueError(f"Independent bit-exact host oracle failed: {case}")
        return {"bit_exact_host_oracle": "PASS"}
    if case in DESYNC_CASES:
        # dschase has one output per thread (the chains are cut for that thread count); the other
        # desynchronized kernels' outputs do not depend on the partition.
        threads = len(actual) if desync_case(case)[0] == "dschase" else 0
        if actual != desync_reference(case, threads):
            raise ValueError(f"Independent bit-exact host oracle failed: {case}")
        return {"bit_exact_host_oracle": "PASS"}
    if case == "mainmem":
        # The main-memory probe (kernel_images.compile_main_memory_probe): its constants, read back.
        from tools.lib.kernel_images import MAIN_MEMORY_PROBE_EXPECTED
        if actual != MAIN_MEMORY_PROBE_EXPECTED:
            raise ValueError(f"Main-memory probe returned {[hex(x) for x in actual]}")
        return {"bit_exact_host_oracle": "PASS"}
    probe = re.fullmatch(r"probe(\d+)r([148])", case)
    if probe:
        # FMA probe: 256 rounds of acc[r] += a[r]*b over 1, 4 or 8 accumulators (rows).
        n, rows = int(probe[1]), int(probe[2])
        ai, bi = dataset(0, n)[:2]
        if actual != [f32bits(256 * ai[r] * bi[c] / 16) for r in range(rows) for c in range(n)]:
            raise ValueError(f"Independent bit-exact host oracle failed: {case}")
        return {"bit_exact_host_oracle": "PASS"}
    sized = re.fullmatch(r"(gemm|reduce|softmax|gather|axpy)(\d+)(?:b[124]|pk\d|t|a|tc(?:s|f|sf|pk6|sgb|sgc|sg|x\d{3,4})?|ssr|ssrfrep|frep)?", case)
    if not sized or (case != sized[1] + sized[2] and not re.fullmatch(r"gemm32b[24]|gemm\d+pk\d|axpy\d+[ta]|axpy\d+b[124]|(gemm|axpy)\d+(tc(?:s|f|sf|pk6|sgb|sgc|sg|x\d{3,4})?|ssr|ssrfrep|frep)", case)):
        raise ValueError(f"Unknown workload {case}")
    name, n = sized[1], int(sized[2])
    if name == "softmax":
        values = [struct.unpack("<f", struct.pack("<I", word))[0] for word in actual]
        refs = reference(inputs(n))
        if len(values) != len(refs) or any(not math.isfinite(x) or x <= 0 or
                abs(x - y) > 2e-8 + 0.002 * y for x, y in zip(values, refs)):
            raise ValueError("Independent host softmax oracle failed")
        total = math.fsum(values)
        if abs(total - 1) > 0.001:
            raise ValueError("Softmax probability-sum oracle failed")
        return {"max_abs_error": max(abs(x - y) for x, y in zip(values, refs)),
                "max_rel_error": max(abs(x - y) / y for x, y in zip(values, refs)),
                "probability_sum": total}
    if name == "gemm":
        refs = dataset(1, n)[3]
    elif name == "reduce":
        refs = [sum(dataset(0, n)[0]) / 4]
    elif name == "axpy":
        # output = 0.75*a + b with a = ai/4 and b = bi/4.
        ai, bi = dataset(0, n)[:2]
        refs = [(3 * x + 4 * y) / 16 for x, y in zip(ai, bi)]
    else:
        refs = gather_dataset(n)[4]
    if actual != [f32bits(value) for value in refs]:
        raise ValueError(f"Independent bit-exact host oracle failed: {case}")
    return {"bit_exact_host_oracle": "PASS"}


def validate_batch1(case, actual):
    """Batch-1 kernels: every output word equals the host reference bit for bit (k-means labels as integers).
    GELU's reference models the custom EXP (the faithful FP32Exp) bit for bit; as a check of that model,
    independent of it, every GELU output must also lie within 2e-6 (relative) + 1e-7 of the exact GELU
    x/(1 + exp(-1.702x)). The bound: c = fl(-1.702) and t = fl(c*x) each add a relative error of at most 2^-24,
    an absolute error of at most 6.81*2^-23 = 8.1e-7 in t (|t| <= 6.81 for |x| <= 4) and hence a relative
    error of 8.1e-7 in exp(t); the faithful EXP adds less than 2^-23 = 1.2e-7 relative; the error of the
    EXP result reaches y = x/(1 + e) damped by e/(1 + e) < 1; fl(1 + e) and fl(x/d) add 2^-24 each:
    about 1.05e-6 in all. The absolute term covers y near 0."""
    if actual != batch1_reference(case):
        raise ValueError(f"Independent bit-exact host oracle failed: {case}")
    result = {"bit_exact_host_oracle": "PASS"}
    if case.startswith("gelu"):
        xs = gelu_dataset(len(actual))[0]
        values = [struct.unpack("<f", struct.pack("<I", word))[0] for word in actual]
        errors = [(abs(y - gelu_exact(x)), abs(gelu_exact(x))) for x, y in zip(xs, values)]
        if any(error > 2e-6 * scale + 1e-7 for error, scale in errors):
            raise ValueError(f"GELU error bound against the exact GELU failed: {case}")
        result.update(max_abs_error_vs_exact_gelu=max(e for e, _ in errors),
                      max_rel_error_vs_exact_gelu=max(e / s for e, s in errors if s))
    return result


# The fields of [measure] that the negative control may change: the whole-program counts, named *_program
# (tests/assumption1/ext_bytes_counter.hpp). They include the result check after the kernel window, and the run
# that reports a wrong result executes other code there than the passing run: it can leave the check early
# (fewer data reads, for example a softmax image that stops before its sum check), take a failure path on an
# instruction-cache line the passing path never fetches (one more refill), or poll the other harts' completion
# flags a different number of times (bench_finish of the common runtime). The same rule holds for every core
# and program. Every other field, and so every field of the kernel window, must be equal in the two runs.
WHOLE_PROGRAM_SUFFIX = "_program"


def same_kernel_measurement(good, bad):
    """Whether the negative-control run measured what the target run measured: the [measure] records are equal
    except for the whole-program fields (WHOLE_PROGRAM_SUFFIX)."""
    strip = lambda record: {key: value for key, value in record.items() if not key.endswith(WHOLE_PROGRAM_SUFFIX)}
    return strip(good) == strip(bad)


def parse_log(path):
    """Completion status and the [measure] record of one simulator log."""
    text = path.read_text()
    status = re.search(r"total_cycles=(\d+) tohost=0x([0-9a-f]{8}) (PASS|FAIL)", text)
    metrics = re.search(r"\[measure\] (\{.*\})", text)
    if not status or not metrics:
        raise ValueError(f"Missing explicit tohost/measurement result: {path}")
    result = {"cycles": int(status[1]), "tohost": int(status[2], 16), "status": status[3],
              "measurement": json.loads(metrics[1])}
    # Whole-program data-cache event counts, printed only when the cache is built in.
    dcache = re.search(r"\[dcache\] (\{.*\})", text)
    if dcache:
        result["dcache"] = json.loads(dcache[1])
    # The same counts over the kernel window (the harness's markers), when the run has markers.
    kernel = re.search(r"\[dcache-kernel\] (\{.*\})", text)
    if kernel:
        result["dcache_kernel"] = json.loads(kernel[1])
    # Instruction-cache events (+ICACHE_STATS): RVV prints the whole run, the kernel window and its own
    # stall re-presentations; the GPU prints the whole run and the kernel window.
    for key, tag in (("icache", "icache"), ("icache_kernel", "icache-kernel"), ("icache_core", "icache-core"),
                     ("icache", "icache-gpu"), ("icache_kernel", "icache-gpu-kernel")):
        found = re.search(r"\[" + tag + r"\] (\{.*\})", text)
        if found:
            result[key] = json.loads(found[1])
    # GPU kernel-window events (Gpu_partitionedCore [gpu-kernel]: FMA lane operations, instructions, SSR
    # stream events), when the run has markers.
    gpu_kernel = re.search(r"\[gpu-kernel\] (\{.*\})", text)
    if gpu_kernel:
        result["gpu_kernel"] = json.loads(gpu_kernel[1])
    # Keep per-frontend admission counters separate from kernel measurements.
    # GPU logs contain one record per partition; retaining only the last would
    # silently undercount. Legacy logs have no records and remain unchanged.
    issues = []
    for found in re.finditer(r"\[(rvv|gpu|mimd)-issue\] (\{[^\n]*\})", text):
        counters = json.loads(found[2])
        counters.setdefault("window", "whole_program")
        issues.append({"core": found[1], **counters})
    if issues:
        result["issue_events"] = issues
    # GPU instruction and FREP events (Gpu_partitionedCore, simulation only): whole run and kernel window.
    for key, tag in (("frep_events", "gpu-frep"), ("frep_kernel_events", "gpu-frep-kernel")):
        found = re.search(r"\[" + tag + r"\] (\{.*\})", text)
        if found:
            result[key] = json.loads(found[1])
    return result
