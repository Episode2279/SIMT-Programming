"""Narrow, explicit FP32 semantic-IR -> target C/intrinsics bridge.

This is not general-purpose LLVM/MLIR lowering: only the operations listed here
are accepted. Every loop is generated from validated IR dimensions, rather than
dispatching to a pre-existing hand-written benchmark kernel.
"""

from __future__ import annotations

import math


def _positive(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _rvv_header(lmul: int) -> str:
    return f"""#include <riscv_vector.h>
typedef vfloat32m{lmul}_t workload_vector;
#define WSET __riscv_vsetvl_e32m{lmul}
#define WLOAD __riscv_vle32_v_f32m{lmul}
#define WSTORE __riscv_vse32_v_f32m{lmul}
#define WSPLAT __riscv_vfmv_v_f_f32m{lmul}
#define WFMA __riscv_vfmacc_vf_f32m{lmul}
#define WADD __riscv_vfadd_vv_f32m{lmul}
#define WMUL __riscv_vfmul_vf_f32m{lmul}
"""


def _thread_header(tasks: int) -> str:
    return f"""#include "gpu_simt.h"
/* Same monotonic-phase barrier on both threaded architectures. All resident
 * threads participate, including threads with no interior stencil elements.
 * Flags never reset, so a faster thread entering phase p+1 cannot lose p.
 * The existing common LSU preserves issued store order; no host assistance,
 * FP collective, shared-memory aperture, or speculative cache is involved.
 */
static volatile uint32_t barrier_arrived[{tasks}];
static inline __attribute__((always_inline))
void workload_barrier(unsigned tid, unsigned phase) {{
    __asm__ volatile ("" ::: "memory");
    barrier_arrived[tid] = phase;
    for (unsigned t = 0; t < {tasks}; ++t)
        while (barrier_arrived[t] < phase) {{}}
    __asm__ volatile ("" ::: "memory");
}}
"""


def _matmul(shape: dict, vector: bool, tasks: int) -> str:
    m = _positive(shape.get("m"), "shape.m")
    k = _positive(shape.get("k"), "shape.k")
    n = _positive(shape.get("n"), "shape.n")
    if vector:
        return f"""    (void)tid;
    for (unsigned row = 0; row < {m}; ++row) {{
        for (unsigned col = 0; col < {n};) {{
            size_t vl = WSET({n} - col);
            workload_vector acc = WSPLAT(0.0f, vl);
            for (unsigned k = 0; k < {k}; ++k) {{
                workload_vector rhs = WLOAD(input_b + k * {n} + col, vl);
                acc = WFMA(acc, input_a[row * {k} + k], rhs, vl);
            }}
            WSTORE(output + row * {n} + col, acc, vl);
            col += vl;
        }}
    }}
"""
    # Linear output partitioning handles arbitrary/tail dimensions and keeps
    # neighboring lanes on adjacent columns, without excluding idle threads.
    return f"""    for (unsigned index = tid; index < {m * n}; index += {tasks}) {{
        unsigned row = index / {n};
        unsigned col = index % {n};
        float acc = 0.0f;
        for (unsigned k = 0; k < {k}; ++k)
            acc = gpu_fma(acc, input_a[row * {k} + k], input_b[k * {n} + col]);
        output[index] = acc;
    }}
"""


def _vector_sweep(n: int, src: str, dst: str) -> str:
    return f"""        for (unsigned row = 1; row < {n - 1}; ++row) {{
            for (unsigned col = 1; col < {n - 1};) {{
                size_t vl = WSET({n - 1} - col);
                unsigned i = row * {n} + col;
                workload_vector sum = WLOAD({src} + i, vl);
                sum = WADD(sum, WLOAD({src} + i - 1, vl), vl);
                sum = WADD(sum, WLOAD({src} + i + 1, vl), vl);
                sum = WADD(sum, WLOAD({src} + i + {n}, vl), vl);
                sum = WADD(sum, WLOAD({src} + i - {n}, vl), vl);
                WSTORE({dst} + i, WMUL(sum, stencil_weight, vl), vl);
                col += vl;
            }}
        }}
"""


def _thread_sweep(n: int, tasks: int, src: str, dst: str) -> str:
    interior = n - 2
    return f"""        for (unsigned item = tid; item < {interior * interior}; item += {tasks}) {{
            unsigned i = (1 + item / {interior}) * {n} + 1 + item % {interior};
            float sum = {src}[i] + {src}[i - 1];
            sum = sum + {src}[i + 1];
            sum = sum + {src}[i + {n}];
            sum = sum + {src}[i - {n}];
            {dst}[i] = stencil_weight * sum;
        }}
        workload_barrier(tid, ++phase);
"""


def _jacobi(shape: dict, vector: bool, tasks: int) -> str:
    n = _positive(shape.get("n"), "shape.n")
    steps = _positive(shape.get("steps"), "shape.steps")
    if n < 3:
        raise ValueError("Jacobi needs n >= 3 to contain an interior cell")
    if steps >= (1 << 30):
        raise ValueError("Jacobi steps exceed the monotonic barrier generation range")
    if vector:
        body = f"""    (void)tid;
    for (unsigned i = 0; i < {n * n};) {{
        size_t vl = WSET({n * n} - i);
        WSTORE(output + i, WLOAD(input_a + i, vl), vl);
        i += vl;
    }}
    for (unsigned step = 0; step < {steps}; ++step) {{
"""
        body += _vector_sweep(n, "output", "input_b")
        body += _vector_sweep(n, "input_b", "output")
    else:
        body = f"""    unsigned phase = 1;
    for (unsigned i = tid; i < {n * n}; i += {tasks}) output[i] = input_a[i];
    workload_barrier(tid, phase);
    for (unsigned step = 0; step < {steps}; ++step) {{
"""
        body += _thread_sweep(n, tasks, "output", "input_b")
        body += _thread_sweep(n, tasks, "input_b", "output")
    return body + "    }\n"


def emit_program(ir: dict, core: str, tasks: int, physical_lanes: int, *, hardware_elements=None) -> str:
    """Generate a complete bare-metal program consuming the root's data.h.

    data.h supplies initialized, non-const input_a/input_b and expected[] bit
    patterns in DMEM. The program defines output[] and measurement_start/end.
    The startup translates main's return value to the existing tohost protocol.
    Compile without fast-math and with -ffp-contract=off; matmul explicitly uses
    fused FMA while Jacobi deliberately performs four rounded adds then a mul.
    """
    if core not in {"rvv", "gpu", "carillon"}:
        raise ValueError(f"unsupported architecture: {core}")
    p = _positive(physical_lanes, "physical_lanes")
    n_tasks = _positive(tasks, "tasks")
    if p not in {4, 8, 16} or n_tasks < p or (core != "rvv" and n_tasks not in {4, 8, 16, 32}):
        raise ValueError("require P in {4,8,16}, tasks >= P, and threaded tasks in {4,8,16,32}")
    hw_n = p if hardware_elements is None else hardware_elements
    if type(hw_n) is not int or hw_n < p or hw_n % p or hw_n // p not in (1, 2, 4, 8, 16):
        raise ValueError("hardware_elements must be P times 1, 2, 4, 8 or 16")
    lmul = n_tasks // hw_n
    if n_tasks % hw_n or lmul not in {1, 2, 4, 8}:
        raise ValueError("tasks/hardware_elements must be a supported integer LMUL")
    if ir.get("dtype", "float32") not in {"float32", "f32"}:
        raise ValueError("only FP32 workloads are supported")
    shape = ir.get("shape", {})
    vector = core == "rvv"
    op = ir.get("op")
    if op == "matmul":
        body = _matmul(shape, vector, n_tasks)
        outputs = shape["m"] * shape["n"]
    elif op == "jacobi2d":
        body = _jacobi(shape, vector, n_tasks)
        outputs = shape["n"] ** 2
    else:
        raise ValueError(f"unsupported workload operation: {op}")
    if outputs >= 0x40000000:
        raise ValueError("output count exceeds the tohost diagnostic encoding")
    tolerance = ir.get("tolerance", {"atol": 1e-5, "rtol": 1e-5})
    atol = float(tolerance.get("atol", 1e-5))
    rtol = float(tolerance.get("rtol", 1e-5))
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    # All output words begin as a finite nonzero sentinel in .data; an unexecuted
    # store cannot accidentally pass a zero-valued oracle. No BSS init required.
    header = _rvv_header(lmul) if vector else _thread_header(n_tasks)
    finish = "" if vector else f"""    done[tid] = 1;
    if (tid != 0) return 0;
    for (unsigned t = 1; t < {n_tasks}; ++t) while (!done[t]) {{}}
    __asm__ volatile ("" ::: "memory");
"""
    return f"""/* Generated semantic-IR/C bridge: op={op}, core={core}, P={p}, N={n_tasks}.
 * This file is a generated artifact, not a general MLIR target backend.
 */
#include <stddef.h>
#include <stdint.h>
#include "data.h"
{header}
float output[{outputs}] = {{[0 ... {outputs - 1}] = -12345.0f}};
volatile uint32_t measurement_start[32], measurement_end[32];
static volatile uint32_t done[32];
/* Volatile nonzero constants stay in Harvard DMEM rather than IMEM .rodata. */
static volatile float check_atol = {atol.hex()}f;
static volatile float check_rtol = {rtol.hex()}f;
static volatile float stencil_weight = 0x1.99999ap-3f;

__attribute__((noinline)) static void kernel(unsigned tid) {{
{body}}}

int main(void) {{
    unsigned tid;
    __asm__ volatile ("csrr %0, mhartid" : "=r"(tid));
    measurement_start[tid] = 1;
    __asm__ volatile ("" ::: "memory");
    kernel(tid);
    __asm__ volatile ("" ::: "memory");
    measurement_end[tid] = 1;
{finish}    for (unsigned i = 0; i < {outputs}; ++i) {{
        union {{float f; uint32_t u;}} actual, reference;
        actual.f = output[i];
        reference.u = expected[i];
        if ((actual.u & 0x7f800000U) == 0x7f800000U ||
            (reference.u & 0x7f800000U) == 0x7f800000U)
            return (int)(0x40000000U | (i + 1));
        float delta = actual.f - reference.f;
        if (delta < 0.0f) delta = -delta;
        float magnitude = reference.f;
        if (magnitude < 0.0f) magnitude = -magnitude;
        if (delta > check_atol + check_rtol * magnitude)
            return (int)(0x40000000U | (i + 1));
    }}
    return 1;
}}
"""
