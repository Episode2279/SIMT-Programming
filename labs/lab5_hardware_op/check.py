"""lab5: check and measure your operator in slot 3 (fused multiply-add-ReLU).

    SIMT_CONFIG=lab5 make device
    SIMT_CONFIG=lab5 toolchain/simtpy labs/lab5_hardware_op/check.py

    (the reference solution: SIMT_CONFIG=lab5_solution for both commands)
"""
import sys

import numpy as np
import simtlab.cl as cl

SOURCE = """
/* The C binding of the new operator: one line (compare runtime/device/include/simt_ops.h). */
static inline float fma_relu(float a, float b, float c) { return simt_user_op(3, a, b, c); }

__kernel void probe(__global const float *a, __global const float *b, __global const float *c, __global float *y) {
    uint i = get_global_id(0);
    y[i] = fma_relu(a[i], b[i], c[i]);
}

/* y = relu(scale * x + shift): what a normalisation layer followed by ReLU does per element. */
__kernel void scale_shift_relu_sw(__global const float *x, __global float *y, float scale, float shift) {
    uint i = get_global_id(0);
    y[i] = fmax(x[i] * scale + shift, 0.0f);          /* fmadd.s, fmax.s */
}
__kernel void scale_shift_relu_hw(__global const float *x, __global float *y, float scale, float shift) {
    uint i = get_global_id(0);
    y[i] = fma_relu(x[i], scale, shift);              /* your operator */
}
"""

ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)
prg = cl.Program(ctx, SOURCE).build()
rng = np.random.default_rng(0)

# ---- 1. function: against the definition -------------------------------------------------------
corner = [(0, 0, 0), (1, 1, -1), (2, -3, 5), (2, -3, 7), (-0.0, 5, 0), (1e20, 1e20, 0), (1e-30, 1e-30, 0),
          (3, 0.1, -0.3), (-1, 1, 0.5), (1.5, 1.5, -2.25)]
n = 1000
a, b, c = (rng.standard_normal(n).astype(np.float32) for _ in range(3))
for index, values in enumerate(corner):
    a[index], b[index], c[index] = values
y_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=4 * n)
prg.probe(queue, (n,), None, cl.to_device(queue, a), cl.to_device(queue, b), cl.to_device(queue, c), y_buf)
got = cl.from_device(queue, y_buf, np.float32, n)
with np.errstate(over="ignore"):
    exact = np.maximum(a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64), 0.0).astype(np.float32)
if np.isnan(got).all():
    sys.exit("slot 3 answers NaN: the operator is not implemented yet (or the device was built without it:\n"
             "SIMT_CONFIG=lab5 make device, then run this script with the same SIMT_CONFIG)")
wrong = ~np.isclose(got, exact, rtol=2e-7, atol=1e-45)
if wrong.any():
    i = int(np.flatnonzero(wrong)[0])
    sys.exit(f"{wrong.sum()} of {n} results are wrong, e.g. fma_relu({a[i]!r}, {b[i]!r}, {c[i]!r}) = {got[i]!r}, "
             f"expected {exact[i]!r}")
if (np.signbit(got) & (got == 0)).any():
    sys.exit("some results are -0.0: ReLU of a negative value should be +0.0")
print(f"function: {n} results correct (max(a*b + c, 0), one rounding)")

# ---- 2. cost: is one instruction faster than two? ------------------------------------------------
m = 4096
x = rng.standard_normal(m).astype(np.float32)
x_buf, out_buf = cl.to_device(queue, x), cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=4 * m)
cycles = {}
for name in ("scale_shift_relu_sw", "scale_shift_relu_hw"):
    getattr(prg, name)(queue, (m,), None, x_buf, out_buf, np.float32(1.5), np.float32(-0.25))
    result = cl.from_device(queue, out_buf, np.float32, m)
    assert np.allclose(result, np.maximum(x * np.float32(1.5) - np.float32(0.25), 0), rtol=1e-6, atol=1e-7), name
    run = queue.last_run
    cycles[name] = run["roi_cycles"]
    print(f"{name:<22}{run['roi_cycles']:>8} cycles, {run['roi_cycles'] / m:.2f} per element, "
          f"{run['instructions']} warp instructions")
ratio = cycles["scale_shift_relu_sw"] / cycles["scale_shift_relu_hw"]
print(f"hardware / software speed: {ratio:.2f}x -- explain this number (README, question 3)")
