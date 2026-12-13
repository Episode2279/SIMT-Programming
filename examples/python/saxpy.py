"""saxpy from Python: the PyOpenCL way.

    toolchain/simtpy examples/python/saxpy.py
"""
import numpy as np
import simtlab.cl as cl

N = 1024
rng = np.random.default_rng(0)
x = rng.standard_normal(N).astype(np.float32)
y = rng.standard_normal(N).astype(np.float32)
a = np.float32(2.5)

ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)
print("device:", ctx.devices[0].name)

mf = cl.mem_flags
x_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=x)
y_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=y)

prg = cl.Program(ctx, """
__kernel void saxpy(__global const float *x, __global float *y, float a) {
    size_t i = get_global_id(0);
    y[i] = a * x[i] + y[i];
}
""").build()

prg.saxpy(queue, (N,), None, x_buf, y_buf, a)

result = np.empty_like(y)
cl.enqueue_copy(queue, result, y_buf)

# The device fuses a*x+y into one fmadd.s (one rounding); numpy rounds twice.
expected = a * x + y
print("max |error| vs numpy:", np.abs(result - expected).max())
assert np.allclose(result, expected, rtol=1e-6, atol=1e-6)

run = queue.last_run
print(f"{run['roi_cycles']} cycles for {N} elements = {run['roi_cycles'] / N:.2f} cycles/element; "
      f"{run['instructions']} warp instructions, "
      f"{run['thread_instructions'] / run['instructions']:.2f} threads per instruction")
