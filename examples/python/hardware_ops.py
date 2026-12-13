"""Software activation functions against the hardware operators of rtl/ops.

    toolchain/simtpy examples/python/hardware_ops.py
"""
import numpy as np
import simtlab.cl as cl
from simtlab import ops

SOURCE = """
#define MAP(NAME, EXPRESSION)                                             \\
__kernel void NAME(__global const float *x, __global float *y) {          \\
    uint i = get_global_id(0);                                            \\
    float v = x[i];                                                       \\
    y[i] = (EXPRESSION);                                                  \\
}
MAP(copy,          v)                                 /* the cost of the loop itself */
MAP(sigmoid_sw,    1.0f / (1.0f + exp(-v)))           /* exp unit + add + divide */
MAP(sigmoid_hw,    simt_sigmoid(v))                   /* rtl/ops/OpSigmoid.sv (approximate!) */
MAP(leaky_sw,      fmax(v, 0.125f * v))
MAP(leaky_hw,      simt_leaky_relu(v))                /* rtl/ops/OpLeakyRelu.sv */
MAP(relu6_sw,      fmin(fmax(v, 0.0f), 6.0f))
MAP(relu6_hw,      simt_clamp(v, 0.0f, 6.0f))         /* rtl/ops/OpClamp.sv */
"""

N = 4096
x = np.random.default_rng(0).uniform(-8, 8, N).astype(np.float32)
ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)
prg = cl.Program(ctx, SOURCE).build()
x_buf = cl.to_device(queue, x)
y_buf = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=x.nbytes)

reference = {
    "copy": x, "sigmoid_sw": ops.sigmoid(x), "sigmoid_hw": ops.sigmoid_plan(x),
    "leaky_sw": np.maximum(x, np.float32(0.125) * x), "leaky_hw": ops.leaky_relu(x),
    "relu6_sw": np.clip(x, 0, 6), "relu6_hw": ops.clamp(x, 0.0, 6.0),
}
cycles = {}
print(f"{'kernel':<14}{'cycles':>9}{'per element':>13}{'max |error| vs math':>22}")
for name, expected in reference.items():
    getattr(prg, name)(queue, (N,), None, x_buf, y_buf)
    y = cl.from_device(queue, y_buf, np.float32, N)
    assert np.allclose(y, expected, rtol=1e-6, atol=1e-6), name
    exact = ops.sigmoid(x) if name.startswith("sigmoid") else expected
    cycles[name] = queue.last_run["roi_cycles"]
    print(f"{name:<14}{cycles[name]:>9}{cycles[name] / N:>13.2f}{np.abs(y - exact).max():>22.2e}")

loop = cycles["copy"]
for name in ("sigmoid", "leaky", "relu6"):
    software, hardware = cycles[name + "_sw"] - loop, cycles[name + "_hw"] - loop
    print(f"{name}: the operator itself costs {software / N:.2f} cycles/element in software, "
          f"{hardware / N:.2f} in hardware ({software / max(hardware, 1):.1f}x)")
