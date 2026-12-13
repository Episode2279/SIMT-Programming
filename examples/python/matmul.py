"""Matrix multiply from Python: 2-D work ranges, launch options and the statistics of a run.

    toolchain/simtpy examples/python/matmul.py [n]
"""
import sys
from pathlib import Path

import numpy as np
import simtlab.cl as cl

n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
rng = np.random.default_rng(0)
a = rng.uniform(-1, 1, (n, n)).astype(np.float32)
b = rng.uniform(-1, 1, (n, n)).astype(np.float32)

ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)
prg = cl.Program(ctx, (Path(__file__).parent.parent / "opencl" / "matmul.cl").read_text()).build()

a_buf, b_buf = cl.to_device(queue, a), cl.to_device(queue, b)
c_buf = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=a.nbytes)


def run(kernel, **options):
    queue.set_options(threads=ctx.devices[0].threads, schedule="stride")
    queue.set_options(**options)
    getattr(prg, kernel)(queue, (n, n), None, a_buf, b_buf, c_buf, np.int32(n))
    c = cl.from_device(queue, c_buf, np.float32, (n, n))
    assert np.allclose(c, a @ b, rtol=1e-4, atol=1e-4), kernel
    stats = queue.last_run
    label = kernel + "".join(f" {key}={value}" for key, value in options.items())
    print(f"{label:<34}{stats['roi_cycles']:>9} cycles {stats['roi_cycles'] / n**3:>6.2f} cycles/FMA "
          f"{stats['thread_instructions'] / stats['instructions']:>5.2f} threads/instr "
          f"{stats['read_transactions']:>7} memory reads")


print(f"C = A @ B, {n}x{n}, on {ctx.devices[0].name}")
for kernel in ("matmul", "matmul_rowwise", "matmul_pointers", "matmul_unrolled"):
    run(kernel)
run("matmul", schedule="block")
threads = ctx.devices[0].threads
while threads > 1:
    threads //= 2
    run("matmul", threads=threads)
