"""lab4: measure matrix-multiply kernels.

    toolchain/simtpy labs/lab4_performance/bench.py [n] [file.cl ...]

Runs every kernel of examples/opencl/matmul.cl and of the files given (default:
labs/lab4_performance/my_kernels.cl) that has the signature (a, b, c, n), checks the result
against numpy and prints one line of statistics per kernel.
Try other machines:  SIMT_CONFIG=p4n16_slowmem ... , SIMT_CONFIG=p8n32 ...
"""
import sys
from pathlib import Path

import numpy as np
import simtlab.cl as cl

ROOT = Path(__file__).resolve().parents[2]
arguments = sys.argv[1:]
n = int(arguments.pop(0)) if arguments and arguments[0].isdigit() else 32
files = [Path(f) for f in arguments] or [Path(__file__).parent / "my_kernels.cl"]
files.insert(0, ROOT / "examples/opencl/matmul.cl")

rng = np.random.default_rng(0)
a = rng.uniform(-1, 1, (n, n)).astype(np.float32)
b = rng.uniform(-1, 1, (n, n)).astype(np.float32)
ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)
device = ctx.devices[0]
a_buf, b_buf = cl.to_device(queue, a), cl.to_device(queue, b)
c_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=a.nbytes)

print(f"C = A @ B, n = {n}: {n**3} multiply-adds on {device.name}")
print(f"{'kernel':<26}{'cycles':>9}{'cycles/FMA':>12}{'instr/FMA':>11}{'threads/instr':>15}{'mem reads':>11}{'mem writes':>12}")
for path in files:
    prg = cl.Program(ctx, path.read_text()).build()
    for name in prg.kernel_names:
        kernel = getattr(prg, name)
        if kernel.num_args != 4:
            continue
        cl.enqueue_copy(queue, c_buf, np.zeros((n, n), np.float32))
        kernel(queue, (n, n), None, a_buf, b_buf, c_buf, np.int32(n))
        c = cl.from_device(queue, c_buf, np.float32, (n, n))
        s = queue.last_run
        ok = "" if np.allclose(c, a @ b, rtol=1e-4, atol=1e-4) else "   WRONG RESULT"
        print(f"{name:<26}{s['roi_cycles']:>9}{s['roi_cycles'] / n**3:>12.2f}{s['thread_instructions'] / n**3:>11.2f}"
              f"{s['thread_instructions'] / s['instructions']:>15.2f}{s['read_transactions']:>11}"
              f"{s['write_transactions']:>12}{ok}")
