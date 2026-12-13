"""lab3: the Mandelbrot set from Python.  Fill in the three TODOs.

    toolchain/simtpy labs/lab3_python/mandelbrot.py

A kernel whose loop count depends on the data: neighbouring pixels need different numbers of
iterations, so the threads of a warp do not stay together.  The statistics show it.
"""
import numpy as np
import simtlab.cl as cl

WIDTH, HEIGHT, MAX_ITER = 64, 32, 32
X0, Y0, DX, DY = np.float32(-2.2), np.float32(-1.2), np.float32(3.2 / WIDTH), np.float32(2.4 / HEIGHT)

SOURCE = """
__kernel void mandelbrot(__global int *out, float x0, float y0, float dx, float dy, int max_iter) {
    int px = get_global_id(0), py = get_global_id(1);
    /* TODO 1: iterate z = z*z + c from z = 0, with c = (x0 + px*dx, y0 + py*dy), until
     *         |z|^2 >= 4 or max_iter iterations; store the iteration count of this pixel.
     *         Write the arithmetic exactly as reference() below does, operation by operation. */
}
"""


def reference():
    """The same arithmetic in numpy float32, operation by operation."""
    px, py = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    cr, ci = X0 + px * DX, Y0 + py * DY
    zr, zi = np.zeros_like(cr), np.zeros_like(cr)
    count = np.zeros(cr.shape, np.int32)
    for _ in range(MAX_ITER):
        active = zr * zr + zi * zi < np.float32(4)
        nxt = zr * zr - zi * zi + cr
        zi = np.where(active, np.float32(2) * zr * zi + ci, zi)
        zr = np.where(active, nxt, zr)
        count += active
    return count


ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)
out_buf = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=4 * WIDTH * HEIGHT)
expected = reference()


def render(options, **launch):
    """Build with the given compiler options, run, return (image, statistics)."""
    prg = cl.Program(ctx, SOURCE).build(options=options)
    queue.set_options(threads=ctx.devices[0].threads, schedule="stride")
    queue.set_options(**launch)
    # TODO 2: launch the kernel over a 2-D range of WIDTH x HEIGHT work-items.
    # TODO 3: return the image as a numpy array of shape (HEIGHT, WIDTH) and the statistics
    #         of the launch (queue.last_run).
    return np.zeros((HEIGHT, WIDTH), np.int32), queue.last_run


# Without contraction the device does exactly what numpy does: every pixel must agree.
image, stats = render("-ffp-contract=off")
assert (image == expected).all(), "the kernel and the numpy reference disagree"
palette = " .:-=+*#%@"
for row in image:
    print("".join(palette[min(count * len(palette) // (MAX_ITER + 1), len(palette) - 1)] for count in row))


def line(label, stats):
    per_instruction = stats["thread_instructions"] / stats["instructions"]
    print(f"{label:<34}{stats['roi_cycles']:>9} cycles, {per_instruction:5.2f} of "
          f"{stats['threads_per_warp']} threads per instruction")


line("stride schedule", stats)
line("block schedule", render("-ffp-contract=off", schedule="block")[1])

# With contraction (the default) a*b+c is one fmadd.s with ONE rounding: slightly different
# numbers, and a chaotic iteration amplifies them.
fused, stats = render("")
line("stride, fused multiply-add", stats)
print(f"pixels whose iteration count changes with fused multiply-add: {(fused != expected).sum()} of {image.size}")
