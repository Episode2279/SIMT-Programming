"""The hardware operators (rtl/ops) against their reference models (simtlab/ops.py)."""
import os
import unittest

import numpy as np

import simtlab.cl as cl
from simtlab import ops

os.environ.setdefault("SIMT_QUIET", "1")

SOURCE = """
__kernel void run_ops(__global const float *a, __global const float *lo, __global const float *hi,
                      __global float *out) {
    uint i = get_global_id(0);
    out[4 * i + 0] = simt_clamp(a[i], lo[i], hi[i]);
    out[4 * i + 1] = simt_leaky_relu(a[i]);
    out[4 * i + 2] = simt_sigmoid(a[i]);
    out[4 * i + 3] = simt_user_op(3, a[i], lo[i], hi[i]);
}
/* Operators in a chain, and next to ordinary FP instructions of the same warp. */
__kernel void chain(__global const float *a, __global float *out) {
    uint i = get_global_id(0);
    float x = a[i];
    float s = simt_sigmoid(x);
    float t = simt_sigmoid(s * 4.0f - 2.0f);
    out[i] = simt_clamp(t + simt_leaky_relu(x) * 0.5f, 0.25f, 0.75f) + sqrt(fabs(x));
}
"""


def same_bits(a, b):
    return np.array_equal(np.asarray(a, np.float32).view(np.uint32), np.asarray(b, np.float32).view(np.uint32))


class OperatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = cl.create_some_context()
        cls.queue = cl.CommandQueue(cls.ctx)
        cls.prg = cl.Program(cls.ctx, SOURCE).build()

    def run_ops(self, a, lo, hi):
        n = len(a)
        out = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, size=16 * n)
        self.prg.run_ops(self.queue, (n,), None, *[cl.to_device(self.queue, v.astype(np.float32)) for v in (a, lo, hi)], out)
        return cl.from_device(self.queue, out, np.float32, (n, 4))

    def test_against_models(self):
        rng = np.random.default_rng(7)
        corner = np.array([0.0, -0.0, 1.0, -1.0, 0.999999, 1.000001, 2.375, -2.375, 2.3749998, 5.0, -5.0, 4.9999995,
                           7.9999995, 8.0, -8.0, 1e-3, -1e-3, 2.44140625e-4, 1e-30, -1e-30, 1e-38, -1e-38, 1e-45, -1e-45,
                           3.0e38, -3.0e38, np.inf, -np.inf, 0.5, -0.5, 100.0, -100.0], np.float32)
        a = np.concatenate([corner, rng.uniform(-9, 9, 2000).astype(np.float32),
                            (rng.standard_normal(500) * 10.0 ** rng.integers(-20, 20, 500)).astype(np.float32)])
        b, c = rng.uniform(-4, 4, len(a)).astype(np.float32), rng.uniform(-4, 4, len(a)).astype(np.float32)
        lo, hi = np.minimum(b, c), np.maximum(b, c)
        got = self.run_ops(a, lo, hi)
        self.assertTrue(same_bits(got[:, 0], ops.clamp(a, lo, hi)), "clamp")
        self.assertTrue(same_bits(got[:, 1], ops.leaky_relu(a)), "leaky relu")
        self.assertTrue(same_bits(got[:, 2], ops.sigmoid_plan(a)), "sigmoid")
        # Slot 3 is the user's (lab5): as delivered it answers NaN; a configuration that replaces
        # rtl/ops/OpUser3.sv is checked by its own script (labs/lab5_hardware_op/check.py).
        if "rtl/ops/OpUser3.sv" not in self.ctx.devices[0].hardware["rtl_overrides"]:
            self.assertTrue(np.isnan(got[:, 3]).all(), "slot 3 is not implemented: it must answer NaN")

    def test_models_mean_what_they_say(self):
        x = np.linspace(-10, 10, 4001).astype(np.float32)
        self.assertLess(np.abs(ops.sigmoid_plan(x) - ops.sigmoid(x)).max(), 0.0195)
        normal = x[np.abs(x) > 1e-30]
        np.testing.assert_array_equal(ops.leaky_relu(normal), np.where(normal < 0, normal * np.float32(0.125), normal))
        self.assertTrue(np.isnan(ops.sigmoid_plan(np.float32(np.nan))))

    def test_nan_input(self):
        got = self.run_ops(np.array([np.nan] * 4, np.float32), np.zeros(4, np.float32), np.ones(4, np.float32))
        self.assertTrue(np.isnan(got[:, 2]).all())

    def test_chain_and_schedules(self):
        a = np.random.default_rng(3).uniform(-6, 6, 333).astype(np.float32)
        s = ops.sigmoid_plan(a)
        t = ops.sigmoid_plan(s * np.float32(4) - np.float32(2))
        expect = ops.clamp(t + ops.leaky_relu(a) * np.float32(0.5), 0.25, 0.75) + np.sqrt(np.abs(a))
        for threads in (1, 4, self.ctx.devices[0].threads):
            self.queue.set_options(threads=threads)
            out = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, size=4 * len(a))
            self.prg.chain(self.queue, (len(a),), None, cl.to_device(self.queue, a), out)
            np.testing.assert_allclose(cl.from_device(self.queue, out, np.float32, len(a)), expect, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
