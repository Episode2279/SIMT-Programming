"""Regression tests of the OpenCL runtime on the RTL device.

    make test          (or: toolchain/simtpy -m unittest discover -s tests -v)
"""
import os
import unittest
from pathlib import Path

import numpy as np

import simtlab.cl as cl

HERE = Path(__file__).resolve().parent
os.environ.setdefault("SIMT_QUIET", "1")


class RuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = cl.create_some_context()
        cls.queue = cl.CommandQueue(cls.ctx)
        cls.prg = cl.Program(cls.ctx, (HERE / "kernels.cl").read_text()).build()
        cls.threads = cls.ctx.devices[0].threads

    def setUp(self):
        self.queue.set_options(threads=self.threads, schedule="stride")

    def read(self, buffer, dtype, shape):
        return cl.from_device(self.queue, buffer, dtype, shape)

    def test_ids_1d_every_item_once(self):
        for n in (1, 5, self.threads, 3 * self.threads + 7, 1000):
            for schedule in ("stride", "block"):
                self.queue.set_options(schedule=schedule)
                out = cl.to_device(self.queue, np.full(n + 4, -1, np.int32))
                self.prg.ids1d(self.queue, (n,), None, out)
                got = self.read(out, np.int32, n + 4)
                self.assertTrue((got[:n] & 0xffff == np.arange(n)).all(), (n, schedule))
                self.assertTrue((got[n:] == -1).all(), "wrote past the range")
                if schedule == "stride":
                    self.assertTrue(((got[:n] >> 16) & 0xff == np.arange(n) % self.threads).all())
                    self.assertTrue((got[:n] >> 24 == np.arange(n) // self.threads).all())

    def test_ids_2d_3d(self):
        for schedule in ("stride", "block"):
            self.queue.set_options(schedule=schedule)
            for w, h in ((7, 5), (16, 16), (3, 40), (33, 2), (1, 1)):
                out = cl.to_device(self.queue, np.full(w * h, -1, np.int32))
                self.prg.ids2d(self.queue, (w, h), None, out)
                y, x = np.divmod(np.arange(w * h), w)
                self.assertTrue((self.read(out, np.int32, w * h) == (y << 16) | x).all(), (w, h, schedule))
            w, h, d = 5, 3, 4
            out = cl.to_device(self.queue, np.full(w * h * d, -1, np.int32))
            self.prg.ids3d(self.queue, (w, h, d), None, out)
            index = np.arange(w * h * d)
            expect = ((index // (w * h)) << 20) | ((index // w % h) << 10) | (index % w)
            self.assertTrue((self.read(out, np.int32, w * h * d) == expect).all(), schedule)

    def test_scalar_arguments(self):
        v = np.arange(100, dtype=np.float32)
        buf = cl.to_device(self.queue, v)
        self.prg.scale(self.queue, (100,), None, buf, np.float32(1.5), np.int32(-3), np.uint32(60))
        expect = v.copy()
        expect[:60] = v[:60] * 1.5 - 3
        np.testing.assert_allclose(self.read(buf, np.float32, 100), expect, rtol=1e-6)
        with self.assertRaises(cl.Error):      # an 8-byte value for a 32-bit argument
            self.prg.scale(self.queue, (100,), None, buf, np.float64(1.5), np.int32(0), np.uint32(1))
        with self.assertRaises(TypeError):
            self.prg.scale(self.queue, (100,), None, buf)

    def test_fewer_threads(self):
        n = 256
        cycles = {}
        for threads in (1, 4, self.threads):
            self.queue.set_options(threads=threads)
            out = cl.to_device(self.queue, np.zeros(n, np.int32))
            self.prg.ids1d(self.queue, (n,), None, out)
            self.assertTrue((self.read(out, np.int32, n) & 0xffff == np.arange(n)).all())
            cycles[threads] = self.queue.last_run["roi_cycles"]
        self.assertGreater(cycles[1], cycles[4])
        self.assertGreater(cycles[4], cycles[self.threads])

    def test_work_group_sums(self):
        groups = 5
        n = groups * self.threads
        x = np.random.default_rng(1).standard_normal(n).astype(np.float32)
        x_buf = cl.to_device(self.queue, x)
        expect = x.reshape(groups, self.threads).sum(axis=1)
        for kernel, args in ((self.prg.sum_local, (cl.LocalMemory(4 * self.threads),)), (self.prg.sum_hw, ())):
            out = cl.to_device(self.queue, np.zeros(groups, np.float32))
            kernel(self.queue, (n,), (self.threads,), x_buf, out, *args)
            np.testing.assert_allclose(self.read(out, np.float32, groups), expect, rtol=1e-5, atol=1e-5)
        out = cl.to_device(self.queue, np.zeros(groups, np.float32))
        self.prg.max_hw(self.queue, (n,), None, x_buf, out)
        np.testing.assert_array_equal(self.read(out, np.float32, groups), x.reshape(groups, self.threads).max(axis=1))

    def test_math(self):
        x = np.array([-2.5, -1.0, -0.25, 0.0, 0.3, 1.0, 2.75, 7.5], np.float32)
        out = cl.to_device(self.queue, np.zeros(8 * len(x), np.float32))
        self.prg.math(self.queue, (len(x),), None, cl.to_device(self.queue, x), out)
        got = self.read(out, np.float32, (len(x), 8))
        i = np.arange(len(x))
        expect = np.stack([np.exp(x), np.sqrt(np.abs(x)), np.maximum(x, 0), np.minimum(x, 0.5), np.floor(x),
                           np.ceil(x), np.tanh(x), np.clip(x, -1, 1) + np.maximum(i, 3) + np.minimum(i, 5)], axis=1)
        np.testing.assert_allclose(got, expect, rtol=2e-6, atol=2e-6)

    def test_software_division(self):
        v = np.arange(-50, 50, dtype=np.int32) * 37
        buf = cl.to_device(self.queue, v)
        self.prg.divide(self.queue, (len(v),), None, buf, np.int32(7))
        expect = (np.trunc(v / 7) + np.fmod(v, 7)).astype(np.int32)      # C division truncates
        np.testing.assert_array_equal(self.read(buf, np.int32, len(v)), expect)
        self.assertIn("software division", self.prg.build_log)

    def test_gemm_2d(self):
        n = 12
        rng = np.random.default_rng(2)
        a, b = rng.standard_normal((n, n)).astype(np.float32), rng.standard_normal((n, n)).astype(np.float32)
        c = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, size=4 * n * n)
        event = self.prg.gemm(self.queue, (n, n), None, cl.to_device(self.queue, a), cl.to_device(self.queue, b), c,
                              np.int32(n))
        np.testing.assert_allclose(self.read(c, np.float32, (n, n)), a @ b, rtol=1e-4, atol=1e-4)
        self.assertEqual(event.profile.end - event.profile.start, 2 * self.queue.last_run["cycles"])

    def test_buffers(self):
        a = np.arange(1000, dtype=np.int32)
        buffers = [cl.to_device(self.queue, a + i) for i in range(20)]
        for i, buffer in enumerate(buffers):
            self.assertEqual(buffer.address % 64, 0)
            np.testing.assert_array_equal(self.read(buffer, np.int32, 1000), a + i)
        addresses = {b.address for b in buffers}
        self.assertEqual(len(addresses), 20)
        for buffer in buffers:
            buffer.release()
        again = cl.to_device(self.queue, a)                 # freed memory is reused
        self.assertIn(again.address, addresses)
        with self.assertRaises(cl.Error):                   # larger than the device heap
            cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, size=64 << 20)

    def test_two_programs_share_buffers(self):
        other = cl.Program(self.ctx, "__kernel void twice(__global int *v) { v[get_global_id(0)] *= 2; }").build()
        buf = cl.to_device(self.queue, np.arange(64, dtype=np.int32))
        other.twice(self.queue, (64,), None, buf)
        self.prg.divide(self.queue, (64,), None, buf, np.int32(2))
        other.twice(self.queue, (64,), None, buf)
        np.testing.assert_array_equal(self.read(buf, np.int32, 64), np.arange(64) * 2)


class BuildErrorTest(unittest.TestCase):
    def setUp(self):
        self.ctx = cl.create_some_context()

    def build_fails(self, source, expect):
        with self.assertRaises(cl.Error) as caught:
            cl.Program(self.ctx, source).build()
        self.assertIn(expect, str(caught.exception))

    def test_syntax_error_is_reported_with_the_compiler_message(self):
        self.build_fails("__kernel void k(__global float *v) { v[0] = ; }", "error:")

    def test_double_argument(self):
        self.build_fails("__kernel void k(double x) { }", "single")

    def test_instruction_the_core_does_not_have(self):
        # An M-extension divide smuggled in through inline assembly: the ISA audit must refuse it.
        self.build_fails('__kernel void k(__global int *v) { int r; '
                         '__asm__(".insn r 0x33, 4, 1, %0, %1, %1" : "=r"(r) : "r"(v[0])); v[0] = r; }', "no divider")

    def test_kernel_that_never_ends(self):
        queue = cl.CommandQueue(self.ctx)
        queue.set_options(max_cycles=20000)
        prg = cl.Program(self.ctx, "__kernel void spin(__global int *v) { while (v[0] == 0) { } }").build()
        buf = cl.to_device(queue, np.zeros(4, np.int32))
        with self.assertRaises(cl.Error) as caught:
            prg.spin(queue, (4,), None, buf)
        self.assertIn("cycle limit", str(caught.exception))
        # The device is usable afterwards.
        prg2 = cl.Program(self.ctx, "__kernel void one(__global int *v) { v[get_global_id(0)] = 1; }").build()
        prg2.one(queue, (4,), None, buf)
        self.assertTrue((cl.from_device(queue, buf, np.int32, 4) == 1).all())

    def test_misaligned_access_halts_the_threads(self):
        queue = cl.CommandQueue(self.ctx)
        prg = cl.Program(self.ctx, "__kernel void bad(__global char *v) { *(volatile int *)(v + 1) = 7; }").build()
        buf = cl.to_device(queue, np.zeros(16, np.int32))
        with self.assertRaises(cl.Error) as caught:
            prg.bad(queue, (4,), None, buf)
        self.assertIn("halted", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
