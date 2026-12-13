"""The neural-network compiler: every pass configuration must compute the same function."""
import itertools
import os
import unittest

import numpy as np

import simtlab.cl as cl
from simtlab import nn

os.environ.setdefault("SIMT_QUIET", "1")


def mlp(rng, batch=6):
    g = nn.Graph((batch, 10))
    g.linear(rng.standard_normal((24, 10)) * 0.5, rng.standard_normal(24) * 0.1).relu()
    skip = g.current
    g.linear(rng.standard_normal((24, 24)) * 0.3, rng.standard_normal(24) * 0.1).sigmoid()
    g.add(skip).leaky_relu()
    g.linear(rng.standard_normal((5, 24)) * 0.3).softmax()
    return g


class CompilerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = cl.create_some_context()
        cls.queue = cl.CommandQueue(cls.ctx)

    def test_mlp_all_pass_configurations(self):
        rng = np.random.default_rng(5)
        g = mlp(rng)
        x = rng.standard_normal(g.input_shape).astype(np.float32)
        cycles = {}
        for fuse, transpose, reuse, hw in itertools.product((False, True), repeat=4):
            model = nn.compile(g, self.queue, fuse=fuse, transpose_weights=transpose, reuse_buffers=reuse, hw_activations=hw)
            np.testing.assert_allclose(model(x), g.reference(x, hw_activations=hw), rtol=2e-5, atol=2e-6,
                                       err_msg=str((fuse, transpose, reuse, hw)))
            cycles[fuse, transpose, reuse, hw] = model.cycles
        self.assertLess(cycles[True, True, True, False], cycles[False, True, True, False], "fusion should save cycles")
        self.assertLess(cycles[True, True, True, True], cycles[True, True, True, False], "hardware sigmoid should save cycles")

    def test_memory_plan_reuses_buffers(self):
        rng = np.random.default_rng(6)
        g = nn.Graph((4, 16))
        for _ in range(6):
            g.linear(rng.standard_normal((16, 16)) * 0.3)
            g.tanh()
        x = rng.standard_normal(g.input_shape).astype(np.float32)
        separate = nn.compile(g, self.queue, fuse=False, reuse_buffers=False)
        shared = nn.compile(g, self.queue, fuse=False, reuse_buffers=True)
        np.testing.assert_allclose(shared(x), separate(x), rtol=1e-6)
        np.testing.assert_allclose(shared(x), g.reference(x), rtol=2e-5, atol=2e-6)
        self.assertEqual(separate.memory["activation_buffers"], 13)
        self.assertLessEqual(shared.memory["activation_buffers"], 4)

    def test_cnn(self):
        rng = np.random.default_rng(8)
        g = nn.Graph((2, 1, 8, 8))
        g.conv2d(rng.standard_normal((3, 1, 3, 3)) * 0.4, rng.standard_normal(3) * 0.1, padding=1).relu().maxpool2d(2)
        g.conv2d(rng.standard_normal((4, 3, 3, 3)) * 0.3, rng.standard_normal(4) * 0.1, stride=1, padding=0).relu6()
        g.flatten().linear(rng.standard_normal((3, 16)) * 0.3, rng.standard_normal(3) * 0.1).softmax()
        x = rng.standard_normal(g.input_shape).astype(np.float32)
        model = nn.compile(g, self.queue)
        np.testing.assert_allclose(model(x), g.reference(x), rtol=2e-5, atol=2e-6)
        self.assertIn("conv2d", model.report())


class TorchTest(unittest.TestCase):
    def test_import_and_run(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed (make py-env-torch)")
        from simtlab import torch_frontend

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(1, 4, 3, padding=1)
                self.pool = torch.nn.MaxPool2d(2)
                self.fc1 = torch.nn.Linear(4 * 4 * 4, 12)
                self.fc2 = torch.nn.Linear(12, 12)
                self.out = torch.nn.Linear(12, 3)

            def forward(self, x):
                x = self.pool(torch.relu(self.conv(x)))
                h = torch.sigmoid(self.fc1(torch.flatten(x, 1)))
                h = h + torch.nn.functional.relu(self.fc2(h))
                return torch.softmax(self.out(h), dim=1)

        torch.manual_seed(0)
        net = Net()
        x = torch.randn(3, 1, 8, 8)
        graph = torch_frontend.from_torch(net, x)
        queue = cl.CommandQueue(cl.create_some_context())
        model = nn.compile(graph, queue)
        with torch.no_grad():
            expected = net(x).numpy()
        np.testing.assert_allclose(model(x.numpy()), expected, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
