"""From a PyTorch model to clock cycles.

A small classifier is trained with PyTorch on the host (ordinary CPU, a few seconds), then
imported, compiled to OpenCL kernels and run on the SIMT RTL.  The script prints what each
compiler pass and the hardware sigmoid buy -- in cycles of the simulated chip.

    toolchain/simtpy examples/python/mlp_torch.py        (needs: make py-env-torch)
"""
import numpy as np
import torch

import simtlab.cl as cl
from simtlab import nn, torch_frontend

torch.manual_seed(0)
rng = np.random.default_rng(0)


def spirals(points_per_class, classes=3):
    """The classic toy problem: `classes` interleaved spiral arms in the plane."""
    xs, ys = [], []
    for c in range(classes):
        radius = np.linspace(0.05, 1.0, points_per_class)
        angle = np.linspace(c * 2 * np.pi / classes, c * 2 * np.pi / classes + 3.5, points_per_class)
        angle = angle + rng.normal(0, 0.15, points_per_class)
        xs.append(np.stack([radius * np.sin(angle), radius * np.cos(angle)], axis=1))
        ys.append(np.full(points_per_class, c))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


# ---- 1. train on the host ---------------------------------------------------------------------
train_x, train_y = spirals(200)
net = torch.nn.Sequential(
    torch.nn.Linear(2, 32), torch.nn.Sigmoid(),
    torch.nn.Linear(32, 32), torch.nn.Sigmoid(),
    torch.nn.Linear(32, 3), torch.nn.Softmax(dim=1),
)
optimizer = torch.optim.Adam(net.parameters(), lr=0.02)
inputs, labels = torch.from_numpy(train_x), torch.from_numpy(train_y)
for step in range(600):
    optimizer.zero_grad()
    loss = torch.nn.functional.nll_loss(torch.log(net(inputs) + 1e-9), labels)
    loss.backward()
    optimizer.step()
print(f"trained with PyTorch: loss {loss.item():.3f}")

# ---- 2. import: PyTorch module -> graph ---------------------------------------------------------
test_x, test_y = spirals(32)                         # 96 fresh points
order = rng.permutation(len(test_x))
test_x, test_y = test_x[order], test_y[order]
graph = torch_frontend.from_torch(net, torch.from_numpy(test_x))
print(graph)
with torch.no_grad():
    torch_out = net(torch.from_numpy(test_x)).numpy()

# ---- 3. compile and run on the RTL --------------------------------------------------------------
ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)
print("device:", ctx.devices[0].name)


def accuracy(probabilities):
    return (probabilities.argmax(axis=1) == test_y).mean()


print(f"\n{'configuration':<44}{'cycles':>10}{'accuracy':>10}{'max |p - torch|':>18}")
configurations = [
    ("no passes", dict(fuse=False, transpose_weights=False, reuse_buffers=False)),
    ("+ weight layout", dict(fuse=False, transpose_weights=True, reuse_buffers=False)),
    ("+ fusion", dict(fuse=True, transpose_weights=True, reuse_buffers=False)),
    ("+ buffer reuse (default)", dict()),
    ("+ hardware sigmoid (approximate)", dict(hw_activations=True)),
]
for label, options in configurations:
    model = nn.compile(graph, queue, **options)
    out = model(test_x)
    print(f"{label:<44}{model.cycles:>10}{accuracy(out):>10.3f}{np.abs(out - torch_out).max():>18.2e}"
          f"   ({model.memory['activation_bytes']} B activations)")

print(f"\nPyTorch on the host: accuracy {accuracy(torch_out):.3f}")
print("\nper layer, last configuration:")
print(model.report())
