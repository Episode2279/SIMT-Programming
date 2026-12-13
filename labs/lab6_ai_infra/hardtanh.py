"""lab6: a new activation through the whole stack.  Fill in the two TODOs.

    toolchain/simtpy labs/lab6_ai_infra/hardtanh.py

Hardtanh(x) = clamp(x, -1, 1) appears in the stack at four levels:
    PyTorch layer      torch.nn.Hardtanh                 (the importer must recognise it)
    graph node         activation "hardtanh"             (nn.register_activation)
    OpenCL kernel      fmin(fmax(v, -1.0f), 1.0f)        (generated: element-wise and fused into linear)
    hardware operator  simt_clamp(v, -1.0f, 1.0f)        (rtl/ops/OpClamp.sv, one instruction)
"""
import numpy as np
import torch

import simtlab.cl as cl
from simtlab import nn, ops, torch_frontend

# TODO 1: register the activation "hardtanh" with nn.register_activation(...): its OpenCL C
#         expression of `v`, its numpy model, and the variant on the hardware operator
#         simt_clamp (rtl/ops/OpClamp.sv; numpy model: ops.clamp).

# TODO 2: tell the importer that torch.nn.Hardtanh means this activation
#         (torch_frontend.MODULE_ACTIVATIONS).

# 3. A model that uses it.
torch.manual_seed(1)
net = torch.nn.Sequential(
    torch.nn.Linear(8, 32), torch.nn.Hardtanh(),
    torch.nn.Linear(32, 32), torch.nn.Hardtanh(),
    torch.nn.Linear(32, 4),
)
x = torch.randn(32, 8) * 2
graph = torch_frontend.from_torch(net, x)
print(graph)
with torch.no_grad():
    expected = net(x).numpy()

queue = cl.CommandQueue(cl.create_some_context())
for label, options in (("software, separate kernels", dict(fuse=False)), ("software, fused", dict()),
                       ("hardware operator, fused", dict(hw_activations=True))):
    model = nn.compile(graph, queue, **options)
    out = model(x.numpy())
    assert np.allclose(out, expected, rtol=1e-4, atol=1e-5), label
    print(f"{label:<30}{model.cycles:>9} cycles   max |difference to PyTorch| {np.abs(out - expected).max():.1e}")
print(model.report())
