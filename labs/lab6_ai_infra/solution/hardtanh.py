"""lab6, reference solution: a new activation through the whole stack.

    toolchain/simtpy labs/lab6_ai_infra/solution/hardtanh.py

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

# 1. The operator: software expression, numpy model, hardware expression, its model.
nn.register_activation(
    "hardtanh",
    expression="fmin(fmax(v, -1.0f), 1.0f)",
    model=lambda v: np.clip(v, -1.0, 1.0),
    hw_expression="simt_clamp(v, -1.0f, 1.0f)",
    hw_model=lambda v: ops.clamp(v, -1.0, 1.0),
)
# 2. The importer: which PyTorch layer means this node.
torch_frontend.MODULE_ACTIVATIONS[torch.nn.Hardtanh] = "hardtanh"
torch_frontend.FUNCTION_ACTIVATIONS[torch.nn.functional.hardtanh] = "hardtanh"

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
