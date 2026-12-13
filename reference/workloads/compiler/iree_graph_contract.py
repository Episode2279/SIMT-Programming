"""Fail-closed contracts for the two fixed upstream IREE smoke graphs."""
from __future__ import annotations


def validate_graph(case, exported, data):
    import numpy as np
    if case == "gemm32":
        shapes = {"input0": (32, 32), "input1": (32, 32), "expected": (32, 32)}
        parameter_shapes = {}
        operations = ["aten.matmul.default"]
    elif case == "tiny_mlp":
        shapes = {"input0": (4, 8), "expected": (4, 4)}
        parameter_shapes = {"0.weight": (16, 8), "0.bias": (16,),
                            "2.weight": (4, 16), "2.bias": (4,)}
        operations = ["aten.linear.default", "aten.relu.default", "aten.linear.default"]
    else:
        raise ValueError("Unsupported graph contract")
    inputs = {k for k in data.keys() if k.startswith("input")}
    if inputs != {k for k in shapes if k.startswith("input")}:
        raise ValueError("Input signature differs from fixed graph contract")
    for name, shape in shapes.items():
        value = data[name]
        if (value.shape != shape or value.dtype != np.float32 or
                not value.flags.c_contiguous or not np.isfinite(value).all()):
            raise ValueError(f"Invalid shape/dtype/layout/value for {name}")
    if set(exported.state_dict) != set(parameter_shapes):
        raise ValueError("Parameter signature differs from fixed graph contract")
    for name, shape in parameter_shapes.items():
        value = exported.state_dict[name].detach().cpu().numpy()
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid model parameter {name}")
    actual_operations = [str(n.target) for n in exported.graph.nodes if n.op == "call_function"]
    if actual_operations != operations or any(n.op not in ("placeholder", "call_function", "output")
                                               for n in exported.graph.nodes):
        raise ValueError("Graph operators differ from fixed adapter contract")
    return {"case": case, "input_shapes": {k: list(s) for k, s in shapes.items() if k.startswith("input")},
            "output_shape": list(shapes["expected"]), "dtype": "float32", "operators": operations}
