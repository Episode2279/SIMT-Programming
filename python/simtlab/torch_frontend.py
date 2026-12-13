"""PyTorch -> simtlab.nn.Graph.

    import torch
    from simtlab import nn, torch_frontend

    net = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))
    graph = torch_frontend.from_torch(net, example_input)       # example_input fixes the shapes
    model = nn.compile(graph, queue)
    y = model(example_input.numpy())                             # runs on the SIMT RTL

How it works: torch.fx traces the module symbolically into a list of calls (the same idea as
torch.export / ONNX export, in its simplest form); each call is mapped to one Graph node and
the weights are copied out as numpy arrays.  Unsupported layers raise an error naming the layer
-- extending the importer (and oplib/nn.cl) is part of lab6.
"""
from __future__ import annotations

import operator

import torch
import torch.fx
import torch.nn.functional as F

from . import nn

MODULE_ACTIVATIONS = {torch.nn.ReLU: "relu", torch.nn.ReLU6: "relu6", torch.nn.Sigmoid: "sigmoid",
                      torch.nn.Tanh: "tanh"}
FUNCTION_ACTIVATIONS = {torch.relu: "relu", F.relu: "relu", F.relu6: "relu6", torch.sigmoid: "sigmoid",
                        F.sigmoid: "sigmoid", torch.tanh: "tanh", F.tanh: "tanh"}
METHOD_ACTIVATIONS = {"relu": "relu", "sigmoid": "sigmoid", "tanh": "tanh"}
PASS_THROUGH = (torch.nn.Identity, torch.nn.Dropout)             # no effect at inference


def from_torch(module: torch.nn.Module, example_input: torch.Tensor) -> nn.Graph:
    module = module.eval()
    traced = torch.fx.symbolic_trace(module)
    graph = nn.Graph(tuple(example_input.shape))
    names: dict[str, str] = {}                    # fx node name -> Graph tensor name
    modules = dict(traced.named_modules())

    def tensor(argument):
        if not isinstance(argument, torch.fx.Node):
            raise NotImplementedError(f"constant operand {argument!r} is not supported")
        return names[argument.name]

    def numpy(parameter):
        return None if parameter is None else parameter.detach().cpu().numpy()

    for node in traced.graph.nodes:
        if node.op == "placeholder":
            if "input" in names.values():
                raise NotImplementedError("models with several inputs are not supported")
            names[node.name] = "input"
            continue
        if node.op == "output":
            graph.current = tensor(node.args[0])
            continue
        graph.current = tensor(node.args[0])
        if node.op == "call_module":
            layer = modules[node.target]
            if isinstance(layer, torch.nn.Linear):
                graph.linear(numpy(layer.weight), numpy(layer.bias))
            elif isinstance(layer, torch.nn.Conv2d):
                if layer.groups != 1 or layer.dilation != (1, 1) or layer.kernel_size[0] != layer.kernel_size[1] \
                        or layer.stride[0] != layer.stride[1] or layer.padding[0] != layer.padding[1] \
                        or not isinstance(layer.padding, tuple):
                    raise NotImplementedError(f"{node.target}: only square, ungrouped, undilated convolutions")
                graph.conv2d(numpy(layer.weight), numpy(layer.bias), stride=layer.stride[0], padding=layer.padding[0])
            elif isinstance(layer, torch.nn.MaxPool2d):
                window = layer.kernel_size if isinstance(layer.kernel_size, int) else layer.kernel_size[0]
                stride = layer.stride if isinstance(layer.stride, int) else layer.stride[0]
                if stride != window or layer.padding not in (0, (0, 0)):
                    raise NotImplementedError(f"{node.target}: only max pooling with stride = window, no padding")
                graph.maxpool2d(window)
            elif isinstance(layer, torch.nn.LeakyReLU):
                if abs(layer.negative_slope - 0.125) > 1e-9:
                    raise NotImplementedError(f"{node.target}: the operator library has leaky ReLU with slope 1/8 "
                                              f"only (got {layer.negative_slope})")
                graph.leaky_relu()
            elif isinstance(layer, torch.nn.Softmax):
                graph.softmax()
            elif isinstance(layer, torch.nn.Flatten):
                graph.flatten()
            elif type(layer) in MODULE_ACTIVATIONS:
                graph.activation(MODULE_ACTIVATIONS[type(layer)])
            elif isinstance(layer, PASS_THROUGH):
                pass
            else:
                raise NotImplementedError(f"layer '{node.target}' of type {type(layer).__name__} is not supported")
        elif node.op == "call_function":
            if node.target in FUNCTION_ACTIVATIONS:
                graph.activation(FUNCTION_ACTIVATIONS[node.target])
            elif node.target in (operator.add, torch.add):
                graph.add(tensor(node.args[1]))
            elif node.target is torch.flatten:
                graph.flatten()
            elif node.target in (F.softmax, torch.softmax):
                graph.softmax()
            else:
                raise NotImplementedError(f"function {getattr(node.target, '__name__', node.target)} is not supported")
        elif node.op == "call_method":
            if node.target in METHOD_ACTIVATIONS:
                graph.activation(METHOD_ACTIVATIONS[node.target])
            elif node.target in ("flatten", "view", "reshape"):
                graph.flatten()
            elif node.target == "softmax":
                graph.softmax()
            else:
                raise NotImplementedError(f"tensor method .{node.target}() is not supported")
        else:
            raise NotImplementedError(f"fx node kind {node.op} is not supported")
        names[node.name] = graph.current

    # The importer must not change what the model computes: compare the graph's numpy
    # reference with PyTorch itself on the example input.
    with torch.no_grad():
        expected = module(example_input).cpu().numpy()
    difference = abs(graph.reference(example_input.cpu().numpy()) - expected).max()
    if difference > 1e-4:
        raise AssertionError(f"imported graph differs from the PyTorch module by {difference}")
    return graph
