"""A neural-network compiler small enough to read in one sitting.

The stack, top to bottom:

    PyTorch module --simtlab.torch_frontend--> Graph (this file: a list of Nodes)
        --passes-->   fused, laid-out, memory-planned steps
        --OpenCL-->   kernels of oplib/nn.cl, launched through simtlab.cl
        --simtcc-->   RISC-V machine code        --RTL-->  cycles

    g = nn.Graph((batch, 64))
    g.linear(W1, b1).relu().linear(W2, b2).softmax()
    model = nn.compile(g, queue)
    y = model(x)                 # numpy in, numpy out; the arithmetic ran on the RTL
    print(model.report())        # cycles per layer

Three compiler passes are implemented, each a few lines, each switchable so that its effect
can be measured (lab6):
  * fusion       linear + activation -> one kernel (one pass over memory instead of two)
  * layout       the framework's weight matrix [out][in] is stored transposed [in][out], so
                 that neighbouring threads read neighbouring words (see oplib/nn.cl)
  * memory plan  intermediate tensors share device buffers when their lifetimes do not overlap
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import cl, config, ops

OPLIB = config.ROOT / "oplib" / "nn.cl"

# activation name -> (kernel without hardware operators, kernel with them, numpy model, model of the hw variant)
ACTIVATIONS = {
    "relu": ("relu", "relu", lambda v: np.maximum(v, 0), None),
    "relu6": ("relu6", "relu6_hw", lambda v: np.clip(v, 0, 6), lambda v: ops.clamp(v, 0.0, 6.0)),
    "leaky_relu": ("leaky_relu", "leaky_relu_hw", lambda v: np.maximum(v, np.float32(0.125) * v), ops.leaky_relu),
    "sigmoid": ("sigmoid", "sigmoid_hw", ops.sigmoid, ops.sigmoid_plan),
    "tanh": ("tanh_", "tanh_", np.tanh, None),
}


# Kernel source added by register_activation(), appended to oplib/nn.cl at compile time.
EXTRA_SOURCE: list[str] = []


def register_activation(name, expression, model, hw_expression=None, hw_model=None):
    """Teach the compiler a new activation function without editing the operator library.

    name            what Graph.activation(name) and the importer will call it
    expression      OpenCL C expression of `v`, e.g. "fmin(fmax(v, -1.0f), 1.0f)"
    model           the same function in numpy (the reference the device is checked against)
    hw_expression   optional variant that uses a hardware operator, e.g. "simt_clamp(v, -1.0f, 1.0f)",
    hw_model        and its bit-accurate numpy model (simtlab.ops)

    This generates what oplib/nn.cl writes by hand for the built-in activations: an
    element-wise kernel and a dense layer with the activation fused in, for both variants."""
    if name in ACTIVATIONS:
        raise ValueError(f"activation {name} exists already")
    hw_name = f"{name}_hw" if hw_expression else name
    source = f"ACTIVATION_KERNELS({name}, ({expression}))\nDENSE_ROWMAJOR(linear_{name}_rowmajor, ({expression}))\n"
    if hw_expression:
        source += (f"ACTIVATION_KERNELS({hw_name}, ({hw_expression}))\n"
                   f"DENSE_ROWMAJOR(linear_{hw_name}_rowmajor, ({hw_expression}))\n")
    EXTRA_SOURCE.append(source)
    ACTIVATIONS[name] = (name, hw_name, model, hw_model)


@dataclass
class Node:
    op: str                      # linear, conv2d, maxpool2d, add, softmax, flatten or an activation name
    inputs: list[str]            # names of the input tensors
    output: str                  # name of the output tensor
    shape: tuple                 # shape of the output tensor (with the batch dimension)
    attrs: dict = field(default_factory=dict)


class Graph:
    """A model as a list of nodes in execution order.  The builder methods append a node that
    consumes the most recent tensor and return self, so layers chain."""

    def __init__(self, input_shape):
        self.input_shape = tuple(int(d) for d in input_shape)
        self.nodes: list[Node] = []
        self.params: dict[str, np.ndarray] = {}
        self.shapes = {"input": self.input_shape}
        self.current = "input"

    # ---- building --------------------------------------------------------------------------
    def _add(self, op, shape, inputs=None, **attrs):
        name = f"t{len(self.nodes)}"
        self.nodes.append(Node(op, inputs or [self.current], name, tuple(int(d) for d in shape), attrs))
        self.shapes[name] = self.nodes[-1].shape
        self.current = name
        return self

    def _param(self, array):
        name = f"p{len(self.params)}"
        self.params[name] = np.ascontiguousarray(array, dtype=np.float32)
        return name

    @property
    def shape(self):
        return self.shapes[self.current]

    def linear(self, weight, bias=None):
        """weight: [out_features][in_features], as torch.nn.Linear stores it."""
        weight = np.asarray(weight, np.float32)
        out_features, in_features = weight.shape
        if self.shape[-1] != in_features or len(self.shape) != 2:
            raise ValueError(f"linear: the input has shape {self.shape}, the weight expects [batch, {in_features}]")
        bias = np.zeros(out_features, np.float32) if bias is None else bias
        return self._add("linear", (self.shape[0], out_features), weight=self._param(weight), bias=self._param(bias))

    def conv2d(self, weight, bias=None, stride=1, padding=0):
        """weight: [out_channels][in_channels][k][k]."""
        weight = np.asarray(weight, np.float32)
        oc, ic, k, k2 = weight.shape
        n, c, h, w = self.shape
        if c != ic or k != k2:
            raise ValueError(f"conv2d: input {self.shape} does not match weight {weight.shape}")
        bias = np.zeros(oc, np.float32) if bias is None else bias
        oh, ow = (h + 2 * padding - k) // stride + 1, (w + 2 * padding - k) // stride + 1
        return self._add("conv2d", (n, oc, oh, ow), weight=self._param(weight), bias=self._param(bias),
                         kernel=k, stride=int(stride), padding=int(padding))

    def maxpool2d(self, window=2):
        n, c, h, w = self.shape
        return self._add("maxpool2d", (n, c, h // window, w // window), window=int(window))

    def flatten(self):
        return self._add("flatten", (self.shape[0], int(np.prod(self.shape[1:]))))

    def softmax(self):
        if len(self.shape) != 2:
            raise ValueError("softmax: expected [batch, classes]")
        return self._add("softmax", self.shape)

    def add(self, other: str):
        """Add the tensor named `other` (a value of .current remembered earlier): a skip connection."""
        if self.shapes[other] != self.shape:
            raise ValueError("add: shapes differ")
        return self._add("add", self.shape, inputs=[self.current, other])

    def activation(self, name):
        if name not in ACTIVATIONS:
            raise ValueError(f"unknown activation {name} (have: {', '.join(ACTIVATIONS)})")
        return self._add(name, self.shape)

    relu = lambda self: self.activation("relu")                  # noqa: E731
    relu6 = lambda self: self.activation("relu6")                # noqa: E731
    leaky_relu = lambda self: self.activation("leaky_relu")      # noqa: E731
    sigmoid = lambda self: self.activation("sigmoid")            # noqa: E731
    tanh = lambda self: self.activation("tanh")                  # noqa: E731

    # ---- the reference: the same graph in numpy --------------------------------------------------
    def reference(self, x, hw_activations=False) -> np.ndarray:
        """What the model computes, in numpy.  With hw_activations the activations follow the
        bit-accurate models of the hardware operators (simtlab.ops)."""
        values = {"input": np.asarray(x, np.float32).reshape(self.input_shape)}
        for node in self.nodes:
            v = values[node.inputs[0]]
            if node.op == "linear":
                out = v @ self.params[node.attrs["weight"]].T + self.params[node.attrs["bias"]]
            elif node.op == "conv2d":
                out = _conv2d_numpy(v, self.params[node.attrs["weight"]], self.params[node.attrs["bias"]],
                                    node.attrs["stride"], node.attrs["padding"])
            elif node.op == "maxpool2d":
                k = node.attrs["window"]
                n, c, h, w = node.shape
                out = v[:, :, :h * k, :w * k].reshape(n, c, h, k, w, k).max(axis=(3, 5))
            elif node.op == "flatten":
                out = v.reshape(node.shape)
            elif node.op == "softmax":
                e = np.exp(v - v.max(axis=1, keepdims=True))
                out = e / e.sum(axis=1, keepdims=True)
            elif node.op == "add":
                out = v + values[node.inputs[1]]
            else:
                _, _, exact, hardware = ACTIVATIONS[node.op]
                out = (hardware if hw_activations and hardware else exact)(v)
            values[node.output] = np.asarray(out, np.float32)
        return values[self.current]

    def __repr__(self):
        lines = [f"Graph(input {self.input_shape})"]
        lines += [f"  {n.output:>4} = {n.op}({', '.join(n.inputs)}) -> {n.shape}" for n in self.nodes]
        return "\n".join(lines)


def _conv2d_numpy(x, weight, bias, stride, padding):
    n, c, h, w = x.shape
    oc, _, k, _ = weight.shape
    x = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    oh, ow = (h + 2 * padding - k) // stride + 1, (w + 2 * padding - k) // stride + 1
    out = np.zeros((n, oc, oh, ow), np.float32)
    for ky in range(k):
        for kx in range(k):
            patch = x[:, :, ky:ky + oh * stride:stride, kx:kx + ow * stride:stride]
            out += np.einsum("nchw,oc->nohw", patch, weight[:, :, ky, kx])
    return out + bias.reshape(1, oc, 1, 1)


# ---------------------------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------------------------

@dataclass
class Step:
    """One kernel launch."""
    label: str                   # for the report, e.g. "linear+relu"
    kernel: str
    global_size: tuple
    inputs: list[str]            # tensor names
    output: str
    params: list[str]            # parameter names (uploaded buffers), in kernel-argument order
    scalars: list[int]           # trailing integer arguments
    images: int = 1              # launches (conv/pool: one per image, with the image index first)


def fuse_activations(nodes: list[Node]) -> list[Node]:
    """Pass 1 -- fusion.  linear followed by an activation that nothing else reads becomes one
    node: the activation is applied to each output while it is still in a register, instead of
    being written to memory and read back by a second kernel."""
    uses: dict[str, int] = {}
    for node in nodes:
        for name in node.inputs:
            uses[name] = uses.get(name, 0) + 1
    fused, skip = [], set()
    for index, node in enumerate(nodes):
        if index in skip:
            continue
        following = nodes[index + 1] if index + 1 < len(nodes) else None
        if (node.op == "linear" and following is not None and following.op in ACTIVATIONS
                and following.inputs == [node.output] and uses.get(node.output, 0) == 1):
            fused.append(Node("linear", node.inputs, following.output, following.shape,
                              {**node.attrs, "activation": following.op}))
            skip.add(index + 1)
        else:
            fused.append(node)
    return fused


def plan_buffers(steps: list[Step], sizes: dict[str, int], keep: set[str], reuse: bool) -> dict[str, int]:
    """Pass 3 -- memory plan.  Returns tensor name -> buffer slot.  A tensor needs its buffer
    from the step that writes it to the last step that reads it; after that the slot is free for
    a later tensor (greedy, first slot that is large enough).  Tensors in `keep` (the model's
    input and output) never share.  Without reuse every tensor gets a slot of its own."""
    last_use = {}
    for index, step in enumerate(steps):
        for name in step.inputs:
            last_use[name] = index
    slots: list[int] = []                 # size of each slot
    free: list[int] = []
    assignment: dict[str, int] = {}
    for index, step in enumerate(steps):
        name = step.output
        choice = None
        if reuse and name not in keep:
            choice = next((slot for slot in free if slots[slot] >= sizes[name]), None)
        if choice is None:
            slots.append(sizes[name])
            choice = len(slots) - 1
        else:
            free.remove(choice)
        assignment[name] = choice
        # Inputs that are read for the last time here are free for the NEXT step's output
        # (not this one's: a kernel must not write the buffer it is still reading).
        for used in step.inputs:
            if reuse and used in assignment and used not in keep and last_use[used] == index:
                free.append(assignment[used])
    assignment["__slots__"] = slots       # type: ignore[assignment]
    return assignment


class CompiledModel:
    def __init__(self, graph: Graph, queue: cl.CommandQueue, *, fuse=True, transpose_weights=True, reuse_buffers=True,
                 hw_activations=False, options=""):
        self.graph, self.queue, self.context = graph, queue, queue.context
        self.hw_activations = hw_activations
        self.profile: list[dict] = []
        nodes = fuse_activations(graph.nodes) if fuse else list(graph.nodes)

        # Lowering: node -> kernel launch.  "flatten" needs no kernel: it renames a tensor.
        alias: dict[str, str] = {}
        resolve = lambda name: alias.get(name, name)                  # noqa: E731
        self.steps: list[Step] = []
        params = dict(graph.params)
        for node in nodes:
            inputs = [resolve(name) for name in node.inputs]
            shape, attrs = node.shape, node.attrs
            if node.op == "flatten":
                alias[node.output] = inputs[0]
                continue
            if node.op == "linear":
                weight = params[attrs["weight"]]
                out_features, in_features = weight.shape
                kernel = "linear"
                label = "linear"
                if attrs.get("activation"):
                    kernel += "_" + self._activation_kernel(attrs["activation"])
                    label += "+" + attrs["activation"]
                if transpose_weights:
                    # Pass 2 -- layout: store W transposed, [in][out] (see oplib/nn.cl).
                    params[attrs["weight"] + "T"] = np.ascontiguousarray(weight.T)
                    step = Step(label, kernel, (out_features, shape[0]), inputs, node.output,
                                [attrs["weight"] + "T", attrs["bias"]], [in_features, out_features])
                else:
                    # The naive layout, for comparison: the kernel indexes wt[k*out + j] with the
                    # stride set to 1 and the rows `in` apart, i.e. it reads W[j][k] directly.
                    step = Step(label + " (W as stored)", kernel + "_rowmajor", (out_features, shape[0]), inputs,
                                node.output, [attrs["weight"], attrs["bias"]], [in_features, out_features])
            elif node.op == "conv2d":
                n, oc, oh, ow = shape
                _, ic, ih, iw = graph.shapes[node.inputs[0]]
                step = Step("conv2d", "conv2d", (ow, oh, oc), inputs, node.output, [attrs["weight"], attrs["bias"]],
                            [ic, ih, iw, oc, oh, ow, attrs["kernel"], attrs["stride"], attrs["padding"]], images=n)
            elif node.op == "maxpool2d":
                n, c, oh, ow = shape
                _, _, ih, iw = graph.shapes[node.inputs[0]]
                step = Step("maxpool2d", "maxpool2d", (ow, oh, c), inputs, node.output, [],
                            [c, ih, iw, oh, ow, attrs["window"]], images=n)
            elif node.op == "softmax":
                step = Step("softmax", "softmax", (shape[0],), inputs, node.output, [], [shape[1]])
            elif node.op == "add":
                step = Step("add", "add", (int(np.prod(shape)),), inputs, node.output, [], [])
            else:
                step = Step(node.op, self._activation_kernel(node.op), (int(np.prod(shape)),), inputs, node.output, [], [])
            self.steps.append(step)
        self.output = resolve(graph.current)
        self.output_shape = graph.shape

        # Memory plan and device buffers.
        sizes = {name: 4 * int(np.prod(shape)) for name, shape in graph.shapes.items()}
        plan = plan_buffers(self.steps, sizes, keep={"input", self.output}, reuse=reuse_buffers)
        slot_sizes = plan.pop("__slots__")
        slots = [cl.Buffer(self.context, cl.mem_flags.READ_WRITE, size=size) for size in slot_sizes]
        self.buffers = {name: slots[slot] for name, slot in plan.items()}
        self.buffers["input"] = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, size=sizes["input"])
        used = {name for step in self.steps for name in step.params}
        self.param_buffers = {name: cl.to_device(self.context, params[name], cl.mem_flags.READ_ONLY) for name in used}
        self.memory = {"activation_bytes": sum(slot_sizes) + sizes["input"],
                       "activation_buffers": len(slot_sizes) + 1,
                       "parameter_bytes": sum(params[name].nbytes for name in used)}

        source = OPLIB.read_text() + _ROWMAJOR_KERNELS + "".join(EXTRA_SOURCE)
        self.program = cl.Program(self.context, source).build(options)

    def _activation_kernel(self, name: str) -> str:
        plain, hardware, _, _ = ACTIVATIONS[name]
        return hardware if self.hw_activations else plain

    def __call__(self, x) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(self.graph.input_shape)
        cl.enqueue_copy(self.queue, self.buffers["input"], x)
        self.profile = []
        for step in self.steps:
            kernel = getattr(self.program, step.kernel)
            # Kernel argument order in oplib/nn.cl: inputs, parameters, output, then integers.
            arguments = ([self.buffers[name] for name in step.inputs] + [self.param_buffers[name] for name in step.params]
                         + [self.buffers[step.output]])
            record = {"layer": step.label, "kernel": step.kernel, "global": step.global_size, "launches": step.images,
                      "cycles": 0, "instructions": 0, "thread_instructions": 0, "read_transactions": 0,
                      "write_transactions": 0}
            for image in range(step.images):
                scalars = ([np.int32(image)] if step.kernel in ("conv2d", "maxpool2d") else []) + \
                    [np.int32(value) for value in step.scalars]
                kernel(self.queue, step.global_size, None, *arguments, *scalars)
                run = self.queue.last_run
                record["cycles"] += run["roi_cycles"]
                record["instructions"] += run["instructions"]
                record["thread_instructions"] += run["thread_instructions"]
                record["read_transactions"] += run["read_transactions"]
                record["write_transactions"] += run["write_transactions"]
            self.profile.append(record)
        out = np.empty(self.output_shape, np.float32)
        cl.enqueue_copy(self.queue, out, self.buffers[self.output])
        return out

    @property
    def cycles(self) -> int:
        return sum(record["cycles"] for record in self.profile)

    def report(self) -> str:
        """Cycles per layer of the most recent call."""
        lines = [f"{'layer':<28}{'work-items':>16}{'cycles':>11}{'share':>8}{'threads/instr':>15}{'mem reads':>11}"]
        total = max(self.cycles, 1)
        for record in self.profile:
            size = "x".join(str(g) for g in record["global"]) + (f" x{record['launches']}" if record["launches"] > 1 else "")
            lanes = record["thread_instructions"] / max(record["instructions"], 1)
            lines.append(f"{record['layer']:<28}{size:>16}{record['cycles']:>11}{100 * record['cycles'] / total:>7.1f}%"
                         f"{lanes:>15.2f}{record['read_transactions']:>11}")
        lines.append(f"{'total':<28}{'':>16}{self.cycles:>11}")
        lines.append(f"device memory: {self.memory['activation_bytes']} bytes of activations in "
                     f"{self.memory['activation_buffers']} buffers, {self.memory['parameter_bytes']} bytes of parameters")
        return "\n".join(lines)


# The dense layer on the framework's own weight layout W[out][in], generated from the same
# macro text as oplib/nn.cl's DENSE with the two index strides swapped.  Only used when the
# layout pass is switched off (lab6 measures the difference).
_ROWMAJOR_KERNELS = """
#define DENSE_ROWMAJOR(NAME, ACTIVATION)                                                          \\
__kernel void NAME(__global const float *x, __global const float *weight, __global const float *bias, \\
                   __global float *y, int in_features, int out_features) {                        \\
    int j = get_global_id(0), n = get_global_id(1);                                               \\
    __global const float *row = x + n * in_features;                                              \\
    __global const float *w = weight + j * in_features;                                           \\
    float v = bias[j];                                                                            \\
    for (int k = 0; k < in_features; ++k) v += row[k] * w[k];                                     \\
    y[n * out_features + j] = (ACTIVATION);                                                       \\
}
DENSE_ROWMAJOR(linear_rowmajor, ACT_IDENTITY)
DENSE_ROWMAJOR(linear_relu_rowmajor, ACT_RELU)
DENSE_ROWMAJOR(linear_relu6_rowmajor, ACT_RELU6)
DENSE_ROWMAJOR(linear_relu6_hw_rowmajor, ACT_RELU6_HW)
DENSE_ROWMAJOR(linear_leaky_relu_rowmajor, ACT_LEAKY_RELU)
DENSE_ROWMAJOR(linear_leaky_relu_hw_rowmajor, ACT_LEAKY_RELU_HW)
DENSE_ROWMAJOR(linear_sigmoid_rowmajor, ACT_SIGMOID)
DENSE_ROWMAJOR(linear_sigmoid_hw_rowmajor, ACT_SIGMOID_HW)
DENSE_ROWMAJOR(linear_tanh__rowmajor, ACT_TANH)
"""


def compile(graph: Graph, queue: cl.CommandQueue, **options) -> CompiledModel:  # noqa: A001
    """Compile a Graph for the device behind `queue`.

    Options (all passes on by default): fuse, transpose_weights, reuse_buffers; hw_activations
    selects the hardware operators of rtl/ops for sigmoid, leaky_relu and relu6."""
    return CompiledModel(graph, queue, **options)
