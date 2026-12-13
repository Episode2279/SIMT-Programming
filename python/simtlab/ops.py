"""Reference models of the hardware operators in rtl/ops/ (numpy, bit-accurate).

When hardware computes something approximately (OpSigmoid.sv), "correct" means "exactly what
the model says", not "close to the mathematical function".  tests/test_ops.py runs the RTL
and these models on the same inputs and demands identical bits; the neural-network compiler
(simtlab.nn) uses the models to predict what the device will output.
"""
from __future__ import annotations

import numpy as np


def _bits(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)


def clamp(x, lo, hi) -> np.ndarray:
    """Slot 0, OpClamp.sv: min(max(x, lo), hi) by ordered comparison (no NaN handling)."""
    return np.minimum(np.maximum(np.float32(x), np.float32(lo)), np.float32(hi)).astype(np.float32)


def leaky_relu(x) -> np.ndarray:
    """Slot 1, OpLeakyRelu.sv: x >= 0 ? x : x / 8, by subtracting 3 from the exponent field."""
    bits = _bits(x).copy()
    exponent = (bits >> 23) & 0xff
    negative = (bits >> 31) == 1
    scaled = (bits & 0x807fffff) | (((exponent - 3) & 0xff) << 23)
    scaled = np.where(exponent <= 3, np.uint32(0x80000000), scaled)
    change = negative & (exponent != 0xff)
    return np.where(change, scaled, bits).astype(np.uint32).view(np.float32)


def sigmoid_plan(x) -> np.ndarray:
    """Slot 2, OpSigmoid.sv: the PLAN piecewise-linear sigmoid, in the RTL's fixed point."""
    bits = _bits(x)
    exponent = ((bits >> 23) & 0xff).astype(np.int64)
    mantissa = ((bits & 0x7fffff) | 0x800000).astype(np.int64)
    negative = (bits >> 31) == 1
    is_nan = (exponent == 0xff) & ((bits & 0x7fffff) != 0)
    shift = np.clip(138 - exponent, 0, 63)
    magnitude = np.where(exponent >= 130, 0x7fff, np.where(exponent < 115, 0, mantissa >> shift))   # Q3.12
    y = np.where(magnitude >= 20480, 4096,
        np.where(magnitude >= 9728, (magnitude >> 5) + 3456,
        np.where(magnitude >= 4096, (magnitude >> 3) + 2560, (magnitude >> 2) + 2048)))              # Q1.12
    y = np.where(negative, 4096 - y, y)
    result = (y.astype(np.float64) / 4096.0).astype(np.float32)       # exact: y has 13 bits
    return np.where(is_nan, np.float32(np.nan), result).astype(np.float32)


def sigmoid(x) -> np.ndarray:
    """The mathematical sigmoid, for comparison with the approximation."""
    x = np.asarray(x, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
