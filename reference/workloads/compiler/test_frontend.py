"""Fast negative tests for the deliberately narrow frontend IR contract."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

from workloads.compiler.frontend import emit_matmul_mlir, extract_matmul_ir


class MatmulIrTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "kernel.mlir"
        self.semantic = {"op": "matmul", "dtype": "float32",
                         "shape": {"m": 3, "k": 5, "n": 7}}
        self.text = emit_matmul_mlir(self.semantic)

    def extract(self, text):
        self.path.write_text(text)
        return extract_matmul_ir(self.path)

    def test_non_square_static_shapes(self):
        parsed = self.extract(self.text)
        for key in ("op", "shape", "dtype"):
            self.assertEqual(parsed[key], self.semantic[key])
        self.assertEqual(len(parsed["mlir_sha256"]), 64)

    def test_reject_extra_operation(self):
        with self.assertRaises(ValueError):
            self.extract(self.text.replace("    return", "    call @hidden() : () -> ()\n    return"))

    def test_reject_missing_zero_fill(self):
        with self.assertRaises(ValueError):
            self.extract("\n".join(line for line in self.text.splitlines() if "linalg.fill" not in line))

    def test_reject_nonzero_initialization(self):
        with self.assertRaises(ValueError):
            self.extract(self.text.replace("arith.constant 0.0", "arith.constant 1.0"))

    def test_reject_operand_reordering(self):
        with self.assertRaises(ValueError):
            self.extract(self.text.replace("ins(%a, %b", "ins(%b, %a"))

    def test_reject_type_change(self):
        with self.assertRaises(ValueError):
            self.extract(self.text.replace("f32", "f64"))

    def test_reject_mismatched_dimensions(self):
        with self.assertRaises(ValueError):
            self.extract(self.text.replace("5x7xf32", "6x7xf32"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch environment required")
class ExportGraphTests(unittest.TestCase):
    def test_accept_matmul_and_reject_add(self):
        import torch
        from workloads.compiler.frontend import inspect_exported_matmul
        from workloads.ml.matmul import Matmul

        inputs = (torch.zeros(3, 3), torch.ones(3, 3))
        parsed = inspect_exported_matmul(torch.export.export(Matmul(), inputs))
        self.assertEqual(parsed["shape"], {"m": 3, "k": 3, "n": 3})

        class Add(torch.nn.Module):
            def forward(self, a, b):
                return a + b

        with self.assertRaises(ValueError):
            inspect_exported_matmul(torch.export.export(Add(), inputs))

    def test_reject_non_fp32_graph(self):
        import torch
        from workloads.compiler.frontend import inspect_exported_matmul
        from workloads.ml.matmul import Matmul

        inputs = (torch.zeros(2, 2, dtype=torch.float64),) * 2
        with self.assertRaises(ValueError):
            inspect_exported_matmul(torch.export.export(Matmul(), inputs))


if __name__ == "__main__":
    unittest.main()
