# hard-arith FP32Exp

Faithful IEEE 754 binary32 `e^x` (module `FP32Exp`) from the hard-arith library of combinational
floating-point arithmetic circuits:

- Upstream repository: https://github.com/shioyadan/hard-arith
- Commit: `0ac3d9cbafd6634bba1ef896b0a9d0960c74d8b4`
  ("docs(fp64-fma): document HardFloat formal equivalence")
- Retrieved by `git clone` of the repository at that commit (clean work tree)
- License: Apache License 2.0, reproduced unchanged in `LICENSE`.
  Copyright 2026 Ryota Shioya and Toru Koizumi.

## Files

| Vendored path | Upstream path | Upstream SHA-256 | Upstream git blob | Changes |
| --- | --- | --- | --- | --- |
| `LICENSE` | `LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | `d645695673349e3947e8e5ae42332d0ac3164cd7` | none |
| `fp32_exp/fp32_exp.sv` | `fp32_exp/fp32_exp.sv` | `808bb7df2f9e17d9eca314ea781943f62f419a141d76af0de48182a343112a33` | `a75b63fdfbe5ee719497783de467bc833b3dda52` | comments only (below) |
| `fp32_exp/test/exhaustive.cpp` | `fp32_exp/test/exhaustive.cpp` | `7609a4abeebe405faa8ac59e8d7c8d16eb7d0c14b75548847d46b5510dee70d7` | `d9bd05c8587f67bc78d33f78ea2e0c00e340e6a4` | none |

Changes to `fp32_exp/fp32_exp.sv` (this is the notice of modification that Apache-2.0 section 4(b)
asks for):

- The upstream comments are in Japanese. They are translated into English; comment-only lines may be
  joined or rewrapped. The commented-out alternative code keeps its upstream text.
- A header comment after the copyright lines names the upstream commit and these changes.
- Two Verilator lint-control comments (`lint_off`/`lint_on` of `DECLFILENAME` and `UNUSEDSIGNAL`)
  enclose the module. Upstream lints with `--Wno-DECLFILENAME --Wno-UNUSEDSIGNAL`; the comments keep
  that setting local to this file under the project's `-Wall` lint.
- The logic is token-identical to upstream: with comments removed and whitespace collapsed, the
  SHA-256 of the token stream is `31cf4b96efec8a06a972af51f6305237df6b9f7b8a2bf0ec3ddd8a8919223cfb`
  for both files. `tests/assumption1/test_hard_arith_vendor.py` checks this, that the file is ASCII
  only, and the hashes of the two unchanged files.

Not vendored: the upstream `README.md` (Japanese), `Makefile`, `test/reference.c`,
`test/monotonic.cpp`, `test/tb_fp32_exp.sv`, `tools/` and the other modules of the library. Their
checks are covered by `tests/rtl/fp32_exp_exhaustive.cpp` (RTL against the C model
`tests/rtl/fp32_exp_model.h` on all 2^32 inputs, faithfulness against exp(x) with MPFR certification,
monotonicity).

## Upstream properties (from the RTL header)

Combinational; faithful rounding over the whole output range (one of the two binary32 values that
bracket the exact `e^x`), gradual underflow to subnormal results, monotonically non-decreasing over
non-NaN inputs, the canonical qNaN `0x7fc00000` for every NaN input, `+Inf`/`+0` for `+Inf`/`-Inf`
and for `|x| >= 128`, `1.0` for `|x| < 2^-25`. No exception flags, no NaN payloads, no rounding-mode
input. Stated accuracy: below 0.971 ULP for normal and below 1.0 ULP for subnormal results.

## Use in this repository

- `rtl-common/fp/CommonFpExpApprox.sv` (`Common_fpExpApprox`) registers the operand, evaluates
  `FP32Exp` and delays the result to its `PIPE_STAGES` (4, 5 or 6) cycles, with the exception flags of the
  EXP contract (`rtl-common/fp/README.md`, formed from the operand's class and the result, FP32Exp unchanged);
  it is the EXP unit of the custom `fexp.approx.s` (GPU, MIMD, Carillon) and `vfexp.approx.v` (RVV) instructions. Every core
  filelist that lists `CommonFpExpApprox.sv` lists `fp32_exp/fp32_exp.sv` before it.
- `tools/checks/common/run_fp32_exp_checks.py` runs the repository checks; with `--upstream` it also
  builds and runs `fp32_exp/test/exhaustive.cpp` (upstream's own exhaustive faithfulness test,
  unchanged) as an independent check of the upstream claims.
