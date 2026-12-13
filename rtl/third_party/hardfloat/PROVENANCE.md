# Berkeley HardFloat Release 1

Upstream synthesizable Verilog, downloaded from:

https://www.jhauser.us/arithmetic/HardFloat-1.zip

Archive SHA-256:
`6b3757c9fbfa2230c6a2b84605e39372cb589dd7500e979c4f0b8ecc8a03b14b`

Documentation: https://www.jhauser.us/arithmetic/HardFloat-1/doc/HardFloat-Verilog.html

This subset contains the source files required for fused multiply-add,
division/square-root, comparisons, format conversions, and integer conversions.
The RISCV specialization selects canonical NaNs, RISC-V integer clipping, and
tininess detection after rounding. Other architecture specializations, unused
standalone add/multiply modules, documentation, and upstream test programs are
omitted. Original source copyright/license headers are retained.

Copyright 2019 The Regents of the University of California. The upstream
three-clause BSD license is reproduced in each source file; source and binary
redistributions must preserve its notices and disclaimer. No upstream files
have been changed except for one documented portability fix:
`divSqrtRecFN_small.v` redeclares the ANSI output `sqrtOpOut` as a wire;
the redundant declaration is replaced with a comment for Verilator. That file's
line endings are normalized to LF; other vendored source files retain CRLF.

The local `RvvFp64Serial` adapter is not an upstream component. Its directed tests
are not a claim of exhaustive IEEE-754 or RVV architectural conformance. It is
connected to scalar-D and vector-FP64 architectural state only when the separate
RVV development feature gates are enabled; comparison builds do not instantiate
these backends.
