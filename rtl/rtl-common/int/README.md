# Common integer arithmetic primitives

`Common_intMul32` computes an unsigned 32×32-to-64 product. The current
three-way compute profiles instantiate four primitives per core. ISA adapters
select low/high products and correct signed operands; the primitive itself is
combinational, without decode, pipeline or thread state.

`Common_intAlu` provides add/sub, logic, shift and comparisons. The round-2
profiles instantiate four copies per core. RVV extracts and normalizes SEW
elements and reuses lane zero for scalar instruction arithmetic. Address/PC
adders are separate costs. Native RVV can still select its legacy inline path.

`Common_intDiv` is the sequential integer divider: signed/unsigned quotient or
remainder of two operands of up to `WIDTH` bits by radix-2 restoring division,
one quotient bit per cycle, one operation at a time, result held until taken.
Division by zero and signed overflow give the RISC-V results of `vdiv`/`vrem`
at every SEW (the same as those of the M extension). The input
`i_bits` is the operand width of the request (1 to `WIDTH`): only that many
iterations run, `i_bits` + 1 cycles from request to result. A narrower
dividend is passed left-aligned (the divider consumes it from its most
significant bit) and the divisor sign- or zero-extended; the result is the
full-width result of the extended operands, whose low `i_bits` bits are the
result at the operand width. A full-width user ties `i_bits` to `WIDTH`.
`STAGED = 1` keeps every cycle to one carry chain of about half the unit
width (operands registered before their magnitudes are taken, carry-select
trial subtraction, result sign in a cycle of its own) for two more cycles.
No core has a scalar integer divider (all of them implement Zmmul, not M);
the plain unit (`STAGED = 0`) is exercised by the unit check only. The RVV
core uses `INT_DIV_UNITS` staged units (experiment key `rvv_int_div_units`,
default one per four lanes) as wide as its widest element for
`vdiv`/`vdivu`/`vrem`/`vremu`, each running SEW iterations; the
elements of a beat are served unit by unit while the integer request stage
holds the beat.

RVV SEW/LMUL packing, narrow/widen, saturation, rounded shifts, integer MAC,
mask and reduction arithmetic remain architecture-specific circuitry. They
are retained and itemized, not counted as eliminated by four common ALUs.
Matching primitive counts does not imply identical adapters, latency or area.

Validation: `tools/checks/common/run_common_int_checks.py` and the full-core LMUL checks.
The divider: `tools/checks/rvv/run_rvv_int64_element_checks.py` (64-bit unit against an
arbitrary-precision oracle at SEW 8 to 64), `tools/checks/rvv/run_rvv_spike_checks.py
--int-div-directed` (RVV core against Spike).
