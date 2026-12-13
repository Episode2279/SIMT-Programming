/* verilator lint_off DECLFILENAME */

// FP32 divide / square root: Berkeley HardFloat divSqrtRecFN_small (binary32, RISC-V
// specialization: canonical NaN), one quotient or root bit per cycle, between fNToRecFN input
// recoding and recFNToFN output packing. The unit owns its datapath; it does not use an FMA.
//
// Handshake (one operation at a time):
//   - o_req_ready: a request is accepted on a rising edge with i_req_valid && o_req_ready.
//   - o_rsp_valid: a one-cycle pulse; o_result and o_fflags are valid only in that cycle.
//   - o_busy: an accepted operation has not reached its response cycle yet. In the response
//     cycle o_busy is low and o_req_ready is high.
// Latency from the accepting edge to the response cycle: 1 cycle for special operands (NaN,
// infinity, zero, a negative square-root operand, division by zero), 25 or 26 cycles for a finite
// division and 24 to 26 for a finite square root (HardFloat's bit loop; the count depends on the
// operands' significands and exponent parity).
//
// All five RISC-V rounding modes (i_rm 0..4; the HardFloat encoding is the RISC-V one). Exception
// flags in RISC-V fflags order {NV, DZ, OF, UF, NX}. Subnormal operands and results are handled
// by the recoded format. TININESS_AFTER_ROUNDING selects the HardFloat control bit: 1 is the
// RISC-V rule (tininess after rounding), 0 detects tininess before rounding.
module Common_fp32DivSqrt #(
    parameter bit TININESS_AFTER_ROUNDING = 1'b0
) (
    input  logic        i_clk,
    input  logic        i_rst,          // asynchronous, active low

    input  logic        i_req_valid,
    output logic        o_req_ready,
    input  logic        i_req_sqrt,
    input  logic [31:0] i_lhs,          // dividend, or the square-root operand
    input  logic [31:0] i_rhs,          // divisor (ignored for a square root)
    input  logic [2:0]  i_rm,

    output logic        o_busy,
    output logic        o_rsp_valid,
    output logic [31:0] o_result,
    output logic [4:0]  o_fflags
);

    logic [32:0] lhs_rec;
    logic [32:0] rhs_rec;
    logic [32:0] result_rec;
    logic        unit_ready;

    fNToRecFN #(8, 24) u_recode_lhs (.in(i_lhs), .out(lhs_rec));
    fNToRecFN #(8, 24) u_recode_rhs (.in(i_rhs), .out(rhs_rec));

    /* verilator lint_off PINCONNECTEMPTY */
    divSqrtRecFN_small #(8, 24, 0) u_divsqrt_f32 (
        .nReset        (i_rst),
        .clock         (i_clk),
        .control       (TININESS_AFTER_ROUNDING),
        .inReady       (unit_ready),
        .inValid       (i_req_valid && unit_ready),
        .sqrtOp        (i_req_sqrt),
        .a             (lhs_rec),
        .b             (rhs_rec),
        .roundingMode  (i_rm),
        .outValid      (o_rsp_valid),
        .sqrtOpOut     (),
        .out           (result_rec),
        .exceptionFlags(o_fflags)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    recFNToFN #(8, 24) u_unpack (.in(result_rec), .out(o_result));

    // HardFloat's inReady is high when idle and in the response cycle.
    assign o_req_ready = unit_ready;
    assign o_busy = !unit_ready;

endmodule

/* verilator lint_on DECLFILENAME */
