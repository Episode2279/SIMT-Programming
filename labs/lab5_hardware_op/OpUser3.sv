/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */
// lab5: your operator for slot 3.  Task: fused multiply-add-ReLU,  o_result = max(a * b + c, 0).
//
// Built into the device by config/lab5.json:    SIMT_CONFIG=lab5 make device
// Checked and measured by:                      SIMT_CONFIG=lab5 toolchain/simtpy labs/lab5_hardware_op/check.py
//
// The contract (rtl/ops/SimtUserOpLane.sv):
//   * i_valid is high for one cycle; i_a, i_b, i_c are valid in that cycle only;
//   * answer with one o_valid pulse, at least one cycle later, with o_result and o_fflags.
//
// Hints
//   * Do not write a floating-point multiplier.  The core has one: instantiate the FMA
//     pipeline that implements fmadd.s,
//         Rvv_fpFma #(.PIPE_STAGES(Common_fp_config::COMMON_FMA_STAGES)) u_fma (
//             .i_clk, .i_rst(i_rst_n), .i_valid(...), .i_a(...), .i_b(...), .i_c(...),
//             .i_fp_op(Rvv_types::RVV_FP_OP_FMADD), .i_rm(3'b000),
//             .o_valid(...), .o_result(...), .o_fflags(...));
//     (rtl/RVV-RTL/exe/fp/RvvFpFma.sv; it registers its operands itself, and its o_valid
//     pulses PIPE_STAGES cycles after i_valid.)
//   * ReLU on an IEEE-754 number: a set sign bit means negative (or -0.0, or a NaN: decide).
//   * Start from rtl/ops/OpClamp.sv for the shape of the always_ff block.
module Simt_opUser3 (
    input  logic        i_clk,
    input  logic        i_rst_n,
    input  logic        i_valid,
    input  logic [31:0] i_a,
    input  logic [31:0] i_b,
    input  logic [31:0] i_c,
    output logic        o_valid,
    output logic [31:0] o_result,
    output logic [4:0]  o_fflags
);
    // TODO: replace this placeholder ("not implemented": NaN after one cycle).
    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) o_valid <= 1'b0;
        else o_valid <= i_valid;
    end
    assign o_result = 32'h7fc0_0000;
    assign o_fflags = 5'b1_0000;
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
