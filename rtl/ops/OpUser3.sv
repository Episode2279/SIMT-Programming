/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */
// Slot 3: YOURS (lab5).                                                C: simt_user_op(3, a, b, c)
//
// As delivered it is "not implemented": it answers after one cycle with a quiet NaN and the
// invalid-operation flag, so a program that uses the slot by mistake produces NaNs instead of
// plausible numbers.
//
// The contract (SimtUserOpLane.sv): one i_valid pulse in, operands valid in that cycle only;
// one o_valid pulse out, at least one cycle later.  Take as many cycles as you need.
// A reference solution for the lab's task (a fused multiply-add-ReLU that reuses the core's
// FMA pipeline) is in labs/lab5_hardware_op/solution/OpUser3.sv.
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
    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) o_valid <= 1'b0;
        else o_valid <= i_valid;
    end
    assign o_result = 32'h7fc0_0000;          // quiet NaN
    assign o_fflags = 5'b1_0000;              // NV: invalid operation
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
