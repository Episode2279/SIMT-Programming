/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */
// Slot 0: clamp(a, lo, hi) = min(max(a, lo), hi)        C: simt_clamp(a, lo, hi)
//
// The smallest operator: two comparisons and two multiplexers, one register stage.
// ReLU6 is clamp(x, 0, 6); ReLU is clamp(x, 0, +inf).  In software this takes two
// instructions (fmax.s, fmin.s); here it is one.
//
// How to compare IEEE-754 numbers without a floating-point unit: flip the sign bit of
// positive numbers and all bits of negative numbers -- the resulting 32-bit keys order
// like the real numbers when compared as UNSIGNED integers.
// NaN operands are not handled specially (the result is then one of the operands).
module Simt_opClamp (
    input  logic        i_clk,
    input  logic        i_rst_n,
    input  logic        i_valid,
    input  logic [31:0] i_a,       // value
    input  logic [31:0] i_b,       // lower bound
    input  logic [31:0] i_c,       // upper bound
    output logic        o_valid,
    output logic [31:0] o_result,
    output logic [4:0]  o_fflags
);
    function automatic logic [31:0] order_key(input logic [31:0] x);
        return x[31] ? ~x : {1'b1, x[30:0]};
    endfunction

    logic [31:0] raised, clamped;
    assign raised  = (order_key(i_a) < order_key(i_b)) ? i_b : i_a;          // max(a, lo)
    assign clamped = (order_key(raised) > order_key(i_c)) ? i_c : raised;    // min(.., hi)

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            o_valid <= 1'b0;
            o_result <= '0;
        end else begin
            o_valid <= i_valid;               // latency: one cycle
            if (i_valid) o_result <= clamped;
        end
    end
    assign o_fflags = 5'b0;                   // exact: never raises a flag
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
