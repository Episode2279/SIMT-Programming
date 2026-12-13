/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */
// Slot 1: leaky ReLU with slope 1/8:  x >= 0 ? x : x / 8        C: simt_leaky_relu(x)
//
// Multiplying by a power of two needs no multiplier: a float is (-1)^s * 1.m * 2^(e-127),
// so x/8 is the same number with the exponent field reduced by 3.
// Corner cases: -inf and NaN pass through; a negative number too small to stay normal after
// the division (exponent field <= 3, |x| < 2^-123) becomes -0.0.
// In software: fmul.s by 0.125 (5 cycles in the FMA pipeline) and fmax.s; here: 1 cycle.
// Operands b and c are unused.
module Simt_opLeakyRelu (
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
    logic        sign;
    logic [7:0]  exponent;
    logic [31:0] leaky;

    assign sign = i_a[31];
    assign exponent = i_a[30:23];
    always_comb begin
        if (!sign || exponent == 8'hff) leaky = i_a;                            // x >= 0, -inf, NaN
        else if (exponent <= 8'd3)      leaky = 32'h8000_0000;                  // underflow: -0.0
        else                            leaky = {1'b1, exponent - 8'd3, i_a[22:0]};
    end

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            o_valid <= 1'b0;
            o_result <= '0;
        end else begin
            o_valid <= i_valid;
            if (i_valid) o_result <= leaky;
        end
    end
    assign o_fflags = 5'b0;
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
