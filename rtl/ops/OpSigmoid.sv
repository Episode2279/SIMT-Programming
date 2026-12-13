/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */
// Slot 2: sigmoid(x) = 1 / (1 + e^-x), approximated piecewise-linearly        C: simt_sigmoid(x)
//
// The PLAN approximation (Amin, Curtis, Hayes-Gill 1997) uses only slopes that are powers of two,
// so the datapath is shifts and adds in FIXED POINT -- no multiplier, no divider, no exp:
//
//       |x| >= 5          y = 1
//       2.375 <= |x| < 5  y = |x|/32 + 0.84375
//       1 <= |x| < 2.375  y = |x|/8  + 0.625
//       0 <= |x| < 1      y = |x|/4  + 0.5
//       x < 0             y = 1 - y(|x|)
//
// Maximum error against the true sigmoid: 0.019.  In software, 1/(1+exp(-x)) costs the exp
// pipeline, an add and a divide (about 35 cycles); this operator answers in 2.
//
// Stage 1: float -> fixed point.  |x| with 3 integer and 12 fraction bits (saturating at 8).
// Stage 2: the PLAN segment in fixed point (1.0 = 4096), then fixed point -> float.
// A two-stage pipeline: compare OpClamp.sv (one stage).  The python model of exactly this
// datapath is simtlab.ops.sigmoid_plan -- RTL and model must agree bit for bit (tests/test_ops.py).
module Simt_opSigmoid (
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
    // ---- stage 1: |x| as unsigned fixed point Q3.12 ---------------------------------------------
    logic [7:0]  exponent;
    logic [23:0] mantissa;          // 1.m with 23 fraction bits
    logic [14:0] magnitude_c;       // Q3.12
    logic        is_nan_c;
    always_comb begin
        exponent = i_a[30:23];
        mantissa = {1'b1, i_a[22:0]};
        is_nan_c = (exponent == 8'hff) && (i_a[22:0] != '0);
        if (exponent >= 8'd130)            magnitude_c = 15'h7fff;                        // |x| >= 8 (and inf)
        else if (exponent < 8'd115)        magnitude_c = '0;                              // |x| < 2^-12
        else                               magnitude_c = 15'(mantissa >> (8'd138 - exponent));
    end

    logic        valid1_q, negative_q, nan_q;
    logic [14:0] magnitude_q;

    // ---- stage 2: PLAN in Q1.12, then back to a float --------------------------------------------
    logic [12:0] y_c;               // 0 .. 4096 (= 1.0)
    always_comb begin
        if (magnitude_q >= 15'd20480)      y_c = 13'd4096;                                // |x| >= 5
        else if (magnitude_q >= 15'd9728)  y_c = 13'(magnitude_q >> 5) + 13'd3456;        // 2.375 <= |x| < 5
        else if (magnitude_q >= 15'd4096)  y_c = 13'(magnitude_q >> 3) + 13'd2560;        // 1 <= |x| < 2.375
        else                               y_c = 13'(magnitude_q >> 2) + 13'd2048;        // |x| < 1
        if (negative_q) y_c = 13'd4096 - y_c;
    end

    // Fixed -> float: find the leading one (a priority encoder), shift it out, build the exponent.
    logic [31:0] float_c;
    always_comb begin
        float_c = 32'h0;                                    // y = 0: +0.0
        for (int p = 0; p <= 12; p++)                        // the last assignment wins: highest set bit
            if (y_c[p])
                float_c = {1'b0, 8'(127 - 12 + p), 23'((36'(y_c) << (23 - p)) & 36'h7fffff)};
        if (nan_q) float_c = 32'h7fc0_0000;                 // canonical quiet NaN
    end

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            valid1_q <= 1'b0;
            o_valid <= 1'b0;
            negative_q <= 1'b0;
            nan_q <= 1'b0;
            magnitude_q <= '0;
            o_result <= '0;
        end else begin
            valid1_q <= i_valid;
            if (i_valid) begin
                negative_q <= i_a[31];
                nan_q <= is_nan_c;
                magnitude_q <= magnitude_c;
            end
            o_valid <= valid1_q;                             // latency: two cycles
            if (valid1_q) o_result <= float_c;
        end
    end
    assign o_fflags = 5'b0;
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
