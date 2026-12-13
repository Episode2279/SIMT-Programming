/* verilator lint_off DECLFILENAME */

// Four-, five- or six-stage FP32 exp shared by all ISA adapters (custom fexp.approx.s and RVV
// vfexp.approx.v; the names predate the datapath). The datapath is the faithful FP32Exp of the
// hard-arith library (third_party/hard-arith/fp32_exp/fp32_exp.sv): e^x of an IEEE 754 binary32
// value with faithful rounding over the whole output range (one of the two binary32 values that
// bracket the exact result), gradual-underflow (subnormal) results, monotonically non-decreasing
// over non-NaN inputs, the canonical qNaN for a NaN input, +Inf/+0 for +Inf/-Inf and for
// overflow/underflow beyond the binary32 range, and 1.0 for |x| < 2^-25 (including zeros and
// subnormal inputs). The instruction defines its own result, so the unit takes no rounding mode.
// FP32Exp itself raises no flags: this wrapper forms the exception flags of the EXP contract
// (rtl-common/fp/README.md, "FP32 exp exception flags") from the registered operand's class and the
// FP32Exp result, under the FP-semantics switch of every other FP unit (none only in
// ALIGNED_RNE_NOFLAGS). o_fflags leaves with o_result and is zero while o_valid is low.
//
// FP32Exp is combinational. The input is registered in stage 0 (as before), FP32Exp evaluates
// the registered value, and PIPE_STAGES-1 result registers follow, so the latency from i_valid to
// o_valid is exactly PIPE_STAGES cycles and the pipeline accepts one operation per cycle. The
// upstream logic is not split by hand: final synthesis may retime the trailing registers into it.
module Common_fpExpApprox #(
    parameter int unsigned PIPE_STAGES = 5
) (
    input  logic        i_clk,
    input  logic        i_rst,
    input  logic        i_valid,
    input  logic [31:0] i_x,
    output logic        o_valid,
    output logic [31:0] o_result,
    output logic [4:0]  o_fflags
);

    initial begin
        if ((PIPE_STAGES != 4) && (PIPE_STAGES != 5) && (PIPE_STAGES != 6)) begin
            $error("Common_fpExpApprox currently supports PIPE_STAGES=4, 5, or 6 only");
        end
    end

    localparam int unsigned RESULT_STAGES = PIPE_STAGES - 1;
    localparam bit ENABLE_FFLAGS = Common_fp_config::COMMON_FP_SEMANTICS != 1;

    logic        valid_in_q;
    logic [31:0] x_in_q;
    logic [31:0] exp_c;
    logic        x_finite, x_snan;
    logic [2:0]  flags_c;                  // {NV, OF, UF}: DZ is never raised, NX = OF | UF
    logic        valid_q  [RESULT_STAGES];
    logic [31:0] result_q [RESULT_STAGES];
    logic [2:0]  flags_q  [RESULT_STAGES];

    FP32Exp u_fp32_exp (
        .x     (x_in_q),
        .result(exp_c)
    );

    // A signaling NaN raises NV. For a finite operand an infinite result is an overflow (OF, NX) and a
    // zero or subnormal result an underflow (UF, NX); every other result raises nothing.
    assign x_finite = x_in_q[30:23] != 8'hff;
    assign x_snan = !x_finite && (x_in_q[22:0] != 23'b0) && !x_in_q[22];
    assign flags_c = (ENABLE_FFLAGS && valid_in_q)
        ? {x_snan, x_finite && (exp_c[30:23] == 8'hff), x_finite && (exp_c[30:23] == 8'h00)} : 3'b0;

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            valid_in_q <= 1'b0;
            x_in_q <= '0;
            for (int stage = 0; stage < RESULT_STAGES; stage++) begin
                valid_q[stage] <= 1'b0;
                result_q[stage] <= '0;
                flags_q[stage] <= '0;
            end
        end else begin
            // Stage 0: register the operand.
            valid_in_q <= i_valid;
            x_in_q <= i_x;
            // Stages 1..PIPE_STAGES-1: the FP32Exp result, its flags and their delay registers.
            valid_q[0] <= valid_in_q;
            result_q[0] <= exp_c;
            flags_q[0] <= flags_c;
            for (int stage = 1; stage < RESULT_STAGES; stage++) begin
                valid_q[stage] <= valid_q[stage-1];
                result_q[stage] <= result_q[stage-1];
                flags_q[stage] <= flags_q[stage-1];
            end
        end
    end

    assign o_valid  = valid_q[RESULT_STAGES-1];
    assign o_result = result_q[RESULT_STAGES-1];
    assign o_fflags = {flags_q[RESULT_STAGES-1][2], 1'b0, flags_q[RESULT_STAGES-1][1],
                       flags_q[RESULT_STAGES-1][0], |flags_q[RESULT_STAGES-1][1:0]};

endmodule

/* verilator lint_on DECLFILENAME */
