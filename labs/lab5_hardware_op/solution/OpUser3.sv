/* verilator lint_off DECLFILENAME */
// Slot 3, reference solution of lab5: fused multiply-add-ReLU, max(a * b + c, 0).
//
// The inner step of a dense layer followed by ReLU, in one instruction.  It shows two things
// the simpler operators do not:
//   * reuse: the operator instantiates the core's own FMA pipeline (Rvv_fpFma, the same module
//     behind fmadd.s) instead of re-implementing floating-point arithmetic;
//   * a longer, pipelined latency: FMA stages + 1.  The handshake does not care how long.
//
// Build a device with it:  SIMT_CONFIG=lab5_solution make device   (config/lab5_solution.json
// replaces rtl/ops/OpUser3.sv by this file).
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
    logic        fma_valid;
    logic [31:0] fma_result;
    logic [4:0]  fma_fflags;

    Rvv_fpFma #(.PIPE_STAGES(Common_fp_config::COMMON_FMA_STAGES)) u_fma (
        .i_clk   (i_clk),
        .i_rst   (i_rst_n),
        .i_valid (i_valid),
        .i_a     (i_a),
        .i_b     (i_b),
        .i_c     (i_c),
        .i_fp_op (Rvv_types::RVV_FP_OP_FMADD),       // a * b + c, one rounding
        .i_rm    (3'b000),                           // round to nearest, ties to even
        .o_valid (fma_valid),
        .o_result(fma_result),
        .o_fflags(fma_fflags)
    );

    // ReLU: a negative result (sign bit set; NaN excluded) becomes +0.0.
    logic is_nan;
    assign is_nan = (fma_result[30:23] == 8'hff) && (fma_result[22:0] != '0);

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            o_valid <= 1'b0;
            o_result <= '0;
            o_fflags <= '0;
        end else begin
            o_valid <= fma_valid;
            if (fma_valid) begin
                o_result <= (fma_result[31] && !is_nan) ? 32'h0 : fma_result;
                o_fflags <= fma_fflags;
            end
        end
    end
endmodule
/* verilator lint_on DECLFILENAME */
