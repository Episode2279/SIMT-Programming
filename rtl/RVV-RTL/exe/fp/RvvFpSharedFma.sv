/* verilator lint_off DECLFILENAME */
/* verilator lint_off IMPORTSTAR */
import Rvv_types::*;

// One physical FP32 FMA pipeline (five-cycle response for the ISA operations) next to the lane's
// FP32 DIV/SQRT unit (Common_fp32DivSqrt, a HardFloat digit-recurrence divider that does not use
// the FMA). The two have independent datapaths:
//   - an architectural FMA-family operation is accepted in every cycle, also while a DIV/SQRT is in
//     progress or its result is held (as FPnew's per-operation-group ready in Snitch);
//   - a DIV/SQRT request is accepted when the unit is idle and its result register is empty or is
//     being taken in the same cycle (o_iter_ready, the structural hazard only);
//   - the DIV/SQRT result (HardFloat's one-cycle outValid pulse) is registered and held until the
//     consumer takes it (o_iter_valid && i_iter_ready), so it cannot be lost when it meets an FMA
//     completion. Arbitration between the two result streams, and any completion order the core
//     needs, belong to the consumer; o_fma_busy tells it whether older FMA operations are still in
//     the pipeline.
module Rvv_fpSharedFma #(
    parameter bit TININESS_AFTER_ROUNDING = Common_fp_config::COMMON_FP_IEEE_FMA,
    parameter bit STRICT_IEEE = Common_fp_config::COMMON_FP_IEEE_FMA
) (
    input  logic i_clk,
    input  logic i_rst,

    input  logic                         i_arch_valid,
    input  logic [31:0]                  i_arch_a,
    input  logic [31:0]                  i_arch_b,
    input  logic [31:0]                  i_arch_c,
    input  logic [RVV_FP_OP_W-1:0]       i_arch_op,
    input  logic [2:0]                   i_arch_rm,

    input  logic                         i_iter_valid,
    input  logic                         i_iter_sqrt,
    input  logic [31:0]                  i_iter_lhs,
    input  logic [31:0]                  i_iter_rhs,
    input  logic [2:0]                   i_iter_rm,

    output logic                         o_iter_ready,
    output logic                         o_busy,
    output logic                         o_fma_busy,
    output logic                         o_arch_valid,
    output logic [31:0]                  o_arch_result,
    output logic [4:0]                   o_arch_fflags,
    output logic                         o_iter_valid,
    input  logic                         i_iter_ready,
    output logic [31:0]                  o_iter_result,
    output logic [4:0]                   o_iter_fflags
);

    localparam int unsigned FMA_STAGES = Common_fp_config::COMMON_FMA_STAGES;

    logic        div_req_ready;
    logic        div_busy;
    logic        div_rsp_valid;
    logic [31:0] div_rsp_result;
    logic [4:0]  div_rsp_fflags;

    logic        fma_in_valid;
    logic [31:0] fma_in_a;
    logic [31:0] fma_in_b;
    logic [31:0] fma_in_c;
    logic [RVV_FP_OP_W-1:0] fma_in_op;
    logic [2:0]  fma_in_rm;

    // Architectural operations in flight, advancing with the registered FMA stages.
    logic [FMA_STAGES-1:0] arch_inflight_q;
    logic                  div_pending_q;
    logic [31:0]           div_pending_result_q;
    logic [4:0]            div_pending_fflags_q;
    logic                  div_take;

    assign div_take = div_pending_q && i_iter_ready;
    assign o_iter_ready = div_req_ready && !div_rsp_valid && (!div_pending_q || i_iter_ready);
    assign o_busy = div_busy || div_rsp_valid || div_pending_q;
    assign o_fma_busy = |arch_inflight_q;

    // Operands are isolated (zero) in cycles without an FMA operation.
    always_comb begin
        fma_in_valid = 1'b0;
        fma_in_a = 32'b0;
        fma_in_b = 32'b0;
        fma_in_c = 32'b0;
        fma_in_op = RVV_FP_OP_FMADD;
        fma_in_rm = RVV_RM_RNE;

        if (i_arch_valid) begin
            fma_in_valid = 1'b1;
            fma_in_a = i_arch_a;
            fma_in_b = i_arch_b;
            fma_in_c = i_arch_c;
            fma_in_op = i_arch_op;
            fma_in_rm = i_arch_rm;
        end
    end

    Rvv_fpFma #(
        .PIPE_STAGES(FMA_STAGES),
        .TININESS_AFTER_ROUNDING(TININESS_AFTER_ROUNDING),
        .STRICT_IEEE(STRICT_IEEE)
    ) u_shared_fma (
        .i_clk   (i_clk),
        .i_rst   (i_rst),
        .i_valid (fma_in_valid),
        .i_a     (fma_in_a),
        .i_b     (fma_in_b),
        .i_c     (fma_in_c),
        .i_fp_op (fma_in_op),
        .i_rm    (fma_in_rm),
        .o_valid (o_arch_valid),
        .o_result(o_arch_result),
        .o_fflags(o_arch_fflags)
    );

    Common_fp32DivSqrt #(.TININESS_AFTER_ROUNDING(TININESS_AFTER_ROUNDING)) u_divsqrt (
        .i_clk      (i_clk),
        .i_rst      (i_rst),
        .i_req_valid(i_iter_valid && o_iter_ready),
        .o_req_ready(div_req_ready),
        .i_req_sqrt (i_iter_sqrt),
        .i_lhs      (i_iter_lhs),
        .i_rhs      (i_iter_rhs),
        .i_rm       (i_iter_rm),
        .o_busy     (div_busy),
        .o_rsp_valid(div_rsp_valid),
        .o_result   (div_rsp_result),
        .o_fflags   (div_rsp_fflags)
    );

    assign o_iter_valid = div_pending_q;
    assign o_iter_result = div_pending_result_q;
    assign o_iter_fflags = div_pending_fflags_q;

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            arch_inflight_q <= '0;
            div_pending_q <= 1'b0;
            div_pending_result_q <= 32'b0;
            div_pending_fflags_q <= 5'b0;
        end else begin
            arch_inflight_q <= {arch_inflight_q[FMA_STAGES-2:0], fma_in_valid};

            if (div_rsp_valid) begin
                div_pending_q <= 1'b1;
                div_pending_result_q <= div_rsp_result;
                div_pending_fflags_q <= div_rsp_fflags;
            end else if (div_take) begin
                div_pending_q <= 1'b0;
            end
`ifndef SYNTHESIS
            // A request is accepted only with an empty (or emptying) result register.
            if (div_rsp_valid && div_pending_q && !div_take)
                $fatal(1, "Rvv_fpSharedFma: DIV/SQRT result before the held one was taken");
`endif
        end
    end

endmodule
/* verilator lint_on IMPORTSTAR */
/* verilator lint_on DECLFILENAME */
