/* verilator lint_off DECLFILENAME */
/* verilator lint_off IMPORTSTAR */
/* verilator lint_off PINCONNECTEMPTY */
import Rvv_types::*;
// ISA adapter only. Arithmetic implementation and pipeline are shared.
module Rvv_fpFma #(
    parameter int unsigned PIPE_STAGES = 4,
    parameter bit TININESS_AFTER_ROUNDING = Common_fp_config::COMMON_FP_IEEE_FMA,
    parameter bit STRICT_IEEE = Common_fp_config::COMMON_FP_IEEE_FMA
) (
    input logic i_clk, i_rst, i_valid,
    input logic [31:0] i_a, i_b, i_c,
    input logic [RVV_FP_OP_W-1:0] i_fp_op,
    input logic [2:0] i_rm,
    output logic o_valid,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);
    localparam bit ALIGNED_RNE = Common_fp_config::COMMON_FP_SEMANTICS == 1;
    logic [Common_fp_types::FP_OP_W-1:0] common_op;
    always_comb begin
        common_op = Common_fp_types::FP_OP_INVALID;
        case (i_fp_op)
            RVV_FP_OP_FADD: common_op = Common_fp_types::FP_OP_FADD;
            RVV_FP_OP_FSUB: common_op = Common_fp_types::FP_OP_FSUB;
            RVV_FP_OP_FMUL: common_op = Common_fp_types::FP_OP_FMUL;
            RVV_FP_OP_FMADD: common_op = Common_fp_types::FP_OP_FMADD;
            RVV_FP_OP_FMSUB: common_op = Common_fp_types::FP_OP_FMSUB;
            RVV_FP_OP_FNMSUB: common_op = Common_fp_types::FP_OP_FNMSUB;
            RVV_FP_OP_FNMADD: common_op = Common_fp_types::FP_OP_FNMADD;
            default: common_op = Common_fp_types::FP_OP_INVALID;
        endcase
    end
    Common_fpFma #(
        .PIPE_STAGES(PIPE_STAGES), .LEGACY_CARILLON(1'b0),
        .ENABLE_FFLAGS(!ALIGNED_RNE),
        .TININESS_AFTER_ROUNDING(TININESS_AFTER_ROUNDING),
        .STRICT_IEEE(STRICT_IEEE)
    ) u_common (
        .i_clk(i_clk), .i_rst(i_rst), .i_valid(i_valid),
        .i_a(i_a), .i_b(i_b), .i_c(i_c), .i_fp_op(common_op),
        .i_rm(ALIGNED_RNE ? Common_fp_types::FP_RM_RNE : i_rm),
        .o_early_valid(), .o_early_result(),
        .o_valid(o_valid), .o_result(o_result), .o_fflags(o_fflags)
    );
endmodule
