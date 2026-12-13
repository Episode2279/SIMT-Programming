/* verilator lint_off DECLFILENAME */
/* verilator lint_off IMPORTSTAR */
import Rvv_types::*;

// Lightweight combinational RV32F helper for operations that do not belong in
// the multi-cycle warp FP backend.  Decoding the architectural funct fields in
// this block avoids consuming more encodings in the compact GPU_FP_OP_W field.
// The result bus is shared by integer and FP destinations; o_write_fp and
// o_write_int tell the core which register file receives it. FCVT.W[U].S and
// FCVT.S.W[U] are only classified here (supported, destination register file);
// their results come from the pipelined Gpu_fpConvertBackend, so o_result and
// o_fflags are zero for them.
module Gpu_fpHelper (
    input  logic [6:0]  i_funct7,
    input  logic [2:0]  i_funct3,
    input  logic [4:0]  i_rs2_field,
    input  logic [31:0] i_fp_rs1,
    input  logic [31:0] i_fp_rs2,
    input  logic [31:0] i_int_rs1,

    output logic        o_supported,
    output logic        o_write_fp,
    output logic        o_write_int,
    output logic [31:0] o_result,
    output logic [4:0]  o_fflags
);

    localparam logic [6:0] F7_FSGNJ    = 7'b0010000;
    localparam logic [6:0] F7_FCMP     = 7'b1010000;
    localparam logic [6:0] F7_FCVT_W_S = 7'b1100000;
    localparam logic [6:0] F7_FCVT_S_W = 7'b1101000;
    localparam logic [6:0] F7_FMV_X_W  = 7'b1110000;
    localparam logic [6:0] F7_FMV_W_X  = 7'b1111000;

    import Common_fp_helper_types::*;
    logic [3:0] helper_op;
    logic [31:0] helper_result;
    logic [4:0] helper_flags;
    Common_fpHelper u_common (
        .i_a(i_funct7==F7_FMV_W_X ? i_int_rs1 : i_fp_rs1),
        .i_b(i_fp_rs2), .i_op(helper_op),
        .o_result(helper_result), .o_fflags(helper_flags));

    always_comb begin
        o_supported = 1'b0;
        o_write_fp = 1'b0;
        o_write_int = 1'b0;
        helper_op = H_NONE;
        o_result = helper_result;
        o_fflags = helper_flags;

        unique case (i_funct7)
            7'b0010100: begin
                if (i_funct3 <= 3'b001) begin
                    o_supported = 1'b1;
                    o_write_fp = 1'b1;
                    helper_op = i_funct3[0] ? H_MAX : H_MIN;
                end
            end
            F7_FSGNJ: begin
                if (i_funct3 <= 3'b010) begin
                    o_supported = 1'b1;
                    o_write_fp = 1'b1;
                    case (i_funct3)
                        0: helper_op=H_SGNJ;
                        1: helper_op=H_SGNJN;
                        default: helper_op=H_SGNJX;
                    endcase
                end
            end

            F7_FCMP: begin
                if (i_funct3 <= 3'b010) begin
                    o_supported = 1'b1;
                    o_write_int = 1'b1;
                    case (i_funct3)
                        0: helper_op=H_LE;
                        1: helper_op=H_LT;
                        default: helper_op=H_EQ;
                    endcase
                end
            end

            F7_FCVT_W_S: begin
                if ((i_rs2_field <= 5'd1) &&
                    ((i_funct3 <= 3'b100) || (i_funct3 == 3'b111))) begin
                    o_supported = 1'b1;
                    o_write_int = 1'b1;
                    o_result = '0;
                    o_fflags = '0;
                end
            end

            F7_FCVT_S_W: begin
                if ((i_rs2_field <= 5'd1) &&
                    ((i_funct3 <= 3'b100) || (i_funct3 == 3'b111))) begin
                    o_supported = 1'b1;
                    o_write_fp = 1'b1;
                    o_result = '0;
                    o_fflags = '0;
                end
            end

            F7_FMV_X_W: begin
                if ((i_rs2_field == 5'd0) && (i_funct3 == 3'b000)) begin
                    o_supported = 1'b1;
                    o_write_int = 1'b1;
                    helper_op = H_MOVE;
                end else if ((i_rs2_field == 5'd0) && (i_funct3 == 3'b001)) begin
                    o_supported = 1'b1;
                    o_write_int = 1'b1;
                    helper_op = H_CLASS;
                end
            end

            F7_FMV_W_X: begin
                if ((i_rs2_field == 5'd0) && (i_funct3 == 3'b000)) begin
                    o_supported = 1'b1;
                    o_write_fp = 1'b1;
                    helper_op = H_MOVE;
                end
            end

            default: begin
            end
        endcase
    end

endmodule
/* verilator lint_on IMPORTSTAR */
/* verilator lint_on DECLFILENAME */
