// Combinational IEEE binary32 FMA: one HardFloat mulAddRecFN block followed by PIPE_STAGES
// output registers (not internally pipelined). Since 2026-11-09 no core instantiates it; the
// FP32 FMA of every core is the pipelined Common_fpFmaIeeePipe (CommonFpFma.sv), which must
// stay bit-exact with this module in values and flags (tests/rtl/fp32_fma_ieee_pipe_tb.sv).
// It also serves as the combinational point of the unit-level area/timing comparison.
// Native binary32 HardFloat rounding avoids binary64 intermediate double rounding.
module Common_fpFmaIeee #(
    parameter int unsigned PIPE_STAGES = 4,
    parameter bit ENABLE_FFLAGS = 1'b1,
    // HardFloat control bit: tininess after (1, RISC-V) or before (0) rounding.
    parameter bit TININESS_AFTER_ROUNDING = 1'b1
) (
    input logic i_clk,i_rst,i_valid,
    input logic [31:0] i_a,i_b,i_c,
    input logic [Common_fp_types::FP_OP_W-1:0] i_fp_op,
    input logic [2:0] i_rm,
    output logic o_early_valid,
    output logic [31:0] o_early_result,
    output logic o_valid,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);
    import Common_fp_types::*;
    logic [31:0] lhs,rhs,addend,result;
    logic [32:0] lhs_rec,rhs_rec,addend_rec,result_rec;
    logic [1:0] operation;
    logic [4:0] flags;
    logic [PIPE_STAGES-1:0] valid_q;
    logic [31:0] result_q [PIPE_STAGES];
    logic [4:0] flags_q [PIPE_STAGES];

    initial begin
        if(PIPE_STAGES!=4 && PIPE_STAGES!=5)
            $error("Common_fpFmaIeee supports PIPE_STAGES=4 or 5 only");
    end
    always_comb begin
        lhs=i_a; rhs=i_b; addend=i_c; operation=0;
        case(i_fp_op)
            FP_OP_FADD: begin lhs=32'h3f800000; rhs=i_a; addend=i_b; end
            FP_OP_FSUB: begin lhs=32'h3f800000; rhs=i_a; addend=i_b; operation=1; end
            // Same-sign zero addend preserves the multiplication's signed zero.
            FP_OP_FMUL: addend={i_a[31]^i_b[31],31'b0};
            FP_OP_FMSUB: operation=1;
            FP_OP_FNMSUB: operation=2;
            FP_OP_FNMADD: operation=3;
            default: begin end
        endcase
    end
    fNToRecFN #(8,24) rec_lhs(.in(lhs),.out(lhs_rec));
    fNToRecFN #(8,24) rec_rhs(.in(rhs),.out(rhs_rec));
    fNToRecFN #(8,24) rec_addend(.in(addend),.out(addend_rec));
    mulAddRecFN #(8,24) arithmetic (
        .control(TININESS_AFTER_ROUNDING),.op(operation),.a(lhs_rec),.b(rhs_rec),.c(addend_rec),
        .roundingMode(i_rm),.out(result_rec),.exceptionFlags(flags));
    recFNToFN #(8,24) unpack(.in(result_rec),.out(result));

    always_ff @(posedge i_clk or negedge i_rst) begin
        if(!i_rst) begin
            valid_q<='0;
            for(int stage=0;stage<PIPE_STAGES;stage++) begin
                result_q[stage]<='0;
                flags_q[stage]<='0;
            end
        end else begin
            valid_q[0]<=i_valid && i_fp_op!=FP_OP_INVALID;
            result_q[0]<=result;
            flags_q[0]<=(ENABLE_FFLAGS && i_valid && i_fp_op!=FP_OP_INVALID) ? flags:5'b0;
            for(int stage=1;stage<PIPE_STAGES;stage++) begin
                valid_q[stage]<=valid_q[stage-1];
                result_q[stage]<=result_q[stage-1];
                flags_q[stage]<=flags_q[stage-1];
            end
        end
    end
    assign o_early_valid=valid_q[PIPE_STAGES-2];
    assign o_early_result=result_q[PIPE_STAGES-2];
    assign o_valid=valid_q[PIPE_STAGES-1];
    assign o_result=result_q[PIPE_STAGES-1];
    assign o_fflags=flags_q[PIPE_STAGES-1];
endmodule
