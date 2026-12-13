/* verilator lint_off DECLFILENAME */
module Rvv_fpExpApprox #(
    parameter int unsigned PIPE_STAGES = 5
) (
    input logic i_clk, i_rst, i_valid,
    input logic [31:0] i_x,
    output logic o_valid,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);
    Common_fpExpApprox #(.PIPE_STAGES(PIPE_STAGES)) u_common (
        .i_clk(i_clk), .i_rst(i_rst), .i_valid(i_valid), .i_x(i_x),
        .o_valid(o_valid), .o_result(o_result), .o_fflags(o_fflags)
    );
endmodule
