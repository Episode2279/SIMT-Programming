/* verilator lint_off DECLFILENAME */
// Four elastic arithmetic stages and exactly four group slots, independent of
// resident warp count. Inactive lane flags are not architecturally accumulated.
module Gpu_fpConvertBackend #(
    parameter int LANES = 4,
    parameter int SLICES = 1,
    parameter int SLICE_W = (SLICES > 1) ? $clog2(SLICES) : 1
) (
    input logic i_clk, i_rst_n, i_req_valid,
    output logic o_req_ready,
    input logic [SLICE_W-1:0] i_warp,
    input logic [4:0] i_rd,
    input logic [LANES-1:0] i_mask,
    input logic i_to_fp, i_signed,
    input logic [2:0] i_rm,
    input logic [LANES*3-1:0] i_lane_rm,
    input logic [LANES*32-1:0] i_values,
    output logic o_rsp_valid,
    input logic i_rsp_ready,
    output logic [SLICE_W-1:0] o_warp,
    output logic [4:0] o_rd,
    output logic [LANES-1:0] o_mask,
    output logic o_to_fp,
    output logic [LANES*32-1:0] o_results,
    output logic [LANES*5-1:0] o_fflags,
    output logic o_busy
);
    localparam int TAG_W = SLICE_W + 5 + LANES + 1;
    logic [LANES-1:0] ready, valid;
    logic [TAG_W-1:0] result_tag;
    logic [2:0] outstanding_q;
    wire accept = i_req_valid && o_req_ready;
    wire complete = o_rsp_valid && i_rsp_ready;
    assign o_req_ready = &ready;
    assign o_rsp_valid = &valid;
    assign {o_warp, o_rd, o_mask, o_to_fp} = result_tag;
    assign o_busy = outstanding_q != 0;
    for (genvar lane = 0; lane < LANES; lane++) begin : g_lane
        localparam int LANE_TAG_W = (lane == 0) ? TAG_W : 1;
        logic [4:0] flags;
        logic [LANE_TAG_W-1:0] lane_tag;
        Common_fpConvertPipe #(.TAG_W(LANE_TAG_W)) u_convert (
            .i_clk(i_clk), .i_rst(i_rst_n), .i_valid(accept),
            .i_value(i_values[lane*32 +: 32]), .i_to_fp(i_to_fp),
            .i_signed(i_signed), .i_rm(Common_fp_config::COMMON_FP_SEMANTICS==2 ?
                i_lane_rm[lane*3 +: 3] : i_rm),
            .i_tag(LANE_TAG_W'({i_warp, i_rd, i_mask, i_to_fp})),
            .i_rsp_ready(i_rsp_ready), .o_req_ready(ready[lane]),
            .o_valid(valid[lane]), .o_result(o_results[lane*32 +: 32]),
            .o_fflags(flags), .o_tag(lane_tag)
        );
        // Only lane zero needs a completion owner. Hierarchical references are
        // deliberately avoided: connect the tag through a lane-local wire.
        assign o_fflags[lane*5 +: 5] = o_mask[lane] ? flags : 5'b0;
        if (lane == 0) assign result_tag = lane_tag;
    end
    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) outstanding_q <= 0;
        else outstanding_q <= outstanding_q + 3'(accept) - 3'(complete);
    end
endmodule
