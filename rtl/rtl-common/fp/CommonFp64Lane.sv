// One physical pipelined FMA and one serial helper/converter (no helper FMA).
// Independent result paths are fairly arbitrated with a held backpressure grant.
module CommonFp64Lane #(parameter int TAG_WIDTH = 8) (
    input logic i_clk, i_rst_n, i_valid,
    output logic o_ready,
    input Common_fp64_types::fp64_op_t i_op,
    input logic [63:0] i_a, i_b, i_c,
    input logic [TAG_WIDTH-1:0] i_tag,
    input logic [2:0] i_rm,
    input logic i_int64, i_signed,
    output logic o_valid,
    input logic i_ready,
    output logic [63:0] o_result,
    output logic [4:0] o_fflags,
    output logic o_illegal,
    output logic [TAG_WIDTH-1:0] o_tag
);
    logic fma_op, select_helper, prefer_helper_q, locked_q, held_helper_q;
    logic [1:0] req_ready, rsp_valid, rsp_ready;
    logic [1:0][63:0] result;
    logic [1:0][4:0] flags;
    logic [1:0] illegal;
    logic [1:0][TAG_WIDTH-1:0] tag;
    assign fma_op = i_op <= Common_fp64_types::FP64_NMADD;
    // Independent of the candidate opcode: cluster arbitration may select its
    // operand only after observing ready. Helpers conservatively stall this
    // lane while occupied; an FMA-only stream still sustains II=1.
    assign o_ready = i_rst_n && (&req_ready);
    CommonFp64FmaPipe #(.TAG_WIDTH(TAG_WIDTH)) fma (
        .i_clk, .i_rst_n, .i_valid(i_valid && o_ready && fma_op), .o_ready(req_ready[0]),
        .i_op, .i_a, .i_b, .i_c, .i_rm, .i_tag,
        .o_valid(rsp_valid[0]), .i_ready(rsp_ready[0]), .o_result(result[0]),
        .o_fflags(flags[0]), .o_illegal(illegal[0]), .o_tag(tag[0]));
    CommonFp64Serial #(.TAG_WIDTH(TAG_WIDTH), .ENABLE_FMA(0),
        .ENABLE_DIVSQRT(0), .ENABLE_HELPERS(1)) helper (
        .i_clk, .i_rst_n, .i_valid(i_valid && o_ready && !fma_op), .o_ready(req_ready[1]),
        .i_op, .i_a, .i_b, .i_c, .i_rm, .i_int64, .i_signed, .i_tag,
        .o_valid(rsp_valid[1]), .i_ready(rsp_ready[1]), .o_result(result[1]),
        .o_fflags(flags[1]), .o_illegal(illegal[1]), .o_tag(tag[1]));
    assign select_helper = locked_q ? held_helper_q :
        (rsp_valid[1] && (!rsp_valid[0] || prefer_helper_q));
    assign o_valid = i_rst_n && rsp_valid[select_helper];
    assign o_result = result[select_helper];
    assign o_fflags = flags[select_helper];
    assign o_illegal = illegal[select_helper];
    assign o_tag = tag[select_helper];
    assign rsp_ready[0] = i_rst_n && !select_helper && i_ready;
    assign rsp_ready[1] = i_rst_n && select_helper && i_ready;
    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin prefer_helper_q <= 0; locked_q <= 0; held_helper_q <= 0; end
        else if (o_valid) begin
            if (i_ready) begin locked_q <= 0; prefer_helper_q <= !select_helper; end
            else begin locked_q <= 1; held_helper_q <= select_helper; end
        end
    end
endmodule
