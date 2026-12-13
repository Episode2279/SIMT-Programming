/* verilator lint_off DECLFILENAME */
// One outstanding reduction context. The tree is private; ordered/seed adds
// use an external FMA service. No multiplier/adder is instantiated for that
// service here. Registered responses only: never feed back an early-result tap.
// A reduction without an active lane performs no operation: it returns the seed
// unchanged (a NaN payload included) with no flag, as for vl = 0 or an all-masked
// beat. The unordered sequence keeps its state sequence, so its latency does not
// depend on the lane mask; the ordered sequence already skips inactive lanes.
module Common_fpReductionSequencer #(
    parameter int unsigned LANES = 4,
    parameter int unsigned PIPE_STAGES = 5,
    parameter int unsigned TAG_W = 2
) (
    input logic i_clk, i_rst_n,
    input logic i_req_valid,
    output logic o_req_ready,
    input logic i_ordered, i_dot,
    input logic [TAG_W-1:0] i_tag,
    input logic [31:0] i_seed,
    input logic [LANES*32-1:0] i_lanes,
    input logic [LANES-1:0] i_active,
    input logic [2:0] i_rm,
    // The caller owns dot-product lane issue and its completion tag.
    input logic i_products_valid,
    input logic [LANES*32-1:0] i_products,
    output logic o_add_valid,
    input logic i_add_ready,
    output logic [31:0] o_add_a, o_add_b,
    output logic [2:0] o_add_rm,
    input logic i_add_rsp_valid,
    input logic [31:0] i_add_result,
    input logic [4:0] i_add_fflags,
    output logic o_rsp_valid,
    input logic i_rsp_ready,
    output logic [TAG_W-1:0] o_rsp_tag,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags,
    output logic o_busy
);
    localparam int INDEX_W = $clog2(LANES + 1);
    localparam bit ALIGNED = Common_fp_config::COMMON_FP_SEMANTICS == 1;
    typedef enum logic [3:0] {
        IDLE, ORDER_SELECT, ORDER_ISSUE, ORDER_WAIT, DOT_WAIT,
        TREE_LAUNCH, TREE_WAIT, SEED_ISSUE, SEED_WAIT, RESPONSE
    } state_t;
    state_t state_q;
    logic [TAG_W-1:0] tag_q;
    logic [LANES*32-1:0] data_q;
    logic [LANES-1:0] active_q;
    logic [INDEX_W-1:0] index_q;
    logic [31:0] seed_q, accum_q;
    logic [2:0] rm_q;
    logic [4:0] flags_q;
    logic empty_q;                    // unordered, not a dot product, and no active lane
    logic tree_valid;
    logic [31:0] tree_result;
    logic [4:0] tree_flags;

    assign o_req_ready = state_q == IDLE;
    assign o_busy = state_q != IDLE;
    assign o_rsp_valid = state_q == RESPONSE;
    assign o_rsp_tag = tag_q;
    assign o_result = accum_q;
    assign o_fflags = flags_q;
    assign o_add_valid = (state_q == ORDER_ISSUE) || (state_q == SEED_ISSUE);
    assign o_add_a = accum_q;
    // ORDER: seed/accumulator + lane. SEED: tree result + scalar seed.
    assign o_add_b = state_q == SEED_ISSUE ? seed_q : data_q[int'(index_q)*32 +: 32];
    assign o_add_rm = rm_q;

    Common_fpTreeReducePipe #(.LANES(LANES), .PIPE_STAGES(PIPE_STAGES),
        .ENABLE_FFLAGS(!ALIGNED)) u_tree (
        .i_clk(i_clk), .i_rst_n(i_rst_n), .i_valid(state_q == TREE_LAUNCH),
        .i_rm(rm_q), .i_values(data_q), .i_active(active_q),
        .o_valid(tree_valid), .o_result(tree_result), .o_fflags(tree_flags)
    );

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            state_q <= IDLE;
            tag_q <= '0; data_q <= '0; active_q <= '0; index_q <= '0;
            seed_q <= '0; accum_q <= '0; rm_q <= '0; flags_q <= '0; empty_q <= 1'b0;
        end else begin
            case (state_q)
                IDLE: if (i_req_valid) begin
                    tag_q <= i_tag;
                    data_q <= i_lanes;
                    active_q <= i_active;
                    seed_q <= i_dot ? 32'b0 : i_seed;
                    accum_q <= i_seed;
                    index_q <= '0;
                    rm_q <= ALIGNED ? 3'b0 : i_rm;
                    flags_q <= '0;
                    empty_q <= !i_ordered && !i_dot && !(|i_active);
                    state_q <= i_ordered ? ORDER_SELECT : (i_dot ? DOT_WAIT : TREE_LAUNCH);
                end
                ORDER_SELECT: begin
                    if (int'(index_q) == LANES) state_q <= RESPONSE;
                    else if (!active_q[index_q[$clog2(LANES)-1:0]]) index_q <= index_q + 1'b1;
                    else state_q <= ORDER_ISSUE;
                end
                ORDER_ISSUE: if (i_add_ready) state_q <= ORDER_WAIT;
                ORDER_WAIT: if (i_add_rsp_valid) begin
                    accum_q <= i_add_result;
                    flags_q <= flags_q | (ALIGNED ? 5'b0 : i_add_fflags);
                    index_q <= index_q + 1'b1;
                    state_q <= ORDER_SELECT;
                end
                DOT_WAIT: if (i_products_valid) begin
                    data_q <= i_products;
                    // Preserve the custom VFDOT4's existing tree/seed flag policy.
                    state_q <= TREE_LAUNCH;
                end
                TREE_LAUNCH: state_q <= TREE_WAIT;
                TREE_WAIT: if (tree_valid) begin
                    accum_q <= tree_result;
                    flags_q <= tree_flags;
                    state_q <= SEED_ISSUE;
                end
                SEED_ISSUE: if (i_add_ready) state_q <= SEED_WAIT;
                SEED_WAIT: if (i_add_rsp_valid) begin
                    accum_q <= empty_q ? seed_q : i_add_result;
                    flags_q <= empty_q ? 5'b0 : (flags_q | (ALIGNED ? 5'b0 : i_add_fflags));
                    state_q <= RESPONSE;
                end
                RESPONSE: if (i_rsp_ready) state_q <= IDLE;
                default: state_q <= IDLE;
            endcase
        end
    end
`ifndef SYNTHESIS
    always @(posedge i_clk or negedge i_rst_n) if (i_rst_n) begin
        if (i_req_valid && o_req_ready) assert (!(i_ordered && i_dot));
        if (i_add_rsp_valid) assert (state_q == ORDER_WAIT || state_q == SEED_WAIT);
        if (i_products_valid) assert (state_q == DOT_WAIT);
    end
`endif
endmodule
