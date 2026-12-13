/* verilator lint_off DECLFILENAME */
// Two scalar max comparators, independent of resident thread count. The
// sequential controller performs four-lane shuffle-down/compare steps, writes
// one partial per software warp into a block-local shared scratch, then reuses
// the SAME datapath to combine scratch entries. This is not an N-wide tree,
// a general SHFL ISA, or a general load/store-addressable shared-memory bank.
module Common_fpMaxPair (
    input logic [31:0] i_a, i_b,
    output logic [31:0] o_result,
    output logic o_nv
);
    import Common_fp_types::*;
    assign o_result = fp_maximum_number(i_a, i_b);
    assign o_nv = fp_is_snan(i_a) || fp_is_snan(i_b);
endmodule

module Common_fpGroupMax #(
    parameter int THREADS = 8,
    parameter int GROUPS = (THREADS+3)/4,
    parameter int INDEX_W = (GROUPS > 1) ? $clog2(GROUPS+1) : 1
) (
    input logic i_clk, i_rst_n,
    input logic i_valid,
    output logic o_ready,
    // Caller owns the operand snapshot and holds it until the response.
    input logic [THREADS*32-1:0] i_values,
    input logic [THREADS-1:0] i_active,
    output logic o_valid,
    input logic i_ready,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);
    typedef enum logic [2:0] {IDLE, LOAD, PAIRS, MERGE, STORE, RESPONSE} state_t;
    state_t state_q;
    logic scratch_phase_q;
    logic [INDEX_W-1:0] group_q, count_q;
    logic [31:0] lane_q [0:3];
    logic [31:0] partial_q [0:GROUPS-1];
    logic [31:0] pair0, pair1;
    logic nv0, nv1, nv_q;
    Common_fpMaxPair u_pair0 (
        .i_a(lane_q[0]), .i_b(state_q == MERGE ? lane_q[2] : lane_q[1]),
        .o_result(pair0), .o_nv(nv0));
    Common_fpMaxPair u_pair1 (
        .i_a(lane_q[2]), .i_b(lane_q[3]), .o_result(pair1), .o_nv(nv1));
    assign o_ready = state_q == IDLE;
    assign o_valid = state_q == RESPONSE;
    assign o_result = lane_q[0];
    assign o_fflags = {nv_q,4'b0};
    initial begin
        if (THREADS < 1 || THREADS > 128) $fatal(1,"group max supports 1..128 threads");
    end
    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            state_q <= IDLE; scratch_phase_q <= 0;
            group_q <= 0; count_q <= 0; nv_q <= 0;
            for (int k=0;k<4;k++) lane_q[k] <= 32'h7fc00000;
            for (int k=0;k<GROUPS;k++) partial_q[k] <= 32'h7fc00000;
        end else case (state_q)
            IDLE: if (i_valid) begin
                group_q <= 0; count_q <= INDEX_W'(GROUPS);
                scratch_phase_q <= 0; nv_q <= 0; state_q <= LOAD;
            end
            LOAD: begin
                for (int k=0;k<4;k++) begin
                    // qNaN is the identity for maximumNumber; unlike -Inf it
                    // preserves the canonical-NaN result of an all-NaN group.
                    lane_q[k] <= 32'h7fc00000;
                    if (!scratch_phase_q) begin
                        if (int'(group_q)*4+k < THREADS)
                            if (i_active[int'(group_q)*4+k])
                                lane_q[k] <= i_values[(int'(group_q)*4+k)*32+:32];
                    end else if (int'(group_q)*4+k < int'(count_q))
                        lane_q[k] <= partial_q[int'(group_q)*4+k];
                end
                state_q <= PAIRS;
            end
            PAIRS: begin
                // Shuffle distance one, then distance two on the next cycle.
                lane_q[0] <= pair0; lane_q[2] <= pair1;
                nv_q <= nv_q | nv0 | nv1; state_q <= MERGE;
            end
            MERGE: begin
                lane_q[0] <= pair0; nv_q <= nv_q | nv0; state_q <= STORE;
            end
            STORE: begin
                partial_q[int'(group_q)] <= lane_q[0];
                if (!scratch_phase_q) begin
                    if (int'(group_q)+1 == GROUPS) begin
                        // Hardware phase boundary: every warp partial is now
                        // stored. No flag polling or global LSU transaction.
                        group_q <= 0; scratch_phase_q <= 1;
                        state_q <= GROUPS == 1 ? RESPONSE : LOAD;
                    end else begin group_q <= group_q+1'b1; state_q <= LOAD; end
                end else if (int'(count_q) <= 4) state_q <= RESPONSE;
                else if ((int'(group_q)+1)*4 >= int'(count_q)) begin
                    count_q <= INDEX_W'((int'(count_q)+3)/4);
                    group_q <= 0; state_q <= LOAD;
                end else begin group_q <= group_q+1'b1; state_q <= LOAD; end
            end
            RESPONSE: if (i_ready) state_q <= IDLE;
            default: state_q <= IDLE;
        endcase
    end
endmodule
