/* verilator lint_off DECLFILENAME */
import Rvv_types::*;
// Warp-local arithmetic adapter; collective/barrier state remains GPU-specific.
module Gpu_fpTreeReducePipe #(
    parameter int unsigned LANES = 4, PIPE_STAGES = Common_fp_config::COMMON_FMA_STAGES
) (
    input logic i_clk, i_rst_n, i_valid,
    input logic [LANES*32-1:0] i_values,
    input logic [LANES-1:0] i_active,
    output logic o_valid,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);
    // The custom collectives round to nearest-even by encoding (i_rm) and raise flags under the
    // FP-semantics switch of every other FP unit (Rvv_fpFma: none only in ALIGNED_RNE_NOFLAGS).
    Common_fpTreeReducePipe #(.LANES(LANES), .PIPE_STAGES(PIPE_STAGES),
        .ENABLE_FFLAGS(Common_fp_config::COMMON_FP_SEMANTICS != 1)) u_common (
        .i_clk(i_clk), .i_rst_n(i_rst_n), .i_valid(i_valid),
        .i_values(i_values), .i_active(i_active), .i_rm(3'b0),
        .o_valid(o_valid), .o_result(o_result), .o_fflags(o_fflags)
    );
endmodule

// One-generation SIMT barrier and hierarchical FP32 sum-reduction unit.
//
// Arriving PC groups are blocked lane-by-lane so divergent sibling groups can
// reach the same collective independently. A generation completes when every
// live lane has arrived: at the arrival of the last one, or, without an
// arrival, when the lanes it still waited for have halted. Reduction first sends the
// participating warps through one shared TREE_LANES-wide tree, TREE_LANES/LANES adjacent warps
// per launch, and writes the partial sums in launch order. The same physical tree then merges
// exactly the written partials, TREE_LANES at a time and level by level, until one value
// remains: one partial is the sum itself. A slot that no launch wrote never enters a merge, so
// the sum of the participants alone is returned (an all -0.0 sum stays -0.0) and the number of
// merge passes follows the number of launches, not SLICES. This mirrors the warp-local +
// shared-partial organization of commercial GPUs and avoids a SLICES*LANES-wide FP tree.
// The sum and the max round to nearest-even by encoding; the flags of every add (or of the
// max) of the generation are returned with the response, which the core accrues into the
// fflags of every recipient lane.
module Gpu_collectiveUnit #(
    parameter int unsigned LANES    = 4,
    // Warp width and physical reduction-tree width are separate dimensions.
    // The legacy P4 tree is unchanged; wide clusters budget P-1 add nodes.
    parameter int unsigned TREE_LANES = LANES,
    parameter int unsigned SLICES    = 1,
    parameter int unsigned SLICE_W   = (SLICES > 1) ? $clog2(SLICES) : 1,
    parameter int unsigned REG_ADDR = 5
) (
    input  logic                         i_clk,
    input  logic                         i_rst_n,
    input  logic [SLICES*LANES-1:0]       i_live_lanes,

    input  logic                         i_req_valid,
    output logic                         o_req_ready,
    input  logic                         i_req_reduce,
    input  logic                         i_req_max,
    input  logic [SLICE_W-1:0]            i_req_warp,
    input  logic [REG_ADDR-1:0]          i_req_rd,
    input  logic [LANES-1:0]             i_req_mask,
    input  logic [LANES*32-1:0]          i_req_values,

    output logic [SLICES*LANES-1:0]       o_blocked_lanes,
    output logic                         o_rsp_valid,
    input  logic                         i_rsp_ready,
    output logic                         o_rsp_reduce,
    output logic [SLICE_W-1:0]            o_rsp_warp,
    output logic [REG_ADDR-1:0]          o_rsp_rd,
    output logic [LANES-1:0]             o_rsp_mask,
    output logic [31:0]                  o_rsp_result,
    output logic [4:0]                   o_rsp_fflags,
    output logic                         o_busy,
    output logic                         o_barrier_wait,
    // A generation is processing or responding (busy outside its collection phase). While it only
    // collects arrivals it waits for lanes that may still have to execute other instructions first.
    output logic                         o_processing
);
    localparam int unsigned TOTAL_LANES = SLICES * LANES;
    localparam int unsigned TREE_LATENCY = Common_fp_config::COMMON_FMA_STAGES * $clog2(TREE_LANES);
    localparam int unsigned WARPS_PER_TREE = TREE_LANES / LANES;

    typedef enum logic [2:0] {
        COLL_COLLECT       = 3'd0,
        COLL_WARP_REDUCE   = 3'd1,
        COLL_GLOBAL_LAUNCH = 3'd2,
        COLL_GLOBAL_WAIT   = 3'd3,
        COLL_RESPOND       = 3'd4,
        COLL_MAX_LAUNCH    = 3'd5,
        COLL_MAX_WAIT      = 3'd6
    } coll_state_t;

    coll_state_t state_q;
    logic generation_active_q;
    logic generation_reduce_q;
    logic generation_max_q;
    logic max_valid, max_ready;
    logic [31:0] max_result;
    logic [4:0] max_fflags;
    logic [TOTAL_LANES-1:0] arrived_q;
    logic [TOTAL_LANES*32-1:0] values_q;
    logic [REG_ADDR-1:0] rd_q [0:SLICES-1];
    logic [LANES-1:0] participant_mask_q [0:SLICES-1];
    logic [SLICES-1:0] participant_warps_q;
    logic [SLICES-1:0] pending_reduce_warps_q;
    logic [SLICES-1:0] partial_valid_q;
    logic [31:0] partial_sum_q [0:SLICES-1];
    logic [4:0] local_fflags_q;
    logic [SLICES-1:0] pending_rsp_warps_q;
    logic [31:0] reduction_result_q;
    logic [4:0] reduction_fflags_q;
    // The warp-level results written so far, in launch order (partial_sum_q[0..partial_count_q-1]).
    logic [SLICE_W:0] partial_count_q;
    // Reuse the same tree across batches and levels while more than one value remains.
    // Partial results compact in place; a result only overwrites consumed input.
    logic [SLICE_W:0] merge_count_q, merge_base_q;

    logic req_fire;
    logic [TOTAL_LANES-1:0] req_global_mask;
    logic [TOTAL_LANES-1:0] arrived_next_c;
    logic [TOTAL_LANES*32-1:0] values_next_c;
    // The generation completes on this edge (complete_c): every live lane has arrived, counting this cycle's
    // arrival (arrived_c). Without an arrival this happens when the lanes the collecting generation still
    // waited for have halted (halts and illegal instructions do not wait for a collecting generation,
    // GpuCore.sv). complete_reduce_c/complete_max_c: the kind of the completing generation.
    logic [TOTAL_LANES-1:0] arrived_c;
    logic complete_c, complete_reduce_c, complete_max_c;
    logic [SLICES-1:0] participant_warps_c;

    logic selected_reduce_valid;
    logic [SLICE_W-1:0] selected_reduce_warp;
    logic warp_reduce_launch;
    logic global_reduce_launch;
    logic tree_launch;
    logic [TREE_LANES*32-1:0] tree_values_c;
    logic [TREE_LANES-1:0] tree_active_c;
    logic tree_valid;
    logic [31:0] tree_result;
    logic [4:0] tree_fflags;
    logic tree_tag_valid_q [0:TREE_LATENCY-1];
    logic tree_tag_global_q [0:TREE_LATENCY-1];
    logic [SLICE_W-1:0] tree_tag_warp_q [0:TREE_LATENCY-1];
    logic [SLICES-1:0] partial_valid_next_c;

    logic rsp_fire;
    logic selected_rsp_valid;
    logic [SLICE_W-1:0] selected_rsp_warp;

    initial begin
        if ((LANES < 2) || ((LANES & (LANES - 1)) != 0) ||
            (SLICES == 0) || TREE_LANES < LANES ||
            ((TREE_LANES & (TREE_LANES-1)) != 0)) begin
            $error("Gpu_collectiveUnit requires power-of-two LANES and positive SLICES");
        end
    end

    always_comb begin
        req_global_mask = '0;
        req_global_mask[(int'(i_req_warp) * LANES) +: LANES] = i_req_mask;
        arrived_next_c = arrived_q | req_global_mask;
        values_next_c = values_q;
        for (int lane = 0; lane < LANES; lane++) begin
            if (i_req_mask[lane]) begin
                values_next_c[((int'(i_req_warp) * LANES + lane) * 32) +: 32] =
                    i_req_values[(lane * 32) +: 32];
            end
        end
    end

    assign o_req_ready = (state_q == COLL_COLLECT) &&
        (!generation_active_q || (generation_reduce_q == i_req_reduce)) &&
        (!generation_active_q || (generation_max_q == i_req_max)) &&
        ((req_global_mask & arrived_q) == '0);
    assign req_fire = i_req_valid && o_req_ready;
    assign o_barrier_wait = generation_active_q && !generation_reduce_q &&
        (state_q == COLL_COLLECT);
    assign arrived_c = req_fire ? arrived_next_c : arrived_q;
    assign complete_c = (req_fire || (generation_active_q && (state_q == COLL_COLLECT))) &&
        ((arrived_c & i_live_lanes) == i_live_lanes) && (i_live_lanes != '0);
    assign complete_reduce_c = req_fire ? i_req_reduce : generation_reduce_q;
    assign complete_max_c = req_fire ? i_req_max : generation_max_q;

    always_comb begin
        participant_warps_c = '0;
        for (int warp = 0; warp < SLICES; warp++) begin
            participant_warps_c[warp] =
                |arrived_c[(warp * LANES) +: LANES];
        end
    end

    always_comb begin
        selected_reduce_valid = 1'b0;
        selected_reduce_warp = '0;
        for (int warp = 0; warp < SLICES; warp++) begin
            if (!selected_reduce_valid && pending_reduce_warps_q[warp]) begin
                selected_reduce_valid = 1'b1;
                selected_reduce_warp = SLICE_W'(warp);
            end
        end
    end

    assign warp_reduce_launch =
        (state_q == COLL_WARP_REDUCE) && selected_reduce_valid;
    assign global_reduce_launch = (state_q == COLL_GLOBAL_LAUNCH);
    assign tree_launch = warp_reduce_launch || global_reduce_launch;

    always_comb begin
        tree_values_c = '0;
        tree_active_c = '0;
        if (global_reduce_launch) begin
            for (int lane = 0; lane < TREE_LANES; lane++) begin
                if ((int'(merge_base_q) + lane) < int'(merge_count_q)) begin
                    tree_values_c[(lane * 32) +: 32] = partial_sum_q[int'(merge_base_q) + lane];
                    tree_active_c[lane] = 1'b1;
                end
            end
        end else begin
            // A P-wide cluster combines up to P/4 adjacent warp groups per
            // launch, genuinely using all P input slots. Do not pad every
            // launch to P with permanent zeros: that would leave the added
            // arithmetic unused and allow synthesis to prune the extra nodes.
            for (int slot = 0; slot < WARPS_PER_TREE; slot++) begin
                if ((int'(selected_reduce_warp)+slot) < SLICES) begin
                    tree_values_c[slot*LANES*32 +: LANES*32] = values_q[
                        ((int'(selected_reduce_warp)+slot)*LANES*32) +: LANES*32];
                    tree_active_c[slot*LANES +: LANES] = arrived_q[
                        ((int'(selected_reduce_warp)+slot)*LANES) +: LANES];
                end
            end
        end
    end

    // Reuse existing arrival/blocking and operand snapshots. No polling and
    // no SLICES-wide max tree: the common unit has exactly two comparators.
    Common_fpGroupMax #(.THREADS(TOTAL_LANES)) u_group_max (
        .i_clk(i_clk), .i_rst_n(i_rst_n),
        .i_valid(state_q == COLL_MAX_LAUNCH), .o_ready(max_ready),
        .i_values(values_q), .i_active(arrived_q),
        .o_valid(max_valid), .i_ready(state_q == COLL_MAX_WAIT),
        .o_result(max_result), .o_fflags(max_fflags));

    Gpu_fpTreeReducePipe #(
        .LANES      (TREE_LANES),
        .PIPE_STAGES(Common_fp_config::COMMON_FMA_STAGES)
    ) u_shared_reduce_tree (
        .i_clk   (i_clk),
        .i_rst_n (i_rst_n),
        .i_valid (tree_launch),
        .i_values(tree_values_c),
        .i_active(tree_active_c),
        .o_valid (tree_valid),
        .o_result(tree_result),
        .o_fflags(tree_fflags)
    );

    always_comb begin
        partial_valid_next_c = partial_valid_q;
        if (tree_valid && tree_tag_valid_q[TREE_LATENCY - 1] &&
            !tree_tag_global_q[TREE_LATENCY - 1]) begin
            for (int slot=0; slot<WARPS_PER_TREE; slot++)
                if ((int'(tree_tag_warp_q[TREE_LATENCY-1])+slot) < SLICES)
                    partial_valid_next_c[int'(tree_tag_warp_q[TREE_LATENCY-1])+slot] = 1'b1;
        end
    end

    always_comb begin
        selected_rsp_valid = 1'b0;
        selected_rsp_warp = '0;
        for (int warp = 0; warp < SLICES; warp++) begin
            if (!selected_rsp_valid && pending_rsp_warps_q[warp]) begin
                selected_rsp_valid = 1'b1;
                selected_rsp_warp = SLICE_W'(warp);
            end
        end
    end

    assign o_rsp_valid = (state_q == COLL_RESPOND) && selected_rsp_valid;
    assign o_rsp_reduce = generation_reduce_q;
    assign o_rsp_warp = selected_rsp_warp;
    assign o_rsp_rd = rd_q[selected_rsp_warp];
    assign o_rsp_mask = participant_mask_q[selected_rsp_warp];
    assign o_rsp_result = reduction_result_q;
    assign o_rsp_fflags = reduction_fflags_q;
    assign rsp_fire = o_rsp_valid && i_rsp_ready;
    assign o_blocked_lanes = arrived_q;
    assign o_busy = generation_active_q || (state_q != COLL_COLLECT);
    assign o_processing = state_q != COLL_COLLECT;

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            state_q <= COLL_COLLECT;
            generation_active_q <= 1'b0;
            generation_reduce_q <= 1'b0;
            generation_max_q <= 1'b0;
            arrived_q <= '0;
            values_q <= '0;
            participant_warps_q <= '0;
            pending_reduce_warps_q <= '0;
            partial_valid_q <= '0;
            partial_count_q <= '0;
            local_fflags_q <= 5'b0;
            pending_rsp_warps_q <= '0;
            reduction_result_q <= 32'b0;
            reduction_fflags_q <= 5'b0;
            merge_count_q <= '0;
            merge_base_q <= '0;
            for (int warp = 0; warp < SLICES; warp++) begin
                rd_q[warp] <= '0;
                participant_mask_q[warp] <= '0;
                partial_sum_q[warp] <= 32'b0;
            end
            for (int stage = 0; stage < TREE_LATENCY; stage++) begin
                tree_tag_valid_q[stage] <= 1'b0;
                tree_tag_global_q[stage] <= 1'b0;
                tree_tag_warp_q[stage] <= '0;
            end
        end else begin
            tree_tag_valid_q[0] <= tree_launch;
            tree_tag_global_q[0] <= global_reduce_launch;
            tree_tag_warp_q[0] <= selected_reduce_warp;
            for (int stage = 1; stage < TREE_LATENCY; stage++) begin
                tree_tag_valid_q[stage] <= tree_tag_valid_q[stage - 1];
                tree_tag_global_q[stage] <= tree_tag_global_q[stage - 1];
                tree_tag_warp_q[stage] <= tree_tag_warp_q[stage - 1];
            end

            if (req_fire) begin
                generation_active_q <= 1'b1;
                generation_reduce_q <= i_req_reduce;
                generation_max_q <= i_req_max;
                arrived_q <= arrived_next_c;
                values_q <= values_next_c;
                rd_q[i_req_warp] <= i_req_rd;
                participant_mask_q[i_req_warp] <=
                    participant_mask_q[i_req_warp] | i_req_mask;
            end
            if (complete_c) begin
                participant_warps_q <= participant_warps_c;
                pending_rsp_warps_q <= participant_warps_c;
                if (complete_reduce_c && complete_max_c) begin
                    state_q <= COLL_MAX_LAUNCH;
                end else if (complete_reduce_c) begin
                    pending_reduce_warps_q <= participant_warps_c;
                    partial_valid_q <= '0;
                    partial_count_q <= '0;
                    local_fflags_q <= 5'b0;
                    state_q <= COLL_WARP_REDUCE;
                end else begin
                    reduction_result_q <= 32'b0;
                    reduction_fflags_q <= 5'b0;
                    state_q <= COLL_RESPOND;
                end
            end

            if (state_q == COLL_MAX_LAUNCH && max_ready)
                state_q <= COLL_MAX_WAIT;
            if (state_q == COLL_MAX_WAIT && max_valid) begin
                reduction_result_q <= max_result;
                reduction_fflags_q <= max_fflags;
                state_q <= COLL_RESPOND;
            end

            if (warp_reduce_launch) begin
                for (int slot=0; slot<WARPS_PER_TREE; slot++)
                    if ((int'(selected_reduce_warp)+slot) < SLICES)
                        pending_reduce_warps_q[int'(selected_reduce_warp)+slot] <= 1'b0;
            end

            if (tree_valid && tree_tag_valid_q[TREE_LATENCY - 1] &&
                !tree_tag_global_q[TREE_LATENCY - 1]) begin
                // Launch order: the results leave the II=1 tree in the order of their launches.
                partial_sum_q[int'(partial_count_q)] <= tree_result;
                partial_count_q <= partial_count_q + 1'b1;
                partial_valid_q <= partial_valid_next_c;
                local_fflags_q <= local_fflags_q | tree_fflags;
                if ((partial_valid_next_c & participant_warps_q) ==
                    participant_warps_q) begin
                    // The last partial: with no other one written it is the sum; otherwise merge
                    // exactly the partial_count_q + 1 written partials.
                    if (partial_count_q == '0) begin
                        reduction_result_q <= tree_result;
                        reduction_fflags_q <= local_fflags_q | tree_fflags;
                        state_q <= COLL_RESPOND;
                    end else begin
                        merge_count_q <= partial_count_q + 1'b1;
                        merge_base_q <= '0;
                        state_q <= COLL_GLOBAL_LAUNCH;
                    end
                end
            end

            if (state_q == COLL_GLOBAL_LAUNCH) begin
                state_q <= COLL_GLOBAL_WAIT;
            end

            if ((state_q == COLL_GLOBAL_WAIT) && tree_valid &&
                tree_tag_valid_q[TREE_LATENCY - 1] &&
                tree_tag_global_q[TREE_LATENCY - 1]) begin
                local_fflags_q <= local_fflags_q | tree_fflags;
                if (int'(merge_count_q) <= TREE_LANES) begin
                    reduction_result_q <= tree_result;
                    reduction_fflags_q <= local_fflags_q | tree_fflags;
                    state_q <= COLL_RESPOND;
                end else begin
                    partial_sum_q[int'(merge_base_q) / TREE_LANES] <= tree_result;
                    if ((int'(merge_base_q) + TREE_LANES) >= int'(merge_count_q)) begin
                        merge_count_q <= (SLICE_W+1)'((int'(merge_count_q) + TREE_LANES - 1) / TREE_LANES);
                        merge_base_q <= '0;
                    end else begin
                        merge_base_q <= merge_base_q + (SLICE_W+1)'(TREE_LANES);
                    end
                    state_q <= COLL_GLOBAL_LAUNCH;
                end
            end

            if (rsp_fire) begin
                pending_rsp_warps_q[selected_rsp_warp] <= 1'b0;
                arrived_q[(int'(selected_rsp_warp) * LANES) +: LANES] <= '0;
                if ((pending_rsp_warps_q &
                     ~(SLICES'(1) << selected_rsp_warp)) == '0) begin
                    state_q <= COLL_COLLECT;
                    generation_active_q <= 1'b0;
                    generation_reduce_q <= 1'b0;
                    generation_max_q <= 1'b0;
                    arrived_q <= '0;
                    values_q <= '0;
                    participant_warps_q <= '0;
                    pending_reduce_warps_q <= '0;
                    partial_valid_q <= '0;
                    partial_count_q <= '0;
                    local_fflags_q <= 5'b0;
                    pending_rsp_warps_q <= '0;
                    for (int warp = 0; warp < SLICES; warp++) begin
                        rd_q[warp] <= '0;
                        participant_mask_q[warp] <= '0;
                        partial_sum_q[warp] <= 32'b0;
                    end
                end
            end

`ifndef SYNTHESIS
            if (tree_valid != tree_tag_valid_q[TREE_LATENCY - 1]) begin
                $error("Gpu_collectiveUnit reducer metadata latency mismatch");
            end
`endif
        end
    end
endmodule

/* verilator lint_on IMPORTSTAR */
/* verilator lint_on DECLFILENAME */
