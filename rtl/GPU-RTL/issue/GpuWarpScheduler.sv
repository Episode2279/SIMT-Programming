/* verilator lint_off DECLFILENAME */

// Scheduler over PC-group leaders: round-robin across warps, and within the selected warp a
// leader lane whose PC defines the group (Gpu_pcGroup). The scheduler advances only when the
// fetch side accepts a group, so valid/mask/PC remain stable under downstream backpressure.
//
// GROUP_POLICY selects the leader within the warp:
//   0: round-robin over the lanes (the next selection starts at a lane outside the group just
//      started);
//   1: min-PC: the runnable lane with the smallest PC (lowest lane on ties). In structured code a
//      join point lies above both sides of an if/else and a loop exit above the loop body, so the
//      group that is behind runs first and the others wait at the join, where the issue mask picks
//      them up again (Gpu_warpIBuffer). Forward-progress guard: a group that is behind can wait for
//      a group that is ahead (a spin on a flag the other group sets), which min-PC alone never
//      schedules. After MINPC_GUARD consecutive min-PC selections of a diverged warp (a group that
//      is not all runnable lanes), the next selection of that warp takes the round-robin leader.
//      MINPC_GUARD = 0 disables the guard.
module Gpu_warpScheduler #(
    parameter int unsigned LANES     = 4,
    parameter int unsigned WARPS     = 1,
    parameter int unsigned INSN_ADDR = 16,
    parameter int unsigned GROUP_POLICY = 0,
    parameter int unsigned MINPC_GUARD  = 64,
    parameter int unsigned LANE_W    = (LANES > 1) ? $clog2(LANES) : 1,
    parameter int unsigned WARP_W    = (WARPS > 1) ? $clog2(WARPS) : 1
) (
    input  logic                         i_clk,
    input  logic                         i_rst,
    input  logic [WARPS*LANES-1:0]       i_lane_valid,
    input  logic [WARPS*LANES*INSN_ADDR-1:0] i_lane_pc,
    input  logic                         i_advance,
    output logic                         o_group_valid,
    output logic [LANES-1:0]             o_group_mask,
    output logic [INSN_ADDR-1:0]         o_group_pc,
    output logic [LANE_W-1:0]            o_group_leader,
    output logic [WARP_W-1:0]            o_group_warp,
    // Measurement only: this start is a guard fallback (min-PC policy, round-robin leader).
    output logic                         o_guard_fire
);
    logic [WARP_W-1:0] rr_warp_q;
    logic [LANE_W-1:0] rr_lane_q [0:WARPS-1];
    logic [LANES-1:0] selected_valid;
    logic [LANES*INSN_ADDR-1:0] selected_pc;
    logic [WARP_W-1:0] selected_warp;
    logic warp_valid;
    logic              leader_valid;
    logic [LANE_W-1:0] leader;
    logic [LANE_W-1:0] rr_after_group;
    logic              rr_valid;
    logic [LANE_W-1:0] rr_leader;
    logic [LANE_W-1:0] minpc_leader, minpc_index;
    logic [LANES-1:0]  minpc_lead;
    logic [LANES-1:0]  pc_above [0:LANES-1];
    logic              use_rr;
    localparam int unsigned GUARD_W = (MINPC_GUARD > 1) ? $clog2(MINPC_GUARD + 1) : 1;
    logic [GUARD_W-1:0] streak_q [0:WARPS-1];

    initial begin
        if (GROUP_POLICY > 1) $fatal(1, "GPU GROUP_POLICY must be 0 (round-robin) or 1 (min-PC)");
    end

    always_comb begin
        int candidate;

        warp_valid    = 1'b0;
        selected_warp = (WARPS == 1) ? '0 : rr_warp_q;
        for (int offset = 0; offset < WARPS; offset++) begin
            candidate = ((WARPS == 1) ? 0 : int'(rr_warp_q)) + offset;
            if (candidate >= WARPS) candidate = candidate - WARPS;
            if (!warp_valid &&
                (|i_lane_valid[(candidate * LANES) +: LANES])) begin
                warp_valid    = 1'b1;
                selected_warp = WARP_W'(candidate);
            end
        end

        selected_valid = i_lane_valid[(int'(selected_warp) * LANES) +: LANES];
        selected_pc = i_lane_pc[(int'(selected_warp) * LANES * INSN_ADDR)
                                +: LANES * INSN_ADDR];

        rr_valid  = 1'b0;
        rr_leader = rr_lane_q[selected_warp];
        for (int offset = 0; offset < LANES; offset++) begin
            candidate = int'(rr_lane_q[selected_warp]) + offset;
            if (candidate >= LANES) begin
                candidate = candidate - LANES;
            end
            if (!rr_valid && selected_valid[candidate]) begin
                rr_valid  = 1'b1;
                rr_leader = LANE_W'(candidate);
            end
        end

        // Any lane with the smallest PC gives the same group; the lowest such lane leads. Every pair
        // of lanes is compared once (pc_above[a][b], a < b: the PC of lane a is above that of lane b),
        // so the depth does not grow with the lane count: a runnable lane leads if no runnable lane
        // below it has the same or a smaller PC and no runnable lane above it a smaller PC.
        for (int a = 0; a < LANES; a++) begin
            pc_above[a] = '0;
            for (int b = a + 1; b < LANES; b++)
                pc_above[a][b] = selected_pc[(a * INSN_ADDR) +: INSN_ADDR] >
                                 selected_pc[(b * INSN_ADDR) +: INSN_ADDR];
        end
        minpc_index = '0;
        for (int lane = 0; lane < LANES; lane++) begin
            minpc_lead[lane] = selected_valid[lane];
            for (int other = 0; other < LANES; other++) begin
                if (other < lane && selected_valid[other] && !pc_above[other][lane])
                    minpc_lead[lane] = 1'b0;
                if (other > lane && selected_valid[other] && pc_above[lane][other])
                    minpc_lead[lane] = 1'b0;
            end
            // At most one lane leads.
            if (minpc_lead[lane]) minpc_index = minpc_index | LANE_W'(lane);
        end
        minpc_leader = (|selected_valid) ? minpc_index : rr_leader;

        use_rr = (GROUP_POLICY == 0) ||
                 (MINPC_GUARD != 0 && int'(streak_q[selected_warp]) >= int'(MINPC_GUARD));
        leader_valid = rr_valid;
        leader       = use_rr ? rr_leader : minpc_leader;
    end

    Gpu_pcGroup #(
        .LANES    (LANES),
        .INSN_ADDR(INSN_ADDR),
        .LANE_W   (LANE_W)
    ) u_pc_group (
        .i_lane_valid (selected_valid),
        .i_lane_pc    (selected_pc),
        .i_leader_valid(leader_valid),
        .i_leader     (leader),
        .o_group_mask (o_group_mask),
        .o_group_pc   (o_group_pc)
    );

    assign o_group_valid  = warp_valid && leader_valid;
    assign o_guard_fire   = (GROUP_POLICY == 1) && (MINPC_GUARD != 0) && use_rr && i_advance && leader_valid;
    assign o_group_leader = leader;
    assign o_group_warp   = (WARPS == 1) ? '0 : selected_warp;

    // Advance to a lane outside the group just issued.  Merely selecting
    // leader+1 would visit the other members of a wide group again and bias
    // scheduling against a narrower divergent group.
    always_comb begin
        int candidate;
        logic found_other_group;

        found_other_group = 1'b0;
        if (int'(leader) == (LANES - 1)) begin
            rr_after_group = '0;
        end else begin
            rr_after_group = leader + LANE_W'(1);
        end

        for (int offset = 1; offset <= LANES; offset++) begin
            candidate = int'(leader) + offset;
            if (candidate >= LANES) begin
                candidate = candidate - LANES;
            end
            if (!found_other_group && selected_valid[candidate] &&
                !o_group_mask[candidate]) begin
                rr_after_group = LANE_W'(candidate);
                found_other_group = 1'b1;
            end
        end
    end

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            rr_warp_q <= '0;
            for (int warp = 0; warp < WARPS; warp++) rr_lane_q[warp] <= '0;
            for (int warp = 0; warp < WARPS; warp++) streak_q[warp] <= '0;
        end else if (i_advance && leader_valid) begin
            rr_lane_q[selected_warp] <= rr_after_group;
            // Min-PC guard: count consecutive min-PC starts of a diverged warp; a converged start
            // or a round-robin start clears the count.
            if (GROUP_POLICY == 1) begin
                if (use_rr || (o_group_mask == selected_valid))
                    streak_q[selected_warp] <= '0;
                else
                    streak_q[selected_warp] <= streak_q[selected_warp] + GUARD_W'(1);
            end
            if ((WARPS == 1) || (int'(selected_warp) == (WARPS - 1))) begin
                rr_warp_q <= '0;
            end else begin
                rr_warp_q <= selected_warp + WARP_W'(1);
            end
        end
    end
endmodule

/* verilator lint_on DECLFILENAME */
