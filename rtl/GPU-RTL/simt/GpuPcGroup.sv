/* verilator lint_off DECLFILENAME */

// A PC group is the set of currently runnable lanes that share the selected
// leader PC.  This is the MVP reconvergence mechanism: lanes diverge by owning
// different PCs and automatically reconverge as soon as those PCs match again.
//
// The lane PCs are compared pairwise, independent of the leader; the leader only
// selects one row of the result, so the comparators are not behind the leader
// selection.
module Gpu_pcGroup #(
    parameter int unsigned LANES     = 4,
    parameter int unsigned INSN_ADDR = 16,
    parameter int unsigned LANE_W    = (LANES > 1) ? $clog2(LANES) : 1
) (
    input  logic [LANES-1:0]             i_lane_valid,
    input  logic [LANES*INSN_ADDR-1:0]   i_lane_pc,
    input  logic                         i_leader_valid,
    input  logic [LANE_W-1:0]            i_leader,
    output logic [LANES-1:0]             o_group_mask,
    output logic [INSN_ADDR-1:0]         o_group_pc
);
    // same_pc[a][b]: lanes a and b hold the same PC.
    logic [LANES-1:0] same_pc [0:LANES-1];

    always_comb begin
        for (int a = 0; a < LANES; a++) begin
            same_pc[a][a] = 1'b1;
            for (int b = a + 1; b < LANES; b++) begin
                same_pc[a][b] = (i_lane_pc[(a * INSN_ADDR) +: INSN_ADDR] ==
                                 i_lane_pc[(b * INSN_ADDR) +: INSN_ADDR]);
                same_pc[b][a] = same_pc[a][b];
            end
        end
        o_group_mask = '0;
        o_group_pc   = '0;
        if (i_leader_valid) begin
            o_group_pc   = i_lane_pc[(int'(i_leader) * INSN_ADDR) +: INSN_ADDR];
            o_group_mask = i_lane_valid & same_pc[i_leader];
        end
    end
endmodule

/* verilator lint_on DECLFILENAME */
