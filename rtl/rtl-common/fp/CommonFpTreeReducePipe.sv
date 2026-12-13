/* verilator lint_off DECLFILENAME */
/* verilator lint_off IMPORTSTAR */
/* verilator lint_off PINCONNECTEMPTY */
import Common_fp_types::*;

// Shared, balanced FP32 tree for one physical lane group. Inactive lanes contribute the
// additive identity: -0.0, or +0.0 when rounding down (x + -0.0 = x in every other mode, also for
// x = -0.0; x + +0.0 = x when rounding down), so inactive lanes never change a sum, the sign of a
// zero sum included. Unlike the RVV architectural reduction pipe, this tree has no scalar
// seed stage: a four-lane warp therefore contains three FMA add nodes rather
// than four. The same pipe may accept independent reductions in consecutive
// cycles.
module Common_fpTreeReducePipe #(
    parameter int unsigned LANES       = 4,
    parameter int unsigned PIPE_STAGES = 5,
    parameter bit LEGACY_CARILLON = 1'b0,
    parameter bit ENABLE_FFLAGS = 1'b1,
    // Defaults as in Common_fpFma: the IEEE binary32 datapath, tininess after rounding.
    parameter bit TININESS_AFTER_ROUNDING = Common_fp_config::COMMON_FP_IEEE_FMA,
    parameter bit STRICT_IEEE = Common_fp_config::COMMON_FP_IEEE_FMA && !LEGACY_CARILLON
) (
    input  logic                 i_clk,
    input  logic                 i_rst_n,
    input  logic                 i_valid,
    input  logic [2:0]           i_rm,
    input  logic [LANES*32-1:0]  i_values,
    input  logic [LANES-1:0]     i_active,
    output logic                 o_valid,
    output logic [31:0]          o_result,
    output logic [4:0]           o_fflags
);
    localparam int unsigned TREE_LEVELS = $clog2(LANES);

    logic [2:0] tree_rm [0:TREE_LEVELS];
    assign tree_rm[0] = i_rm;
    logic [31:0] tree_value [0:TREE_LEVELS][0:LANES-1]
        /* verilator split_var */;
    logic tree_valid [0:TREE_LEVELS];
    logic [4:0] tree_fflags [0:TREE_LEVELS];

    initial begin
        if ((LANES < 2) || ((LANES & (LANES - 1)) != 0)) begin
            $error("Common_fpTreeReducePipe requires power-of-two LANES >= 2");
        end
        if ((PIPE_STAGES != 4) && (PIPE_STAGES != 5)) begin
            $error("Common_fpTreeReducePipe supports PIPE_STAGES=4 or 5 only");
        end
    end

    logic [31:0] identity;
    assign identity = (i_rm == FP_RM_RDN) ? 32'h0000_0000 : 32'h8000_0000;
    assign tree_valid[0] = i_valid;
    assign tree_fflags[0] = 5'b0;
    for (genvar lane = 0; lane < LANES; lane++) begin : g_input
        assign tree_value[0][lane] = i_active[lane]
            ? i_values[(lane * 32) +: 32] : identity;
    end

    for (genvar level = 0; level < TREE_LEVELS; level++) begin : g_level
        localparam int unsigned NODE_COUNT = LANES >> (level + 1);
        logic [NODE_COUNT-1:0] node_valid;
        logic [4:0] node_fflags [0:NODE_COUNT-1];
        logic [4:0] prior_fflags_q [0:PIPE_STAGES-1];
        logic [2:0] rm_q [0:PIPE_STAGES-1];
        assign tree_rm[level + 1] = rm_q[PIPE_STAGES-1];

        for (genvar node = 0; node < NODE_COUNT; node++) begin : g_node
            Common_fpFma #(
                .PIPE_STAGES(PIPE_STAGES), .LEGACY_CARILLON(LEGACY_CARILLON),
                .ENABLE_FFLAGS(ENABLE_FFLAGS),
                .TININESS_AFTER_ROUNDING(TININESS_AFTER_ROUNDING),
                .STRICT_IEEE(STRICT_IEEE)
            ) u_add (
                .i_clk   (i_clk),
                .i_rst   (i_rst_n),
                .i_valid (tree_valid[level]),
                .i_a     (tree_value[level][node * 2]),
                .i_b     (tree_value[level][(node * 2) + 1]),
                .i_c     (32'b0),
                .i_fp_op (FP_OP_FADD),
                .i_rm    (tree_rm[level]),
                .o_early_valid(), .o_early_result(),
                .o_valid (node_valid[node]),
                .o_result(tree_value[level + 1][node]),
                .o_fflags(node_fflags[node])
            );
        end

        for (genvar unused = NODE_COUNT; unused < LANES; unused++) begin : g_zero
            assign tree_value[level + 1][unused] = 32'b0;
        end

        always_ff @(posedge i_clk or negedge i_rst_n) begin
            if (!i_rst_n) begin
                for (int stage = 0; stage < PIPE_STAGES; stage++) begin
                    prior_fflags_q[stage] <= 5'b0;
                    rm_q[stage] <= FP_RM_RNE;
                end
            end else begin
                prior_fflags_q[0] <= tree_fflags[level];
                rm_q[0] <= tree_rm[level];
                for (int stage = 1; stage < PIPE_STAGES; stage++) begin
                    prior_fflags_q[stage] <= prior_fflags_q[stage - 1];
                    rm_q[stage] <= rm_q[stage - 1];
                end
            end
        end

        always_comb begin
            tree_fflags[level + 1] = prior_fflags_q[PIPE_STAGES - 1];
            for (int node = 0; node < NODE_COUNT; node++) begin
                tree_fflags[level + 1] |= node_fflags[node];
            end
        end
        assign tree_valid[level + 1] = &node_valid;
    end

    assign o_valid = tree_valid[TREE_LEVELS];
    assign o_result = tree_value[TREE_LEVELS][0];
    assign o_fflags = tree_fflags[TREE_LEVELS];
endmodule
