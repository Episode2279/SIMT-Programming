/* verilator lint_off DECLFILENAME */
// The user-operator slot of ONE execution lane.
//
// Software reaches it with the custom-2 instruction (opcode 0x5b, R4 format):
//
//     31    27 26  25 24  20 19  15 14 12 11   7 6      0
//    |  rs3  | slot |  rs2 |  rs1 | 000 |  rd  | 1011011 |      rd = op<slot>(rs1, rs2, rs3)
//
// with rd, rs1, rs2, rs3 floating-point registers (C: simt_user_op(slot, a, b, c)).
//
// Path of a request through the core (the three places the upstream RTL was extended):
//   front/GpuDecoder.sv      custom-2 decodes as an FP request with fp_op = GPU_FP_OP_USER and
//                            three FP sources; the slot travels in the rounding-mode field
//   exe/fp/GpuFpBackend.sv   routes the request of each active lane to this module and collects
//                            the lane results in the context it already has for DIV/SQRT
//   ops/SimtUserOpLane.sv    (this file) picks the operator
//
// The contract an operator must keep (see OpClamp.sv for the smallest example):
//   * i_valid is high for ONE cycle; the operands are valid only in that cycle (register them);
//   * answer with ONE o_valid pulse, one or more cycles later, with the result and the IEEE
//     exception flags {NV, DZ, OF, UF, NX};
//   * no second request arrives before the answer (o_ready below guarantees it).
// The latency is free: one cycle or a hundred.  While an operator works, the warp that issued
// the instruction waits for its result; other warps keep running.
module Simt_userOpLane (
    input  logic        i_clk,
    input  logic        i_rst_n,
    input  logic        i_valid,
    input  logic [1:0]  i_slot,
    input  logic [31:0] i_a,
    input  logic [31:0] i_b,
    input  logic [31:0] i_c,
    output logic        o_ready,
    output logic        o_valid,
    output logic [31:0] o_result,
    output logic [4:0]  o_fflags
);
    logic        busy_q;
    logic [3:0]  slot_valid;
    logic [3:0]  rsp_valid;
    logic [31:0] rsp_result [4];
    logic [4:0]  rsp_fflags [4];

    always_comb
        for (int s = 0; s < 4; s++) slot_valid[s] = i_valid && (i_slot == 2'(s));

    // ---- the four operators: replace or edit these modules ------------------------------------
    Simt_opClamp u_slot0 (.i_clk, .i_rst_n, .i_valid(slot_valid[0]), .i_a, .i_b, .i_c,
        .o_valid(rsp_valid[0]), .o_result(rsp_result[0]), .o_fflags(rsp_fflags[0]));
    Simt_opLeakyRelu u_slot1 (.i_clk, .i_rst_n, .i_valid(slot_valid[1]), .i_a, .i_b, .i_c,
        .o_valid(rsp_valid[1]), .o_result(rsp_result[1]), .o_fflags(rsp_fflags[1]));
    Simt_opSigmoid u_slot2 (.i_clk, .i_rst_n, .i_valid(slot_valid[2]), .i_a, .i_b, .i_c,
        .o_valid(rsp_valid[2]), .o_result(rsp_result[2]), .o_fflags(rsp_fflags[2]));
    Simt_opUser3 u_slot3 (.i_clk, .i_rst_n, .i_valid(slot_valid[3]), .i_a, .i_b, .i_c,
        .o_valid(rsp_valid[3]), .o_result(rsp_result[3]), .o_fflags(rsp_fflags[3]));

    always_comb begin
        o_valid = |rsp_valid;
        o_result = '0;
        o_fflags = '0;
        for (int s = 0; s < 4; s++)
            if (rsp_valid[s]) begin
                o_result = rsp_result[s];
                o_fflags = rsp_fflags[s];
            end
    end

    assign o_ready = !busy_q;
    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) busy_q <= 1'b0;
        else if (i_valid) busy_q <= 1'b1;
        else if (o_valid) busy_q <= 1'b0;
    end

`ifndef SYNTHESIS
    // Simulation checks of the operator contract: they stop the run with a readable message.
    always_ff @(posedge i_clk) if (i_rst_n) begin
        if (o_valid && !busy_q)
            $fatal(1, "Simt_userOpLane: a result without a request in flight (an operator answered in the cycle of its request, or twice)");
        if (i_valid && busy_q)
            $fatal(1, "Simt_userOpLane: a request while the lane is busy");
        if ($countones(rsp_valid) > 1)
            $fatal(1, "Simt_userOpLane: two operators answered at once");
    end
`endif
endmodule
/* verilator lint_on DECLFILENAME */
