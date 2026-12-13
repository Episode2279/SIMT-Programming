/* verilator lint_off DECLFILENAME */
// Two elastic stages: unsigned carry-save product rows, then final addition
// with signed correction/high-low select. The original two request slots and
// II=1 are unchanged; the product register now holds two 64-bit derived rows.
// Two groups may be resident; initiation interval is one cycle without stalls.
// The response and its warp/rd/mask tag remain stable under backpressure.
module Gpu_intMulBackend #(
    parameter int LANES = 4,
    parameter int SLICES = 1,
    parameter int SLICE_W = (SLICES > 1) ? $clog2(SLICES) : 1
) (
    input logic i_clk, i_rst_n,
    input logic i_req_valid,
    output logic o_req_ready,
    input logic [SLICE_W-1:0] i_req_warp,
    input logic [4:0] i_req_rd,
    input logic [LANES-1:0] i_req_mask,
    input logic [1:0] i_op, // funct3: MUL=0, MULH=1, MULHSU=2, MULHU=3
    input logic [LANES*32-1:0] i_a, i_b,
    output logic o_rsp_valid,
    input logic i_rsp_ready,
    output logic [SLICE_W-1:0] o_rsp_warp,
    output logic [4:0] o_rsp_rd,
    output logic [LANES-1:0] o_rsp_mask,
    output logic [LANES*32-1:0] o_result,
    output logic o_busy
);
    logic valid0_q, valid1_q, advance0, advance1;
    logic [SLICE_W-1:0] warp0_q, warp1_q;
    logic [4:0] rd0_q, rd1_q;
    logic [LANES-1:0] mask0_q, mask1_q;
    logic high0_q;
    logic [127:0] product [LANES], product0_q [LANES];
    logic [63:0] corrected_product [LANES];
    logic [31:0] correction_a_q [LANES], correction_b_q [LANES];
    logic [LANES*32-1:0] result1_q;
    assign advance1 = !valid1_q || i_rsp_ready;
    assign advance0 = !valid0_q || advance1;
    assign o_req_ready = advance0;
    assign o_rsp_valid = valid1_q;
    assign o_rsp_warp = warp1_q;
    assign o_rsp_rd = rd1_q;
    assign o_rsp_mask = mask1_q;
    assign o_result = result1_q;
    assign o_busy = valid0_q || valid1_q;
    for (genvar lane=0; lane<LANES; lane++) begin : gen_lane
        Common_intMul32 #(.CARRY_SAVE_OUTPUT(1'b1)) u_mul (
            .i_a(i_a[lane*32+:32]), .i_b(i_b[lane*32+:32]),
            .o_product(product[lane]));
        // product - (correction_a << 32) - (correction_b << 32), modulo
        // 2^64. Compress the two complemented upper halves and their +2
        // correction before a single final carry-propagate addition.
        wire [63:0] row_a = product0_q[lane][63:0];
        wire [63:0] row_b = product0_q[lane][127:64];
        wire [63:0] neg_a = {~correction_a_q[lane], 32'b0};
        wire [63:0] neg_b = {~correction_b_q[lane], 32'b0};
        wire [63:0] sum_a = row_a ^ row_b ^ neg_a;
        wire [63:0] carry_a =
            ((row_a & row_b) | (row_a & neg_a) | (row_b & neg_a)) << 1;
        wire [63:0] sum_b = sum_a ^ carry_a ^ neg_b;
        wire [63:0] carry_b =
            ((sum_a & carry_a) | (sum_a & neg_b) | (carry_a & neg_b)) << 1;
        localparam logic [63:0] SIGN_CORRECTION = 64'h0000000200000000;
        wire [63:0] sum_c = sum_b ^ carry_b ^ SIGN_CORRECTION;
        wire [63:0] carry_c = ((sum_b & carry_b) |
            (sum_b & SIGN_CORRECTION) | (carry_b & SIGN_CORRECTION)) << 1;
        assign corrected_product[lane] = sum_c + carry_c;
    end
    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            valid0_q <= 0;
            valid1_q <= 0;
            warp0_q <= '0; warp1_q <= '0;
            rd0_q <= '0; rd1_q <= '0;
            mask0_q <= '0; mask1_q <= '0;
            high0_q <= 0; result1_q <= '0;
            for (int lane=0; lane<LANES; lane++) begin
                product0_q[lane] <= '0;
                correction_a_q[lane] <= '0;
                correction_b_q[lane] <= '0;
            end
        end else begin
            if (advance1) begin
                valid1_q <= valid0_q;
                if (valid0_q) begin
                    warp1_q <= warp0_q; rd1_q <= rd0_q; mask1_q <= mask0_q;
                    for (int lane=0; lane<LANES; lane++) begin
                        result1_q[lane*32+:32] <= high0_q
                            ? corrected_product[lane][63:32]
                            : corrected_product[lane][31:0];
                    end
                end
            end
            if (advance0) begin
                valid0_q <= i_req_valid;
                if (i_req_valid) begin
                    warp0_q <= i_req_warp; rd0_q <= i_req_rd; mask0_q <= i_req_mask;
                    high0_q <= (i_op != 0);
                    for (int lane=0; lane<LANES; lane++) begin
                        product0_q[lane] <= product[lane];
                        correction_a_q[lane] <= ((i_op==1 || i_op==2) && i_a[lane*32+31])
                            ? i_b[lane*32+:32] : 32'b0;
                        correction_b_q[lane] <= ((i_op==1) && i_b[lane*32+31])
                            ? i_a[lane*32+:32] : 32'b0;
                    end
                end
            end
        end
    end
endmodule
/* verilator lint_on DECLFILENAME */
