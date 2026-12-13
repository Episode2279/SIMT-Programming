/* verilator lint_off DECLFILENAME */

// Lane-private integer register file.  An instruction uses the same register
// numbers in every active lane, while each lane owns independent data.  x0 is
// hard-wired to zero and i_wb_mask is the architectural SIMT predicate.
//
// RF_SRAM = 0: flip-flop storage read combinationally (i_read_warp and the one-hot selects of this cycle).
// RF_SRAM = 1: the storage is BEATS synchronous-read arrays (CommonRfSram, SRAM macros in synthesis with
// rf.storage "sram"): array j holds slice j of every warp (slice w = warp * BEATS + j, BEATS slices per warp),
// (SLICES / BEATS) * 2^REG_ADDR words of LANES*32 bits with a 32-bit write mask per lane, two read ports
// (rs1, rs2) and the one write port. A read is addressed one cycle before its data are used: in the cycle
// before, the caller gives per port an enable and the register, and the warp (i_next_*); all BEATS arrays
// read that warp's register, and in the cycle of use i_read_warp selects the slice (its beat) after the
// arrays. o_valid, o_stream, o_rs1 and o_rs2 say which registers the outputs hold (a port not enabled holds
// nothing). The outputs include the write of the edge at which the arrays sampled the address (the arrays
// read first; that write is kept in the write bypass register), so they equal a combinational read in the
// cycle of use. x0 is never read from an array: its port output is 0.
module Gpu_regFile #(
    parameter int unsigned LANES         = 4,
    parameter int unsigned SLICES         = 1,
    parameter int unsigned REG_ADDR      = 5,
    parameter int unsigned SLICE_W        = (SLICES > 1) ? $clog2(SLICES) : 1,
    parameter bit          RESET_STORAGE = 1'b0,
    parameter bit          RF_SRAM       = 1'b0,
    parameter int unsigned BEATS         = 1,
    localparam int unsigned STREAMS      = SLICES / BEATS,
    localparam int unsigned STREAM_W     = (STREAMS > 1) ? $clog2(STREAMS) : 1
) (
    input  logic                         i_clk,
    input  logic                         i_rst,
    input  logic [SLICE_W-1:0]            i_read_warp,
    /* verilator lint_off UNUSEDSIGNAL */
    // One-hot read selects, predecoded by the instruction buffer (RF_SRAM = 0).
    input  logic [(1<<REG_ADDR)-1:0]     i_rs1_select,
    input  logic [(1<<REG_ADDR)-1:0]     i_rs2_select,
    // RF_SRAM = 1: the read of the next cycle (per port enable, warp, registers) and what the outputs hold.
    input  logic [1:0]                   i_next_en,
    input  logic [STREAM_W-1:0]          i_next_stream,
    input  logic [REG_ADDR-1:0]          i_next_rs1,
    input  logic [REG_ADDR-1:0]          i_next_rs2,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [1:0]                   o_valid,
    output logic [STREAM_W-1:0]          o_stream,
    output logic [REG_ADDR-1:0]          o_rs1,
    output logic [REG_ADDR-1:0]          o_rs2,
    output logic [LANES*32-1:0]          o_rs1_data,
    output logic [LANES*32-1:0]          o_rs2_data,
    input  logic [LANES-1:0]             i_wb_mask,
    input  logic [SLICE_W-1:0]            i_wb_warp,
    input  logic [REG_ADDR-1:0]          i_wb_rd,
    input  logic [LANES*32-1:0]          i_wb_data
);
    localparam int unsigned REG_COUNT = (1 << REG_ADDR);
    wire [SLICE_W-1:0] read_warp = (SLICES == 1) ? '0 : i_read_warp;
    wire [SLICE_W-1:0] write_warp = (SLICES == 1) ? '0 : i_wb_warp;

    if (!RF_SRAM) begin : g_ff
    logic [31:0] mem [0:SLICES-1][0:LANES-1][0:REG_COUNT-1];

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            if (RESET_STORAGE) begin
                for (int warp = 0; warp < SLICES; warp++) begin
                    for (int lane = 0; lane < LANES; lane++) begin
                        for (int reg_idx = 0; reg_idx < REG_COUNT; reg_idx++) begin
                            mem[warp][lane][reg_idx] <= 32'b0;
                        end
                    end
                end
            end
        end else if (i_wb_rd != '0) begin
            for (int lane = 0; lane < LANES; lane++) begin
                if (i_wb_mask[lane]) begin
                    mem[write_warp][lane][i_wb_rd] <= i_wb_data[(lane * 32) +: 32];
                end
            end
        end
    end

    // Select a register WITHIN each fixed warp bank before selecting the warp.
    // The late warp selector drives only the operand-width bank outputs, not
    // all 32 register words. No new read port, storage, bypass or cycle.
    logic [LANES*32-1:0] bank_rs1 [SLICES], bank_rs2 [SLICES];
    function automatic logic [31:0] read_bank(
        input int warp, input int lane, input logic [REG_COUNT-1:0] select_onehot
    );
        logic [31:0] tree [1:2*REG_COUNT-1];
        for (int r=0; r<REG_COUNT; r++)
            tree[REG_COUNT+r] = (r != 0 && select_onehot[r]) ? mem[warp][lane][r] : 32'b0;
        for (int n=REG_COUNT-1; n>0; n--) tree[n] = tree[2*n] | tree[2*n+1];
        return tree[1];
    endfunction
    for (genvar warp=0; warp<SLICES; warp++) begin : g_read_bank
        for (genvar lane=0; lane<LANES; lane++) begin : g_lane
            assign bank_rs1[warp][lane*32+:32] = read_bank(warp,lane,i_rs1_select);
            assign bank_rs2[warp][lane*32+:32] = read_bank(warp,lane,i_rs2_select);
        end
    end
    assign o_rs1_data = bank_rs1[read_warp];
    assign o_rs2_data = bank_rs2[read_warp];
    assign o_valid = '0;
    assign o_stream = '0;
    assign o_rs1 = '0;
    assign o_rs2 = '0;
    end else begin : g_sram
        localparam int unsigned WORDS = STREAMS * REG_COUNT;
        localparam int unsigned ADDR_W = (WORDS > 1) ? $clog2(WORDS) : 1;
        localparam int unsigned BEAT_W = (BEATS > 1) ? $clog2(BEATS) : 1;
        function automatic logic [ADDR_W-1:0] word(input int stream, input logic [REG_ADDR-1:0] r);
            return ADDR_W'(stream * REG_COUNT + int'(r));
        endfunction
        // What the array outputs hold (the read of the last edge), and the write of that edge.
        logic [1:0] valid_q;
        logic [STREAM_W-1:0] stream_q;
        logic [1:0][REG_ADDR-1:0] rs_q;
        logic wb_q;
        logic [SLICE_W-1:0] wb_warp_q;
        logic [REG_ADDR-1:0] wb_rd_q;
        logic [LANES-1:0] wb_mask_q;
        logic [LANES*32-1:0] wb_data_q;
        logic write;
        logic [1:0] rd_port;
        logic [1:0][REG_ADDR-1:0] next_rs;
        logic [BEATS-1:0][1:0][LANES*32-1:0] rd_data;
        logic [BEATS-1:0][1:0][LANES*32-1:0] port_data;
        // x0 is not written (as in the flip-flop file) and not read.
        assign write = (i_wb_rd != '0) && (i_wb_mask != '0);
        assign next_rs = {i_next_rs2, i_next_rs1};
        for (genvar k = 0; k < 2; k++) begin : g_port_en
            assign rd_port[k] = i_next_en[k] && (next_rs[k] != '0);
        end
        for (genvar j = 0; j < BEATS; j++) begin : g_array
            CommonRfSram #(
                .WORDS(WORDS), .BITS(LANES*32), .READ_PORTS(2), .WRITE_PORTS(1), .MASK_BITS(32),
                .RESET_STORAGE(RESET_STORAGE)
            ) u_array (
                .clk(i_clk), .rst_n(i_rst), .rd_en(rd_port),
                .rd_addr({word(int'(i_next_stream), i_next_rs2), word(int'(i_next_stream), i_next_rs1)}),
                .rd_data(rd_data[j]),
                .wr_en(write && (int'(write_warp) % BEATS == j)),
                .wr_addr(word(int'(write_warp) / BEATS, i_wb_rd)), .wr_data(i_wb_data), .wr_mask(i_wb_mask)
            );
            // Bypass of the write of the address edge, and x0; every select is a register.
            for (genvar k = 0; k < 2; k++) begin : g_port
                logic hit;
                assign hit = wb_q && int'(wb_warp_q) % BEATS == j && int'(wb_warp_q) / BEATS == int'(stream_q) &&
                    wb_rd_q == rs_q[k];
                for (genvar l = 0; l < LANES; l++) begin : g_lane
                    assign port_data[j][k][l*32 +: 32] = (rs_q[k] == '0) ? 32'b0 :
                        (hit && wb_mask_q[l]) ? wb_data_q[l*32 +: 32] : rd_data[j][k][l*32 +: 32];
                end
            end
        end
        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) begin
                valid_q <= '0;
                stream_q <= '0;
                rs_q <= '0;
                wb_q <= 1'b0;
                wb_warp_q <= '0;
                wb_rd_q <= '0;
                wb_mask_q <= '0;
                wb_data_q <= '0;
            end else begin
                valid_q <= i_next_en;
                stream_q <= i_next_stream;
                rs_q <= next_rs;
                wb_q <= write;
                if (write) begin
                    wb_warp_q <= write_warp;
                    wb_rd_q <= i_wb_rd;
                    wb_mask_q <= i_wb_mask;
                    wb_data_q <= i_wb_data;
                end
            end
        end
        // The beat of the read warp selects the slice after the arrays.
        logic [BEAT_W-1:0] beat;
        assign beat = BEAT_W'(int'(read_warp) % BEATS);
        assign o_rs1_data = port_data[beat][0];
        assign o_rs2_data = port_data[beat][1];
        assign o_valid = valid_q;
        assign o_stream = stream_q;
        assign o_rs1 = rs_q[0];
        assign o_rs2 = rs_q[1];
`ifndef SYNTHESIS
        initial if (BEATS < 1 || SLICES % BEATS != 0)
            $fatal(1, "Gpu_regFile RF_SRAM needs BEATS dividing SLICES");
`endif
    end
endmodule

/* verilator lint_on DECLFILENAME */
