// Register-file bank: synchronous one-cycle reads, independent byte-enabled writes.
// Read/write same row on the same edge returns PRE-WRITE data (read-first).
// Each read port has one elastic response slot. No combinational data bypass.
// The fabric grants at most one write per row per edge, even for disjoint bytes.
// The storage and the read-data registers are the leaf CommonRfSram (u_array): flip-flops or an SRAM
// macro in synthesis (rf.storage); this module keeps the response handshake and the tags.
module CommonRfBank #(
    parameter int WORD_BITS = 32,
    parameter int DEPTH = 32,
    parameter int READ_PORTS = 3,
    parameter int WRITE_PORTS = 1,
    parameter int TAG_BITS = 8,
    parameter bit RESET_STORAGE = 1'b0,
    localparam int ROW_BITS = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input logic clk, rst_n,
    input logic [READ_PORTS-1:0] rd_valid,
    output logic [READ_PORTS-1:0] rd_ready,
    input logic [READ_PORTS-1:0][ROW_BITS-1:0] rd_row,
    input logic [READ_PORTS-1:0][TAG_BITS-1:0] rd_tag,
    output logic [READ_PORTS-1:0] rsp_valid,
    input logic [READ_PORTS-1:0] rsp_ready,
    output logic [READ_PORTS-1:0][WORD_BITS-1:0] rsp_data,
    output logic [READ_PORTS-1:0][TAG_BITS-1:0] rsp_tag,
    input logic [WRITE_PORTS-1:0] wr_valid,
    input logic [WRITE_PORTS-1:0][ROW_BITS-1:0] wr_row,
    input logic [WRITE_PORTS-1:0][WORD_BITS-1:0] wr_data,
    input logic [WRITE_PORTS-1:0][WORD_BITS/8-1:0] wr_be
);
    logic [READ_PORTS-1:0] rd_fire;
    for (genvar p = 0; p < READ_PORTS; p++) begin : g_ready
        assign rd_ready[p] = rst_n && (!rsp_valid[p] || rsp_ready[p]);
        assign rd_fire[p] = rd_valid[p] && rd_ready[p];
    end
    CommonRfSram #(
        .WORDS(DEPTH), .BITS(WORD_BITS), .READ_PORTS(READ_PORTS), .WRITE_PORTS(WRITE_PORTS), .MASK_BITS(8),
        .RESET_STORAGE(RESET_STORAGE)
    ) u_array (
        .clk, .rst_n, .rd_en(rd_fire), .rd_addr(rd_row), .rd_data(rsp_data),
        .wr_en(wr_valid), .wr_addr(wr_row), .wr_data, .wr_mask(wr_be)
    );
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rsp_valid <= '0;
            rsp_tag <= '0;
        end else begin
            for (int p = 0; p < READ_PORTS; p++) begin
                if (rd_ready[p]) begin
                    rsp_valid[p] <= rd_valid[p];
                    if (rd_valid[p]) rsp_tag[p] <= rd_tag[p];
                end
            end
        end
    end
    initial begin
        if (WORD_BITS != 32 || DEPTH < 1 || READ_PORTS < 1 || WRITE_PORTS < 1 || TAG_BITS < 1)
            $fatal(1, "Unsupported RF bank parameters (first version requires 32-bit words)");
    end
    // synthesis translate_off
    always @(posedge clk) if (rst_n) begin
        for (int w = 0; w < WRITE_PORTS; w++) if (wr_valid[w]) begin
            assert (int'(wr_row[w]) < DEPTH) else $fatal(1,"RF write row out of range");
            for (int other = 0; other < w; other++)
                if (wr_valid[other]) assert (wr_row[w] != wr_row[other])
                    else $fatal(1,"RF bank received simultaneous same-row writes");
        end
        for (int p = 0; p < READ_PORTS; p++)
            if (rd_valid[p] && rd_ready[p])
                assert (int'(rd_row[p]) < DEPTH) else $fatal(1,"RF read row out of range");
    end
    // synthesis translate_on
endmodule
