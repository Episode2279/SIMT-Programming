// Data array of one instruction-cache bank: one read/write port, synchronous read, whole-line write.
// Kept as its own module so that an area model can replace it with an SRAM macro (entries x bits,
// one port); simulation uses this behavioural model. rdata holds the last read until the next read.
module CommonIcacheSram #(
    parameter int DEPTH = 16,
    parameter int BITS = 256,
    localparam int ADDR_W = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input logic clk,
    input logic en,
    input logic we,
    input logic [ADDR_W-1:0] addr,
    input logic [BITS-1:0] wdata,
    output logic [BITS-1:0] rdata
);
    logic [BITS-1:0] mem [DEPTH];
    always_ff @(posedge clk) begin
        if (en && we) mem[addr] <= wdata;
        if (en && !we) rdata <= mem[addr];
    end
endmodule
