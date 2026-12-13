// Data array of one cache bank: one port, synchronous read, byte-enabled write.
// Kept as its own module so that synthesis can treat it as a black box with a separate
// area model; simulation uses this behavioural model.
module Common_dcacheSram #(
    parameter int DEPTH = 1024,
    parameter int BYTES = 16,
    localparam int ADDR_W = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input logic clk,
    input logic en,
    input logic we,
    input logic [ADDR_W-1:0] addr,
    input logic [BYTES-1:0] wstrb,
    input logic [BYTES*8-1:0] wdata,
    output logic [BYTES*8-1:0] rdata
);
    logic [BYTES*8-1:0] mem [0:DEPTH-1];
    always_ff @(posedge clk) begin
        if (en && we) begin
            for (int b = 0; b < BYTES; b++)
                if (wstrb[b]) mem[addr][b*8 +: 8] <= wdata[b*8 +: 8];
        end
        if (en && !we) rdata <= mem[addr];
    end
endmodule
