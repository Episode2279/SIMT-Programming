/* verilator lint_off DECLFILENAME */
// One bank of the TCDM (Common_tcdm): one read/write port, synchronous read, byte-enabled write. Kept
// as its own leaf module, with the interface of Common_dcacheSram, so that synthesis can treat it as an
// SRAM macro (registry tools/lib/sram_arrays.py); simulation uses this behavioural model. rdata holds
// the last read until the next read.
module Common_tcdmSram #(
    parameter int DEPTH = 1024,
    parameter int BYTES = 4,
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
/* verilator lint_on DECLFILENAME */
