// Register-file storage array with synchronous reads: the one leaf module of every register-file array
// that may become an SRAM macro (registry tools/lib/sram_arrays.py; rf.storage "ff" keeps it as flip-flops,
// "sram" makes synthesis treat it as a macro). Simulation uses this behavioural model in both cases.
//
// Read port p: when rd_en[p] is 1 at a clock edge, rd_data[p] takes the word at rd_addr[p] as it was before
// the writes of that edge (read-first); otherwise rd_data[p] holds its value. There is no path from an
// address to rd_data within a cycle, so a user that needs a word in the cycle it names it reads it one
// cycle earlier.
// Write port w: when wr_en[w] is 1 at a clock edge, every MASK_BITS group of wr_data[w] whose wr_mask[w] bit
// is 1 is written to word wr_addr[w]. At most one write port may write a given word at one edge.
// Reset: rd_data is cleared while rst_n is low (a macro composition clears its output the same way); the
// array is cleared only with RESET_STORAGE, a simulation-only option (synthesis configurations use 0).
module CommonRfSram #(
    parameter int WORDS = 32,
    parameter int BITS = 32,
    parameter int READ_PORTS = 1,
    parameter int WRITE_PORTS = 1,
    parameter int MASK_BITS = BITS,
    parameter bit RESET_STORAGE = 1'b0,
    localparam int ADDR_W = (WORDS > 1) ? $clog2(WORDS) : 1,
    localparam int MASKS = BITS / MASK_BITS
) (
    input logic clk,
    input logic rst_n,
    input logic [READ_PORTS-1:0] rd_en,
    input logic [READ_PORTS-1:0][ADDR_W-1:0] rd_addr,
    output logic [READ_PORTS-1:0][BITS-1:0] rd_data,
    input logic [WRITE_PORTS-1:0] wr_en,
    input logic [WRITE_PORTS-1:0][ADDR_W-1:0] wr_addr,
    input logic [WRITE_PORTS-1:0][BITS-1:0] wr_data,
    input logic [WRITE_PORTS-1:0][MASKS-1:0] wr_mask
);
    logic [BITS-1:0] mem [WORDS];
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_data <= '0;
            if (RESET_STORAGE)
                for (int a = 0; a < WORDS; a++) mem[a] <= '0;
        end else begin
            for (int p = 0; p < READ_PORTS; p++)
                if (rd_en[p]) rd_data[p] <= mem[rd_addr[p]];
            for (int w = 0; w < WRITE_PORTS; w++)
                if (wr_en[w])
                    for (int g = 0; g < MASKS; g++)
                        if (wr_mask[w][g]) mem[wr_addr[w]][g*MASK_BITS +: MASK_BITS] <= wr_data[w][g*MASK_BITS +: MASK_BITS];
        end
    end
    initial begin
        if (WORDS < 1 || BITS < 1 || READ_PORTS < 1 || WRITE_PORTS < 1 || MASK_BITS < 1 || BITS % MASK_BITS != 0)
            $fatal(1, "CommonRfSram: unsupported parameters");
    end
    // synthesis translate_off
    always @(posedge clk) if (rst_n) begin
        for (int w = 0; w < WRITE_PORTS; w++) if (wr_en[w]) begin
            assert (int'(wr_addr[w]) < WORDS) else $fatal(1, "CommonRfSram: write address out of range");
            for (int other = 0; other < w; other++)
                if (wr_en[other]) assert (wr_addr[w] != wr_addr[other])
                    else $fatal(1, "CommonRfSram: two write ports wrote one word at one edge");
        end
        for (int p = 0; p < READ_PORTS; p++)
            if (rd_en[p]) assert (int'(rd_addr[p]) < WORDS) else $fatal(1, "CommonRfSram: read address out of range");
    end
    // synthesis translate_on
endmodule
