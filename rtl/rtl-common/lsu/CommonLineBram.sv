/* verilator lint_off DECLFILENAME */

// Configurable line memory used by the common LSU external-memory port.
// The initialization file remains the repository's ordinary 32-bit word hex
// format; words are distributed across LINE_BYTES/4 banks during initialization.
module Common_lineBram #(
    parameter int unsigned ADDR_W          = 8,
    parameter int unsigned DATA_WORD_DEPTH = 1024,
    parameter int unsigned LINE_BYTES      = 16,
    parameter string       INIT_FILE       = ""
) (
    input  logic                  i_clk,
    input  logic [ADDR_W-1:0]     i_raddr,
    output logic [LINE_BYTES*8-1:0] o_rdata,
    input  logic                  i_we,
    input  logic [ADDR_W-1:0]     i_waddr,
    input  logic [LINE_BYTES*8-1:0] i_wdata,
    input  logic [LINE_BYTES-1:0]   i_wstrb
);

    localparam int unsigned LINE_WORDS = LINE_BYTES / 4;
    localparam int unsigned LINE_DEPTH = DATA_WORD_DEPTH / LINE_WORDS;

    (* ram_style = "block" *) logic [31:0] bank [0:LINE_WORDS-1][0:LINE_DEPTH-1];
    logic [31:0] init_words [0:DATA_WORD_DEPTH-1];

    initial begin
        if ((LINE_BYTES < 4) || ((LINE_BYTES & (LINE_BYTES-1)) != 0) ||
            (DATA_WORD_DEPTH < LINE_WORDS) || ((DATA_WORD_DEPTH % LINE_WORDS) != 0) ||
            (LINE_DEPTH != (1 << ADDR_W))) begin
            $error("Common_lineBram requires power-of-two lines and matching word/address depths");
        end
        for (int word_idx = 0; word_idx < DATA_WORD_DEPTH; word_idx++) begin
            init_words[word_idx] = 32'b0;
        end
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, init_words);
        end
        for (int line_idx = 0; line_idx < LINE_DEPTH; line_idx++) begin
            for (int bank_idx = 0; bank_idx < LINE_WORDS; bank_idx++)
                bank[bank_idx][line_idx] = init_words[(line_idx * LINE_WORDS) + bank_idx];
        end
    end

    always @(posedge i_clk) begin
        for (int bank_idx = 0; bank_idx < LINE_WORDS; bank_idx++) begin
            for (int byte_idx = 0; byte_idx < 4; byte_idx++) begin
                if (i_we && i_wstrb[(bank_idx * 4) + byte_idx]) begin
                    bank[bank_idx][i_waddr][(byte_idx * 8) +: 8] <=
                        i_wdata[((bank_idx * 32) + (byte_idx * 8)) +: 8];
                end
            end
            o_rdata[(bank_idx * 32) +: 32] <= bank[bank_idx][i_raddr];
        end
    end

endmodule

/* verilator lint_on DECLFILENAME */
