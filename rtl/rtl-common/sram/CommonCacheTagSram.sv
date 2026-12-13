// Tag array of one cache bank: a leaf SRAM array (rtl-common/sram/README.md, registry
// tools/lib/sram_arrays.py) that the main synthesis flow keeps as flip-flops (default_macro False:
// its combinational read has no synchronous macro); a comparison run may black-box it with an area
// model. Used by the instruction cache (CommonIcacheBank) and the data cache (Common_dcacheBank);
// simulation uses this behavioural model. No technology cells.
//
// WORDS words (one per set) of BITS bits (the tags of every way of the set, way w in the MASK_BITS bits
// from w*MASK_BITS), one read port and one write port.
//   - Read: rd_data is word rd_addr as stored now, in the same cycle (combinational: the lookup compares
//     the tags in the cycle of the request; the write of the coming edge is not visible).
//   - Write: when wr_en is set, the edge writes the MASK_BITS-bit groups (ways) of wr_data whose wr_mask
//     bit is set into word wr_addr; the other ways keep their tags.
//   - No reset (the caches' valid bits are reset instead). Out-of-range addresses are the user's
//     responsibility.
module CommonCacheTagSram #(
    parameter int WORDS = 32,
    parameter int BITS = 8,
    parameter int MASK_BITS = BITS,
    localparam int ADDR_W = (WORDS > 1) ? $clog2(WORDS) : 1,
    localparam int MASKS = BITS / MASK_BITS
) (
    input  logic clk,
    input  logic [ADDR_W-1:0] rd_addr,
    output logic [BITS-1:0] rd_data,
    input  logic wr_en,
    input  logic [ADDR_W-1:0] wr_addr,
    input  logic [BITS-1:0] wr_data,
    input  logic [MASKS-1:0] wr_mask
);
    logic [BITS-1:0] mem [WORDS];
    assign rd_data = mem[rd_addr];
    always_ff @(posedge clk)
        if (wr_en)
            for (int m = 0; m < MASKS; m++)
                if (wr_mask[m]) mem[wr_addr][m*MASK_BITS +: MASK_BITS] <= wr_data[m*MASK_BITS +: MASK_BITS];
`ifndef SYNTHESIS
    initial if (WORDS < 1 || BITS < 1 || MASK_BITS < 1 || BITS % MASK_BITS != 0)
        $fatal(1, "CommonCacheTagSram: unsupported parameters");
`endif
endmodule
