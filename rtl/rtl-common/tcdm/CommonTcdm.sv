/* verilator lint_off DECLFILENAME */
// Word-interleaved tightly coupled data memory (TCDM, PULP style): BANKS single-port 32-bit
// SRAM banks (each a Common_tcdmSram leaf; no tags, no miss handling), word w in bank w % BANKS at
// index w / BANKS, behind a single-cycle logarithmic interconnect. Every requester offers at most
// one word access per cycle (requesters: the cores' ports and the lanes of the DMA engine's wide
// port); each bank grants one requester per cycle, round robin among the requesters that address
// it (the granted requester gets the lowest priority at that bank afterwards); the others wait and
// retry (conflicts stall requesters individually). A granted access is performed at the clock
// edge; a granted load returns its word in the next cycle (rsp_valid / rsp_data), so a load has
// a one-cycle latency as seen by a core, and a granted store is visible to every requester from
// the next cycle on.
// REGIONS > 1 (private regions, e.g. one per core): the words form REGIONS contiguous regions of
// WORDS / REGIONS words, each served by its own BANKS / REGIONS banks, word-interleaved inside the
// region (word w of region r in bank r * BANKS / REGIONS + w % (BANKS / REGIONS)). REGIONS = 1 is the
// word-interleaved mapping above.
// Broadcast stores (REGIONS > 1): a store whose req_rmask is not zero writes its word's offset inside
// its region in every region of the mask (the bank at the same position in each region's group, the
// same index); it competes at each of those banks independently and req_grant_rg reports the regions
// whose bank granted it this cycle (the requester retries the others). req_rmask = 0 addresses only
// the word's own region, as without broadcast. Loads never carry a mask.
module Common_tcdm #(
    parameter int BANKS = 16,
    parameter int WORDS = 16384,          // total words (WORDS / BANKS per bank)
    parameter int NREQ = 16,
    parameter int REGIONS = 1,
    localparam int B_W = (BANKS > 1) ? $clog2(BANKS) : 1,
    localparam int WA_W = $clog2(WORDS),
    localparam int IDX_W = (WORDS / BANKS > 1) ? $clog2(WORDS / BANKS) : 1,
    localparam int R_W = (NREQ > 1) ? $clog2(NREQ) : 1
) (
    input  logic clk,
    input  logic rst_n,
    input  logic [NREQ-1:0]            req_valid,
    output logic [NREQ-1:0]            req_grant,
    input  logic [NREQ-1:0]            req_we,
    input  logic [NREQ-1:0][WA_W-1:0]  req_word,
    input  logic [NREQ-1:0][31:0]      req_wdata,
    input  logic [NREQ-1:0][3:0]       req_wstrb,
    output logic [NREQ-1:0]            rsp_valid,     // the requester's granted load of the previous cycle
    output logic [NREQ-1:0][31:0]      rsp_data,
    input  logic [NREQ-1:0][REGIONS-1:0]  req_rmask,  // broadcast store: regions written (0: own region)
    output logic [NREQ-1:0][REGIONS-1:0]  req_grant_rg, // regions whose bank granted the requester
    output logic [BANKS-1:0]           ev_conflict    // a bank refused at least one requester this cycle
);
    localparam int DEPTH = WORDS / BANKS;

    localparam int RWORDS = WORDS / REGIONS;      // words per region
    localparam int RBANKS = BANKS / REGIONS;      // banks per region
    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic [B_W-1:0] bank_of(input logic [WA_W-1:0] w);
        if (REGIONS > 1) return B_W'((int'(w) / RWORDS) * RBANKS + int'(w) % RBANKS);
        return (BANKS > 1) ? w[B_W-1:0] : '0;
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */
    // Whether a request for word w with region mask m addresses bank b: its own bank without a mask;
    // with a mask, the bank at w's position (w % RBANKS) in every region of the mask.
    function automatic logic addresses(input logic [WA_W-1:0] w, input logic [REGIONS-1:0] m, input int b);
        if (REGIONS == 1 || m == '0) return int'(bank_of(w)) == b;
        return int'(w) % RBANKS == b % RBANKS && m[b / RBANKS];
    endfunction
    function automatic logic [IDX_W-1:0] index_of(input logic [WA_W-1:0] w);
        if (REGIONS > 1) return IDX_W'((int'(w) % RWORDS) / RBANKS);
        return (BANKS > 1) ? IDX_W'(w >> B_W) : IDX_W'(w);
    endfunction

    // Per-bank round-robin selection: the first requester after the bank's last grant rr_q (wrapping)
    // among those that address the bank. Formed without indexing by the rotating position: req[b] marks
    // the requesters that address bank b (static indices), the requesters above rr_q are preferred
    // (the lowest of them), else the lowest of all; pick[b] is the one-hot grant and selects the bank's
    // inputs by AND-OR. Without a request the bank's inputs are those of requester 0 (en is low).
    logic [BANKS-1:0][R_W-1:0] rr_q;
    logic [BANKS-1:0] g_valid;
    logic [BANKS-1:0][R_W-1:0] g_req;
    logic [BANKS-1:0][NREQ-1:0] req, pick;
    function automatic logic [NREQ-1:0] lowest(input logic [NREQ-1:0] v);
        logic [NREQ-1:0] o;
        logic seen;
        o = '0;
        seen = 1'b0;
        for (int i = 0; i < NREQ; i++) begin
            o[i] = v[i] && !seen;
            seen |= v[i];
        end
        return o;
    endfunction
    always_comb begin
        req_grant = '0;
        req_grant_rg = '0;
        for (int b = 0; b < BANKS; b++) begin
            logic [NREQ-1:0] above;
            for (int r = 0; r < NREQ; r++) begin
                req[b][r] = req_valid[r] && addresses(req_word[r], req_rmask[r], b);
                above[r] = req[b][r] && r > int'(rr_q[b]);
            end
            pick[b] = (above != '0) ? lowest(above) : lowest(req[b]);
            g_valid[b] = req[b] != '0;
            g_req[b] = '0;
            for (int r = 0; r < NREQ; r++)
                if (pick[b][r]) g_req[b] |= R_W'(r);
            ev_conflict[b] = (req[b] & (req[b] - 1'b1)) != '0;
            if (g_valid[b]) begin
                req_grant[int'(g_req[b])] = 1'b1;
                req_grant_rg[int'(g_req[b])][b / RBANKS] = 1'b1;
            end
        end
    end

    // Bank access and the response of the next cycle. Each bank is the single-port leaf array
    // Common_tcdmSram (an SRAM macro candidate): the granted request reads or writes it at the clock
    // edge, and a read's word is held until the bank's next read.
    logic [BANKS-1:0] gv_q, gload_q;
    logic [BANKS-1:0][R_W-1:0] greq_q;
    logic [BANKS-1:0][31:0] rdata_q;
    logic [BANKS-1:0] bk_we;
    logic [BANKS-1:0][IDX_W-1:0] bk_idx;
    logic [BANKS-1:0][3:0] bk_wstrb;
    logic [BANKS-1:0][31:0] bk_wdata;
    always_comb
        for (int b = 0; b < BANKS; b++) begin
            logic [NREQ-1:0] sel;
            sel = pick[b];
            sel[0] = sel[0] || !g_valid[b];
            bk_we[b] = 1'b0;
            bk_idx[b] = '0;
            bk_wstrb[b] = '0;
            bk_wdata[b] = '0;
            for (int r = 0; r < NREQ; r++) begin
                bk_we[b] |= sel[r] && req_we[r];
                bk_idx[b] |= {IDX_W{sel[r]}} & index_of(req_word[r]);
                bk_wstrb[b] |= {4{sel[r]}} & req_wstrb[r];
                bk_wdata[b] |= {32{sel[r]}} & req_wdata[r];
            end
        end
    for (genvar b = 0; b < BANKS; b++) begin : g_bank
        Common_tcdmSram #(.DEPTH(DEPTH), .BYTES(4)) u_sram (
            .clk, .en(g_valid[b]), .we(bk_we[b]), .addr(bk_idx[b]), .wstrb(bk_wstrb[b]), .wdata(bk_wdata[b]),
            .rdata(rdata_q[b]));
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            gv_q <= '0;
            gload_q <= '0;
            greq_q <= '0;
            rr_q <= '0;
        end else begin
            for (int b = 0; b < BANKS; b++) begin
                gv_q[b] <= g_valid[b];
                gload_q[b] <= g_valid[b] && !req_we[int'(g_req[b])];
                greq_q[b] <= g_req[b];
                if (g_valid[b]) rr_q[b] <= g_req[b];
            end
        end
    end
    always_comb begin
        rsp_valid = '0;
        rsp_data = '0;
        for (int b = 0; b < BANKS; b++)
            if (gv_q[b] && gload_q[b]) begin
                rsp_valid[int'(greq_q[b])] = 1'b1;
                rsp_data[int'(greq_q[b])] = rdata_q[b];
            end
    end

`ifndef SYNTHESIS
    initial if ((BANKS & (BANKS - 1)) != 0 || WORDS % BANKS != 0 || DEPTH < 1)
        $fatal(1, "Common_tcdm: BANKS must be a power of two dividing WORDS");
    initial if (REGIONS < 1 || (REGIONS & (REGIONS - 1)) != 0 || BANKS % REGIONS != 0)
        $fatal(1, "Common_tcdm: REGIONS must be a power of two dividing BANKS");
    always_ff @(posedge clk or negedge rst_n) if (rst_n)
        for (int r = 0; r < NREQ; r++)
            if (req_valid[r] && req_we[r] && req_wstrb[r] == '0)
                $fatal(1, "Common_tcdm: store without byte strobes from requester %0d", r);
            else if (req_valid[r] && req_rmask[r] != '0 && (!req_we[r] || REGIONS == 1))
                $fatal(1, "Common_tcdm: region mask on a load or without regions, requester %0d", r);
`endif
endmodule
/* verilator lint_on DECLFILENAME */
