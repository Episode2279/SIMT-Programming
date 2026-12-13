// One bank of a read-only instruction cache (rtl-common/icache/README.md): 2-way set associative
// with LRU replacement, whole-line accesses, MSHRS outstanding misses.
//
// Each cycle the bank performs at most one lookup (the arbiter's winner line). Tags, valid and LRU
// bits are read in the lookup cycle, so a hit is known in the cycle of the request; the valid and LRU
// bits are flip-flops and the tags are the combinational-read leaf array CommonCacheTagSram (one
// word per set holding both ways' tags, written per way; flip-flops in the main synthesis flow, rtl-common/sram).
// The data array (CommonIcacheSram, one port) is read at the clock edge and rd_data holds the line
// in the next cycle. A miss allocates the lowest free MSHR (none free: nothing happens, the
// requester retries); the lowest MSHR whose refill has not been accepted presents it to the backing store.
// The beats of one line arrive on consecutive cycles, beat 0 first, never interleaved with another
// line; the cycle of the last beat writes the whole line into the victim way (an invalid way,
// way 0 first, else the LRU way) and frees the MSHR. That cycle the data port is busy and no lookup
// is made. A hit or a fill makes its way the most recently used one.
module CommonIcacheBank #(
    parameter int LW = 11,
    parameter int BANK_BITS = 0,
    parameter int SETS = 4,
    parameter int MSHRS = 2,
    parameter int LINE_BITS = 256,
    parameter int BEATS = 2,
    localparam int WAYS = 2,
    localparam int SET_BITS = $clog2(SETS),
    localparam int SET_W = (SETS > 1) ? SET_BITS : 1,
    localparam int TW = LW - BANK_BITS - SET_BITS,
    localparam int M_W = (MSHRS > 1) ? $clog2(MSHRS) : 1,
    localparam int BEAT_BITS = LINE_BITS / BEATS,
    localparam int BEAT_W = (BEATS > 1) ? $clog2(BEATS) : 1,
    localparam int DEPTH = SETS * WAYS,
    localparam int ADDR_W = $clog2(DEPTH)
) (
    input logic clk,
    input logic rst_n,
    // Lookup of the arbiter's winner line; lookup_hit is combinational.
    input logic lookup_valid,
    input logic [LW-1:0] lookup_line,
    output logic lookup_hit,
    // A fill writes the data array this cycle: no lookup.
    output logic busy,
    // Outstanding misses, for the arbiter's pending check.
    output logic [MSHRS-1:0] m_valid,
    output logic [MSHRS-1:0][LW-1:0] m_line,
    // The line of last cycle's hit.
    output logic [LINE_BITS-1:0] rd_data,
    // Refill request to the backing store, and the beats it returns.
    output logic refill_valid,
    input logic refill_ready,
    output logic [LW-1:0] refill_line,
    output logic [M_W-1:0] refill_mshr,
    input logic fill_valid,
    input logic [M_W-1:0] fill_mshr,
    input logic [BEAT_W-1:0] fill_beat,
    input logic fill_last,
    input logic [BEAT_BITS-1:0] fill_data,
    // Event pulses: lookup, hit, miss with an MSHR allocated, miss with all MSHRs busy, fill, refill
    // request accepted by the backing store.
    output logic [5:0] ev
);
    logic [WAYS-1:0][TW-1:0] tag_rd;   // the tags of both ways of the lookup set
    logic [WAYS-1:0] valid_q [SETS];
    // Per set: the least recently used way, the next victim when both ways are valid.
    logic [SETS-1:0] lru_q;
    logic [MSHRS-1:0] m_valid_q, m_req_q;
    logic [LW-1:0] m_line_q [MSHRS];

    function automatic logic [SET_W-1:0] set_of(input logic [LW-1:0] line);
        return SET_W'((line >> BANK_BITS) % LW'(SETS));
    endfunction
    function automatic logic [TW-1:0] tag_of(input logic [LW-1:0] line);
        return TW'(line >> (BANK_BITS + SET_BITS));
    endfunction

    assign busy = fill_valid && fill_last;

    // Lookup.
    logic [SET_W-1:0] lk_set;
    logic [TW-1:0] lk_tag;
    logic [WAYS-1:0] lk_match;
    logic lk_way, do_lookup, lk_pending, have_free;
    logic [M_W-1:0] free_idx;
    always_comb begin
        lk_set = set_of(lookup_line);
        lk_tag = tag_of(lookup_line);
        for (int w = 0; w < WAYS; w++) lk_match[w] = valid_q[lk_set][w] && tag_rd[w] == lk_tag;
        lk_way = lk_match[1];
        do_lookup = lookup_valid && !busy;
        lookup_hit = do_lookup && lk_match != '0;
        lk_pending = 1'b0;
        have_free = 1'b0;
        free_idx = '0;
        for (int m = MSHRS - 1; m >= 0; m--) begin
            if (m_valid_q[m] && m_line_q[m] == lookup_line) lk_pending = 1'b1;
            if (!m_valid_q[m]) begin
                have_free = 1'b1;
                free_idx = M_W'(m);
            end
        end
    end
    logic alloc;
    assign alloc = do_lookup && lk_match == '0 && !lk_pending && have_free;

    // Refill request: the lowest MSHR not yet accepted by the backing store.
    always_comb begin
        refill_valid = 1'b0;
        refill_mshr = '0;
        for (int m = MSHRS - 1; m >= 0; m--)
            if (m_valid_q[m] && !m_req_q[m]) begin
                refill_valid = 1'b1;
                refill_mshr = M_W'(m);
            end
        refill_line = m_line_q[refill_mshr];
    end

    // Fill: the line of fill_mshr, from the buffered beats and the last one.
    logic [LW-1:0] fill_line;
    logic [SET_W-1:0] fill_set;
    logic fill_way;
    logic [LINE_BITS-1:0] fill_word;
    if (BEATS > 1) begin : g_buffer
        logic [BEAT_BITS-1:0] fb_q [BEATS-1];
        always_ff @(posedge clk)
            if (fill_valid && !fill_last) fb_q[fill_beat] <= fill_data;
        always_comb begin
            for (int k = 0; k < BEATS - 1; k++) fill_word[k*BEAT_BITS +: BEAT_BITS] = fb_q[k];
            fill_word[(BEATS-1)*BEAT_BITS +: BEAT_BITS] = fill_data;
        end
    end else begin : g_no_buffer
        assign fill_word = fill_data;
    end
    always_comb begin
        fill_line = m_line_q[fill_mshr];
        fill_set = set_of(fill_line);
        if (!valid_q[fill_set][0]) fill_way = 1'b0;
        else if (!valid_q[fill_set][1]) fill_way = 1'b1;
        else fill_way = lru_q[fill_set];
    end

    CommonCacheTagSram #(.WORDS(SETS), .BITS(WAYS * TW), .MASK_BITS(TW)) u_tags (
        .clk, .rd_addr(lk_set), .rd_data(tag_rd), .wr_en(busy), .wr_addr(fill_set),
        .wr_data({WAYS{tag_of(fill_line)}}), .wr_mask(WAYS'(1) << fill_way));

    CommonIcacheSram #(.DEPTH(DEPTH), .BITS(LINE_BITS)) u_data (
        .clk, .en(lookup_hit || busy), .we(busy),
        .addr(busy ? ADDR_W'({fill_set, fill_way}) : ADDR_W'({lk_set, lk_way})),
        .wdata(fill_word), .rdata(rd_data));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int s = 0; s < SETS; s++) valid_q[s] <= '0;
            lru_q <= '0;
            m_valid_q <= '0;
            m_req_q <= '0;
        end else begin
            if (lookup_hit) lru_q[lk_set] <= !lk_way;
            if (alloc) begin
                m_valid_q[free_idx] <= 1'b1;
                m_req_q[free_idx] <= 1'b0;
            end
            if (refill_valid && refill_ready) m_req_q[refill_mshr] <= 1'b1;
            if (busy) begin
                valid_q[fill_set][fill_way] <= 1'b1;
                lru_q[fill_set] <= !fill_way;
                m_valid_q[fill_mshr] <= 1'b0;
            end
        end
    end
    always_ff @(posedge clk)
        if (alloc) m_line_q[free_idx] <= lookup_line;

    always_comb
        for (int m = 0; m < MSHRS; m++) begin
            m_valid[m] = m_valid_q[m];
            m_line[m] = m_line_q[m];
        end
    assign ev = {refill_valid && refill_ready, busy, do_lookup && lk_match == '0 && !lk_pending && !have_free,
                 alloc, lookup_hit, do_lookup};

`ifndef SYNTHESIS
    initial if (TW < 1 || SETS < 1 || (SETS & (SETS - 1)) != 0 || BEATS < 1 || LINE_BITS % BEATS != 0)
        $fatal(1, "CommonIcacheBank: unsupported configuration");
    always_ff @(posedge clk or negedge rst_n) if (rst_n) begin
        if (lk_match == '1)
            $error("CommonIcacheBank: line present in both ways");
        if (do_lookup && lk_pending)
            $error("CommonIcacheBank: lookup of a line with an outstanding miss");
        if (fill_valid && (!m_valid_q[fill_mshr] || !m_req_q[fill_mshr] || fill_last != (int'(fill_beat) == BEATS - 1)))
            $error("CommonIcacheBank: fill beat for an MSHR that has not requested it, or out of order");
    end
`endif
endmodule
