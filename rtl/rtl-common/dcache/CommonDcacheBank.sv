// One bank of the data cache: write-through, no write allocate,
// non-blocking with MSHRS lines in flight and SECONDARY waiting loads per line.
//
// Requests are ACCESS_BYTES wide and carry an opaque tag that returns with the response. One
// request is accepted per cycle. A load hit or any store responds a cycle after acceptance; a
// load miss responds after its line has been filled, from the MSHR's line buffer, in the order
// its waiters arrived. Ordering rules:
//   - the data array has one port: a fill beat takes it, so no request is accepted that cycle;
//   - a store waits while its line has an MSHR, so waiting loads see the line as it was;
//   - a primary miss waits while the write buffer holds a store to its line, so the refill
//     never reads memory older than an accepted store;
//   - once filled, a line hits even while its MSHR still replays the older waiting loads.
// The victim way is chosen when the first fill beat arrives (round robin per set) and is
// invalid until the last beat. Valid bits are flip-flops; the tags are the combinational-read
// leaf array CommonCacheTagSram (one word per set holding every way's tag, written per way; flip-flops
// in the main synthesis flow, rtl-common/sram), and the data array is Common_dcacheSram (an SRAM macro).
module Common_dcacheBank #(
    parameter int AW = 12,
    parameter int ACCESS_BYTES = 16,
    parameter int LINE_BYTES = 64,
    parameter int SETS = 32,
    parameter int WAYS = 8,
    parameter int BANK_BITS = 2,
    parameter int MSHRS = 2,
    parameter int SECONDARY = 4,
    parameter int WB_DEPTH = 2,
    parameter int TAG_W = 4,
    localparam int SUBS = LINE_BYTES / ACCESS_BYTES,
    localparam int SUB_W = (SUBS > 1) ? $clog2(SUBS) : 1,
    localparam int LW = AW - $clog2(SUBS),
    localparam int SET_W = (SETS > 1) ? $clog2(SETS) : 1,
    localparam int WAY_W = (WAYS > 1) ? $clog2(WAYS) : 1,
    localparam int TW = LW - BANK_BITS - $clog2(SETS),
    localparam int M_W = (MSHRS > 1) ? $clog2(MSHRS) : 1,
    localparam int DATA_W = ACCESS_BYTES * 8,
    localparam int DEPTH = SETS * WAYS * SUBS,
    localparam int SRAM_AW = $clog2(DEPTH)
) (
    input logic clk,
    input logic rst_n,
    input logic in_valid,
    output logic in_ready,
    input logic [AW-1:0] in_addr,
    input logic in_store,
    input logic [DATA_W-1:0] in_wdata,
    input logic [ACCESS_BYTES-1:0] in_wstrb,
    input logic [TAG_W-1:0] in_tag,
    output logic out_valid,
    input logic out_ready,
    output logic [TAG_W-1:0] out_tag,
    output logic [DATA_W-1:0] out_data,
    output logic refill_valid,
    input logic refill_ready,
    output logic [LW-1:0] refill_line,
    output logic [M_W-1:0] refill_mshr,
    input logic fill_valid,
    input logic [M_W-1:0] fill_mshr,
    input logic [SUB_W-1:0] fill_sub,
    input logic fill_last,
    input logic [DATA_W-1:0] fill_data,
    output logic wb_valid,
    input logic wb_ready,
    output logic [AW-1:0] wb_addr,
    output logic [DATA_W-1:0] wb_data,
    output logic [ACCESS_BYTES-1:0] wb_strb,
    output logic idle,
    // Event pulses for the cache's counters. ev_block gives the one reason a request waits this
    // cycle (bit order: BLOCK_* below).
    output logic ev_load_hit, ev_store_hit, ev_store_miss, ev_primary_miss, ev_secondary_miss,
    output logic ev_blocked,
    output logic [5:0] ev_block
);
    localparam int OF_DEPTH = 4;
    localparam int OF_W = $clog2(OF_DEPTH + 1);
    localparam int WB_W = $clog2(WB_DEPTH + 1);
    localparam int CNT_W = $clog2(SECONDARY + 1);
    localparam int W_W = (SECONDARY > 1) ? $clog2(SECONDARY) : 1;
    typedef enum logic [1:0] {M_WAIT_REQ, M_WAIT_FILL, M_FILLING, M_REPLAY} mshr_state_t;

    // Tags and valid bits.
    logic [WAYS-1:0][TW-1:0] tag_rd;   // the tags of every way of the request's set
    logic [WAYS-1:0] valid_q [SETS];
    logic [WAY_W-1:0] rr_q [SETS];
    // MSHRs.
    logic [MSHRS-1:0] m_valid_q;
    mshr_state_t m_state_q [MSHRS];
    logic [LW-1:0] m_line_q [MSHRS];
    logic [WAY_W-1:0] m_way_q [MSHRS];
    logic [CNT_W-1:0] m_count_q [MSHRS], m_next_q [MSHRS];
    logic [TAG_W-1:0] m_wtag_q [MSHRS][SECONDARY];
    logic [SUB_W-1:0] m_wsub_q [MSHRS][SECONDARY];
    logic [DATA_W-1:0] m_buf_q [MSHRS][SUBS];
    // Write buffer.
    logic [AW-1:0] wb_addr_q [WB_DEPTH];
    logic [DATA_W-1:0] wb_data_q [WB_DEPTH];
    logic [ACCESS_BYTES-1:0] wb_strb_q [WB_DEPTH];
    logic [WB_W-1:0] wb_count_q;
    logic [$clog2(WB_DEPTH > 1 ? WB_DEPTH : 2)-1:0] wb_head_q, wb_tail_q;
    // Output FIFO and the response of last cycle's hit or store.
    logic [TAG_W-1:0] of_tag_q [OF_DEPTH];
    logic [DATA_W-1:0] of_data_q [OF_DEPTH];
    logic [OF_W-1:0] of_count_q;
    logic [$clog2(OF_DEPTH)-1:0] of_head_q, of_tail_q;
    logic resp_pending_q, resp_load_q;
    logic [TAG_W-1:0] resp_tag_q;
    logic [DATA_W-1:0] sram_rdata;

    // Request decode.
    logic [LW-1:0] in_line;
    int unsigned in_row, in_set;
    logic [TW-1:0] in_tagv;
    logic [SUB_W-1:0] in_sub;
    logic hit, pend, pend_room, free_m, wb_has_line, immediate_ok;
    logic [WAY_W-1:0] hit_way;
    logic [M_W-1:0] pend_idx, free_idx;
    always_comb begin
        in_line = in_addr[AW-1 -: LW];
        in_sub = SUB_W'(in_addr % AW'(SUBS));
        in_row = int'(in_line) >> BANK_BITS;
        in_set = in_row % SETS;
        in_tagv = TW'(in_row / SETS);
        hit = 1'b0;
        hit_way = '0;
        for (int w = 0; w < WAYS; w++)
            if (valid_q[in_set][w] && tag_rd[w] == in_tagv) begin
                hit = 1'b1;
                hit_way = WAY_W'(w);
            end
        pend = 1'b0;
        pend_idx = '0;
        free_m = 1'b0;
        free_idx = '0;
        for (int n = MSHRS - 1; n >= 0; n--) begin
            if (m_valid_q[n] && m_line_q[n] == in_line) begin
                pend = 1'b1;
                pend_idx = M_W'(n);
            end
            if (!m_valid_q[n]) begin
                free_m = 1'b1;
                free_idx = M_W'(n);
            end
        end
        pend_room = m_state_q[pend_idx] != M_REPLAY && int'(m_count_q[pend_idx]) < SECONDARY;
        wb_has_line = 1'b0;
        for (int e = 0; e < WB_DEPTH; e++)
            if (e < int'(wb_count_q) &&
                wb_addr_q[(int'(wb_head_q) + e) % WB_DEPTH][AW-1 -: LW] == in_line)
                wb_has_line = 1'b1;
        // Room for the next cycle's response even if a replay also pushes this cycle.
        immediate_ok = int'(of_count_q) + int'(resp_pending_q) <= OF_DEPTH - 2;
        if (in_store)
            in_ready = !fill_valid && !pend && int'(wb_count_q) < WB_DEPTH && immediate_ok;
        else if (hit)
            in_ready = !fill_valid && immediate_ok;
        else if (pend)
            in_ready = pend_room;
        else
            in_ready = free_m && !wb_has_line;
    end
    logic accept;
    assign accept = in_valid && in_ready;

    // Fill: the victim way is chosen at the first beat.
    logic [LW-1:0] fill_line;
    int unsigned fill_set;
    logic fill_first;
    logic [WAY_W-1:0] fill_way;
    always_comb begin
        fill_line = m_line_q[fill_mshr];
        fill_set = (int'(fill_line) >> BANK_BITS) % SETS;
        fill_first = m_state_q[fill_mshr] == M_WAIT_FILL;
        fill_way = fill_first ? rr_q[fill_set] : m_way_q[fill_mshr];
    end

    // Data array port: a fill beat, else the accepted request's read or write.
    logic sram_en, sram_we;
    logic [SRAM_AW-1:0] sram_addr;
    logic [ACCESS_BYTES-1:0] sram_wstrb;
    logic [DATA_W-1:0] sram_wdata;
    always_comb begin
        sram_en = 1'b0;
        sram_we = 1'b0;
        sram_addr = '0;
        sram_wstrb = '0;
        sram_wdata = '0;
        if (fill_valid) begin
            sram_en = 1'b1;
            sram_we = 1'b1;
            sram_addr = SRAM_AW'((fill_set * WAYS + int'(fill_way)) * SUBS + int'(fill_sub));
            sram_wstrb = '1;
            sram_wdata = fill_data;
        end else if (accept && hit) begin
            sram_en = 1'b1;
            sram_we = in_store;
            sram_addr = SRAM_AW'((in_set * WAYS + int'(hit_way)) * SUBS + int'(in_sub));
            sram_wstrb = in_wstrb;
            sram_wdata = in_wdata;
        end
    end
    CommonCacheTagSram #(.WORDS(SETS), .BITS(WAYS * TW), .MASK_BITS(TW)) u_tags (
        .clk, .rd_addr(SET_W'(in_set)), .rd_data(tag_rd), .wr_en(rst_n && fill_valid && fill_last),
        .wr_addr(SET_W'(fill_set)), .wr_data({WAYS{TW'((int'(fill_line) >> BANK_BITS) / SETS)}}),
        .wr_mask(WAYS'(1) << fill_way));
    Common_dcacheSram #(.DEPTH(DEPTH), .BYTES(ACCESS_BYTES)) u_data (
        .clk, .en(sram_en), .we(sram_we), .addr(sram_addr), .wstrb(sram_wstrb), .wdata(sram_wdata),
        .rdata(sram_rdata));

    // Replay: one waiting load per cycle from the lowest MSHR in replay, when no hit response
    // pushes this cycle and the FIFO has room.
    logic replay;
    logic [M_W-1:0] replay_idx;
    always_comb begin
        replay = 1'b0;
        replay_idx = '0;
        for (int n = MSHRS - 1; n >= 0; n--)
            if (m_valid_q[n] && m_state_q[n] == M_REPLAY) begin
                replay = 1'b1;
                replay_idx = M_W'(n);
            end
        replay &= !resp_pending_q && int'(of_count_q) < OF_DEPTH;
    end

    // Refill requests: the lowest MSHR still waiting to request.
    always_comb begin
        refill_valid = 1'b0;
        refill_mshr = '0;
        for (int n = MSHRS - 1; n >= 0; n--)
            if (m_valid_q[n] && m_state_q[n] == M_WAIT_REQ) begin
                refill_valid = 1'b1;
                refill_mshr = M_W'(n);
            end
        refill_line = m_line_q[refill_mshr];
    end

    assign wb_valid = wb_count_q != 0;
    assign wb_addr = wb_addr_q[wb_head_q];
    assign wb_data = wb_data_q[wb_head_q];
    assign wb_strb = wb_strb_q[wb_head_q];
    assign out_valid = of_count_q != 0;
    assign out_tag = of_tag_q[of_head_q];
    assign out_data = of_data_q[of_head_q];
    assign idle = m_valid_q == '0 && wb_count_q == 0 && of_count_q == 0 && !resp_pending_q;

    logic of_push, of_pop;
    logic [TAG_W-1:0] of_push_tag;
    logic [DATA_W-1:0] of_push_data;
    always_comb begin
        of_push = resp_pending_q || replay;
        of_push_tag = resp_pending_q ? resp_tag_q : m_wtag_q[replay_idx][W_W'(m_next_q[replay_idx])];
        of_push_data = resp_pending_q ? (resp_load_q ? sram_rdata : '0)
                                      : m_buf_q[replay_idx][m_wsub_q[replay_idx][W_W'(m_next_q[replay_idx])]];
        of_pop = out_valid && out_ready;
    end

    assign ev_load_hit = accept && !in_store && hit;
    assign ev_store_hit = accept && in_store && hit;
    assign ev_store_miss = accept && in_store && !hit;
    assign ev_primary_miss = accept && !in_store && !hit && !pend;
    assign ev_secondary_miss = accept && !in_store && !hit && pend;
    assign ev_blocked = in_valid && !in_ready;
    // Why a request waits, first match: a fill beat holds the SRAM; no room for the response; an
    // ordering wait (a store to a line being refilled, a miss to a line in the write buffer); the
    // write buffer is full; the line's MSHR has no secondary slot or is replaying; all MSHRs busy.
    localparam int BLOCK_FILL = 0, BLOCK_RESPONSE = 1, BLOCK_ORDER = 2, BLOCK_WB_FULL = 3,
                   BLOCK_SECONDARY = 4, BLOCK_MSHR = 5;
    always_comb begin
        ev_block = '0;
        if (in_valid && !in_ready) begin
            if ((in_store || hit) && fill_valid) ev_block[BLOCK_FILL] = 1'b1;
            else if ((in_store || hit) && !immediate_ok) ev_block[BLOCK_RESPONSE] = 1'b1;
            else if (in_store && pend) ev_block[BLOCK_ORDER] = 1'b1;
            else if (in_store) ev_block[BLOCK_WB_FULL] = 1'b1;
            else if (pend) ev_block[BLOCK_SECONDARY] = 1'b1;
            else if (!free_m) ev_block[BLOCK_MSHR] = 1'b1;
            else ev_block[BLOCK_ORDER] = 1'b1;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int s = 0; s < SETS; s++) begin
                valid_q[s] <= '0;
                rr_q[s] <= '0;
            end
            m_valid_q <= '0;
            for (int n = 0; n < MSHRS; n++) begin
                m_state_q[n] <= M_WAIT_REQ;
                m_count_q[n] <= '0;
                m_next_q[n] <= '0;
            end
            wb_count_q <= '0;
            wb_head_q <= '0;
            wb_tail_q <= '0;
            of_count_q <= '0;
            of_head_q <= '0;
            of_tail_q <= '0;
            resp_pending_q <= 1'b0;
            resp_load_q <= 1'b0;
            resp_tag_q <= '0;
        end else begin
            // Response of an accepted hit or store, next cycle.
            resp_pending_q <= accept && (in_store || hit);
            resp_load_q <= !in_store;
            resp_tag_q <= in_tag;
            // Output FIFO.
            if (of_push) begin
                of_tag_q[of_tail_q] <= of_push_tag;
                of_data_q[of_tail_q] <= of_push_data;
                of_tail_q <= of_tail_q + 1'b1;
            end
            if (of_pop) of_head_q <= of_head_q + 1'b1;
            of_count_q <= of_count_q + OF_W'(of_push) - OF_W'(of_pop);
            // Write buffer.
            if (accept && in_store) begin
                wb_addr_q[wb_tail_q] <= in_addr;
                wb_data_q[wb_tail_q] <= in_wdata;
                wb_strb_q[wb_tail_q] <= in_wstrb;
                wb_tail_q <= (int'(wb_tail_q) == WB_DEPTH - 1) ? '0 : wb_tail_q + 1'b1;
            end
            if (wb_valid && wb_ready)
                wb_head_q <= (int'(wb_head_q) == WB_DEPTH - 1) ? '0 : wb_head_q + 1'b1;
            wb_count_q <= wb_count_q + WB_W'(accept && in_store) - WB_W'(wb_valid && wb_ready);
            // Misses.
            if (accept && !in_store && !hit) begin
                if (pend) begin
                    m_wtag_q[pend_idx][W_W'(m_count_q[pend_idx])] <= in_tag;
                    m_wsub_q[pend_idx][W_W'(m_count_q[pend_idx])] <= in_sub;
                    m_count_q[pend_idx] <= m_count_q[pend_idx] + 1'b1;
                end else begin
                    m_valid_q[free_idx] <= 1'b1;
                    m_state_q[free_idx] <= M_WAIT_REQ;
                    m_line_q[free_idx] <= in_line;
                    m_wtag_q[free_idx][0] <= in_tag;
                    m_wsub_q[free_idx][0] <= in_sub;
                    m_count_q[free_idx] <= CNT_W'(1);
                    m_next_q[free_idx] <= '0;
                end
            end
            if (refill_valid && refill_ready) m_state_q[refill_mshr] <= M_WAIT_FILL;
            // Fill beats.
            if (fill_valid) begin
                m_buf_q[fill_mshr][fill_sub] <= fill_data;
                if (fill_first) begin
                    valid_q[fill_set][fill_way] <= 1'b0;
                    rr_q[fill_set] <= rr_q[fill_set] + 1'b1;
                    m_way_q[fill_mshr] <= fill_way;
                    m_state_q[fill_mshr] <= M_FILLING;
                end
                if (fill_last) begin
                    valid_q[fill_set][fill_way] <= 1'b1;
                    m_state_q[fill_mshr] <= M_REPLAY;
                end
            end
            // Replay.
            if (replay) begin
                m_next_q[replay_idx] <= m_next_q[replay_idx] + 1'b1;
                if (m_next_q[replay_idx] + 1'b1 == m_count_q[replay_idx]) m_valid_q[replay_idx] <= 1'b0;
            end
        end
    end

`ifndef SYNTHESIS
    always_ff @(posedge clk) if (rst_n) begin
        if (fill_valid)
            assert(m_valid_q[fill_mshr] && m_state_q[fill_mshr] != M_WAIT_REQ && m_state_q[fill_mshr] != M_REPLAY)
                else $fatal(1, "Fill beat for an MSHR that is not waiting for one");
        if (fill_valid && fill_first)
            assert(fill_sub == '0) else $fatal(1, "Fill must start with the first beat");
        if (of_push) assert(int'(of_count_q) < OF_DEPTH || of_pop) else $fatal(1, "Bank output FIFO overflow");
        // After its last fill beat a line is valid while its MSHR still replays its waiters.
        if (accept && !in_store && hit && pend)
            assert(m_state_q[pend_idx] == M_REPLAY) else $fatal(1, "A line is valid while its fill is incomplete");
    end
    initial begin
        if (SUBS < 2 || LINE_BYTES % ACCESS_BYTES != 0)
            $fatal(1, "Common_dcacheBank needs a line of at least two accesses");
        if ((SETS & (SETS - 1)) != 0 || (WAYS & (WAYS - 1)) != 0 || TW < 1)
            $fatal(1, "Common_dcacheBank needs power-of-two sets and ways and a nonempty tag");
    end
`endif
endmodule
