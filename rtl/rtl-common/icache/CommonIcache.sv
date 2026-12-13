// Shared read-only instruction cache of a core (rtl-common/icache/README.md).
//
// UNITS fetch units, each behind its own one-line buffer (CommonIcacheL0), share INSTANCES =
// UNITS / SHARE cache instances: units i*SHARE .. i*SHARE+SHARE-1 use instance i (SHARE = 1:
// private caches; SHARE = UNITS: one cache for the core). An instance has BANKS line-interleaved
// banks of CAPACITY_BYTES / BANKS bytes (2 ways, LRU, LINE_BYTES lines) behind a fetch arbiter
// (round robin per bank, optional same-line merge with broadcast). All instances refill through one
// refill port (CommonIcacheBacking: the main memory's latency REFILL_LATENCY, REFILL_BYTES per beat,
// MAX_OUTSTANDING lines) on the external read port: ext_raddr is a REFILL_BYTES-beat address,
// ext_rdata arrives next cycle. The beats draw on the core's main-memory read budget, which the data
// side shares: ext_rreq (a beat waits), ext_rok (it may be addressed this cycle; 1 without a limit).
//
// Fetch port (per unit): f_req_valid/f_req_addr (word-aligned byte address of a WORDS-word
// window) are accepted when f_req_ready; the window arrives on f_rsp_valid/f_rsp_data exactly one
// cycle later and must be taken. A request that is not accepted may be changed or dropped.
// f_req_valid must not depend on f_req_ready.
//
// L0_CONTEXTS > 1 (GPU option, 11-09): each unit has L0_CONTEXTS line buffers instead of one, and a
// request selects its buffer with f_req_ctx (GPU: the requesting warp instruction stream). 1: the
// fixed design, one line buffer per unit (f_req_ctx is ignored; such instances tie it to zero).
module CommonIcache #(
    parameter int UNITS = 1,
    parameter int WORDS = 1,
    parameter int SHARE = 1,
    parameter int BANKS = 1,
    parameter bit MERGE = 1'b1,
    parameter int CAPACITY_BYTES = 1024,
    parameter int LINE_BYTES = 32,
    parameter int MSHRS = 2,
    parameter int REFILL_LATENCY = 50,
    parameter int REFILL_BYTES = 16,
    parameter int MAX_OUTSTANDING = 8,
    parameter int AW = 16,
    // Line buffers per fetch unit (a power of two), selected by f_req_ctx.
    parameter int L0_CONTEXTS = 1,
    localparam int CTX_W = (L0_CONTEXTS > 1) ? $clog2(L0_CONTEXTS) : 1,
    localparam int INSTANCES = UNITS / SHARE,
    localparam int WAYS = 2,
    localparam int LINE_BITS = LINE_BYTES * 8,
    localparam int LW = AW - $clog2(LINE_BYTES),
    localparam int SETS = CAPACITY_BYTES / (LINE_BYTES * WAYS * BANKS),
    localparam int BANK_BITS = $clog2(BANKS),
    localparam int BEATS = LINE_BYTES / REFILL_BYTES,
    localparam int BEAT_BITS = REFILL_BYTES * 8,
    localparam int BEAT_W = (BEATS > 1) ? $clog2(BEATS) : 1,
    localparam int M_W = (MSHRS > 1) ? $clog2(MSHRS) : 1,
    localparam int B_W = (BANKS > 1) ? $clog2(BANKS) : 1,
    localparam int REQUESTERS = INSTANCES * BANKS,
    localparam int EXT_AW = LW + $clog2(BEATS),
    // Event bits per unit and per bank (README.md, counters).
    localparam int UNIT_EVENTS = 11,
    localparam int BANK_EVENTS = 6
) (
    input logic clk,
    input logic rst_n,
    input logic [UNITS-1:0] f_req_valid,
    output logic [UNITS-1:0] f_req_ready,
    input logic [UNITS-1:0][AW-1:0] f_req_addr,
    input logic [UNITS-1:0][CTX_W-1:0] f_req_ctx,
    output logic [UNITS-1:0] f_rsp_valid,
    output logic [UNITS-1:0][WORDS*32-1:0] f_rsp_data,
    output logic ext_rreq,
    input logic ext_rok,
    output logic ext_ren,
    output logic [EXT_AW-1:0] ext_raddr,
    input logic [BEAT_BITS-1:0] ext_rdata,
    // Per unit: request, accepted, buffer hit, cache access, merged, conflict, same line, pending,
    // busy, miss, prefill. Per bank (instance-major): lookup, hit, miss allocated, miss blocked,
    // fill, refill accepted.
    output logic [UNITS-1:0][UNIT_EVENTS-1:0] ev_unit,
    output logic [REQUESTERS-1:0][BANK_EVENTS-1:0] ev_bank,
    output logic idle
);
    // Unit side.
    logic [UNITS-1:0] c_req_valid, c_req_ready, c_rsp_valid, ev_l0_hit, ev_prefill;
    logic [UNITS-1:0][LW-1:0] c_req_line;
    logic [UNITS-1:0][LINE_BITS-1:0] c_rsp_data;
    logic [UNITS-1:0] ev_merged, ev_conflict, ev_same_line, ev_pending, ev_busy, ev_miss;
    for (genvar u = 0; u < UNITS; u++) begin : g_unit
        CommonIcacheL0 #(.AW(AW), .WORDS(WORDS), .LINE_BYTES(LINE_BYTES), .CONTEXTS(L0_CONTEXTS)) u_l0 (
            .clk, .rst_n, .f_req_valid(f_req_valid[u]), .f_req_ready(f_req_ready[u]), .f_req_addr(f_req_addr[u]),
            .f_req_ctx(f_req_ctx[u]),
            .f_rsp_valid(f_rsp_valid[u]), .f_rsp_data(f_rsp_data[u]), .c_req_valid(c_req_valid[u]),
            .c_req_ready(c_req_ready[u]), .c_req_line(c_req_line[u]), .c_rsp_valid(c_rsp_valid[u]),
            .c_rsp_data(c_rsp_data[u]), .ev_l0_hit(ev_l0_hit[u]), .ev_prefill(ev_prefill[u]));
        assign ev_unit[u] = {ev_prefill[u], ev_miss[u], ev_busy[u], ev_pending[u], ev_same_line[u],
                             ev_conflict[u], ev_merged[u], c_req_valid[u] && c_req_ready[u], ev_l0_hit[u],
                             f_req_ready[u], f_req_valid[u]};
    end

    // Cache instances.
    logic [REQUESTERS-1:0] refill_valid, refill_ready, fill_valid;
    logic [REQUESTERS-1:0][LW-1:0] refill_line;
    logic [REQUESTERS-1:0][M_W-1:0] refill_mshr;
    logic [M_W-1:0] fill_mshr;
    logic [BEAT_W-1:0] fill_beat;
    logic fill_last;
    logic [BEAT_BITS-1:0] fill_data;
    for (genvar i = 0; i < INSTANCES; i++) begin : g_inst
        logic [SHARE-1:0] a_ready;
        logic [SHARE-1:0][B_W-1:0] a_bank;
        logic [BANKS-1:0] busy, lookup_valid, lookup_hit;
        logic [BANKS-1:0][MSHRS-1:0] m_valid;
        logic [BANKS-1:0][MSHRS-1:0][LW-1:0] m_line;
        logic [BANKS-1:0][LW-1:0] lookup_line;
        logic [BANKS-1:0][LINE_BITS-1:0] rd_data;
        logic [SHARE-1:0] rsp_q;
        logic [SHARE-1:0][B_W-1:0] rsp_bank_q;
        CommonIcacheArbiter #(.PORTS(SHARE), .BANKS(BANKS), .LW(LW), .MSHRS(MSHRS), .MERGE(MERGE)) u_arb (
            .clk, .rst_n, .req_valid(c_req_valid[i*SHARE +: SHARE]), .req_line(c_req_line[i*SHARE +: SHARE]),
            .req_ready(a_ready), .req_bank(a_bank), .bank_busy(busy), .bank_m_valid(m_valid), .bank_m_line(m_line),
            .lookup_valid, .lookup_line, .lookup_hit, .ev_merged(ev_merged[i*SHARE +: SHARE]),
            .ev_conflict(ev_conflict[i*SHARE +: SHARE]), .ev_same_line(ev_same_line[i*SHARE +: SHARE]),
            .ev_pending(ev_pending[i*SHARE +: SHARE]), .ev_busy(ev_busy[i*SHARE +: SHARE]),
            .ev_miss(ev_miss[i*SHARE +: SHARE]));
        for (genvar b = 0; b < BANKS; b++) begin : g_bank
            localparam int R = i * BANKS + b;
            CommonIcacheBank #(.LW(LW), .BANK_BITS(BANK_BITS), .SETS(SETS), .MSHRS(MSHRS), .LINE_BITS(LINE_BITS),
                               .BEATS(BEATS)) u_bank (
                .clk, .rst_n, .lookup_valid(lookup_valid[b]), .lookup_line(lookup_line[b]),
                .lookup_hit(lookup_hit[b]), .busy(busy[b]), .m_valid(m_valid[b]), .m_line(m_line[b]),
                .rd_data(rd_data[b]), .refill_valid(refill_valid[R]), .refill_ready(refill_ready[R]),
                .refill_line(refill_line[R]), .refill_mshr(refill_mshr[R]), .fill_valid(fill_valid[R]),
                .fill_mshr, .fill_beat, .fill_last, .fill_data, .ev(ev_bank[R]));
        end
        // Responses: one cycle after acceptance, from the bank that served the port.
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                rsp_q <= '0;
                rsp_bank_q <= '0;
            end else begin
                rsp_q <= a_ready;
                rsp_bank_q <= a_bank;
            end
        end
        for (genvar s = 0; s < SHARE; s++) begin : g_port
            assign c_req_ready[i*SHARE + s] = a_ready[s];
            assign c_rsp_valid[i*SHARE + s] = rsp_q[s];
            assign c_rsp_data[i*SHARE + s] = rd_data[rsp_bank_q[s]];
        end
    end

    logic backing_idle;
    CommonIcacheBacking #(.LW(LW), .REQUESTERS(REQUESTERS), .MSHRS(MSHRS), .BEATS(BEATS), .BEAT_BITS(BEAT_BITS),
                          .REFILL_LATENCY(REFILL_LATENCY), .MAX_OUTSTANDING(MAX_OUTSTANDING)) u_backing (
        .clk, .rst_n, .refill_valid, .refill_ready, .refill_line, .refill_mshr, .fill_valid, .fill_mshr,
        .fill_beat, .fill_last, .fill_data, .ext_rreq, .ext_rok, .ext_ren, .ext_raddr, .ext_rdata,
        .idle(backing_idle));
    assign idle = backing_idle && refill_valid == '0;

`ifndef SYNTHESIS
    initial begin
        if (UNITS < 1 || SHARE < 1 || UNITS % SHARE != 0)
            $fatal(1, "CommonIcache: SHARE must divide UNITS");
        if (BANKS < 1 || (BANKS & (BANKS - 1)) != 0 || SETS < 1 || (SETS & (SETS - 1)) != 0 ||
            CAPACITY_BYTES != SETS * LINE_BYTES * WAYS * BANKS)
            $fatal(1, "CommonIcache: CAPACITY_BYTES / (LINE_BYTES * 2 * BANKS) must be a power of two >= 1");
        if (LINE_BYTES < 8 || (LINE_BYTES & (LINE_BYTES - 1)) != 0 || REFILL_BYTES < 4 ||
            (REFILL_BYTES & (REFILL_BYTES - 1)) != 0 || REFILL_BYTES > LINE_BYTES)
            $fatal(1, "CommonIcache: line and refill beat must be powers of two, 4 <= beat <= line");
        if (MSHRS < 1)
            $fatal(1, "CommonIcache: MSHRS >= 1");
    end
    // Whole-run totals of the events, printed at the end with +ICACHE_STATS.
    longint unsigned unit_total [UNIT_EVENTS], bank_total [BANK_EVENTS];
    always_ff @(posedge clk or negedge rst_n) if (!rst_n) begin
        for (int e = 0; e < UNIT_EVENTS; e++) unit_total[e] <= 0;
        for (int e = 0; e < BANK_EVENTS; e++) bank_total[e] <= 0;
    end else begin
        for (int e = 0; e < UNIT_EVENTS; e++) begin
            longint unsigned n;
            n = 0;
            for (int u = 0; u < UNITS; u++) n += longint'(ev_unit[u][e]);
            unit_total[e] <= unit_total[e] + n;
        end
        for (int e = 0; e < BANK_EVENTS; e++) begin
            longint unsigned n;
            n = 0;
            for (int r = 0; r < REQUESTERS; r++) n += longint'(ev_bank[r][e]);
            bank_total[e] <= bank_total[e] + n;
        end
    end
    final if ($test$plusargs("ICACHE_STATS")) begin
        $display("[icache] {\"requests\":%0d,\"accepted\":%0d,\"l0_hits\":%0d,\"accesses\":%0d,\"merged\":%0d,%s",
                 unit_total[0], unit_total[1], unit_total[2], unit_total[3], unit_total[4],
                 $sformatf("\"wait_conflict\":%0d,\"wait_same_line\":%0d,\"wait_pending\":%0d,\"wait_busy\":%0d,%s",
                           unit_total[5], unit_total[6], unit_total[7], unit_total[8],
                           $sformatf("\"wait_miss\":%0d,\"prefills\":%0d,\"lookups\":%0d,\"hits\":%0d,%s",
                                     unit_total[9], unit_total[10], bank_total[0], bank_total[1],
                                     $sformatf("\"misses\":%0d,\"misses_blocked\":%0d,\"fills\":%0d}",
                                               bank_total[2], bank_total[3], bank_total[4]))));
    end
`endif
endmodule
