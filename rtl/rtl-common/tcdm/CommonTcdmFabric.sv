/* verilator lint_off DECLFILENAME */
// Source-independent fabric of the scratchpad organization: NRQ 32-bit word requesters in front of
// a cluster-shared word-interleaved TCDM (Common_tcdm), a DMA engine (Common_tcdmDma) and the
// external-memory model (Common_l2Model). The request sources (MIMD cores, wide RVV/GPU sources)
// sit above it (Common_tcdmL1, Common_dsideWideL1 BACKEND = 1) and own their completion order.
//
// Requesters. A requester offers at most one word access per cycle (rq_valid, rq_we, byte address,
// data in its byte lanes, byte strobes, an opaque tag); the access is accepted in a cycle with
// rq_valid && rq_ready and is not sticky (a requester may change or drop an access that was not
// accepted). The address selects one of three apertures:
//   * TCDM_BASE .. TCDM_BASE + TCDM_BYTES - 1: the scratchpad, single-cycle (a load granted in
//     cycle t returns in t + 1; conflicts at a bank stall the requester). REGIONS > 1 splits it into
//     private regions of TCDM_BYTES / REGIONS bytes, region r (from TCDM_BASE + r * TCDM_BYTES /
//     REGIONS) in its own BANKS / REGIONS banks; requester i belongs to region i / RQ_PER_REGION and
//     may only access that region (simulation assertion), so sources never meet at a bank; the DMA
//     reaches every region. DMA_BROADCAST = 1 (with REGIONS > 1) adds the DMA's broadcast
//     (Common_tcdmDma BCAST register);
//   * DMA_BASE .. DMA_BASE + 255: the DMA registers (word accesses; reads return in t + 1);
//   * every other address below 2^AW: external memory, at the external memory's latency (a word
//     read is one external beat request; a word store one write beat).
// Sources. Every REG_STRIDE consecutive requesters form one source (NRQ / REG_STRIDE sources). A
// source has one DMA register port, i.e. one staging copy of the DMA registers (at most one of its
// requesters may access the register window in a cycle), and its external stores wait until its
// external loads have returned (a younger store must not overtake an older load of the same
// address). An external store is performed when it is granted the write port, a TCDM store when its
// bank grants it, so no store is ever pending.
// Responses. Loads answer on two channels, each with the requester's tag: the one-cycle channel
// (r1_*, per requester: the TCDM load or DMA register read accepted in the previous cycle) and the
// external channel (rx_*, at most one word per cycle, the requester index and tag of an external
// load); the two are not ordered with respect to each other. The requesters' external reads, the
// DMA's burst reads and both sides' writes share the external port round robin.
// External reads in flight: the external memory has no request cap (Common_l2Model). The DMA keeps at
// most DMA_OUTSTANDING burst reads in flight (its own budget); a source's word reads are bounded by
// the source itself, SRC_LOADS each (the MIMD core's load tags, a wide source's completion slots
// times its lanes; simulation assertion), and by the latency and the read bandwidth (one external
// beat per word read). The memory's read queue is sized to the sum (rtl-common/tcdm/README.md,
// "External memory").
// idle: no DMA work, no external access in flight; core_idle: no requester's external load in
// flight (independent of the DMA, for barriers that must not wait for prefetches).
// MEASURE_ENABLE: measure holds the counter set tcdm of the events below (names, units and meanings:
// rtl-common/measure/counter_sets.hpp) and measure_set its id; 0 and set 0 without MEASURE_ENABLE.
module Common_tcdmFabric #(
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    parameter int NRQ = 8,                          // word requesters
    parameter int REG_STRIDE = 1,                   // requesters per source (one DMA register port each)
    parameter int REGIONS = 1,                      // private TCDM regions (1: shared)
    parameter int RQ_PER_REGION = 1,                // requesters per private region (REGIONS > 1)
    parameter int XTAG_W = 3,                       // requester tag returned with a load's word
    parameter int SRC_LOADS = 8,                    // external loads a source can have in flight (its own bound)
    parameter int AW = 16,                          // external byte address width
    parameter int BEAT_BYTES = 32,                  // external port width (4P bytes)
    parameter logic [31:0] TCDM_BASE = 32'h1000_0000,
    parameter int TCDM_BYTES = 65536,
    parameter int BANKS = 16,
    parameter bit DMA_BROADCAST = 1'b0,             // broadcast DMA commands (needs REGIONS > 1)
    parameter logic [31:0] DMA_BASE = 32'h1100_0000,
    parameter int DMA_QUEUE = 4,
    parameter int DMA_BURST = 8,
    parameter int DMA_FIFO = 8,
    parameter int DMA_CONC = 1,                     // DMA commands in flight (Common_tcdmDma CONC)
    parameter int L2_LATENCY = 50,
    parameter int DMA_OUTSTANDING = 8,              // the DMA's burst reads in flight (Common_tcdmDma L2_OUTSTANDING)
    parameter int EXT_BW_BYTES = 0,                 // external bandwidth limit of the L2 model (0: none)
    parameter int IREF_BYTES = 0,                   // instruction refill beat sharing its read budget (0: none)
    parameter bit MEASURE_ENABLE = 1'b0,
    localparam int NSRC = NRQ / REG_STRIDE,
    localparam int RQ_W = (NRQ > 1) ? $clog2(NRQ) : 1,
    localparam int BAW = AW - $clog2(BEAT_BYTES),
    localparam int LANES = BEAT_BYTES / 4,
    localparam int DATA_W = BEAT_BYTES * 8,
    localparam int EV_W = $clog2(NRQ + 1)
) (
    input  logic clk,
    input  logic rst_n,
    input  logic [NRQ-1:0]             rq_valid,
    output logic [NRQ-1:0]             rq_ready,
    input  logic [NRQ-1:0]             rq_we,
    input  logic [NRQ-1:0][31:0]       rq_addr,
    input  logic [NRQ-1:0][31:0]       rq_wdata,
    input  logic [NRQ-1:0][3:0]        rq_wstrb,
    input  logic [NRQ-1:0][XTAG_W-1:0] rq_tag,
    output logic [NRQ-1:0]             r1_valid,
    output logic [NRQ-1:0][XTAG_W-1:0] r1_tag,
    output logic [NRQ-1:0][31:0]       r1_data,
    output logic                       rx_valid,
    output logic [RQ_W-1:0]            rx_rq,
    output logic [XTAG_W-1:0]          rx_tag,
    output logic [31:0]                rx_data,
    output logic [BAW-1:0]             ext_raddr,
    input  logic [DATA_W-1:0]          ext_rdata,
    output logic                       ext_we,
    output logic [BAW-1:0]             ext_waddr,
    output logic [DATA_W-1:0]          ext_wdata,
    output logic [BEAT_BYTES-1:0]      ext_wstrb,
    output logic                       tohost_valid,
    output logic [31:0]                tohost_data,
    // Main-memory read budget of the instruction cache's refills (Common_l2Model).
    input  logic                       iref_req,
    output logic                       iref_ok,
    output logic                       idle,
    output logic                       core_idle,
    output logic                       dma_busy,
    output logic                       dma_error,
    // Events of this cycle (counts).
    output logic [EV_W-1:0]            ev_tcdm_grant,     // requester TCDM accesses granted
    output logic [EV_W-1:0]            ev_tcdm_refused,   // requester TCDM requests not granted (conflicts)
    output logic [EV_W-1:0]            ev_loads,          // requester loads accepted (any aperture)
    output logic [EV_W-1:0]            ev_stores,         // requester stores accepted (any aperture)
    output logic [1:0]                 ev_dma_beats,      // DMA external beats (read data + writes)
    output logic [EV_W-1:0]            ev_l2_core,        // requester external accesses accepted
    output logic [$clog2(LANES+1)-1:0] ev_dma_refused,    // DMA wide-port lanes refused
    output logic [255:0]               measure,
    output logic [7:0]                 measure_set
);
    localparam int TCDM_WORDS = TCDM_BYTES / 4;
    localparam int TW = $clog2(TCDM_WORDS);
    localparam int TB_W = $clog2(TCDM_BYTES);
    localparam int NREQ = NRQ + LANES;
    localparam int L_W = (LANES > 1) ? $clog2(LANES) : 1;
    localparam int ID_W = 1 + RQ_W + XTAG_W + L_W;         // {dma, requester, tag, lane}
    localparam int LEN_W = $clog2(DMA_BURST + 1);
    localparam int A_W = $clog2(NRQ + 2);                  // round-robin pointers over NRQ + 1 requesters
    localparam int LC_W = $clog2(SRC_LOADS + 1);
    localparam int L2_READS = DMA_OUTSTANDING + NSRC * SRC_LOADS;   // reads in flight at the memory, at most
    localparam int RS_W = (REG_STRIDE > 1) ? $clog2(REG_STRIDE) : 1;
    // The source (DMA register port, external-load count) of requester i, and requester k of source g.
    function automatic int src_of(input int i);
        return i / REG_STRIDE;
    endfunction
    function automatic int rq_of(input int g, input int k);
        return g * REG_STRIDE + k;
    endfunction

    // Apertures.
    logic [NRQ-1:0] a_tcdm, a_dma, a_l2;
    always_comb
        for (int i = 0; i < NRQ; i++) begin
            a_tcdm[i] = (rq_addr[i] >> TB_W) == (TCDM_BASE >> TB_W);
            a_dma[i] = rq_addr[i][31:8] == DMA_BASE[31:8];
            a_l2[i] = !a_tcdm[i] && !a_dma[i];
        end

    // ------------------------------------------------------------------------------------
    // TCDM and its requesters: word requesters 0..NRQ-1, DMA lanes NRQ..NRQ+LANES-1.
    // ------------------------------------------------------------------------------------
    logic [NREQ-1:0] x_valid, x_grant, x_we, x_rsp_valid;
    logic [NREQ-1:0][TW-1:0] x_word;
    logic [NREQ-1:0][31:0] x_wdata, x_rsp_data;
    logic [NREQ-1:0][3:0] x_wstrb;
    logic [BANKS-1:0] x_conflict_unused;
    logic [LANES-1:0] d_t_valid, d_t_grant, d_t_rvalid;
    logic d_t_we;
    logic [LANES-1:0][TW-1:0] d_t_word;
    logic [LANES-1:0][31:0] d_t_wdata, d_t_rdata;
    logic [NREQ-1:0][REGIONS-1:0] x_rmask, x_grant_rg;
    logic [LANES-1:0][REGIONS-1:0] d_t_rmask, d_t_grant_rg;
    always_comb begin
        for (int i = 0; i < NRQ; i++) begin
            x_valid[i] = rq_valid[i] && a_tcdm[i];
            x_we[i] = rq_we[i];
            x_word[i] = TW'(rq_addr[i][TB_W-1:2]);
            x_wdata[i] = rq_wdata[i];
            x_wstrb[i] = rq_wstrb[i];
            x_rmask[i] = '0;
        end
        for (int w = 0; w < LANES; w++) begin
            x_valid[NRQ + w] = d_t_valid[w];
            x_we[NRQ + w] = d_t_we;
            x_word[NRQ + w] = d_t_word[w];
            x_wdata[NRQ + w] = d_t_wdata[w];
            x_wstrb[NRQ + w] = 4'hf;
            x_rmask[NRQ + w] = d_t_rmask[w];
            d_t_grant_rg[w] = x_grant_rg[NRQ + w];
            d_t_grant[w] = x_grant[NRQ + w];
            d_t_rvalid[w] = x_rsp_valid[NRQ + w];
            d_t_rdata[w] = x_rsp_data[NRQ + w];
        end
    end
    Common_tcdm #(.BANKS(BANKS), .WORDS(TCDM_WORDS), .NREQ(NREQ), .REGIONS(REGIONS)) u_tcdm (
        .clk, .rst_n, .req_valid(x_valid), .req_grant(x_grant), .req_we(x_we), .req_word(x_word),
        .req_wdata(x_wdata), .req_wstrb(x_wstrb), .rsp_valid(x_rsp_valid), .rsp_data(x_rsp_data),
        .req_rmask(x_rmask), .req_grant_rg(x_grant_rg),
        .ev_conflict(x_conflict_unused));

    // ------------------------------------------------------------------------------------
    // DMA engine: one register port per source, wide TCDM port, external requests.
    // ------------------------------------------------------------------------------------
    logic [NSRC-1:0] r_valid, r_we, r_ready, r_rvalid;
    logic [NSRC-1:0][7:0] r_off;
    logic [NSRC-1:0][31:0] r_wdata, r_rdata;
    logic [NSRC-1:0][RS_W-1:0] r_sel, r_sel_q;              // the source's requester at its register port
    logic d_rreq_valid, d_rreq_ready, d_rrsp_valid, d_rrsp_ready, d_wreq_valid, d_wreq_grant;
    logic [BAW-1:0] d_rreq_beat, d_wreq_beat;
    logic [LEN_W-1:0] d_rreq_len;
    logic [DATA_W-1:0] d_wreq_data;
    logic [BEAT_BYTES-1:0] d_wreq_strb;
    logic [31:0] d_done_unused;
    logic [LANES-1:0] d_lane_refused;
    always_comb
        for (int g = 0; g < NSRC; g++) begin
            r_valid[g] = 1'b0;
            r_sel[g] = '0;
            for (int k = REG_STRIDE - 1; k >= 0; k--)
                if (rq_valid[rq_of(g, k)] && a_dma[rq_of(g, k)]) begin
                    r_valid[g] = 1'b1;
                    r_sel[g] = RS_W'(k);
                end
            r_we[g] = rq_we[rq_of(g, int'(r_sel[g]))];
            r_off[g] = rq_addr[rq_of(g, int'(r_sel[g]))][7:0];
            r_wdata[g] = rq_wdata[rq_of(g, int'(r_sel[g]))];
        end
    // External read channel shared by the requesters and the DMA.
    logic l2_rreq_valid, l2_rreq_ready, l2_rrsp_valid, l2_rrsp_last;
    logic [BAW-1:0] l2_rreq_beat;
    logic [LEN_W-1:0] l2_rreq_len, l2_rrsp_idx;
    logic [ID_W-1:0] l2_rreq_id, l2_rrsp_id;
    logic [DATA_W-1:0] l2_rrsp_data;
    logic l2_wreq_valid, l2_wreq_ready, l2_idle;
    logic [BAW-1:0] l2_wreq_beat;
    logic [DATA_W-1:0] l2_wreq_data;
    logic [BEAT_BYTES-1:0] l2_wreq_strb;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [$clog2(L2_READS+1)-1:0] l2_queue_count_unused;
    /* verilator lint_on UNUSEDSIGNAL */
    assign d_rrsp_valid = l2_rrsp_valid && l2_rrsp_id[ID_W-1];

    Common_tcdmDma #(.SRC(NSRC), .LANES(LANES), .AW(AW), .TCDM_WORDS(TCDM_WORDS), .TCDM_BASE(TCDM_BASE),
                     .DMA_BASE(DMA_BASE), .QUEUE(DMA_QUEUE), .BURST(DMA_BURST), .FIFO(DMA_FIFO),
                     .OUT_DEPTH(4), .L2_OUTSTANDING(DMA_OUTSTANDING), .REGIONS(REGIONS),
                     .BROADCAST(DMA_BROADCAST), .CONC(DMA_CONC)) u_dma (
        .clk, .rst_n, .reg_valid(r_valid), .reg_we(r_we), .reg_off(r_off), .reg_wdata(r_wdata),
        .reg_ready(r_ready), .reg_rvalid(r_rvalid), .reg_rdata(r_rdata),
        .t_valid(d_t_valid), .t_we(d_t_we), .t_word(d_t_word), .t_wdata(d_t_wdata), .t_grant(d_t_grant),
        .t_rmask(d_t_rmask), .t_grant_rg(d_t_grant_rg),
        .t_rvalid(d_t_rvalid), .t_rdata(d_t_rdata),
        .rreq_valid(d_rreq_valid), .rreq_ready(d_rreq_ready), .rreq_beat(d_rreq_beat), .rreq_len(d_rreq_len),
        .rrsp_ready(d_rrsp_ready), .rrsp_valid(d_rrsp_valid), .rrsp_data(l2_rrsp_data), .rrsp_idx(l2_rrsp_idx),
        .rrsp_last(l2_rrsp_last), .wreq_valid(d_wreq_valid), .wreq_grant(d_wreq_grant), .wreq_beat(d_wreq_beat), .wreq_data(d_wreq_data),
        .wreq_strb(d_wreq_strb), .busy(dma_busy), .error(dma_error), .done_count(d_done_unused),
        .ev_lane_refused(d_lane_refused));

    // ------------------------------------------------------------------------------------
    // External read arbiter (requesters' word loads, one beat each; the DMA's bursts).
    // ------------------------------------------------------------------------------------
    logic [LC_W-1:0] l2_loads_q [NSRC];
    logic [NRQ:0] rc_valid, rc_grant;
    logic [A_W-1:0] rr_read_q, rr_write_q;
    logic rsel_found;
    int rsel;
    always_comb begin
        for (int i = 0; i < NRQ; i++) rc_valid[i] = rq_valid[i] && a_l2[i] && !rq_we[i];
        rc_valid[NRQ] = d_rreq_valid;
        rsel_found = 1'b0;
        rsel = 0;
        for (int k = 1; k <= NRQ + 1; k++) begin
            int r;
            r = (int'(rr_read_q) + k) % (NRQ + 1);
            if (rc_valid[r] && !rsel_found) begin
                rsel_found = 1'b1;
                rsel = r;
            end
        end
        rc_grant = '0;
        if (rsel_found && l2_rreq_ready) rc_grant[rsel] = 1'b1;
        l2_rreq_valid = rsel_found;
        if (rsel == NRQ) begin
            l2_rreq_beat = d_rreq_beat;
            l2_rreq_len = d_rreq_len;
            l2_rreq_id = {1'b1, (ID_W-1)'(0)};
        end else begin
            l2_rreq_beat = BAW'(rq_addr[rsel] >> $clog2(BEAT_BYTES));
            l2_rreq_len = LEN_W'(1);
            l2_rreq_id = {1'b0, RQ_W'(rsel), rq_tag[rsel], (LANES > 1) ? L_W'(rq_addr[rsel] >> 2) : L_W'(0)};
        end
        d_rreq_ready = rc_grant[NRQ];
    end
    // Returned requester word.
    // A one-word beat keeps one padding bit in the ID; that bit does not select data.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [L_W-1:0] l2_ret_lane;
    /* verilator lint_on UNUSEDSIGNAL */
    assign rx_valid = l2_rrsp_valid && !l2_rrsp_id[ID_W-1];
    assign {rx_rq, rx_tag, l2_ret_lane} = l2_rrsp_id[ID_W-2:0];
    assign rx_data = l2_rrsp_data[((LANES > 1) ? int'(l2_ret_lane) : 0) * 32 +: 32];

    // ------------------------------------------------------------------------------------
    // External write arbiter (requesters' word stores, the DMA's beats); granted when selected and the
    // external memory takes a write this cycle (l2_wreq_ready, constant 1 without a bandwidth limit).
    // ------------------------------------------------------------------------------------
    logic [NRQ:0] wc_valid, wc_grant;
    logic wsel_found;
    int wsel, wlane;
    always_comb begin
        wlane = 0;
        for (int i = 0; i < NRQ; i++)
            wc_valid[i] = rq_valid[i] && a_l2[i] && rq_we[i] && l2_loads_q[src_of(i)] == '0;
        wc_valid[NRQ] = d_wreq_valid;
        wsel_found = 1'b0;
        wsel = 0;
        for (int k = 1; k <= NRQ + 1; k++) begin
            int r;
            r = (int'(rr_write_q) + k) % (NRQ + 1);
            if (wc_valid[r] && !wsel_found) begin
                wsel_found = 1'b1;
                wsel = r;
            end
        end
        wc_grant = '0;
        if (wsel_found && l2_wreq_ready) wc_grant[wsel] = 1'b1;
        l2_wreq_valid = wsel_found;
        l2_wreq_data = '0;
        l2_wreq_strb = '0;
        if (wsel == NRQ) begin
            l2_wreq_beat = d_wreq_beat;
            l2_wreq_data = d_wreq_data;
            l2_wreq_strb = d_wreq_strb;
        end else begin
            wlane = int'((rq_addr[wsel] >> 2) & 32'(LANES - 1));
            l2_wreq_beat = BAW'(rq_addr[wsel] >> $clog2(BEAT_BYTES));
            l2_wreq_data[wlane * 32 +: 32] = rq_wdata[wsel];
            l2_wreq_strb[wlane * 4 +: 4] = rq_wstrb[wsel];
        end
        d_wreq_grant = wc_grant[NRQ];
    end

    Common_l2Model #(.TOHOST_ADDR(TOHOST_ADDR), .AW(AW), .BEAT_BYTES(BEAT_BYTES), .LATENCY(L2_LATENCY), .READ_QUEUE(L2_READS),
                     .MAX_BEATS(DMA_BURST), .ID_W(ID_W), .EXT_BW_BYTES(EXT_BW_BYTES),
                     .IREF_BYTES(IREF_BYTES)) u_l2 (
        .clk, .rst_n, .rreq_valid(l2_rreq_valid), .rreq_ready(l2_rreq_ready), .rreq_beat(l2_rreq_beat),
        .rreq_len(l2_rreq_len), .rreq_id(l2_rreq_id), .rrsp_ready(d_rrsp_ready), .rrsp_valid(l2_rrsp_valid),
        .rrsp_data(l2_rrsp_data),
        .rrsp_id(l2_rrsp_id), .rrsp_idx(l2_rrsp_idx), .rrsp_last(l2_rrsp_last),
        .wreq_valid(l2_wreq_valid), .wreq_ready(l2_wreq_ready), .wreq_beat(l2_wreq_beat), .wreq_data(l2_wreq_data), .wreq_strb(l2_wreq_strb),
        .ext_raddr, .ext_rdata, .ext_we, .ext_waddr, .ext_wdata, .ext_wstrb, .iref_req, .iref_ok,
        .tohost_valid, .tohost_data, .idle(l2_idle), .queue_count(l2_queue_count_unused));

    // ------------------------------------------------------------------------------------
    // Acceptance, one-cycle responses, external loads in flight per source.
    // ------------------------------------------------------------------------------------
    logic [NRQ-1:0] acc, acc_load, acc_store, r1_acc;
    logic [NRQ-1:0][XTAG_W-1:0] r1_tag_q;
    logic [NSRC-1:0] src_l2_load, src_l2_ret;
    always_comb begin
        for (int i = 0; i < NRQ; i++) begin
            rq_ready[i] = a_tcdm[i] ? x_grant[i] :
                          a_dma[i] ? (r_ready[src_of(i)] && rq_of(src_of(i), int'(r_sel[src_of(i)])) == i) :
                          (rq_we[i] ? wc_grant[i] : rc_grant[i]);
            acc[i] = rq_valid[i] && rq_ready[i];
            acc_load[i] = acc[i] && !rq_we[i];
            acc_store[i] = acc[i] && rq_we[i];
            r1_acc[i] = acc_load[i] && !a_l2[i];
            r1_valid[i] = x_rsp_valid[i] ||
                          (r_rvalid[src_of(i)] && rq_of(src_of(i), int'(r_sel_q[src_of(i)])) == i);
            r1_data[i] = x_rsp_valid[i] ? x_rsp_data[i] : r_rdata[src_of(i)];
        end
        src_l2_load = '0;
        src_l2_ret = '0;
        for (int i = 0; i < NRQ; i++) if (acc_load[i] && a_l2[i]) src_l2_load[src_of(i)] = 1'b1;
        if (rx_valid) src_l2_ret[src_of(int'(rx_rq))] = 1'b1;
    end
    assign r1_tag = r1_tag_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rr_read_q <= '0;
            rr_write_q <= '0;
            r_sel_q <= '0;
            for (int g = 0; g < NSRC; g++) l2_loads_q[g] <= '0;
        end else begin
            if (rsel_found && l2_rreq_ready) rr_read_q <= A_W'(rsel);
            if (wsel_found && l2_wreq_ready) rr_write_q <= A_W'(wsel);
            for (int g = 0; g < NSRC; g++) begin
                l2_loads_q[g] <= l2_loads_q[g] + LC_W'(src_l2_load[g]) - LC_W'(src_l2_ret[g]);
                if (r_valid[g] && r_ready[g] && !r_we[g]) r_sel_q[g] <= r_sel[g];
            end
        end
    end
    always_ff @(posedge clk)
        for (int i = 0; i < NRQ; i++)
            if (r1_acc[i]) r1_tag_q[i] <= rq_tag[i];
    logic any_l2_loads;
    always_comb begin
        any_l2_loads = 1'b0;
        for (int g = 0; g < NSRC; g++) any_l2_loads |= l2_loads_q[g] != '0;
    end
    assign idle = !dma_busy && l2_idle && !any_l2_loads;
    assign core_idle = !any_l2_loads;

    // Events.
    always_comb begin
        ev_tcdm_grant = '0; ev_tcdm_refused = '0; ev_loads = '0; ev_stores = '0; ev_l2_core = '0; ev_dma_refused = '0;
        for (int i = 0; i < NRQ; i++) begin
            ev_tcdm_grant += EV_W'(x_valid[i] && x_grant[i]);
            ev_tcdm_refused += EV_W'(x_valid[i] && !x_grant[i]);
            ev_loads += EV_W'(acc_load[i]);
            ev_stores += EV_W'(acc_store[i]);
            ev_l2_core += EV_W'(acc[i] && a_l2[i]);
        end
        for (int w = 0; w < LANES; w++) ev_dma_refused += ($clog2(LANES+1))'(d_lane_refused[w]);
        ev_dma_beats = 2'(d_rrsp_valid) + 2'(d_wreq_valid && d_wreq_grant);
    end

    // Counter set tcdm (names, units and meanings: rtl-common/measure/counter_sets.hpp): the events above.
    if (MEASURE_ENABLE) begin : g_measure
        localparam logic [7:0] MEASURE_SET = 8'd4;
        localparam int unsigned M_TCDM_ACCESSES = 0, M_TCDM_CONFLICTS = 1, M_LOADS = 2, M_STORES = 3, M_DMA_BEATS = 4,
            M_DMA_BUSY_CYCLES = 5, M_L2_CORE_ACCESSES = 6, M_DMA_LANE_CONFLICTS = 7;
        localparam int unsigned M_WORDS = 8;
        logic [31:0] counters [0:M_WORDS-1];
        for (genvar k = 0; k < M_WORDS; k++) begin : g_out
            assign measure[k*32 +: 32] = counters[k];
        end
        assign measure_set = MEASURE_SET;
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                for (int k = 0; k < M_WORDS; k++) counters[k] <= '0;
            end else begin
                counters[M_TCDM_ACCESSES] <= counters[M_TCDM_ACCESSES] + 32'(ev_tcdm_grant);
                counters[M_TCDM_CONFLICTS] <= counters[M_TCDM_CONFLICTS] + 32'(ev_tcdm_refused);
                counters[M_LOADS] <= counters[M_LOADS] + 32'(ev_loads);
                counters[M_STORES] <= counters[M_STORES] + 32'(ev_stores);
                counters[M_DMA_BEATS] <= counters[M_DMA_BEATS] + 32'(ev_dma_beats);
                counters[M_DMA_BUSY_CYCLES] <= counters[M_DMA_BUSY_CYCLES] + 32'(dma_busy);
                counters[M_L2_CORE_ACCESSES] <= counters[M_L2_CORE_ACCESSES] + 32'(ev_l2_core);
                counters[M_DMA_LANE_CONFLICTS] <= counters[M_DMA_LANE_CONFLICTS] + 32'(ev_dma_refused);
            end
        end
    end else begin : g_no_measure
        assign measure = '0;
        assign measure_set = '0;
    end

`ifndef SYNTHESIS
    initial begin
        if ((TCDM_BYTES & (TCDM_BYTES - 1)) != 0 || (TCDM_BASE & 32'(TCDM_BYTES - 1)) != 0)
            $fatal(1, "Common_tcdmFabric: TCDM_BYTES must be a power of two and TCDM_BASE aligned to it");
        if (DMA_BASE[7:0] != 8'd0 || !((64'(DMA_BASE) + 64'd256 <= 64'(TCDM_BASE)) ||
                                       (64'(TCDM_BASE) + 64'(TCDM_BYTES) <= 64'(DMA_BASE))))
            $fatal(1, "Common_tcdmFabric: DMA_BASE must be 256-byte aligned and outside the TCDM aperture");
        if (BEAT_BYTES < 4 || (BEAT_BYTES & (BEAT_BYTES - 1)) != 0 || AW <= $clog2(BEAT_BYTES))
            $fatal(1, "Common_tcdmFabric: BEAT_BYTES a power of two >= 4 and AW > log2(BEAT_BYTES)");
        if (REG_STRIDE < 1 || NRQ % REG_STRIDE != 0)
            $fatal(1, "Common_tcdmFabric: REG_STRIDE must divide NRQ");
        if (REGIONS > 1 && ((REGIONS & (REGIONS - 1)) != 0 || BANKS % REGIONS != 0 ||
                            RQ_PER_REGION < 1 || REGIONS * RQ_PER_REGION != NRQ))
            $fatal(1, "Common_tcdmFabric: private regions need a power-of-two REGIONS dividing BANKS and NRQ = REGIONS * RQ_PER_REGION");
        if (DMA_BROADCAST && REGIONS < 2)
            $fatal(1, "Common_tcdmFabric: DMA_BROADCAST needs private regions");
    end
    // Private regions: a requester's scratchpad access must fall into its own region.
    always_ff @(posedge clk)
        for (int i = 0; i < NRQ; i++)
            if (REGIONS > 1 && x_valid[i] && int'(x_word[i]) / (TCDM_WORDS / REGIONS) != i / RQ_PER_REGION)
                $fatal(1, "Common_tcdmFabric: requester %0d accesses scratchpad word %0d outside its private region", i, x_word[i]);
    // (Every signal below is reset or derived from inputs, so no reset gate is needed.)
    always_ff @(posedge clk) begin
        for (int i = 0; i < NRQ; i++) begin
            if (rq_valid[i] && a_l2[i] && AW < 32 && (rq_addr[i] >> AW) != '0)
                $fatal(1, "Common_tcdmFabric: requester %0d address %h outside the %0d-bit external memory and the apertures",
                       i, rq_addr[i], AW);
            if (rq_valid[i] && a_dma[i] && rq_we[i] && rq_wstrb[i] != 4'hf)
                $fatal(1, "Common_tcdmFabric: DMA register store of requester %0d is not a word", i);
        end
        for (int g = 0; g < NSRC; g++)
            for (int k = 0; k < REG_STRIDE; k++)
                if (rq_valid[rq_of(g, k)] && a_dma[rq_of(g, k)] && k != int'(r_sel[g]))
                    $fatal(1, "Common_tcdmFabric: two requesters of source %0d access the DMA registers in one cycle", g);
        // A source's external loads in flight stay within its bound (the count and the memory's queue rely on it).
        for (int g = 0; g < NSRC; g++)
            if (src_l2_load[g] && !src_l2_ret[g] && int'(l2_loads_q[g]) == SRC_LOADS)
                $fatal(1, "Common_tcdmFabric: source %0d exceeds its %0d external loads in flight", g, SRC_LOADS);
    end
`endif
endmodule
/* verilator lint_on DECLFILENAME */
