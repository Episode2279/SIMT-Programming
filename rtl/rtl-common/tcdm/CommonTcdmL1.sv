/* verilator lint_off DECLFILENAME */
// Scratchpad D-side of word sources (the MIMD cores): the source layer of the scratchpad fabric
// (Common_tcdmFabric: a cluster-shared word-interleaved TCDM, a cluster DMA engine and the
// external-memory model), one word requester per core port, decoded over three apertures:
//   * TCDM_BASE .. TCDM_BASE + TCDM_BYTES - 1: the scratchpad, single-cycle (a load granted in
//     cycle t returns in t + 1; conflicts at a bank stall the requester). PER_CORE = 1 splits it
//     into SRC private regions of TCDM_BYTES / SRC bytes, region i (from TCDM_BASE + i * TCDM_BYTES
//     / SRC) in its own BANKS / SRC banks: core i may only access region i (simulation assertion),
//     so cores never meet at a bank; the DMA reaches every region. DMA_BROADCAST = 1 (with PER_CORE)
//     adds the DMA's broadcast: one inbound command writes the same data into several regions
//     (Common_tcdmDma BCAST register);
//   * DMA_BASE .. DMA_BASE + 255: the DMA registers (word accesses; reads return in t + 1; every
//     core has its own staging copy);
//   * every other address below 2^AW: external memory, reached directly by the core at the
//     external memory's latency (a word read is one external beat request; a word store one
//     write beat), as a PULP core reaches L2 without the DMA. A core may have up to STAGS external
//     loads in flight (its tags; the memory takes them without a request cap, rtl-common/tcdm/README.md,
//     "External memory"); its external store waits until they have returned (a younger store must
//     not overtake an older load of the same address), and is performed when it is granted the
//     write port, so no store is ever pending (s_store_pending is low).
// Load responses may arrive from the TCDM, the DMA registers and external memory in any order;
// they go through a completion buffer with one entry per source tag (a TCDM or register
// response bypasses the buffer when the buffer is empty, keeping the one-cycle latency). The
// cores' external reads, the DMA's burst reads and both sides' writes share the external port
// round robin. Store ordering between the DMA and the cores is the software's (wait for
// completion, then barrier), as in PULP. measure and measure_set are the fabric's counter set
// (Common_tcdmFabric, MEASURE_ENABLE).
module Common_tcdmL1 #(
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    parameter int SRC = 8,
    parameter int STAGS = 8,
    parameter int AW = 16,                          // external byte address width
    parameter int BEAT_BYTES = 32,                  // external port width (4P bytes)
    parameter logic [31:0] TCDM_BASE = 32'h1000_0000,
    parameter int TCDM_BYTES = 65536,
    parameter int BANKS = 16,
    parameter bit PER_CORE = 1'b0,                  // private per-core regions (see above)
    parameter bit DMA_BROADCAST = 1'b0,             // broadcast DMA commands (needs PER_CORE)
    parameter logic [31:0] DMA_BASE = 32'h1100_0000,
    parameter int DMA_QUEUE = 4,
    parameter int DMA_BURST = 8,
    parameter int DMA_FIFO = 8,
    parameter int DMA_CONC = 1,                     // DMA commands in flight (Common_tcdmDma CONC)
    parameter int L2_LATENCY = 50,
    parameter int DMA_OUTSTANDING = 8,              // the DMA's burst reads in flight
    parameter int EXT_BW_BYTES = 0,                 // external bandwidth limit (Common_l2Model; 0: none)
    parameter int IREF_BYTES = 0,                   // instruction refill beat sharing its read budget (0: none)
    parameter bit MEASURE_ENABLE = 1'b0,
    localparam int STAG_W = (STAGS > 1) ? $clog2(STAGS) : 1,
    localparam int BAW = AW - $clog2(BEAT_BYTES),
    localparam int LANES = BEAT_BYTES / 4,
    localparam int DATA_W = BEAT_BYTES * 8
) (
    input  logic clk,
    input  logic rst_n,
    input  logic [SRC-1:0]             s_req_valid,
    output logic [SRC-1:0]             s_req_ready,
    input  logic [SRC-1:0]             s_req_we,
    input  logic [SRC-1:0][31:0]       s_req_addr,
    input  logic [SRC-1:0][31:0]       s_req_wdata,
    input  logic [SRC-1:0][3:0]        s_req_wstrb,
    input  logic [SRC-1:0][STAG_W-1:0] s_req_tag,
    output logic [SRC-1:0]             s_rsp_valid,
    input  logic [SRC-1:0]             s_rsp_ready,
    output logic [SRC-1:0][STAG_W-1:0] s_rsp_tag,
    output logic [SRC-1:0][31:0]       s_rsp_data,
    output logic [SRC-1:0]             s_store_pending,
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
    output logic                       dma_busy,
    output logic                       dma_error,
    // Events of this cycle (counts).
    output logic [$clog2(SRC+1)-1:0]   ev_tcdm_grant,     // core TCDM accesses granted
    output logic [$clog2(SRC+1)-1:0]   ev_tcdm_refused,   // core TCDM requests not granted (conflicts)
    output logic [$clog2(SRC+1)-1:0]   ev_loads,          // core loads accepted (any aperture)
    output logic [$clog2(SRC+1)-1:0]   ev_stores,         // core stores accepted (any aperture)
    output logic [1:0]                 ev_dma_beats,      // DMA external beats (read data + writes)
    output logic [$clog2(SRC+1)-1:0]   ev_l2_core,        // core external accesses accepted
    output logic [$clog2(LANES+1)-1:0] ev_dma_refused,    // DMA wide-port lanes refused
    output logic [255:0]               measure,
    output logic [7:0]                 measure_set
);
    // ------------------------------------------------------------------------------------
    // The fabric: one requester per source (its own DMA register port and, with PER_CORE, its own
    // region); the source tag is the requester tag of both response channels.
    // ------------------------------------------------------------------------------------
    localparam int C_W = (SRC > 1) ? $clog2(SRC) : 1;
    logic [SRC-1:0] one_valid;
    logic [SRC-1:0][STAG_W-1:0] one_tag;
    logic [SRC-1:0][31:0] one_data;
    logic l2_ret_core_valid;
    logic [C_W-1:0] l2_ret_core;
    logic [STAG_W-1:0] l2_ret_tag;
    logic [31:0] l2_ret_word;
    logic fabric_idle;
    /* verilator lint_off UNUSEDSIGNAL */
    logic core_idle_unused;
    /* verilator lint_on UNUSEDSIGNAL */
    Common_tcdmFabric #(.TOHOST_ADDR(TOHOST_ADDR), .NRQ(SRC), .REG_STRIDE(1), .REGIONS(PER_CORE ? SRC : 1), .RQ_PER_REGION(1),
                        .XTAG_W(STAG_W), .SRC_LOADS(STAGS), .AW(AW), .BEAT_BYTES(BEAT_BYTES),
                        .TCDM_BASE(TCDM_BASE), .TCDM_BYTES(TCDM_BYTES), .BANKS(BANKS),
                        .DMA_BROADCAST(DMA_BROADCAST), .DMA_BASE(DMA_BASE), .DMA_QUEUE(DMA_QUEUE),
                        .DMA_BURST(DMA_BURST), .DMA_FIFO(DMA_FIFO), .DMA_CONC(DMA_CONC),
                        .L2_LATENCY(L2_LATENCY), .DMA_OUTSTANDING(DMA_OUTSTANDING),
                        .EXT_BW_BYTES(EXT_BW_BYTES), .IREF_BYTES(IREF_BYTES), .MEASURE_ENABLE(MEASURE_ENABLE)) u_fabric (
        .clk, .rst_n, .rq_valid(s_req_valid), .rq_ready(s_req_ready), .rq_we(s_req_we), .rq_addr(s_req_addr),
        .rq_wdata(s_req_wdata), .rq_wstrb(s_req_wstrb), .rq_tag(s_req_tag),
        .r1_valid(one_valid), .r1_tag(one_tag), .r1_data(one_data),
        .rx_valid(l2_ret_core_valid), .rx_rq(l2_ret_core), .rx_tag(l2_ret_tag), .rx_data(l2_ret_word),
        .ext_raddr, .ext_rdata, .ext_we, .ext_waddr, .ext_wdata, .ext_wstrb, .tohost_valid, .tohost_data,
        .iref_req, .iref_ok, .idle(fabric_idle), .core_idle(core_idle_unused), .dma_busy, .dma_error,
        .ev_tcdm_grant, .ev_tcdm_refused, .ev_loads, .ev_stores, .ev_dma_beats, .ev_l2_core, .ev_dma_refused,
        .measure, .measure_set);
    assign s_store_pending = '0;

    // ------------------------------------------------------------------------------------
    // Completion buffers.
    // ------------------------------------------------------------------------------------
    logic [SRC-1:0][STAGS-1:0] cb_valid_q;
    logic [SRC-1:0][STAGS-1:0][31:0] cb_data_q;
    logic [SRC-1:0] one_bypass, take;
    logic [SRC-1:0] l2_arr;
    always_comb begin
        for (int i = 0; i < SRC; i++) begin
            // one_*: the one-cycle response of this cycle (TCDM or DMA register; at most one per core).
            l2_arr[i] = l2_ret_core_valid && int'(l2_ret_core) == i;
            s_rsp_valid[i] = 1'b0;
            s_rsp_tag[i] = '0;
            s_rsp_data[i] = '0;
            one_bypass[i] = 1'b0;
            if (cb_valid_q[i] != '0) begin
                for (int t = STAGS - 1; t >= 0; t--)
                    if (cb_valid_q[i][t]) begin
                        s_rsp_valid[i] = 1'b1;
                        s_rsp_tag[i] = STAG_W'(t);
                        s_rsp_data[i] = cb_data_q[i][t];
                    end
            end else if (one_valid[i]) begin
                one_bypass[i] = 1'b1;
                s_rsp_valid[i] = 1'b1;
                s_rsp_tag[i] = one_tag[i];
                s_rsp_data[i] = one_data[i];
            end
            take[i] = s_rsp_valid[i] && s_rsp_ready[i];
        end
    end
    logic cb_empty;
    assign cb_empty = cb_valid_q == '0;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cb_valid_q <= '0;
        end else begin
            for (int i = 0; i < SRC; i++) begin
                for (int t = 0; t < STAGS; t++) begin
                    if (take[i] && int'(s_rsp_tag[i]) == t && !one_bypass[i]) cb_valid_q[i][t] <= 1'b0;
                    if (one_valid[i] && !(one_bypass[i] && take[i]) && int'(one_tag[i]) == t) cb_valid_q[i][t] <= 1'b1;
                    if (l2_arr[i] && int'(l2_ret_tag) == t) cb_valid_q[i][t] <= 1'b1;
                end
            end
        end
    end
    always_ff @(posedge clk) begin
        for (int i = 0; i < SRC; i++) begin
            for (int t = 0; t < STAGS; t++) begin
                if (one_valid[i] && !(one_bypass[i] && take[i]) && int'(one_tag[i]) == t) cb_data_q[i][t] <= one_data[i];
                if (l2_arr[i] && int'(l2_ret_tag) == t) cb_data_q[i][t] <= l2_ret_word;
            end
        end
    end
    assign idle = fabric_idle && cb_empty;

`ifndef SYNTHESIS
    // (Every signal below is reset or derived from inputs, so no reset gate is needed.)
    always_ff @(posedge clk)
        for (int i = 0; i < SRC; i++) begin
            for (int t = 0; t < STAGS; t++)
                if (((one_valid[i] && !(one_bypass[i] && take[i]) && int'(one_tag[i]) == t) ||
                     (l2_arr[i] && int'(l2_ret_tag) == t)) && cb_valid_q[i][t] && !(take[i] && int'(s_rsp_tag[i]) == t))
                    $fatal(1, "Common_tcdmL1: second response for source %0d tag %0d", i, t);
            if (one_valid[i] && l2_arr[i] && int'(one_tag[i]) == int'(l2_ret_tag))
                $fatal(1, "Common_tcdmL1: two responses with tag %0d for source %0d in one cycle", l2_ret_tag, i);
        end
`endif
endmodule
/* verilator lint_on DECLFILENAME */
