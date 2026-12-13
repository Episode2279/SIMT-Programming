/* verilator lint_off DECLFILENAME */
// D-side L1 of word sources: the port layer (Common_dsidePorts: K ports of W bytes, stitching the
// sources' same-cycle accesses) on the data cache (Common_dcache: request network, B banks with the
// selected bank mapping, response network, backing-memory model on the external port). The
// cache's access width is the port width W, its refills stream W bytes per cycle, and its
// external port is W bytes wide (the harness's synchronous memory). See rtl-common/dside/README.md.
// MEASURE_ENABLE: measure holds the counter set dside_ports of the port events (names, units and
// meanings: rtl-common/measure/counter_sets.hpp) and measure_set its id; 0 and set 0 without it.
module Common_dsideL1 #(
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    parameter int SRC = 8,
    parameter int K = 1,
    parameter int W = 32,
    parameter int STAGS = 8,
    parameter int AW = 16,                 // byte address width of the data space
    parameter int CAPACITY_BYTES = 65536,
    parameter int LINE_BYTES = 64,
    parameter int WAYS = 8,
    parameter int BANKS = 8,
    parameter int BANK_MAP = 0,
    parameter int MSHRS = 8,
    parameter int SECONDARY = 4,
    parameter int WB_DEPTH = 8,
    parameter int HIT_LATENCY = 1,
    parameter int REFILL_LATENCY = 50,
    parameter int MAX_OUTSTANDING = 8,
    parameter int EXT_BW_BYTES = 0,        // external bandwidth limit (Common_dcacheBacking; 0: none)
    parameter int IREF_BYTES = 0,          // instruction refill beat sharing its read budget (0: none)
    parameter bit MEASURE_ENABLE = 1'b0,
    localparam int STAG_W = (STAGS > 1) ? $clog2(STAGS) : 1,
    localparam int CAW = AW - $clog2(W),
    localparam int SPP = SRC / K
) (
    input  logic clk,
    input  logic rst_n,
    input  logic [SRC-1:0]             s_req_valid,
    output logic [SRC-1:0]             s_req_ready,
    input  logic [SRC-1:0]             s_req_we,
    input  logic [SRC-1:0][AW-1:0]     s_req_addr,
    input  logic [SRC-1:0][31:0]       s_req_wdata,
    input  logic [SRC-1:0][3:0]        s_req_wstrb,
    input  logic [SRC-1:0][STAG_W-1:0] s_req_tag,
    output logic [SRC-1:0]             s_rsp_valid,
    input  logic [SRC-1:0]             s_rsp_ready,
    output logic [SRC-1:0][STAG_W-1:0] s_rsp_tag,
    output logic [SRC-1:0][31:0]       s_rsp_data,
    output logic [SRC-1:0]             s_store_pending,
    output logic [CAW-1:0]             ext_raddr,
    input  logic [W*8-1:0]             ext_rdata,
    output logic                       ext_we,
    output logic [CAW-1:0]             ext_waddr,
    output logic [W*8-1:0]             ext_wdata,
    output logic [W-1:0]               ext_wstrb,
    output logic                       tohost_valid,
    output logic [31:0]                tohost_data,
    // Main-memory read budget of the instruction cache's refills (Common_dcacheBacking).
    input  logic                       iref_req,
    output logic                       iref_ok,
    output logic                       idle,
    // Port events (Common_dsidePorts).
    output logic [K-1:0]               ev_access,
    output logic [K-1:0]               ev_refused,
    output logic [K-1:0][$clog2(SPP+1)-1:0] ev_joined,
    output logic [K-1:0][$clog2(SPP+1)-1:0] ev_waiting,
    output logic [32*7-1:0]            measure,
    output logic [7:0]                 measure_set
);
    localparam int WW = W / 4;
    localparam int OFF_W = (WW > 1) ? $clog2(WW) : 1;
    localparam int P_W = (K > 1) ? $clog2(K) : 1;
    localparam int CTAG_W = 1 + P_W + SPP * (1 + STAG_W + OFF_W);
    logic [K-1:0] c_req_valid, c_req_ready, c_req_store, c_rsp_valid;
    logic [K-1:0][CAW-1:0] c_req_addr;
    logic [K-1:0][W*8-1:0] c_req_wdata, c_rsp_data;
    logic [K-1:0][W-1:0] c_req_wstrb;
    logic [K-1:0][CTAG_W-1:0] c_req_tag, c_rsp_tag;
    logic drained, ports_idle;

    Common_dsidePorts #(.TOHOST_ADDR(TOHOST_ADDR), .SRC(SRC), .K(K), .W(W), .STAGS(STAGS), .AW(AW)) u_ports (
        .clk, .rst_n, .s_req_valid, .s_req_ready, .s_req_we, .s_req_addr, .s_req_wdata, .s_req_wstrb,
        .s_req_tag, .s_rsp_valid, .s_rsp_ready, .s_rsp_tag, .s_rsp_data, .s_store_pending,
        .c_req_valid, .c_req_ready, .c_req_addr, .c_req_store, .c_req_wdata, .c_req_wstrb, .c_req_tag,
        .c_rsp_valid, .c_rsp_tag, .c_rsp_data, .c_drained(drained),
        .ev_access, .ev_refused, .ev_joined, .ev_waiting, .o_idle(ports_idle));

    Common_dcache #(.TOHOST_ADDR(TOHOST_ADDR), .AW(CAW), .ACCESS_BYTES(W), .LINE_BYTES(LINE_BYTES), .CAPACITY_BYTES(CAPACITY_BYTES),
                    .WAYS(WAYS), .BANKS(BANKS), .BANK_MAP(BANK_MAP), .PORTS(K), .MSHRS(MSHRS),
                    .SECONDARY(SECONDARY), .WB_DEPTH(WB_DEPTH), .HIT_LATENCY(HIT_LATENCY),
                    .REFILL_LATENCY(REFILL_LATENCY), .REFILL_BYTES(W), .MAX_OUTSTANDING(MAX_OUTSTANDING),
                    .EXT_BW_BYTES(EXT_BW_BYTES), .IREF_BYTES(IREF_BYTES), .TAG_W(CTAG_W)) u_cache (
        .clk, .rst_n, .req_valid(c_req_valid), .req_ready(c_req_ready), .req_addr(c_req_addr),
        .req_store(c_req_store), .req_wdata(c_req_wdata), .req_wstrb(c_req_wstrb), .req_tag(c_req_tag),
        .rsp_valid(c_rsp_valid), .rsp_tag(c_rsp_tag), .rsp_data(c_rsp_data),
        .ext_raddr, .ext_rdata, .ext_we, .ext_waddr, .ext_wdata, .ext_wstrb, .tohost_valid, .tohost_data,
        .iref_req, .iref_ok, .drained(drained));
    assign idle = ports_idle && drained;

    // Counter set dside_ports (names, units and meanings: rtl-common/measure/counter_sets.hpp). A port's
    // access is a store when one of its sources was accepted with a store this cycle (one direction
    // per access).
    if (MEASURE_ENABLE) begin : g_measure
        localparam logic [7:0] MEASURE_SET = 8'd2;
        localparam int unsigned M_DSIDE_PORT_ACCESSES = 0, M_DSIDE_JOINED_REQUESTS = 1, M_DSIDE_PORT_READS = 2,
            M_DSIDE_PORT_WRITES = 3, M_DSIDE_SOURCE_WAIT_CYCLES = 4, M_DSIDE_PORT_OFFER_CYCLES = 5,
            M_DSIDE_PORT_REFUSALS = 6;
        localparam int unsigned M_WORDS = 7;
        logic [31:0] counters [0:M_WORDS-1];
        logic [31:0] acc, loads, stores, joined, waiting, refused;
        always_comb begin
            acc = '0; loads = '0; stores = '0; joined = '0; waiting = '0; refused = '0;
            for (int k = 0; k < K; k++) begin
                logic st;
                st = 1'b0;
                for (int m = 0; m < SPP; m++)
                    st |= s_req_ready[k * SPP + m] && s_req_valid[k * SPP + m] && s_req_we[k * SPP + m];
                acc += 32'(ev_access[k]);
                stores += 32'(ev_access[k] && st);
                loads += 32'(ev_access[k] && !st);
                joined += 32'(ev_joined[k]);
                waiting += 32'(ev_waiting[k]);
                refused += 32'(ev_refused[k]);
            end
        end
        for (genvar k = 0; k < M_WORDS; k++) begin : g_out
            assign measure[k*32 +: 32] = counters[k];
        end
        assign measure_set = MEASURE_SET;
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                for (int k = 0; k < M_WORDS; k++) counters[k] <= '0;
            end else begin
                counters[M_DSIDE_PORT_ACCESSES] <= counters[M_DSIDE_PORT_ACCESSES] + acc;
                counters[M_DSIDE_JOINED_REQUESTS] <= counters[M_DSIDE_JOINED_REQUESTS] + joined;
                counters[M_DSIDE_PORT_READS] <= counters[M_DSIDE_PORT_READS] + loads;
                counters[M_DSIDE_PORT_WRITES] <= counters[M_DSIDE_PORT_WRITES] + stores;
                counters[M_DSIDE_SOURCE_WAIT_CYCLES] <= counters[M_DSIDE_SOURCE_WAIT_CYCLES] + waiting;
                counters[M_DSIDE_PORT_OFFER_CYCLES] <= counters[M_DSIDE_PORT_OFFER_CYCLES] +
                    32'((ev_access | ev_refused) != '0);
                counters[M_DSIDE_PORT_REFUSALS] <= counters[M_DSIDE_PORT_REFUSALS] + refused;
            end
        end
    end else begin : g_no_measure
        assign measure = '0;
        assign measure_set = '0;
    end
endmodule
/* verilator lint_on DECLFILENAME */
