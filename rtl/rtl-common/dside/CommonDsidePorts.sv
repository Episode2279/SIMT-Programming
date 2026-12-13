/* verilator lint_off DECLFILENAME */
// Port layer of the D-side (unified interface: sources -> stitching -> K ports of W bytes ->
// request network -> banks -> response network -> completion buffer -> sources), for word sources:
// SRC sources (the MIMD cores) each issue at most one 32-bit access per cycle, loads carry a tag
// and may complete in any order (the MIMD core's D-side port protocol). The ports connect to the
// request/response ports of Common_dcache (Common_dsideL1), whose request network and banks follow.
//
// Ports and stitching. Port k serves the SPP = SRC/K sources k*SPP .. k*SPP+SPP-1 (SRC >= K; with
// SRC = K a port per source). In every cycle a port offers at most one access of one aligned
// W-byte unit ("chunk"): the first requesting source of its group in round-robin order (from
// rr_q[k]) leads; every other requesting source of the group with the leader's direction and the
// leader's chunk joins (stitching). A load access returns the whole chunk; a store access carries
// the joined words with their byte strobes (two stores to one byte in one cycle: the higher source
// index wins). Sources left out because of their direction or chunk wait; the first of them leads
// the port's next accepted access. Acceptance is combinational: a source's request is accepted in
// the cycle in which the cache accepts the port access (Common_dcache: the bank accepts it in that
// cycle), so the layer holds no request, a source's accesses reach the banks in program order, and
// an accepted store is ordered at its bank before every later access to its address.
// A store to the host port (byte address TOHOST_ADDR) leads alone and is offered only when the cache
// has drained and no access is in flight, so external memory is complete when tohost is raised.
//
// Tags. The cache tag of a port access is {store, port, member mask, member tags, member word
// offsets}; responses may arrive on any cache port (bank b answers on port b % K) in any order.
//
// Completion buffer. A load response writes each member's word into its source's buffer, one entry
// per source tag (STAGS entries; a source has at most one access per tag in flight). Each cycle a
// source is offered its lowest valid entry (o_rsp_*), which leaves when the source takes it. A word
// is offered from the cycle after its cache response (no bypass).
//
// Store visibility. s_store_pending[i] is high while source i has a store whose cache response has
// not arrived, or that it issued since the cache was last drained (the write-through may still be
// on its way to external memory, which instruction fetch reads). A core's drain condition (FENCE,
// FENCE.I, barrier, collectives) waits for it.
module Common_dsidePorts #(
    parameter int SRC = 8,
    parameter int K = 1,
    parameter int W = 32,
    parameter int STAGS = 8,
    parameter int AW = 32,
    parameter int PEND_W = 8,
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    localparam int SPP = SRC / K,
    localparam int WW = W / 4,
    localparam int CAW = AW - $clog2(W),
    localparam int STAG_W = (STAGS > 1) ? $clog2(STAGS) : 1,
    localparam int OFF_W = (WW > 1) ? $clog2(WW) : 1,
    localparam int M_W = (SPP > 1) ? $clog2(SPP) : 1,
    localparam int P_W = (K > 1) ? $clog2(K) : 1,
    localparam int CTAG_W = 1 + P_W + SPP * (1 + STAG_W + OFF_W)
) (
    input  logic clk,
    input  logic rst_n,
    // Sources.
    input  logic [SRC-1:0]             s_req_valid,
    output logic [SRC-1:0]             s_req_ready,
    input  logic [SRC-1:0]             s_req_we,
    input  logic [SRC-1:0][AW-1:0]     s_req_addr,     // byte address; a load reads its aligned word
    input  logic [SRC-1:0][31:0]       s_req_wdata,    // store data in its byte lanes
    input  logic [SRC-1:0][3:0]        s_req_wstrb,
    input  logic [SRC-1:0][STAG_W-1:0] s_req_tag,
    output logic [SRC-1:0]             s_rsp_valid,
    input  logic [SRC-1:0]             s_rsp_ready,
    output logic [SRC-1:0][STAG_W-1:0] s_rsp_tag,
    output logic [SRC-1:0][31:0]       s_rsp_data,
    output logic [SRC-1:0]             s_store_pending,
    // Cache ports (Common_dcache: ACCESS_BYTES = W, PORTS = K, TAG_W = CTAG_W).
    output logic [K-1:0]               c_req_valid,
    input  logic [K-1:0]               c_req_ready,
    output logic [K-1:0][CAW-1:0]      c_req_addr,
    output logic [K-1:0]               c_req_store,
    output logic [K-1:0][W*8-1:0]      c_req_wdata,
    output logic [K-1:0][W-1:0]        c_req_wstrb,
    output logic [K-1:0][CTAG_W-1:0]   c_req_tag,
    input  logic [K-1:0]               c_rsp_valid,
    input  logic [K-1:0][CTAG_W-1:0]   c_rsp_tag,
    input  logic [K-1:0][W*8-1:0]      c_rsp_data,
    input  logic                       c_drained,
    // Events, one bit per port and cycle: an access accepted; a requesting group not accepted
    // (the cache refused it: bank conflict or a busy bank); sources joined by stitching; sources
    // waiting behind the leader's direction or chunk.
    output logic [K-1:0]               ev_access,
    output logic [K-1:0]               ev_refused,
    output logic [K-1:0][$clog2(SPP+1)-1:0] ev_joined,
    output logic [K-1:0][$clog2(SPP+1)-1:0] ev_waiting,
    output logic                       o_idle          // nothing in flight, completion buffers empty
);
    localparam int WOFF_LO = 2;                       // word offset bits addr[log2(W)-1:2]
    localparam logic [AW-1:0] HOST = AW'(TOHOST_ADDR);

    // In-flight accesses (for the host-port rule and o_idle).
    localparam int OUT_W = $clog2(4 * SRC * STAGS + 2);
    logic [OUT_W-1:0] inflight_q;

    // Per-port selection.
    logic [K-1:0][M_W-1:0] rr_q;
    logic [SRC-1:0] sel;
    logic [K-1:0] lead_found, skip_found, lead_we, lead_host;
    logic [K-1:0][M_W-1:0] first_skip;
    logic [K-1:0][CAW-1:0] lead_chunk;
    always_comb begin
        sel = '0;
        for (int k = 0; k < K; k++) begin
            lead_found[k] = 1'b0;
            skip_found[k] = 1'b0;
            lead_we[k] = 1'b0;
            lead_host[k] = 1'b0;
            lead_chunk[k] = '0;
            first_skip[k] = rr_q[k];
            for (int j = 0; j < SPP; j++) begin
                int m, s;
                logic host;
                m = (int'(rr_q[k]) + j) % SPP;
                s = k * SPP + m;
                host = s_req_we[s] && (s_req_addr[s] == HOST);
                if (s_req_valid[s]) begin
                    if (!lead_found[k]) begin
                        lead_found[k] = 1'b1;
                        lead_we[k] = s_req_we[s];
                        lead_host[k] = host;
                        lead_chunk[k] = s_req_addr[s][AW-1 -: CAW];
                        sel[s] = 1'b1;
                    end else if (!lead_host[k] && !host && s_req_we[s] == lead_we[k] &&
                                 s_req_addr[s][AW-1 -: CAW] == lead_chunk[k]) begin
                        sel[s] = 1'b1;
                    end else if (!skip_found[k]) begin
                        skip_found[k] = 1'b1;
                        first_skip[k] = M_W'(m);
                    end
                end
            end
        end
    end

    // Port accesses.
    always_comb begin
        for (int k = 0; k < K; k++) begin
            logic [SPP-1:0] mask;
            logic [SPP-1:0][STAG_W-1:0] tags;
            logic [SPP-1:0][OFF_W-1:0] offs;
            mask = '0;
            tags = '0;
            offs = '0;
            c_req_wdata[k] = '0;
            c_req_wstrb[k] = '0;
            for (int m = 0; m < SPP; m++) begin
                int s;
                int o;
                s = k * SPP + m;
                o = (WW > 1) ? int'(s_req_addr[s][WOFF_LO +: OFF_W]) : 0;
                if (sel[s]) begin
                    mask[m] = 1'b1;
                    tags[m] = s_req_tag[s];
                    offs[m] = OFF_W'(o);
                    if (lead_we[k]) begin
                        for (int b = 0; b < 4; b++)
                            if (s_req_wstrb[s][b]) begin
                                c_req_wdata[k][(o * 4 + b) * 8 +: 8] = s_req_wdata[s][b * 8 +: 8];
                                c_req_wstrb[k][o * 4 + b] = 1'b1;
                            end
                    end
                end
            end
            // A host-port store waits until the cache has drained and nothing is in flight.
            c_req_valid[k] = lead_found[k] && !(lead_host[k] && !(c_drained && inflight_q == '0));
            c_req_addr[k] = lead_chunk[k];
            c_req_store[k] = lead_we[k];
            c_req_tag[k] = {lead_we[k], P_W'(k), mask, tags, offs};
        end
    end
    always_comb
        for (int s = 0; s < SRC; s++)
            s_req_ready[s] = sel[s] && c_req_valid[s / SPP] && c_req_ready[s / SPP];

    // Events.
    always_comb begin
        for (int k = 0; k < K; k++) begin
            int joined, waiting;
            joined = 0;
            waiting = 0;
            for (int m = 0; m < SPP; m++) begin
                if (sel[k * SPP + m]) joined++;
                else if (s_req_valid[k * SPP + m]) waiting++;
            end
            ev_access[k] = c_req_valid[k] && c_req_ready[k];
            ev_refused[k] = c_req_valid[k] && !c_req_ready[k];
            ev_joined[k] = ev_access[k] ? ($clog2(SPP+1))'(joined) : '0;
            ev_waiting[k] = ($clog2(SPP+1))'(waiting);
        end
    end

    // Completion buffers and store counts.
    logic [SRC-1:0][STAGS-1:0] cb_valid_q;
    logic [SRC-1:0][STAGS-1:0][31:0] cb_data_q;
    logic [SRC-1:0][PEND_W-1:0] st_cnt_q;
    logic [SRC-1:0] wt_q, store_accept, take;
    logic [SRC-1:0][STAGS-1:0] cb_set;
    logic [SRC-1:0][STAGS-1:0][31:0] cb_set_data;
    logic [SRC-1:0][$clog2(K+1)-1:0] st_done;
    logic [$clog2(K+1)-1:0] rsp_count;
    logic [$clog2(K+1)-1:0] acc_count;
    // Response tags, decoded.
    logic [K-1:0] r_st;
    logic [K-1:0][P_W-1:0] r_port;
    logic [K-1:0][SPP-1:0] r_mask;
    logic [K-1:0][SPP-1:0][STAG_W-1:0] r_tags;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [K-1:0][SPP-1:0][OFF_W-1:0] r_offs;      // unused with one-word ports
    /* verilator lint_on UNUSEDSIGNAL */
    always_comb
        for (int r = 0; r < K; r++) {r_st[r], r_port[r], r_mask[r], r_tags[r], r_offs[r]} = c_rsp_tag[r];
    always_comb begin
        cb_set = '0;
        cb_set_data = '0;
        st_done = '0;
        rsp_count = '0;
        for (int r = 0; r < K; r++) begin
            if (c_rsp_valid[r]) rsp_count += 1'b1;
            for (int m = 0; m < SPP; m++) begin
                int s;
                s = int'(r_port[r]) * SPP + m;
                if (c_rsp_valid[r] && r_mask[r][m] && s < SRC) begin
                    if (r_st[r]) st_done[s] += 1'b1;
                    else begin
                        cb_set[s][r_tags[r][m]] = 1'b1;
                        cb_set_data[s][r_tags[r][m]] = c_rsp_data[r][(WW > 1 ? int'(r_offs[r][m]) : 0) * 32 +: 32];
                    end
                end
            end
        end
    end
    always_comb begin
        acc_count = '0;
        for (int k = 0; k < K; k++) acc_count += ($clog2(K+1))'(c_req_valid[k] && c_req_ready[k]);
    end
    always_comb begin
        for (int s = 0; s < SRC; s++) begin
            s_rsp_valid[s] = 1'b0;
            s_rsp_tag[s] = '0;
            s_rsp_data[s] = '0;
            for (int t = STAGS - 1; t >= 0; t--)
                if (cb_valid_q[s][t]) begin
                    s_rsp_valid[s] = 1'b1;
                    s_rsp_tag[s] = STAG_W'(t);
                    s_rsp_data[s] = cb_data_q[s][t];
                end
            take[s] = s_rsp_valid[s] && s_rsp_ready[s];
            store_accept[s] = s_req_ready[s] && s_req_valid[s] && s_req_we[s];
            s_store_pending[s] = st_cnt_q[s] != '0 || wt_q[s];
        end
    end
    assign o_idle = inflight_q == '0 && cb_valid_q == '0;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rr_q <= '0;
            cb_valid_q <= '0;
            st_cnt_q <= '0;
            wt_q <= '0;
            inflight_q <= '0;
        end else begin
            for (int k = 0; k < K; k++)
                if (c_req_valid[k] && c_req_ready[k] && skip_found[k]) rr_q[k] <= first_skip[k];
            for (int s = 0; s < SRC; s++) begin
                for (int t = 0; t < STAGS; t++) begin
                    if (cb_set[s][t]) cb_valid_q[s][t] <= 1'b1;
                    else if (take[s] && int'(s_rsp_tag[s]) == t) cb_valid_q[s][t] <= 1'b0;
                end
                st_cnt_q[s] <= st_cnt_q[s] + PEND_W'(store_accept[s]) - PEND_W'(st_done[s]);
                wt_q[s] <= (wt_q[s] && !c_drained) || store_accept[s];
            end
            inflight_q <= inflight_q + OUT_W'(acc_count) - OUT_W'(rsp_count);
        end
    end
    always_ff @(posedge clk)
        for (int s = 0; s < SRC; s++)
            for (int t = 0; t < STAGS; t++)
                if (cb_set[s][t]) cb_data_q[s][t] <= cb_set_data[s][t];

`ifndef SYNTHESIS
    initial begin
        if (SRC % K != 0 || SRC < K || (W & (W - 1)) != 0 || W < 4 || AW <= $clog2(W))
            $fatal(1, "Common_dsidePorts: needs SRC a multiple of K, a power-of-two W >= 4 and AW > log2(W)");
    end
    always_ff @(posedge clk) if (rst_n)
        for (int s = 0; s < SRC; s++) begin
            for (int t = 0; t < STAGS; t++)
                if (cb_set[s][t] && cb_valid_q[s][t] && !(take[s] && int'(s_rsp_tag[s]) == t))
                    $fatal(1, "Common_dsidePorts: second response for source %0d tag %0d", s, t);
            if (int'(st_done[s]) > int'(st_cnt_q[s]))
                $fatal(1, "Common_dsidePorts: store response without a store of source %0d", s);
            if (s_req_valid[s] && s_req_we[s] && s_req_wstrb[s] == '0)
                $fatal(1, "Common_dsidePorts: store without byte strobes from source %0d", s);
        end
`endif
endmodule
/* verilator lint_on DECLFILENAME */
