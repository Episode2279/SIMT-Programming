// Refill port of the instruction cache on the core's main memory (rtl-common/icache/README.md): the
// main memory's latency in front of a synchronous external read port, and the main memory's read
// budget, shared with the data side. It is a model of memory, not cache hardware, and is left out of
// the I$ area.
//
// REQUESTERS banks (every bank of every cache instance) present refill requests; one is accepted
// per cycle, round robin, while fewer than MAX_OUTSTANDING lines are queued. A request waits
// REFILL_LATENCY cycles (the main memory's latency; the cycle of acceptance counts as the first); the
// oldest ready line then reads its BEATS beats of BEAT_BITS/8 bytes in order, at most one per cycle, and
// the beats return to the bank one cycle after their address (the external memory's read latency).
// Lines stream back to back. ext_rreq says that a beat waits to be addressed; it is addressed (ext_ren)
// in a cycle with ext_rok, the main memory's read budget (Common_bwShared in the data side's
// external-memory model; constant 1 without a bandwidth limit). ext_rreq does not depend on ext_rok.
//
// Simulation only, with COMMON_EXT_BYTES_DPI defined: every beat is reported through the DPI import
// common_ext_bytes(BEAT_BITS/8, 2) (kind 2: instruction refill read), the data side's counting path.
module CommonIcacheBacking #(
    parameter int LW = 11,
    parameter int REQUESTERS = 1,
    parameter int MSHRS = 2,
    parameter int BEATS = 2,
    parameter int BEAT_BITS = 128,
    parameter int REFILL_LATENCY = 50,
    parameter int MAX_OUTSTANDING = 8,
    localparam int M_W = (MSHRS > 1) ? $clog2(MSHRS) : 1,
    localparam int BEAT_W = (BEATS > 1) ? $clog2(BEATS) : 1,
    localparam int R_W = (REQUESTERS > 1) ? $clog2(REQUESTERS) : 1,
    localparam int EXT_AW = LW + $clog2(BEATS)
) (
    input logic clk,
    input logic rst_n,
    input logic [REQUESTERS-1:0] refill_valid,
    output logic [REQUESTERS-1:0] refill_ready,
    input logic [REQUESTERS-1:0][LW-1:0] refill_line,
    input logic [REQUESTERS-1:0][M_W-1:0] refill_mshr,
    output logic [REQUESTERS-1:0] fill_valid,
    output logic [M_W-1:0] fill_mshr,
    output logic [BEAT_W-1:0] fill_beat,
    output logic fill_last,
    output logic [BEAT_BITS-1:0] fill_data,
    output logic ext_rreq,
    input logic ext_rok,
    output logic ext_ren,
    output logic [EXT_AW-1:0] ext_raddr,
    input logic [BEAT_BITS-1:0] ext_rdata,
    output logic idle
);
    localparam int Q_W = (MAX_OUTSTANDING > 1) ? $clog2(MAX_OUTSTANDING) : 1;
    localparam int QC_W = $clog2(MAX_OUTSTANDING + 1);
    localparam int T_W = $clog2(REFILL_LATENCY + 1);

    logic [R_W-1:0] q_req_q [MAX_OUTSTANDING];
    logic [M_W-1:0] q_mshr_q [MAX_OUTSTANDING];
    logic [LW-1:0] q_line_q [MAX_OUTSTANDING];
    logic [T_W-1:0] q_timer_q [MAX_OUTSTANDING];
    logic [Q_W-1:0] q_head_q, q_tail_q;
    logic [QC_W-1:0] q_count_q;
    logic [R_W-1:0] rr_q;
    // Streaming the head line: next beat to address. Data stage: the beat whose data arrives now.
    logic stream_q;
    logic [BEAT_W-1:0] stream_beat_q;
    logic beat_q, beat_last_q;
    logic [R_W-1:0] beat_req_q;
    logic [M_W-1:0] beat_mshr_q;
    logic [BEAT_W-1:0] beat_idx_q;

    // Accept one request per cycle: the first valid requester at or after the pointer.
    logic take;
    logic [R_W-1:0] take_req;
    always_comb begin
        logic any;
        any = 1'b0;
        take_req = '0;
        for (int k = REQUESTERS - 1; k >= 0; k--) begin
            logic [R_W-1:0] r;
            r = R_W'((int'(rr_q) + k) % REQUESTERS);
            if (refill_valid[r]) begin
                any = 1'b1;
                take_req = r;
            end
        end
        take = any && int'(q_count_q) < MAX_OUTSTANDING;
        refill_ready = '0;
        if (take) refill_ready[take_req] = 1'b1;
    end

    // Address phase.
    logic start, addr_valid, addr_last;
    logic [BEAT_W-1:0] addr_beat;
    always_comb begin
        start = !stream_q && q_count_q != '0 && q_timer_q[q_head_q] == '0;
        ext_rreq = start || stream_q;
        addr_valid = ext_rreq && ext_rok;
        addr_beat = stream_q ? stream_beat_q : '0;
        addr_last = addr_valid && int'(addr_beat) == BEATS - 1;
        ext_ren = addr_valid;
        ext_raddr = (BEATS > 1) ? EXT_AW'({q_line_q[q_head_q], addr_beat}) : EXT_AW'(q_line_q[q_head_q]);
    end

    assign fill_valid = beat_q ? REQUESTERS'(1) << beat_req_q : '0;
    assign fill_mshr = beat_mshr_q;
    assign fill_beat = beat_idx_q;
    assign fill_last = beat_last_q;
    assign fill_data = ext_rdata;
    assign idle = q_count_q == '0 && !beat_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_head_q <= '0;
            q_tail_q <= '0;
            q_count_q <= '0;
            rr_q <= '0;
            stream_q <= 1'b0;
            stream_beat_q <= '0;
            beat_q <= 1'b0;
            beat_last_q <= 1'b0;
            beat_req_q <= '0;
            beat_mshr_q <= '0;
            beat_idx_q <= '0;
            for (int e = 0; e < MAX_OUTSTANDING; e++) q_timer_q[e] <= '0;
        end else begin
            for (int e = 0; e < MAX_OUTSTANDING; e++)
                if (q_timer_q[e] != '0) q_timer_q[e] <= q_timer_q[e] - 1'b1;
            if (take) begin
                q_req_q[q_tail_q] <= take_req;
                q_mshr_q[q_tail_q] <= refill_mshr[take_req];
                q_line_q[q_tail_q] <= refill_line[take_req];
                q_timer_q[q_tail_q] <= T_W'(REFILL_LATENCY - 1);
                q_tail_q <= (int'(q_tail_q) == MAX_OUTSTANDING - 1) ? '0 : q_tail_q + 1'b1;
                rr_q <= R_W'((int'(take_req) + 1) % REQUESTERS);
            end
            beat_q <= addr_valid;
            beat_req_q <= q_req_q[q_head_q];
            beat_mshr_q <= q_mshr_q[q_head_q];
            beat_idx_q <= addr_beat;
            beat_last_q <= addr_last;
            if (addr_valid) begin
                stream_q <= !addr_last;
                stream_beat_q <= addr_beat + 1'b1;
                if (addr_last) q_head_q <= (int'(q_head_q) == MAX_OUTSTANDING - 1) ? '0 : q_head_q + 1'b1;
            end
            q_count_q <= q_count_q + QC_W'(take) - QC_W'(addr_last);
        end
    end

`ifndef SYNTHESIS
    initial if (BEATS < 1 || (BEATS & (BEATS - 1)) != 0 || REFILL_LATENCY < 1 || MAX_OUTSTANDING < 1)
        $fatal(1, "CommonIcacheBacking: needs a power-of-two beat count and a positive latency and queue");
`ifdef COMMON_EXT_BYTES_DPI
    import "DPI-C" function void common_ext_bytes(input int unsigned bytes, input byte unsigned kind);
    always_ff @(posedge clk)
        if (addr_valid) common_ext_bytes(BEAT_BITS / 8, 8'd2);
`endif
`endif
endmodule
