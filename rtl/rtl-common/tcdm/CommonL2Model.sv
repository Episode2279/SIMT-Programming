/* verilator lint_off DECLFILENAME */
// External-memory ("L2") model of the scratchpad organization (rtl-common/tcdm): the data cache's
// backing-memory model (Common_dcacheBacking) with the same three parameters, generalized to
// requests of 1..MAX_BEATS beats, in front of the harness's one-beat-wide synchronous external
// memory port. It is a model of memory, not cluster hardware; synthesis leaves it out.
//
// Reads: the memory has no request cap. It takes one read request per cycle, every request waits
// LATENCY cycles from acceptance (the acceptance cycle counts as the first) in arrival order, and the
// oldest ready request then streams its beats, one external access per cycle while the consumer
// accepts (rrsp_ready: a beat is addressed only in a cycle with rrsp_ready high, and its data arrive in
// the next cycle), the data arriving the cycle after the address (rrsp_* with the request id, the beat
// index and a last flag). The requesters bound their own reads in flight (rtl-common/tcdm/README.md,
// "External memory"); READ_QUEUE, the sum of those bounds, sizes the queue that holds the requests
// until their last beat is addressed, and a request that finds it full stops the simulation (so a
// mis-sized queue never turns into a silent cap). Requests
// are served strictly in order, so a read accepted before a write is performed before it. Writes: one beat per cycle on the
// external write port, performed at acceptance (no latency, as the cache's write-through
// writes in the backing model). A write that reaches byte address TOHOST_ADDR raises tohost.
// EXT_BW_BYTES (0: no limit) is the sustained external bandwidth, bytes per cycle, of the read
// data and, separately, of the write data (one BEAT_BYTES beat per access): a read beat is addressed
// only in a cycle the read budget allows, and a write is accepted (wreq_ready) only in a cycle the write
// limiter (Common_bwLimiter) allows; without a limit wreq_ready is constant 1. The read budget is the
// core's main-memory read budget (Common_bwShared), shared with the instruction cache's refills:
// iref_req (a refill beat waits) and iref_ok (it may be addressed this cycle), IREF_BYTES per beat
// (0: no instruction client; iref_req must then be 0).
module Common_l2Model #(
    parameter int AW = 16,                 // byte address width of the external memory
    parameter int BEAT_BYTES = 32,
    parameter int LATENCY = 50,
    parameter int READ_QUEUE = 8,          // read requests its requesters can have in flight together (never refused)
    parameter int MAX_BEATS = 8,
    parameter int ID_W = 8,
    parameter int EXT_BW_BYTES = 0,
    parameter int IREF_BYTES = 0,          // instruction refill beat sharing the read budget (0: none)
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    localparam int BAW = AW - $clog2(BEAT_BYTES),
    localparam int LEN_W = $clog2(MAX_BEATS + 1),
    localparam int DATA_W = BEAT_BYTES * 8,
    localparam int QC_W = $clog2(READ_QUEUE + 1)
) (
    input  logic clk,
    input  logic rst_n,
    // Read requests (one accepted per cycle).
    input  logic              rreq_valid,
    output logic              rreq_ready,
    input  logic [BAW-1:0]    rreq_beat,
    input  logic [LEN_W-1:0]  rreq_len,     // 1..MAX_BEATS
    input  logic [ID_W-1:0]   rreq_id,
    // Read data, one beat per cycle; rrsp_ready stalls the addressing of further beats.
    input  logic              rrsp_ready,
    output logic              rrsp_valid,
    output logic [DATA_W-1:0] rrsp_data,
    output logic [ID_W-1:0]   rrsp_id,
    output logic [LEN_W-1:0]  rrsp_idx,
    output logic              rrsp_last,
    // Writes (one per cycle, accepted with wreq_ready).
    input  logic              wreq_valid,
    output logic              wreq_ready,
    input  logic [BAW-1:0]    wreq_beat,
    input  logic [DATA_W-1:0] wreq_data,
    input  logic [BEAT_BYTES-1:0] wreq_strb,
    // External memory port (the harness: read data one cycle after the address).
    output logic [BAW-1:0]    ext_raddr,
    input  logic [DATA_W-1:0] ext_rdata,
    output logic              ext_we,
    output logic [BAW-1:0]    ext_waddr,
    output logic [DATA_W-1:0] ext_wdata,
    output logic [BEAT_BYTES-1:0] ext_wstrb,
    // Main-memory read budget of the instruction cache's refills.
    input  logic              iref_req,
    output logic              iref_ok,
    output logic              tohost_valid,
    output logic [31:0]       tohost_data,
    output logic              idle,
    output logic [QC_W-1:0]   queue_count
);
    localparam int Q_W = (READ_QUEUE > 1) ? $clog2(READ_QUEUE) : 1;
    localparam int T_W = $clog2(LATENCY + 1);
    localparam logic [BAW-1:0] TOHOST_BEAT = BAW'(TOHOST_ADDR / BEAT_BYTES);
    localparam int TOHOST_BYTE = TOHOST_ADDR % BEAT_BYTES;

    logic [BAW-1:0]   q_beat_q [READ_QUEUE];
    logic [LEN_W-1:0] q_len_q [READ_QUEUE];
    logic [ID_W-1:0]  q_id_q [READ_QUEUE];
    logic [T_W-1:0]   q_timer_q [READ_QUEUE];
    logic [Q_W-1:0]   q_head_q, q_tail_q;
    logic [QC_W-1:0]  q_count_q;
    logic             stream_q;            // beats of the head request after its first one
    logic [LEN_W-1:0] stream_k_q;
    logic             beat_q, beat_last_q;
    logic [ID_W-1:0]  beat_id_q;
    logic [LEN_W-1:0] beat_idx_q;

    logic take, start, rd_want, issuing, last, rd_ok, write;
    logic [LEN_W-1:0] cur_k;
    assign rreq_ready = int'(q_count_q) < READ_QUEUE;
    assign take = rreq_valid && rreq_ready;
    assign start = !stream_q && q_count_q != '0 && q_timer_q[q_head_q] == '0;
    assign rd_want = (start || stream_q) && rrsp_ready;
    assign issuing = rd_want && rd_ok;
    assign cur_k = stream_q ? stream_k_q : '0;
    assign last = int'(cur_k) + 1 == int'(q_len_q[q_head_q]);
    assign ext_raddr = q_beat_q[q_head_q] + BAW'(cur_k);

    assign rrsp_valid = beat_q;
    assign rrsp_data = ext_rdata;
    assign rrsp_id = beat_id_q;
    assign rrsp_idx = beat_idx_q;
    assign rrsp_last = beat_last_q;

    assign write = wreq_valid && wreq_ready;
    assign ext_we = write;
    assign ext_waddr = wreq_beat;
    assign ext_wdata = wreq_data;
    assign ext_wstrb = wreq_strb;
    assign idle = q_count_q == '0 && !stream_q && !beat_q;
    assign queue_count = q_count_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_head_q <= '0;
            q_tail_q <= '0;
            q_count_q <= '0;
            stream_q <= 1'b0;
            stream_k_q <= '0;
            beat_q <= 1'b0;
            beat_last_q <= 1'b0;
            beat_id_q <= '0;
            beat_idx_q <= '0;
            tohost_valid <= 1'b0;
            tohost_data <= '0;
            for (int e = 0; e < READ_QUEUE; e++) q_timer_q[e] <= '0;
        end else begin
            for (int e = 0; e < READ_QUEUE; e++)
                if (q_timer_q[e] != '0) q_timer_q[e] <= q_timer_q[e] - 1'b1;
            if (take) begin
                q_beat_q[q_tail_q] <= rreq_beat;
                q_len_q[q_tail_q] <= rreq_len;
                q_id_q[q_tail_q] <= rreq_id;
                q_timer_q[q_tail_q] <= T_W'(LATENCY - 1);
                q_tail_q <= (int'(q_tail_q) == READ_QUEUE - 1) ? '0 : q_tail_q + 1'b1;
            end
            beat_q <= issuing;
            beat_id_q <= q_id_q[q_head_q];
            beat_idx_q <= cur_k;
            beat_last_q <= last;
            if (issuing) begin
                if (last) begin
                    stream_q <= 1'b0;
                    stream_k_q <= '0;
                    q_head_q <= (int'(q_head_q) == READ_QUEUE - 1) ? '0 : q_head_q + 1'b1;
                end else begin
                    stream_q <= 1'b1;
                    stream_k_q <= cur_k + 1'b1;
                end
            end
            q_count_q <= q_count_q + QC_W'(take) - QC_W'(issuing && last);
            tohost_valid <= write && wreq_beat == TOHOST_BEAT && wreq_strb[TOHOST_BYTE];
            if (write && wreq_beat == TOHOST_BEAT && wreq_strb[TOHOST_BYTE])
                tohost_data <= wreq_data[TOHOST_BYTE*8 +: 32];
        end
    end

    Common_bwShared #(.RATE(EXT_BW_BYTES), .D_BYTES(BEAT_BYTES), .I_BYTES(IREF_BYTES)) u_read_bw (
        .clk, .rst_n, .d_req(rd_want), .d_ok(rd_ok), .i_req(iref_req), .i_ok(iref_ok));
    Common_bwLimiter #(.RATE(EXT_BW_BYTES), .BEAT_BYTES(BEAT_BYTES), .WRITE(1'b1)) u_write_bw (
        .clk, .rst_n, .ok(wreq_ready), .take(write));

`ifndef SYNTHESIS
    initial if (LATENCY < 1 || READ_QUEUE < 1 || MAX_BEATS < 1 || BEAT_BYTES < 4 || (BEAT_BYTES & (BEAT_BYTES - 1)) != 0)
        $fatal(1, "Common_l2Model: needs a positive latency and read queue and a power-of-two beat of >= 4 bytes");
    always_ff @(posedge clk) if (take && (rreq_len == '0 || int'(rreq_len) > MAX_BEATS))
        $fatal(1, "Common_l2Model: request of %0d beats (1..%0d allowed)", rreq_len, MAX_BEATS);
    // The memory has no request cap: a read request is never refused (READ_QUEUE covers the requesters' bounds).
    always_ff @(posedge clk) if (rreq_valid && !rreq_ready)
        $fatal(1, "Common_l2Model: read request refused by a full read queue of %0d entries (READ_QUEUE must cover the reads in flight of every requester)", READ_QUEUE);
`endif
endmodule
/* verilator lint_on DECLFILENAME */
