// Backing-memory model of the data cache: a fixed refill
// latency and bandwidth in front of the existing external memory port, so every harness keeps
// its one-line synchronous memory. It is a model of memory, not cache hardware; synthesis
// leaves it out of the core area (phase 4).
//
// Refills: up to MAX_OUTSTANDING requests wait REFILL_LATENCY cycles in arrival order; the
// oldest ready one then reads its line one access per cycle and returns the beats in order
// to its bank (data arrives the cycle after its address). Writes from the banks' write
// buffers use the external write port, one access per cycle, round robin. A store that
// reaches TOHOST_ADDR raises tohost when it is written, after every write accepted before it.
// EXT_BW_BYTES (0: no limit) is the sustained external bandwidth, bytes per cycle, of the read
// data and, separately, of the write data (one ACCESS_BYTES beat per access): a refill beat is
// addressed only in a cycle the read budget allows, a write performed only in a cycle the write
// limiter (Common_bwLimiter) allows. The read budget is the core's main-memory read budget
// (Common_bwShared), shared with the instruction cache's refills: iref_req (a refill beat waits) and
// iref_ok (it may be addressed this cycle), IREF_BYTES per beat (0: no instruction client).
// Bank-side addresses (refill lines, write-buffer addresses) are in the cache's bank space;
// with BANK_MAP 2 (access-interleaved banks, Common_dcache) the external port maps them back to
// memory addresses, {hi, b, s} -> {hi, s, b}; otherwise the two spaces are the same.
module Common_dcacheBacking #(
    parameter int AW = 12,
    parameter int ACCESS_BYTES = 16,
    parameter int LINE_BYTES = 64,
    parameter int BANKS = 4,
    parameter int MSHRS = 2,
    parameter int REFILL_LATENCY = 50,
    parameter int MAX_OUTSTANDING = 8,
    parameter int BANK_MAP = 0,
    parameter int EXT_BW_BYTES = 0,
    parameter int IREF_BYTES = 0,          // instruction refill beat sharing the read budget (0: none)
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    localparam int SUBS = LINE_BYTES / ACCESS_BYTES,
    localparam int SUB_W = (SUBS > 1) ? $clog2(SUBS) : 1,
    localparam int LW = AW - $clog2(SUBS),
    localparam int M_W = (MSHRS > 1) ? $clog2(MSHRS) : 1,
    localparam int B_W = (BANKS > 1) ? $clog2(BANKS) : 1,
    localparam int DATA_W = ACCESS_BYTES * 8
) (
    input logic clk,
    input logic rst_n,
    input logic [BANKS-1:0] refill_valid,
    output logic [BANKS-1:0] refill_ready,
    input logic [BANKS-1:0][LW-1:0] refill_line,
    input logic [BANKS-1:0][M_W-1:0] refill_mshr,
    output logic [BANKS-1:0] fill_valid,
    output logic [M_W-1:0] fill_mshr,
    output logic [SUB_W-1:0] fill_sub,
    output logic fill_last,
    output logic [DATA_W-1:0] fill_data,
    input logic [BANKS-1:0] wb_valid,
    output logic [BANKS-1:0] wb_ready,
    input logic [BANKS-1:0][AW-1:0] wb_addr,
    input logic [BANKS-1:0][DATA_W-1:0] wb_data,
    input logic [BANKS-1:0][ACCESS_BYTES-1:0] wb_strb,
    output logic [AW-1:0] ext_raddr,
    input logic [DATA_W-1:0] ext_rdata,
    output logic ext_we,
    output logic [AW-1:0] ext_waddr,
    output logic [DATA_W-1:0] ext_wdata,
    output logic [ACCESS_BYTES-1:0] ext_wstrb,
    output logic tohost_valid,
    output logic [31:0] tohost_data,
    // Main-memory read budget of the instruction cache's refills.
    input logic iref_req,
    output logic iref_ok,
    output logic idle
);
    localparam int Q_W = (MAX_OUTSTANDING > 1) ? $clog2(MAX_OUTSTANDING) : 1;
    localparam int QC_W = $clog2(MAX_OUTSTANDING + 1);
    localparam int T_W = $clog2(REFILL_LATENCY + 1);
    localparam logic [AW-1:0] TOHOST_ACCESS = AW'(TOHOST_ADDR / ACCESS_BYTES);
    localparam int TOHOST_BYTE = TOHOST_ADDR % ACCESS_BYTES;
    localparam int SUB_BITS = $clog2(SUBS);
    localparam int BANK_BITS = $clog2(BANKS);
    // Memory address of a bank-space address (inverse of Common_dcache's to_bank_space).
    function automatic logic [AW-1:0] from_bank_space(input logic [AW-1:0] v);
        logic [AW-1:0] a;
        a = v;
        if (BANK_MAP == 2) begin
            for (int k = 0; k < BANK_BITS; k++) a[k] = v[SUB_BITS + k];
            for (int k = 0; k < SUB_BITS; k++) a[BANK_BITS + k] = v[k];
        end
        return a;
    endfunction

    logic [B_W-1:0] q_bank_q [MAX_OUTSTANDING];
    logic [M_W-1:0] q_mshr_q [MAX_OUTSTANDING];
    logic [LW-1:0] q_line_q [MAX_OUTSTANDING];
    logic [T_W-1:0] q_timer_q [MAX_OUTSTANDING];
    logic [Q_W-1:0] q_head_q, q_tail_q;
    logic [QC_W-1:0] q_count_q;
    // Streaming the head's line: beat being addressed, and the beat whose data arrives now.
    logic stream_q;
    logic [SUB_W-1:0] stream_sub_q;
    logic beat_q, beat_last_q;
    logic [B_W-1:0] beat_bank_q;
    logic [M_W-1:0] beat_mshr_q;
    logic [SUB_W-1:0] beat_sub_q;
    logic [B_W-1:0] refill_rr_q, write_rr_q;

    // Accept one refill request per cycle, round robin over the banks.
    logic take;
    logic [B_W-1:0] take_bank;
    always_comb begin
        take = 1'b0;
        take_bank = '0;
        for (int k = BANKS - 1; k >= 0; k--) begin
            int b;
            b = (int'(refill_rr_q) + k) % BANKS;
            if (refill_valid[b]) begin
                take = int'(q_count_q) < MAX_OUTSTANDING;
                take_bank = B_W'(b);
            end
        end
        refill_ready = '0;
        if (take) refill_ready[take_bank] = 1'b1;
    end

    // External bandwidth: a refill beat is addressed (rd_beat) and a write performed only with tokens.
    logic rd_ok, wr_ok, rd_want, rd_beat;
    logic ready, start;
    assign ready = !stream_q && q_count_q != 0 && q_timer_q[q_head_q] == '0;
    assign rd_want = ready || stream_q;
    assign start = ready && rd_ok;
    assign rd_beat = rd_want && rd_ok;
    logic [LW-1:0] head_line;
    assign head_line = q_line_q[q_head_q];
    assign ext_raddr = from_bank_space({head_line, (stream_q ? stream_sub_q : SUB_W'(0))});

    assign fill_valid = beat_q ? (BANKS'(1) << beat_bank_q) : '0;
    assign fill_mshr = beat_mshr_q;
    assign fill_sub = beat_sub_q;
    assign fill_last = beat_last_q;
    assign fill_data = ext_rdata;

    // One write per cycle, round robin over the banks.
    logic write;
    logic [B_W-1:0] write_bank;
    always_comb begin
        write = 1'b0;
        write_bank = '0;
        for (int k = BANKS - 1; k >= 0; k--) begin
            int b;
            b = (int'(write_rr_q) + k) % BANKS;
            if (wb_valid[b]) begin
                write = wr_ok;
                write_bank = B_W'(b);
            end
        end
        wb_ready = '0;
        if (write) wb_ready[write_bank] = 1'b1;
    end
    assign ext_we = write;
    assign ext_waddr = from_bank_space(wb_addr[write_bank]);
    assign ext_wdata = wb_data[write_bank];
    assign ext_wstrb = wb_strb[write_bank];
    assign idle = q_count_q == 0 && !stream_q && !beat_q && wb_valid == '0;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_head_q <= '0;
            q_tail_q <= '0;
            q_count_q <= '0;
            stream_q <= 1'b0;
            stream_sub_q <= '0;
            beat_q <= 1'b0;
            beat_last_q <= 1'b0;
            beat_bank_q <= '0;
            beat_mshr_q <= '0;
            beat_sub_q <= '0;
            refill_rr_q <= '0;
            write_rr_q <= '0;
            tohost_valid <= 1'b0;
            tohost_data <= '0;
        end else begin
            for (int e = 0; e < MAX_OUTSTANDING; e++)
                if (q_timer_q[e] != '0) q_timer_q[e] <= q_timer_q[e] - 1'b1;
            if (take) begin
                q_bank_q[q_tail_q] <= take_bank;
                q_mshr_q[q_tail_q] <= refill_mshr[take_bank];
                q_line_q[q_tail_q] <= refill_line[take_bank];
                // The cycle of acceptance counts as the first cycle of the latency.
                q_timer_q[q_tail_q] <= T_W'(REFILL_LATENCY - 1);
                q_tail_q <= (int'(q_tail_q) == MAX_OUTSTANDING - 1) ? '0 : q_tail_q + 1'b1;
                refill_rr_q <= B_W'((int'(take_bank) + 1) % BANKS);
            end
            // Address beat k this cycle; its data reaches the bank next cycle.
            beat_q <= rd_beat;
            beat_bank_q <= q_bank_q[q_head_q];
            beat_mshr_q <= q_mshr_q[q_head_q];
            beat_sub_q <= stream_q ? stream_sub_q : '0;
            beat_last_q <= (stream_q ? int'(stream_sub_q) : 0) == SUBS - 1;
            if (start) begin
                stream_q <= 1'b1;
                stream_sub_q <= SUB_W'(1);
            end else if (stream_q && rd_ok) begin
                if (int'(stream_sub_q) == SUBS - 1) begin
                    stream_q <= 1'b0;
                    q_head_q <= (int'(q_head_q) == MAX_OUTSTANDING - 1) ? '0 : q_head_q + 1'b1;
                end
                stream_sub_q <= stream_sub_q + 1'b1;
            end
            q_count_q <= q_count_q + QC_W'(take) -
                QC_W'(stream_q && rd_ok && int'(stream_sub_q) == SUBS - 1);
            if (write) write_rr_q <= B_W'((int'(write_bank) + 1) % BANKS);
            tohost_valid <= write && ext_waddr == TOHOST_ACCESS && ext_wstrb[TOHOST_BYTE];
            if (write && ext_waddr == TOHOST_ACCESS && ext_wstrb[TOHOST_BYTE])
                tohost_data <= ext_wdata[TOHOST_BYTE*8 +: 32];
        end
    end

    Common_bwShared #(.RATE(EXT_BW_BYTES), .D_BYTES(ACCESS_BYTES), .I_BYTES(IREF_BYTES)) u_read_bw (
        .clk, .rst_n, .d_req(rd_want), .d_ok(rd_ok), .i_req(iref_req), .i_ok(iref_ok));
    Common_bwLimiter #(.RATE(EXT_BW_BYTES), .BEAT_BYTES(ACCESS_BYTES), .WRITE(1'b1)) u_write_bw (
        .clk, .rst_n, .ok(wr_ok), .take(write));

`ifndef SYNTHESIS
    initial if (SUBS < 2 || REFILL_LATENCY < 1 || MAX_OUTSTANDING < 1)
        $fatal(1, "Common_dcacheBacking needs a line of at least two accesses and a positive latency");
`endif
endmodule
