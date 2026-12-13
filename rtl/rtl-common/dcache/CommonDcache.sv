// Data cache of the common LSU: PORTS request ports into BANKS
// banks through the request network, banks back to the ports through the response network,
// and a backing-memory model on the external memory port. Defaults are the memory system of
// Lee et al., ISCA 2011: 64 KB, 4 banks, 8 ways, 64-byte lines, 8 MSHRs x 4 secondary misses,
// 50-cycle refill.
//
// Ports are numbered by age: when several ports want one bank, the lowest wins, so requests to
// one line (always one bank) keep their order. A request may be accepted while an older one on a
// lower port waits for another bank. Bank b answers on port b % PORTS; a port takes one response
// per cycle, round robin over its banks. Responses carry the request tag and are out of order;
// the requester always accepts them.
// BANK_MAP 0 interleaves lines (bank = line % BANKS); 1 XORs the next bits in
// (bank = (line ^ line/BANKS) % BANKS); 2 interleaves accesses ("word interleaved": consecutive
// ACCESS_BYTES units go to consecutive banks, bank = access % BANKS; with one-word accesses these
// are words, as in a word-interleaved TCDM).
//
// Organization of BANK_MAP 2. The banks, their tag, data, MSHR and write-buffer arrays are the
// same as with line interleaving; only the address split differs. An access address
// a = {hi, s, b} (b: low log2(BANKS) bits, s: the next log2(LINE_BYTES/ACCESS_BYTES) bits) is
// handed to bank b as the bank-space address {hi, b, s}: the bank's line is the LINE_BYTES of
// bank b's accesses {hi, s', b} for every s', a slice spread over BANKS consecutive memory lines
// (every BANKS-th access). Tags, sets, MSHRs and the ordering rules of the bank work on these
// lines; a miss refills the bank's slice, which the backing model reads from the strided memory
// addresses (it maps bank-space addresses back, {hi, b, s} -> {hi, s, b}). The permutation is
// wiring only (power-of-two sizes); the storage is unchanged (SRAM model: the same data and tag
// arrays as BANK_MAP 0). With the data resident, an access behaves as in a word-interleaved
// scratchpad with the same banks: accesses to different units of one line use different banks.
module Common_dcache #(
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    parameter int AW = 12,
    parameter int ACCESS_BYTES = 16,
    parameter int LINE_BYTES = 64,
    parameter int CAPACITY_BYTES = 65536,
    parameter int WAYS = 8,
    parameter int BANKS = 4,
    parameter int BANK_MAP = 0,
    parameter int PORTS = 1,
    parameter int MSHRS = 8,
    parameter int SECONDARY = 4,
    parameter int WB_DEPTH = 8,
    parameter int HIT_LATENCY = 1,
    parameter int REFILL_LATENCY = 50,
    parameter int REFILL_BYTES = 16,
    parameter int MAX_OUTSTANDING = 8,
    parameter int EXT_BW_BYTES = 0,          // external bandwidth limit of the backing model (0: none)
    parameter int IREF_BYTES = 0,            // instruction refill beat sharing its read budget (0: none)
    parameter int TAG_W = 4,
    localparam int SUBS = LINE_BYTES / ACCESS_BYTES,
    localparam int LW = AW - $clog2(SUBS),
    localparam int BANK_BITS = $clog2(BANKS),
    localparam int SETS = CAPACITY_BYTES / (BANKS * WAYS * LINE_BYTES),
    localparam int MSHRS_B = (MSHRS + BANKS - 1) / BANKS,
    localparam int WB_B = (WB_DEPTH + BANKS - 1) / BANKS,
    localparam int M_W = (MSHRS_B > 1) ? $clog2(MSHRS_B) : 1,
    localparam int SUB_W = (SUBS > 1) ? $clog2(SUBS) : 1,
    localparam int DATA_W = ACCESS_BYTES * 8,
    localparam int P_W = (PORTS > 1) ? $clog2(PORTS) : 1,
    localparam int B_W = (BANKS > 1) ? $clog2(BANKS) : 1,
    localparam int SUB_BITS = $clog2(SUBS)
) (
    input logic clk,
    input logic rst_n,
    input logic [PORTS-1:0] req_valid,
    output logic [PORTS-1:0] req_ready,
    input logic [PORTS-1:0][AW-1:0] req_addr,
    input logic [PORTS-1:0] req_store,
    input logic [PORTS-1:0][DATA_W-1:0] req_wdata,
    input logic [PORTS-1:0][ACCESS_BYTES-1:0] req_wstrb,
    input logic [PORTS-1:0][TAG_W-1:0] req_tag,
    output logic [PORTS-1:0] rsp_valid,
    output logic [PORTS-1:0][TAG_W-1:0] rsp_tag,
    output logic [PORTS-1:0][DATA_W-1:0] rsp_data,
    output logic [AW-1:0] ext_raddr,
    input logic [DATA_W-1:0] ext_rdata,
    output logic ext_we,
    output logic [AW-1:0] ext_waddr,
    output logic [DATA_W-1:0] ext_wdata,
    output logic [ACCESS_BYTES-1:0] ext_wstrb,
    output logic tohost_valid,
    output logic [31:0] tohost_data,
    // Main-memory read budget of the instruction cache's refills (Common_dcacheBacking).
    input logic iref_req,
    output logic iref_ok,
    output logic drained
);
    localparam int REQ_BITS = AW + 1 + DATA_W + ACCESS_BYTES + TAG_W;

    // bank_of takes a bank-space address (see to_bank_space).
    function automatic logic [B_W-1:0] bank_of(input logic [AW-1:0] addr);
        logic [LW-1:0] line;
        line = addr[AW-1 -: LW];
        return BANK_MAP == 1 ? B_W'((line ^ (line >> BANK_BITS)) % LW'(BANKS)) : B_W'(line % LW'(BANKS));
    endfunction
    // Bank-space address of an access address: the identity except for BANK_MAP 2, where
    // {hi, s, b} becomes {hi, b, s} (Common_dcacheBacking applies the inverse).
    function automatic logic [AW-1:0] to_bank_space(input logic [AW-1:0] addr);
        logic [AW-1:0] v;
        v = addr;
        if (BANK_MAP == 2) begin
            for (int k = 0; k < SUB_BITS; k++) v[k] = addr[BANK_BITS + k];
            for (int k = 0; k < BANK_BITS; k++) v[SUB_BITS + k] = addr[k];
        end
        return v;
    endfunction

    // Request network.
    logic [PORTS-1:0][B_W-1:0] req_bank;
    logic [PORTS-1:0][AW-1:0] req_bank_addr;
    logic [PORTS-1:0][REQ_BITS-1:0] req_payload;
    logic [BANKS-1:0][PORTS-1:0] link_valid, link_ready;
    logic [BANKS-1:0][PORTS-1:0][REQ_BITS-1:0] link_payload;
    for (genvar p = 0; p < PORTS; p++) begin : g_port
        assign req_bank_addr[p] = to_bank_space(req_addr[p]);
        assign req_bank[p] = bank_of(req_bank_addr[p]);
        assign req_payload[p] = {req_bank_addr[p], req_store[p], req_wdata[p], req_wstrb[p], req_tag[p]};
    end
    CommonNetCrossbar #(.CLIENTS(PORTS), .BANKS(BANKS), .BANK_PORTS(1), .DIRECTION(0),
                        .PAYLOAD_BITS(REQ_BITS), .CONNECTIVITY(0)) u_req_net (
        .src_valid(req_valid), .src_dest(req_bank), .src_payload(req_payload), .src_ready(req_ready),
        .dst_valid(link_valid), .dst_payload(link_payload), .dst_ready(link_ready));

    // Banks.
    logic [BANKS-1:0] in_valid, in_ready, in_store, out_valid, out_ready, refill_valid, refill_ready;
    logic [BANKS-1:0][AW-1:0] in_addr, wb_addr;
    logic [BANKS-1:0][DATA_W-1:0] in_wdata, out_data, wb_data;
    logic [BANKS-1:0][ACCESS_BYTES-1:0] in_wstrb, wb_strb;
    logic [BANKS-1:0][TAG_W-1:0] in_tag, out_tag;
    logic [BANKS-1:0][LW-1:0] refill_line;
    logic [BANKS-1:0][M_W-1:0] refill_mshr;
    logic [BANKS-1:0] fill_valid, wb_valid, wb_ready, bank_idle;
    logic [M_W-1:0] fill_mshr;
    logic [SUB_W-1:0] fill_sub;
    logic fill_last;
    logic [DATA_W-1:0] fill_data;
    logic [BANKS-1:0] ev_load_hit, ev_store_hit, ev_store_miss, ev_primary_miss, ev_secondary_miss, ev_blocked;
    logic [BANKS-1:0][5:0] ev_block;
    // Ports that wanted a bank this cycle but lost it to a lower (older) port.
    logic [BANKS-1:0][PORTS-1:0] lost;
    logic backing_idle;
    for (genvar b = 0; b < BANKS; b++) begin : g_bank
        // The oldest (lowest) port wanting this bank.
        logic [P_W-1:0] pick;
        always_comb begin
            pick = '0;
            for (int p = PORTS - 1; p >= 0; p--)
                if (link_valid[b][p]) pick = P_W'(p);
        end
        assign in_valid[b] = link_valid[b] != '0;
        assign {in_addr[b], in_store[b], in_wdata[b], in_wstrb[b], in_tag[b]} = link_payload[b][pick];
        for (genvar p = 0; p < PORTS; p++) begin : g_grant
            assign link_ready[b][p] = in_valid[b] && in_ready[b] && int'(pick) == p;
            assign lost[b][p] = link_valid[b][p] && int'(pick) != p;
        end
        Common_dcacheBank #(.AW(AW), .ACCESS_BYTES(ACCESS_BYTES), .LINE_BYTES(LINE_BYTES), .SETS(SETS),
                            .WAYS(WAYS), .BANK_BITS(BANK_BITS), .MSHRS(MSHRS_B), .SECONDARY(SECONDARY),
                            .WB_DEPTH(WB_B), .TAG_W(TAG_W)) u_bank (
            .clk, .rst_n, .in_valid(in_valid[b]), .in_ready(in_ready[b]), .in_addr(in_addr[b]),
            .in_store(in_store[b]), .in_wdata(in_wdata[b]), .in_wstrb(in_wstrb[b]), .in_tag(in_tag[b]),
            .out_valid(out_valid[b]), .out_ready(out_ready[b]), .out_tag(out_tag[b]), .out_data(out_data[b]),
            .refill_valid(refill_valid[b]), .refill_ready(refill_ready[b]), .refill_line(refill_line[b]),
            .refill_mshr(refill_mshr[b]), .fill_valid(fill_valid[b]), .fill_mshr, .fill_sub, .fill_last,
            .fill_data, .wb_valid(wb_valid[b]), .wb_ready(wb_ready[b]), .wb_addr(wb_addr[b]),
            .wb_data(wb_data[b]), .wb_strb(wb_strb[b]), .idle(bank_idle[b]),
            .ev_load_hit(ev_load_hit[b]), .ev_store_hit(ev_store_hit[b]), .ev_store_miss(ev_store_miss[b]),
            .ev_primary_miss(ev_primary_miss[b]), .ev_secondary_miss(ev_secondary_miss[b]),
            .ev_blocked(ev_blocked[b]), .ev_block(ev_block[b]));
    end

    // Response network: bank b answers on port b % PORTS, round robin over a port's banks.
    logic [PORTS-1:0][B_W-1:0] rsp_rr_q;
    always_comb begin
        out_ready = '0;
        rsp_valid = '0;
        rsp_tag = '0;
        rsp_data = '0;
        for (int p = 0; p < PORTS; p++) begin
            int chosen;
            chosen = -1;
            for (int k = BANKS - 1; k >= 0; k--) begin
                int b;
                b = (int'(rsp_rr_q[p]) + k) % BANKS;
                if (b % PORTS == p && out_valid[b]) chosen = b;
            end
            if (chosen >= 0) begin
                out_ready[chosen] = 1'b1;
                rsp_valid[p] = 1'b1;
                rsp_tag[p] = out_tag[chosen];
                rsp_data[p] = out_data[chosen];
            end
        end
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) rsp_rr_q <= '0;
        else for (int p = 0; p < PORTS; p++)
            for (int b = 0; b < BANKS; b++)
                if (out_ready[b] && b % PORTS == p) rsp_rr_q[p] <= B_W'((b + 1) % BANKS);
    end

    Common_dcacheBacking #(.TOHOST_ADDR(TOHOST_ADDR), .AW(AW), .ACCESS_BYTES(ACCESS_BYTES), .LINE_BYTES(LINE_BYTES), .BANKS(BANKS),
                           .MSHRS(MSHRS_B), .REFILL_LATENCY(REFILL_LATENCY),
                           .MAX_OUTSTANDING(MAX_OUTSTANDING), .BANK_MAP(BANK_MAP),
                           .EXT_BW_BYTES(EXT_BW_BYTES), .IREF_BYTES(IREF_BYTES)) u_backing (
        .clk, .rst_n, .refill_valid, .refill_ready, .refill_line, .refill_mshr, .fill_valid, .fill_mshr,
        .fill_sub, .fill_last, .fill_data, .wb_valid, .wb_ready, .wb_addr, .wb_data, .wb_strb, .ext_raddr,
        .ext_rdata, .ext_we, .ext_waddr, .ext_wdata, .ext_wstrb, .tohost_valid, .tohost_data,
        .iref_req, .iref_ok, .idle(backing_idle));
    assign drained = bank_idle == '1 && backing_idle;

`ifndef SYNTHESIS
    // Event counts for the whole run and for the kernel window, printed at the end of simulation.
    // The window follows the harness's markers: +MARK_START/+MARK_END are the byte addresses of the
    // per-thread start and end flags, +MARK_THREADS their number; a flag is set by an external write
    // of the word 1. Counts are sampled at the first start flag and when every end flag is set,
    // as the harness samples its [measure] counters, so span_cycles must equal kernel_span_cycles.
    localparam int EVENTS = 16;
    // A case, not a string array: Verilator 5 prints unpacked localparam string arrays wrongly.
    function automatic string event_name(input int e);
        case (e)
            0: return "load_hits";
            1: return "store_hits";
            2: return "store_misses";
            3: return "primary_misses";
            4: return "secondary_misses";
            5: return "bank_blocked_cycles";
            6: return "fills";
            7: return "blocked_fill";
            8: return "blocked_response";
            9: return "blocked_order";
            10: return "blocked_write_buffer_full";
            11: return "blocked_secondary";
            12: return "blocked_mshr_full";
            13: return "port_conflicts";
            14: return "refill_bytes";
            default: return "write_bytes";
        endcase
    endfunction
    longint unsigned total [EVENTS], at_start [EVENTS], at_end [EVENTS];
    longint unsigned inc [EVENTS];
    longint unsigned cycle, start_cycle, end_cycle;
    int unsigned mark_start, mark_end, mark_threads;
    logic markers, started, ended;
    logic [31:0] starts, ends;
    always_comb begin
        logic [PORTS-1:0] lost_any;
        lost_any = '0;
        for (int b = 0; b < BANKS; b++) lost_any |= lost[b];
        inc[0] = longint'($countones(ev_load_hit));
        inc[1] = longint'($countones(ev_store_hit));
        inc[2] = longint'($countones(ev_store_miss));
        inc[3] = longint'($countones(ev_primary_miss));
        inc[4] = longint'($countones(ev_secondary_miss));
        inc[5] = longint'($countones(ev_blocked));
        inc[6] = longint'(fill_last && fill_valid != '0);
        for (int c = 0; c < 6; c++) begin
            inc[7 + c] = 0;
            for (int b = 0; b < BANKS; b++) inc[7 + c] += longint'(ev_block[b][c]);
        end
        inc[13] = longint'($countones(lost_any));
        inc[14] = (fill_valid != '0) ? longint'(ACCESS_BYTES) : 0;
        inc[15] = ext_we ? longint'($countones(ext_wstrb)) : 0;
    end
    initial begin
        markers = $value$plusargs("MARK_START=%h", mark_start) && $value$plusargs("MARK_END=%h", mark_end) &&
                  $value$plusargs("MARK_THREADS=%d", mark_threads) && mark_threads >= 1 && mark_threads <= 32;
        if (HIT_LATENCY != 1 || REFILL_BYTES != ACCESS_BYTES || SETS < 1 || PORTS > BANKS || BANK_MAP > 2)
            $fatal(1, "Common_dcache: unsupported configuration (hit latency 1, refill width = access width)");
    end
    always_ff @(posedge clk) if (!rst_n) begin
        for (int e = 0; e < EVENTS; e++) total[e] <= 0;
        {cycle, start_cycle, end_cycle, started, ended, starts, ends} <= '0;
    end else begin
        logic [31:0] starts_next, ends_next;
        cycle <= cycle + 1;
        for (int e = 0; e < EVENTS; e++) total[e] <= total[e] + inc[e];
        starts_next = starts;
        ends_next = ends;
        if (markers && ext_we)
            for (int w = 0; w < ACCESS_BYTES / 4; w++) begin
                longint unsigned address;
                address = longint'(ext_waddr) * ACCESS_BYTES + 4 * w;
                if (ext_wstrb[4*w +: 4] == 4'hf && ext_wdata[32*w +: 32] == 32'd1) begin
                    if (address >= mark_start && address < mark_start + 4 * mark_threads)
                        starts_next[(address - mark_start) / 4] = 1'b1;
                    if (address >= mark_end && address < mark_end + 4 * mark_threads)
                        ends_next[(address - mark_end) / 4] = 1'b1;
                end
            end
        starts <= starts_next;
        ends <= ends_next;
        if (!started && starts_next != '0) begin
            started <= 1'b1;
            start_cycle <= cycle;
            for (int e = 0; e < EVENTS; e++) at_start[e] <= total[e] + inc[e];
        end
        if (!ended && ends_next == 32'((64'd1 << mark_threads) - 1)) begin
            ended <= 1'b1;
            end_cycle <= cycle;
            for (int e = 0; e < EVENTS; e++) at_end[e] <= total[e] + inc[e];
        end
    end
    function automatic string record(input longint unsigned values [EVENTS], input longint unsigned base [EVENTS]);
        string text;
        text = "";
        for (int e = 0; e < EVENTS; e++)
            text = {text, (e == 0) ? "" : ",", $sformatf("\"%s\":%0d", event_name(e), values[e] - base[e])};
        return text;
    endfunction
    final begin
        longint unsigned zero [EVENTS];
        for (int e = 0; e < EVENTS; e++) zero[e] = 0;
        $display("[dcache] {%s}", record(total, zero));
        if (started && ended)
            $display("[dcache-kernel] {\"span_cycles\":%0d,%s}", end_cycle - start_cycle, record(at_end, at_start));
    end
`endif
endmodule
