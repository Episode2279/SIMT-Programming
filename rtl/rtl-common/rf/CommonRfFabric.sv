// Architecture-neutral RF access network. Physical word address is interleaved:
// bank = address % BANKS; row = address / BANKS. Logical mapping is external.
// TOPOLOGY: 0 FULL, 1 GROUPED, 2 LOCAL. Port groups are contiguous; LOCAL uses
// port % BANKS. READ_TOPOLOGY (read requests and responses) and WRITE_TOPOLOGY
// default to TOPOLOGY and may differ. Ports and banks otherwise as below:
// port % BANKS. No multicast, write combining, forwarding, or request queues.
// Read requests, read responses and writes each pass through a network of the
// common interconnect library (rtl-common/interconnect); networks only route,
// and each bank's allocator grants its ports.
module CommonRfFabric #(
    parameter int WORD_BITS = 32,
    parameter int TOTAL_WORDS = 256,
    parameter int BANKS = 8,
    parameter int BANK_READ_PORTS = 3,
    parameter int BANK_WRITE_PORTS = 1,
    parameter int READ_PORTS = 24,
    parameter int WRITE_PORTS = 8,
    parameter int TAG_BITS = 8,
    parameter int TOPOLOGY = 0,
    parameter int READ_TOPOLOGY = TOPOLOGY,
    parameter int WRITE_TOPOLOGY = TOPOLOGY,
    parameter int GROUPS = 1,
    parameter bit RESET_STORAGE = 1'b0,
    parameter bit MEASURE_ENABLE = 1'b0,
    localparam int ADDR_BITS = (TOTAL_WORDS > 1) ? $clog2(TOTAL_WORDS) : 1,
    localparam int DEPTH = TOTAL_WORDS / BANKS,
    localparam int ROW_BITS = (DEPTH > 1) ? $clog2(DEPTH) : 1,
    localparam int PORT_BITS = (READ_PORTS > 1) ? $clog2(READ_PORTS) : 1,
    localparam int BANK_TAG_BITS = TAG_BITS + PORT_BITS
) (
    input logic clk, rst_n,
    input logic [READ_PORTS-1:0] rd_valid,
    output logic [READ_PORTS-1:0] rd_ready,
    input logic [READ_PORTS-1:0][ADDR_BITS-1:0] rd_addr,
    input logic [READ_PORTS-1:0][TAG_BITS-1:0] rd_tag,
    output logic [READ_PORTS-1:0] rsp_valid,
    input logic [READ_PORTS-1:0] rsp_ready,
    output logic [READ_PORTS-1:0][WORD_BITS-1:0] rsp_data,
    output logic [READ_PORTS-1:0][TAG_BITS-1:0] rsp_tag,
    input logic [WRITE_PORTS-1:0] wr_valid,
    output logic [WRITE_PORTS-1:0] wr_ready,
    input logic [WRITE_PORTS-1:0][ADDR_BITS-1:0] wr_addr,
    input logic [WRITE_PORTS-1:0][WORD_BITS-1:0] wr_data,
    input logic [WRITE_PORTS-1:0][WORD_BITS/8-1:0] wr_be,
    output logic [63:0] read_accepts, write_accepts,
    output logic [63:0] read_wait_cycles, write_wait_cycles,
    output logic [63:0] response_wait_cycles
);
    function automatic bit connected(input int topology, port_idx, bank_idx, ports);
        case (topology)
            0: return 1'b1;
            1: return (port_idx / (ports/GROUPS)) == (bank_idx / (BANKS/GROUPS));
            2: return (port_idx % BANKS) == bank_idx;
            default: return 1'b0;
        endcase
    endfunction
    localparam int BANK_BITS = (BANKS > 1) ? $clog2(BANKS) : 1;
    localparam int READ_PAYLOAD_BITS = ROW_BITS + BANK_TAG_BITS;
    localparam int RESPONSE_PAYLOAD_BITS = WORD_BITS + TAG_BITS;
    localparam int WRITE_PAYLOAD_BITS = ROW_BITS + WORD_BITS + WORD_BITS/8;
    localparam int BANK_PORT_COUNT = BANKS * BANK_READ_PORTS;
    logic [READ_PORTS-1:0] outstanding_q;
    logic [BANKS-1:0][BANK_READ_PORTS-1:0][READ_PORTS-1:0] rd_grant;
    logic [BANKS-1:0][WRITE_PORTS-1:0] wr_grant;
    logic [BANKS-1:0][BANK_WRITE_PORTS-1:0][WRITE_PORTS-1:0] wr_slot_grant;
    logic [BANKS-1:0][BANK_READ_PORTS-1:0] bank_ready, bank_valid, bank_rsp_ready;
    logic [BANKS-1:0][BANK_READ_PORTS-1:0][WORD_BITS-1:0] bank_data;
    logic [BANKS-1:0][BANK_READ_PORTS-1:0][BANK_TAG_BITS-1:0] bank_tag;

    // Read requests: eligible offers enter the read network, routed by bank.
    logic [READ_PORTS-1:0] rd_offer;
    logic [READ_PORTS-1:0][BANK_BITS-1:0] rd_bank;
    logic [READ_PORTS-1:0][READ_PAYLOAD_BITS-1:0] rd_payload;
    logic [BANKS-1:0][READ_PORTS-1:0] rd_link_valid, rd_link_ready;
    logic [BANKS-1:0][READ_PORTS-1:0][READ_PAYLOAD_BITS-1:0] rd_link_payload;
    // An accepted read sits in a bank response slot from the next cycle until it
    // is consumed (one-cycle banks, held responses), so outstanding_q[p] equals
    // rsp_valid[p] and the offer needs no response tag: an outstanding read is
    // replaced exactly when its response is taken (rsp_ready).
    for (genvar p = 0; p < READ_PORTS; p++) begin : g_read_offer
        assign rd_offer[p] = rd_valid[p] && (!outstanding_q[p] || rsp_ready[p]) &&
            (int'(rd_addr[p]) < TOTAL_WORDS);
        assign rd_bank[p] = BANK_BITS'(int'(rd_addr[p]) % BANKS);
        assign rd_payload[p] = {ROW_BITS'(int'(rd_addr[p]) / BANKS), PORT_BITS'(p), rd_tag[p]};
    end
    CommonNetCrossbar #(.CLIENTS(READ_PORTS), .BANKS(BANKS), .DIRECTION(0), .PAYLOAD_BITS(READ_PAYLOAD_BITS),
        .CONNECTIVITY(READ_TOPOLOGY), .GROUPS(GROUPS)) read_net (
        .src_valid(rd_offer), .src_dest(rd_bank), .src_payload(rd_payload), .src_ready(rd_ready),
        .dst_valid(rd_link_valid), .dst_payload(rd_link_payload), .dst_ready(rd_link_ready));

    // Writes: routed by bank; each bank's allocator grants its write ports.
    logic [WRITE_PORTS-1:0] wr_offer;
    logic [WRITE_PORTS-1:0][BANK_BITS-1:0] wr_bank;
    logic [WRITE_PORTS-1:0][WRITE_PAYLOAD_BITS-1:0] wr_payload;
    logic [BANKS-1:0][WRITE_PORTS-1:0] wr_link_valid;
    logic [BANKS-1:0][WRITE_PORTS-1:0][WRITE_PAYLOAD_BITS-1:0] wr_link_payload;
    for (genvar p = 0; p < WRITE_PORTS; p++) begin : g_write_offer
        assign wr_offer[p] = wr_valid[p] && (int'(wr_addr[p]) < TOTAL_WORDS);
        assign wr_bank[p] = BANK_BITS'(int'(wr_addr[p]) % BANKS);
        assign wr_payload[p] = {ROW_BITS'(int'(wr_addr[p]) / BANKS), wr_data[p], wr_be[p]};
    end
    CommonNetCrossbar #(.CLIENTS(WRITE_PORTS), .BANKS(BANKS), .DIRECTION(0), .PAYLOAD_BITS(WRITE_PAYLOAD_BITS),
        .CONNECTIVITY(WRITE_TOPOLOGY), .GROUPS(GROUPS)) write_net (
        .src_valid(wr_offer), .src_dest(wr_bank), .src_payload(wr_payload), .src_ready(wr_ready),
        .dst_valid(wr_link_valid), .dst_payload(wr_link_payload), .dst_ready(wr_grant));

    // Multiwrite allocation (BANK_WRITE_PORTS > 1). The row of an ingress is the
    // same at every bank, so one comparison per ingress pair serves all banks.
    localparam int WRITE_PTR_BITS = (WRITE_PORTS > 1) ? $clog2(WRITE_PORTS) : 1;
    logic [WRITE_PORTS-1:0][WRITE_PORTS-1:0] wr_same_row;
    for (genvar p = 0; p < WRITE_PORTS; p++) begin : g_write_same_row
        for (genvar q = 0; q < WRITE_PORTS; q++) begin : g_other
            assign wr_same_row[p][q] = wr_payload[p][WRITE_PAYLOAD_BITS-1-:ROW_BITS] ==
                                       wr_payload[q][WRITE_PAYLOAD_BITS-1-:ROW_BITS];
        end
    end
    // Ingresses at or after the cursor. An unused pointer code counts modulo WRITE_PORTS.
    function automatic logic [WRITE_PORTS-1:0] write_from(input logic [WRITE_PTR_BITS-1:0] cursor);
        logic [WRITE_PTR_BITS-1:0] normalized;
        normalized = cursor;
        if ({1'b0,cursor} >= (WRITE_PTR_BITS+1)'(WRITE_PORTS))
            normalized = WRITE_PTR_BITS'({1'b0,cursor} - (WRITE_PTR_BITS+1)'(WRITE_PORTS));
        for (int p = 0; p < WRITE_PORTS; p++)
            write_from[p] = WRITE_PTR_BITS'(p) >= normalized;
    endfunction
    // First candidate at or after the cursor, else the first one from zero
    // (rotation order cursor, cursor+1, ... modulo WRITE_PORTS; one-hot or zero).
    function automatic logic [WRITE_PORTS-1:0] write_pick(
        input logic [WRITE_PORTS-1:0] candidates, from_cursor);
        logic [WRITE_PORTS-1:0] masked, prefix, all_prefix;
        masked = candidates & from_cursor;
        prefix = masked;
        all_prefix = candidates;
        for (int step = 1; step < WRITE_PORTS; step *= 2) begin
            prefix |= prefix << step;
            all_prefix |= all_prefix << step;
        end
        return (|masked) ? masked & ~(prefix << 1)
                         : candidates & ~(all_prefix << 1);
    endfunction

    for (genvar b = 0; b < BANKS; b++) begin : g_bank
        logic [BANK_READ_PORTS-1:0] accept;
        logic [BANK_READ_PORTS-1:0][ROW_BITS-1:0] rows;
        logic [BANK_READ_PORTS-1:0][BANK_TAG_BITS-1:0] tags;
        logic [WRITE_PORTS-1:0][ROW_BITS-1:0] link_row;
        logic [BANK_WRITE_PORTS-1:0] write_valid;
        logic [BANK_WRITE_PORTS-1:0][ROW_BITS-1:0] write_row;
        logic [BANK_WRITE_PORTS-1:0][WORD_BITS-1:0] write_word;
        logic [BANK_WRITE_PORTS-1:0][WORD_BITS/8-1:0] write_mask;
        for (genvar p = 0; p < WRITE_PORTS; p++) begin : g_link_row
            assign link_row[p] = wr_link_payload[b][p][WRITE_PAYLOAD_BITS-1-:ROW_BITS];
        end
        CommonRfArbiter #(.INPUTS(READ_PORTS), .GRANTS(BANK_READ_PORTS)) read_arb (
            .clk, .rst_n, .request(rd_link_valid[b]), .enable(bank_ready[b]), .grant(rd_grant[b]));
        if (BANK_WRITE_PORTS == 1) begin : g_single_write
            // Retain the original arbitration and its cycle-visible order.
            CommonRfArbiter #(.INPUTS(WRITE_PORTS), .GRANTS(1)) write_arb (
                .clk, .rst_n, .request(wr_link_valid[b]), .enable(rst_n), .grant(wr_slot_grant[b]));
        end else begin : g_multi_write
            logic [WRITE_PTR_BITS-1:0] next_q, next_d;
            logic [WRITE_PORTS-1:0] from_cursor, repeated, leader, taken;
            always_comb begin
                wr_slot_grant[b] = '0;
                next_d = next_q;
                // Distinct rows can commit together; same-row requests remain
                // pending, including disjoint byte masks. No grant is dropped
                // after arbitration, so the pointer tracks actual commits.
                // Rotation order starts at next_q. Write port w takes the first
                // request that is neither granted to an earlier port nor in a row
                // granted to one. That request is the (w+1)-th row leader: a
                // request with no request of its row before it in rotation order
                // (every request before the k-th leader is in one of the k-1
                // rows already seen). Leaders follow from the row comparison of
                // the ingress pairs (wr_same_row) without knowing any grant, and
                // each selection is a prefix network: no chain over the ingresses.
                from_cursor = write_from(next_q);
                for (int q = 0; q < WRITE_PORTS; q++) begin
                    repeated[q] = 1'b0;
                    for (int r = 0; r < WRITE_PORTS; r++)
                        // r is before q in rotation order.
                        if (r != q && wr_link_valid[b][r] && wr_same_row[r][q] &&
                            ((r < q) ? (from_cursor[r] || !from_cursor[q])
                                     : (from_cursor[r] && !from_cursor[q])))
                            repeated[q] = 1'b1;
                end
                leader = wr_link_valid[b] & ~repeated;
                taken = '0;
                for (int w = 0; w < BANK_WRITE_PORTS; w++) begin
                    // The first leader is the first request.
                    if (rst_n) wr_slot_grant[b][w] =
                        write_pick((w == 0) ? wr_link_valid[b] : (leader & ~taken), from_cursor);
                    taken |= wr_slot_grant[b][w];
                end
                // Rotate past the first commit, not the final one:
                // a later distinct-row grant must not continually
                // skip an earlier same-row contender (starvation).
                if (|wr_slot_grant[b][0]) begin
                    next_d = '0;
                    for (int p = 0; p < WRITE_PORTS; p++)
                        if (wr_slot_grant[b][0][p]) next_d |= WRITE_PTR_BITS'((p+1)%WRITE_PORTS);
                end
            end
            always_ff @(posedge clk) begin
                if (!rst_n) next_q <= '0;
                else next_q <= next_d;
            end
        end
        always_comb begin
            accept = '0; rows = '0; tags = '0; rd_link_ready[b] = '0;
            write_valid = '0; write_row = '0; write_word = '0; write_mask = '0;
            wr_grant[b] = '0;
            for (int r = 0; r < BANK_READ_PORTS; r++) begin
                accept[r] = |rd_grant[b][r];
                rd_link_ready[b] |= rd_grant[b][r];
                for (int p = 0; p < READ_PORTS; p++)
                    if (rd_grant[b][r][p]) begin
                        rows[r] |= rd_link_payload[b][p][READ_PAYLOAD_BITS-1-:ROW_BITS];
                        tags[r] |= rd_link_payload[b][p][BANK_TAG_BITS-1:0];
                    end
            end
            for (int w = 0; w < BANK_WRITE_PORTS; w++) begin
                write_valid[w] = |wr_slot_grant[b][w];
                wr_grant[b] |= wr_slot_grant[b][w];
                for (int p = 0; p < WRITE_PORTS; p++)
                    if (wr_slot_grant[b][w][p]) begin
                        write_row[w] |= link_row[p];
                        write_word[w] |= wr_link_payload[b][p][WORD_BITS/8+:WORD_BITS];
                        write_mask[w] |= wr_link_payload[b][p][WORD_BITS/8-1:0];
                    end
            end
        end
        CommonRfBank #(.WORD_BITS(WORD_BITS), .DEPTH(DEPTH), .READ_PORTS(BANK_READ_PORTS),
            .WRITE_PORTS(BANK_WRITE_PORTS), .TAG_BITS(BANK_TAG_BITS), .RESET_STORAGE(RESET_STORAGE)) storage (
            .clk, .rst_n, .rd_valid(accept), .rd_ready(bank_ready[b]), .rd_row(rows), .rd_tag(tags),
            .rsp_valid(bank_valid[b]), .rsp_ready(bank_rsp_ready[b]), .rsp_data(bank_data[b]), .rsp_tag(bank_tag[b]),
            .wr_valid(write_valid), .wr_row(write_row), .wr_data(write_word), .wr_be(write_mask));
    end

    // Read responses: bank ports return to the requesting ingress named in the tag.
    // At most one read per ingress is outstanding, so an ingress has at most one
    // valid response link and the merge needs no arbitration.
    logic [BANK_PORT_COUNT-1:0] bp_valid, bp_ready;
    logic [BANK_PORT_COUNT-1:0][PORT_BITS-1:0] bp_dest;
    logic [BANK_PORT_COUNT-1:0][RESPONSE_PAYLOAD_BITS-1:0] bp_payload;
    logic [READ_PORTS-1:0][BANK_PORT_COUNT-1:0] rsp_link_valid, rsp_link_ready;
    logic [READ_PORTS-1:0][BANK_PORT_COUNT-1:0][RESPONSE_PAYLOAD_BITS-1:0] rsp_link_payload;
    for (genvar b = 0; b < BANKS; b++) begin : g_bank_response
        for (genvar r = 0; r < BANK_READ_PORTS; r++) begin : g_port
            assign bp_valid[b*BANK_READ_PORTS+r] = bank_valid[b][r];
            assign bp_dest[b*BANK_READ_PORTS+r] = bank_tag[b][r][TAG_BITS+:PORT_BITS];
            assign bp_payload[b*BANK_READ_PORTS+r] = {bank_data[b][r], bank_tag[b][r][TAG_BITS-1:0]};
            // This path depends only on registered response state, not grants.
            assign bank_rsp_ready[b][r] = bp_ready[b*BANK_READ_PORTS+r];
        end
    end
    CommonNetCrossbar #(.CLIENTS(READ_PORTS), .BANKS(BANKS), .BANK_PORTS(BANK_READ_PORTS), .DIRECTION(1),
        .PAYLOAD_BITS(RESPONSE_PAYLOAD_BITS), .CONNECTIVITY(READ_TOPOLOGY), .GROUPS(GROUPS)) response_net (
        .src_valid(bp_valid), .src_dest(bp_dest), .src_payload(bp_payload), .src_ready(bp_ready),
        .dst_valid(rsp_link_valid), .dst_payload(rsp_link_payload), .dst_ready(rsp_link_ready));
    always_comb begin
        rsp_valid = '0; rsp_data = '0; rsp_tag = '0;
        for (int p = 0; p < READ_PORTS; p++) begin
            rsp_link_ready[p] = {BANK_PORT_COUNT{rsp_ready[p]}};
            for (int s = 0; s < BANK_PORT_COUNT; s++)
                if (rsp_link_valid[p][s]) begin
                    rsp_valid[p] = 1'b1;
                    rsp_data[p] |= rsp_link_payload[p][s][TAG_BITS+:WORD_BITS];
                    rsp_tag[p] |= rsp_link_payload[p][s][TAG_BITS-1:0];
                end
        end
    end
    always_ff @(posedge clk) begin
        if (!rst_n) outstanding_q <= '0;
        else for (int p = 0; p < READ_PORTS; p++) begin
            if (rsp_valid[p] && rsp_ready[p]) outstanding_q[p] <= 1'b0;
            if (rd_valid[p] && rd_ready[p]) outstanding_q[p] <= 1'b1;
        end
    end
    if (MEASURE_ENABLE) begin : g_measure
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                read_accepts <= '0; write_accepts <= '0;
                read_wait_cycles <= '0; write_wait_cycles <= '0; response_wait_cycles <= '0;
            end else begin
                read_accepts <= read_accepts + 64'($countones(rd_valid & rd_ready));
                write_accepts <= write_accepts + 64'($countones(wr_valid & wr_ready));
                read_wait_cycles <= read_wait_cycles + 64'($countones(rd_valid & ~rd_ready));
                write_wait_cycles <= write_wait_cycles + 64'($countones(wr_valid & ~wr_ready));
                response_wait_cycles <= response_wait_cycles + 64'($countones(rsp_valid & ~rsp_ready));
            end
        end
    end else begin : g_no_measure
        assign read_accepts = '0; assign write_accepts = '0;
        assign read_wait_cycles = '0; assign write_wait_cycles = '0; assign response_wait_cycles = '0;
    end
    // Observation has no path back into the design and is absent from synthesis.
    // Events describe PRE-edge handshakes. A response retires before a new
    // request on the same ingress is observed; tags may legally be reused.
    // synthesis translate_off
`ifdef RF_STAGE1_OBSERVE
    if (MEASURE_ENABLE) begin : g_stage1_observe
        import "DPI-C" function void rf_stage1_event(input string scope,
            input string event_name, input int slot, input longint token,
            input int address, input int detail);
        string observer_scope;
        initial observer_scope = $sformatf("%m");
        always @(posedge clk) begin
            if (!rst_n) begin
                rf_stage1_event(observer_scope,"common_reset",0,0,0,0);
                rf_stage1_event(observer_scope,"fabric_config",BANKS,longint'(READ_PORTS),TOTAL_WORDS,BANK_READ_PORTS);
                rf_stage1_event(observer_scope,"fabric_write_config",WRITE_PORTS,0,WRITE_TOPOLOGY,GROUPS);
                rf_stage1_event(observer_scope,"fabric_physical_write_config",BANK_WRITE_PORTS,0,BANKS,WRITE_PORTS);
            end else begin
                for (int p=0;p<READ_PORTS;p++) begin
                    if (rsp_valid[p]) begin
                        rf_stage1_event(observer_scope,"read_return",p,longint'(rsp_tag[p]),-1,int'(rsp_ready[p]));
                        if (rsp_ready[p])
                            rf_stage1_event(observer_scope,"read_consume",p,longint'(rsp_tag[p]),-1,0);
                    end
                    if (rd_valid[p]) begin
                        int bank, service, reason;
                        bank=int'(rd_addr[p])%BANKS; service=-1; reason=0;
                        rf_stage1_event(observer_scope,"read_offer",p,longint'(rd_tag[p]),int'(rd_addr[p]),0);
                        if (rd_ready[p]) begin
                            for (int r=0;r<BANK_READ_PORTS;r++)
                                if (rd_grant[bank][r][p]) service=bank*BANK_READ_PORTS+r;
                            rf_stage1_event(observer_scope,"read_accept",p,longint'(rd_tag[p]),int'(rd_addr[p]),service);
                        end else begin
                            if (int'(rd_addr[p])>=TOTAL_WORDS || !connected(READ_TOPOLOGY,p,bank,READ_PORTS)) reason=4;
                            else if (outstanding_q[p] && !(rsp_valid[p]&&rsp_ready[p])) reason=1;
                            else if (!(|bank_ready[bank])) reason=2;
                            else reason=3;
                            rf_stage1_event(observer_scope,"read_wait",p,longint'(rd_tag[p]),int'(rd_addr[p]),reason);
                        end
                    end else rf_stage1_event(observer_scope,"read_idle",p,0,0,0);
                end
                for (int p=0;p<WRITE_PORTS;p++) begin
                    if (wr_valid[p]) begin
                        rf_stage1_event(observer_scope,"write_offer",p,0,int'(wr_addr[p]),int'(wr_be[p]));
                        if (wr_ready[p])
                            rf_stage1_event(observer_scope,"write_accept",p,0,int'(wr_addr[p]),int'(wr_be[p]));
                        else rf_stage1_event(observer_scope,"write_wait",p,0,int'(wr_addr[p]),0);
                    end else rf_stage1_event(observer_scope,"write_idle",p,0,0,0);
                end
                for (int b=0;b<BANKS;b++) begin
                    int offered, eligible_count, granted, write_demand;
                    offered=0; eligible_count=0; granted=0; write_demand=0;
                    for (int p=0;p<READ_PORTS;p++)
                        if (rd_valid[p] && int'(rd_addr[p])<TOTAL_WORDS && int'(rd_addr[p])%BANKS==b && connected(READ_TOPOLOGY,p,b,READ_PORTS)) begin
                            offered++;
                            if (!outstanding_q[p] || (rsp_valid[p]&&rsp_ready[p])) eligible_count++;
                        end
                    for (int r=0;r<BANK_READ_PORTS;r++) granted+=int'(|rd_grant[b][r]);
                    for (int p=0;p<WRITE_PORTS;p++)
                        if (wr_valid[p] && int'(wr_addr[p])<TOTAL_WORDS && int'(wr_addr[p])%BANKS==b && connected(WRITE_TOPOLOGY,p,b,WRITE_PORTS)) write_demand++;
                    rf_stage1_event(observer_scope,"bank_service",b,longint'(eligible_count),granted,$countones(bank_ready[b]));
                    rf_stage1_event(observer_scope,"bank_response",b,longint'($countones(bank_valid[b])),
                        $countones(bank_valid[b]&~bank_rsp_ready[b]),offered);
                    rf_stage1_event(observer_scope,"bank_write",b,longint'(write_demand),$countones(wr_grant[b]),0);
                    for (int w=0;w<BANK_WRITE_PORTS;w++)
                        if (|wr_slot_grant[b][w])
                            for (int p=0;p<WRITE_PORTS;p++)
                                if (wr_slot_grant[b][w][p])
                                    rf_stage1_event(observer_scope,"bank_write_slot",b*BANK_WRITE_PORTS+w,
                                        longint'(p),int'(wr_addr[p]),int'(wr_be[p]));
                end
            end
        end
    end
`endif
    // synthesis translate_on
    initial begin
        if (WORD_BITS != 32 || BANKS < 1 || (BANKS & (BANKS-1)) != 0 ||
            TOTAL_WORDS < BANKS || TOTAL_WORDS % BANKS != 0 ||
            READ_PORTS < 1 || WRITE_PORTS < 1 || BANK_READ_PORTS < 1 || BANK_WRITE_PORTS < 1 || TAG_BITS < 1)
            $fatal(1,"Invalid common RF dimensions");
        if (READ_TOPOLOGY < 0 || READ_TOPOLOGY > 2 || WRITE_TOPOLOGY < 0 || WRITE_TOPOLOGY > 2 || GROUPS < 1 ||
            ((READ_TOPOLOGY == 1 || WRITE_TOPOLOGY == 1) && BANKS % GROUPS != 0) ||
            (READ_TOPOLOGY == 1 && READ_PORTS % GROUPS != 0) || (WRITE_TOPOLOGY == 1 && WRITE_PORTS % GROUPS != 0))
            $fatal(1,"Invalid common RF topology");
        if ((READ_TOPOLOGY == 2 && READ_PORTS < BANKS) || (WRITE_TOPOLOGY == 2 && WRITE_PORTS < BANKS))
            $fatal(1,"LOCAL requires coverage of all banks");
    end
    // synthesis translate_off
    always @(posedge clk) if (rst_n) begin
        for (int p = 0; p < READ_PORTS; p++)
            assert (outstanding_q[p] == rsp_valid[p]) else $fatal(1,"RF outstanding read without a held response");
        for (int p = 0; p < READ_PORTS; p++) if (rd_valid[p]) begin
            assert (int'(rd_addr[p]) < TOTAL_WORDS) else $fatal(1,"RF read address out of range");
            assert (connected(READ_TOPOLOGY,p,int'(rd_addr[p])%BANKS,READ_PORTS)) else $fatal(1,"Unreachable RF read");
        end
        for (int p = 0; p < WRITE_PORTS; p++) if (wr_valid[p]) begin
            assert (int'(wr_addr[p]) < TOTAL_WORDS) else $fatal(1,"RF write address out of range");
            assert (connected(WRITE_TOPOLOGY,p,int'(wr_addr[p])%BANKS,WRITE_PORTS)) else $fatal(1,"Unreachable RF write");
        end
    end
    // synthesis translate_on
endmodule
