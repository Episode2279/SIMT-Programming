// Finite, architecture-neutral operand collection. A command supplies an
// item bitmap, PHYSICAL word addresses and an opaque tag. Item i belongs to
// read ingress i % READ_PORTS: no hidden any-item-to-any-port steering.
// Groups normally complete out of order; ORDERED_COMPLETION selects an in-order
// finite window for sequential vector beats. Neither mode tracks ISA hazards.
module CommonRfOperandCollector #(
    parameter int TOTAL_WORDS = 256,
    parameter int READ_PORTS = 24,
    parameter int ITEMS = 24,
    parameter int SLOTS = 8,
    parameter int META_BITS = 16,
    parameter int BANKS = 8,
    parameter int TOPOLOGY = 0,
    parameter int GROUPS = 1,
    parameter bit ORDERED_COMPLETION = 1'b0,
    parameter bit MEASURE_ENABLE = 1'b0,
    localparam int ADDR_BITS = (TOTAL_WORDS > 1) ? $clog2(TOTAL_WORDS) : 1,
    localparam int SLOT_BITS = (SLOTS > 1) ? $clog2(SLOTS) : 1,
    localparam int ITEM_BITS = (ITEMS > 1) ? $clog2(ITEMS) : 1,
    localparam int RF_TAG_BITS = SLOT_BITS + ITEM_BITS,
    localparam int SCAN_BITS = (SLOTS*ITEMS > 1) ? $clog2(SLOTS*ITEMS) : 1
) (
    input logic clk, rst_n,
    input logic cmd_valid,
    output logic cmd_ready,
    input logic [ITEMS-1:0] cmd_mask,
    input logic [ITEMS-1:0][ADDR_BITS-1:0] cmd_addr,
    input logic [META_BITS-1:0] cmd_tag,
    output logic done_valid,
    input logic done_ready,
    output logic [ITEMS-1:0] done_mask,
    output logic [ITEMS-1:0][31:0] done_data,
    output logic [META_BITS-1:0] done_tag,
    output logic [READ_PORTS-1:0] rd_valid,
    input logic [READ_PORTS-1:0] rd_ready,
    output logic [READ_PORTS-1:0][ADDR_BITS-1:0] rd_addr,
    output logic [READ_PORTS-1:0][RF_TAG_BITS-1:0] rd_tag,
    input logic [READ_PORTS-1:0] rsp_valid,
    output logic [READ_PORTS-1:0] rsp_ready,
    input logic [READ_PORTS-1:0][31:0] rsp_data,
    input logic [READ_PORTS-1:0][RF_TAG_BITS-1:0] rsp_tag,
    output logic [63:0] incomplete_slot_cycles,
    output logic [63:0] completed_groups
);
    logic [SLOTS-1:0] active_q;
    logic [SLOTS-1:0][ITEMS-1:0] need_q, reserved_q, have_q;
    logic [SLOTS-1:0][ITEMS-1:0][ADDR_BITS-1:0] addresses_q;
    logic [SLOTS-1:0][ITEMS-1:0][31:0] values_q;
    logic [SLOTS-1:0][META_BITS-1:0] meta_q;
    logic [READ_PORTS-1:0][SCAN_BITS-1:0] scan_q;
    logic [READ_PORTS-1:0] select_valid;
    logic [READ_PORTS-1:0] select_incoming;
    logic [READ_PORTS-1:0][SLOT_BITS-1:0] select_slot;
    logic [READ_PORTS-1:0][ITEM_BITS-1:0] select_item;
    logic [READ_PORTS-1:0][SCAN_BITS-1:0] scan_next;
    logic free_valid, completion_valid;
    logic [SLOT_BITS-1:0] free_slot, completion_slot, done_slot_q, completion_rr_q;
    logic [SLOT_BITS-1:0] head_q, tail_q;
    logic [SLOTS-1:0] complete, incomplete;
    logic [SLOTS-1:0][ITEMS-1:0] returned;
    // Modular successors of a slot register: (slot + offset) modulo SLOTS, and the
    // scan position after item `item` of that slot, modulo SLOTS*ITEMS. SLOTS and
    // SLOTS*ITEMS need not be powers of two, so the results are constants per
    // register code, selected by the code (every code included): no divider.
    function automatic logic [SLOT_BITS-1:0] slot_plus(input logic [SLOT_BITS-1:0] slot, input int offset);
        slot_plus = '0;
        for (int code = 0; code < (1 << SLOT_BITS); code++)
            if (slot == SLOT_BITS'(code)) slot_plus = SLOT_BITS'((code+offset)%SLOTS);
    endfunction
    function automatic logic [SCAN_BITS-1:0] scan_after(input logic [SLOT_BITS-1:0] slot, input int item);
        scan_after = '0;
        for (int code = 0; code < (1 << SLOT_BITS); code++)
            if (slot == SLOT_BITS'(code)) scan_after = SCAN_BITS'((code*ITEMS+item+1)%(SLOTS*ITEMS));
    endfunction
    function automatic bit reachable(input int port_idx, bank_idx);
        case (TOPOLOGY)
            0: return 1'b1;
            1: return port_idx/(READ_PORTS/GROUPS) == bank_idx/(BANKS/GROUPS);
            2: return port_idx%BANKS == bank_idx;
            default: return 1'b0;
        endcase
    endfunction
    // Ordered collection may recycle the consumed head on this edge. There is
    // no operand-data bypass: new commands still traverse registered requests
    // and synchronous bank responses. Default admission timing is unchanged.
    // Keep admission independent of cmd_valid/request selection.
    always_comb begin
        free_valid = 1'b0; free_slot = '0;
        if (ORDERED_COMPLETION) begin
            free_slot = tail_q;
            free_valid = !active_q[tail_q] ||
                (done_valid && done_ready && done_slot_q == tail_q);
        end else begin
            for (int s = 0; s < SLOTS; s++)
                if (!active_q[s] && !free_valid) begin
                    free_valid = 1'b1; free_slot = SLOT_BITS'(s);
                end
        end
    end
    always_comb begin
        // A response is registered into values_q on this edge. Select its
        // completed group on the SAME edge, so the registered done interface
        // presents that data next cycle, without another completion bubble.
        // A response of ingress p carries one of p's own items (i % READ_PORTS == p, asserted below), so
        // only those items are decoded: no path from an ingress to another ingress's items.
        returned = '0;
        for (int p = 0; p < READ_PORTS; p++)
            for (int i = 0; i < ITEMS; i++)
                if (i % READ_PORTS == p && rsp_valid[p] && rsp_ready[p] &&
                    rsp_tag[p][ITEM_BITS-1:0] == ITEM_BITS'(i))
                    returned[rsp_tag[p][ITEM_BITS+:SLOT_BITS]][i] = 1'b1;
        complete = '0; incomplete = '0;
        for (int s = 0; s < SLOTS; s++) begin
            complete[s] = active_q[s] && (((have_q[s] | returned[s]) & need_q[s]) == need_q[s]);
            // Measurement retains its original pre-edge occupancy definition.
            incomplete[s] = active_q[s] && ((have_q[s] & need_q[s]) != need_q[s]);
        end
        completion_valid = 1'b0; completion_slot = '0;
        if (ORDERED_COMPLETION) begin
            completion_slot = done_valid && done_ready
                ? slot_plus(head_q, 1) : head_q;
            completion_valid = complete[completion_slot] &&
                !(done_valid && done_slot_q == completion_slot);
        end else begin
            for (int off = 0; off < SLOTS; off++) begin
                if (!completion_valid && complete[slot_plus(completion_rr_q, off)] &&
                    !(done_valid && done_slot_q == slot_plus(completion_rr_q, off))) begin
                    completion_valid = 1'b1;
                    completion_slot = slot_plus(completion_rr_q, off);
                end
            end
        end
        // The next request of every ingress is selected whether or not its
        // request register can take it: the selection is used only when that
        // register advances (!rd_valid || rd_ready, below), so the bank grant
        // of this cycle only enables the registers and passes no selection.
        select_valid = '0; select_incoming = '0;
        select_slot = '0; select_item = '0; scan_next = scan_q;
        for (int p = 0; p < READ_PORTS; p++) begin
            if (SCAN_BITS <= 30) begin : static_candidates
                logic [SCAN_BITS-1:0] start_index;
                // A pointer encoding is below 2*(SLOTS*ITEMS), including the
                // one-candidate case. Normalize once, even for unused pointer
                // encodings: no reset/reachability assumption is required.
                start_index = scan_q[p];
                if ({1'b0, scan_q[p]} >= (SCAN_BITS+1)'(SLOTS*ITEMS))
                    start_index = SCAN_BITS'({1'b0, scan_q[p]} - (SCAN_BITS+1)'(SLOTS*ITEMS));
                // Enumerate CONSTANT slot/item coordinates, first at/after the
                // cursor and then before it. This is the same cyclic priority
                // as scanning offsets, without variable division/modulo or
                // variable-index reads of the candidate eligibility arrays.
                // Item-to-ingress ownership and successor values are constants
                // after loop unrolling; each ingress only keeps its own items.
                for (int pass = 0; pass < 2; pass++) begin
                    for (int s = 0; s < SLOTS; s++) begin
                        for (int i = 0; i < ITEMS; i++) begin
                            if (i%READ_PORTS == p && !select_valid[p] &&
                                ((pass == 0 && SCAN_BITS'(s*ITEMS+i) >= start_index) ||
                                 (pass == 1 && SCAN_BITS'(s*ITEMS+i) < start_index)) &&
                                active_q[s] && need_q[s][i] && !reserved_q[s][i]) begin
                                select_valid[p] = 1'b1;
                                select_slot[p] = SLOT_BITS'(s);
                                select_item[p] = ITEM_BITS'(i);
                                scan_next[p] = SCAN_BITS'((s*ITEMS+i+1)%(SLOTS*ITEMS));
                            end
                        end
                    end
                end
            end else begin : legacy_signed_index
                // Keep the original signed-overflow behavior above the proved
                // nonnegative signed-int domain (SCAN_BITS <= 30).
                for (int off = 0; off < SLOTS*ITEMS; off++) begin
                if (!select_valid[p] &&
                    (((int'(scan_q[p])+off)%(SLOTS*ITEMS))%ITEMS)%READ_PORTS == p &&
                    active_q[((int'(scan_q[p])+off)%(SLOTS*ITEMS))/ITEMS] &&
                    need_q[((int'(scan_q[p])+off)%(SLOTS*ITEMS))/ITEMS][((int'(scan_q[p])+off)%(SLOTS*ITEMS))%ITEMS] &&
                    !reserved_q[((int'(scan_q[p])+off)%(SLOTS*ITEMS))/ITEMS][((int'(scan_q[p])+off)%(SLOTS*ITEMS))%ITEMS]) begin
                    select_valid[p] = 1'b1;
                    select_slot[p] = SLOT_BITS'(((int'(scan_q[p])+off)%(SLOTS*ITEMS))/ITEMS);
                    select_item[p] = ITEM_BITS'(((int'(scan_q[p])+off)%(SLOTS*ITEMS))%ITEMS);
                    scan_next[p] = SCAN_BITS'((int'(scan_q[p])+off+1)%(SLOTS*ITEMS));
                end
                end
            end
            // Fill an available registered request slot directly at admission.
            // Existing work has priority; each item keeps its fixed ingress.
            // Bank reads remain synchronous and neither data nor bank ACKs
            // bypass any register. No extra slot, port or RF capacity is added.
            for (int i = 0; i < ITEMS; i++) begin
                if (!select_valid[p] &&
                    rst_n && cmd_valid && free_valid && i%READ_PORTS == p && cmd_mask[i]) begin
                    select_valid[p] = 1'b1;
                    select_incoming[p] = 1'b1;
                    select_slot[p] = free_slot;
                    select_item[p] = ITEM_BITS'(i);
                    scan_next[p] = scan_after(free_slot, i);
                end
            end
        end
    end
    assign cmd_ready = rst_n && free_valid;
    assign done_mask = need_q[done_slot_q];
    assign done_data = values_q[done_slot_q];
    assign done_tag = meta_q[done_slot_q];
    assign rsp_ready = {READ_PORTS{rst_n}}; // Every issued item has reserved storage.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            active_q <= '0; need_q <= '0; reserved_q <= '0; have_q <= '0;
            addresses_q <= '0; values_q <= '0; meta_q <= '0;
            rd_valid <= '0; rd_addr <= '0; rd_tag <= '0; scan_q <= '0;
            done_valid <= 1'b0; done_slot_q <= '0; completion_rr_q <= '0;
            head_q <= '0; tail_q <= '0;
        end else begin
            if (done_valid && done_ready) begin
                active_q[done_slot_q] <= 1'b0;
                completion_rr_q <= slot_plus(done_slot_q, 1);
                if (ORDERED_COMPLETION) head_q <= slot_plus(head_q, 1);
            end
            if (!done_valid || done_ready) begin
                done_valid <= completion_valid;
                if (completion_valid) done_slot_q <= completion_slot;
            end
            if (cmd_valid && cmd_ready) begin
                active_q[free_slot] <= 1'b1;
                need_q[free_slot] <= cmd_mask;
                reserved_q[free_slot] <= '0;
                have_q[free_slot] <= '0;
                addresses_q[free_slot] <= cmd_addr;
                values_q[free_slot] <= '0;
                meta_q[free_slot] <= cmd_tag;
                if (ORDERED_COMPLETION) tail_q <= slot_plus(tail_q, 1);
            end
            for (int p = 0; p < READ_PORTS; p++) begin
                if (!rd_valid[p] || rd_ready[p]) begin
                    rd_valid[p] <= select_valid[p];
                    if (select_valid[p]) begin
                        rd_addr[p] <= select_incoming[p]
                            ? cmd_addr[select_item[p]] : addresses_q[select_slot[p]][select_item[p]];
                        rd_tag[p] <= {select_slot[p], select_item[p]};
                        reserved_q[select_slot[p]][select_item[p]] <= 1'b1;
                        scan_q[p] <= scan_next[p];
                    end
                end
                for (int i = 0; i < ITEMS; i++)
                    if (i % READ_PORTS == p && rsp_valid[p] && rsp_ready[p] &&
                        rsp_tag[p][ITEM_BITS-1:0] == ITEM_BITS'(i)) begin
                        values_q[rsp_tag[p][ITEM_BITS+:SLOT_BITS]][i] <= rsp_data[p];
                        have_q[rsp_tag[p][ITEM_BITS+:SLOT_BITS]][i] <= 1'b1;
                    end
            end
        end
    end
    if (MEASURE_ENABLE) begin : g_measure
        always_ff @(posedge clk) begin
            if (!rst_n) begin incomplete_slot_cycles <= '0; completed_groups <= '0; end
            else begin
                incomplete_slot_cycles <= incomplete_slot_cycles + 64'($countones(incomplete));
                completed_groups <= completed_groups + 64'(done_valid && done_ready);
            end
        end
    end else begin : g_no_measure
        assign incomplete_slot_cycles = '0;
        assign completed_groups = '0;
    end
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
                rf_stage1_event(observer_scope,"collector_config",SLOTS,longint'(ITEMS),READ_PORTS,0);
            end else begin
                // ready means stored operand completeness BEFORE this edge,
                // distinct from selected done-valid and downstream consumption.
                for (int s=0;s<SLOTS;s++)
                    if (active_q[s] && ((have_q[s]&need_q[s])==need_q[s]))
                        rf_stage1_event(observer_scope,"collector_ready",s,longint'(meta_q[s]),$countones(need_q[s]),0);
                if (done_valid) begin
                    rf_stage1_event(observer_scope,"collector_present",int'(done_slot_q),longint'(done_tag),0,int'(done_ready));
                    if (done_ready)
                        rf_stage1_event(observer_scope,"collector_consume",int'(done_slot_q),longint'(done_tag),$countones(done_mask),0);
                end
                rf_stage1_event(observer_scope,"collector_state",SLOTS,longint'($countones(active_q)),
                    $countones(incomplete),int'(cmd_valid&&!cmd_ready));
                if (cmd_valid) begin
                    rf_stage1_event(observer_scope,"collector_offer",0,longint'(cmd_tag),$countones(cmd_mask),0);
                    if (cmd_ready) begin
                        rf_stage1_event(observer_scope,"collector_accept",int'(free_slot),longint'(cmd_tag),$countones(cmd_mask),0);
                        for (int i=0;i<ITEMS;i++) if (cmd_mask[i])
                            rf_stage1_event(observer_scope,"collector_item",int'(free_slot),longint'(cmd_tag),int'(cmd_addr[i]),i);
                    end
                end else rf_stage1_event(observer_scope,"collector_idle",0,0,0,0);
            end
        end
    end
`endif
    // synthesis translate_on
    initial begin
        if (TOTAL_WORDS < 1 || ITEMS < 1 || SLOTS < 1 || READ_PORTS < 1 || META_BITS < 1 ||
            BANKS < 1 || TOTAL_WORDS % BANKS != 0 || TOPOLOGY < 0 || TOPOLOGY > 2 || GROUPS < 1)
            $fatal(1,"Invalid RF collector dimensions");
        if (TOPOLOGY == 1 && (BANKS % GROUPS != 0 || READ_PORTS % GROUPS != 0))
            $fatal(1,"Collector GROUPED topology requires divisible banks and ingress ports");
    end
    // synthesis translate_off
    always @(posedge clk) if (rst_n) begin
        if (done_valid) begin
            assert (active_q[done_slot_q] && ((have_q[done_slot_q] & need_q[done_slot_q]) == need_q[done_slot_q]))
                else $fatal(1,"Collector presented an incomplete/inactive group");
            if (ORDERED_COMPLETION) assert (done_slot_q == head_q)
                else $fatal(1,"Ordered collector bypassed its oldest group");
        end
        if (cmd_valid && cmd_ready)
            for (int i = 0; i < ITEMS; i++) if (cmd_mask[i]) begin
                assert (int'(cmd_addr[i]) < TOTAL_WORDS) else $fatal(1,"Collector address out of range");
                assert (reachable(i%READ_PORTS,int'(cmd_addr[i])%BANKS)) else $fatal(1,"Unreachable collector item");
            end
        for (int p = 0; p < READ_PORTS; p++) if (rsp_valid[p]) begin
            assert (int'(rsp_tag[p][ITEM_BITS+:SLOT_BITS]) < SLOTS && int'(rsp_tag[p][ITEM_BITS-1:0]) < ITEMS)
                else $fatal(1,"Collector response tag out of range");
            assert (active_q[rsp_tag[p][ITEM_BITS+:SLOT_BITS]] &&
                reserved_q[rsp_tag[p][ITEM_BITS+:SLOT_BITS]][rsp_tag[p][ITEM_BITS-1:0]] &&
                !have_q[rsp_tag[p][ITEM_BITS+:SLOT_BITS]][rsp_tag[p][ITEM_BITS-1:0]])
                else $fatal(1,"Unexpected/duplicate collector response");
            assert (int'(rsp_tag[p][ITEM_BITS-1:0])%READ_PORTS == p)
                else $fatal(1,"Collector response returned on wrong ingress");
        end
    end
    // synthesis translate_on
endmodule
