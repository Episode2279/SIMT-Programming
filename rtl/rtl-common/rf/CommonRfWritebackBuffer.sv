// One ingress FIFO, preserves ingress order. Acknowledgement means the write
// reached the bank, NOT just this FIFO. One elastic acknowledgement slot.
module CommonRfWritebackBuffer #(
    parameter int ADDR_BITS = 8,
    parameter int TAG_BITS = 16,
    parameter int DEPTH = 2,
    parameter bit MEASURE_ENABLE = 1'b0,
    localparam int PTR_BITS = (DEPTH > 1) ? $clog2(DEPTH) : 1,
    localparam int COUNT_BITS = $clog2(DEPTH+1)
) (
    input logic clk, rst_n,
    input logic in_valid,
    output logic in_ready,
    input logic [ADDR_BITS-1:0] in_addr,
    input logic [31:0] in_data,
    input logic [3:0] in_be,
    input logic [TAG_BITS-1:0] in_tag,
    output logic wr_valid,
    input logic wr_ready,
    output logic [ADDR_BITS-1:0] wr_addr,
    output logic [31:0] wr_data,
    output logic [3:0] wr_be,
    output logic ack_valid,
    input logic ack_ready,
    output logic [TAG_BITS-1:0] ack_tag,
    output logic [COUNT_BITS-1:0] free_entries
);
    logic [DEPTH-1:0][ADDR_BITS-1:0] addr_q;
    logic [DEPTH-1:0][31:0] data_q;
    logic [DEPTH-1:0][3:0] be_q;
    logic [DEPTH-1:0][TAG_BITS-1:0] tag_q;
    logic [PTR_BITS-1:0] head_q, tail_q;
    logic [COUNT_BITS-1:0] count_q;
    logic push, pop;
    // (pointer + 1) modulo DEPTH as constants per pointer code (DEPTH need not be
    // a power of two): no divider.
    function automatic logic [PTR_BITS-1:0] pointer_after(input logic [PTR_BITS-1:0] pointer);
        pointer_after = '0;
        for (int code = 0; code < (1 << PTR_BITS); code++)
            if (pointer == PTR_BITS'(code)) pointer_after = PTR_BITS'((code+1)%DEPTH);
    endfunction
    assign in_ready = rst_n && int'(count_q) < DEPTH;
    assign wr_valid = rst_n && count_q != 0 && (!ack_valid || ack_ready);
    assign wr_addr = addr_q[head_q];
    assign wr_data = data_q[head_q];
    assign wr_be = be_q[head_q];
    assign free_entries = COUNT_BITS'(DEPTH)-count_q;
    assign push = in_valid && in_ready;
    assign pop = wr_valid && wr_ready;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head_q <= '0; tail_q <= '0; count_q <= '0;
            addr_q <= '0; data_q <= '0; be_q <= '0; tag_q <= '0;
            ack_valid <= 1'b0; ack_tag <= '0;
        end else begin
            if (ack_valid && ack_ready) ack_valid <= 1'b0;
            case ({push,pop})
                2'b10: count_q <= count_q + COUNT_BITS'(1);
                2'b01: count_q <= count_q - COUNT_BITS'(1);
                default: ;
            endcase
            if (push) begin
                addr_q[tail_q] <= in_addr; data_q[tail_q] <= in_data;
                be_q[tail_q] <= in_be; tag_q[tail_q] <= in_tag;
                tail_q <= pointer_after(tail_q);
            end
            if (pop) begin
                ack_valid <= 1'b1; ack_tag <= tag_q[head_q];
                head_q <= pointer_after(head_q);
            end
        end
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
                rf_stage1_event(observer_scope,"wb_config",DEPTH,0,0,0);
            end else begin
                rf_stage1_event(observer_scope,"wb_state",DEPTH,longint'(count_q),int'(ack_valid),
                    int'(in_valid&&!in_ready) | (int'(ack_valid&&!ack_ready)<<1));
                // Retire the old ACK before replacing its elastic slot.
                if (ack_valid) begin
                    rf_stage1_event(observer_scope,"wb_ack_present",0,longint'(ack_tag),-1,int'(ack_ready));
                    if (ack_ready) rf_stage1_event(observer_scope,"wb_ack",0,longint'(ack_tag),-1,0);
                end
                if (pop) rf_stage1_event(observer_scope,"wb_commit",int'(head_q),longint'(tag_q[head_q]),int'(wr_addr),int'(wr_be));
                if (in_valid) begin
                    rf_stage1_event(observer_scope,"wb_offer",0,longint'(in_tag),int'(in_addr),int'(in_be));
                    if (push) rf_stage1_event(observer_scope,"wb_enqueue",int'(tail_q),longint'(in_tag),int'(in_addr),int'(in_be));
                end else rf_stage1_event(observer_scope,"wb_idle",0,0,0,0);
            end
        end
    end
`endif
    // synthesis translate_on
    initial begin
        if (DEPTH < 1 || ADDR_BITS < 1 || TAG_BITS < 1) $fatal(1,"Invalid RF writeback buffer dimensions");
    end
endmodule
