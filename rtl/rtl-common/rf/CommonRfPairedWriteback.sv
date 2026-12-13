// Reference adapter for one logical value stored in two physical 32-bit words.
// Both addresses belong to ONE architectural register; no fN/f(N+1) pairing is
// implied. The architecture-specific mapper supplies the physical addresses.
//
// Each output feeds a CommonRfWritebackBuffer (or an equivalent tagged path).
// Its ACK MUST mean bank commit, not FIFO admission. A command remains busy
// until every enabled half has committed and its completion is consumed.
//
// This is NOT an atomic two-bank write and does NOT implement ISA hazards. The
// caller must reserve the complete destination before admission and prevent
// all dependent reads/overlapping writes until done_valid && done_ready.
// This single-descriptor reference is a correctness foundation, not an II=1
// FP64 writeback implementation. Reset must flush the downstream queues too.
module CommonRfPairedWriteback #(
    parameter int ADDR_BITS = 8,
    parameter int TAG_BITS = 16
) (
    input logic clk, rst_n,
    input logic cmd_valid,
    output logic cmd_ready,
    input logic [1:0][ADDR_BITS-1:0] cmd_addr,
    input logic [63:0] cmd_data,
    input logic [7:0] cmd_be,
    input logic [TAG_BITS-1:0] cmd_tag,
    output logic busy,
    output logic done_valid,
    input logic done_ready,
    output logic [TAG_BITS-1:0] done_tag,
    output logic [1:0] wr_valid,
    input logic [1:0] wr_ready,
    output logic [1:0][ADDR_BITS-1:0] wr_addr,
    output logic [1:0][31:0] wr_data,
    output logic [1:0][3:0] wr_be,
    output logic [1:0][TAG_BITS:0] wr_tag,
    input logic [1:0] ack_valid,
    output logic [1:0] ack_ready,
    input logic [1:0][TAG_BITS:0] ack_tag
);
    logic active_q;
    logic [1:0] need_q, sent_q, acked_q, accepted, valid_ack;
    logic [1:0][ADDR_BITS-1:0] addr_q;
    logic [63:0] data_q;
    logic [7:0] be_q;
    logic [TAG_BITS-1:0] tag_q;

    assign cmd_ready = rst_n && !active_q;
    assign busy = rst_n && active_q;
    assign done_valid = rst_n && active_q && ((acked_q & need_q) == need_q);
    assign done_tag = tag_q;
    assign wr_addr = addr_q;
    assign wr_data = data_q;
    assign wr_be = be_q;
    assign wr_valid = {2{rst_n && active_q}} & need_q & ~sent_q;
    assign accepted = wr_valid & wr_ready;
    assign ack_ready = {2{rst_n && active_q}};
    for (genvar h = 0; h < 2; h++) begin : g_half
        assign wr_tag[h] = {tag_q, 1'(h)};
        // A malformed/stale ACK cannot release the architectural dependency,
        // even with synthesis assertions removed. It is a protocol error.
        assign valid_ack[h] = active_q && need_q[h] && !acked_q[h] &&
            (sent_q[h] || accepted[h]) && ack_tag[h] == {tag_q, 1'(h)};
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            active_q <= 1'b0;
            need_q <= '0; sent_q <= '0; acked_q <= '0;
            addr_q <= '0; data_q <= '0; be_q <= '0; tag_q <= '0;
        end else begin
            if (done_valid && done_ready) active_q <= 1'b0;
            if (cmd_valid && cmd_ready) begin
                active_q <= 1'b1;
                need_q <= {|cmd_be[7:4], |cmd_be[3:0]};
                sent_q <= '0; acked_q <= '0;
                addr_q <= cmd_addr; data_q <= cmd_data;
                be_q <= cmd_be; tag_q <= cmd_tag;
            end else if (active_q) begin
                sent_q <= sent_q | accepted;
                acked_q <= acked_q | (ack_valid & ack_ready & valid_ack);
            end
        end
    end

    initial begin
        if (ADDR_BITS < 1 || TAG_BITS < 1)
            $fatal(1, "Invalid paired RF writeback dimensions");
    end
    // synthesis translate_off
    always @(posedge clk) if (rst_n) begin
        if (cmd_valid && cmd_ready && |cmd_be[3:0] && |cmd_be[7:4])
            assert (cmd_addr[0] != cmd_addr[1])
                else $fatal(1, "Paired RF writeback aliases its two enabled words");
        for (int h = 0; h < 2; h++) if (ack_valid[h])
            assert (valid_ack[h])
                else $fatal(1, "Unexpected, stale or duplicate paired RF ACK");
        if (done_valid)
            assert (active_q && ((sent_q & need_q) == need_q))
                else $fatal(1, "Paired RF writeback completed before both bank ACKs");
    end
    // synthesis translate_on
endmodule
