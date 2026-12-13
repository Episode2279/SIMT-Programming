// Complete common structure for standalone use and future architecture adapters.
// No architecture files instantiate this yet. Commands use physical addresses.
module CommonRfSubsystem #(
    parameter int TOTAL_WORDS = 256,
    parameter int BANKS = 8,
    parameter int BANK_READ_PORTS = 3,
    parameter int BANK_WRITE_PORTS = 1,
    parameter int READ_PORTS = 24,
    parameter int WRITE_PORTS = 8,
    parameter int ITEMS = 24,
    parameter int COLLECTOR_SLOTS = 8,
    parameter int WB_DEPTH = 2,
    parameter int META_BITS = 16,
    parameter int TOPOLOGY = 0,
    parameter int GROUPS = 1,
    parameter bit RESET_STORAGE = 1'b0,
    parameter bit MEASURE_ENABLE = 1'b0,
    localparam int ADDR_BITS = (TOTAL_WORDS > 1) ? $clog2(TOTAL_WORDS) : 1,
    localparam int RF_TAG_BITS = ((COLLECTOR_SLOTS > 1) ? $clog2(COLLECTOR_SLOTS) : 1) + ((ITEMS > 1) ? $clog2(ITEMS) : 1),
    localparam int WB_COUNT_BITS = $clog2(WB_DEPTH+1)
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
    input logic [WRITE_PORTS-1:0] wb_valid,
    output logic [WRITE_PORTS-1:0] wb_ready,
    input logic [WRITE_PORTS-1:0][ADDR_BITS-1:0] wb_addr,
    input logic [WRITE_PORTS-1:0][31:0] wb_data,
    input logic [WRITE_PORTS-1:0][3:0] wb_be,
    input logic [WRITE_PORTS-1:0][META_BITS-1:0] wb_tag,
    output logic [WRITE_PORTS-1:0] wb_ack_valid,
    input logic [WRITE_PORTS-1:0] wb_ack_ready,
    output logic [WRITE_PORTS-1:0][META_BITS-1:0] wb_ack_tag,
    output logic [WRITE_PORTS-1:0][WB_COUNT_BITS-1:0] wb_free_entries,
    output logic [63:0] read_accepts, write_accepts,
    output logic [63:0] read_wait_cycles, write_wait_cycles, response_wait_cycles,
    output logic [63:0] incomplete_slot_cycles, completed_groups
);
    logic [READ_PORTS-1:0] rd_valid, rd_ready, rsp_valid, rsp_ready;
    logic [READ_PORTS-1:0][ADDR_BITS-1:0] rd_addr;
    logic [READ_PORTS-1:0][RF_TAG_BITS-1:0] rd_tag, rsp_tag;
    logic [READ_PORTS-1:0][31:0] rsp_data;
    logic [WRITE_PORTS-1:0] wr_valid, wr_ready;
    logic [WRITE_PORTS-1:0][ADDR_BITS-1:0] wr_addr;
    logic [WRITE_PORTS-1:0][31:0] wr_data;
    logic [WRITE_PORTS-1:0][3:0] wr_be;
    CommonRfOperandCollector #(.TOTAL_WORDS(TOTAL_WORDS), .READ_PORTS(READ_PORTS), .ITEMS(ITEMS),
        .SLOTS(COLLECTOR_SLOTS), .META_BITS(META_BITS), .BANKS(BANKS), .TOPOLOGY(TOPOLOGY),
        .GROUPS(GROUPS), .MEASURE_ENABLE(MEASURE_ENABLE)) collector (
        .clk, .rst_n, .cmd_valid, .cmd_ready, .cmd_mask, .cmd_addr, .cmd_tag,
        .done_valid, .done_ready, .done_mask, .done_data, .done_tag,
        .rd_valid, .rd_ready, .rd_addr, .rd_tag, .rsp_valid, .rsp_ready, .rsp_data, .rsp_tag,
        .incomplete_slot_cycles, .completed_groups);
    for (genvar p = 0; p < WRITE_PORTS; p++) begin : g_writeback
        CommonRfWritebackBuffer #(.ADDR_BITS(ADDR_BITS), .TAG_BITS(META_BITS), .DEPTH(WB_DEPTH),
            .MEASURE_ENABLE(MEASURE_ENABLE)) queue (
            .clk, .rst_n, .in_valid(wb_valid[p]), .in_ready(wb_ready[p]), .in_addr(wb_addr[p]),
            .in_data(wb_data[p]), .in_be(wb_be[p]), .in_tag(wb_tag[p]),
            .wr_valid(wr_valid[p]), .wr_ready(wr_ready[p]), .wr_addr(wr_addr[p]), .wr_data(wr_data[p]), .wr_be(wr_be[p]),
            .ack_valid(wb_ack_valid[p]), .ack_ready(wb_ack_ready[p]), .ack_tag(wb_ack_tag[p]), .free_entries(wb_free_entries[p]));
    end
    CommonRfFabric #(.TOTAL_WORDS(TOTAL_WORDS), .BANKS(BANKS), .BANK_READ_PORTS(BANK_READ_PORTS),
        .BANK_WRITE_PORTS(BANK_WRITE_PORTS),
        .READ_PORTS(READ_PORTS), .WRITE_PORTS(WRITE_PORTS), .TAG_BITS(RF_TAG_BITS),
        .TOPOLOGY(TOPOLOGY), .GROUPS(GROUPS), .RESET_STORAGE(RESET_STORAGE), .MEASURE_ENABLE(MEASURE_ENABLE)) fabric (
        .clk, .rst_n, .rd_valid, .rd_ready, .rd_addr, .rd_tag,
        .rsp_valid, .rsp_ready, .rsp_data, .rsp_tag,
        .wr_valid, .wr_ready, .wr_addr, .wr_data, .wr_be,
        .read_accepts, .write_accepts, .read_wait_cycles, .write_wait_cycles, .response_wait_cycles);
endmodule
