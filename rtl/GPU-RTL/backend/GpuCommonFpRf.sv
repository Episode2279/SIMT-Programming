// GPU adapter around ONE common bank pool. Each partition owns an independent
// operand collector, not a private RF. Sources are ordered source*LANES+lane.
// Physical layout: a=(warp*REG_COUNT+reg)*TOTAL_LANES+partition*LANES+lane.
// At BANKS=TOTAL_LANES a bank serves one physical lane across resident warps.
// Architectural hazards and instruction snapshots are owned by GpuCore.
//
// FLEN 64 (register pairs). Every f register is one 32-bit word; there is no other FP storage. A double
// lives in the even/odd pair {f[r+1], f[r]} of an even specifier r (f[r] bits 31:0, f[r+1] bits 63:32;
// the core makes an odd specifier of a double operand illegal). The fabric, collectors, write buffers,
// ports and FP32 commands are those of FLEN 32 (same addresses, items and port numbers), so FP32 work
// runs as on FLEN 32 hardware cycle for cycle. For doubles:
//  - reads: a command's cmd_pair sources also read their odd word r|1. With BEATS 2 and 4 the odd word
//    of item (source, beat j, lane) is the item of the partner beat j^1, which a D command (it carries
//    one beat) leaves free; with BEATS 1 the collector has 3*LANES more items (ITEMS+source*LANES+lane),
//    which share the ingresses of items 0 .. 3*LANES-1. done_high returns the odd word beside each
//    item's even word (done_values). No read ingress is added.
//  - writes: wb_pair / lw_pair write data[63:32] to register rd|1 through a one-entry high-word FIFO
//    per lane and channel, which shares the write ingress of that lane's FIFO and goes when the FIFO
//    has no write to offer; its acknowledgement returns on the channel's ack port with rd|1. No write
//    ingress is added.
//  - store-source reads (sr_*): sr_double (FSD) also reads sr_reg|1, a second item on each lane's
//    store-read ingress.
// Ordering (GpuCore): a command's sources, both words of a pair included, have no write pending at
// admission and no write of them is enqueued before its reads completed (per-register scoreboards,
// in-order streams). Simulation-only checks below (g_pair_checks) assert this for every word.
module GpuCommonFpRf #(
    parameter int PARTITIONS = 2,
    parameter int FLEN = 32,
    parameter int LANES = 4,
    parameter int SLICE_COUNT = 1,
    parameter int REG_ADDR = 5,
    parameter int META_BITS = 16,
    parameter int BANKS = 8,
    parameter int BANK_READ_PORTS = 3,
    parameter int BANK_WRITE_PORTS = 1,
    parameter int READ_TOPOLOGY = 0,
    parameter int WRITE_TOPOLOGY = 0,
    parameter int NETWORK_GROUPS = 1,
    parameter int COLLECTOR_SLOTS = 4,
    parameter int WB_DEPTH = 2,
    parameter bit RESET_STORAGE = 1'b0,
    parameter bit MEASURE_ENABLE = 1'b0,
    // Second per-lane write channel for FP load data (GpuCore uses it always): its own writeback
    // buffers and fabric write ports after the result channel's, port TOTAL_LANES+partition*LANES+lane.
    // 0: one channel.
    parameter bit SPLIT_WRITES = 1'b0,
    // Temporal warps (GpuCore WARP_SLICES, 2 or 4): a read command names warp w (a multiple of BEATS)
    // and LANES*BEATS lanes; lane l reads warp w + l/LANES, lane l%LANES. 1: unchanged.
    parameter int BEATS = 1,
    // Bank numbering and fabric port order (tools/lib/interconnect_config.py MAPPINGS). 0 (M0): bank = a % BANKS of
    // the layout above, fabric ports in the order below. 1 (M1, lane-major): the same words, banks and conflicts with
    // the bank indices renumbered so that physical lane L owns the contiguous banks L*K .. L*K+K-1 (K = BANKS /
    // TOTAL_LANES, BANKS a multiple of TOTAL_LANES), and the fabric ports renumbered so that lane L's ports are
    // contiguous too: reads L*(ITEMS/LANES+1) + m (m < ITEMS/LANES: item m*LANES+lane of its partition's collector,
    // m = ITEMS/LANES: its store-read ingress), writes L*CHANNELS + channel. A grouped network with one group per
    // lane (or per partition) is then legal. Only the fabric boundary changes: every address in this module stays M0.
    parameter int BANK_MAPPING = 0,
    localparam int CHANNELS = SPLIT_WRITES ? 2 : 1,
    localparam int WARP_BITS = (SLICE_COUNT > 1) ? $clog2(SLICE_COUNT) : 1,
    localparam int REG_COUNT = 1 << REG_ADDR,
    localparam int TOTAL_LANES = PARTITIONS * LANES,
    // One 32-bit word per register and lane.
    localparam int TOTAL_WORDS = TOTAL_LANES * SLICE_COUNT * REG_COUNT,
    localparam int ADDR_BITS = (TOTAL_WORDS > 1) ? $clog2(TOTAL_WORDS) : 1,
    localparam int ITEMS = 3 * LANES * BEATS,
    // FLEN 64 with BEATS 1: the odd words of pair sources are collector items of their own.
    localparam int PAIR_ITEMS = (FLEN == 64 && BEATS == 1) ? 3 * LANES : 0,
    localparam int CITEMS = ITEMS + PAIR_ITEMS,
    localparam int SIDE_PORTS = PARTITIONS * LANES,
    // Store-source read items per partition (FLEN 64: the odd word of an FSD pair as well).
    localparam int SIDE_ITEMS = (FLEN == 64) ? 2 * LANES : LANES,
    localparam int READ_PORTS = PARTITIONS * ITEMS + SIDE_PORTS,
    localparam int SLOT_BITS = (COLLECTOR_SLOTS > 1) ? $clog2(COLLECTOR_SLOTS) : 1,
    localparam int ITEM_BITS = (CITEMS > 1) ? $clog2(CITEMS) : 1,
    localparam int READ_TAG_BITS = SLOT_BITS + ITEM_BITS,
    localparam int WRITE_TAG_BITS = WARP_BITS + REG_ADDR,
    // A FIFO plus its committed-but-not-yet-observed acknowledgement slot.
    localparam int PENDING_BITS = $clog2(WB_DEPTH + 2),
    // FLEN 64: one entry per high-word FIFO (a D result or FLD writes one pair per lane at a time).
    localparam int HI_DEPTH = 1,
    localparam int HI_PENDING_BITS = $clog2(HI_DEPTH + 2)
) (
    input logic clk, rst_n,
    input logic [PARTITIONS-1:0] cmd_valid,
    output logic [PARTITIONS-1:0] cmd_ready,
    input logic [PARTITIONS-1:0][WARP_BITS-1:0] cmd_warp,
    input logic [PARTITIONS-1:0][LANES*BEATS-1:0] cmd_mask,
    input logic [PARTITIONS-1:0][2:0] cmd_read_sources,
    // FLEN 64: the sources read as pairs (double operands of a D command, one beat); 0 for FP32 work.
    input logic [PARTITIONS-1:0][2:0] cmd_pair,
    input logic [PARTITIONS-1:0][REG_ADDR-1:0] cmd_rs1, cmd_rs2, cmd_rs3,
    input logic [PARTITIONS-1:0][META_BITS-1:0] cmd_meta,
    output logic [PARTITIONS-1:0] done_valid,
    input logic [PARTITIONS-1:0] done_ready,
    output logic [PARTITIONS-1:0][META_BITS-1:0] done_meta,
    // The words of the named registers and, FLEN 64, the odd words of pair sources (0 at FLEN 32).
    output logic [PARTITIONS-1:0][ITEMS-1:0][31:0] done_values,
    output logic [PARTITIONS-1:0][ITEMS-1:0][31:0] done_high,
    input logic [PARTITIONS-1:0] wb_valid,
    output logic [PARTITIONS-1:0] wb_ready,
    input logic [PARTITIONS-1:0][LANES-1:0] wb_mask,
    input logic [PARTITIONS-1:0][WARP_BITS-1:0] wb_warp,
    input logic [PARTITIONS-1:0][REG_ADDR-1:0] wb_rd,
    // FLEN 64: a pair write (D result): wb_data[63:32] goes to register wb_rd|1.
    input logic [PARTITIONS-1:0] wb_pair,
    input logic [PARTITIONS-1:0][LANES-1:0][FLEN-1:0] wb_data,
    output logic [PARTITIONS-1:0][LANES-1:0] ack_valid,
    output logic [PARTITIONS-1:0][LANES-1:0][WARP_BITS-1:0] ack_warp,
    output logic [PARTITIONS-1:0][LANES-1:0][REG_ADDR-1:0] ack_rd,
    output logic [PARTITIONS-1:0] wb_idle,
    // SPLIT_WRITES: the FP load channel and its acknowledgements (lw_pair: FLD).
    input logic [PARTITIONS-1:0] lw_valid,
    output logic [PARTITIONS-1:0] lw_ready,
    input logic [PARTITIONS-1:0][LANES-1:0] lw_mask,
    input logic [PARTITIONS-1:0][WARP_BITS-1:0] lw_warp,
    input logic [PARTITIONS-1:0][REG_ADDR-1:0] lw_rd,
    input logic [PARTITIONS-1:0] lw_pair,
    input logic [PARTITIONS-1:0][LANES-1:0][FLEN-1:0] lw_data,
    output logic [PARTITIONS-1:0][LANES-1:0] ack2_valid,
    output logic [PARTITIONS-1:0][LANES-1:0][WARP_BITS-1:0] ack2_warp,
    output logic [PARTITIONS-1:0][LANES-1:0][REG_ADDR-1:0] ack2_rd,
    // Store-source reads of the memory admission unit (FSW; sr_double: FSD, the pair {sr_reg|1, sr_reg}).
    input logic [PARTITIONS-1:0] sr_valid, sr_double,
    output logic [PARTITIONS-1:0] sr_ready, sr_done_valid,
    input logic [PARTITIONS-1:0] sr_done_ready,
    input logic [PARTITIONS-1:0][WARP_BITS-1:0] sr_warp,
    input logic [PARTITIONS-1:0][REG_ADDR-1:0] sr_reg,
    input logic [PARTITIONS-1:0][LANES-1:0] sr_mask,
    output logic [PARTITIONS-1:0][LANES-1:0][FLEN-1:0] sr_data
);
    logic [READ_PORTS-1:0] rd_valid, rd_ready, rsp_valid, rsp_ready;
    logic [READ_PORTS-1:0][ADDR_BITS-1:0] rd_addr;
    logic [READ_PORTS-1:0][READ_TAG_BITS-1:0] rd_tag, rsp_tag;
    logic [READ_PORTS-1:0][31:0] rsp_data;
    logic [CHANNELS*TOTAL_LANES-1:0] wr_valid, wr_ready;
    logic [CHANNELS*TOTAL_LANES-1:0][ADDR_BITS-1:0] wr_addr;
    logic [CHANNELS*TOTAL_LANES-1:0][31:0] wr_data;
    logic [CHANNELS*TOTAL_LANES-1:0][3:0] wr_be;
    // Same seven aggregate fields as Carillon's common-RF observer. Port/slot
    // wait counts are events and may overlap or exceed elapsed wall cycles.
    logic [6:0][63:0] measure /* verilator public_flat_rd */;
    logic [4:0][63:0] fabric_measure;
    logic [PARTITIONS-1:0][63:0] incomplete_slots, complete_groups;
    // FLEN 64 high-word FIFOs of the result (hi_*) and load (hi2_*) channels (always ready and idle at FLEN 32).
    logic [PARTITIONS-1:0][LANES-1:0] hi_ready, hi_idle, hi2_ready, hi2_idle;
    // Command and store-read items of every partition (simulation checks).
    logic [PARTITIONS-1:0][CITEMS-1:0] all_item_mask;
    logic [PARTITIONS-1:0][CITEMS-1:0][ADDR_BITS-1:0] all_item_addr;
    logic [PARTITIONS-1:0][SIDE_ITEMS-1:0] all_side_mask;
    logic [PARTITIONS-1:0][SIDE_ITEMS-1:0][ADDR_BITS-1:0] all_side_addr;

`ifndef SYNTHESIS
    // Loss-trace state per partition (simulation only), see g_partition.
    logic [PARTITIONS-1:0][7:0] trc_slots, trc_complete, trc_bank_wait;
    logic [PARTITIONS-1:0][15:0] trc_items;
    function automatic logic [7:0] trc_count_complete(input logic [COLLECTOR_SLOTS-1:0] active,
        input logic [COLLECTOR_SLOTS-1:0][CITEMS-1:0] have, need);
        trc_count_complete = '0;
        for (int s = 0; s < COLLECTOR_SLOTS; s++)
            if (active[s] && ((have[s] & need[s]) == need[s])) trc_count_complete = trc_count_complete + 8'd1;
    endfunction
    function automatic logic [15:0] trc_count_items(input logic [COLLECTOR_SLOTS-1:0] active,
        input logic [COLLECTOR_SLOTS-1:0][CITEMS-1:0] have, need);
        trc_count_items = '0;
        for (int s = 0; s < COLLECTOR_SLOTS; s++)
            if (active[s]) trc_count_items = trc_count_items + 16'($countones(need[s] & ~have[s]));
    endfunction
`endif

    function automatic logic [ADDR_BITS-1:0] physical_address(
        input int partition, lane,
        input logic [WARP_BITS-1:0] warp,
        input logic [REG_ADDR-1:0] register_index
    );
        return ADDR_BITS'((int'(warp)*REG_COUNT + int'(register_index))*TOTAL_LANES + partition*LANES + lane);
    endfunction
    // The odd register of the pair named by r.
    function automatic logic [REG_ADDR-1:0] odd_register(input logic [REG_ADDR-1:0] r);
        return r | REG_ADDR'(1);
    endfunction

    for (genvar p = 0; p < PARTITIONS; p++) begin : g_partition
        logic [CITEMS-1:0] item_mask;
        logic [CITEMS-1:0][ADDR_BITS-1:0] item_addr;
        logic [CITEMS-1:0][31:0] collected;
        logic [2:0][REG_ADDR-1:0] source_register;
        logic [LANES-1:0] lane_ready, lane_idle, lane2_ready, lane2_idle;
        assign source_register = {cmd_rs3[p], cmd_rs2[p], cmd_rs1[p]};
        assign all_item_mask[p] = item_mask;
        assign all_item_addr[p] = item_addr;
        for (genvar s = 0; s < 3; s++) begin : g_source
            for (genvar l = 0; l < LANES*BEATS; l++) begin : g_lane
                localparam int I = s*LANES*BEATS + l;
                localparam int J = l / LANES;
                logic own;
                assign own = cmd_read_sources[p][s] && cmd_mask[p][l];
                if (FLEN == 64 && BEATS > 1) begin : g_pair_beat
                    // Partner item of the other beat of the pair of beats (J^1, same lane).
                    localparam int PARTNER = s*LANES*BEATS + (J ^ 1)*LANES + l%LANES;
                    logic odd;
                    assign odd = cmd_pair[p][s] && !cmd_mask[p][l];
                    assign item_mask[I] = own || (cmd_pair[p][s] && cmd_mask[p][(J ^ 1)*LANES + l%LANES]);
                    assign item_addr[I] = odd ?
                        physical_address(p,l%LANES,WARP_BITS'(int'(cmd_warp[p])+(J ^ 1)),odd_register(source_register[s])) :
                        physical_address(p,l%LANES,WARP_BITS'(int'(cmd_warp[p])+l/LANES),source_register[s]);
                    assign done_high[p][I] = collected[PARTNER];
                end else begin : g_plain
                    assign item_mask[I] = own;
                    assign item_addr[I] =
                        physical_address(p,l%LANES,WARP_BITS'(int'(cmd_warp[p])+l/LANES),source_register[s]);
                    if (FLEN == 64) begin : g_pair_item
                        assign done_high[p][I] = collected[ITEMS + s*LANES + l];
                    end else begin : g_no_pair
                        assign done_high[p][I] = '0;
                    end
                end
            end
        end
        // BEATS 1, FLEN 64: the odd words, item ITEMS+source*LANES+lane (ingress source*LANES+lane).
        if (PAIR_ITEMS > 0) begin : g_pair_items
            for (genvar s = 0; s < 3; s++) begin : g_source
                for (genvar l = 0; l < LANES; l++) begin : g_lane
                    assign item_mask[ITEMS + s*LANES + l] = cmd_pair[p][s] && cmd_mask[p][l];
                    assign item_addr[ITEMS + s*LANES + l] =
                        physical_address(p,l,cmd_warp[p],odd_register(source_register[s]));
                end
            end
        end
        assign done_values[p] = collected[ITEMS-1:0];
        CommonRfOperandCollector #(
            .TOTAL_WORDS(TOTAL_WORDS), .READ_PORTS(ITEMS), .ITEMS(CITEMS),
            .SLOTS(COLLECTOR_SLOTS), .META_BITS(META_BITS), .BANKS(BANKS),
            .TOPOLOGY(0), .GROUPS(1), .MEASURE_ENABLE(MEASURE_ENABLE)
        ) collector (
            .clk, .rst_n, .cmd_valid(cmd_valid[p]), .cmd_ready(cmd_ready[p]),
            .cmd_mask(item_mask), .cmd_addr(item_addr), .cmd_tag(cmd_meta[p]),
            .done_valid(done_valid[p]), .done_ready(done_ready[p]), .done_mask(),
            .done_data(collected), .done_tag(done_meta[p]),
            .rd_valid(rd_valid[p*ITEMS+:ITEMS]), .rd_ready(rd_ready[p*ITEMS+:ITEMS]),
            .rd_addr(rd_addr[p*ITEMS+:ITEMS]), .rd_tag(rd_tag[p*ITEMS+:ITEMS]),
            .rsp_valid(rsp_valid[p*ITEMS+:ITEMS]), .rsp_ready(rsp_ready[p*ITEMS+:ITEMS]),
            .rsp_data(rsp_data[p*ITEMS+:ITEMS]), .rsp_tag(rsp_tag[p*ITEMS+:ITEMS]),
            .incomplete_slot_cycles(incomplete_slots[p]), .completed_groups(complete_groups[p])
        );
        // A capacity-only ready avoids a combinational valid/ready loop through
        // the partitioned LSU. Reserve all lane FIFOs before accepting a group;
        // masked lanes consume no entries. No partial group can be enqueued.
        // FLEN 64: the high-word FIFOs too (always ready for FP32 work).
        assign wb_ready[p] = &lane_ready && &hi_ready[p];
        assign wb_idle[p] = rst_n && (&lane_idle) && (&lane2_idle) && (&hi_idle[p]) && (&hi2_idle[p]);
        assign lw_ready[p] = SPLIT_WRITES && (&lane2_ready) && (&hi2_ready[p]);
        // SPLIT_WRITES: FP load data through a second buffer per lane (same addressing and
        // acknowledgement as the result channel).
        for (genvar l = 0; l < LANES; l++) begin : g_load_writeback
          // After the result channel's TOTAL_LANES ports.
          localparam int PORT = TOTAL_LANES + p*LANES + l;
          if (SPLIT_WRITES) begin : g_split
            logic enqueue, lo_valid, lo_ready, lo_ack;
            logic [ADDR_BITS-1:0] lo_addr;
            logic [31:0] lo_data;
            logic [3:0] lo_be;
            logic [WRITE_TAG_BITS-1:0] ack_tag;
            logic [PENDING_BITS-1:0] pending_q;
            assign enqueue = lw_valid[p] && lw_ready[p] && lw_mask[p][l];
            assign lane2_idle[l] = pending_q == 0;
            CommonRfWritebackBuffer #(
                .ADDR_BITS(ADDR_BITS), .TAG_BITS(WRITE_TAG_BITS), .DEPTH(WB_DEPTH),
                .MEASURE_ENABLE(MEASURE_ENABLE)
            ) writeback (
                .clk, .rst_n, .in_valid(enqueue), .in_ready(lane2_ready[l]),
                .in_addr(physical_address(p,l,lw_warp[p],lw_rd[p])),
                .in_data(lw_data[p][l][31:0]), .in_be(4'b1111), .in_tag({lw_warp[p],lw_rd[p]}),
                .wr_valid(lo_valid), .wr_ready(lo_ready),
                .wr_addr(lo_addr), .wr_data(lo_data), .wr_be(lo_be),
                .ack_valid(lo_ack), .ack_ready(1'b1), .ack_tag, .free_entries()
            );
            if (FLEN == 64) begin : g_pair
                // FLD: the odd word through a one-entry FIFO on the same ingress, after the FIFO above.
                logic hi_enqueue, hi_valid, hi_ack, hi_sel;
                logic [ADDR_BITS-1:0] hi_addr;
                logic [31:0] hi_data;
                logic [3:0] hi_be;
                logic [WRITE_TAG_BITS-1:0] hi_tag;
                logic [HI_PENDING_BITS-1:0] hi_pending_q;
                assign hi_enqueue = enqueue && lw_pair[p];
                assign hi2_idle[p][l] = hi_pending_q == 0;
                CommonRfWritebackBuffer #(
                    .ADDR_BITS(ADDR_BITS), .TAG_BITS(WRITE_TAG_BITS), .DEPTH(HI_DEPTH), .MEASURE_ENABLE(1'b0)
                ) hi_writeback (
                    .clk, .rst_n, .in_valid(hi_enqueue), .in_ready(hi2_ready[p][l]),
                    .in_addr(physical_address(p,l,lw_warp[p],odd_register(lw_rd[p]))),
                    .in_data(lw_data[p][l][63:32]), .in_be(4'b1111), .in_tag({lw_warp[p],odd_register(lw_rd[p])}),
                    .wr_valid(hi_valid), .wr_ready(wr_ready[PORT] && !lo_valid),
                    .wr_addr(hi_addr), .wr_data(hi_data), .wr_be(hi_be),
                    .ack_valid(hi_ack), .ack_ready(1'b1), .ack_tag(hi_tag), .free_entries()
                );
                assign hi_sel = hi_valid && !lo_valid;
                assign wr_valid[PORT] = lo_valid || hi_valid;
                assign wr_addr[PORT] = hi_sel ? hi_addr : lo_addr;
                assign wr_data[PORT] = hi_sel ? hi_data : lo_data;
                assign wr_be[PORT] = hi_sel ? hi_be : lo_be;
                // The two FIFOs share one ingress: at most one commits, so one acknowledges, per cycle.
                assign ack2_valid[p][l] = lo_ack || hi_ack;
                assign ack2_warp[p][l] = hi_ack ? hi_tag[REG_ADDR+:WARP_BITS] : ack_tag[REG_ADDR+:WARP_BITS];
                assign ack2_rd[p][l] = hi_ack ? hi_tag[REG_ADDR-1:0] : ack_tag[REG_ADDR-1:0];
                always_ff @(posedge clk) begin
                    if (!rst_n) hi_pending_q <= '0;
                    else case ({hi_enqueue,hi_ack})
                        2'b10: hi_pending_q <= hi_pending_q + HI_PENDING_BITS'(1);
                        2'b01: hi_pending_q <= hi_pending_q - HI_PENDING_BITS'(1);
                        default: ;
                    endcase
                end
                // synthesis translate_off
                always @(posedge clk) if (rst_n) begin
                    assert (!(lo_ack && hi_ack)) else $fatal(1,"GPU pair RF: two load-channel acknowledgements of one lane");
                    if (hi_ack) assert (hi_pending_q != 0)
                        else $fatal(1,"GPU pair RF unexpected high-word load acknowledgement");
                end
                // synthesis translate_on
            end else begin : g_single_word
                assign wr_valid[PORT] = lo_valid;
                assign wr_addr[PORT] = lo_addr;
                assign wr_data[PORT] = lo_data;
                assign wr_be[PORT] = lo_be;
                assign ack2_valid[p][l] = lo_ack;
                assign ack2_warp[p][l] = ack_tag[REG_ADDR+:WARP_BITS];
                assign ack2_rd[p][l] = ack_tag[REG_ADDR-1:0];
                assign hi2_ready[p][l] = 1'b1;
                assign hi2_idle[p][l] = 1'b1;
            end
            assign lo_ready = wr_ready[PORT];
            always_ff @(posedge clk) begin
                if (!rst_n) pending_q <= '0;
                else case ({enqueue,lo_ack})
                    2'b10: pending_q <= pending_q + PENDING_BITS'(1);
                    2'b01: pending_q <= pending_q - PENDING_BITS'(1);
                    default: ;
                endcase
            end
            // synthesis translate_off
            always @(posedge clk) if (rst_n) begin
                assert (int'(pending_q) <= WB_DEPTH+1)
                    else $fatal(1,"GPU common RF load write accounting overflow");
                if (lo_ack) assert (pending_q != 0)
                    else $fatal(1,"GPU common RF unexpected load write acknowledgement");
            end
            // synthesis translate_on
          end else begin : g_single_channel
            assign lane2_ready[l] = 1'b0;
            assign lane2_idle[l] = 1'b1;
            assign ack2_valid[p][l] = 1'b0;
            assign ack2_warp[p][l] = '0;
            assign ack2_rd[p][l] = '0;
            assign hi2_ready[p][l] = 1'b1;
            assign hi2_idle[p][l] = 1'b1;
          end
        end
        // Result channel: one word of every lane, port partition*LANES+lane (FLEN 64: and its pair FIFO).
        for (genvar l = 0; l < LANES; l++) begin : g_writeback
          if (1) begin : g_single
            localparam int PORT = p*LANES+l;
            logic enqueue, lo_valid, lo_ready, lo_ack;
            logic [ADDR_BITS-1:0] lo_addr;
            logic [31:0] lo_data;
            logic [3:0] lo_be;
            logic [WRITE_TAG_BITS-1:0] ack_tag;
            logic [PENDING_BITS-1:0] pending_q;
            assign enqueue = wb_valid[p] && wb_ready[p] && wb_mask[p][l];
            assign lane_idle[l] = pending_q == 0;
            CommonRfWritebackBuffer #(
                .ADDR_BITS(ADDR_BITS), .TAG_BITS(WRITE_TAG_BITS), .DEPTH(WB_DEPTH),
                .MEASURE_ENABLE(MEASURE_ENABLE)
            ) writeback (
                .clk, .rst_n, .in_valid(enqueue), .in_ready(lane_ready[l]),
                .in_addr(physical_address(p,l,wb_warp[p],wb_rd[p])),
                .in_data(wb_data[p][l][31:0]), .in_be(4'b1111), .in_tag({wb_warp[p],wb_rd[p]}),
                .wr_valid(lo_valid), .wr_ready(lo_ready),
                .wr_addr(lo_addr), .wr_data(lo_data), .wr_be(lo_be),
                .ack_valid(lo_ack), .ack_ready(1'b1), .ack_tag, .free_entries()
            );
            if (FLEN == 64) begin : g_pair
                // D result: the odd word through a one-entry FIFO on the same ingress, after the FIFO above.
                logic hi_enqueue, hi_valid, hi_ack, hi_sel;
                logic [ADDR_BITS-1:0] hi_addr;
                logic [31:0] hi_data;
                logic [3:0] hi_be;
                logic [WRITE_TAG_BITS-1:0] hi_tag;
                logic [HI_PENDING_BITS-1:0] hi_pending_q;
                assign hi_enqueue = enqueue && wb_pair[p];
                assign hi_idle[p][l] = hi_pending_q == 0;
                CommonRfWritebackBuffer #(
                    .ADDR_BITS(ADDR_BITS), .TAG_BITS(WRITE_TAG_BITS), .DEPTH(HI_DEPTH), .MEASURE_ENABLE(1'b0)
                ) hi_writeback (
                    .clk, .rst_n, .in_valid(hi_enqueue), .in_ready(hi_ready[p][l]),
                    .in_addr(physical_address(p,l,wb_warp[p],odd_register(wb_rd[p]))),
                    .in_data(wb_data[p][l][63:32]), .in_be(4'b1111), .in_tag({wb_warp[p],odd_register(wb_rd[p])}),
                    .wr_valid(hi_valid), .wr_ready(wr_ready[PORT] && !lo_valid),
                    .wr_addr(hi_addr), .wr_data(hi_data), .wr_be(hi_be),
                    .ack_valid(hi_ack), .ack_ready(1'b1), .ack_tag(hi_tag), .free_entries()
                );
                assign hi_sel = hi_valid && !lo_valid;
                assign wr_valid[PORT] = lo_valid || hi_valid;
                assign wr_addr[PORT] = hi_sel ? hi_addr : lo_addr;
                assign wr_data[PORT] = hi_sel ? hi_data : lo_data;
                assign wr_be[PORT] = hi_sel ? hi_be : lo_be;
                assign ack_valid[p][l] = lo_ack || hi_ack;
                assign ack_warp[p][l] = hi_ack ? hi_tag[REG_ADDR+:WARP_BITS] : ack_tag[REG_ADDR+:WARP_BITS];
                assign ack_rd[p][l] = hi_ack ? hi_tag[REG_ADDR-1:0] : ack_tag[REG_ADDR-1:0];
                always_ff @(posedge clk) begin
                    if (!rst_n) hi_pending_q <= '0;
                    else case ({hi_enqueue,hi_ack})
                        2'b10: hi_pending_q <= hi_pending_q + HI_PENDING_BITS'(1);
                        2'b01: hi_pending_q <= hi_pending_q - HI_PENDING_BITS'(1);
                        default: ;
                    endcase
                end
                // synthesis translate_off
                always @(posedge clk) if (rst_n) begin
                    assert (!(lo_ack && hi_ack)) else $fatal(1,"GPU pair RF: two result acknowledgements of one lane");
                    if (hi_ack) assert (hi_pending_q != 0)
                        else $fatal(1,"GPU pair RF unexpected high-word acknowledgement");
                end
                // synthesis translate_on
            end else begin : g_single_word
                assign wr_valid[PORT] = lo_valid;
                assign wr_addr[PORT] = lo_addr;
                assign wr_data[PORT] = lo_data;
                assign wr_be[PORT] = lo_be;
                assign ack_valid[p][l] = lo_ack;
                assign ack_warp[p][l] = ack_tag[REG_ADDR+:WARP_BITS];
                assign ack_rd[p][l] = ack_tag[REG_ADDR-1:0];
                assign hi_ready[p][l] = 1'b1;
                assign hi_idle[p][l] = 1'b1;
            end
            assign lo_ready = wr_ready[PORT];
            always_ff @(posedge clk) begin
                if (!rst_n) pending_q <= '0;
                else case ({enqueue,lo_ack})
                    2'b10: pending_q <= pending_q + PENDING_BITS'(1);
                    2'b01: pending_q <= pending_q - PENDING_BITS'(1);
                    default: ;
                endcase
            end
            // synthesis translate_off
            always @(posedge clk) if (rst_n) begin
                assert (int'(pending_q) <= WB_DEPTH+1)
                    else $fatal(1,"GPU common RF write accounting overflow");
                if (lo_ack) assert (pending_q != 0)
                    else $fatal(1,"GPU common RF unexpected write acknowledgement");
            end
            // synthesis translate_on
          end
        end
`ifndef SYNTHESIS
        // Loss-trace state (11-09, simulation only; printed by Gpu_partitionedCore's +LOSS_TRACE):
        // collector slots in use, slots whose operands are all present, operand items still to read,
        // and item requests a bank port did not accept this cycle (bank conflicts).
        assign trc_slots[p] = 8'($countones(collector.active_q));
        assign trc_complete[p] = trc_count_complete(collector.active_q, collector.have_q, collector.need_q);
        assign trc_items[p] = trc_count_items(collector.active_q, collector.have_q, collector.need_q);
        assign trc_bank_wait[p] = 8'($countones(rd_valid[p*ITEMS+:ITEMS] & ~rd_ready[p*ITEMS+:ITEMS]));
`endif
        // synthesis translate_off
        always @(posedge clk) if (rst_n) begin
            if (cmd_valid[p] && cmd_ready[p]) assert (int'(cmd_warp[p]) < SLICE_COUNT)
                else $fatal(1,"GPU common RF read warp out of range");
            if (wb_valid[p] && wb_ready[p]) assert (int'(wb_warp[p]) < SLICE_COUNT)
                else $fatal(1,"GPU common RF write warp out of range");
            // A pair command carries the lanes of one beat (the partner beat's items hold its odd words).
            if (FLEN == 64 && BEATS > 1 && cmd_valid[p] && cmd_ready[p] && cmd_pair[p] != '0)
                for (int j = 0; j < BEATS; j += 2)
                    assert (cmd_mask[p][j*LANES+:LANES] == '0 || cmd_mask[p][(j+1)*LANES+:LANES] == '0)
                        else $fatal(1,"GPU pair RF: a pair command with lanes in two beats of a beat pair (mask %b pair %b)",
                            cmd_mask[p], cmd_pair[p]);
            if (FLEN == 32) assert (!(cmd_valid[p] && cmd_pair[p] != '0) && !(wb_valid[p] && wb_pair[p]) &&
                                    !(lw_valid[p] && lw_pair[p]) && !(sr_valid[p] && sr_double[p]))
                else $fatal(1,"GPU common RF: a register pair at FLEN 32");
        end
        // synthesis translate_on
    end
    // Store-source reads: SIDE_ITEMS items on LANES ingresses per partition (item LANES+l, the odd word
    // of FSD, follows item l on ingress l).
        if(1)begin:g_side_read
            for(genvar p=0;p<PARTITIONS;p++)begin:g_part
                localparam int ST=1+((SIDE_ITEMS>1)?$clog2(SIDE_ITEMS):1);
                localparam int OFF=PARTITIONS*ITEMS+p*LANES;
                logic [LANES-1:0][ST-1:0] tags,returned;
                logic [SIDE_ITEMS-1:0] side_mask;
                logic [SIDE_ITEMS-1:0][ADDR_BITS-1:0] side_addr;
                logic [SIDE_ITEMS-1:0][31:0] side_data;
                for(genvar l=0;l<LANES;l++)begin:g_tag
                    assign rd_tag[OFF+l]=READ_TAG_BITS'(tags[l]);
                    assign returned[l]=ST'(rsp_tag[OFF+l]);
                    assign side_mask[l]=sr_mask[p][l];
                    assign side_addr[l]=physical_address(p,l,sr_warp[p],sr_reg[p]);
                    if(FLEN==64)begin:g_pair
                        assign side_mask[LANES+l]=sr_mask[p][l]&&sr_double[p];
                        assign side_addr[LANES+l]=physical_address(p,l,sr_warp[p],odd_register(sr_reg[p]));
                        assign sr_data[p][l]={side_data[LANES+l],side_data[l]};
                    end else begin:g_word
                        assign sr_data[p][l]=side_data[l];
                    end
                end
                assign all_side_mask[p]=side_mask;
                assign all_side_addr[p]=side_addr;
                CommonRfOperandCollector #(.TOTAL_WORDS(TOTAL_WORDS),.READ_PORTS(LANES),.ITEMS(SIDE_ITEMS),
                    .SLOTS(1),.META_BITS(1),.BANKS(BANKS),.TOPOLOGY(0),.GROUPS(1),.MEASURE_ENABLE(0)) collector(
                    .clk,.rst_n,.cmd_valid(sr_valid[p]&&sr_ready[p]),.cmd_ready(sr_ready[p]),
                    .cmd_mask(side_mask),.cmd_addr(side_addr),.cmd_tag(1'b0),
                    .done_valid(sr_done_valid[p]),.done_ready(sr_done_ready[p]&&sr_done_valid[p]),
                    .done_mask(),.done_data(side_data),.done_tag(),
                    .rd_valid(rd_valid[OFF+:LANES]),.rd_ready(rd_ready[OFF+:LANES]),
                    .rd_addr(rd_addr[OFF+:LANES]),.rd_tag(tags),
                    .rsp_valid(rsp_valid[OFF+:LANES]),.rsp_ready(rsp_ready[OFF+:LANES]),
                    .rsp_data(rsp_data[OFF+:LANES]),.rsp_tag(returned),
                    .incomplete_slot_cycles(),.completed_groups());
            end
        end
    // Fabric boundary (BANK_MAPPING): port order and bank numbering of the fabric side (f_*).
    localparam int PORTS_PER_LANE = ITEMS / LANES + 1;
    localparam int LANE_BANKS = (BANKS >= TOTAL_LANES) ? BANKS / TOTAL_LANES : 1;
    // The fabric port of read port r (this module's order: partition-major items, then the store-read ingresses).
    function automatic int fabric_read_port(input int r);
        if (BANK_MAPPING == 0) return r;
        if (r < PARTITIONS*ITEMS)
            return ((r / ITEMS)*LANES + (r % ITEMS) % LANES)*PORTS_PER_LANE + (r % ITEMS) / LANES;
        return (r - PARTITIONS*ITEMS)*PORTS_PER_LANE + ITEMS / LANES;
    endfunction
    function automatic int fabric_write_port(input int w);
        if (BANK_MAPPING == 0) return w;
        return (w % TOTAL_LANES)*CHANNELS + w / TOTAL_LANES;
    endfunction
    // M1 bank of an M0 address: M0 bank = j*TOTAL_LANES + lane (j < LANE_BANKS) becomes lane*LANE_BANKS + j; the row
    // a / BANKS is unchanged.
    function automatic logic [ADDR_BITS-1:0] fabric_address(input logic [ADDR_BITS-1:0] a);
        int bank;
        if (BANK_MAPPING == 0) return a;
        bank = int'(a) % BANKS;
        return ADDR_BITS'((int'(a) / BANKS)*BANKS + (bank % TOTAL_LANES)*LANE_BANKS + bank / TOTAL_LANES);
    endfunction
    logic [READ_PORTS-1:0] f_rd_valid, f_rd_ready, f_rsp_valid, f_rsp_ready;
    logic [READ_PORTS-1:0][ADDR_BITS-1:0] f_rd_addr;
    logic [READ_PORTS-1:0][READ_TAG_BITS-1:0] f_rd_tag, f_rsp_tag;
    logic [READ_PORTS-1:0][31:0] f_rsp_data;
    logic [CHANNELS*TOTAL_LANES-1:0] f_wr_valid, f_wr_ready;
    logic [CHANNELS*TOTAL_LANES-1:0][ADDR_BITS-1:0] f_wr_addr;
    logic [CHANNELS*TOTAL_LANES-1:0][31:0] f_wr_data;
    logic [CHANNELS*TOTAL_LANES-1:0][3:0] f_wr_be;
    for (genvar r = 0; r < READ_PORTS; r++) begin : g_fabric_read
        localparam int F = fabric_read_port(r);
        assign f_rd_valid[F] = rd_valid[r];
        assign f_rd_addr[F] = fabric_address(rd_addr[r]);
        assign f_rd_tag[F] = rd_tag[r];
        assign rd_ready[r] = f_rd_ready[F];
        assign rsp_valid[r] = f_rsp_valid[F];
        assign rsp_data[r] = f_rsp_data[F];
        assign rsp_tag[r] = f_rsp_tag[F];
        assign f_rsp_ready[F] = rsp_ready[r];
    end
    for (genvar w = 0; w < CHANNELS*TOTAL_LANES; w++) begin : g_fabric_write
        localparam int F = fabric_write_port(w);
        assign f_wr_valid[F] = wr_valid[w];
        assign f_wr_addr[F] = fabric_address(wr_addr[w]);
        assign f_wr_data[F] = wr_data[w];
        assign f_wr_be[F] = wr_be[w];
        assign wr_ready[w] = f_wr_ready[F];
    end
    CommonRfFabric #(
        .TOTAL_WORDS(TOTAL_WORDS), .BANKS(BANKS), .BANK_READ_PORTS(BANK_READ_PORTS),
        .BANK_WRITE_PORTS(BANK_WRITE_PORTS),
        .READ_PORTS(READ_PORTS), .WRITE_PORTS(CHANNELS*TOTAL_LANES), .TAG_BITS(READ_TAG_BITS),
        .READ_TOPOLOGY(READ_TOPOLOGY), .WRITE_TOPOLOGY(WRITE_TOPOLOGY), .GROUPS(NETWORK_GROUPS),
        .RESET_STORAGE(RESET_STORAGE), .MEASURE_ENABLE(MEASURE_ENABLE)
    ) fabric (
        .clk, .rst_n, .rd_valid(f_rd_valid), .rd_ready(f_rd_ready), .rd_addr(f_rd_addr), .rd_tag(f_rd_tag),
        .rsp_valid(f_rsp_valid), .rsp_ready(f_rsp_ready), .rsp_data(f_rsp_data), .rsp_tag(f_rsp_tag),
        .wr_valid(f_wr_valid), .wr_ready(f_wr_ready), .wr_addr(f_wr_addr), .wr_data(f_wr_data), .wr_be(f_wr_be),
        .read_accepts(fabric_measure[0]), .write_accepts(fabric_measure[1]), .read_wait_cycles(fabric_measure[2]),
        .write_wait_cycles(fabric_measure[3]), .response_wait_cycles(fabric_measure[4])
    );

    // Simulation-only ordering checks of the pair storage, per register word a. Counters: writes
    // enqueued but not committed (pend_w), admitted reads not yet accepted by a bank (pend_r).
`ifndef SYNTHESIS
    if (FLEN == 64) begin : g_pair_checks
        int pend_w [TOTAL_WORDS];
        int pend_r [TOTAL_WORDS];
        task automatic enqueue_check(input int a, input string what);
            assert (pend_w[a] == 0 && pend_r[a] == 0)
                else $fatal(1,"GPU pair RF: %s write of word %0d beside a pending write/read", what, a);
            pend_w[a]++;
        endtask
        always @(posedge clk) begin
            if (!rst_n) begin
                for (int k = 0; k < TOTAL_WORDS; k++) begin pend_w[k] = 0; pend_r[k] = 0; end
            end else begin
                // Commits and bank read accepts of this edge first.
                for (int w = 0; w < CHANNELS*TOTAL_LANES; w++) if (wr_valid[w] && wr_ready[w]) begin
                    assert (pend_r[wr_addr[w]] == 0)
                        else $fatal(1,"GPU pair RF: word %0d committed before an admitted read of it", wr_addr[w]);
                    pend_w[wr_addr[w]]--;
                end
                for (int r = 0; r < READ_PORTS; r++) if (rd_valid[r] && rd_ready[r]) pend_r[rd_addr[r]]--;
                // Enqueues: one pending write per word, none while a read of it is pending.
                for (int p = 0; p < PARTITIONS; p++)
                    for (int l = 0; l < LANES; l++) begin
                        if (wb_valid[p] && wb_ready[p] && wb_mask[p][l]) begin
                            enqueue_check(int'(physical_address(p,l,wb_warp[p],wb_rd[p])), "result");
                            if (wb_pair[p]) enqueue_check(int'(physical_address(p,l,wb_warp[p],odd_register(wb_rd[p]))), "result pair");
                        end
                        if (SPLIT_WRITES && lw_valid[p] && lw_ready[p] && lw_mask[p][l]) begin
                            enqueue_check(int'(physical_address(p,l,lw_warp[p],lw_rd[p])), "load");
                            if (lw_pair[p]) enqueue_check(int'(physical_address(p,l,lw_warp[p],odd_register(lw_rd[p]))), "load pair");
                        end
                    end
                // Admissions: a read (either word of a pair) sees no pending or same-edge write.
                for (int p = 0; p < PARTITIONS; p++) begin
                    if (cmd_valid[p] && cmd_ready[p])
                        for (int i = 0; i < CITEMS; i++) if (all_item_mask[p][i]) begin
                            assert (pend_w[all_item_addr[p][i]] == 0)
                                else $fatal(1,"GPU pair RF: read of word %0d admitted with a write pending", all_item_addr[p][i]);
                            pend_r[all_item_addr[p][i]]++;
                        end
                    if (sr_valid[p] && sr_ready[p])
                        for (int i = 0; i < SIDE_ITEMS; i++) if (all_side_mask[p][i]) begin
                            assert (pend_w[all_side_addr[p][i]] == 0)
                                else $fatal(1,"GPU pair RF: store read of word %0d admitted with a write pending", all_side_addr[p][i]);
                            pend_r[all_side_addr[p][i]]++;
                        end
                end
            end
        end
    end
`endif
    always_comb begin
        for (int k = 0; k < 5; k++) measure[k] = fabric_measure[k];
        measure[5]='0; measure[6]='0;
        for(int p=0;p<PARTITIONS;p++) begin
            measure[5]+=incomplete_slots[p]; measure[6]+=complete_groups[p];
        end
    end
`ifdef RF_STAGE1_OBSERVE
    // synthesis translate_off
    if(MEASURE_ENABLE) begin:g_stage1_observe
        import "DPI-C" function void rf_stage1_event(input string scope,input string event_name,
            input int slot,input longint token,input int address,input int detail);
        string observer_scope;
        longint command_id[PARTITIONS];
        initial observer_scope=$sformatf("%m");
        always @(posedge clk) begin
            if(!rst_n) begin
                for(int p=0;p<PARTITIONS;p++)command_id[p]=0;
            end else begin
                for(int p=0;p<PARTITIONS;p++) begin
                    if(cmd_valid[p]&&cmd_ready[p]) begin
                        command_id[p]++;
                        rf_stage1_event(observer_scope,"gpu.command",p,command_id[p],int'(cmd_warp[p]),
                            int'(cmd_mask[p])|(int'(cmd_read_sources[p])<<LANES));
                        if(cmd_read_sources[p][0])rf_stage1_event(observer_scope,"gpu.source",p*3,command_id[p],int'(cmd_rs1[p]),int'(cmd_warp[p]));
                        if(cmd_read_sources[p][1])rf_stage1_event(observer_scope,"gpu.source",p*3+1,command_id[p],int'(cmd_rs2[p]),int'(cmd_warp[p]));
                        if(cmd_read_sources[p][2])rf_stage1_event(observer_scope,"gpu.source",p*3+2,command_id[p],int'(cmd_rs3[p]),int'(cmd_warp[p]));
                    end
                    for(int l=0;l<LANES;l++) begin
                        // ACK precedes enqueue for same-edge turnover. Scope,
                        // partition/lane and FIFO order disambiguate reused tags.
                        if(ack_valid[p][l])rf_stage1_event(observer_scope,"gpu.wb_ack",p*LANES+l,
                            longint'({ack_warp[p][l],ack_rd[p][l]}),
                            int'(physical_address(p,l,ack_warp[p][l],ack_rd[p][l])),0);
                        if(wb_valid[p]&&wb_ready[p]&&wb_mask[p][l])
                            rf_stage1_event(observer_scope,"gpu.wb_enqueue",p*LANES+l,
                                longint'({wb_warp[p],wb_rd[p]}),
                                int'(physical_address(p,l,wb_warp[p],wb_rd[p])),PARTITIONS*LANES);
                    end
                end
            end
        end
    end
    // synthesis translate_on
`endif
    initial begin
        if (PARTITIONS < 1 || LANES != 4 || SLICE_COUNT < 1 || REG_ADDR != 5 ||
            META_BITS < 1 || COLLECTOR_SLOTS < 1 || WB_DEPTH < 1 || (FLEN!=32 && FLEN!=64))
            $fatal(1,"Invalid GPU common RF dimensions (four-lane, 32-FPR GPU adapter)");
        if (!(BEATS inside {1, 2, 4}) || SLICE_COUNT % BEATS != 0)
            $fatal(1,"GPU common RF BEATS: 1, 2 or 4, dividing SLICE_COUNT");
        if (!(BANK_MAPPING inside {0, 1}) || (BANK_MAPPING == 1 && BANKS % TOTAL_LANES != 0))
            $fatal(1,"GPU common RF BANK_MAPPING: 0 (M0), or 1 (M1, lane-major) with BANKS a multiple of the lanes");
    end
endmodule
