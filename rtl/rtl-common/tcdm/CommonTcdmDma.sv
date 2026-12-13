/* verilator lint_off DECLFILENAME */
// Cluster DMA engine of the scratchpad organization (rtl-common/tcdm): two-dimensional strided
// transfers between the external memory (L2 model) and the TCDM, programmed through memory-mapped
// registers in a 256-byte window, processed from a queue; CONC > 1 overlaps consecutive commands of
// the same direction.
//
// Registers (byte offsets in the window; every core has its own staging copy of the first six,
// so cores can prepare commands independently; the queue, DONE and STATUS are shared):
//   0x00 SRC        source byte address        0x04 DST         destination byte address
//   0x08 ROW_BYTES  bytes per row (multiple of 4, > 0)
//   0x0c ROWS       rows (> 0)                 0x10 SRC_STRIDE  bytes between source rows
//   0x14 DST_STRIDE bytes between destination rows
//   0x18 CMD        write: push the core's staged command (stalls while the queue is full);
//                   read: the id of the last command this core pushed (ids count from 0)
//   0x1c DONE       read: commands completed so far (a command with id i is complete when
//                   DONE > i; illegal commands complete at once and set the error flag)
//   0x20 WAIT       read: stalls the reader until the queue is empty and the engine idle (0)
//   0x24 STATUS     read: {error (bit 31), busy (bit 30), commands queued}
//   0x28 ISSUED     read: commands pushed so far (the id of the next command)
//   0x2c BCAST      (BROADCAST = 1) region mask of the core's next pushed command, bit r = region r
//                   (bits from REGIONS up are ignored); the push takes the mask and clears it, so
//                   it applies to one command. 0: no broadcast. BROADCAST = 0: reads 0, writes ignored.
// One side of a command must lie in the TCDM aperture and the other in external memory; the
// direction follows from the addresses. Both addresses, both strides and ROW_BYTES must be
// multiples of 4. Each side's entire bounding span, including stride gaps, must remain in its
// aperture without 32-bit address wrap; external spans must exclude the TCDM and DMA windows.
// Zero strides and overlapping rows are allowed. A command that violates this is dropped before
// any transfer with the error flag set. The range arithmetic is exact (no 32-bit wrap; see the check).
// Check: a pushed command is checked as a whole in the cycle after its push, and its legality and
// direction are stored with its queue entry, so no range arithmetic lies between the queue head and
// the engine. The engine takes a command at the earliest in the second cycle after the cycle of its
// push: a command pushed into an empty queue of an idle engine starts (or, if illegal, completes)
// one cycle after the cycle in which it becomes the head; a command that was already checked when
// the engine reaches it starts at once. Transfers, loads and stores are not affected.
//
// Engine. Inbound (external -> TCDM): every row is read as external beats of LANES words
// (BEAT = 4*LANES bytes) in requests of up to BURST beats (one request per cycle, up to
// L2_OUTSTANDING requests in flight); returned beats enter the FIFO beat buffer (rrsp_ready
// stalls the external data stream while the buffer is full), whose head writes its valid
// words into the TCDM through the engine's wide port (one requester lane per word, consecutive
// words go to consecutive banks; lanes refused by a bank conflict retry). Outbound
// (TCDM -> external): the words of each external beat of a row are read through the same wide
// port into a ring of OUT_DEPTH beat entries (the next beat's reads start as soon as the
// previous beat's words are all granted); a complete entry is written to external memory as
// one beat with byte strobes. A command completes when all its beats have been written; DONE
// then increments.
// Commands in flight (CONC). CONC = 1: the engine drains between commands (a command starts after
// the previous one has completed). CONC > 1: up to CONC commands are in flight; the next command
// starts as soon as the previous one has issued its last request (inbound) or its last TCDM read
// (outbound), provided it has the same direction as every command in flight, so their external
// latencies overlap. Every request and beat carries the tag of its command; a tracker per command in
// flight counts its outstanding beats, and trackers complete in start order, so DONE keeps its
// meaning (id i is complete when DONE > i) and a later command never completes before an earlier
// one (an illegal command too: it holds a tracker with nothing to transfer, and the error flag is
// set when it completes). Ordering: same-direction commands write their destinations in command
// order (the inbound beat buffer and the outbound write ring are in order), and a command of the
// other direction waits until every command in flight has completed, so a later command never
// reads or overwrites data before an earlier command has finished with it. The queue holds the
// commands not yet started; the trackers add CONC x (direction, illegal, issued-all, outstanding-beat
// count) bits, and each external request descriptor, buffered beat and outbound ring entry carries
// a tracker index (and, with broadcast, its command's region mask).
// Broadcast (BROADCAST = 1, REGIONS > 1 private regions of TCDM_WORDS / REGIONS words): an inbound
// command with a nonzero mask writes every beat at the destination's offset inside its region in
// each region of the mask (the destination's own region only if its bit is set), through the same
// wide port: each lane's word is offered to the banks of all its remaining regions at once
// (Common_tcdm req_rmask) and a lane completes when every region has granted it; refused regions
// retry, granted ones are not written again. The head beat leaves the buffer when all its lanes are
// complete. A masked command must be inbound with its whole destination span in one region; any
// other masked command is illegal.
module Common_tcdmDma #(
    parameter int SRC = 8,                      // register ports (cores)
    parameter int LANES = 8,                    // words per external beat
    parameter int AW = 16,                      // external byte address width
    parameter int TCDM_WORDS = 16384,
    parameter logic [31:0] TCDM_BASE = 32'h1000_0000,
    parameter logic [31:0] DMA_BASE = 32'h1100_0000,   // the register window (never a transfer side)
    parameter int QUEUE = 4,
    parameter int BURST = 8,
    parameter int FIFO = 8,
    parameter int OUT_DEPTH = 4,
    parameter int L2_OUTSTANDING = 8,
    parameter int REGIONS = 1,                  // private regions of the TCDM (broadcast targets)
    parameter bit BROADCAST = 1'b0,             // the BCAST register and masked inbound commands
    parameter int CONC = 1,                     // commands in flight (1: one at a time)
    localparam int TW = $clog2(TCDM_WORDS),
    localparam int BEAT_BYTES = 4 * LANES,
    localparam int BAW = AW - $clog2(BEAT_BYTES),
    localparam int LEN_W = $clog2(BURST + 1),
    localparam int L_W = $clog2(LANES),          // word-address shift; zero for a 4-byte beat
    localparam int DATA_W = 32 * LANES
) (
    input  logic clk,
    input  logic rst_n,
    // Register ports, one per core (word accesses; a read's data arrives in the next cycle).
    input  logic [SRC-1:0]        reg_valid,
    input  logic [SRC-1:0]        reg_we,
    input  logic [SRC-1:0][7:0]   reg_off,
    input  logic [SRC-1:0][31:0]  reg_wdata,
    output logic [SRC-1:0]        reg_ready,
    output logic [SRC-1:0]        reg_rvalid,
    output logic [SRC-1:0][31:0]  reg_rdata,
    // Wide TCDM port: one word requester per lane (Common_tcdm protocol).
    output logic [LANES-1:0]          t_valid,
    output logic                      t_we,
    output logic [LANES-1:0][TW-1:0]  t_word,
    output logic [LANES-1:0][31:0]    t_wdata,
    input  logic [LANES-1:0]          t_grant,
    output logic [LANES-1:0][REGIONS-1:0] t_rmask,   // broadcast: regions still to be written
    input  logic [LANES-1:0][REGIONS-1:0] t_grant_rg, // regions that granted the lane
    input  logic [LANES-1:0]          t_rvalid,
    input  logic [LANES-1:0][31:0]    t_rdata,
    // External read requests and data (Common_l2Model; only this engine's returns arrive here).
    output logic                  rreq_valid,
    input  logic                  rreq_ready,
    output logic [BAW-1:0]        rreq_beat,
    output logic [LEN_W-1:0]      rreq_len,
    output logic                  rrsp_ready,
    input  logic                  rrsp_valid,
    input  logic [DATA_W-1:0]     rrsp_data,
    input  logic [LEN_W-1:0]      rrsp_idx,
    input  logic                  rrsp_last,
    // External write beats.
    output logic                  wreq_valid,
    input  logic                  wreq_grant,
    output logic [BAW-1:0]        wreq_beat,
    output logic [DATA_W-1:0]     wreq_data,
    output logic [BEAT_BYTES-1:0] wreq_strb,
    output logic                  busy,
    output logic                  error,
    output logic [31:0]           done_count,
    output logic [LANES-1:0]      ev_lane_refused    // wide-port lanes refused this cycle
);
    localparam int Q_W = (QUEUE > 1) ? $clog2(QUEUE) : 1;
    localparam int QC_W = $clog2(QUEUE + 1);
    localparam int F_W = (FIFO > 1) ? $clog2(FIFO) : 1;
    localparam int FC_W = $clog2(FIFO + 1);
    localparam int O_W = (OUT_DEPTH > 1) ? $clog2(OUT_DEPTH) : 1;
    localparam int OC_W = $clog2(OUT_DEPTH + 1);
    localparam int D_W = (L2_OUTSTANDING > 1) ? $clog2(L2_OUTSTANDING) : 1;
    localparam int DC_W = $clog2(L2_OUTSTANDING + 1);
    localparam bit MC = CONC > 1;
    localparam int CQ = MC ? CONC : 2;          // tracker array size (unused at CONC = 1)
    localparam int K_W = $clog2(CQ);
    localparam int KC_W = $clog2(CQ + 1);
    localparam int PEND_W = $clog2(BURST * L2_OUTSTANDING + FIFO + OUT_DEPTH + 1);
    localparam int IF_W = $clog2(BURST * L2_OUTSTANDING + 1);   // beats in flight
    localparam int TCDM_BYTES = 4 * TCDM_WORDS;
    localparam int TB_W = $clog2(TCDM_BYTES);
    localparam logic [63:0] ADDRESS_LIMIT = 64'h1_0000_0000;
    localparam logic [63:0] L2_LIMIT = (AW >= 32) ? ADDRESS_LIMIT : (64'd1 << AW);
    localparam logic [63:0] TCDM_END = 64'(TCDM_BASE) + 64'(TCDM_BYTES);
    localparam logic [63:0] DMA_END = 64'(DMA_BASE) + 64'd256;

    function automatic logic in_tcdm(input logic [31:0] a);
        return (a >> TB_W) == (TCDM_BASE >> TB_W);
    endfunction
    function automatic logic span_in_tcdm(input logic [31:0] first, input logic [63:0] limit);
        return 64'(first) >= 64'(TCDM_BASE) && limit > 64'(first) &&
               limit <= TCDM_END && limit <= ADDRESS_LIMIT;
    endfunction
    function automatic logic span_in_l2(input logic [31:0] first, input logic [63:0] limit);
        return limit > 64'(first) && limit <= L2_LIMIT &&
               (limit <= 64'(TCDM_BASE) || 64'(first) >= TCDM_END) &&
               (limit <= 64'(DMA_BASE) || 64'(first) >= DMA_END);
    endfunction
    // Span arithmetic of the check. A side's span (first + row_bytes + steps * stride) is legal only
    // inside the TCDM (at most TCDM_BYTES = 2^TB_W bytes) or below L2_LIMIT (at most 2^LIM_W), so a
    // product steps * stride of 2^SP or more (SP = the larger width) makes that side, and with it the
    // command, illegal (row_bytes > 0; row_bytes = 0 is illegal anyway). The product is therefore formed
    // only from the low SP bits of both factors, with a flag for a product that reaches 2^SP; below
    // that bound the span is exact.
    localparam int LIM_W = (AW >= 32) ? 32 : AW;
    localparam int SP = (TB_W > LIM_W) ? TB_W : LIM_W;
    function automatic logic [SP:0] span_product(input logic [31:0] steps, input logic [31:0] stride);
        logic [2*SP-1:0] p;
        logic big;
        p = (2*SP)'(steps[SP-1:0]) * (2*SP)'(stride[SP-1:0]);
        big = (p >> SP) != '0 || ((steps >> SP) != '0 && stride != '0) || ((stride >> SP) != '0 && steps != '0);
        return {big, p[SP-1:0]};
    endfunction

    // ------------------------------------------------------------------------------------
    // Registers and command queue.
    // ------------------------------------------------------------------------------------
    typedef struct packed {
        logic [31:0] src, dst, row_bytes, rows, sstride, dstride;
    } cmd_t;
    cmd_t stage_q [SRC];
    logic [31:0] last_id_q [SRC];
    cmd_t queue_q [QUEUE];
    localparam int RW_W = $clog2(TCDM_WORDS / REGIONS);   // word-offset bits inside a region
    localparam bit BC = BROADCAST && REGIONS > 1;
    logic [REGIONS-1:0] bmask_stage_q [SRC];
    logic [REGIONS-1:0] queue_mask_q [QUEUE];
    // Per queue entry: the result of its check (illegal) and its direction (inbound).
    logic [QUEUE-1:0] queue_ill_q, queue_in_q;
    // The command pushed in the previous cycle, checked in this cycle (entry chk_entry_q): its fields,
    // steps = rows - 1 (0 for rows = 0) and its broadcast mask.
    logic chk_valid_q, chk_rows_zero_q;
    logic [Q_W-1:0] chk_entry_q;
    logic [31:0] chk_src_q, chk_dst_q, chk_row_bytes_q, chk_steps_q, chk_sstride_q, chk_dstride_q;
    logic [REGIONS-1:0] chk_mask_q;
    logic [Q_W-1:0] q_head_q, q_tail_q;
    logic [QC_W-1:0] q_count_q;
    logic [31:0] issued_q, done_q;
    logic error_q, eng_busy, idle_all, q_full, q_pop, cmd_done;
    assign q_full = int'(q_count_q) == QUEUE;
    assign idle_all = q_count_q == '0 && !eng_busy;
    assign busy = !idle_all;
    assign error = error_q;
    assign done_count = done_q;

    logic [SRC-1:0] push_req, push_sel, wait_req;
    always_comb begin
        push_sel = '0;
        for (int i = 0; i < SRC; i++) begin
            push_req[i] = reg_valid[i] && reg_we[i] && reg_off[i] == 8'h18;
            wait_req[i] = reg_valid[i] && !reg_we[i] && reg_off[i] == 8'h20;
        end
        // One push per cycle: the lowest core index wins; the others stall.
        for (int i = 0; i < SRC; i++)
            if (push_req[i] && push_sel == '0 && !q_full) push_sel[i] = 1'b1;
        for (int i = 0; i < SRC; i++) begin
            reg_ready[i] = 1'b1;
            if (push_req[i]) reg_ready[i] = push_sel[i];
            else if (wait_req[i]) reg_ready[i] = idle_all;
        end
    end
    logic [31:0] rd_value [SRC];
    always_comb begin
        for (int i = 0; i < SRC; i++) begin
            unique case (reg_off[i])
                8'h00: rd_value[i] = stage_q[i].src;
                8'h04: rd_value[i] = stage_q[i].dst;
                8'h08: rd_value[i] = stage_q[i].row_bytes;
                8'h0c: rd_value[i] = stage_q[i].rows;
                8'h10: rd_value[i] = stage_q[i].sstride;
                8'h14: rd_value[i] = stage_q[i].dstride;
                8'h18: rd_value[i] = last_id_q[i];
                8'h1c: rd_value[i] = done_q;
                8'h24: rd_value[i] = {error_q, !idle_all, 30'(q_count_q)};
                8'h28: rd_value[i] = issued_q;
                8'h2c: rd_value[i] = BC ? 32'(bmask_stage_q[i]) : 32'd0;
                default: rd_value[i] = 32'd0;
            endcase
        end
    end
    // Head-command check and trackers of the commands in flight (CONC > 1, in start order),
    // driven below; the status register reads them.
    logic cmd_illegal, head_in, head_valid, chk_illegal, chk_in;
    logic [K_W-1:0] cur_trk_q;
    logic [CQ-1:0] tr_dir_q, tr_ill_q, tr_all_q;
    logic [PEND_W-1:0] tr_pend_q [CQ];
    logic [K_W-1:0] tr_head_q, tr_tail_q;
    logic [KC_W-1:0] tr_count_q;
    logic tr_head_done, can_start;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            reg_rvalid <= '0;
            q_head_q <= '0;
            q_tail_q <= '0;
            q_count_q <= '0;
            issued_q <= '0;
            done_q <= '0;
            error_q <= 1'b0;
            chk_valid_q <= 1'b0;
            for (int i = 0; i < SRC; i++) bmask_stage_q[i] <= '0;
        end else begin
            for (int i = 0; i < SRC; i++)
                if (BC && reg_valid[i] && reg_ready[i] && reg_we[i] && reg_off[i] == 8'h2c)
                    bmask_stage_q[i] <= reg_wdata[i][REGIONS-1:0];
            for (int i = 0; i < SRC; i++) reg_rvalid[i] <= reg_valid[i] && reg_ready[i] && !reg_we[i];
            chk_valid_q <= push_sel != '0;
            if (chk_valid_q) begin
                queue_ill_q[chk_entry_q] <= chk_illegal;
                queue_in_q[chk_entry_q] <= chk_in;
            end
            if (push_sel != '0) begin
                for (int i = 0; i < SRC; i++) if (push_sel[i]) begin
                    queue_q[q_tail_q] <= stage_q[i];
                    queue_mask_q[q_tail_q] <= BC ? bmask_stage_q[i] : '0;
                    if (BC) bmask_stage_q[i] <= '0;
                    last_id_q[i] <= issued_q;
                    chk_src_q <= stage_q[i].src;
                    chk_dst_q <= stage_q[i].dst;
                    chk_row_bytes_q <= stage_q[i].row_bytes;
                    chk_rows_zero_q <= stage_q[i].rows == '0;
                    chk_steps_q <= (stage_q[i].rows == '0) ? 32'd0 : stage_q[i].rows - 32'd1;
                    chk_sstride_q <= stage_q[i].sstride;
                    chk_dstride_q <= stage_q[i].dstride;
                    chk_mask_q <= BC ? bmask_stage_q[i] : '0;
                end
                chk_entry_q <= q_tail_q;
                q_tail_q <= (int'(q_tail_q) == QUEUE - 1) ? '0 : q_tail_q + 1'b1;
                issued_q <= issued_q + 32'd1;
            end
            if (q_pop) q_head_q <= (int'(q_head_q) == QUEUE - 1) ? '0 : q_head_q + 1'b1;
            q_count_q <= q_count_q + QC_W'(push_sel != '0) - QC_W'(q_pop);
            if (cmd_done) done_q <= done_q + 32'd1;
            if (!MC && q_pop && cmd_illegal) error_q <= 1'b1;
            if (MC && tr_head_done && tr_ill_q[tr_head_q]) error_q <= 1'b1;
        end
    end
    always_ff @(posedge clk) begin
        for (int i = 0; i < SRC; i++) begin
            if (reg_valid[i] && reg_ready[i] && !reg_we[i]) reg_rdata[i] <= rd_value[i];
            if (reg_valid[i] && reg_ready[i] && reg_we[i]) begin
                unique case (reg_off[i])
                    8'h00: stage_q[i].src <= reg_wdata[i];
                    8'h04: stage_q[i].dst <= reg_wdata[i];
                    8'h08: stage_q[i].row_bytes <= reg_wdata[i];
                    8'h0c: stage_q[i].rows <= reg_wdata[i];
                    8'h10: stage_q[i].sstride <= reg_wdata[i];
                    8'h14: stage_q[i].dstride <= reg_wdata[i];
                    default: ;
                endcase
            end
        end
    end

    // ------------------------------------------------------------------------------------
    // Engine.
    // ------------------------------------------------------------------------------------
    typedef enum logic [2:0] {S_IDLE, S_ROW, S_RUN, S_DRAIN} state_e;
    state_e state_q;
    cmd_t head;
    logic [REGIONS-1:0] head_mask;
    assign head = queue_q[q_head_q];
    assign head_mask = BC ? queue_mask_q[q_head_q] : '0;
    // Check of the command pushed in the previous cycle. The whole command is checked before it can
    // start, so an invalid later row cannot partially copy.
    logic [SP:0] src_prod, dst_prod;
    logic [63:0] src_limit, dst_limit;
    always_comb begin
        src_prod = span_product(chk_steps_q, chk_sstride_q);
        dst_prod = span_product(chk_steps_q, chk_dstride_q);
        src_limit = 64'(chk_src_q) + 64'(chk_row_bytes_q) + 64'(src_prod[SP-1:0]);
        dst_limit = 64'(chk_dst_q) + 64'(chk_row_bytes_q) + 64'(dst_prod[SP-1:0]);
        chk_in = in_tcdm(chk_dst_q);
        chk_illegal = src_prod[SP] || dst_prod[SP] ||
                      !((span_in_tcdm(chk_dst_q, dst_limit) && span_in_l2(chk_src_q, src_limit)) ||
                        (span_in_tcdm(chk_src_q, src_limit) && span_in_l2(chk_dst_q, dst_limit))) ||
                      chk_src_q[1:0] != 2'b00 || chk_dst_q[1:0] != 2'b00 || chk_row_bytes_q[1:0] != 2'b00 ||
                      chk_sstride_q[1:0] != 2'b00 || chk_dstride_q[1:0] != 2'b00 ||
                      chk_row_bytes_q == '0 || chk_rows_zero_q ||
                      (chk_mask_q != '0 && (!chk_in ||
                       ((64'(chk_dst_q) - 64'(TCDM_BASE)) >> (RW_W + 2)) !=
                       ((dst_limit - 64'd1 - 64'(TCDM_BASE)) >> (RW_W + 2))));
    end
    // The head is valid for the engine once its check is done (it is not the entry checked now).
    assign head_valid = q_count_q != '0 && !(chk_valid_q && chk_entry_q == q_head_q);
    assign cmd_illegal = queue_ill_q[q_head_q];
    assign head_in = queue_in_q[q_head_q];
    logic dir_in_q;                         // 1: external -> TCDM
    logic [REGIONS-1:0] cur_mask_q;         // broadcast regions of the running command (0: none)
    logic [31:0] cur_src_q, cur_dst_q, rows_left_q, row_bytes_q, sstride_q, dstride_q;
    // Current row (registered in S_ROW).
    logic [BAW-1:0] cur_beat_q;
    logic [31:0] beats_left_q;
    logic [31:0] l2_word0_q, row_words_q, t_minus_l2_q;
    logic [31:0] row_l2, row_t;
    logic [31:0] row_beats;
    always_comb begin
        row_l2 = dir_in_q ? cur_src_q : cur_dst_q;
        row_t = dir_in_q ? cur_dst_q : cur_src_q;
        row_beats = (32'(row_l2[$clog2(BEAT_BYTES)-1:0]) + row_bytes_q + 32'(BEAT_BYTES - 1)) >> $clog2(BEAT_BYTES);
    end
    assign eng_busy = state_q != S_IDLE || (MC && tr_count_q != '0);

    // Inbound: request descriptors (one per external read request) and the beat buffer.
    typedef struct packed {
        logic [BAW-1:0] beat0;
        logic [31:0] l2_word0, row_words, t_minus_l2;
        logic [REGIONS-1:0] cmask;          // the command's broadcast mask
        logic [K_W-1:0] trk;                // the command's tracker (CONC > 1)
    } desc_t;
    desc_t desc_q [L2_OUTSTANDING];
    logic [D_W-1:0] d_head_q, d_tail_q;
    logic [DC_W-1:0] d_count_q;
    logic [IF_W-1:0] inflight_q;
    logic [DATA_W-1:0] fifo_data_q [FIFO];
    logic [LANES-1:0] fifo_mask_q [FIFO];
    logic [TW-1:0] fifo_tword_q [FIFO];
    logic [REGIONS-1:0] fifo_cmask_q [FIFO];
    logic [K_W-1:0] fifo_trk_q [FIFO];
    logic [F_W-1:0] f_head_q, f_tail_q;
    logic [FC_W-1:0] f_count_q;
    logic [LANES-1:0][REGIONS-1:0] in_done_q;   // regions of each lane of the head beat already written
    logic issue, issue_want, in_push, in_pop;
    logic [LEN_W-1:0] issue_len;
    always_comb begin
        issue_len = (beats_left_q > 32'(BURST)) ? LEN_W'(BURST) : LEN_W'(beats_left_q);
        issue_want = state_q == S_RUN && dir_in_q && beats_left_q != '0 && int'(d_count_q) < L2_OUTSTANDING;
        issue = issue_want && rreq_ready;
    end
    // A beat addressed now arrives next cycle; room for it and for the one arriving now.
    assign rrsp_ready = int'(f_count_q) + int'(rrsp_valid) < FIFO;
    assign rreq_valid = issue_want;
    assign rreq_beat = cur_beat_q;
    assign rreq_len = issue_len;
    // Returned beat: lanes valid for the row, destination words.
    desc_t rd;
    logic [31:0] ret_wb;
    logic [LANES-1:0] ret_mask;
    always_comb begin
        rd = desc_q[d_head_q];
        ret_wb = (32'(rd.beat0) + 32'(rrsp_idx)) << L_W;
        for (int w = 0; w < LANES; w++) begin
            logic [31:0] l2w;
            l2w = ret_wb + 32'(w);
            ret_mask[w] = (l2w >= rd.l2_word0) && (l2w - rd.l2_word0 < rd.row_words);
        end
    end
    assign in_push = rrsp_valid;

    // Outbound: beat entries being filled from the TCDM and written to external memory.
    logic [BAW-1:0] out_beat_q [OUT_DEPTH];
    logic [LANES-1:0] out_mask_q [OUT_DEPTH];
    logic [LANES-1:0] out_remaining_q [OUT_DEPTH];
    logic [DATA_W-1:0] out_data_q [OUT_DEPTH];
    logic [OUT_DEPTH-1:0] out_alloc_q;
    logic [K_W-1:0] out_trk_q [OUT_DEPTH];
    logic [O_W-1:0] o_fill_q, o_write_q;
    logic [OC_W-1:0] o_count_q;
    logic fill_active_q;                     // the entry at o_fill_q is being requested
    logic [LANES-1:0] fill_pending_q;        // lanes of it not yet granted
    logic [TW-1:0] fill_tword_q;
    logic [LANES-1:0] cap_mask_q;            // lanes granted last cycle (data arrives now)
    logic [O_W-1:0] cap_entry_q;
    logic fill_start, fill_last_grant, out_pop;
    logic [31:0] fill_wb;
    logic [LANES-1:0] fill_mask;
    always_comb begin
        fill_wb = 32'(cur_beat_q) << L_W;
        for (int w = 0; w < LANES; w++) begin
            logic [31:0] l2w;
            l2w = fill_wb + 32'(w);
            fill_mask[w] = (l2w >= l2_word0_q) && (l2w - l2_word0_q < row_words_q);
        end
        fill_start = state_q == S_RUN && !dir_in_q && beats_left_q != '0 && !fill_active_q &&
                     int'(o_count_q) < OUT_DEPTH;
    end

    // Wide TCDM port.
    // Inbound head beat: the regions each lane must write (its own region without broadcast), those
    // still to be written, and whether the lane is complete after this cycle's grants.
    logic [LANES-1:0][REGIONS-1:0] in_target, in_left;
    logic [LANES-1:0] in_complete;
    logic [REGIONS-1:0] head_cmask;
    assign head_cmask = fifo_cmask_q[f_head_q];
    always_comb
        for (int w = 0; w < LANES; w++) begin
            logic [TW-1:0] tw;
            tw = fifo_tword_q[f_head_q] + TW'(w);
            in_target[w] = (head_cmask != '0) ? head_cmask :
                           ((REGIONS > 1) ? REGIONS'(1) << (tw >> RW_W) : REGIONS'(1));
            in_left[w] = fifo_mask_q[f_head_q][w] ? (in_target[w] & ~in_done_q[w]) : '0;
        end
    always_comb
        for (int w = 0; w < LANES; w++) in_complete[w] = (in_left[w] & ~t_grant_rg[w]) == '0;
    always_comb begin
        t_valid = '0;
        t_we = 1'b0;
        t_rmask = '0;
        for (int w = 0; w < LANES; w++) begin
            t_word[w] = '0;
            t_wdata[w] = fifo_data_q[f_head_q][32*w +: 32];
        end
        if (f_count_q != '0) begin
            t_we = 1'b1;
            for (int w = 0; w < LANES; w++) begin
                t_valid[w] = in_left[w] != '0;
                t_word[w] = fifo_tword_q[f_head_q] + TW'(w);
                if (head_cmask != '0) t_rmask[w] = in_left[w];
            end
            ev_lane_refused = t_valid & ~in_complete;
        end else begin
            if (fill_active_q) begin
                t_valid = fill_pending_q;
                for (int w = 0; w < LANES; w++) t_word[w] = fill_tword_q + TW'(w);
            end
            ev_lane_refused = t_valid & ~t_grant;
        end
    end
    assign in_pop = f_count_q != '0 && (&in_complete);
    assign fill_last_grant = fill_active_q && f_count_q == '0 && ((fill_pending_q & ~t_grant) == '0);

    // External writes.
    logic out_head_complete;
    assign out_head_complete = out_alloc_q[o_write_q] && out_remaining_q[o_write_q] == '0 &&
                               !(cap_mask_q != '0 && cap_entry_q == o_write_q);
    assign wreq_valid = out_head_complete;
    assign wreq_beat = out_beat_q[o_write_q];
    assign wreq_data = out_data_q[o_write_q];
    always_comb
        for (int w = 0; w < LANES; w++) wreq_strb[4*w +: 4] = {4{out_mask_q[o_write_q][w]}};
    assign out_pop = wreq_valid && wreq_grant;

    // Command completion and row sequencing.
    logic row_done, cmd_finish;
    assign row_done = state_q == S_RUN && ((dir_in_q && issue && 32'(issue_len) == beats_left_q) ||
                                           (!dir_in_q && fill_last_grant && beats_left_q == 32'd1));
    assign cmd_finish = state_q == S_DRAIN && inflight_q == '0 && f_count_q == '0 && d_count_q == '0 &&
                        o_count_q == '0 && !fill_active_q && cap_mask_q == '0;
    // Trackers of the commands in flight (CONC > 1), in start order (declared above).
    assign can_start = !MC || (int'(tr_count_q) < CONC && (tr_count_q == '0 || tr_dir_q[tr_head_q] == head_in));
    assign tr_head_done = MC && tr_count_q != '0 && tr_all_q[tr_head_q] && tr_pend_q[tr_head_q] == '0;
    assign cmd_done = MC ? tr_head_done : ((state_q == S_IDLE && head_valid && cmd_illegal) || cmd_finish);
    assign q_pop = state_q == S_IDLE && head_valid && can_start;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q <= S_IDLE;
            d_head_q <= '0; d_tail_q <= '0; d_count_q <= '0;
            inflight_q <= '0;
            f_head_q <= '0; f_tail_q <= '0; f_count_q <= '0;
            in_done_q <= '0;
            out_alloc_q <= '0;
            o_fill_q <= '0; o_write_q <= '0; o_count_q <= '0;
            fill_active_q <= 1'b0;
            fill_pending_q <= '0;
            cap_mask_q <= '0;
            cap_entry_q <= '0;
            for (int e = 0; e < OUT_DEPTH; e++) out_remaining_q[e] <= '0;
        end else begin
            unique case (state_q)
                S_IDLE: if (head_valid && !cmd_illegal && can_start) begin
                    cur_trk_q <= tr_tail_q;
                    dir_in_q <= head_in;
                    cur_mask_q <= head_mask;
                    cur_src_q <= head.src;
                    cur_dst_q <= head.dst;
                    rows_left_q <= head.rows;
                    row_bytes_q <= head.row_bytes;
                    sstride_q <= head.sstride;
                    dstride_q <= head.dstride;
                    state_q <= S_ROW;
                end
                S_ROW: begin
                    cur_beat_q <= BAW'(row_l2 >> $clog2(BEAT_BYTES));
                    beats_left_q <= row_beats;
                    l2_word0_q <= row_l2 >> 2;
                    row_words_q <= row_bytes_q >> 2;
                    t_minus_l2_q <= ((row_t - TCDM_BASE) >> 2) - (row_l2 >> 2);
                    state_q <= S_RUN;
                end
                S_RUN: begin
                    if (issue) begin
                        cur_beat_q <= cur_beat_q + BAW'(issue_len);
                        beats_left_q <= beats_left_q - 32'(issue_len);
                    end
                    if (fill_last_grant) begin
                        cur_beat_q <= cur_beat_q + 1'b1;
                        beats_left_q <= beats_left_q - 32'd1;
                    end
                    if (row_done) begin
                        cur_src_q <= cur_src_q + sstride_q;
                        cur_dst_q <= cur_dst_q + dstride_q;
                        rows_left_q <= rows_left_q - 32'd1;
                        state_q <= (rows_left_q == 32'd1) ? (MC ? S_IDLE : S_DRAIN) : S_ROW;
                    end
                end
                S_DRAIN: if (cmd_finish) state_q <= S_IDLE;
                default: state_q <= S_IDLE;
            endcase
            // Inbound bookkeeping.
            if (issue) begin
                desc_q[d_tail_q] <= '{beat0: cur_beat_q, l2_word0: l2_word0_q, row_words: row_words_q,
                                     t_minus_l2: t_minus_l2_q, cmask: cur_mask_q, trk: cur_trk_q};
                d_tail_q <= (int'(d_tail_q) == L2_OUTSTANDING - 1) ? '0 : d_tail_q + 1'b1;
            end
            if (rrsp_valid && rrsp_last) d_head_q <= (int'(d_head_q) == L2_OUTSTANDING - 1) ? '0 : d_head_q + 1'b1;
            d_count_q <= d_count_q + DC_W'(issue) - DC_W'(rrsp_valid && rrsp_last);
            inflight_q <= inflight_q + (issue ? IF_W'(issue_len) : '0) - IF_W'(rrsp_valid);
            if (in_push) begin
                fifo_data_q[f_tail_q] <= rrsp_data;
                fifo_mask_q[f_tail_q] <= ret_mask;
                fifo_tword_q[f_tail_q] <= TW'(rd.t_minus_l2 + ret_wb);
                fifo_cmask_q[f_tail_q] <= rd.cmask;
                fifo_trk_q[f_tail_q] <= rd.trk;
                f_tail_q <= (int'(f_tail_q) == FIFO - 1) ? '0 : f_tail_q + 1'b1;
            end
            if (in_pop) begin
                f_head_q <= (int'(f_head_q) == FIFO - 1) ? '0 : f_head_q + 1'b1;
                in_done_q <= '0;
            end else if (f_count_q != '0) begin
                for (int w = 0; w < LANES; w++) in_done_q[w] <= in_done_q[w] | (t_grant_rg[w] & in_left[w]);
            end
            f_count_q <= f_count_q + FC_W'(in_push) - FC_W'(in_pop);
            // Outbound bookkeeping.
            cap_mask_q <= (fill_active_q && f_count_q == '0) ? (t_grant & t_valid) : '0;
            cap_entry_q <= o_fill_q;
            if (fill_start) begin
                out_beat_q[o_fill_q] <= cur_beat_q;
                out_mask_q[o_fill_q] <= fill_mask;
                out_remaining_q[o_fill_q] <= fill_mask;
                out_alloc_q[o_fill_q] <= 1'b1;
                out_trk_q[o_fill_q] <= cur_trk_q;
                fill_pending_q <= fill_mask;
                fill_tword_q <= TW'(t_minus_l2_q + fill_wb);
                fill_active_q <= fill_mask != '0;
                if (fill_mask == '0) begin
                    // A beat without valid words cannot occur (every beat of a row holds a word of it).
                    out_alloc_q[o_fill_q] <= 1'b0;
                end
            end else if (fill_active_q && f_count_q == '0) begin
                fill_pending_q <= fill_pending_q & ~t_grant;
                if (fill_last_grant) begin
                    fill_active_q <= 1'b0;
                    o_fill_q <= (int'(o_fill_q) == OUT_DEPTH - 1) ? '0 : o_fill_q + 1'b1;
                end
            end
            for (int w = 0; w < LANES; w++)
                if (cap_mask_q[w]) begin
                    out_data_q[cap_entry_q][32*w +: 32] <= t_rdata[w];
                    out_remaining_q[cap_entry_q][w] <= 1'b0;
                end
            if (out_pop) begin
                out_alloc_q[o_write_q] <= 1'b0;
                o_write_q <= (int'(o_write_q) == OUT_DEPTH - 1) ? '0 : o_write_q + 1'b1;
            end
            o_count_q <= o_count_q + OC_W'(fill_start) - OC_W'(out_pop);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tr_head_q <= '0;
            tr_tail_q <= '0;
            tr_count_q <= '0;
            for (int k = 0; k < CQ; k++) tr_pend_q[k] <= '0;
        end else if (MC) begin
            for (int k = 0; k < CQ; k++) begin
                logic [PEND_W-1:0] p;
                p = tr_pend_q[k];
                if (K_W'(k) == cur_trk_q && issue) p = p + PEND_W'(issue_len);
                if (K_W'(k) == cur_trk_q && fill_start && fill_mask != '0) p = p + PEND_W'(1);
                if (in_pop && fifo_trk_q[f_head_q] == K_W'(k)) p = p - PEND_W'(1);
                if (out_pop && out_trk_q[o_write_q] == K_W'(k)) p = p - PEND_W'(1);
                tr_pend_q[k] <= p;
            end
            if (q_pop) begin
                tr_dir_q[tr_tail_q] <= head_in;
                tr_ill_q[tr_tail_q] <= cmd_illegal;
                tr_all_q[tr_tail_q] <= cmd_illegal;   // an illegal command transfers nothing
                tr_tail_q <= (int'(tr_tail_q) == CQ - 1) ? '0 : tr_tail_q + 1'b1;
            end
            if (row_done && rows_left_q == 32'd1) tr_all_q[cur_trk_q] <= 1'b1;
            if (tr_head_done) tr_head_q <= (int'(tr_head_q) == CQ - 1) ? '0 : tr_head_q + 1'b1;
            tr_count_q <= tr_count_q + KC_W'(q_pop) - KC_W'(tr_head_done);
        end
    end

`ifndef SYNTHESIS
    initial begin
        if (CONC < 1) $fatal(1, "Common_tcdmDma: CONC must be at least 1");
        if ((TCDM_WORDS & (TCDM_WORDS - 1)) != 0 || (TCDM_BASE & (TCDM_BYTES - 1)) != 0)
            $fatal(1, "Common_tcdmDma: TCDM_WORDS must be a power of two and TCDM_BASE aligned to the aperture");
        if ((LANES & (LANES - 1)) != 0 || QUEUE < 1 || BURST < 1 || FIFO < 2 || OUT_DEPTH < 2)
            $fatal(1, "Common_tcdmDma: LANES a power of two, QUEUE/BURST >= 1, FIFO >= 2, OUT_DEPTH >= 2");
    end
    always_ff @(posedge clk or negedge rst_n) if (rst_n) begin
        if (rrsp_valid && d_count_q == '0) $fatal(1, "Common_tcdmDma: external data without a request");
        if (rrsp_valid && int'(f_count_q) == FIFO) $fatal(1, "Common_tcdmDma: beat buffer overflow");
        if (t_rvalid != cap_mask_q) $fatal(1, "Common_tcdmDma: TCDM read data do not match the granted lanes");
        if (MC && in_pop && tr_pend_q[fifo_trk_q[f_head_q]] == '0)
            $fatal(1, "Common_tcdmDma: a written beat without an outstanding beat of its command");
        if (MC && out_pop && tr_pend_q[out_trk_q[o_write_q]] == '0)
            $fatal(1, "Common_tcdmDma: a written beat without an outstanding beat of its command");
        if (MC && (in_pop || out_pop) && tr_count_q == '0)
            $fatal(1, "Common_tcdmDma: a written beat without a command in flight");
        if (MC && f_count_q != '0 && fill_active_q)
            $fatal(1, "Common_tcdmDma: inbound and outbound commands in flight together");
        for (int i = 0; i < SRC; i++)
            if (reg_valid[i] && reg_off[i][1:0] != 2'b00) $fatal(1, "Common_tcdmDma: register access not word aligned");
    end
`endif
endmodule

// Counter set dma_overlap (names, units and meanings: rtl-common/measure/counter_sets.hpp): a core's
// FP32 FMA-family lane operations and admitted instructions against the busy flag of its scratchpad
// organization's DMA engine (Common_tcdmDma busy). Every core with DSIDE = 3 instantiates it with its own
// events of the cycle; the counters are for measurement only (MEASURE_ENABLE; 0 and set 0 without it).
module Common_dmaOverlapCounters #(
    parameter bit MEASURE_ENABLE = 1'b0,
    parameter int FMA_W = 4,                  // width of fma_ops
    parameter int INSN_W = 2                  // width of instructions
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              dma_busy,       // the DMA engine is busy this cycle
    input  logic [FMA_W-1:0]  fma_ops,        // FP32 FMA-family lane operations launched this cycle
    input  logic [INSN_W-1:0] instructions,   // instructions admitted this cycle
    output logic [32*5-1:0]   measure,
    output logic [7:0]        measure_set
);
    if (MEASURE_ENABLE) begin : g_measure
        localparam logic [7:0] MEASURE_SET = 8'd5;
        localparam int unsigned M_FP32_FMA_ISSUES = 0, M_FP32_FMA_CYCLES = 1, M_DMA_FMA_ISSUES = 2,
            M_DMA_FMA_CYCLES = 3, M_ISSUED_INSTRUCTIONS = 4;
        localparam int unsigned M_WORDS = 5;
        logic [31:0] counters [0:M_WORDS-1];
        for (genvar k = 0; k < M_WORDS; k++) begin : g_out
            assign measure[k*32 +: 32] = counters[k];
        end
        assign measure_set = MEASURE_SET;
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                for (int k = 0; k < M_WORDS; k++) counters[k] <= '0;
            end else begin
                counters[M_FP32_FMA_ISSUES] <= counters[M_FP32_FMA_ISSUES] + 32'(fma_ops);
                counters[M_FP32_FMA_CYCLES] <= counters[M_FP32_FMA_CYCLES] + 32'(fma_ops != '0);
                counters[M_DMA_FMA_ISSUES] <= counters[M_DMA_FMA_ISSUES] + (dma_busy ? 32'(fma_ops) : 32'd0);
                counters[M_DMA_FMA_CYCLES] <= counters[M_DMA_FMA_CYCLES] + 32'(dma_busy && fma_ops != '0);
                counters[M_ISSUED_INSTRUCTIONS] <= counters[M_ISSUED_INSTRUCTIONS] + 32'(instructions);
            end
        end
    end else begin : g_no_measure
        assign measure = '0;
        assign measure_set = '0;
        /* verilator lint_off UNUSEDSIGNAL */
        logic unused_events;
        assign unused_events = ^{clk, rst_n, dma_busy, fma_ops, instructions};
        /* verilator lint_on UNUSEDSIGNAL */
    end
endmodule
/* verilator lint_on DECLFILENAME */
