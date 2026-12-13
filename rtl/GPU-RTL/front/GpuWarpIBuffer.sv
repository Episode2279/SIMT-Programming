/* verilator lint_off DECLFILENAME */

// Per-warp instruction buffers behind a pipelined, FETCH_WIDTH-wide fetch.
//
// Fetch follows the Carillon front end: one request per cycle reads a window
// of FETCH_WIDTH consecutive instructions starting at a warp's fetch PC, and a
// warp has at most one request in flight, so every window is classified
// before that warp's next request is formed. A stream starts at the PC group
// offered by the scheduler. Window slots are buffered up to and including the
// first instruction that ends the stream or redirects it:
//   * stop (stream ends): JALR, ECALL/EBREAK, barrier, block collectives;
//   * redirect (static prediction): JAL, and backward branches predicted taken;
//     forward branches are predicted not taken and the window continues.
// The external path is a registered address stage plus a tag stage for the
// synchronous BRAM data.
//
// The output register holds a copy of one warp's buffer head; entries leave a
// buffer only when they execute. The issue mask is recomputed from lane PCs,
// so lanes that reach the head PC join it, halted or blocked lanes drop out,
// and lanes a prediction did not match simply stay behind. A head that no live
// lane holds (stale stream or a branch no lane followed) is flushed and the
// scheduler restarts the warp from its lane PCs. While a warp is diverged, a
// predicted branch or JAL ends the stream when it executes, so lanes left
// behind are regrouped at every control instruction, as without prediction.
// Bypass: the first slot of a window that arrives for an empty buffer is
// offered for issue on the same edge it is buffered.
//
// Timing structure. The pops (i_pop, i_pop2, i_pop3) arrive late in the cycle, so the head each stream will
// have after this cycle is not read from the buffer behind them: the candidates (the registered
// head, the entry after it, the first slot of the arriving window), their memory classification and
// the lanes at their PCs are formed from registered state, and the pops only select among them.
// The registered copy of each stream's head (head_*_q, valid while the stream has buffered entries)
// also feeds the memory offer directly. The buffer storage is written whenever a window arrives for
// an open stream; a window the stream does not accept (it is flushed in that cycle) lands in free
// slots, because only tail/count make entries valid.
//
// FREP (frep.o/frep.i, docs/ssr_frep.md section 5.3): FREP ends the stream, so nothing past it is buffered
// before it executes. The core keeps each stream's loop state (execute side); a stream start copies it
// into the buffer's fetch-side state (fetch_lp_*), which also resynchronizes the buffer after a flush.
// While the copy is active, a window slot inside the body [start, end] is rewritten before it is
// buffered: an instruction that may not be in a body (Gpu_types::gpu_frep_body_insn) becomes the
// illegal word 0, the others get the stagger (Gpu_types::gpu_frep_stagger) of the current iteration.
// frep.o redirects the slot at end to start while iterations remain; frep.i redirects each body slot to
// itself while its repetitions remain. The body has no control flow, so these redirects are exact. Every
// iteration is fetched, decoded and collected again. 0: custom-1 is an ordinary (illegal) word.
//
// FETCH_HANDSHAKE (instruction cache, rtl-common/icache fetch-port protocol): the A-stage request
// (o_fetch_valid, o_fetch_addr, o_fetch_warp) waits for i_fetch_ready; while it waits, A holds it and no
// new request launches; the window arrives at B one cycle after acceptance. 0: the ideal instruction
// memory (always ready, unchanged). FETCH_ALIGN: a window starts at the 4*FETCH_WIDTH-byte boundary at
// or below the fetch PC, and the slots below the PC are dropped, so a window never spans two lines of
// 4*FETCH_WIDTH bytes or more (only the first window after a redirect is shorter). 0: the window starts
// at the PC (unchanged).
module Gpu_warpIBuffer #(
    parameter int unsigned LANES          = 4,
    parameter int unsigned WARPS          = 1,
    parameter int unsigned WARP_W         = (WARPS > 1) ? $clog2(WARPS) : 1,
    parameter int unsigned INSN_ADDR      = 16,
    parameter int unsigned INSN_MEM_DEPTH = 16384,
    parameter bit          EXTERNAL_MEM   = 1'b0,
    parameter string       INSN_FILEPATH  = "",
    parameter int unsigned READ_REG_ADDR  = 5,
    parameter int unsigned DEPTH          = 8,
    parameter int unsigned FETCH_WIDTH    = 4,
    parameter bit          FETCH_HANDSHAKE = 1'b0,
    parameter bit          FETCH_ALIGN    = 1'b0,
    // FLD/FSD are legal memory instructions (the core has FP64).
    parameter bit MEMORY_FP64 = 1'b0,
    parameter bit FREP = 1'b0
) (
    input  logic                         i_clk,
    input  logic                         i_rst,
    input  logic                         i_imem_we,
    input  logic [INSN_ADDR-1:0]         i_imem_waddr,
    input  logic [31:0]                  i_imem_wdata,
    input  logic                         i_start_valid,
    output logic                         o_start_ready,
    input  logic [INSN_ADDR-1:0]         i_start_pc,
    input  logic [WARP_W-1:0]            i_start_warp,
    output logic [WARPS-1:0]             o_warp_busy,
    // Measurement only (zero in synthesis): the PC of each warp's buffer head, i.e. of the entry
    // that a pop of that warp retires.
    output logic [WARPS*INSN_ADDR-1:0]   o_dbg_head_pc,
    input  logic [WARPS*LANES*INSN_ADDR-1:0] i_lane_pc,
    input  logic [WARPS*LANES-1:0]       i_lane_valid,
    output logic                         o_rsp_valid,
    input  logic                         i_rsp_ready,
    output logic [INSN_ADDR-1:0]         o_rsp_pc,
    output logic [31:0]                  o_rsp_instr,
    output logic [LANES-1:0]             o_rsp_mask,
    output logic [WARP_W-1:0]            o_rsp_warp,
    output logic [(1<<READ_REG_ADDR)-1:0] o_rsp_rs1_select,
    output logic [(1<<READ_REG_ADDR)-1:0] o_rsp_rs2_select,
    // The output register after this cycle (valid, warp, word): the head offered in the next cycle, for a
    // synchronous register-file read addressed one cycle ahead.
    output logic                         o_next_rsp_valid,
    output logic [WARP_W-1:0]            o_next_rsp_warp,
    output logic [31:0]                  o_next_rsp_instr,
    // The memory offer of the next cycle as the round-robin below would form it from the registers after this
    // edge (a prediction: it takes the lanes the pops of this cycle bring to a head, not later lane changes),
    // so that a synchronous register-file read can be addressed one cycle ahead for it.
    output logic                         o_next_rsp2_valid,
    output logic [WARP_W-1:0]            o_next_rsp2_warp,
    output logic [31:0]                  o_next_rsp2_instr,
    output logic [LANES-1:0]             o_next_rsp2_mask,
    // Memory instructions leave only here, for the memory admission unit;
    // the primary output never presents one.
    output logic                         o_rsp2_valid,
    input  logic                         i_rsp2_ready,
    output logic [INSN_ADDR-1:0]         o_rsp2_pc,
    output logic [31:0]                  o_rsp2_instr,
    output logic [LANES-1:0]             o_rsp2_mask,
    output logic [WARP_W-1:0]            o_rsp2_warp,
    // The same offer per stream, for evaluation beside the selection: the selected stream (one-hot;
    // set even if no lane is at its head, when o_rsp2_valid is 0), every stream's head word and the
    // lanes at its PC. Registered state only.
    output logic [WARPS-1:0]             o_rsp2_select,
    output logic [WARPS*32-1:0]          o_head_instr,
    output logic [WARPS*LANES-1:0]       o_head_lanes,
    // pop retires the head of i_pop_warp (executed with i_pop_mask); collect
    // parks the offered head in the RF collector; uncollect returns it.
    input  logic                         i_pop,
    input  logic [WARP_W-1:0]            i_pop_warp,
    input  logic [LANES-1:0]             i_pop_mask,
    // Second pop in the same cycle (the memory admission unit's finished instruction); never a branch.
    input  logic                         i_pop2,
    input  logic [WARP_W-1:0]            i_pop2_warp,
    input  logic [LANES-1:0]             i_pop2_mask,
    // Third pop: the offered head leaves when its RF command is accepted (pipelined FP32 arithmetic, whose
    // replay comes from the collector); never a branch, never the stream of i_pop or i_pop2.
    input  logic                         i_pop3,
    input  logic [WARP_W-1:0]            i_pop3_warp,
    input  logic [LANES-1:0]             i_pop3_mask,
    input  logic                         i_collect,
    input  logic                         i_uncollect,
    input  logic [WARP_W-1:0]            i_uncollect_warp,
    output logic [FETCH_WIDTH*(INSN_ADDR-2)-1:0] o_ext_imem_raddr,
    input  logic [FETCH_WIDTH*32-1:0]    i_ext_imem_rdata,
    // Fetch request of the A stage (byte address of the window, requesting stream) and its acceptance
    // (FETCH_HANDSHAKE; ignored otherwise).
    output logic                         o_fetch_valid,
    output logic [INSN_ADDR-1:0]         o_fetch_addr,
    output logic [WARP_W-1:0]            o_fetch_warp,
    input  logic                         i_fetch_ready,
    // FREP: the core's execute-side loop state of every stream (copied at a stream start), and the
    // loop constants (body bounds, mode, repeat value x[rs1], stagger field instr[31:25]).
    input  logic [WARPS-1:0]             i_lp_active,
    input  logic [WARPS-1:0]             i_lp_inner,
    input  logic [WARPS*INSN_ADDR-1:0]   i_lp_start,
    input  logic [WARPS*INSN_ADDR-1:0]   i_lp_end,
    input  logic [WARPS*32-1:0]          i_lp_rep,
    input  logic [WARPS*32-1:0]          i_lp_rem,
    input  logic [WARPS*7-1:0]           i_lp_stagger,
    input  logic [WARPS*3-1:0]           i_lp_scount
);
    localparam int unsigned LOCAL_DEPTH = EXTERNAL_MEM ? 1 : INSN_MEM_DEPTH;
    localparam int unsigned IMEM_INDEX_W =
        (LOCAL_DEPTH > 1) ? $clog2(LOCAL_DEPTH) : 1;
    localparam int unsigned PTR_W = (DEPTH > 1) ? $clog2(DEPTH) : 1;
    localparam int unsigned COUNT_W = $clog2(DEPTH + 1);
    localparam int unsigned SLOT_W = $clog2(FETCH_WIDTH + 1);
    localparam int unsigned WIN_OFF_W = (FETCH_WIDTH > 1) ? $clog2(FETCH_WIDTH) : 1;
    localparam int READ_REG_COUNT = 1 << READ_REG_ADDR;

    logic [31:0] imem [0:LOCAL_DEPTH-1];

    // Buffer storage is not reset: occupancy is tracked by head/tail/count.
    logic [INSN_ADDR-1:0] buf_pc_q [0:WARPS-1][0:DEPTH-1];
    logic [31:0] buf_instr_q [0:WARPS-1][0:DEPTH-1];
    logic [PTR_W-1:0] head_q [0:WARPS-1];
    logic [PTR_W-1:0] tail_q [0:WARPS-1];
    logic [COUNT_W-1:0] count_q [0:WARPS-1];
    logic [INSN_ADDR-1:0] next_pc_q [0:WARPS-1];
    // Copy of each stream's buffer head and its memory classification (valid while count_q != 0).
    logic [INSN_ADDR-1:0] head_pc_q [0:WARPS-1];
    logic [31:0] head_instr_q [0:WARPS-1];
    logic [WARPS-1:0] head_mem_q;
    logic [WARPS-1:0] active_q, stopped_q, collected_q;

    // Fetch pipe: A holds the window base; B tags the external BRAM data.
    logic a_valid_q, b_valid_q;
    logic [WARP_W-1:0] a_warp_q, b_warp_q;
    logic [INSN_ADDR-1:0] a_pc_q, b_pc_q;
    logic [WARP_W-1:0] fetch_rr_q, issue_rr_q;

    logic arrive_valid, arrive_stop;
    logic [WARP_W-1:0] arrive_warp;
    logic [INSN_ADDR-1:0] arrive_pc, arrive_next_pc;
    // arrive_instr: the fetched words; arrive_word: the words buffered (FREP: body slots rewritten).
    logic [31:0] arrive_instr [0:FETCH_WIDTH-1];
    logic [31:0] arrive_word [0:FETCH_WIDTH-1];
    // FREP fetch-side loop state per stream (active, iterations or repetitions left, stagger count)
    // and its value after the arriving window.
    logic [WARPS-1:0] fetch_lp_active_q;
    logic [31:0] fetch_lp_rem_q [0:WARPS-1];
    logic [2:0] fetch_lp_scount_q [0:WARPS-1];
    logic arrive_lp_active;
    logic [31:0] arrive_lp_rem;
    logic [2:0] arrive_lp_scount;
    // Simulation statistics of the window: body slots fetched again (iteration or repetition >= 1)
    // and loop redirects.
    logic [SLOT_W-1:0] arrive_lp_replayed;
    logic arrive_lp_redirect;
    logic [SLOT_W-1:0] arrive_count;
    logic [WARPS-1:0] arrive_open, arrive_accept;
    logic [WARPS-1:0] busy, inflight;
    logic launch, launch_start;
    // FETCH_HANDSHAKE: the A-stage request waits for the instruction cache.
    logic fetch_stall;
    // FETCH_ALIGN: slots of the window below the PC, the slots the window delivers, and its base.
    logic [WIN_OFF_W-1:0] arrive_off;
    logic [SLOT_W-1:0] arrive_avail;
    logic [INSN_ADDR-1:0] fetch_base;
    logic [WARP_W-1:0] launch_warp;
    logic [INSN_ADDR-1:0] launch_pc;

    logic rsp_valid_q;
    logic [WARP_W-1:0] rsp_warp_q;
    logic [INSN_ADDR-1:0] rsp_pc_q;
    logic [31:0] rsp_instr_q;
    logic [LANES-1:0] rsp_mask_q;
    logic [READ_REG_COUNT-1:0] rsp_rs1_select_q, rsp_rs2_select_q;

    logic issue_free, issue_found, issue_present, issue_flush;
    logic issue2_found, issue2_present;
    logic [WARPS-1:0] issue2_sel;
    logic [WARP_W-1:0] issue2_warp, issue2_rr_q;
    logic [INSN_ADDR-1:0] issue2_pc;
    logic [31:0] issue2_instr;
    logic [LANES-1:0] issue2_mask;
    logic [WARPS-1:0] head_memory;
    // Per stream: a window arrives for the open stream (registered state only); no buffered entry is
    // left after this cycle's pop; the head after this cycle (nh_*: PC, word, memory classification,
    // lanes that will be at its PC); the lanes now at the PC of the head, of the entry after it and of
    // the arriving window.
    logic [WARPS-1:0] arrive_write, empty_next, nh_mem;
    // Some lane is at the PC of the head, of the entry after it, of the arriving window; some lane will
    // be at the next head; the stream may issue its next head; the stream chosen for issue (one-hot)
    // and whether it is flushed instead (no lane at its head).
    logic [WARPS-1:0] any_head, any_second, any_arrive, nh_any, issue_ok, issue_sel, issue_flush_w;
    logic [INSN_ADDR-1:0] nh_pc [0:WARPS-1];
    logic [31:0] nh_instr [0:WARPS-1];
    logic [LANES-1:0] nh_lanes [0:WARPS-1];
    logic [LANES-1:0] at_head [0:WARPS-1];
    logic [LANES-1:0] at_second [0:WARPS-1];
    logic [LANES-1:0] at_arrive [0:WARPS-1];
    logic [WARP_W-1:0] issue_warp;
    logic [WARPS-1:0] pop_w, pop_branch, diverged_end, collected_next;
    logic [WARPS-1:0] buffered_ok, bypass_ok;
    logic [PTR_W-1:0] head_next [0:WARPS-1];
    logic [INSN_ADDR-1:0] issue_pc;
    logic [31:0] issue_instr;
    logic [LANES-1:0] issue_mask;

    function automatic logic [READ_REG_COUNT-1:0] read_select(input logic [4:0] address);
        for (int r=0; r<READ_REG_COUNT; r++)
            read_select[r] = (READ_REG_ADDR'(address) == READ_REG_ADDR'(r));
    endfunction

    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic is_branch(input logic [31:0] instr);
        is_branch = (instr[6:0] == 7'b1100011);
    endfunction

    function automatic logic is_jal(input logic [31:0] instr);
        is_jal = (instr[6:0] == 7'b1101111);
    endfunction

    // The successor PC or the participating lanes are unknown at fetch.
    function automatic logic ends_stream(input logic [31:0] instr);
        case (instr[6:0])
            7'b1100111: ends_stream = 1'b1;
            7'b1110011: ends_stream = (instr[14:12] == 3'b000);
            7'b0001011: ends_stream = 1'b1;
            7'b1010011: ends_stream = (instr[31:25] == 7'b1111011) ||
                                      (instr[31:25] == 7'b1111100);
            7'b0101011: ends_stream = FREP;
            default:    ends_stream = 1'b0;
        endcase
    endfunction

    function automatic logic [INSN_ADDR-1:0] branch_offset(input logic [31:0] instr);
        branch_offset = INSN_ADDR'({{20{instr[31]}}, instr[7], instr[30:25], instr[11:8], 1'b0});
    endfunction

    function automatic logic [INSN_ADDR-1:0] jal_offset(input logic [31:0] instr);
        jal_offset = INSN_ADDR'({{12{instr[31]}}, instr[19:12], instr[20], instr[30:21], 1'b0});
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    function automatic logic [PTR_W-1:0] ptr_add(input logic [PTR_W-1:0] ptr, input int amount);
        int sum;
        sum = int'(ptr) + amount;
        if (sum >= DEPTH) sum -= DEPTH;
        ptr_add = PTR_W'(sum);
    endfunction

    initial begin
        if ((DEPTH < 2) || (FETCH_WIDTH < 1) || (DEPTH < FETCH_WIDTH))
            $fatal(1, "Gpu_warpIBuffer requires DEPTH >= max(2, FETCH_WIDTH)");
        if ((FETCH_HANDSHAKE || FETCH_ALIGN) && !EXTERNAL_MEM)
            $fatal(1, "Gpu_warpIBuffer FETCH_HANDSHAKE and FETCH_ALIGN need the external instruction port");
        if (FETCH_ALIGN && (FETCH_WIDTH & (FETCH_WIDTH - 1)) != 0)
            $fatal(1, "Gpu_warpIBuffer FETCH_ALIGN needs a power-of-two FETCH_WIDTH");
        for (int idx = 0; idx < LOCAL_DEPTH; idx++) begin
            imem[idx] = 32'b0;
        end
        if (!EXTERNAL_MEM && (INSN_FILEPATH != "")) begin
            $readmemh(INSN_FILEPATH, imem);
        end
    end

    // Arriving window and its classification.
    always_comb begin
        logic found;
        logic [INSN_ADDR-1:0] slot_pc;
        found = 1'b0;
        slot_pc = '0;
        arrive_valid = EXTERNAL_MEM ? b_valid_q : a_valid_q;
        arrive_warp  = EXTERNAL_MEM ? b_warp_q : a_warp_q;
        arrive_pc    = EXTERNAL_MEM ? b_pc_q : a_pc_q;
        // FETCH_ALIGN: the window started arrive_off slots below the PC; slot k is window word k + off.
        arrive_off = FETCH_ALIGN ? arrive_pc[WIN_OFF_W+1:2] : '0;
        arrive_avail = SLOT_W'(FETCH_WIDTH - int'(arrive_off));
        for (int slot = 0; slot < FETCH_WIDTH; slot++) begin
            slot_pc = arrive_pc + INSN_ADDR'(4 * slot);
            arrive_instr[slot] = 32'b0;
            if (EXTERNAL_MEM) begin
                if (slot + int'(arrive_off) < FETCH_WIDTH)
                    arrive_instr[slot] = i_ext_imem_rdata[(slot + int'(arrive_off))*32 +: 32];
            end else if (int'(slot_pc[INSN_ADDR-1:2]) < INSN_MEM_DEPTH)
                arrive_instr[slot] = imem[slot_pc[IMEM_INDEX_W+1:2]];
        end
        arrive_count = arrive_avail;
        arrive_stop = 1'b0;
        arrive_next_pc = arrive_pc + INSN_ADDR'(4 * int'(arrive_avail));
        arrive_lp_active = FREP && fetch_lp_active_q[arrive_warp];
        arrive_lp_rem = fetch_lp_rem_q[arrive_warp];
        arrive_lp_scount = fetch_lp_scount_q[arrive_warp];
        arrive_lp_replayed = '0;
        arrive_lp_redirect = 1'b0;
        for (int slot = 0; slot < FETCH_WIDTH; slot++) begin
            logic [INSN_ADDR-1:0] lp_start, lp_end;
            logic [6:0] lp_stagger;
            slot_pc = arrive_pc + INSN_ADDR'(4 * slot);
            arrive_word[slot] = arrive_instr[slot];
            lp_start = i_lp_start[int'(arrive_warp)*INSN_ADDR +: INSN_ADDR];
            lp_end = i_lp_end[int'(arrive_warp)*INSN_ADDR +: INSN_ADDR];
            lp_stagger = i_lp_stagger[int'(arrive_warp)*7 +: 7];
            if (slot >= int'(arrive_avail)) begin
                // Beyond the aligned window (FETCH_ALIGN only).
            end else if (!found && arrive_lp_active && slot_pc >= lp_start && slot_pc <= lp_end) begin
                // FREP body slot: rewritten, and redirected while iterations or repetitions remain.
                arrive_word[slot] = Gpu_types::gpu_frep_body_insn(arrive_instr[slot]) ?
                    Gpu_types::gpu_frep_stagger(arrive_instr[slot], lp_stagger[3:0], arrive_lp_scount) : 32'b0;
                if (arrive_lp_rem != i_lp_rep[int'(arrive_warp)*32 +: 32])
                    arrive_lp_replayed = arrive_lp_replayed + SLOT_W'(1);
                if (arrive_lp_rem != 32'b0 && (i_lp_inner[arrive_warp] || slot_pc == lp_end)) begin
                    found = 1'b1;
                    arrive_count = SLOT_W'(slot + 1);
                    arrive_next_pc = i_lp_inner[arrive_warp] ? slot_pc : lp_start;
                    arrive_lp_redirect = 1'b1;
                    arrive_lp_rem = arrive_lp_rem - 32'd1;
                    arrive_lp_scount = (arrive_lp_scount == lp_stagger[6:4]) ? 3'd0 : arrive_lp_scount + 3'd1;
                end else begin
                    if (i_lp_inner[arrive_warp]) begin
                        arrive_lp_rem = i_lp_rep[int'(arrive_warp)*32 +: 32];
                        arrive_lp_scount = 3'd0;
                    end
                    if (slot_pc == lp_end) arrive_lp_active = 1'b0;
                end
            end else if (!found && ends_stream(arrive_word[slot])) begin
                found = 1'b1;
                arrive_count = SLOT_W'(slot + 1);
                arrive_stop = 1'b1;
            end else if (!found && is_jal(arrive_word[slot])) begin
                found = 1'b1;
                arrive_count = SLOT_W'(slot + 1);
                arrive_next_pc = slot_pc + jal_offset(arrive_word[slot]);
            end else if (!found && is_branch(arrive_word[slot]) &&
                         arrive_word[slot][31]) begin
                found = 1'b1;
                arrive_count = SLOT_W'(slot + 1);
                arrive_next_pc = slot_pc + branch_offset(arrive_word[slot]);
            end
        end
    end

    always_comb begin
        for (int w = 0; w < WARPS; w++) begin
            inflight[w] = (a_valid_q && ((WARPS == 1) || (int'(a_warp_q) == w))) ||
                (EXTERNAL_MEM && b_valid_q && ((WARPS == 1) || (int'(b_warp_q) == w)));
            busy[w] = active_q[w] || inflight[w];
        end
    end

    // Fetch: a stream start from the scheduler first, otherwise round-robin
    // over warps with no request in flight and room for a whole window.
    always_comb begin
        int candidate;
        candidate = 0;
        o_start_ready = !busy[i_start_warp] && !fetch_stall;
        launch = 1'b0;
        launch_start = 1'b0;
        launch_warp = '0;
        launch_pc = '0;
        if (fetch_stall) begin
            // The A stage holds its request until the instruction cache accepts it.
        end else if (i_start_valid && !busy[i_start_warp]) begin
            launch = 1'b1;
            launch_start = 1'b1;
            launch_warp = i_start_warp;
            launch_pc = i_start_pc;
        end else begin
            for (int offset = 0; offset < WARPS; offset++) begin
                candidate = int'(fetch_rr_q) + offset;
                if (candidate >= WARPS) candidate -= WARPS;
                if (!launch && active_q[candidate] && !stopped_q[candidate] &&
                    !inflight[candidate] &&
                    (int'(count_q[candidate]) + FETCH_WIDTH <= DEPTH)) begin
                    launch = 1'b1;
                    launch_warp = WARP_W'(candidate);
                    launch_pc = next_pc_q[candidate];
                end
            end
        end
    end

    // Issue: pick the next head for the output register. A head popped this
    // cycle advances, so one warp can issue on consecutive cycles: lanes that
    // execute a sequential instruction or a JAL reach the next buffered PC.
    // After a branch the warp waits one cycle for its lane PCs.
    // Candidates of each stream's next head, from registered state and the arriving window.
    always_comb begin
        for (int w = 0; w < WARPS; w++) begin
            arrive_write[w] = arrive_valid && ((WARPS == 1) || (int'(arrive_warp) == w)) &&
                active_q[w] && !stopped_q[w];
            for (int lane = 0; lane < LANES; lane++) begin
                at_head[w][lane] = i_lane_valid[w*LANES+lane] &&
                    (i_lane_pc[(w*LANES+lane)*INSN_ADDR +: INSN_ADDR] == head_pc_q[w]);
                at_second[w][lane] = i_lane_valid[w*LANES+lane] &&
                    (i_lane_pc[(w*LANES+lane)*INSN_ADDR +: INSN_ADDR] == buf_pc_q[w][ptr_add(head_q[w], 1)]);
                at_arrive[w][lane] = i_lane_valid[w*LANES+lane] &&
                    (i_lane_pc[(w*LANES+lane)*INSN_ADDR +: INSN_ADDR] == arrive_pc);
            end
            any_head[w] = |at_head[w];
            any_second[w] = |at_second[w];
            any_arrive[w] = |at_arrive[w];
        end
    end

    always_comb begin
        int candidate;
        logic [31:0] popped;
        logic [LANES-1:0] pop_lanes;
        candidate = 0;
        popped = 32'b0;
        pop_lanes = '0;
        issue_free = !rsp_valid_q || i_rsp_ready;
        for (int w = 0; w < WARPS; w++) begin
            popped = head_instr_q[w];
            pop_w[w] = (i_pop && ((WARPS == 1) || (int'(i_pop_warp) == w))) ||
                (i_pop2 && ((WARPS == 1) || (int'(i_pop2_warp) == w))) ||
                (i_pop3 && ((WARPS == 1) || (int'(i_pop3_warp) == w)));
            pop_branch[w] = pop_w[w] && is_branch(popped);
            diverged_end[w] = pop_w[w] && (is_branch(popped) || is_jal(popped)) &&
                ((i_lane_valid[w*LANES +: LANES] & ~i_pop_mask) != '0);
            head_next[w] = pop_w[w] ? ptr_add(head_q[w], 1) : head_q[w];
            collected_next[w] =
                (i_collect && rsp_valid_q && ((WARPS == 1) || (int'(rsp_warp_q) == w))) ||
                (o_rsp2_valid && i_rsp2_ready && int'(o_rsp2_warp) == w) ||
                (collected_q[w] && !pop_w[w] &&
                 !(i_uncollect && ((WARPS == 1) || (int'(i_uncollect_warp) == w))));
            arrive_open[w] = arrive_write[w] && !diverged_end[w];
            empty_next[w] = pop_w[w] ? (int'(count_q[w]) <= 1) : (count_q[w] == '0);
            buffered_ok[w] = active_q[w] && !collected_next[w] && !diverged_end[w] &&
                !pop_branch[w] && !empty_next[w];
            bypass_ok[w] = arrive_open[w] && !collected_next[w] && !pop_w[w] &&
                (count_q[w] == '0);
            // The head after this cycle: the first slot of the arriving window if nothing stays
            // buffered (it is the head only if the window is accepted; otherwise the stream has no
            // head), else the entry after a popped head, else the head. The popped lanes move on to
            // it; a live memory head (some lane at its PC) belongs to the memory admission unit, a
            // stale one (no lane at its PC, e.g. after a taken branch) still takes the primary
            // output, which flushes it.
            if (empty_next[w]) begin
                nh_pc[w] = arrive_pc;
                nh_instr[w] = arrive_word[0];
                nh_mem[w] = Gpu_types::gpu_memory_insn(arrive_word[0], MEMORY_FP64);
                nh_lanes[w] = at_arrive[w];
                nh_any[w] = any_arrive[w];
            end else if (pop_w[w]) begin
                nh_pc[w] = buf_pc_q[w][ptr_add(head_q[w], 1)];
                nh_instr[w] = buf_instr_q[w][ptr_add(head_q[w], 1)];
                nh_mem[w] = Gpu_types::gpu_memory_insn(buf_instr_q[w][ptr_add(head_q[w], 1)], MEMORY_FP64);
                nh_lanes[w] = at_second[w];
                nh_any[w] = any_second[w];
            end else begin
                nh_pc[w] = head_pc_q[w];
                nh_instr[w] = head_instr_q[w];
                nh_mem[w] = head_mem_q[w];
                nh_lanes[w] = at_head[w];
                nh_any[w] = any_head[w];
            end
            pop_lanes = !pop_w[w] ? '0 :
                (i_pop3 && ((WARPS == 1) || (int'(i_pop3_warp) == w))) ? i_pop3_mask :
                ((i_pop2 && ((WARPS == 1) || (int'(i_pop2_warp) == w))) ? i_pop2_mask : i_pop_mask);
            nh_lanes[w] = nh_lanes[w] | pop_lanes;
            if (pop_w[w] && (pop_lanes != '0))
                nh_any[w] = 1'b1;
            head_memory[w] = nh_any[w] && nh_mem[w];
            issue_ok[w] = (buffered_ok[w] || bypass_ok[w]) && !head_memory[w] &&
                !(o_rsp2_valid && i_rsp2_ready && o_rsp2_warp == WARP_W'(w));
        end
        // Round-robin choice. Its consequences are taken per stream from the one-hot choice (flush,
        // window acceptance) instead of from the lanes of the chosen stream after a multiplexer.
        issue_found = 1'b0;
        issue_warp = '0;
        issue_sel = '0;
        for (int offset = 0; offset < WARPS; offset++) begin
            candidate = int'(issue_rr_q) + offset;
            if (candidate >= WARPS) candidate -= WARPS;
            if (!issue_found && issue_ok[candidate]) begin
                issue_found = 1'b1;
                issue_warp = WARP_W'(candidate);
                issue_sel[candidate] = 1'b1;
            end
        end
        issue_pc = '0;
        issue_instr = '0;
        issue_mask = '0;
        for (int w = 0; w < WARPS; w++) begin
            if (issue_sel[w]) begin
                issue_pc = issue_pc | nh_pc[w];
                issue_instr = issue_instr | nh_instr[w];
                issue_mask = issue_mask | nh_lanes[w];
            end
            issue_flush_w[w] = issue_free && issue_sel[w] && !nh_any[w];
            arrive_accept[w] = arrive_open[w] && !issue_flush_w[w];
        end
        issue_present = issue_free && (|(issue_sel & nh_any));
        issue_flush = |issue_flush_w;
    end

    // Select buffered memory heads, round-robin. Acceptance parks the stream until pop2. The offer
    // uses registered state only (no pop of this cycle), so the memory admission unit can start
    // its first beat in the cycle it accepts: a parked (collected) stream is never offered, and
    // the primary output never pops a live memory head (asserted below).
    always_comb begin
        issue2_found=1'b0;issue2_warp='0;issue2_sel='0;
        for(int offset=0;offset<WARPS;offset++)begin
            int w;
            w=int'(issue2_rr_q)+offset;if(w>=WARPS)w-=WARPS;
            if(!issue2_found && active_q[w] && !collected_q[w] &&
               count_q[w]!='0 && !(rsp_valid_q && rsp_warp_q==WARP_W'(w)) && head_mem_q[w])begin
                issue2_found=1'b1;issue2_warp=WARP_W'(w);issue2_sel[w]=1'b1;
            end
        end
        issue2_pc=head_pc_q[issue2_warp];
        issue2_instr=head_instr_q[issue2_warp];
        issue2_mask=at_head[issue2_warp];
        issue2_present=|(issue2_sel & any_head);
    end
    // The next cycle's offer: the same choice on the next state of its inputs (round-robin pointer, open and
    // collected streams, heads and their classification, the output register).
    always_comb begin
        logic found;
        int start, w;
        found = 1'b0;
        start = o_rsp2_valid ? ((int'(o_rsp2_warp) == WARPS - 1) ? 0 : int'(o_rsp2_warp) + 1) : int'(issue2_rr_q);
        o_next_rsp2_valid = 1'b0;
        o_next_rsp2_warp = '0;
        o_next_rsp2_instr = '0;
        o_next_rsp2_mask = '0;
        for (int offset = 0; offset < WARPS; offset++) begin
            w = start + offset;
            if (w >= WARPS) w -= WARPS;
            if (!found && active_q[w] && !diverged_end[w] && !issue_flush_w[w] && !collected_next[w] &&
                (!empty_next[w] || arrive_accept[w]) && nh_mem[w] &&
                !(o_next_rsp_valid && int'(o_next_rsp_warp) == w)) begin
                found = 1'b1;
                o_next_rsp2_valid = nh_any[w];
                o_next_rsp2_warp = WARP_W'(w);
                o_next_rsp2_instr = nh_instr[w];
                o_next_rsp2_mask = nh_lanes[w];
            end
        end
    end
    assign o_rsp2_select=issue2_sel;
    for (genvar w = 0; w < WARPS; w++) begin : g_head_view
        assign o_head_instr[w*32 +: 32] = head_instr_q[w];
        assign o_head_lanes[w*LANES +: LANES] = at_head[w];
    end
    assign o_rsp2_valid=issue2_present;
`ifndef SYNTHESIS
    always_ff @(posedge i_clk)if(i_rst&&o_rsp2_valid)
        assert(!(i_pop&&i_pop_warp==o_rsp2_warp) && !(i_pop2&&i_pop2_warp==o_rsp2_warp) &&
               !(i_pop3&&i_pop3_warp==o_rsp2_warp))
            else $fatal(1,"GPU instruction buffer: offered memory head popped in the same cycle");
`endif
`ifndef SYNTHESIS
    // The head copies follow the buffer, and only a buffered head is popped.
    always_ff @(posedge i_clk) if (i_rst) for (int w = 0; w < WARPS; w++) begin
        if (count_q[w] != '0)
            assert(head_pc_q[w] == buf_pc_q[w][head_q[w]] && head_instr_q[w] == buf_instr_q[w][head_q[w]] &&
                   head_mem_q[w] == Gpu_types::gpu_memory_insn(buf_instr_q[w][head_q[w]], MEMORY_FP64))
                else $fatal(1, "GPU instruction buffer: head copy differs from the buffer head");
        assert(!pop_w[w] || count_q[w] != '0) else $fatal(1, "GPU instruction buffer: pop of an empty stream");
    end
    // A pop at collection takes the offered head: its stream is the output register's, and no other pop
    // retires an entry of that stream in the same cycle.
    always_ff @(posedge i_clk) if (i_rst && i_pop3) begin
        assert(rsp_valid_q && (WARPS == 1 || rsp_warp_q == i_pop3_warp) && i_rsp_ready && !i_collect &&
               !(i_pop && i_pop_warp == i_pop3_warp) && !(i_pop2 && i_pop2_warp == i_pop3_warp))
            else $fatal(1, "GPU instruction buffer: pop at collection of a head that is not offered, or a second pop");
        assert(!is_branch(head_instr_q[i_pop3_warp]) && !is_jal(head_instr_q[i_pop3_warp]))
            else $fatal(1, "GPU instruction buffer: control instruction popped at collection");
    end
`endif
    assign o_rsp2_pc=issue2_pc;
    assign o_rsp2_instr=issue2_instr;
    assign o_rsp2_mask=issue2_mask;
    assign o_rsp2_warp=issue2_warp;

    assign o_warp_busy      = busy;
`ifdef SYNTHESIS
    assign o_dbg_head_pc = '0;
`else
    for (genvar w = 0; w < WARPS; w++) begin : g_dbg_head
        assign o_dbg_head_pc[w*INSN_ADDR +: INSN_ADDR] = head_pc_q[w];
    end
`endif
    assign o_rsp_valid      = rsp_valid_q;
    assign o_rsp_pc         = rsp_pc_q;
    assign o_rsp_instr      = rsp_instr_q;
    assign o_rsp_mask       = rsp_mask_q;
    assign o_rsp_warp       = (WARPS == 1) ? '0 : rsp_warp_q;
    assign o_rsp_rs1_select = rsp_rs1_select_q;
    assign o_rsp_rs2_select = rsp_rs2_select_q;
    // The output register's next state (the update below).
    assign o_next_rsp_valid = issue_present || (rsp_valid_q && !issue_free);
    assign o_next_rsp_warp  = (WARPS == 1) ? '0 : (issue_present ? issue_warp : rsp_warp_q);
    assign o_next_rsp_instr = issue_present ? issue_instr : rsp_instr_q;
    assign fetch_stall = FETCH_HANDSHAKE && a_valid_q && !i_fetch_ready;
    assign fetch_base = FETCH_ALIGN ? (a_pc_q & ~INSN_ADDR'(4 * FETCH_WIDTH - 1)) : a_pc_q;
    assign o_fetch_valid = a_valid_q;
    assign o_fetch_addr = fetch_base;
    assign o_fetch_warp = a_warp_q;
    always_comb begin
        for (int slot = 0; slot < FETCH_WIDTH; slot++)
            o_ext_imem_raddr[slot*(INSN_ADDR-2) +: INSN_ADDR-2] =
                fetch_base[INSN_ADDR-1:2] + (INSN_ADDR-2)'(slot);
    end

    // Storage and head copies are not reset. An unaccepted window is written to free slots only.
    always_ff @(posedge i_clk) begin
        for (int w = 0; w < WARPS; w++) begin
            head_pc_q[w] <= nh_pc[w];
            head_instr_q[w] <= nh_instr[w];
            head_mem_q[w] <= nh_mem[w];
            for (int slot = 0; slot < FETCH_WIDTH; slot++) begin
                if (arrive_write[w] && (slot < int'(arrive_count))) begin
                    buf_pc_q[w][ptr_add(tail_q[w], slot)] <= arrive_pc + INSN_ADDR'(4 * slot);
                    buf_instr_q[w][ptr_add(tail_q[w], slot)] <= arrive_word[slot];
                end
            end
        end
    end

    // Conventional process: the local memory also has an initialization owner.
    always @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            a_valid_q <= 1'b0;
            b_valid_q <= 1'b0;
            a_warp_q <= '0;
            b_warp_q <= '0;
            a_pc_q <= '0;
            b_pc_q <= '0;
            fetch_rr_q <= '0;
            issue_rr_q <= '0;
            issue2_rr_q <= '0;
            active_q <= '0;
            stopped_q <= '0;
            collected_q <= '0;
            for (int w = 0; w < WARPS; w++) begin
                head_q[w] <= '0;
                tail_q[w] <= '0;
                count_q[w] <= '0;
                next_pc_q[w] <= '0;
                fetch_lp_rem_q[w] <= '0;
                fetch_lp_scount_q[w] <= '0;
            end
            fetch_lp_active_q <= '0;
            rsp_valid_q <= 1'b0;
            rsp_warp_q <= '0;
            rsp_pc_q <= '0;
            rsp_instr_q <= 32'b0;
            rsp_mask_q <= '0;
            rsp_rs1_select_q <= read_select(5'b0);
            rsp_rs2_select_q <= read_select(5'b0);
            if (!EXTERNAL_MEM && i_imem_we &&
                (int'(i_imem_waddr) < INSN_MEM_DEPTH)) begin
                imem[i_imem_waddr[IMEM_INDEX_W-1:0]] <= i_imem_wdata;
            end
        end else begin
            // Move past the offered stream whether or not it was taken: an offer the memory
            // admission unit refuses (its first beat cannot start yet) must not block the others.
            if(o_rsp2_valid)
                issue2_rr_q <= int'(o_rsp2_warp)==WARPS-1 ? '0 : o_rsp2_warp+WARP_W'(1);
            if (!EXTERNAL_MEM && i_imem_we &&
                (int'(i_imem_waddr) < INSN_MEM_DEPTH)) begin
                imem[i_imem_waddr[IMEM_INDEX_W-1:0]] <= i_imem_wdata;
            end

            if (!fetch_stall) begin
                a_valid_q <= launch;
                a_warp_q <= launch_warp;
                a_pc_q <= launch_pc;
            end
            b_valid_q <= EXTERNAL_MEM && a_valid_q && !fetch_stall;
            b_warp_q <= a_warp_q;
            b_pc_q <= a_pc_q;
            if (launch && !launch_start)
                fetch_rr_q <= ((WARPS == 1) || (int'(launch_warp) == WARPS - 1))
                    ? '0 : launch_warp + WARP_W'(1);

            for (int w = 0; w < WARPS; w++) begin
                logic start, flush;
                start = launch && launch_start && ((WARPS == 1) || (int'(launch_warp) == w));
                flush = diverged_end[w] || issue_flush_w[w];
                if (arrive_accept[w])
                    next_pc_q[w] <= arrive_next_pc;
                // FREP: a stream start copies the execute-side loop state (the buffer is empty and no
                // instruction of the stream is outstanding); an accepted window advances the copy.
                if (FREP && start) begin
                    fetch_lp_active_q[w] <= i_lp_active[w];
                    fetch_lp_rem_q[w] <= i_lp_rem[w*32 +: 32];
                    fetch_lp_scount_q[w] <= i_lp_scount[w*3 +: 3];
                end else if (FREP && arrive_accept[w]) begin
                    fetch_lp_active_q[w] <= arrive_lp_active;
                    fetch_lp_rem_q[w] <= arrive_lp_rem;
                    fetch_lp_scount_q[w] <= arrive_lp_scount;
                end
                if (flush) begin
                    active_q[w] <= 1'b0;
                    stopped_q[w] <= 1'b0;
                    collected_q[w] <= 1'b0;
                    head_q[w] <= '0;
                    tail_q[w] <= '0;
                    count_q[w] <= '0;
                end else begin
                    collected_q[w] <= collected_next[w];
                    head_q[w] <= head_next[w];
                    if (arrive_accept[w]) tail_q[w] <= ptr_add(tail_q[w], int'(arrive_count));
                    count_q[w] <= count_q[w] +
                        (arrive_accept[w] ? COUNT_W'(arrive_count) : '0) -
                        (pop_w[w] ? COUNT_W'(1) : '0);
                    if (start) begin
                        active_q[w] <= 1'b1;
                        stopped_q[w] <= 1'b0;
                    end else if (pop_w[w] && stopped_q[w] && (int'(count_q[w]) == 1)) begin
                        // The stop instruction is always the last buffered entry.
                        active_q[w] <= 1'b0;
                        stopped_q[w] <= 1'b0;
                    end else if (arrive_accept[w] && arrive_stop) begin
                        stopped_q[w] <= 1'b1;
                    end
                end
            end

            if (issue_present) begin
                rsp_valid_q <= 1'b1;
                rsp_warp_q <= issue_warp;
                rsp_pc_q <= issue_pc;
                rsp_instr_q <= issue_instr;
                rsp_mask_q <= issue_mask;
                rsp_rs1_select_q <= read_select(issue_instr[19:15]);
                rsp_rs2_select_q <= read_select(issue_instr[24:20]);
                issue_rr_q <= ((WARPS == 1) || (int'(issue_warp) == WARPS - 1))
                    ? '0 : issue_warp + WARP_W'(1);
            end else if (issue_free) begin
                rsp_valid_q <= 1'b0;
            end
        end
    end
`ifndef SYNTHESIS
    // Instruction-fetch trace for the I-side DSE (memory icache-dse-20261106; simulation only).
    // +FETCH_TRACE prints one line per new fetch request: cycle (the harness's cycle count),
    // fetch unit, thread or warp, byte address and bytes requested. No effect otherwise.
    bit fetch_trace_on = $test$plusargs("FETCH_TRACE");
    int unsigned fetch_trace_cycle = 1;
    always_ff @(posedge i_clk) if (i_rst) begin
        fetch_trace_cycle <= fetch_trace_cycle + 1;
        // a_valid_q marks the request whose window (from fetch_base) drives the instruction port address;
        // with FETCH_HANDSHAKE one line per accepted request.
        if (fetch_trace_on && a_valid_q && !fetch_stall)
            $display("[fetch] %0d %m %0d %0h %0d", fetch_trace_cycle, a_warp_q, fetch_base, FETCH_WIDTH*4);
    end
`endif

endmodule

/* verilator lint_on DECLFILENAME */
