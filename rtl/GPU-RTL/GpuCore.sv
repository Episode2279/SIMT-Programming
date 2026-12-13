/* verilator lint_off DECLFILENAME */
/* verilator lint_off IMPORTSTAR */
/* verilator lint_off UNUSEDSIGNAL */
import Gpu_types::*;

// One four-lane SIMT partition of Gpu_partitionedCore (GpuPartitionedCore.sv), the only
// GPU top. Memory requests, collectives and FP register-file accesses leave through the
// cluster ports to the shared LSU, collective unit and common banked FP RF pool.
//
// Each logical thread owns a PC plus integer/FP register state.  The scheduler
// selects one runnable lane round-robin, gathers every lane with the same PC,
// and broadcasts one instruction to that PC group.  Divergence is represented
// directly by different lane PCs; matching PCs reconverge without a stack.
// The front end has one primary fetch output (per-stream instruction buffers); every memory
// instruction leaves the buffer through its second output for the partition's memory admission
// unit (Gpu_issueMem), so memory and FP execution progress independently. LOAD_POLICY selects
// blocking or independent-register-compute overlap; LOADS_PER_SLICE sets the load instructions in
// flight per warp (1 by default).
module Gpu_partitionCore #(
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    parameter int unsigned HARTID_BASE    = 0,
    parameter int unsigned HARTID_WARP_STRIDE = 4,
    parameter int unsigned LANES          = 4,
    parameter bit ENABLE_FP64 = 1'b0,
    parameter int unsigned FP64_FMA_UNITS = 2,
    parameter int unsigned FP64_DIVSQRT_UNITS = 1,
    // FP64 DIV/SQRT in the core-shared pool of Gpu_partitionedCore (fp_resources pool_scope core_shared):
    // they leave through the o_cluster_div_* port and FP64_DIVSQRT_UNITS must be 0. 0: partition-local.
    parameter bit FP64_DIVSQRT_SHARED = 1'b0,
    parameter int unsigned FLEN = ENABLE_FP64 ? 64 : 32,
    parameter int unsigned SLICE_COUNT     = 1,
    // Completion credits of the FP backend (requests in flight per partition, all slices together).
    parameter int unsigned FP_MAX_INFLIGHT = (SLICE_COUNT > 8) ? SLICE_COUNT : 8,
    parameter int unsigned SLICE_W         = (SLICE_COUNT > 1) ? $clog2(SLICE_COUNT) : 1,
    // Temporal warps (11-06; Maven SIMT / NVIDIA 32 threads on 16 lanes): with B = 2 or 4, slices
    // B*k .. B*k+B-1 form one B*LANES-thread warp that issues one instruction per cycle
    // and executes it in B beats (slice B*k first) on the 4 lanes. FP sources of the beats are
    // collected by one B*LANES-lane RF command where possible (from the presented beat up to the
    // first later beat that cannot join); other work holds the fetch head for its beats (an FP64
    // instruction runs the blocking D engine once per beat). Needs RF_COLLECT_OVERLAP and a
    // SLICE_COUNT divisible by B. 1: one slice per warp (unchanged).
    parameter int unsigned WARP_SLICES     = 1,
    parameter int unsigned ISSUE_SLOTS    = 1,
    // 0 = BLOCKING, 1 = NON_BLOCKING; this is not an OoO/ROB/LSQ mode.
    parameter int unsigned LOAD_POLICY    = 0,
    parameter int unsigned INSN_ADDR      = 16,
    parameter int unsigned DATA_ADDR      = 16,
    parameter int unsigned REG_ADDR       = 5,
    // Slots of the partition's RF operand collector (Gpu_partitionedCore RF_COLLECTOR_SLOTS): the pipelined
    // instructions waiting for their replay are at most that many (pipe_*_q below).
    parameter int unsigned RF_COLLECTOR_SLOTS = 4,
    parameter int unsigned RF_META_BITS = 32+INSN_ADDR+SLICE_W+LANES*WARP_SLICES+2*LANES*32+1+
        ((RF_COLLECTOR_SLOTS > 1) ? $clog2(RF_COLLECTOR_SLOTS) : 1),
    // Shared-RF front end: while a collected instruction replays, the fetch head may enter the
    // collector in the same cycle (plain FP32 arithmetic of another warp, or of the replaying warp when
    // both are pipelined (pipe_* below); not while the D engine is busy; the raw-head decoder treats D
    // encodings as illegal). 0 keeps one collect-or-replay per cycle.
    parameter bit RF_COLLECT_OVERLAP = 1'b0,
    // FP load data always use the second FP register-file write channel (lw_*): load results do
    // not take the FP result channel, so an FP result and a load may both write in one cycle (as
    // RVV RF_SPLIT_WRITES). At FLEN 64 it carries the FLW word and the FLD register pair.
    // Raw-head priority (needs RF_COLLECT_OVERLAP): a plain integer or control
    // instruction at the fetch head that can execute now goes before a pending replay (the
    // collected instruction replays a cycle later, so the collector does not drain behind it).
    // 0: a replay always goes first (unchanged).
    parameter bit HEAD_INT_PRIORITY = 1'b0,
    // FP move priority (11-09, measured, not part of the fair point). The FP-register write of a simple
    // instruction in the execute slot (an FP helper such as FMV.W.X, FSGNJ or FMIN; not a conversion)
    // otherwise waits while the FP backend presents a result, so an FMV.W.X at the fetch head can be
    // turned away again and again behind streams of FMA results. 1: that write goes first on the FP
    // result channel; the FP backend's response waits a cycle in its completion queue. 2: as 1, and with
    // HEAD_INT_PRIORITY an FMV.W.X at the fetch head that can execute now also goes before a pending replay,
    // as a plain integer instruction does. 0: unchanged.
    parameter int unsigned FP_MOVE_PRIORITY = 0,
    // PC-group leader policy of the scheduler (Gpu_warpScheduler): 0 round-robin (unchanged), 1 min-PC
    // with a forward-progress guard of MINPC_GUARD consecutive diverged selections (0: no guard).
    parameter int unsigned GROUP_POLICY = 0,
    parameter int unsigned MINPC_GUARD = 64,
    // Loads in flight per thread (here per warp; RVV counts its scalar thread, Carillon each thread).
    // 1: one outstanding load instruction per warp (unchanged). K > 1, NON_BLOCKING only: up to K
    // load instructions of a warp in flight, counted until their RF writes are acknowledged; the
    // per-lane register scoreboards keep RAW/WAW, and other memory, control, CSR and collective
    // work still waits for every load of the warp.
    parameter int unsigned LOADS_PER_SLICE = 1,
    parameter int unsigned XLEN           = 32,
    parameter int unsigned INSN_MEM_DEPTH = 16384,
    parameter int unsigned DATA_MEM_DEPTH = 16384,
    // Per-stream instruction buffers (Gpu_warpIBuffer) behind a pipelined FETCH_IBUF_WIDTH-wide
    // fetch, with static prediction (JAL, backward branches) and bypass. FETCH_IBUF_WIDTH is
    // also the instruction words of the external fetch port.
    parameter int unsigned FETCH_IBUF_DEPTH = 8,
    parameter int unsigned FETCH_IBUF_WIDTH = 4,
    // Instruction cache (Gpu_partitionedCore ICACHE): the fetch request waits for
    // i_fetch_req_ready (Gpu_warpIBuffer FETCH_HANDSHAKE). FETCH_ALIGN: fetch windows aligned to
    // 4*FETCH_IBUF_WIDTH bytes (Gpu_warpIBuffer). 0: unchanged.
    parameter bit FETCH_HANDSHAKE = 1'b0,
    parameter bit FETCH_ALIGN = 1'b0,
    // SSR (stream semantic registers; docs/ssr_frep.md sections 2 and 5.2, GPU-RTL/ssr/GpuSsr.sv):
    // per instruction stream two read streams (ft0, ft1; SSR_DEPTH-element FIFOs) and one write stream
    // (ft2; SSR_WDEPTH elements), fed by synthesized FLW/SW commands through the memory admission unit.
    // 0: no SSR logic is generated and the stream CSRs are illegal (the core is unchanged).
    parameter bit SSR = 1'b0,
    parameter int unsigned SSR_DEPTH = 8,
    parameter int unsigned SSR_WDEPTH = 4,
    // FREP (frep.o/frep.i, custom-1; docs/ssr_frep.md section 5.3): a hardware loop over a body of FP
    // arithmetic, per instruction stream, re-fetched and re-collected every iteration. 0: custom-1 is
    // illegal and the core is unchanged.
    parameter bit FREP = 1'b0,
    // Scratchpad organization (Gpu_partitionedCore DSIDE 3, rtl-common/tcdm): the memory admission unit's
    // address check also accepts the TCDM aperture (TCDM_BYTES at TCDM_BASE) and the DMA register window
    // at DMA_BASE (Gpu_issueMem). Every other DSIDE keeps the check unchanged. SSR element commands take
    // the same check as the instructions' accesses.
    parameter int unsigned DSIDE = 0,
    parameter logic [31:0] TCDM_BASE = 32'h1000_0000,
    parameter int unsigned TCDM_BYTES = 65536,
    parameter logic [31:0] DMA_BASE = 32'h1100_0000,
    parameter bit MEASURE_ENABLE = 1'b0,
    parameter bit          EXTERNAL_MEM   = 1'b0,
    parameter bit          RESET_STORAGE  = 1'b0,
    // Integer register file storage (Gpu_regFile): 0 flip-flops read combinationally; 1 synchronous-read
    // arrays (CommonRfSram, SRAM macros with rf.storage "sram"), read one cycle ahead (xrf_* below).
    parameter bit          RF_SRAM        = 1'b0,
    parameter string       INSN_FILEPATH  = ""
) (
    input  logic                         i_clk,
    input  logic                         i_rst,
    input  logic                         i_imem_we,
    input  logic [INSN_ADDR-1:0]         i_imem_waddr,
    input  logic [31:0]                  i_imem_wdata,
    output logic [FETCH_IBUF_WIDTH*(INSN_ADDR-2)-1:0] o_ext_imem_raddr,
    input  logic [FETCH_IBUF_WIDTH*32-1:0] i_ext_imem_rdata,
    // Fetch request (byte address of the window, instruction stream) for an instruction cache, and its
    // acceptance (used with FETCH_HANDSHAKE). The window data still arrive on i_ext_imem_rdata.
    output logic                         o_fetch_req_valid,
    output logic [INSN_ADDR-1:0]         o_fetch_req_addr,
    output logic [SLICE_W-1:0]            o_fetch_req_stream,
    input  logic                         i_fetch_req_ready,

    output logic [SLICE_COUNT*LANES*INSN_ADDR-1:0] o_dbg_lane_pc,
    output logic [SLICE_COUNT*LANES-1:0]  o_dbg_halted,
    output logic [LANES-1:0]             o_dbg_active_mask,
    output logic [SLICE_W-1:0]            o_dbg_active_warp,
    output logic [3:0]                   o_dbg_state,
    output logic                         o_dbg_retire_valid,
    output logic [LANES-1:0]             o_dbg_retire_mask,
    output logic [SLICE_W-1:0]            o_dbg_retire_warp,
    output logic                         o_dbg_retire2_valid,
    output logic [LANES-1:0]             o_dbg_retire2_mask,
    output logic [SLICE_W-1:0]            o_dbg_retire2_warp,
    output logic                         o_dbg_last_wb_valid,
    output logic [LANES-1:0]             o_dbg_last_wb_mask,
    output logic [REG_ADDR-1:0]          o_dbg_last_wb_rd,
    output logic [LANES*XLEN-1:0]        o_dbg_last_wb_data,
    output logic                         o_dbg_load_scoreboard_stall,
    output logic                         o_dbg_fp_busy,
    // Issue events for measurement only (zero in synthesis; no effect on execution): the stream
    // instructions that leave the instruction buffer this cycle through the primary pop and the memory
    // pop (stream, PC, executed lanes of the stream), and scheduler stream starts.
    output logic                         o_perf_start,
    output logic                         o_perf_guard,
    output logic [SLICE_W-1:0]            o_perf_start_stream,
    output logic                         o_perf_pop_valid,
    output logic [SLICE_W-1:0]            o_perf_pop_stream,
    output logic [INSN_ADDR-1:0]         o_perf_pop_pc,
    output logic [LANES*WARP_SLICES-1:0]  o_perf_pop_mask,
    output logic                         o_perf_pop2_valid,
    output logic [SLICE_W-1:0]            o_perf_pop2_stream,
    output logic [INSN_ADDR-1:0]         o_perf_pop2_pc,
    output logic [LANES*WARP_SLICES-1:0]  o_perf_pop2_mask,
    output logic                         o_perf_yield_valid,
    output logic [SLICE_W-1:0]            o_perf_yield_stream,
    output logic [INSN_ADDR-1:0]         o_perf_yield_pc,
    output logic [LANES*WARP_SLICES-1:0]  o_perf_yield_mask,
    // Measurement events (no effect on execution; Gpu_partitionedCore counts them with the scratchpad,
    // DSIDE 3): the lanes of the FP32 FMA-family operation (FMADD, FMSUB, FNMSUB, FNMADD) that the FP
    // backend accepts this cycle, and the architectural instructions admitted this cycle (primary path
    // and memory admission).
    output logic [LANES-1:0]             o_fma_lanes,
    output logic [1:0]                   o_admitted,
    // Requests to the ONE cluster-global LSU and collective coordinator, and the
    // common FP RF pool, of Gpu_partitionedCore.
    output logic o_cluster_req_valid
    , input logic i_cluster_req_ready
    , output logic [LANES-1:0] o_cluster_req_mask
    , output logic o_cluster_req_load, o_cluster_req_store, o_cluster_req_mem_fp
    , output logic [1:0] o_cluster_req_size
    , output logic o_cluster_req_unsigned
    , output logic [4:0] o_cluster_req_rd
    , output logic [SLICE_W-1:0] o_cluster_req_warp
    , output logic [LANES*32-1:0] o_cluster_req_addr, o_cluster_req_store_data
    , input logic i_cluster_rsp_valid
    , output logic o_cluster_rsp_ready
    , input logic [LANES-1:0] i_cluster_rsp_mask, i_cluster_rsp_fault_mask
    , input logic i_cluster_rsp_load, i_cluster_rsp_mem_fp
    , input logic [4:0] i_cluster_rsp_rd
    , input logic [SLICE_W-1:0] i_cluster_rsp_warp
    , input logic [LANES*32-1:0] i_cluster_rsp_data
    , input logic i_cluster_mem_idle
    , input logic [31:0] i_cluster_mem_queue_count
    , output logic o_cluster_coll_valid
    , input logic i_cluster_coll_ready
    , output logic o_cluster_coll_reduce
    , output logic o_cluster_coll_max
    , output logic [SLICE_W-1:0] o_cluster_coll_warp
    , output logic [REG_ADDR-1:0] o_cluster_coll_rd
    , output logic [LANES-1:0] o_cluster_coll_mask
    , output logic [LANES*32-1:0] o_cluster_coll_values
    , input logic [SLICE_COUNT*LANES-1:0] i_cluster_coll_blocked
    , input logic i_cluster_coll_rsp_valid
    , output logic o_cluster_coll_rsp_ready
    , input logic i_cluster_coll_rsp_reduce
    , input logic [SLICE_W-1:0] i_cluster_coll_rsp_warp
    , input logic [REG_ADDR-1:0] i_cluster_coll_rsp_rd
    , input logic [LANES-1:0] i_cluster_coll_rsp_mask
    , input logic [31:0] i_cluster_coll_rsp_result
    , input logic [4:0] i_cluster_coll_rsp_fflags
    , input logic i_cluster_coll_busy
    // The collective generation is past its collection phase (computing or responding).
    , input logic i_cluster_coll_processing
    , output logic o_cluster_rf_cmd_valid
    , input logic i_cluster_rf_cmd_ready
    , output logic [SLICE_W-1:0] o_cluster_rf_cmd_warp
    , output logic [LANES*WARP_SLICES-1:0] o_cluster_rf_cmd_mask
    , output logic [2:0] o_cluster_rf_cmd_read_sources
    // FLEN 64: the sources read as register pairs (the double operands of a D instruction).
    , output logic [2:0] o_cluster_rf_cmd_pair
    , output logic [REG_ADDR-1:0] o_cluster_rf_cmd_rs1, o_cluster_rf_cmd_rs2, o_cluster_rf_cmd_rs3
    , output logic [RF_META_BITS-1:0] o_cluster_rf_cmd_meta
    , input logic i_cluster_rf_done_valid
    , output logic o_cluster_rf_done_ready
    , input logic [RF_META_BITS-1:0] i_cluster_rf_done_meta
    // The collected source words and (FLEN 64) the odd words of pair sources (GpuCommonFpRf).
    , input logic [3*LANES*WARP_SLICES*32-1:0] i_cluster_rf_done_values
    , input logic [3*LANES*WARP_SLICES*32-1:0] i_cluster_rf_done_high
    , output logic o_cluster_rf_wb_valid
    , input logic i_cluster_rf_wb_ready
    , output logic [LANES-1:0] o_cluster_rf_wb_mask
    , output logic [SLICE_W-1:0] o_cluster_rf_wb_warp
    , output logic [REG_ADDR-1:0] o_cluster_rf_wb_rd
    // FLEN 64: a D result's pair write (o_cluster_rf_wb_data[63:32] to register rd|1).
    , output logic o_cluster_rf_wb_pair
    , output logic [LANES*FLEN-1:0] o_cluster_rf_wb_data
    , input logic [LANES-1:0] i_cluster_rf_ack_valid
    , input logic [LANES*SLICE_W-1:0] i_cluster_rf_ack_warp
    , input logic [LANES*REG_ADDR-1:0] i_cluster_rf_ack_rd
    , input logic i_cluster_rf_wb_idle
    , output logic o_cluster_rf_lw_valid
    , input logic i_cluster_rf_lw_ready
    , output logic [LANES-1:0] o_cluster_rf_lw_mask
    , output logic [SLICE_W-1:0] o_cluster_rf_lw_warp
    , output logic [REG_ADDR-1:0] o_cluster_rf_lw_rd
    // FLEN 64: FLD's pair write (o_cluster_rf_lw_data[63:32] to register rd|1).
    , output logic o_cluster_rf_lw_pair
    , output logic [LANES*FLEN-1:0] o_cluster_rf_lw_data
    , input logic [LANES-1:0] i_cluster_rf_ack2_valid
    , input logic [LANES*SLICE_W-1:0] i_cluster_rf_ack2_warp
    , input logic [LANES*REG_ADDR-1:0] i_cluster_rf_ack2_rd
    , output logic o_cluster_req_side
    , input logic i_cluster_rsp_side
    , output logic o_cluster_rf_sr_valid, o_cluster_rf_sr_double
    , input logic i_cluster_rf_sr_ready, i_cluster_rf_sr_done_valid
    , output logic o_cluster_rf_sr_done_ready
    , output logic [SLICE_W-1:0] o_cluster_rf_sr_warp
    , output logic [REG_ADDR-1:0] o_cluster_rf_sr_reg
    , output logic [LANES-1:0] o_cluster_rf_sr_mask
    , input logic [LANES*FLEN-1:0] i_cluster_rf_sr_data
    , output logic o_cluster_drain_req
    , input logic i_cluster_drain_hold
    // FP64_DIVSQRT_SHARED: per-lane DIV/SQRT requests to, and responses from, the core-shared pool.
    , output logic [LANES-1:0] o_cluster_div_valid
    , input logic [LANES-1:0] i_cluster_div_ready
    , output logic [LANES*5-1:0] o_cluster_div_op
    , output logic [LANES*64-1:0] o_cluster_div_a, o_cluster_div_b
    , output logic [LANES*3-1:0] o_cluster_div_rm
    , input logic [LANES-1:0] i_cluster_div_rsp_valid
    , output logic [LANES-1:0] o_cluster_div_rsp_ready
    , input logic [LANES*64-1:0] i_cluster_div_rsp_result
    , input logic [LANES*5-1:0] i_cluster_div_rsp_fflags
    , input logic [LANES-1:0] i_cluster_div_rsp_illegal
);
    localparam int unsigned LANE_W = (LANES > 1) ? $clog2(LANES) : 1;
    localparam int unsigned TOTAL_LANES = SLICE_COUNT * LANES;
    // WARP_SLICES: warps (STREAMS, instruction streams) of BEATS slices (SL threads each).
    localparam int unsigned BEATS = (WARP_SLICES > 1) ? WARP_SLICES : 1;
    localparam int unsigned SL = LANES * BEATS;
    localparam int unsigned STREAMS = SLICE_COUNT / BEATS;
    localparam int unsigned STREAM_W = (BEATS == 1) ? SLICE_W : ((STREAMS > 1) ? $clog2(STREAMS) : 1);
    localparam int unsigned SLANE_W = (SL > 1) ? $clog2(SL) : 1;
    // Beat index of a stream instruction (the low warp bits) and collected beats per stream (0..BEATS).
    localparam int unsigned BEAT_W = (BEATS > 1) ? $clog2(BEATS) : 1;
    localparam int unsigned PEND_W = $clog2(BEATS + 1);
    localparam int unsigned REG_COUNT = (1 << REG_ADDR);
    // Pipelined instructions in the RF collector (intra-warp pipelining, pipe_* below): entries and index width.
    localparam int unsigned PIPE_N = RF_COLLECTOR_SLOTS;
    localparam int unsigned PIPE_TAG_W = (PIPE_N > 1) ? $clog2(PIPE_N) : 1;

    // Fetch scheduling and asynchronous FP completion no longer need separate
    // core states. Keep the surviving debug encodings without unused state bits.
    typedef enum logic [1:0] {
        CORE_EXECUTE  = 2'd1,
        CORE_LSU_WAIT = 2'd2
    } core_state_t;

    core_state_t state_q;
    logic [INSN_ADDR-1:0] lane_pc_q [0:SLICE_COUNT-1][0:LANES-1];
    logic [TOTAL_LANES-1:0] halted_q;
    logic [TOTAL_LANES*INSN_ADDR-1:0] lane_pc_flat;
    logic [SLICE_COUNT-1:0] load_pending_q;
    // LOADS_PER_SLICE > 1 (GS_MODE): loads in flight per slice, and those plus loads whose RF
    // writes still await acknowledgement (occupancy, at most LOADS_PER_SLICE).
    localparam bit GS_MODE = LOADS_PER_SLICE > 1 && LOAD_POLICY == 1;
    localparam int unsigned GS_CNT_W = $clog2(LOADS_PER_SLICE + 1);
    localparam int unsigned GS_ACKS = (LOADS_PER_SLICE > 1) ? LOADS_PER_SLICE : 1;
    logic [GS_CNT_W-1:0] load_inflight_q [0:SLICE_COUNT-1];
    logic [GS_CNT_W:0] load_occ [0:SLICE_COUNT-1];
    logic [GS_CNT_W-1:0] rf_load_entries [0:SLICE_COUNT-1];
    logic [SLICE_COUNT-1:0] load_busy_w, rf_load_any;
    logic load_policy_block;
    logic load_policy_register_compute;

    logic sched_group_valid;
    logic [SL-1:0] sched_group_mask;
    logic [INSN_ADDR-1:0] sched_group_pc;
    logic [SLANE_W-1:0] sched_group_leader;
    logic [STREAM_W-1:0] sched_group_warp;
    logic sched_advance;
    logic [LANES-1:0] group_mask_q;
    logic [INSN_ADDR-1:0] group_pc_q;
    logic [SLICE_W-1:0] group_warp_q;
    logic [STREAMS-1:0] ibuf_warp_busy;
    logic [STREAM_W-1:0] fetch_req_stream;
    // The instruction buffer's stream-level side (s_*, ib_*); with WARP_SLICES 1 it is the raw head.
    logic s_rsp_valid, s_rsp_ready;
    logic [INSN_ADDR-1:0] s_rsp_pc;
    logic [31:0] s_rsp_instr;
    logic [SL-1:0] s_rsp_mask;
    logic [STREAM_W-1:0] s_rsp_warp;
    logic ib_pop, ib_pop2, ib_collect, ib_uncollect;
    // Intra-warp pipelining. Plain FP32 arithmetic (pipe_class: FP arithmetic with only FP operands, not FP64)
    // whose RF command takes the whole remaining instruction leaves the instruction buffer when the command is
    // accepted (pipe_collect, the buffer's third pop ib_pop3): its lanes move to the next instruction and its
    // destination is reserved then, so the next instruction of the warp can be presented and collected while
    // it waits for its replay. Its replay (pipe_replay) comes from the collector snapshot, skips the hazard
    // checks (done at collection), neither pops nor moves lane PCs, and executes the lanes it was collected
    // with. Until a beat's replay, its source registers are protected against younger writers (WAR,
    // pipe_war). Kept on the one-instruction-per-warp path: instructions naming f0-f2 with SSR, instructions
    // of a stream whose FREP loop is active, FP64 and everything else.
    logic pipe_collect, pipe_replay, pipe_whole, pipe_dir_ok, pipe_raw_ok, pipe_eligible, pipe_free, war_hazard;
    logic [PIPE_TAG_W-1:0] pipe_free_tag;
    logic ib_pop3;
    logic [STREAM_W-1:0] ib_pop3_warp;
    logic [SL-1:0] ib_pop3_mask;
    logic [STREAM_W-1:0] pipe_stream_q [0:PIPE_N-1];
    logic [SL-1:0] pipe_mask_q [0:PIPE_N-1];
    logic [2:0][REG_ADDR-1:0] pipe_src_q [0:PIPE_N-1];
    logic [2:0] pipe_read_q [0:PIPE_N-1];
    logic [REG_ADDR-1:0] pipe_rd;
    // Plain FP32 arithmetic: FP arithmetic (FMA family, FADD/FSUB/FMUL, FDIV/FSQRT, EXP) with FP operands
    // and an FP result only.
    function automatic logic pipe_class(input gpu_decode_t d);
        return d.legal && d.fp_req && d.write_f && !d.fp_helper && !d.load && !d.store && !d.read_x_rs1 &&
            !d.read_x_rs2 && !d.write_x && !d.csr_fp && !d.collective && !d.fp64;
    endfunction
    // SSR: an instruction naming f0-f2 keeps the one-instruction path whether ssr is set or not (its stream
    // operands are taken at the replay, its elements consumed at the pop, its ft2 result pushed).
    function automatic logic pipe_ssr_free(input gpu_decode_t d);
        return !SSR || !((d.read_f_rs1 && d.rs1 <= REG_ADDR'(2)) || (d.read_f_rs2 && d.rs2 <= REG_ADDR'(2)) ||
                         (d.read_f_rs3 && d.rs3 <= REG_ADDR'(2)) || (d.write_f && d.rd <= REG_ADDR'(2)));
    endfunction
    // WAR: some pipelined instruction still has to replay the beat of slice w for one of the lanes m and reads
    // register r there (pair: a register of the even/odd pair of r, for a pair write).
    function automatic logic pipe_war(input logic [SLICE_W-1:0] w, input logic [REG_ADDR-1:0] r,
        input logic [LANES-1:0] m, input logic pair);
        logic hit;
        hit = 1'b0;
        for (int e = 0; e < PIPE_N; e++)
            if (int'(pipe_stream_q[e]) == int'(w) / BEATS &&
                (pipe_mask_q[e][(int'(w) % BEATS)*LANES +: LANES] & m) != '0)
                for (int k = 0; k < 3; k++)
                    if (pipe_read_q[e][k] && (pair ? (pipe_src_q[e][k][REG_ADDR-1:1] == r[REG_ADDR-1:1])
                                                    : (pipe_src_q[e][k] == r)))
                        hit = 1'b1;
        return hit;
    endfunction
    // Lanes of slice w with a pipelined instruction still to replay.
    function automatic logic [LANES-1:0] pipe_lanes(input logic [SLICE_W-1:0] w);
        logic [LANES-1:0] m;
        m = '0;
        for (int e = 0; e < PIPE_N; e++)
            if (int'(pipe_stream_q[e]) == int'(w) / BEATS) m = m | pipe_mask_q[e][(int'(w) % BEATS)*LANES +: LANES];
        return m;
    endfunction
    // Measurement only (o_perf_yield_*): beats of a stream head executed in a presentation that ended
    // in a yield (no pop; the head is offered again for its remaining beats).
    logic perf_yield;
    logic sched_guard_fire;
    logic [STREAM_W-1:0] perf_yield_stream;
    logic [LANES*WARP_SLICES-1:0] perf_yield_mask;
    logic primary_new_fire;
    logic s2_valid,s2_ready;
    logic [STREAM_W-1:0] s2_stream;
    logic [INSN_ADDR-1:0] s2_pc;
    logic [31:0] s2_instr;
    logic [SL-1:0] s2_mask;
    gpu_decode_t s2_dec;
    // The buffer's memory offer per stream: the selected stream (one-hot), every stream's head word
    // and the lanes at its PC, and whether that head could be admitted (s2_claim of the stream).
    logic [STREAMS-1:0] s2_select,s2_stream_claim;
    logic [STREAMS*32-1:0] s2_head_instr;
    logic [STREAMS*SL-1:0] s2_head_lanes;
    gpu_decode_t s2_stream_dec [0:STREAMS-1];
    logic im_busy,im_finish,im_cmd_ready,im_operands_valid,im_operands_ready,im_xport,im_blocks_primary;
    logic [STREAM_W-1:0] im_stream,im_finish_stream,im_cmd_stream;
    logic s2_claim,s2_grant;
    logic [INSN_ADDR-1:0] im_pc;
    logic [SL-1:0] im_finish_mask,im_fault_mask;
    logic [SLICE_W-1:0] im_warp;
    logic [REG_ADDR-1:0] im_rs1,im_rs2,im_rd;
    logic im_load,im_store,im_fp,im_double,im_req_valid,im_req_ready,im_req_side,im_unsigned,im_load_issue;
    logic [1:0] im_size;
    logic [LANES-1:0] im_mask,im_req_mask,im_wb_mask;
    logic [LANES*32-1:0] im_addr,im_data;
    logic im_rsp_ready,im_rsp_match,im_select,im_wb_valid,im_wb_ready,im_wb_fire;
    logic [LANES*FLEN-1:0] im_wb_data;
    logic im_tohost,im_tohost_ready;
    logic primary_new_fp,issue_pair_fire;
    logic [STREAMS-1:0] front_seen_q;

    logic [STREAM_W-1:0] ib_pop_warp, ib_pop2_warp, ib_uncollect_warp;
    logic [SL-1:0] ib_pop_mask, ib_pop2_mask;
    // Replay of a collected entry beat by beat (replay_*), and the wide (multi-beat) RF command.
    logic [SLICE_W-1:0] replay_warp;
    logic [LANES-1:0] replay_mask;
    logic [BEAT_W-1:0] rbeat_q, rb_cur;
    logic replay_last, cmd_wide, beat_hold;
    logic [SL-1:0] cmd_mask_sl;
    // WARP_SLICES: beat j of the stream head has lanes (s_beat_any), its live lanes (beat_live) and
    // whether it may join the wide FP command of the presented beat (beat_join, g_wide). A command
    // takes the presented beat and the later beats in cmd_cover; cmd_end is the first later beat with
    // lanes that cannot join (BEATS: none, the command takes every remaining beat, cmd_rest).
    logic [BEATS-1:0] s_beat_any, beat_join, cmd_cover;
    logic [BEATS-1:0][LANES-1:0] beat_live;
    logic [BEAT_W:0] cmd_end;
    logic cmd_rest;
    logic [TOTAL_LANES-1:0] fetch_busy_lanes;

    logic fetch_req_valid;
    logic fetch_req_ready;
    logic fetch_rsp_valid;
    logic fetch_rsp_ready;
    logic [INSN_ADDR-1:0] fetch_rsp_pc;
    logic [31:0] fetch_rsp_instr;
    logic [(1<<REG_ADDR)-1:0] fetch_rs1_select, fetch_rs2_select;
    logic [LANES-1:0] fetch_rsp_mask;
    logic [SLICE_W-1:0] fetch_rsp_warp;
    logic fetch_req_fire;
    logic execute_fire;
    gpu_decode_t dec;
    gpu_decode_t base_dec;
    // dec_pre: the decoded presented instruction; dec adds the SSR legality (SSR=1).
    gpu_decode_t dec_pre;
    // SSR (all constant 0 with SSR=0): the presented instruction's stream state, operand data and CSR
    // read value; the raw head's per-lane readiness; the engine's command offer (ssr_o_*), its selection
    // for the memory admission unit (ssr_sel) and the unit's current command (ssr_c_*: implicit,
    // address and store data); stream responses and FP-result pushes; drain and load-budget state.
    localparam int unsigned SSR_IW = 4;
    logic ssr_p_on, ssr_p_illegal, ssr_p_wait, ssr_bad, ssr_csr_write;
    logic ssr_src0, ssr_src1, ssr_dst2;
    logic [LANES*32-1:0] ssr_data0, ssr_data1, ssr_csr_src;
    logic [31:0] ssr_csr_rdata;
    logic [STREAMS-1:0] ssr_on, ssr_drained, ssr_f2_busy, ssr_f01_load, ssr_quiet;
    logic ssr_rsp, ssr_push, ssr_ctx_quiet, ssr_all_quiet, ssr_drain_ok;
    logic [STREAMS-1:0] ssr_wstuck, ssr_halt_ok;
    logic ssr_o_valid, ssr_o_store, ssr_o_rd, ssr_sel, ssr_rr_q, im_take;
    logic [STREAM_W-1:0] ssr_o_ctx;
    logic [SL-1:0] ssr_o_mask;
    logic ssr_c_imp, ssr_c_store, ssr_c_ready;
    logic [LANES*32-1:0] ssr_c_addr, ssr_c_wdata, im_x1, im_x2;
    logic ssr_r_on, ssr_raw_bad, ssr_raw_block, s2_ssr_fault;
    logic [SL-1:0] ssr_r_ok;
    logic [BEATS-1:0] ssr_join_ok;
    logic [SLICE_COUNT-1:0][SSR_IW:0] ssr_inflight;
    logic [SLICE_COUNT-1:0] ssr_budget_ok;
    gpu_decode_t ssr_dec;
    logic [LANES*FLEN-1:0] f_full_rs1,f_full_rs2,f_full_rs3,f_full_wb;
    // Collected words of the current beat and (FLEN 64) the odd words of its pair sources.
    logic [LANES*32-1:0] f_low_rs1,f_low_rs2,f_low_rs3;
    logic [LANES*32-1:0] f_high_rs1,f_high_rs2,f_high_rs3;
    // FLEN 64 register pairs of the presented instruction: its double sources and double result, each an
    // even specifier r naming {f[r+1], f[r]} (Gpu_fp64Decoder makes an odd one illegal), and a pending
    // write of an odd word of them (pair_hazard).
    logic pair_rs1,pair_rs2,pair_rs3,pair_rd,pair_hazard;
    logic d_start,d_busy,d_done;
    logic d_replay_q;
    // Unit start priority (unit_req_q below): a D instruction with every other start condition (d_cand),
    // the units the waiters wait for (units_idle), the presented instructions that wait for them (a D
    // instruction; quiesce_type: FENCE, halts and illegal instructions), their other start conditions
    // (unit_cand, quiesce_other_ok), the start of the requester (unit_start), the sticky request of the
    // partition (unit_req_q) with the warp that raised it, and the hold it causes (unit_hold for the
    // presented instruction, unit_hold_raw for the raw head).
    logic d_cand,units_idle,quiesce_type,quiesce_other_ok,unit_wait_type,unit_cand,unit_start;
    logic unit_req_q,unit_hold,unit_hold_raw;
    logic [SLICE_W-1:0] unit_req_warp_q;
    logic [LANES-1:0] d_fault;
    logic [LANES*64-1:0] d_result;
    logic [LANES*5-1:0] d_flags;

    logic [LANES*32-1:0] x_rs1_data;
    logic [LANES*32-1:0] x_rs2_data;
    logic [LANES*32-1:0] x_read_rs1_data, x_read_rs2_data;
    logic raw_fetch_rsp_valid, raw_fetch_rsp_ready;
    logic [INSN_ADDR-1:0] raw_fetch_rsp_pc;
    logic [31:0] raw_fetch_rsp_instr;
    logic [REG_COUNT-1:0] raw_fetch_rs1_select, raw_fetch_rs2_select;
    logic [LANES-1:0] raw_fetch_rsp_mask;
    logic [SLICE_W-1:0] raw_fetch_rsp_warp;
    logic rf_replay, rf_collect_candidate, rf_collect_fire, rf_operands_ready;
    // RF_COLLECT_OVERLAP: the raw fetch head, decoded on its own, collected beside a replay.
    gpu_decode_t raw_dec;
    logic [SLICE_W-1:0] raw_warp;
    logic [LANES-1:0] raw_mask;
    logic raw_hazard, raw_load_block, rf_overlap_candidate;
    // HEAD_INT_PRIORITY: the raw head executes before a pending replay.
    logic raw_int_first;
    logic [SLICE_W-1:0] xrf_read_warp;
    logic [REG_COUNT-1:0] xrf_rs1_select, xrf_rs2_select;
    // RF_SRAM (synchronous integer reads, see u_xrf): the read addressed for the next cycle (per port enable,
    // warp, registers), what the read data hold in this cycle, the consumers that find their operands there
    // (the presented instruction, the raw head, the memory admission unit), and the primary path's wait.
    logic [1:0] xrf_next_en, xrf_valid;
    logic [STREAM_W-1:0] xrf_next_stream, xrf_stream;
    logic [REG_ADDR-1:0] xrf_next_rs1, xrf_next_rs2, xrf_rs1, xrf_rs2;
    logic xrf_head_ok, xrf_raw_ok, xrf_im_ok, xrf_blocks_primary;
    // The instruction buffer's head and memory offer of the next cycle, and the memory admission unit's operand
    // port then; whether the offered memory instruction's operands are read (xrf_cmd_ok).
    logic s_next_valid, s_next2_valid, xrf_cmd_ok;
    logic [STREAM_W-1:0] s_next_warp, s_next2_warp;
    logic [31:0] s_next_instr, s_next2_instr;
    logic [SL-1:0] s_next2_mask;
    logic im_next_operands, im_next_idle, im_next_rs2_read;
    logic [STREAM_W-1:0] im_next_stream;
    logic [REG_ADDR-1:0] im_next_rs1, im_next_rs2;
    logic rf_wb_ready, rf_wb_idle, rf_reads_drained;
    logic [LANES-1:0] lw_mask;
    logic lw_ready;
    logic [LANES-1:0] f_rf_busy_q [0:SLICE_COUNT-1][0:REG_COUNT-1];
    logic [LANES-1:0] rf_load_pending_q [0:SLICE_COUNT-1];
    // pipe: the instruction is pipelined (left the instruction buffer at collection); tag: its pipe_*_q entry.
    typedef struct packed {
        logic [31:0] instr;
        logic [INSN_ADDR-1:0] pc;
        logic [SLICE_W-1:0] warp;
        logic [SL-1:0] mask;
        logic [LANES*32-1:0] x1, x2;
        logic pipe;
        logic [PIPE_TAG_W-1:0] tag;
    } rf_snapshot_t;
    rf_snapshot_t rf_snapshot;
    logic [LANES*32-1:0] f_rs1_data;
    logic [LANES*32-1:0] f_rs2_data;
    logic [LANES*32-1:0] f_rs3_data;
    logic [31:0] alu_operand_a [0:LANES-1];
    logic [31:0] alu_operand_b [0:LANES-1];
    logic [31:0] alu_result [0:LANES-1];
    logic [LANES*32-1:0] simple_result;

    logic [LANES-1:0] helper_supported;
    logic [LANES-1:0] helper_write_fp;
    logic [LANES-1:0] helper_write_int;
    logic [LANES*32-1:0] helper_result;
    logic [LANES*5-1:0] helper_fflags;
    logic helper_group_supported;
    localparam bit COMMON_FP_ENV=ENABLE_FP64 || Common_fp_config::COMMON_FP_SEMANTICS==2;
    logic [2:0] frm [0:SLICE_COUNT-1][0:LANES-1];
    logic [4:0] fflags [0:SLICE_COUNT-1][0:LANES-1];
    logic [LANES-1:0] fp_env_pending [0:SLICE_COUNT-1];
    logic [LANES*3-1:0] lane_rm;
    // FP32 arithmetic and conversions with a dynamic rounding mode: a lane whose frm holds a reserved value
    // (5, 6 or 7) executes an illegal instruction. It leaves the operation (no result, no flags, no
    // destination reservation) and halts, as d_fault does for FP64, whose units flag the reserved rounding
    // mode themselves. Reserved static encodings (5, 6) are illegal at decode.
    logic [LANES-1:0] rm_fault;
    // The lanes of an FP backend request: the active lanes without a reserved-rounding-mode fault. The
    // request and its measurement events (o_fma_lanes, frep_inc) use the same mask.
    logic [LANES-1:0] fp_req_mask;
    assign fp_req_mask = group_mask_q & ~rm_fault;
    // frm_reserved_s: some lane of stream s holds a reserved frm (a function of the frm registers only). An
    // FP instruction with a dynamic rounding mode in such a stream (rm_halt; FP32 arithmetic and conversions,
    // whose lanes fault through rm_fault, and FP64 operations, whose lanes fault through d_fault) may halt
    // lanes: it is not pipelined, so younger instructions of a faulting lane never run, and with SSR it starts
    // only when a halting instruction may, when no push of its stream is in flight and nothing is left to
    // store (docs/ssr_frep.md, "Drains"; the halting lanes' elements are stored first). Older memory and FP
    // operations of a halting lane complete as they would without the halt.
    logic [STREAMS-1:0] frm_reserved_s;
    logic rm_halt, rm_halt_ready;
    logic csr_fp_wait;

    logic convert_instruction, convert_req_valid, convert_req_ready;
    logic convert_rsp_valid, convert_rsp_ready, convert_rsp_fire, convert_busy;
    logic convert_rsp_to_fp;
    logic [SLICE_W-1:0] convert_rsp_warp;
    logic [4:0] convert_rsp_rd;
    logic [LANES-1:0] convert_rsp_mask;
    logic [LANES*32-1:0] convert_rsp_results;
    logic [LANES*5-1:0] convert_rsp_fflags;
    logic [LANES-1:0] x_convert_busy_q [0:SLICE_COUNT-1][0:REG_COUNT-1];
    logic [LANES-1:0] f_convert_busy_q [0:SLICE_COUNT-1][0:REG_COUNT-1];

    logic [LANES-1:0] x_wb_mask;
    logic [SLICE_W-1:0] x_wb_warp;
    logic [REG_ADDR-1:0] x_wb_rd;
    logic [LANES*32-1:0] x_wb_data;
    logic [LANES-1:0] f_wb_mask;
    logic [SLICE_W-1:0] f_wb_warp;
    logic [REG_ADDR-1:0] f_wb_rd;
    logic [LANES*32-1:0] f_wb_data;

    logic lsu_req_valid;
    logic lsu_req_ready;
    logic [LANES*32-1:0] lsu_req_addr;
    logic [LANES*32-1:0] lsu_req_store_data;
    logic [LANES-1:0] lsu_req_mask;
    logic lsu_req_load;
    logic lsu_req_store;
    logic lsu_req_mem_fp;
    logic [1:0] lsu_req_size;
    logic lsu_req_unsigned;
    logic [4:0] lsu_req_rd;
    logic [SLICE_W-1:0] lsu_req_warp;
    logic lsu_rsp_valid;
    logic lsu_rsp_ready;
    logic [LANES-1:0] lsu_rsp_mask;
    logic [LANES-1:0] lsu_rsp_fault_mask;
    logic lsu_rsp_load;
    logic lsu_rsp_mem_fp;
    logic [4:0] lsu_rsp_rd;
    logic [SLICE_W-1:0] lsu_rsp_warp;
    logic [LANES*32-1:0] lsu_rsp_data;

    logic memq_empty;
    logic lsu_idle;
    logic [31:0] common_mem_queue_count;
    logic memory_drained;
    logic drain_type, drain_ready, drain_start, drain_req_q, mem_hold;
    // FP64: the drain request belongs to a D instruction, and a D request holds the cluster.
    logic [SLICE_W-1:0] drain_warp_q;
    logic all_operations_drained;
    logic dependency_hazard;
    logic instruction_ready;
    logic writeback_conflict;
    // FP_MOVE_PRIORITY: a simple FP-register write executes this cycle ahead of the FP backend response.
    logic simple_f_first;
    logic current_simple_writes_x;
    logic current_simple_writes_f;
    logic lsu_rsp_fire;
    logic lsu_load_x_fire;
    logic lsu_load_f_fire;
    logic fp_rsp_fire;
    logic [LANES-1:0] halted_set_mask;
    logic [LANES-1:0] x_load_busy_q [0:SLICE_COUNT-1][0:REG_COUNT-1];
    logic [LANES-1:0] f_load_busy_q [0:SLICE_COUNT-1][0:REG_COUNT-1];
    logic [LANES-1:0] f_fp_busy_q [0:SLICE_COUNT-1][0:REG_COUNT-1];

    logic fp_req_valid;
    logic fp_req_ready;
    logic fp_rsp_valid;
    logic fp_rsp_ready;
    logic [SLICE_W-1:0] fp_rsp_warp;
    logic [REG_ADDR-1:0] fp_rsp_rd;
    logic [LANES-1:0] fp_rsp_mask;
    logic [LANES*32-1:0] fp_rsp_results;
    logic [LANES*5-1:0] fp_rsp_fflags;
    logic fp_busy;
    logic mul_req_valid, mul_req_ready, mul_rsp_valid, mul_rsp_ready, mul_rsp_fire, mul_busy;
    logic [SLICE_W-1:0] mul_rsp_warp;
    logic [4:0] mul_rsp_rd;
    logic [LANES-1:0] mul_rsp_mask;
    logic [LANES*32-1:0] mul_rsp_result;
    logic [LANES-1:0] x_mul_busy_q [0:SLICE_COUNT-1][0:REG_COUNT-1];
    logic yield_fire;

    logic collective_req_valid;
    logic collective_req_ready;
    logic [TOTAL_LANES-1:0] collective_blocked_lanes;
    logic collective_rsp_valid;
    logic collective_rsp_ready;
    logic collective_rsp_fire;
    logic collective_rsp_reduce;
    logic [SLICE_W-1:0] collective_rsp_warp;
    logic [REG_ADDR-1:0] collective_rsp_rd;
    logic [LANES-1:0] collective_rsp_mask;
    logic [31:0] collective_rsp_result;
    logic [4:0] collective_rsp_fflags;
    logic collective_busy, collective_processing;

    // FREP (g_frep below): the sequential successor of the executing instruction (pc + 4, or the loop
    // redirect), a presented FREP that faults (rs1 not uniform), a presented beat that must wait instead
    // of yielding, lanes held while another lane group of their stream runs a loop, lanes of earlier
    // beats of a faulting FREP (halted with it), and the execute-side loop state of every stream.
    logic [INSN_ADDR-1:0] frep_seq_pc;
    logic frep_fault, frep_hold, frep_raw_ok;
    logic [TOTAL_LANES-1:0] frep_wait_lanes, frep_retro_halt;
    logic [STREAMS-1:0] lp_active, lp_inner;
    logic [STREAMS*INSN_ADDR-1:0] lp_start_flat, lp_end_flat;
    logic [STREAMS*32-1:0] lp_rep_flat, lp_rem_flat;
    logic [STREAMS*7-1:0] lp_stagger_flat;
    logic [STREAMS*3-1:0] lp_scount_flat;

    for (genvar w=0; w<SLICE_COUNT; w++) begin : g_fp_environment
        for (genvar l=0; l<LANES; l++) begin : g_thread
            if(COMMON_FP_ENV) begin : g_enabled
                logic issue_fp, csr_fire;
                logic [3:0] retire_count;
                logic [4:0] retire_flags;
                always_comb begin
                    issue_fp=execute_fire && group_warp_q==SLICE_W'(w) &&
                        group_mask_q[l] && !rm_fault[l] && (dec.fp_req || dec.fp_helper ||
                            (dec.fp64&&!dec.fp64_load&&!dec.fp64_store));
                    csr_fire=execute_fire && dec.csr_fp &&
                        group_warp_q==SLICE_W'(w) && group_mask_q[l];
                    retire_count='0; retire_flags='0;
                    // Collectives block their participants until response,
                    // so they have no ordinary FP pending ticket to retire.
                    // Their exception flags still belong to every recipient.
                    if(collective_rsp_fire && collective_rsp_reduce &&
                        collective_rsp_warp==SLICE_W'(w) && collective_rsp_mask[l])
                        retire_flags |= collective_rsp_fflags;
                    if(fp_rsp_fire && fp_rsp_warp==SLICE_W'(w) && fp_rsp_mask[l]) begin
                        retire_count+=1; retire_flags|=fp_rsp_fflags[l*5 +: 5];
                    end
                    if(convert_rsp_fire && convert_rsp_warp==SLICE_W'(w) && convert_rsp_mask[l]) begin
                        retire_count+=1; retire_flags|=convert_rsp_fflags[l*5 +: 5];
                    end
                    if(issue_fp && dec.fp_helper && !convert_instruction) begin
                        retire_count+=1; retire_flags|=helper_fflags[l*5 +: 5];
                    end
                    if(issue_fp && dec.fp64)begin
                        retire_count+=1;retire_flags|=d_flags[l*5+:5];
                    end
                end
                Common_fpCsr u_env (
                    .i_clk(i_clk),.i_rst(i_rst),.i_issue(issue_fp),
                    .i_retire_count(retire_count),.i_retire_flags(retire_flags),
                    .i_csr_fire(csr_fire),.i_csr_addr(fetch_rsp_instr[31:20]),
                    .i_csr_op(fetch_rsp_instr[13:12]),
                    .i_csr_value(fetch_rsp_instr[14] ? {27'b0,fetch_rsp_instr[19:15]} :
                        x_rs1_data[l*32 +: 32]),
                    .o_frm(frm[w][l]),.o_fflags(fflags[w][l]),
                    .o_pending(fp_env_pending[w][l]));
            end else begin : g_native
                assign frm[w][l]='0;
                assign fflags[w][l]='0;
                assign fp_env_pending[w][l]=1'b0;
            end
        end
    end
    always_comb begin
        frm_reserved_s = '0;
        for (int w = 0; w < SLICE_COUNT; w++)
            for (int l = 0; l < LANES; l++)
                if (frm[w][l] > 3'b100) frm_reserved_s[w / BEATS] = 1'b1;
    end
    assign rm_halt = fetch_rsp_instr[14:12] == 3'b111 && frm_reserved_s[int'(group_warp_q) / BEATS] &&
        dec.legal && !pipe_replay &&
        (dec.fp_req || convert_instruction || (dec.fp64 && !dec.fp64_load && !dec.fp64_store));
    assign rm_halt_ready = !SSR || !rm_halt || ssr_drain_ok;
    always_comb begin
        // An FP CSR access waits for the FP instructions of its lanes in flight, pipelined ones still in the
        // RF collector included (they read frm and accrue fflags at their replay).
        csr_fp_wait=dec.csr_fp && |(group_mask_q & (fp_env_pending[group_warp_q] | pipe_lanes(group_warp_q)));
        for(int l=0;l<LANES;l++) begin
            lane_rm[l*3 +: 3]=fetch_rsp_instr[14:12]==3'b111 ?
                frm[group_warp_q][l] : fetch_rsp_instr[14:12];
            rm_fault[l]=(dec.fp_req || convert_instruction) && fetch_rsp_instr[14:12]==3'b111 &&
                frm[group_warp_q][l]>3'b100;
        end
    end

    function automatic logic branch_taken(
        input logic [2:0] funct3,
        input logic [31:0] lhs,
        input logic [31:0] rhs
    );
        begin
            case (funct3)
                3'b000: branch_taken = (lhs == rhs);
                3'b001: branch_taken = (lhs != rhs);
                3'b100: branch_taken = ($signed(lhs) < $signed(rhs));
                3'b101: branch_taken = ($signed(lhs) >= $signed(rhs));
                3'b110: branch_taken = (lhs < rhs);
                3'b111: branch_taken = (lhs >= rhs);
                default: branch_taken = 1'b0;
            endcase
        end
    endfunction

    initial begin
        if ((LANES == 0) || (XLEN != 32) || (INSN_ADDR < 3) || (DATA_ADDR < 4)) begin
            $error("Gpu_partitionCore requires LANES>0, XLEN=32, INSN_ADDR>=3, and DATA_ADDR>=4");
        end
        if ((INSN_ADDR > 32) || (DATA_ADDR > 32) ||
            (INSN_MEM_DEPTH == 0) || (DATA_MEM_DEPTH == 0) ||
            (64'(INSN_MEM_DEPTH)*4 > (64'd1 << INSN_ADDR)) ||
            (64'(DATA_MEM_DEPTH)*4 > (64'd1 << DATA_ADDR)))
            $fatal(1, "Gpu_partitionCore memory depth must fit its RV32 byte address width");
        if (LOAD_POLICY > 1) begin
            $fatal(1, "Gpu_partitionCore LOAD_POLICY must be 0 (BLOCKING) or 1 (NON_BLOCKING)");
        end
        if(FLEN!=(ENABLE_FP64?64:32))$fatal(1,"GPU FLEN must match ENABLE_FP64");
        if (FP_MOVE_PRIORITY > 2 || (FP_MOVE_PRIORITY == 2 && !HEAD_INT_PRIORITY))
            $fatal(1, "GPU FP_MOVE_PRIORITY must be 0, 1 or 2, and 2 needs HEAD_INT_PRIORITY");
        if (RF_META_BITS != $bits(rf_snapshot_t))
            $fatal(1, "GPU common RF snapshot width mismatch");
    end

    always_comb begin
        lane_pc_flat = '0;
        for (int warp = 0; warp < SLICE_COUNT; warp++) begin
            for (int lane = 0; lane < LANES; lane++) begin
                lane_pc_flat[((warp * LANES + lane) * INSN_ADDR) +: INSN_ADDR] =
                    lane_pc_q[warp][lane];
            end
        end
    end

    assign o_dbg_lane_pc     = lane_pc_flat;
    assign o_dbg_halted      = halted_q;
    // A load fault may halt lanes after their next instruction was fetched.
    // Such buffered lanes must not execute after the pending bit is cleared.
    // A pipelined instruction left the instruction buffer before a younger instruction (a faulting memory
    // access, a faulting FP64 instruction) could halt its lanes: its replay executes every lane it was
    // collected with, as an older instruction already in the FP backend completes.
    assign group_mask_q = fetch_rsp_mask &
        ~(pipe_replay ? {LANES{1'b0}} : halted_q[(int'(group_warp_q) * LANES) +: LANES]);
    assign group_pc_q   = fetch_rsp_pc;
    // A single-warp build has no warp selection. Make this structural rather
    // than relying on propagation of a reset-state invariant through fetch.
    assign group_warp_q = (SLICE_COUNT == 1) ? '0 : fetch_rsp_warp;
    assign o_dbg_active_mask = fetch_rsp_valid ? group_mask_q : '0;
    assign o_dbg_active_warp = group_warp_q;
    assign o_dbg_state       = 4'(state_q);

    Gpu_warpScheduler #(
        .LANES    (SL),
        .WARPS    (STREAMS),
        .INSN_ADDR(INSN_ADDR),
        .GROUP_POLICY(GROUP_POLICY),
        .MINPC_GUARD(MINPC_GUARD),
        .LANE_W   (SLANE_W),
        .WARP_W   (STREAM_W)
    ) u_scheduler (
        .i_clk          (i_clk),
        .i_rst          (i_rst),
        .i_lane_valid   ((~halted_q) & (~collective_blocked_lanes) &
                         (~fetch_busy_lanes) & (~frep_wait_lanes)),
        .i_lane_pc      (lane_pc_flat),
        .i_advance      (sched_advance),
        .o_group_valid  (sched_group_valid),
        .o_group_mask   (sched_group_mask),
        .o_group_pc     (sched_group_pc),
        .o_group_leader (sched_group_leader),
        .o_group_warp   (sched_group_warp),
        .o_guard_fire   (sched_guard_fire)
    );

    assign fetch_req_valid = (state_q != CORE_LSU_WAIT) && sched_group_valid;
    assign fetch_req_fire  = fetch_req_valid && fetch_req_ready;
    assign sched_advance   = fetch_req_fire;

    // Issue events (o_perf_*): every stream instruction leaves the instruction buffer once, through
    // ib_pop (primary, with the lanes of the beats executed since its last presentation began) or
    // ib_pop2 (memory); a pop retires the head of its stream, whose PC the buffer reports. With
    // WARP_SLICES > 1 a presentation can end in a yield after some beats executed: those beats are a
    // yield event, and the head is presented again for the rest. A pipelined instruction (it left the
    // buffer through ib_pop3 at collection) is reported on the primary port when its last beat replays,
    // with its snapshot's PC and lanes: one instruction executes per cycle, so this never meets ib_pop.
    logic [STREAMS*INSN_ADDR-1:0] dbg_head_pc;
`ifdef SYNTHESIS
    assign {o_perf_start, o_perf_guard, o_perf_start_stream, o_perf_pop_valid, o_perf_pop_stream, o_perf_pop_pc, o_perf_pop_mask,
            o_perf_pop2_valid, o_perf_pop2_stream, o_perf_pop2_pc, o_perf_pop2_mask,
            o_perf_yield_valid, o_perf_yield_stream, o_perf_yield_pc, o_perf_yield_mask} = '0;
`else
    assign o_perf_start       = sched_advance;
    assign o_perf_guard       = sched_guard_fire;
    assign o_perf_start_stream = SLICE_W'(sched_group_warp);
    logic perf_pipe;
    assign perf_pipe = pipe_replay && execute_fire && replay_last;
    assign o_perf_pop_valid   = perf_pipe || (ib_pop && (ib_pop_mask != '0));
    assign o_perf_pop_stream  = perf_pipe ? SLICE_W'(int'(rf_snapshot.warp) / BEATS) : SLICE_W'(ib_pop_warp);
    assign o_perf_pop_pc      = perf_pipe ? rf_snapshot.pc : dbg_head_pc[int'(ib_pop_warp)*INSN_ADDR +: INSN_ADDR];
    assign o_perf_pop_mask    = perf_pipe ? (LANES*WARP_SLICES)'(rf_snapshot.mask) : ib_pop_mask;
    always_ff @(posedge i_clk) if (i_rst && perf_pipe)
        assert(!ib_pop) else $fatal(1, "GPU issue events: a pipelined replay beside a primary pop");
    assign o_perf_pop2_valid  = ib_pop2 && (ib_pop2_mask != '0);
    assign o_perf_pop2_stream = SLICE_W'(ib_pop2_warp);
    assign o_perf_pop2_pc     = dbg_head_pc[int'(ib_pop2_warp)*INSN_ADDR +: INSN_ADDR];
    assign o_perf_pop2_mask   = ib_pop2_mask;
    assign o_perf_yield_valid = perf_yield;
    assign o_perf_yield_stream = SLICE_W'(perf_yield_stream);
    assign o_perf_yield_pc    = dbg_head_pc[int'(perf_yield_stream)*INSN_ADDR +: INSN_ADDR];
    assign o_perf_yield_mask  = perf_yield_mask;
    // With one beat the primary pop is the executed instruction itself.
    always_ff @(posedge i_clk) if (i_rst && BEATS == 1 && o_perf_pop_valid)
        assert(o_perf_pop_pc == group_pc_q)
            else $fatal(1, "GPU issue events: popped head PC %h differs from the executed PC %h",
                        o_perf_pop_pc, group_pc_q);
`endif

    // The scheduler only starts streams: a warp with an active stream (or
    // a request still in flight) is withheld until its stream ends, then
    // its lanes are regrouped by PC.
    for (genvar w = 0; w < STREAMS; w++) begin : g_busy
        assign fetch_busy_lanes[w*SL +: SL] = {SL{ibuf_warp_busy[w]}};
    end
    // WARP_SLICES: the buffer sees streams of SL lanes; the flat lane vector (warp*LANES+lane)
    // is already in stream order (stream*SL + beat*LANES + lane).
    Gpu_warpIBuffer #(
        .LANES         (SL),
        .WARPS         (STREAMS),
        .WARP_W        (STREAM_W),
        .INSN_ADDR     (INSN_ADDR),
        .INSN_MEM_DEPTH(INSN_MEM_DEPTH),
        .EXTERNAL_MEM  (EXTERNAL_MEM),
        .INSN_FILEPATH (INSN_FILEPATH),
        .READ_REG_ADDR (REG_ADDR),
        .DEPTH         (FETCH_IBUF_DEPTH),
        .FETCH_WIDTH   (FETCH_IBUF_WIDTH),
        .FETCH_HANDSHAKE(FETCH_HANDSHAKE),
        .FETCH_ALIGN   (FETCH_ALIGN),
        .MEMORY_FP64   (ENABLE_FP64),
        .FREP          (FREP)
    ) u_fetch (
        .i_clk             (i_clk),
        .i_rst             (i_rst),
        .i_imem_we         (i_imem_we),
        .i_imem_waddr      (i_imem_waddr),
        .i_imem_wdata      (i_imem_wdata),
        .i_start_valid     (fetch_req_valid),
        .o_start_ready     (fetch_req_ready),
        .i_start_pc        (sched_group_pc),
        .i_start_warp      (sched_group_warp),
        .o_warp_busy       (ibuf_warp_busy),
        .o_dbg_head_pc     (dbg_head_pc),
        .i_lane_pc         (lane_pc_flat),
        .i_lane_valid      ((~halted_q) & (~collective_blocked_lanes) & (~frep_wait_lanes)),
        .o_rsp2_valid(s2_valid),.i_rsp2_ready(s2_ready),
        .o_rsp2_pc(s2_pc),
        .o_rsp2_instr(s2_instr),.o_rsp2_mask(s2_mask),.o_rsp2_warp(s2_stream),
        .o_rsp2_select(s2_select),.o_head_instr(s2_head_instr),.o_head_lanes(s2_head_lanes),
        .o_rsp_valid       (s_rsp_valid),
        .i_rsp_ready       (s_rsp_ready),
        .o_rsp_pc          (s_rsp_pc),
        .o_rsp_instr       (s_rsp_instr),
        .o_rsp_mask        (s_rsp_mask),
        .o_rsp_warp        (s_rsp_warp),
        .o_rsp_rs1_select  (raw_fetch_rs1_select),
        .o_rsp_rs2_select  (raw_fetch_rs2_select),
        .o_next_rsp_valid  (s_next_valid),
        .o_next_rsp_warp   (s_next_warp),
        .o_next_rsp_instr  (s_next_instr),
        .o_next_rsp2_valid (s_next2_valid),
        .o_next_rsp2_warp  (s_next2_warp),
        .o_next_rsp2_instr (s_next2_instr),
        .o_next_rsp2_mask  (s_next2_mask),
        .i_pop             (ib_pop),
        .i_pop_warp        (ib_pop_warp),
        .i_pop_mask        (ib_pop_mask),
        .i_pop2            (ib_pop2),
        .i_pop2_warp       (ib_pop2_warp),
        .i_pop2_mask       (ib_pop2_mask),
        .i_pop3            (ib_pop3),
        .i_pop3_warp       (ib_pop3_warp),
        .i_pop3_mask       (ib_pop3_mask),
        .i_collect         (ib_collect),
        .i_uncollect       (ib_uncollect),
        .i_uncollect_warp  (ib_uncollect_warp),
        .o_ext_imem_raddr  (o_ext_imem_raddr),
        .i_ext_imem_rdata  (i_ext_imem_rdata),
        .o_fetch_valid     (o_fetch_req_valid),
        .o_fetch_addr      (o_fetch_req_addr),
        .o_fetch_warp      (fetch_req_stream),
        .i_fetch_ready     (i_fetch_req_ready),
        .i_lp_active       (lp_active),
        .i_lp_inner        (lp_inner),
        .i_lp_start        (lp_start_flat),
        .i_lp_end          (lp_end_flat),
        .i_lp_rep          (lp_rep_flat),
        .i_lp_rem          (lp_rem_flat),
        .i_lp_stagger      (lp_stagger_flat),
        .i_lp_scount       (lp_scount_flat)
    );
    assign o_fetch_req_stream = SLICE_W'(fetch_req_stream);
    if (BEATS == 1) begin : g_one_beat
        assign raw_fetch_rsp_valid = s_rsp_valid;
        assign raw_fetch_rsp_pc = s_rsp_pc;
        assign raw_fetch_rsp_instr = s_rsp_instr;
        assign raw_fetch_rsp_mask = s_rsp_mask;
        assign raw_fetch_rsp_warp = s_rsp_warp;
        assign s_rsp_ready = raw_fetch_rsp_ready;
        assign ib_pop = execute_fire && !pipe_replay;
        assign ib_pop_warp = group_warp_q;
        assign ib_pop_mask = group_mask_q;
        assign ib_collect = rf_collect_fire && !pipe_collect;
        assign pipe_whole = 1'b1;
        assign ib_uncollect = yield_fire && rf_replay;
        assign ib_uncollect_warp = group_warp_q;
        assign beat_hold = 1'b0;
        assign perf_yield = 1'b0;
        assign perf_yield_stream = '0;
        assign perf_yield_mask = '0;
    end else begin : g_beats
        // Beat front: the stream instruction is offered to the core beat by beat, beat j being
        // warp BEATS*s+j with lanes j*LANES.. of the stream mask; an empty beat is skipped. A wide RF
        // command takes the presented beat and the following beats that can join it (cmd_cover), so
        // the presentation continues at cmd_end. The stream head leaves the buffer (pop) once every
        // beat executed; while collected beats await their replay the stream stays blocked (collect).
        // A pipelined instruction is collected whole (pipe_whole: no beat of it executed, in this or an earlier
        // presentation (exec_q), none collected, and the command takes every remaining beat) and leaves at
        // collection (ib_pop3); its beats are not counted here. (A head whose earlier beats executed before a
        // yield keeps the one-instruction path, so that it leaves through the pop that retires those beats.)
        logic [BEAT_W-1:0] bf_beat_q, bf_cur;
        logic bf_last;
        logic [STREAM_W-1:0] raw_s, rep_s;
        logic [PEND_W-1:0] pend_q [0:STREAMS-1];
        logic [PEND_W-1:0] pend_n [0:STREAMS-1];
        logic [SL-1:0] emask_q [0:STREAMS-1];
        logic [SL-1:0] emask_n [0:STREAMS-1];
        logic [STREAMS-1:0] cons_q, exec_q;
        logic comp_rep, comp_dir;
        function automatic logic [SL-1:0] place(input logic [BEAT_W-1:0] beat, input logic [LANES-1:0] m);
            place = SL'(m) << (int'(beat) * LANES);
        endfunction
        // The presented beat: the first beat with lanes from bf_beat_q on; it is the last if no later
        // beat has lanes. (The head mask is stable until it is consumed, and a presentation never
        // continues past its last beat with lanes.)
        always_comb begin
            logic found;
            found = 1'b0;
            bf_cur = BEAT_W'(BEATS - 1);
            bf_last = 1'b1;
            for (int j = 0; j < BEATS; j++) begin
                if (found && s_beat_any[j]) bf_last = 1'b0;
                if (!found && j >= int'(bf_beat_q) && s_beat_any[j]) begin
                    found = 1'b1;
                    bf_cur = BEAT_W'(j);
                end
            end
        end
        assign raw_fetch_rsp_valid = s_rsp_valid;
        assign raw_fetch_rsp_pc = s_rsp_pc;
        assign raw_fetch_rsp_instr = s_rsp_instr;
        assign raw_fetch_rsp_mask = s_rsp_mask[int'(bf_cur)*LANES +: LANES];
        assign raw_fetch_rsp_warp = SLICE_W'({s_rsp_warp, bf_cur});
        assign raw_s = s_rsp_warp;
        assign rep_s = STREAM_W'(rf_snapshot.warp >> BEAT_W);
        // A beat that yields ends the presentation: nothing pops, and the buffer offers the head
        // again with the lanes still at its PC (lanes of an executed beat have moved on).
        assign s_rsp_ready = raw_fetch_rsp_ready &&
            (bf_last || (rf_collect_fire && cmd_rest) || (yield_fire && !rf_replay));
        assign beat_hold = raw_fetch_rsp_valid && pend_q[raw_s] != '0;
        assign comp_rep = rf_replay && fetch_rsp_ready && !pipe_replay;
        assign comp_dir = execute_fire && !rf_replay;
        assign pipe_whole = (bf_beat_q == '0) && (emask_q[raw_s] == '0) && (pend_q[raw_s] == '0) && !exec_q[raw_s] &&
            cmd_rest;
        assign ib_uncollect = 1'b0;
        assign ib_uncollect_warp = '0;
        // A consumption with nothing outstanding and no pop (a yield) clears the executed beats.
        assign perf_yield = s_rsp_ready && pend_n[raw_s] == '0 && emask_n[raw_s] != '0 &&
                            !(ib_pop && ib_pop_warp == raw_s) && !(ib_pop2 && ib_pop2_warp == raw_s);
        assign perf_yield_stream = raw_s;
        assign perf_yield_mask = emask_n[raw_s];
        always_comb begin
            for (int s = 0; s < STREAMS; s++) begin
                pend_n[s] = pend_q[s];
                emask_n[s] = emask_q[s];
            end
            if (rf_collect_fire && !pipe_collect)
                pend_n[raw_s] = pend_n[raw_s] + PEND_W'(1) + PEND_W'($countones(cmd_cover));
            if (comp_rep) begin
                pend_n[rep_s] = pend_n[rep_s] - PEND_W'(1);
                if (execute_fire) emask_n[rep_s] = emask_n[rep_s] | place(rb_cur, group_mask_q);
            end
            if (comp_dir) emask_n[raw_s] = emask_n[raw_s] | place(bf_cur, group_mask_q);
            ib_pop = 1'b0;
            ib_pop_warp = rep_s;
            ib_pop_mask = emask_n[rep_s];
            if (comp_rep && pend_n[rep_s] == '0 && cons_q[rep_s]) ib_pop = 1'b1;
            if (comp_dir && s_rsp_ready && pend_n[raw_s] == '0 && bf_last) begin
                ib_pop = 1'b1;
                ib_pop_warp = raw_s;
                ib_pop_mask = emask_n[raw_s];
            end
            ib_collect = s_rsp_ready && pend_n[raw_s] != '0;
        end
        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) begin
                bf_beat_q <= '0;
                cons_q <= '0;
                exec_q <= '0;
                for (int s = 0; s < STREAMS; s++) begin
                    pend_q[s] <= '0;
                    emask_q[s] <= '0;
                end
            end else begin
                // The presentation continues after the consumed beat, or after the beats a wide
                // command took (cmd_end is below BEATS here: otherwise the head was consumed).
                if (s_rsp_ready) bf_beat_q <= '0;
                else if (raw_fetch_rsp_ready)
                    bf_beat_q <= rf_collect_fire ? BEAT_W'(cmd_end) : bf_cur + BEAT_W'(1);
                for (int s = 0; s < STREAMS; s++) begin
                    logic popped, consumed;
                    popped = (ib_pop && int'(ib_pop_warp) == s) || (ib_pop2 && int'(ib_pop2_warp) == s);
                    consumed = s_rsp_ready && int'(raw_s) == s;
                    pend_q[s] <= pend_n[s];
                    // A consumption with nothing outstanding and no pop is a yield: the head is
                    // offered again (lanes that executed meanwhile no longer match its PC).
                    emask_q[s] <= (popped || (consumed && pend_n[s] == '0)) ? '0 : emask_n[s];
                    if (popped) cons_q[s] <= 1'b0;
                    else if (consumed && pend_n[s] != '0) cons_q[s] <= 1'b1;
                    // A beat of the head executed (until the head leaves the buffer).
                    if (popped || (ib_pop3 && int'(ib_pop3_warp) == s)) exec_q[s] <= 1'b0;
                    else if (execute_fire && !pipe_replay && int'(group_warp_q) / BEATS == s) exec_q[s] <= 1'b1;
                end
            end
        end
`ifndef SYNTHESIS
        always_ff @(posedge i_clk) if (i_rst) begin
            assert(!(ib_pop && ib_pop2 && ib_pop_warp == ib_pop2_warp))
                else $fatal(1, "GPU beats: two pops of one stream");
            if (comp_rep) assert(pend_q[rep_s] != '0) else $fatal(1, "GPU beats: replay without a collected beat");
            if (rf_collect_fire && rf_overlap_candidate)
                assert(raw_s != rep_s || (pipe_replay && pipe_collect))
                    else $fatal(1, "GPU beats: overlap collect of the replaying stream");
            if (pipe_collect) assert(pend_n[raw_s] == '0) else $fatal(1, "GPU beats: pipelined collection with beats outstanding");
            if (raw_fetch_rsp_valid)
                assert(s_beat_any[bf_cur]) else $fatal(1, "GPU beats: presented beat without lanes");
            if (raw_fetch_rsp_ready && !s_rsp_ready && rf_collect_fire)
                assert(int'(cmd_end) > int'(bf_cur) && int'(cmd_end) < BEATS)
                    else $fatal(1, "GPU beats: wide command end out of range");
            for (int s = 0; s < STREAMS; s++)
                assert(int'(pend_q[s]) <= BEATS) else $fatal(1, "GPU beats: outstanding beats out of range");
        end
`endif
    end
    // Beats of the stream head with lanes, and the beats a command of the presented beat takes: every
    // later beat with lanes up to the first one that cannot join (beat_join is 0 without g_wide).
    for (genvar j = 0; j < BEATS; j++) begin : g_beat_any
        assign s_beat_any[j] = |s_rsp_mask[j*LANES +: LANES];
    end
    always_comb begin
        logic stop;
        int cur;
        stop = 1'b0;
        cmd_cover = '0;
        cmd_end = (BEAT_W+1)'(BEATS);
        cur = (BEATS > 1) ? int'(raw_fetch_rsp_warp[BEAT_W-1:0]) : 0;
        for (int j = 0; j < BEATS; j++)
            if (j > cur && !stop && s_beat_any[j]) begin
                if (beat_join[j]) cmd_cover[j] = 1'b1;
                else begin
                    stop = 1'b1;
                    cmd_end = (BEAT_W+1)'(j);
                end
            end
    end
    assign cmd_rest = cmd_end == (BEAT_W+1)'(BEATS);
    assign cmd_wide = |cmd_cover;

    Gpu_decoder #(.SSR(SSR), .FREP(FREP)) u_decoder (
        .instr(fetch_rsp_instr),
        .dec  (base_dec)
    );
    generate if(ENABLE_FP64)begin:g_d_decode
        Gpu_fp64Decoder u_decode(.instr(fetch_rsp_instr),.base(base_dec),.dec(dec_pre));
    end else begin:g_no_d_decode
        assign dec_pre=base_dec;
    end endgenerate
    // SSR: an instruction that breaks a stream rule (Gpu_ssr p_illegal; or, while ssr is set, reading
    // ft2, writing ft0/ft1, an FP64 or collective naming ft0-ft2) is illegal: it halts its lanes.
    always_comb begin
        dec = dec_pre;
        if (SSR && dec_pre.legal && (ssr_bad || ssr_p_illegal)) dec.legal = 1'b0;
    end

    // An SSR element command is not an instruction of its stream: it neither pops nor moves lane PCs.
    assign ib_pop2=im_finish && !(SSR && ssr_c_imp);
    assign ib_pop2_warp=im_finish_stream;
    assign ib_pop2_mask=im_finish_mask;
    // Every memory instruction enters the memory admission unit from the buffer's second output;
    // the primary path never sees one. One-slot mode excludes every
    // simultaneous new primary instruction. Two-slot mode pairs only FP+MEM.
    assign primary_new_fp=(rf_collect_fire && (rf_overlap_candidate ? raw_dec.fp_req :
        ((dec.fp_req||dec.fp_helper||dec.fp64)&&!dec.load&&!dec.store&&!dec.fp64_load&&!dec.fp64_store))) ||
        (!rf_replay && ((d_start&&!dec.fp64_load&&!dec.fp64_store) ||
         (execute_fire&&(dec.fp_req||dec.fp_helper||convert_instruction))));
    assign primary_new_fire=(rf_collect_fire||primary_new_fp||(execute_fire&&!rf_replay))&&
        !front_seen_q[int'(raw_fetch_rsp_warp)/BEATS];
    // s2_claim: the offered memory instruction can be admitted now, apart from the unit's own
    // readiness, a memory drain hold and the issue-slot rule. It depends on registered state only,
    // so the idle admission unit drives the operand port for it already (blocking a primary integer
    // read in that cycle) and, on s2_grant (claim, no hold, slot), starts its first beat in the
    // cycle it is admitted. Neither depends on the unit's cmd_ready.
    assign s2_grant=s2_valid && s2_claim && !mem_hold && ((ISSUE_SLOTS==2 && primary_new_fp) || !primary_new_fire);
    assign s2_ready=im_cmd_ready && s2_claim && !mem_hold && ((ISSUE_SLOTS==2 && primary_new_fp) || !primary_new_fire) &&
        !ssr_sel;
    // SSR: the engine's element commands share the admission unit's command port with the buffer's
    // memory instructions, alternating when both are offered (ssr_rr_q). They are not architectural
    // instructions (no issue slot) and are not held by a memory drain hold (a FENCE may wait for the
    // write stream; it does not raise the hold then, see drain_ready). The selection uses registered
    // state only, like s2_claim.
    assign ssr_sel=SSR && ssr_o_valid && (!(s2_valid && s2_claim) || ssr_rr_q);
    assign im_take=ssr_sel ? im_cmd_ready : (s2_valid && s2_ready);
    always_ff @(posedge i_clk or negedge i_rst)begin
        if(!i_rst)ssr_rr_q<=1'b0;
        else if(SSR && ssr_sel && im_cmd_ready)ssr_rr_q<=1'b0;
        else if(SSR && s2_valid && s2_ready)ssr_rr_q<=1'b1;
    end
    assign issue_pair_fire=s2_valid&&s2_ready&&primary_new_fp &&
        !front_seen_q[int'(raw_fetch_rsp_warp)/BEATS];
    always_ff @(posedge i_clk or negedge i_rst)begin
        if(!i_rst)front_seen_q<='0;
        else begin
            if(primary_new_fire)front_seen_q[int'(raw_fetch_rsp_warp)/BEATS]<=1'b1;
            if(ib_pop)front_seen_q[ib_pop_warp]<=1'b0;
            if(ib_pop2)front_seen_q[ib_pop2_warp]<=1'b0;
            if(ib_pop3)front_seen_q[ib_pop3_warp]<=1'b0;
        end
    end
    // Give the bounded address capture priority over a new primary integer
    // read, while preserving any previously held LSU request. Replay operands
    // are snapshots and do not use this port. The normal issue-valid gates use
    // load_policy_block, so a displaced raw instruction cannot launch an
    // operation with the side context's operands.
    assign im_xport=im_operands_valid && !(SSR && ssr_c_imp);
    assign im_blocks_primary=im_xport&&!rf_replay&&(dec.read_x_rs1||dec.read_x_rs2);
    // Whether a memory instruction's beat in warp w (lanes m) can start: a word/half/byte load
    // needs room in its warp's loads in flight (as a load on the primary path); stores, FLD and
    // FSD wait for every load of the warp. The per-register checks cover the source of FSW and FSD
    // and the destination of FLW and FLD, for FSD and FLD both words of the pair (rs2|1, rd|1); the
    // destination of FLW and FLD also waits while an older pipelined instruction still has to read it
    // (pipe_war). The memory admission unit takes an instruction only when its first beat can start, and
    // checks every beat again before it starts.
    function automatic logic mem_beat_ready(input logic ld, st, fp, dbl,
        input logic [REG_ADDR-1:0] rs1, rs2, rd, input logic [SLICE_W-1:0] w, input logic [LANES-1:0] m);
        logic r;
        logic [REG_ADDR-1:0] rs2_odd, rd_odd;
        rs2_odd=rs2|REG_ADDR'(1);
        rd_odd=rd|REG_ADDR'(1);
        // SSR: stream loads in flight share the warp's load budget.
        r=(ld && !dbl && GS_MODE) ? int'(load_occ[w]) + (SSR ? int'(ssr_inflight[w]) : 0) < int'(LOADS_PER_SLICE) :
                (!load_busy_w[w] && !rf_load_any[w] && !(SSR && ld && !dbl && ssr_inflight[w] != '0));
        for(int l=0;l<LANES;l++)if(m[l])begin
            if(rs1!='0 && (x_load_busy_q[w][rs1][l]||x_mul_busy_q[w][rs1][l]||x_convert_busy_q[w][rs1][l]))r=0;
            if(st&&!fp && rs2!='0 && (x_load_busy_q[w][rs2][l]||x_mul_busy_q[w][rs2][l]||
                x_convert_busy_q[w][rs2][l]))r=0;
            if(st&&fp && (f_rf_busy_q[w][rs2][l]||f_load_busy_q[w][rs2][l]||f_fp_busy_q[w][rs2][l]||
                f_convert_busy_q[w][rs2][l]))r=0;
            if(ld&&fp && (f_rf_busy_q[w][rd][l]||f_load_busy_q[w][rd][l]||f_fp_busy_q[w][rd][l]||
                f_convert_busy_q[w][rd][l]))r=0;
            if(ld&&!fp && rd!='0 && (x_load_busy_q[w][rd][l]||x_mul_busy_q[w][rd][l]||
                x_convert_busy_q[w][rd][l]))r=0;
            if(st&&dbl && (f_rf_busy_q[w][rs2_odd][l]||f_load_busy_q[w][rs2_odd][l]||f_fp_busy_q[w][rs2_odd][l]||
                f_convert_busy_q[w][rs2_odd][l]))r=0;
            if(ld&&dbl && (f_rf_busy_q[w][rd_odd][l]||f_load_busy_q[w][rd_odd][l]||f_fp_busy_q[w][rd_odd][l]||
                f_convert_busy_q[w][rd_odd][l]))r=0;
        end
        if(ld&&fp && pipe_war(w,rd,m,dbl))r=0;
        return r;
    endfunction
    always_comb begin
        im_operands_ready=(SSR && ssr_c_imp) ? ssr_c_ready : (im_xport && mem_beat_ready(im_load,im_store,im_fp,im_double,
            im_rs1,im_rs2,im_rd,im_warp,im_mask));
        // RF_SRAM: and its integer operands are the ones read (always, as it has the port; asserted below).
        if (RF_SRAM && !(SSR && ssr_c_imp) && !xrf_im_ok) im_operands_ready=1'b0;
    end
    // The memory head of every stream is decoded and checked (s2_stream_claim) beside the buffer's
    // round-robin selection, which then only selects the result: the offered instruction's decode
    // and scoreboard checks are not behind the selection of its stream.
    for(genvar s=0;s<STREAMS;s++)begin:g_issue2_stream
        gpu_decode_t base;
        Gpu_decoder u_decode(.instr(s2_head_instr[s*32+:32]),.dec(base));
        if(ENABLE_FP64)begin:g_d_decode
            Gpu_fp64Decoder d(.instr(s2_head_instr[s*32+:32]),.base(base),.dec(s2_stream_dec[s]));
        end else assign s2_stream_dec[s]=base;
        always_comb s2_stream_claim[s]=s2_stream_dec[s].legal && !front_seen_q[s] &&
            (s2_stream_dec[s].load||s2_stream_dec[s].store||s2_stream_dec[s].fp64_load||s2_stream_dec[s].fp64_store) &&
            mem_beat_ready(s2_stream_dec[s].load||s2_stream_dec[s].fp64_load,
                s2_stream_dec[s].store||s2_stream_dec[s].fp64_store,
                s2_stream_dec[s].mem_fp||s2_stream_dec[s].fp64_load||s2_stream_dec[s].fp64_store,
                s2_stream_dec[s].fp64_load||s2_stream_dec[s].fp64_store,
                s2_stream_dec[s].rs1,s2_stream_dec[s].rs2,s2_stream_dec[s].rd,
                SLICE_W'(s*BEATS),s2_head_lanes[s*SL+:LANES]);
    end
    always_comb begin
        s2_dec='0;
        s2_claim=1'b0;
        for(int s=0;s<STREAMS;s++)if(s2_select[s])begin
            s2_dec=s2_dec|s2_stream_dec[s];
            s2_claim=s2_claim|s2_stream_claim[s];
        end
    end
    assign o_cluster_rf_sr_warp=im_warp;
    assign o_cluster_rf_sr_reg=im_rs2;
    assign o_cluster_rf_sr_mask=im_mask;
    assign o_cluster_rf_sr_double=im_double;
    assign im_cmd_stream=ssr_sel ? ssr_o_ctx : s2_stream;
    if(1)begin:g_issue_memory
        Gpu_issueMem #(.LANES(LANES),.BEATS(BEATS),.SLICE_W(SLICE_W),.STREAM_W(STREAM_W),
            .INSN_ADDR(INSN_ADDR),.DATA_ADDR(DATA_ADDR),.DATA_MEM_DEPTH(DATA_MEM_DEPTH),
            .REG_ADDR(REG_ADDR),.FLEN(FLEN),.EXTERNAL_MEM(EXTERNAL_MEM),.DSIDE(DSIDE),
            .TCDM_BASE(TCDM_BASE),.TCDM_BYTES(TCDM_BYTES),.DMA_BASE(DMA_BASE),.SYNC_OPERANDS(RF_SRAM)) unit(
            .clk(i_clk),.rst_n(i_rst),.cmd_valid(ssr_sel ? im_cmd_ready : (s2_valid&&s2_ready)),
            .cmd_offer(ssr_sel || (s2_valid&&s2_claim)),.cmd_grant(ssr_sel || s2_grant),.cmd_ready(im_cmd_ready),
            .cmd_implicit(ssr_sel),.cmd_fault(!ssr_sel && s2_ssr_fault),.cmd_operands(ssr_sel || xrf_cmd_ok ||
                ((s2_mask[LANES-1:0] & ~halted_q[int'(im_cmd_stream)*SL+:LANES]) == '0)),
            .cmd_dec(ssr_sel ? ssr_dec : s2_dec),.cmd_stream(im_cmd_stream),.cmd_pc(s2_pc),
            .cmd_mask(ssr_sel ? ssr_o_mask : s2_mask),
            .cmd_live_mask(~halted_q[int'(im_cmd_stream)*SL+:SL]),
            .live_mask(~halted_q[int'(im_stream)*SL+:SL]),
            .busy(im_busy),.stream(im_stream),.finish(im_finish),.finish_stream(im_finish_stream),.finish_pc(im_pc),
            .finish_mask(im_finish_mask),.fault_mask(im_fault_mask),
            .operands_valid(im_operands_valid),.operands_ready(im_operands_ready),
            .operand_warp(im_warp),.rs1(im_rs1),.rs2(im_rs2),.rd(im_rd),
            .load(im_load),.store(im_store),.mem_fp(im_fp),.is_double(im_double),.active_mask(im_mask),
            .x1(im_x1),.x2(im_x2),
            .next_operands(im_next_operands),.next_idle(im_next_idle),.next_stream(im_next_stream),.next_rs1(im_next_rs1),
            .next_rs2(im_next_rs2),.next_rs2_read(im_next_rs2_read),
            .source_valid(o_cluster_rf_sr_valid),.source_ready(i_cluster_rf_sr_ready),
            .source_done_valid(i_cluster_rf_sr_done_valid),.source_done_ready(o_cluster_rf_sr_done_ready),
            .source_data(i_cluster_rf_sr_data),.req_valid(im_req_valid),.req_ready(im_req_ready),
            .req_side(im_req_side),.req_size(im_size),.req_unsigned(im_unsigned),.req_mask(im_req_mask),
            .req_addr(im_addr),.req_data(im_data),.rsp_valid(lsu_rsp_valid&&im_rsp_match),
            .rsp_ready(im_rsp_ready),.rsp_fault(lsu_rsp_fault_mask),.rsp_data(lsu_rsp_data),
            .wb_valid(im_wb_valid),.wb_ready(im_wb_ready),.wb_mask(im_wb_mask),.wb_data(im_wb_data));
    end

    // SSR element commands take their addresses and store data from the engine (x1/x2 override).
    assign im_x1=(SSR && ssr_c_imp) ? ssr_c_addr : x_read_rs1_data;
    assign im_x2=(SSR && ssr_c_imp) ? ssr_c_wdata : x_read_rs2_data;
    // The memory admission unit has priority on the integer read port; a replay takes its integer
    // operands from the snapshot.
    // RF_SRAM: the primary path reads only for the raw head (a replay's operands are the snapshot), whose beat
    // comes from registers, so the slice selected after the arrays is the raw head's.
    assign xrf_read_warp = im_xport ? im_warp : (RF_SRAM ? raw_fetch_rsp_warp : group_warp_q);
    assign xrf_rs1_select = im_xport ? (REG_COUNT'(1)<<im_rs1) : fetch_rs1_select;
    assign xrf_rs2_select = im_xport ? (REG_COUNT'(1)<<im_rs2) : fetch_rs2_select;
    Gpu_regFile #(
        .LANES        (LANES),
        .SLICES        (SLICE_COUNT),
        .REG_ADDR     (REG_ADDR),
        .RESET_STORAGE(RESET_STORAGE),
        .RF_SRAM      (RF_SRAM),
        .BEATS        (BEATS)
    ) u_xrf (
        .i_clk      (i_clk),
        .i_rst      (i_rst),
        .i_read_warp(xrf_read_warp),
        .i_rs1_select(xrf_rs1_select),
        .i_rs2_select(xrf_rs2_select),
        .i_next_en  (xrf_next_en),
        .i_next_stream(xrf_next_stream),
        .i_next_rs1 (xrf_next_rs1),
        .i_next_rs2 (xrf_next_rs2),
        .o_valid    (xrf_valid),
        .o_stream   (xrf_stream),
        .o_rs1      (xrf_rs1),
        .o_rs2      (xrf_rs2),
        .o_rs1_data (x_read_rs1_data),
        .o_rs2_data (x_read_rs2_data),
        .i_wb_mask  (x_wb_mask),
        .i_wb_warp  (x_wb_warp),
        .i_wb_rd    (x_wb_rd),
        .i_wb_data  (x_wb_data)
    );
    // RF_SRAM: the integer register file reads synchronously, so the read of a cycle is addressed in the cycle
    // before, for the consumer of that cycle. The memory admission unit keeps its priority on the port: when it
    // will be in its address state with an instruction's beat (im_next_operands), the read is its rs1 (and rs2
    // of an integer store) in its warp. Otherwise it is the instruction buffer's head of the next cycle (the
    // output register's next state), with the integer sources that its decode reads: that head is the primary
    // instruction then, unless a collected instruction replays (its operands are the snapshot). A consumer uses
    // the read data only when they are its operands (xrf_*_ok: same warp, registers read); the presented
    // instruction waits otherwise (xrf_blocks_primary, as im_blocks_primary for the flip-flop file), which
    // happens only while the memory admission unit has the port or a predicted load took the read (below;
    // simulation checks at the end of g_xrf_sync).
    function automatic logic xrf_holds(input logic [STREAM_W-1:0] s, input logic [31:0] instr,
        input logic read1, input logic read2);
        return (!read1 || (xrf_valid[0] && xrf_stream == s && xrf_rs1 == REG_ADDR'(instr[19:15]))) &&
               (!read2 || (xrf_valid[1] && xrf_stream == s && xrf_rs2 == REG_ADDR'(instr[24:20])));
    endfunction
    if (RF_SRAM) begin : g_xrf_sync
        gpu_decode_t next_base, next_dec;
        Gpu_decoder #(.SSR(SSR), .FREP(FREP)) u_next_decoder (.instr(s_next_instr), .dec(next_base));
        if (ENABLE_FP64) begin : g_d_decode
            Gpu_fp64Decoder u_decode (.instr(s_next_instr), .base(next_base), .dec(next_dec));
        end else begin : g_no_d_decode
            assign next_dec = next_base;
        end
        // When the unit will be idle and the buffer's predicted memory offer of the next cycle is a load with lanes
        // in its first beat, the read is that load's rs1, so that the unit can start the first beat in its accept
        // cycle as with the flip-flop file (Gpu_issueMem cmd_operands; a first beat without lanes needs no
        // operands). The load gets the read before the next head when it looks admissible now (mem_beat_ready on
        // the current scoreboards), as the flip-flop file gives an admissible offered load the port, and otherwise
        // only when the next head reads no integer register. A wrong prediction leaves the read unused.
        gpu_decode_t offer_base, offer_dec;
        logic head_reads, offer_load, offer_likely, offer_read;
        Gpu_decoder #(.SSR(SSR), .FREP(FREP)) u_offer_decoder (.instr(s_next2_instr), .dec(offer_base));
        if (ENABLE_FP64) begin : g_d_offer_decode
            Gpu_fp64Decoder u_decode (.instr(s_next2_instr), .base(offer_base), .dec(offer_dec));
        end else begin : g_no_d_offer_decode
            assign offer_dec = offer_base;
        end
        assign head_reads = s_next_valid && (next_dec.read_x_rs1 || next_dec.read_x_rs2);
        assign offer_load = BEATS > 1 && !im_next_operands && im_next_idle && s_next2_valid &&
            (s_next2_mask[LANES-1:0] != '0) && offer_dec.legal && offer_dec.load && !offer_dec.fp64_load;
        assign offer_likely = mem_beat_ready(1'b1, 1'b0, offer_dec.mem_fp, 1'b0, offer_dec.rs1, offer_dec.rs2,
            offer_dec.rd, SLICE_W'(int'(s_next2_warp) * BEATS), {LANES{1'b1}});
        assign offer_read = offer_load && (!head_reads || offer_likely);
        assign xrf_next_en = im_next_operands ? {im_next_rs2_read, 1'b1} : offer_read ? 2'b01 :
            ({next_dec.read_x_rs2, next_dec.read_x_rs1} & {2{s_next_valid}});
        assign xrf_next_stream = im_next_operands ? im_next_stream : offer_read ? s_next2_warp : s_next_warp;
        assign xrf_next_rs1 = im_next_operands ? im_next_rs1 :
            REG_ADDR'(offer_read ? s_next2_instr[19:15] : s_next_instr[19:15]);
        assign xrf_next_rs2 = im_next_operands ? im_next_rs2 : REG_ADDR'(s_next_instr[24:20]);
        assign xrf_cmd_ok = xrf_valid[0] && xrf_stream == s2_stream && xrf_rs1 == s2_dec.rs1;
        // The presented instruction is the raw head unless a collected instruction replays.
        assign xrf_head_ok = xrf_holds(s_rsp_warp, raw_fetch_rsp_instr, dec.read_x_rs1, dec.read_x_rs2);
        assign xrf_raw_ok = xrf_holds(s_rsp_warp, raw_fetch_rsp_instr, raw_dec.read_x_rs1, raw_dec.read_x_rs2);
        assign xrf_im_ok = xrf_valid[0] && int'(xrf_stream) == int'(im_warp) / BEATS && xrf_rs1 == im_rs1 &&
            (!(im_store && !im_fp) || (xrf_valid[1] && xrf_rs2 == im_rs2));
        assign xrf_blocks_primary = !rf_replay && !xrf_head_ok;
`ifndef SYNTHESIS
        // The read of each cycle is the one its consumer needs: the memory admission unit always finds its
        // operands, and a primary head whose read was not given to the unit (its operand port or a predicted
        // load offer) finds its own.
        logic unit_q, head_q;
        always_ff @(posedge i_clk or negedge i_rst)
            if (!i_rst) begin
                unit_q <= 1'b0;
                head_q <= 1'b0;
            end else begin
                unit_q <= im_next_operands || offer_read;
                head_q <= !im_next_operands && !offer_read && head_reads;
            end
        always_ff @(posedge i_clk) if (i_rst) begin
            if (im_xport) assert(xrf_im_ok)
                else $fatal(1, "GPU RF_SRAM: memory admission operands x%0d/x%0d of slice %0d not read", im_rs1, im_rs2, im_warp);
            if (head_q)
                assert(raw_fetch_rsp_valid && xrf_stream == s_rsp_warp &&
                       xrf_rs1 == REG_ADDR'(raw_fetch_rsp_instr[19:15]) && xrf_rs2 == REG_ADDR'(raw_fetch_rsp_instr[24:20]))
                    else $fatal(1, "GPU RF_SRAM: the read for the primary head is not the head's");
            if (!unit_q && !rf_replay && fetch_rsp_valid) assert(xrf_head_ok)
                else $fatal(1, "GPU RF_SRAM: primary operands not read without a memory admission or offer read");
            if (!rf_replay && dec.legal && (rf_collect_fire || execute_fire || d_start) &&
                (dec.read_x_rs1 || dec.read_x_rs2))
                assert(xrf_head_ok) else $fatal(1, "GPU RF_SRAM: primary instruction used operands it did not read");
        end
`endif
    end else begin : g_xrf_comb
        assign xrf_next_en = '0;
        assign xrf_next_stream = '0;
        assign xrf_next_rs1 = '0;
        assign xrf_next_rs2 = '0;
        assign xrf_head_ok = 1'b1;
        assign xrf_raw_ok = 1'b1;
        assign xrf_im_ok = 1'b1;
        assign xrf_cmd_ok = 1'b1;
        assign xrf_blocks_primary = im_blocks_primary;
    end

    // A collected instruction keeps its stream blocked in the instruction buffer
    // until it executes, unless it is pipelined (it left the buffer at collection).
    // Other warps may enter fetch while its reads wait.
    // Snapshot integer operands as well: the fetch head can change meanwhile.
    assign fetch_rsp_valid = rf_replay || raw_fetch_rsp_valid;
    assign fetch_rsp_pc = rf_replay ? rf_snapshot.pc : raw_fetch_rsp_pc;
    assign fetch_rsp_instr = rf_replay ? rf_snapshot.instr : raw_fetch_rsp_instr;
    assign fetch_rsp_mask = rf_replay ? replay_mask : raw_fetch_rsp_mask;
    assign fetch_rsp_warp = rf_replay ? replay_warp : raw_fetch_rsp_warp;
    assign fetch_rs1_select = rf_replay ? (REG_COUNT'(1) << fetch_rsp_instr[19:15]) : raw_fetch_rs1_select;
    assign fetch_rs2_select = rf_replay ? (REG_COUNT'(1) << fetch_rsp_instr[24:20]) : raw_fetch_rs2_select;
    assign x_rs1_data = rf_replay ? rf_snapshot.x1 : x_read_rs1_data;
    assign x_rs2_data = rf_replay ? rf_snapshot.x2 : x_read_rs2_data;
    // During a replay only an overlapped collection consumes the raw head.
    assign raw_fetch_rsp_ready = rf_replay ? rf_collect_fire
                                           : (rf_collect_fire || fetch_rsp_ready);
    // Illegal encodings can still carry decoder source-use bits. They must
    // reach drain/halt without waiting for a command that cannot be admitted.
    assign rf_operands_ready = rf_replay || !dec.legal ||
        (dec.fp_helper && !helper_group_supported) ||
        !(dec.read_f_rs1 || dec.read_f_rs2 || dec.read_f_rs3);
    assign rf_collect_candidate = !rf_replay &&
        (state_q == CORE_EXECUTE) && raw_fetch_rsp_valid && dec.legal &&
        (!dec.fp_helper || helper_group_supported) &&
        (dec.read_f_rs1 || dec.read_f_rs2 || dec.read_f_rs3) &&
        !d_busy && !load_policy_block && !dependency_hazard && !pair_hazard && !csr_fp_wait &&
        !(unit_hold && (dec.fp_req || convert_instruction || dec.collective));

    // Adapter to the common banked FP RF of Gpu_partitionedCore: collection, replay of
    // collected instructions, FP writeback and acknowledgement tracking.
    localparam int COUNT_BITS = $clog2(TOTAL_LANES+1);
    logic [COUNT_BITS-1:0] collected_q;
    logic [REG_ADDR-1:0] load_rd_q [0:SLICE_COUNT-1];
    assign rf_snapshot = rf_snapshot_t'(i_cluster_rf_done_meta);
    // WARP_SLICES: a collected entry replays beat by beat (empty beats skipped); its RF entry
    // leaves the collector with the last beat.
    if (BEATS > 1) begin : g_replay_beats
        // The first beat with lanes from rbeat_q on; the last if no later beat has lanes.
        always_comb begin
            logic found;
            found = 1'b0;
            rb_cur = BEAT_W'(BEATS - 1);
            replay_last = 1'b1;
            for (int j = 0; j < BEATS; j++) begin
                if (found && (|rf_snapshot.mask[j*LANES +: LANES])) replay_last = 1'b0;
                if (!found && j >= int'(rbeat_q) && (|rf_snapshot.mask[j*LANES +: LANES])) begin
                    found = 1'b1;
                    rb_cur = BEAT_W'(j);
                end
            end
        end
    end else begin : g_replay_one
        assign rb_cur = '0;
        assign replay_last = 1'b1;
    end
    assign replay_warp = rf_snapshot.warp + SLICE_W'(rb_cur);
    assign replay_mask = rf_snapshot.mask[int'(rb_cur)*LANES +: LANES];
    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) rbeat_q <= '0;
        else if (rf_replay && fetch_rsp_ready) rbeat_q <= replay_last ? '0 : rb_cur + BEAT_W'(1);
    end
    assign rf_replay = i_cluster_rf_done_valid && (!d_busy||d_replay_q) && !raw_int_first;
    assign rf_collect_fire = o_cluster_rf_cmd_valid && i_cluster_rf_cmd_ready;
    // Collector readiness depends only on free slots, not cmd_valid.
    // Admission is a pulse, so a full collector can still present an older
    // completion without withdrawing an offered-but-unaccepted command.
    // An overlapped command (rf_overlap_candidate, only during a replay) carries the raw head;
    // it reads no integer register, so its integer snapshot is zero. It may belong to the replaying warp
    // only when the replay is pipelined (that replay changes no scoreboard entry of its warp: its destination
    // was reserved at collection) and the raw head is pipelined as well.
    assign rf_overlap_candidate = RF_COLLECT_OVERLAP && rf_replay && (state_q == CORE_EXECUTE) &&
        raw_fetch_rsp_valid && raw_dec.legal && raw_dec.fp_req && !raw_dec.fp_helper &&
        !raw_dec.load && !raw_dec.store && !raw_dec.read_x_rs1 && !raw_dec.read_x_rs2 &&
        !raw_dec.csr_fp && !raw_dec.collective &&
        (raw_dec.read_f_rs1 || raw_dec.read_f_rs2 || raw_dec.read_f_rs3) &&
        (((raw_warp & ~SLICE_W'(BEATS - 1)) != rf_snapshot.warp) || (pipe_replay && pipe_raw_ok)) && !d_busy &&
        !raw_hazard && !raw_load_block && !unit_hold_raw;
    assign o_cluster_rf_cmd_valid = (rf_collect_candidate || rf_overlap_candidate) && i_cluster_rf_cmd_ready;
    // WARP_SLICES: the command names the stream's first warp; its SL-lane mask holds the presented
    // beat's lanes in their place and, for a wide command, the live lanes of the beats it takes.
    logic [SLICE_W-1:0] cmd_warp_beat;
    logic [LANES-1:0] cmd_beat_mask;
    assign cmd_warp_beat = rf_overlap_candidate ? raw_warp : group_warp_q;
    assign cmd_beat_mask = rf_overlap_candidate ? raw_mask : group_mask_q;
    if (BEATS > 1) begin : g_cmd_beats
        always_comb begin
            cmd_mask_sl = SL'(cmd_beat_mask) << (int'(cmd_warp_beat[BEAT_W-1:0]) * LANES);
            for (int j = 0; j < BEATS; j++)
                if (cmd_cover[j]) cmd_mask_sl[j*LANES +: LANES] = beat_live[j];
        end
    end else begin : g_cmd_one
        assign cmd_mask_sl = cmd_beat_mask;
    end
    assign o_cluster_rf_cmd_warp = cmd_warp_beat & ~SLICE_W'(BEATS - 1);
    assign o_cluster_rf_cmd_mask = cmd_mask_sl;
    assign o_cluster_rf_cmd_read_sources = rf_overlap_candidate ?
        {raw_dec.read_f_rs3,raw_dec.read_f_rs2,raw_dec.read_f_rs1} :
        {dec.read_f_rs3,dec.read_f_rs2,dec.read_f_rs1};
    // An overlapped command is plain FP32 arithmetic: it reads no pair.
    assign o_cluster_rf_cmd_pair = rf_overlap_candidate ? 3'b000 : {pair_rs3,pair_rs2,pair_rs1};
    assign o_cluster_rf_cmd_rs1 = rf_overlap_candidate ? raw_dec.rs1 : dec.rs1;
    assign o_cluster_rf_cmd_rs2 = rf_overlap_candidate ? raw_dec.rs2 : dec.rs2;
    assign o_cluster_rf_cmd_rs3 = rf_overlap_candidate ? raw_dec.rs3 : dec.rs3;
    assign o_cluster_rf_cmd_meta = rf_overlap_candidate ?
        {raw_fetch_rsp_instr,raw_fetch_rsp_pc,o_cluster_rf_cmd_warp,cmd_mask_sl,{2*LANES*32{1'b0}},
         pipe_eligible,pipe_free_tag} :
        {fetch_rsp_instr,group_pc_q,o_cluster_rf_cmd_warp,cmd_mask_sl,x_rs1_data,x_rs2_data,
         pipe_eligible,pipe_free_tag};
    // Intra-warp pipelining: the collected instruction is pipelined (pipe_eligible) if it is plain FP32
    // arithmetic, the command takes all of its remaining beats (pipe_whole), it names no SSR register, its
    // stream runs no FREP loop and a pipe_*_q entry is free. One entry per collector slot suffices (an entry
    // is freed with its slot), so pipe_free fails only in a cycle in which the collector frees and refills its
    // last slot; the instruction then takes the one-instruction path.
    always_comb begin
        pipe_free = 1'b0;
        pipe_free_tag = '0;
        for (int e = PIPE_N - 1; e >= 0; e--)
            if (pipe_mask_q[e] == '0) begin
                pipe_free = 1'b1;
                pipe_free_tag = PIPE_TAG_W'(e);
            end
    end
    logic pipe_lp_ok;
    assign pipe_lp_ok = !(FREP && lp_active[s_rsp_warp]);
    assign pipe_dir_ok = pipe_class(dec) && pipe_ssr_free(dec) && pipe_whole && pipe_lp_ok && pipe_free &&
        !(fetch_rsp_instr[14:12] == 3'b111 && frm_reserved_s[int'(group_warp_q) / BEATS]);
    assign pipe_raw_ok = RF_COLLECT_OVERLAP && pipe_class(raw_dec) && pipe_ssr_free(raw_dec) && pipe_whole &&
        pipe_lp_ok && pipe_free && !(raw_fetch_rsp_instr[14:12] == 3'b111 && frm_reserved_s[s_rsp_warp]);
    assign pipe_eligible = rf_overlap_candidate ? pipe_raw_ok : (rf_collect_candidate && pipe_dir_ok);
    assign pipe_collect = rf_collect_fire && pipe_eligible;
    assign pipe_replay = rf_replay && rf_snapshot.pipe;
    assign pipe_rd = rf_overlap_candidate ? raw_dec.rd : dec.rd;
    assign ib_pop3 = pipe_collect;
    assign ib_pop3_warp = s_rsp_warp;
    assign ib_pop3_mask = cmd_mask_sl;
    // Entry e: the stream, the lanes of the beats still to replay (0: free) and the sources.
    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            for (int e = 0; e < PIPE_N; e++) begin
                pipe_stream_q[e] <= '0;
                pipe_mask_q[e] <= '0;
                pipe_src_q[e] <= '0;
                pipe_read_q[e] <= '0;
            end
        end else begin
            if (pipe_replay && execute_fire)
                pipe_mask_q[rf_snapshot.tag][int'(rb_cur)*LANES +: LANES] <= '0;
            if (pipe_collect) begin
                pipe_stream_q[pipe_free_tag] <= STREAM_W'(int'(o_cluster_rf_cmd_warp) / BEATS);
                pipe_mask_q[pipe_free_tag] <= cmd_mask_sl;
                pipe_src_q[pipe_free_tag] <= {o_cluster_rf_cmd_rs3, o_cluster_rf_cmd_rs2, o_cluster_rf_cmd_rs1};
                pipe_read_q[pipe_free_tag] <= o_cluster_rf_cmd_read_sources;
            end
        end
    end
`ifndef SYNTHESIS
    // Observation only (directed checks): the memory admission unit's FLW/FLD and the raw head beside a replay
    // wait for an older pipelined reader of their destination.
    logic obs_war_mem, obs_war_raw;
    assign obs_war_mem = (im_xport && !(SSR && ssr_c_imp) && im_load && im_fp && pipe_war(im_warp, im_rd, im_mask, im_double)) ||
        (s2_valid && ((s2_dec.load && s2_dec.mem_fp) || s2_dec.fp64_load) &&
         pipe_war(SLICE_W'(int'(s2_stream) * BEATS), s2_dec.rd, s2_mask[LANES-1:0], s2_dec.fp64_load));
    assign obs_war_raw = rf_replay && raw_fetch_rsp_valid && raw_dec.legal && raw_dec.write_f &&
        pipe_war(raw_warp, raw_dec.rd, raw_mask, 1'b0);
    // Checks of the pipelining: a pipelined replay finds its entry with the lanes of the beat, never yields
    // and has its destination reserved; no RF write (result or load channel, both words of a pair write)
    // reaches a word an older pipelined instruction still has to read; one pop per stream and cycle, and
    // no other lane-PC update of the collected stream in the collection cycle.
    always_ff @(posedge i_clk) if (i_rst) begin
        if (pipe_collect) assert(pipe_free) else $fatal(1, "GPU pipelining: collection without a free entry");
        if (pipe_replay) begin
            assert(int'(pipe_stream_q[rf_snapshot.tag]) == int'(rf_snapshot.warp) / BEATS &&
                   pipe_mask_q[rf_snapshot.tag][int'(rb_cur)*LANES +: LANES] == replay_mask && pipe_class(dec))
                else $fatal(1, "GPU pipelining: replay of beat %0d without its entry %0d", rb_cur, rf_snapshot.tag);
            assert(!yield_fire) else $fatal(1, "GPU pipelining: a pipelined replay yielded");
        end
        if (pipe_replay && execute_fire)
            assert((f_fp_busy_q[group_warp_q][dec.rd] & group_mask_q) == group_mask_q)
                else $fatal(1, "GPU pipelining: replay of an unreserved destination");
        if ((|f_wb_mask) && !(SSR && ssr_push))
            assert(!pipe_war(f_wb_warp, f_wb_rd, f_wb_mask, o_cluster_rf_wb_pair))
                else $fatal(1, "GPU pipelining: FP result written to f%0d of slice %0d before an older reader", f_wb_rd, f_wb_warp);
        if (|lw_mask)
            assert(!pipe_war(lsu_rsp_warp, lsu_rsp_rd, lw_mask, 1'b0))
                else $fatal(1, "GPU pipelining: FP load written to f%0d of slice %0d before an older reader", lsu_rsp_rd, lsu_rsp_warp);
        if (im_wb_fire && im_fp)
            assert(!pipe_war(im_warp, im_rd, im_wb_mask, im_double))
                else $fatal(1, "GPU pipelining: FP load written to f%0d of slice %0d before an older reader", im_rd, im_warp);
        if (ib_pop3) begin
            assert(!(ib_pop && ib_pop_warp == ib_pop3_warp) && !(ib_pop2 && ib_pop2_warp == ib_pop3_warp))
                else $fatal(1, "GPU pipelining: two pops of one stream");
            assert(!(execute_fire && !pipe_replay && STREAM_W'(int'(group_warp_q) / BEATS) == ib_pop3_warp))
                else $fatal(1, "GPU pipelining: another lane-PC update of the collected stream");
        end
    end
`endif
    assign o_cluster_rf_done_ready = rf_replay && fetch_rsp_ready && replay_last;
    // SSR: a source naming ft0/ft1 while ssr is set takes the stream's current element of each lane of
    // the beat (an FP32 value) instead of the collected register.
    logic ssr_sub1, ssr_sub2, ssr_sub3;
    assign ssr_sub1 = SSR && ssr_p_on && dec_pre.read_f_rs1 && dec_pre.rs1[4:1] == '0;
    assign ssr_sub2 = SSR && ssr_p_on && dec_pre.read_f_rs2 && dec_pre.rs2[4:1] == '0;
    assign ssr_sub3 = SSR && ssr_p_on && dec_pre.read_f_rs3 && dec_pre.rs3[4:1] == '0;
    assign f_low_rs1 = ssr_sub1 ? (dec_pre.rs1[0] ? ssr_data1 : ssr_data0) :
        i_cluster_rf_done_values[(0*SL + int'(rb_cur)*LANES)*32 +: LANES*32];
    assign f_low_rs2 = ssr_sub2 ? (dec_pre.rs2[0] ? ssr_data1 : ssr_data0) :
        i_cluster_rf_done_values[(1*SL + int'(rb_cur)*LANES)*32 +: LANES*32];
    assign f_low_rs3 = ssr_sub3 ? (dec_pre.rs3[0] ? ssr_data1 : ssr_data0) :
        i_cluster_rf_done_values[(2*SL + int'(rb_cur)*LANES)*32 +: LANES*32];
    // The odd words of the pair sources (FLEN 64; a D instruction never takes an SSR stream element).
    assign f_high_rs1 = i_cluster_rf_done_high[(0*SL + int'(rb_cur)*LANES)*32 +: LANES*32];
    assign f_high_rs2 = i_cluster_rf_done_high[(1*SL + int'(rb_cur)*LANES)*32 +: LANES*32];
    assign f_high_rs3 = i_cluster_rf_done_high[(2*SL + int'(rb_cur)*LANES)*32 +: LANES*32];
    assign o_cluster_rf_wb_valid = (|f_wb_mask) && !(SSR && ssr_push);
    assign o_cluster_rf_wb_mask = f_wb_mask;
    assign o_cluster_rf_wb_warp = f_wb_warp;
    assign o_cluster_rf_wb_rd = f_wb_rd;
    assign o_cluster_rf_wb_data = f_full_wb;
    // The D result of a double destination writes its pair (FLEN 64; the D write owns the channel then).
    assign o_cluster_rf_wb_pair = execute_fire && pair_rd;
    assign rf_wb_ready = i_cluster_rf_wb_ready;
    assign rf_wb_idle = i_cluster_rf_wb_idle;
    assign o_cluster_rf_lw_valid = (|lw_mask)||(im_wb_valid&&im_fp);
    assign o_cluster_rf_lw_mask = (|lw_mask)?lw_mask:im_wb_mask;
    assign o_cluster_rf_lw_warp = (|lw_mask)?lsu_rsp_warp:im_warp;
    assign o_cluster_rf_lw_rd = (|lw_mask)?lsu_rsp_rd:im_rd;
    // FLD (the memory admission unit's FP write is FLD only: FLW returns on the tagged load path).
    assign o_cluster_rf_lw_pair = !(|lw_mask) && im_double;
    // FLEN 64: FLW writes one word (bits 31:0); FLD writes the pair {data[63:32], data[31:0]}.
    for (genvar l = 0; l < LANES; l++) begin : g_lw_data
        if (FLEN == 64) begin : g_pair
            assign o_cluster_rf_lw_data[l*FLEN +: FLEN] = (|lw_mask)?{32'h0, lsu_rsp_data[l*32 +: 32]}:im_wb_data[l*FLEN+:FLEN];
        end else begin : g_single
            assign o_cluster_rf_lw_data[l*FLEN +: FLEN] = (|lw_mask)?lsu_rsp_data[l*32 +: 32]:im_wb_data[l*FLEN+:FLEN];
        end
    end
    assign lw_ready = i_cluster_rf_lw_ready;
    // The selected collected instruction itself must not block its drain.
    assign rf_reads_drained = (collected_q == 0) || (rf_replay && collected_q == 1);
    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            collected_q <= '0;
            for (int w=0; w<SLICE_COUNT; w++) begin
                rf_load_pending_q[w] <= '0;
                load_rd_q[w] <= '0;
                for (int r=0; r<REG_COUNT; r++) f_rf_busy_q[w][r] <= '0;
            end
        end else begin
            case ({rf_collect_fire,(rf_replay && fetch_rsp_ready && replay_last)})
                2'b10: collected_q <= collected_q + 1'b1;
                2'b01: collected_q <= collected_q - 1'b1;
                default: ;
            endcase
            // Per-bit updates avoid reviving a different lane's ack when
            // a new group writes another lane of the same register.
            for (int lane=0; lane<LANES; lane++) begin
                if (i_cluster_rf_ack_valid[lane]) begin
                    f_rf_busy_q[i_cluster_rf_ack_warp[lane*SLICE_W +: SLICE_W]]
                        [i_cluster_rf_ack_rd[lane*REG_ADDR +: REG_ADDR]][lane] <= 1'b0;
                    if (i_cluster_rf_ack_rd[lane*REG_ADDR +: REG_ADDR] ==
                        load_rd_q[i_cluster_rf_ack_warp[lane*SLICE_W +: SLICE_W]])
                        rf_load_pending_q[i_cluster_rf_ack_warp[lane*SLICE_W +: SLICE_W]][lane] <= 1'b0;
                end
                // The load channel's acknowledgement (another register).
                if (i_cluster_rf_ack2_valid[lane]) begin
                    f_rf_busy_q[i_cluster_rf_ack2_warp[lane*SLICE_W +: SLICE_W]]
                        [i_cluster_rf_ack2_rd[lane*REG_ADDR +: REG_ADDR]][lane] <= 1'b0;
                    if (i_cluster_rf_ack2_rd[lane*REG_ADDR +: REG_ADDR] ==
                        load_rd_q[i_cluster_rf_ack2_warp[lane*SLICE_W +: SLICE_W]])
                        rf_load_pending_q[i_cluster_rf_ack2_warp[lane*SLICE_W +: SLICE_W]][lane] <= 1'b0;
                end
                if (f_wb_mask[lane] && !(SSR && ssr_push)) f_rf_busy_q[f_wb_warp][f_wb_rd][lane] <= 1'b1;
                if (lw_mask[lane]) f_rf_busy_q[lsu_rsp_warp][lsu_rsp_rd][lane] <= 1'b1;
                if(im_wb_fire&&im_fp&&im_wb_mask[lane])f_rf_busy_q[im_warp][im_rd][lane]<=1'b1;
                // FLEN 64: a pair write (D result, FLD) also holds its odd word until that word's acknowledgement.
                if (o_cluster_rf_wb_pair && f_wb_mask[lane])
                    f_rf_busy_q[f_wb_warp][f_wb_rd | REG_ADDR'(1)][lane] <= 1'b1;
                if (im_wb_fire && im_double && im_wb_mask[lane])
                    f_rf_busy_q[im_warp][im_rd | REG_ADDR'(1)][lane] <= 1'b1;
            end
            if (lsu_load_f_fire) begin
                load_rd_q[lsu_rsp_warp] <= lsu_rsp_rd;
                rf_load_pending_q[lsu_rsp_warp] <= lsu_rsp_mask & ~lsu_rsp_fault_mask;
            end
        end
    end
    // GS_MODE: one entry per FP load of a warp whose RF write is not yet acknowledged (the
    // single load_rd_q above tracks only one). The register scoreboards forbid two such loads
    // with the same destination in a warp, so an acknowledgement matches one entry by rd.
    if (GS_MODE) begin : g_load_acks
        logic [REG_ADDR-1:0] ack_rd_q [0:SLICE_COUNT-1][0:GS_ACKS-1];
        logic [LANES-1:0] ack_mask_q [0:SLICE_COUNT-1][0:GS_ACKS-1];
        always_comb
            for (int w = 0; w < SLICE_COUNT; w++) begin
                rf_load_entries[w] = '0;
                for (int e = 0; e < GS_ACKS; e++)
                    rf_load_entries[w] += GS_CNT_W'(ack_mask_q[w][e] != '0);
                rf_load_any[w] = rf_load_entries[w] != '0;
            end
        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) begin
                for (int w = 0; w < SLICE_COUNT; w++)
                    for (int e = 0; e < GS_ACKS; e++) begin
                        ack_rd_q[w][e] <= '0;
                        ack_mask_q[w][e] <= '0;
                    end
            end else begin
                logic [LANES-1:0] next_mask [0:SLICE_COUNT-1][0:GS_ACKS-1];
                logic placed;
                for (int w = 0; w < SLICE_COUNT; w++)
                    for (int e = 0; e < GS_ACKS; e++) next_mask[w][e] = ack_mask_q[w][e];
                for (int lane = 0; lane < LANES; lane++) begin
                    if (i_cluster_rf_ack_valid[lane])
                        for (int e = 0; e < GS_ACKS; e++)
                            if (ack_rd_q[i_cluster_rf_ack_warp[lane*SLICE_W +: SLICE_W]][e] ==
                                i_cluster_rf_ack_rd[lane*REG_ADDR +: REG_ADDR])
                                next_mask[i_cluster_rf_ack_warp[lane*SLICE_W +: SLICE_W]][e][lane] = 1'b0;
                    if (i_cluster_rf_ack2_valid[lane])
                        for (int e = 0; e < GS_ACKS; e++)
                            if (ack_rd_q[i_cluster_rf_ack2_warp[lane*SLICE_W +: SLICE_W]][e] ==
                                i_cluster_rf_ack2_rd[lane*REG_ADDR +: REG_ADDR])
                                next_mask[i_cluster_rf_ack2_warp[lane*SLICE_W +: SLICE_W]][e][lane] = 1'b0;
                end
                placed = 1'b0;
                if (lsu_load_f_fire && (lsu_rsp_mask & ~lsu_rsp_fault_mask) != '0)
                    for (int e = 0; e < GS_ACKS; e++)
                        if (!placed && ack_mask_q[lsu_rsp_warp][e] == '0) begin
                            placed = 1'b1;
                            ack_rd_q[lsu_rsp_warp][e] <= lsu_rsp_rd;
                            next_mask[lsu_rsp_warp][e] = lsu_rsp_mask & ~lsu_rsp_fault_mask;
                        end
                for (int w = 0; w < SLICE_COUNT; w++)
                    for (int e = 0; e < GS_ACKS; e++) ack_mask_q[w][e] <= next_mask[w][e];
`ifndef SYNTHESIS
                if (lsu_load_f_fire && (lsu_rsp_mask & ~lsu_rsp_fault_mask) != '0)
                    assert(placed) else $fatal(1, "GPU load acknowledgement table full");
`endif
            end
        end
    end else begin : g_load_ack_single
        for (genvar w = 0; w < SLICE_COUNT; w++) begin
            assign rf_load_any[w] = |rf_load_pending_q[w];
            assign rf_load_entries[w] = GS_CNT_W'(|rf_load_pending_q[w]);
        end
    end
`ifndef SYNTHESIS
    always_ff @(posedge i_clk) if (i_rst) begin
        assert (!(|f_wb_mask) || rf_wb_ready)
            else $fatal(1,"GPU FP writeback without reserved RF capacity");
        assert (!(|lw_mask) || lw_ready)
            else $fatal(1,"GPU FP load writeback without reserved RF capacity");
        assert (!(rf_replay && fetch_rsp_ready) || collected_q != 0)
            else $fatal(1,"GPU RF completion without captured instruction");
    end
`endif

    // FLEN 64 register pairs: an FP32 operand is its register's word (every word counts as a NaN-boxed
    // single: no check); a D operand is {odd word, word} of its pair (FCVT.D.S: the single word, its
    // upper half unused); a pair write takes the D result's upper half to register rd|1.
    for(genvar l=0;l<LANES;l++)begin:g_flen_adapter
        if(ENABLE_FP64)begin:g_double
            assign f_full_rs1[l*64+:64]={f_high_rs1[l*32+:32],f_low_rs1[l*32+:32]};
            assign f_full_rs2[l*64+:64]={f_high_rs2[l*32+:32],f_low_rs2[l*32+:32]};
            assign f_full_rs3[l*64+:64]={f_high_rs3[l*32+:32],f_low_rs3[l*32+:32]};
            assign f_rs1_data[l*32+:32]=f_low_rs1[l*32+:32];
            assign f_rs2_data[l*32+:32]=f_low_rs2[l*32+:32];
            assign f_rs3_data[l*32+:32]=f_low_rs3[l*32+:32];
            assign f_full_wb[l*64+:64]={d_result[l*64+32+:32],f_wb_data[l*32+:32]};
        end else begin:g_single
            assign f_full_rs1[l*32+:32]=f_low_rs1[l*32+:32];
            assign f_full_rs2[l*32+:32]=f_low_rs2[l*32+:32];
            assign f_full_rs3[l*32+:32]=f_low_rs3[l*32+:32];
            assign f_rs1_data[l*32+:32]=f_full_rs1[l*32+:32];
            assign f_rs2_data[l*32+:32]=f_full_rs2[l*32+:32];
            assign f_rs3_data[l*32+:32]=f_full_rs3[l*32+:32];
            assign f_full_wb[l*32+:32]=f_wb_data[l*32+:32];
        end
    end
    // FLEN 64 register pairs of the presented D instruction (all 0 otherwise): every double source and
    // a double result, not the single source of FCVT.D.S or the single result of FCVT.S.D. FSD's source
    // and FLD's destination are checked by the memory admission unit (mem_beat_ready).
    assign pair_rs1 = ENABLE_FP64 && dec.legal && dec.fp64 && dec.read_f_rs1 &&
        dec.fp64_op != Common_fp64_types::FP64_FROM_F32;
    assign pair_rs2 = ENABLE_FP64 && dec.legal && dec.fp64 && dec.read_f_rs2;
    assign pair_rs3 = ENABLE_FP64 && dec.legal && dec.fp64 && dec.read_f_rs3;
    assign pair_rd = ENABLE_FP64 && dec.legal && dec.fp64 && dec.write_f && !dec.fp64_result_f32;
    // A D instruction reads both words of a double source and writes both words of a double result: the
    // odd words get the RAW and WAW checks that dependency_hazard applies to the named registers.
    always_comb begin
        logic [REG_ADDR-1:0] rs1_odd, rs2_odd, rs3_odd, rd_odd;
        rs1_odd = dec.rs1 | REG_ADDR'(1);
        rs2_odd = dec.rs2 | REG_ADDR'(1);
        rs3_odd = dec.rs3 | REG_ADDR'(1);
        rd_odd = dec.rd | REG_ADDR'(1);
        pair_hazard = 1'b0;
        if (ENABLE_FP64)
            for (int lane = 0; lane < LANES; lane++) if (group_mask_q[lane]) begin
                if (pair_rs1 && (f_rf_busy_q[group_warp_q][rs1_odd][lane] || f_load_busy_q[group_warp_q][rs1_odd][lane] ||
                    f_fp_busy_q[group_warp_q][rs1_odd][lane] || f_convert_busy_q[group_warp_q][rs1_odd][lane]))
                    pair_hazard = 1'b1;
                if (pair_rs2 && (f_rf_busy_q[group_warp_q][rs2_odd][lane] || f_load_busy_q[group_warp_q][rs2_odd][lane] ||
                    f_fp_busy_q[group_warp_q][rs2_odd][lane] || f_convert_busy_q[group_warp_q][rs2_odd][lane]))
                    pair_hazard = 1'b1;
                if (pair_rs3 && (f_rf_busy_q[group_warp_q][rs3_odd][lane] || f_load_busy_q[group_warp_q][rs3_odd][lane] ||
                    f_fp_busy_q[group_warp_q][rs3_odd][lane] || f_convert_busy_q[group_warp_q][rs3_odd][lane]))
                    pair_hazard = 1'b1;
                if (pair_rd && (f_rf_busy_q[group_warp_q][rd_odd][lane] || f_load_busy_q[group_warp_q][rd_odd][lane] ||
                    f_fp_busy_q[group_warp_q][rd_odd][lane] || f_convert_busy_q[group_warp_q][rd_odd][lane]))
                    pair_hazard = 1'b1;
            end
    end
    // Every source word of a D instruction, both words of its pairs included, is covered by the
    // per-register checks above, so the start does not wait for unrelated RF writes.
    assign d_cand=ENABLE_FP64 && state_q==CORE_EXECUTE && dec.fp64 && dec.legal && fetch_rsp_valid &&
        !d_busy && rf_operands_ready && !load_policy_block && !dependency_hazard && !pair_hazard &&
        rm_halt_ready;
    assign units_idle=!fp_busy && !fp_rsp_valid && !mul_busy && !convert_busy &&
        !collective_processing && !collective_rsp_valid;
    assign d_start=d_cand && units_idle;
    // Unit start priority. Some instructions start only when the FP32, multiply, conversion and
    // collective units of their partition are idle (units_idle): a D instruction (d_start) and FENCE,
    // halts and illegal instructions (quiesce_type: the drain instructions other than collectives, which
    // wait for all_operations_drained). A presented one that is not ready yields like any other blocked
    // instruction (one without an FP source is not collected), so other warps could keep those units
    // busy indefinitely. When such an instruction has every other start condition (unit_cand; memory has
    // the drain request below) and waits for those units, it raises one sticky request (per partition,
    // first warp wins). The request holds the admission of new FP32, multiply, conversion and collective
    // instructions of the partition, and the collection of new ones, until the requester starts; the work
    // already admitted drains, so the start follows within the units' latency and one round of the
    // scheduler (as the drain request does for memory, and a waiting DIV/SQRT result for FMA admission in
    // Gpu_fpBackend). The request is withdrawn when the requester is offered again but waits on anything
    // else, or when every lane of its warp has halted. An instruction that cannot yield is not held:
    // replays of collected instructions (bounded by the collector depth) and the later beats of an
    // instruction in progress (beat_hold, frep_hold). A collected D instruction holds the front end at its
    // replay until it starts, and with one warp per partition no other warp can starve a waiter, so neither
    // raises the request. The store to the host port also waits for idle units (im_tohost_ready) but needs
    // no request: while it waits, the memory admission unit holds the integer operand port
    // (im_blocks_primary), which stops every instruction that reads an integer register, so the loops of
    // the other warps stop at their branches.
    assign quiesce_type = drain_type && !(dec.legal && dec.collective);
    assign quiesce_other_ok = rf_operands_ready && !load_policy_block && !dependency_hazard && (!SSR || ssr_drain_ok);
    assign unit_wait_type = !rf_replay && ((ENABLE_FP64 && state_q == CORE_EXECUTE && fetch_rsp_valid &&
        dec.legal && dec.fp64) || quiesce_type);
    assign unit_cand = !rf_replay && (d_cand || (quiesce_type && quiesce_other_ok));
    assign unit_start = (group_warp_q == unit_req_warp_q) && (d_start || (execute_fire && quiesce_type));
    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            unit_req_q <= 1'b0;
            unit_req_warp_q <= '0;
        end else if (unit_req_q) begin
            if (unit_start || ((~halted_q[(int'(unit_req_warp_q) * LANES) +: LANES]) == '0) ||
                (unit_wait_type && (group_warp_q == unit_req_warp_q) && !unit_cand))
                unit_req_q <= 1'b0;
        end else if ((SLICE_COUNT > 1) && unit_cand && !units_idle) begin
            unit_req_q <= 1'b1;
            unit_req_warp_q <= group_warp_q;
        end
    end
    assign unit_hold_raw = unit_req_q && !beat_hold && !frep_hold;
    assign unit_hold = unit_hold_raw && !rf_replay;
    always_ff @(posedge i_clk or negedge i_rst)begin
        if(!i_rst)d_replay_q<=0;
        else if(d_start)d_replay_q<=rf_replay;
    end
    generate if(ENABLE_FP64)begin:g_fp64
        Gpu_fp64Engine #(.LANES(LANES),.FP64_FMA_UNITS(FP64_FMA_UNITS),
            .FP64_DIVSQRT_UNITS(FP64_DIVSQRT_UNITS),.DIVSQRT_SHARED(FP64_DIVSQRT_SHARED)) engine (
            .clk(i_clk),.rst_n(i_rst),.start(d_start),.finish(execute_fire&&dec.fp64),
            .dec,.mask(group_mask_q),.a(f_full_rs1),.b(f_full_rs2),.c(f_full_rs3),
            .x(x_rs1_data),.rm(lane_rm),.busy(d_busy),.done(d_done),
            .result(d_result),.flags(d_flags),.fault(d_fault),
            .div_valid(o_cluster_div_valid),.div_ready(i_cluster_div_ready),.div_op(o_cluster_div_op),
            .div_a(o_cluster_div_a),.div_b(o_cluster_div_b),.div_rm(o_cluster_div_rm),
            .div_rsp_valid(i_cluster_div_rsp_valid),.div_rsp_ready(o_cluster_div_rsp_ready),
            .div_rsp_result(i_cluster_div_rsp_result),.div_rsp_flags(i_cluster_div_rsp_fflags),
            .div_rsp_illegal(i_cluster_div_rsp_illegal));
    end else begin:g_no_fp64
        assign d_busy=0;assign d_done=0;
        assign d_result='0;assign d_flags='0;assign d_fault='0;
        assign o_cluster_div_valid='0;assign o_cluster_div_op='0;assign o_cluster_div_a='0;
        assign o_cluster_div_b='0;assign o_cluster_div_rm='0;assign o_cluster_div_rsp_ready='0;
    end endgenerate

    generate
        genvar lane_gen;
        for (lane_gen = 0; lane_gen < LANES; lane_gen++) begin : gen_lane_execute
            always_comb begin
                alu_operand_a[lane_gen] = dec.use_pc
                    ? 32'(fetch_rsp_pc)
                    : x_rs1_data[(lane_gen * 32) +: 32];
                alu_operand_b[lane_gen] = dec.use_imm
                    ? dec.imm : x_rs2_data[(lane_gen * 32) +: 32];
            end

            Gpu_intAlu u_int_alu (
                .operand_a(alu_operand_a[lane_gen]),
                .operand_b(alu_operand_b[lane_gen]),
                .alu_op   (dec.alu_op),
                .result   (alu_result[lane_gen])
            );

            Gpu_fpHelper u_fp_helper (
                .i_funct7   (fetch_rsp_instr[31:25]),
                .i_funct3   (fetch_rsp_instr[14:12]),
                .i_rs2_field(fetch_rsp_instr[24:20]),
                .i_fp_rs1   (f_rs1_data[(lane_gen * 32) +: 32]),
                .i_fp_rs2   (f_rs2_data[(lane_gen * 32) +: 32]),
                .i_int_rs1  (x_rs1_data[(lane_gen * 32) +: 32]),
                .o_supported(helper_supported[lane_gen]),
                .o_write_fp (helper_write_fp[lane_gen]),
                .o_write_int(helper_write_int[lane_gen]),
                .o_result   (helper_result[(lane_gen * 32) +: 32]),
                .o_fflags   (helper_fflags[(lane_gen * 5) +: 5])
            );
        end
    endgenerate

    always_comb begin
        simple_result = '0;
        helper_group_supported = 1'b1;

        for (int lane = 0; lane < LANES; lane++) begin
            simple_result[(lane * 32) +: 32] = alu_result[lane];
            if (dec.jal || dec.jalr) begin
                simple_result[(lane * 32) +: 32] =
                    32'(fetch_rsp_pc) + 32'd4;
            end else if (dec.csr_mhartid) begin
                simple_result[(lane * 32) +: 32] =
                    32'(HARTID_BASE + int'(group_warp_q) * HARTID_WARP_STRIDE + lane);
            end else if (SSR && dec.csr_ssr) begin
                simple_result[(lane * 32) +: 32] = ssr_csr_rdata;
            end else if (dec.csr_fp) begin
                case(fetch_rsp_instr[31:20])
                    12'h001: simple_result[lane*32 +: 32]={27'b0,fflags[group_warp_q][lane]};
                    12'h002: simple_result[lane*32 +: 32]={29'b0,frm[group_warp_q][lane]};
                    default: simple_result[lane*32 +: 32]=
                        {24'b0,frm[group_warp_q][lane],fflags[group_warp_q][lane]};
                endcase
            end

            if (group_mask_q[lane] && !helper_supported[lane]) begin
                helper_group_supported = 1'b0;
            end

        end
    end

    // Both modes cap a warp at one outstanding load instruction (including
    // divergent lane groups), or LOADS_PER_SLICE > 1 load instructions in
    // NON_BLOCKING mode (GS_MODE). NON_BLOCKING permits only in-order independent
    // register computation; later memory, control, CSR and collective work
    // waits for actual architectural load completion. RAW/WAW checks below
    // still apply. Empty responses from halted lanes are discarded, not issued.
    assign load_policy_register_compute = dec.legal &&
        !(dec.load || dec.store || dec.branch || dec.jal || dec.jalr ||
          dec.csr_mhartid || dec.csr_fp || dec.system_halt || dec.fence ||
          dec.collective || (SSR && dec.csr_ssr)) && (!dec.fp_helper || helper_group_supported);
    for (genvar w = 0; w < SLICE_COUNT; w++) begin : g_load_occ
        assign load_busy_w[w] = GS_MODE ? load_inflight_q[w] != '0 : load_pending_q[w];
        assign load_occ[w] = (GS_CNT_W+1)'(load_inflight_q[w]) + (GS_CNT_W+1)'(rf_load_entries[w]);
    end
`ifndef SYNTHESIS
    initial if(!(ISSUE_SLOTS inside {1,2}) || (ISSUE_SLOTS==2&&FETCH_IBUF_WIDTH<2))
        $fatal(1,"ISSUE_SLOTS must be 1 or 2; two issue slots need at least two fetched words");
    initial if (!(WARP_SLICES inside {0, 1, 2, 4}) || (BEATS > 1 && (SLICE_COUNT % BEATS) != 0))
        $fatal(1, "WARP_SLICES must be 1, 2 or 4 and divide SLICE_COUNT");
    initial if (FP64_DIVSQRT_SHARED && (!ENABLE_FP64 || FP64_DIVSQRT_UNITS != 0))
        $fatal(1, "FP64_DIVSQRT_SHARED needs FP64 and no partition-local DIV/SQRT unit");
    initial if (LOADS_PER_SLICE == 0 || (LOADS_PER_SLICE > 1 && LOAD_POLICY != 1))
        $fatal(1, "LOADS_PER_SLICE > 1 needs LOAD_POLICY NON_BLOCKING");
    always_ff @(posedge i_clk) if (i_rst && GS_MODE)
        for (int w = 0; w < SLICE_COUNT; w++)
            assert(int'(load_occ[w]) <= int'(LOADS_PER_SLICE))
                else $fatal(1, "GPU warp exceeds its loads in flight");
`endif
    // A pipelined replay passed the load policy at collection; a load in flight now is younger.
    // xrf_blocks_primary: the integer read port does not serve the presented instruction this cycle (the memory
    // admission unit uses it, im_blocks_primary; RF_SRAM: the read data are not its operands).
    assign load_policy_block = !pipe_replay && (xrf_blocks_primary || (group_mask_q == '0) ||
        ((load_busy_w[group_warp_q] || rf_load_any[group_warp_q]) &&
         ((LOAD_POLICY == 0) || !load_policy_register_compute)));

    // WAR: a younger write of an f register by the presented instruction (both words of a pair result) waits
    // while an older pipelined instruction still has to read it. A replay was checked when it was collected.
    assign war_hazard = !rf_replay && dec.legal && dec.write_f && pipe_war(group_warp_q, dec.rd, group_mask_q, pair_rd);
    // Per-lane scoreboards cover outstanding queued/in-flight loads. They
    // block true RAW and WAW hazards while allowing unrelated instructions and
    // divergent lane groups to continue. Source-use bits come from the decoder
    // so immediate fields are never mistaken for register operands.
    always_comb begin
        dependency_hazard = 1'b0;
        if (dec.legal) begin
            for (int lane = 0; lane < LANES; lane++) begin
                if (group_mask_q[lane]) begin
                    if (dec.read_x_rs1 && (dec.rs1 != '0) &&
                        (x_load_busy_q[group_warp_q][dec.rs1][lane] ||
                         x_mul_busy_q[group_warp_q][dec.rs1][lane] ||
                         x_convert_busy_q[group_warp_q][dec.rs1][lane])) begin
                        dependency_hazard = 1'b1;
                    end
                    if (dec.read_x_rs2 && (dec.rs2 != '0) &&
                        (x_load_busy_q[group_warp_q][dec.rs2][lane] ||
                         x_mul_busy_q[group_warp_q][dec.rs2][lane] ||
                         x_convert_busy_q[group_warp_q][dec.rs2][lane])) begin
                        dependency_hazard = 1'b1;
                    end
                    if (dec.read_f_rs1 &&
                        (f_rf_busy_q[group_warp_q][dec.rs1][lane] ||
                         f_load_busy_q[group_warp_q][dec.rs1][lane] ||
                         f_fp_busy_q[group_warp_q][dec.rs1][lane] ||
                         f_convert_busy_q[group_warp_q][dec.rs1][lane])) begin
                        dependency_hazard = 1'b1;
                    end
                    if (dec.read_f_rs2 &&
                        (f_rf_busy_q[group_warp_q][dec.rs2][lane] ||
                         f_load_busy_q[group_warp_q][dec.rs2][lane] ||
                         f_fp_busy_q[group_warp_q][dec.rs2][lane] ||
                         f_convert_busy_q[group_warp_q][dec.rs2][lane])) begin
                        dependency_hazard = 1'b1;
                    end
                    if (dec.read_f_rs3 &&
                        (f_rf_busy_q[group_warp_q][dec.rs3][lane] ||
                         f_load_busy_q[group_warp_q][dec.rs3][lane] ||
                         f_fp_busy_q[group_warp_q][dec.rs3][lane] ||
                         f_convert_busy_q[group_warp_q][dec.rs3][lane])) begin
                        dependency_hazard = 1'b1;
                    end
                    if (dec.write_x && (dec.rd != '0) &&
                        (x_load_busy_q[group_warp_q][dec.rd][lane] ||
                         x_mul_busy_q[group_warp_q][dec.rd][lane] ||
                         x_convert_busy_q[group_warp_q][dec.rd][lane])) begin
                        dependency_hazard = 1'b1;
                    end
                    if (dec.write_f &&
                        (f_rf_busy_q[group_warp_q][dec.rd][lane] ||
                         f_load_busy_q[group_warp_q][dec.rd][lane] ||
                         f_fp_busy_q[group_warp_q][dec.rd][lane] ||
                         f_convert_busy_q[group_warp_q][dec.rd][lane])) begin
                        dependency_hazard = 1'b1;
                    end
                end
            end
            // SSR: a stream element not yet arrived, no write-FIFO slot, or a stream CSR that waits.
            if (SSR && ssr_p_wait) dependency_hazard = 1'b1;
            if (war_hazard) dependency_hazard = 1'b1;
        end
        // A pipelined replay was checked when it was collected; its own destination is reserved since.
        if (pipe_replay) dependency_hazard = 1'b0;
    end

    // RF_COLLECT_OVERLAP: the raw fetch head is decoded separately so that it can be collected while
    // the snapshot instruction replays. Candidates are plain FP arithmetic, so only FP sources and
    // destination are checked; the instruction buffer keeps each warp in order, and the replay's
    // warp is excluded, so this cycle's replay cannot change the checked scoreboard entries.
    generate if (RF_COLLECT_OVERLAP) begin : g_collect_overlap
        // FREP: a FREP at the raw head counts as a plain integer instruction for HEAD_INT_PRIORITY.
        Gpu_decoder #(.FREP(FREP)) u_raw_decoder (.instr(raw_fetch_rsp_instr), .dec(raw_dec));
        assign raw_warp = (SLICE_COUNT == 1) ? '0 : raw_fetch_rsp_warp;
        assign raw_mask = raw_fetch_rsp_mask & ~halted_q[(int'(raw_warp) * LANES) +: LANES];
        always_comb begin
            raw_hazard = 1'b0;
            for (int lane = 0; lane < LANES; lane++) begin
                if (raw_mask[lane]) begin
                    if (raw_dec.read_f_rs1 && (f_rf_busy_q[raw_warp][raw_dec.rs1][lane] ||
                        f_load_busy_q[raw_warp][raw_dec.rs1][lane] || f_fp_busy_q[raw_warp][raw_dec.rs1][lane] ||
                        f_convert_busy_q[raw_warp][raw_dec.rs1][lane])) raw_hazard = 1'b1;
                    if (raw_dec.read_f_rs2 && (f_rf_busy_q[raw_warp][raw_dec.rs2][lane] ||
                        f_load_busy_q[raw_warp][raw_dec.rs2][lane] || f_fp_busy_q[raw_warp][raw_dec.rs2][lane] ||
                        f_convert_busy_q[raw_warp][raw_dec.rs2][lane])) raw_hazard = 1'b1;
                    if (raw_dec.read_f_rs3 && (f_rf_busy_q[raw_warp][raw_dec.rs3][lane] ||
                        f_load_busy_q[raw_warp][raw_dec.rs3][lane] || f_fp_busy_q[raw_warp][raw_dec.rs3][lane] ||
                        f_convert_busy_q[raw_warp][raw_dec.rs3][lane])) raw_hazard = 1'b1;
                    if (raw_dec.write_f && (f_rf_busy_q[raw_warp][raw_dec.rd][lane] ||
                        f_load_busy_q[raw_warp][raw_dec.rd][lane] || f_fp_busy_q[raw_warp][raw_dec.rd][lane] ||
                        f_convert_busy_q[raw_warp][raw_dec.rd][lane])) raw_hazard = 1'b1;
                end
            end
            if (raw_dec.write_f && pipe_war(raw_warp, raw_dec.rd, raw_mask, 1'b0)) raw_hazard = 1'b1;
            if (SSR && ssr_raw_block) raw_hazard = 1'b1;
        end
        // WARP_SLICES: plain FP arithmetic (no integer operand or result) presented as beat c may
        // collect later beats j > c in the same command when beat j's lanes pass the same FP checks in
        // warp BEATS*s+j (beat_join; the command stops at the first later beat with lanes that does not).
        if (BEATS > 1) begin : g_wide
            logic wtype;
            assign wtype = raw_dec.legal && raw_dec.fp_req && !raw_dec.fp_helper && !raw_dec.load &&
                !raw_dec.store && !raw_dec.read_x_rs1 && !raw_dec.read_x_rs2 && !raw_dec.write_x &&
                !raw_dec.csr_fp && !raw_dec.collective &&
                (raw_dec.read_f_rs1 || raw_dec.read_f_rs2 || raw_dec.read_f_rs3);
            for (genvar j = 0; j < BEATS; j++) begin : g_beat
                logic [SLICE_W-1:0] wj;
                logic [LANES-1:0] mj;
                logic hzj, lpj;
                assign wj = (raw_warp & ~SLICE_W'(BEATS - 1)) | SLICE_W'(j);
                assign mj = s_rsp_mask[j*LANES +: LANES] & ~halted_q[(int'(wj) * LANES) +: LANES];
                assign lpj = !((load_busy_w[wj] || rf_load_any[wj]) && (LOAD_POLICY == 0));
                always_comb begin
                    hzj = 1'b0;
                    for (int lane = 0; lane < LANES; lane++)
                        if (mj[lane]) begin
                            if (raw_dec.read_f_rs1 && (f_rf_busy_q[wj][raw_dec.rs1][lane] || f_load_busy_q[wj][raw_dec.rs1][lane] ||
                                f_fp_busy_q[wj][raw_dec.rs1][lane] || f_convert_busy_q[wj][raw_dec.rs1][lane])) hzj = 1'b1;
                            if (raw_dec.read_f_rs2 && (f_rf_busy_q[wj][raw_dec.rs2][lane] || f_load_busy_q[wj][raw_dec.rs2][lane] ||
                                f_fp_busy_q[wj][raw_dec.rs2][lane] || f_convert_busy_q[wj][raw_dec.rs2][lane])) hzj = 1'b1;
                            if (raw_dec.read_f_rs3 && (f_rf_busy_q[wj][raw_dec.rs3][lane] || f_load_busy_q[wj][raw_dec.rs3][lane] ||
                                f_fp_busy_q[wj][raw_dec.rs3][lane] || f_convert_busy_q[wj][raw_dec.rs3][lane])) hzj = 1'b1;
                            if (raw_dec.write_f && (f_rf_busy_q[wj][raw_dec.rd][lane] || f_load_busy_q[wj][raw_dec.rd][lane] ||
                                f_fp_busy_q[wj][raw_dec.rd][lane] || f_convert_busy_q[wj][raw_dec.rd][lane])) hzj = 1'b1;
                        end
                    if (raw_dec.write_f && pipe_war(wj, raw_dec.rd, mj, 1'b0)) hzj = 1'b1;
                end
                assign beat_live[j] = mj;
                assign beat_join[j] = raw_fetch_rsp_valid && wtype && (mj != '0) && !hzj && lpj && (!SSR || ssr_join_ok[j]);
            end
        end else begin : g_no_wide
            assign beat_live = '0;
            assign beat_join = '0;
        end
        // HEAD_INT_PRIORITY: the conditions under which instruction_ready holds for a plain integer or
        // control instruction (register compute; control also waits for the warp's loads).
        if (HEAD_INT_PRIORITY) begin : g_raw_priority
            logic raw_simple, raw_control, raw_policy_ok, raw_int_hazard, raw_wb_conflict;
            assign raw_simple = raw_dec.legal && !(raw_dec.load || raw_dec.store || raw_dec.fp_req ||
                raw_dec.fp_helper || raw_dec.int_mul || raw_dec.collective || raw_dec.csr_fp ||
                raw_dec.csr_mhartid || raw_dec.system_halt || raw_dec.fence || raw_dec.fp64) &&
                !raw_dec.read_f_rs1 && !raw_dec.read_f_rs2 && !raw_dec.read_f_rs3 && !raw_dec.write_f &&
                (!raw_dec.frep || frep_raw_ok);
            assign raw_control = raw_dec.branch || raw_dec.jal || raw_dec.jalr;
            assign raw_policy_ok = !((load_busy_w[raw_warp] || rf_load_any[raw_warp]) &&
                ((LOAD_POLICY == 0) || raw_control));
            assign raw_wb_conflict = raw_dec.write_x && (raw_dec.rd != '0) &&
                (lsu_load_x_fire || mul_rsp_fire || (convert_rsp_fire && !convert_rsp_to_fp));
            always_comb begin
                raw_int_hazard = 1'b0;
                for (int lane = 0; lane < LANES; lane++)
                    if (raw_mask[lane]) begin
                        if (raw_dec.read_x_rs1 && (raw_dec.rs1 != '0) &&
                            (x_load_busy_q[raw_warp][raw_dec.rs1][lane] || x_mul_busy_q[raw_warp][raw_dec.rs1][lane] ||
                             x_convert_busy_q[raw_warp][raw_dec.rs1][lane])) raw_int_hazard = 1'b1;
                        if (raw_dec.read_x_rs2 && (raw_dec.rs2 != '0) &&
                            (x_load_busy_q[raw_warp][raw_dec.rs2][lane] || x_mul_busy_q[raw_warp][raw_dec.rs2][lane] ||
                             x_convert_busy_q[raw_warp][raw_dec.rs2][lane])) raw_int_hazard = 1'b1;
                        if (raw_dec.write_x && (raw_dec.rd != '0) &&
                            (x_load_busy_q[raw_warp][raw_dec.rd][lane] || x_mul_busy_q[raw_warp][raw_dec.rd][lane] ||
                             x_convert_busy_q[raw_warp][raw_dec.rd][lane])) raw_int_hazard = 1'b1;
                    end
            end
            // FP_MOVE_PRIORITY 2: an FMV.W.X (OP-FP, funct7 1111000, rs2 0, funct3 000: integer source, FP
            // destination) under the same conditions, plus those of its FP-register write: no FP-RF hazard
            // on rd (raw_hazard), write capacity and no other writer of the FP result channel this cycle
            // (the FP backend's response yields to it, FP_MOVE_PRIORITY >= 1).
            logic raw_fmv, raw_fmv_ok;
            assign raw_fmv = (FP_MOVE_PRIORITY >= 2) && raw_dec.legal && raw_dec.fp_helper &&
                raw_fetch_rsp_instr[6:0] == 7'b1010011 && raw_fetch_rsp_instr[31:25] == 7'b1111000 &&
                raw_fetch_rsp_instr[24:20] == 5'd0 && raw_fetch_rsp_instr[14:12] == 3'b000;
            assign raw_fmv_ok = raw_fmv && raw_policy_ok && !raw_int_hazard && !raw_hazard && rf_wb_ready &&
                !lsu_load_f_fire && !(convert_rsp_fire && convert_rsp_to_fp) &&
                !(collective_rsp_valid && collective_rsp_reduce);
            // The integer read port serves the raw head (RF_SRAM: and the read data are its operands).
            assign raw_int_first = !im_xport && (!RF_SRAM || xrf_raw_ok) && (state_q == CORE_EXECUTE) && raw_fetch_rsp_valid && (raw_mask != '0) &&
                ((raw_simple && raw_policy_ok && !raw_int_hazard && !raw_wb_conflict) || raw_fmv_ok);
`ifndef SYNTHESIS
            // The raw head chosen before the replay must execute in this cycle.
            always_ff @(posedge i_clk) if (i_rst && raw_int_first && raw_fmv_ok)
                assert(execute_fire) else $fatal(1, "GPU FP_MOVE_PRIORITY: FMV.W.X before a replay did not execute");
`endif
        end else begin : g_no_raw_priority
            assign raw_int_first = 1'b0;
        end
        // load_policy_block for register compute of the raw head's warp.
        assign raw_load_block = (raw_mask == '0) ||
            ((load_busy_w[raw_warp] || rf_load_any[raw_warp]) &&
             (LOAD_POLICY == 0));
`ifndef SYNTHESIS
        initial if (BEATS > 1 && !RF_COLLECT_OVERLAP) $fatal(1, "WARP_SLICES needs RF_COLLECT_OVERLAP");
`endif
    end else begin : g_no_collect_overlap
        assign raw_dec = '0;
        assign raw_warp = '0;
        assign raw_mask = '0;
        assign raw_hazard = 1'b0;
        assign raw_load_block = 1'b1;
        assign beat_live = '0;
        assign beat_join = '0;
        assign raw_int_first = 1'b0;
`ifndef SYNTHESIS
        initial if (HEAD_INT_PRIORITY) $fatal(1, "HEAD_INT_PRIORITY needs RF_COLLECT_OVERLAP");
`endif
    end endgenerate

    always_comb begin
        current_simple_writes_x = 1'b0;
        current_simple_writes_f = 1'b0;
        if (dec.legal && !dec.system_halt &&
            !(dec.load || dec.store) && !dec.fp_req && !dec.int_mul &&
            !convert_instruction && !dec.collective) begin
            if (dec.fp_helper && helper_group_supported) begin
                current_simple_writes_x =
                    |(group_mask_q & helper_write_int);
                current_simple_writes_f =
                    |(group_mask_q & helper_write_fp);
            end else if (!dec.fp_helper) begin
                current_simple_writes_x = dec.write_x && (dec.rd != '0);
                current_simple_writes_f = dec.write_f;
            end
        end
    end

    // LSU completions have priority on the corresponding RF write port. A
    // simple instruction targeting the same file waits one cycle; operations
    // targeting the other RF may still proceed.
    assign writeback_conflict =
        (current_simple_writes_f && !rf_wb_ready) ||
        (convert_rsp_fire && (convert_rsp_to_fp ? current_simple_writes_f : current_simple_writes_x)) ||
        (lsu_load_x_fire && current_simple_writes_x) ||
        (mul_rsp_fire && current_simple_writes_x) ||
        (lsu_load_f_fire && current_simple_writes_f) ||
        (fp_rsp_valid && current_simple_writes_f && FP_MOVE_PRIORITY == 0) ||
        (collective_rsp_valid && collective_rsp_reduce &&
         current_simple_writes_f);

    // FP_MOVE_PRIORITY: instruction_ready of a simple instruction that writes FP registers (it is never a
    // CSR access, so csr_fp_wait is 0); its write takes the FP result channel and the FP backend's
    // response waits (fp_rsp_ready). D instructions keep their own path.
    assign simple_f_first = (FP_MOVE_PRIORITY != 0) && (state_q == CORE_EXECUTE) && fetch_rsp_valid &&
        current_simple_writes_f && !(ENABLE_FP64 && dec.fp64) && !load_policy_block && rf_operands_ready &&
        !dependency_hazard && !writeback_conflict;

    // SSR engine (GPU-RTL/ssr/GpuSsr.sv). The presented instruction (dec_pre, beat of group_warp_q) and the
    // raw head (raw_dec) name stream registers by their decoded FP source/destination fields; the engine
    // returns their legality, readiness and operand data. Stream loads are not loads of the warp: they
    // count only toward its load budget (ssr_budget_ok, ssr_inflight).
    generate if (SSR) begin : g_ssr
        logic [STREAM_W-1:0] p_ctx, r_ctx;
        logic [BEAT_W-1:0] p_beat, r_beat;
        logic r_src0, r_src1, r_dst2;
        function automatic logic names_reg(input gpu_decode_t d, input logic [4:0] r);
            return (d.read_f_rs1 && d.rs1 == r) || (d.read_f_rs2 && d.rs2 == r) || (d.read_f_rs3 && d.rs3 == r);
        endfunction
        assign p_ctx = STREAM_W'(int'(group_warp_q) / BEATS);
        assign p_beat = BEAT_W'(int'(group_warp_q) % BEATS);
        assign ssr_src0 = names_reg(dec_pre, 5'd0);
        assign ssr_src1 = names_reg(dec_pre, 5'd1);
        assign ssr_dst2 = dec_pre.write_f && dec_pre.rd == 5'd2;
        assign ssr_bad = ssr_p_on && (names_reg(dec_pre, 5'd2) || (dec_pre.write_f && dec_pre.rd[4:1] == '0) ||
            ((dec_pre.fp64 || dec_pre.collective) && (ssr_src0 || ssr_src1 || ssr_dst2)));
        // CSRRW/CSRRWI always write; CSRRS/CSRRC (and the immediate forms) write unless rs1/zimm is 0.
        assign ssr_csr_write = fetch_rsp_instr[13:12] == 2'b01 || fetch_rsp_instr[19:15] != 5'd0;
        for (genvar l = 0; l < LANES; l++) begin : g_csr_src
            assign ssr_csr_src[l*32 +: 32] = fetch_rsp_instr[14] ? {27'b0, fetch_rsp_instr[19:15]} :
                x_rs1_data[l*32 +: 32];
        end
        assign r_ctx = STREAM_W'(int'(raw_warp) / BEATS);
        assign r_beat = BEAT_W'(int'(raw_warp) % BEATS);
        assign r_src0 = names_reg(raw_dec, 5'd0);
        assign r_src1 = names_reg(raw_dec, 5'd1);
        assign r_dst2 = raw_dec.write_f && raw_dec.rd == 5'd2;
        assign ssr_raw_bad = ssr_r_on && (names_reg(raw_dec, 5'd2) || (raw_dec.write_f && raw_dec.rd[4:1] == '0) ||
            (raw_dec.collective && (r_src0 || r_src1 || r_dst2)));
        // The raw head is collected beside a replay, and a later beat joins a wide command, only when its
        // lanes' stream operands are there and their pushes have a slot.
        always_comb begin
            ssr_raw_block = ssr_raw_bad;
            for (int l = 0; l < LANES; l++)
                if (raw_mask[l] && !ssr_r_ok[int'(r_beat)*LANES + l]) ssr_raw_block = 1'b1;
            for (int j = 0; j < BEATS; j++) begin
                ssr_join_ok[j] = !ssr_raw_bad;
                for (int l = 0; l < LANES; l++)
                    if (beat_live[j][l] && !ssr_r_ok[j*LANES + l]) ssr_join_ok[j] = 1'b0;
            end
        end
        // Per context (live lanes): an FP write of ft2 in flight; an explicit FP load of ft0/ft1 in flight.
        always_comb
            for (int c = 0; c < STREAMS; c++) begin
                ssr_f2_busy[c] = 1'b0;
                ssr_f01_load[c] = 1'b0;
                for (int b = 0; b < BEATS; b++)
                    for (int l = 0; l < LANES; l++)
                        if (!halted_q[(c*BEATS + b)*LANES + l]) begin
                            if (f_fp_busy_q[c*BEATS + b][2][l] || f_convert_busy_q[c*BEATS + b][2][l])
                                ssr_f2_busy[c] = 1'b1;
                            if (f_load_busy_q[c*BEATS + b][0][l] || f_load_busy_q[c*BEATS + b][1][l])
                                ssr_f01_load[c] = 1'b1;
                        end
                // FENCE, barrier and collectives: no push in flight and the write FIFO empty. Halt and
                // illegal instructions: no push in flight and nothing the engine can store (an element
                // that waits for lanes of the halting instruction is stored after they halted).
                ssr_quiet[c] = ssr_drained[c] && !(ssr_on[c] && ssr_f2_busy[c]);
                ssr_halt_ok[c] = ssr_wstuck[c] && !(ssr_on[c] && ssr_f2_busy[c]);
            end
        assign ssr_ctx_quiet = ssr_quiet[p_ctx];
        assign ssr_drain_ok = (dec.legal && (dec.fence || dec.collective)) ? ssr_quiet[p_ctx] : ssr_halt_ok[p_ctx];
        assign ssr_all_quiet = &ssr_quiet;
        for (genvar w = 0; w < SLICE_COUNT; w++) begin : g_budget
            assign ssr_budget_ok[w] = (GS_MODE ? int'(load_occ[w]) : int'(load_busy_w[w]) + int'(rf_load_any[w])) +
                int'(ssr_inflight[w]) < int'(LOADS_PER_SLICE);
        end
        // FP loads and stores that name ft0-ft2 while ssr is set are illegal: every lane faults.
        assign s2_ssr_fault = ssr_on[s2_stream] &&
            ((((s2_dec.load && s2_dec.mem_fp) || s2_dec.fp64_load) && s2_dec.rd <= 5'd2) ||
             (((s2_dec.store && s2_dec.mem_fp) || s2_dec.fp64_store) && s2_dec.rs2 <= 5'd2));
        // Element commands: an FLW of rd 0/1, or an SW whose data the engine supplies (both imm 0).
        always_comb begin
            ssr_dec = '0;
            ssr_dec.legal = 1'b1;
            ssr_dec.use_imm = 1'b1;
            ssr_dec.read_x_rs1 = 1'b1;
            ssr_dec.mem_size = GPU_MEM_WORD;
            if (ssr_o_store) begin
                ssr_dec.store = 1'b1;
                ssr_dec.read_x_rs2 = 1'b1;
                ssr_dec.rd = 5'd2;
            end else begin
                ssr_dec.load = 1'b1;
                ssr_dec.mem_fp = 1'b1;
                ssr_dec.write_f = 1'b1;
                ssr_dec.rd = {4'd0, ssr_o_rd};
            end
        end
        Gpu_ssr #(.LANES(LANES), .BEATS(BEATS), .STREAMS(STREAMS), .SLICE_W(SLICE_W), .STREAM_W(STREAM_W),
            .DEPTH(SSR_DEPTH), .WDEPTH(SSR_WDEPTH)) u_ssr (
            .clk(i_clk), .rst_n(i_rst), .live(~halted_q), .budget_ok(ssr_budget_ok),
            .f2_busy(ssr_f2_busy), .f01_load(ssr_f01_load),
            .p_ctx, .p_beat, .p_mask(group_mask_q), .p_src0(ssr_src0), .p_src1(ssr_src1), .p_dst2(ssr_dst2),
            .p_csr(dec_pre.csr_ssr), .p_csr_write(ssr_csr_write), .p_csr_addr(fetch_rsp_instr[31:20]),
            .p_csr_op(fetch_rsp_instr[13:12]), .p_csr_src(ssr_csr_src), .p_pc(32'(fetch_rsp_pc)),
            .p_on(ssr_p_on), .p_illegal(ssr_p_illegal), .p_wait(ssr_p_wait),
            .p_data0(ssr_data0), .p_data1(ssr_data1), .p_csr_rdata(ssr_csr_rdata),
            .ex_fire(execute_fire && dec.legal && !pipe_replay), .pop_fire(ib_pop), .pop_ctx(ib_pop_warp),
            .r_ctx, .r_src0, .r_src1, .r_dst2, .r_on(ssr_r_on), .r_ok(ssr_r_ok),
            .on(ssr_on), .drained(ssr_drained), .stuck(ssr_wstuck), .load_inflight(ssr_inflight),
            .o_valid(ssr_o_valid), .o_ctx(ssr_o_ctx), .o_mask(ssr_o_mask), .o_store(ssr_o_store), .o_rd(ssr_o_rd),
            .u_busy(im_busy), .u_sel(ssr_sel), .u_take(im_take && im_cmd_ready),
            .u_req(im_req_valid && im_req_ready), .u_finish(im_finish), .u_warp(im_warp),
            .c_imp(ssr_c_imp), .c_store(ssr_c_store), .c_ready(ssr_c_ready), .c_addr(ssr_c_addr),
            .c_wdata(ssr_c_wdata),
            .rsp_valid(lsu_rsp_valid), .rsp_side(im_rsp_match), .rsp_load(lsu_rsp_load), .rsp_fp(lsu_rsp_mem_fp),
            .rsp_rd(lsu_rsp_rd), .rsp_warp(lsu_rsp_warp), .rsp_mask(lsu_rsp_mask & ~lsu_rsp_fault_mask),
            .rsp_data(lsu_rsp_data), .rsp_ssr(ssr_rsp),
            .wb_mask(f_wb_mask), .wb_warp(f_wb_warp), .wb_rd(f_wb_rd), .wb_data(f_wb_data), .wb_ssr(ssr_push));
    end else begin : g_no_ssr
        assign ssr_p_on = 1'b0;
        assign ssr_p_illegal = 1'b0;
        assign ssr_p_wait = 1'b0;
        assign ssr_bad = 1'b0;
        assign ssr_csr_write = 1'b0;
        assign ssr_src0 = 1'b0;
        assign ssr_src1 = 1'b0;
        assign ssr_dst2 = 1'b0;
        assign ssr_data0 = '0;
        assign ssr_data1 = '0;
        assign ssr_csr_src = '0;
        assign ssr_csr_rdata = '0;
        assign ssr_on = '0;
        assign ssr_drained = '1;
        assign ssr_f2_busy = '0;
        assign ssr_f01_load = '0;
        assign ssr_quiet = '1;
        assign ssr_rsp = 1'b0;
        assign ssr_push = 1'b0;
        assign ssr_ctx_quiet = 1'b1;
        assign ssr_all_quiet = 1'b1;
        assign ssr_drain_ok = 1'b1;
        assign ssr_wstuck = '1;
        assign ssr_halt_ok = '1;
        assign ssr_o_valid = 1'b0;
        assign ssr_o_store = 1'b0;
        assign ssr_o_rd = 1'b0;
        assign ssr_o_ctx = '0;
        assign ssr_o_mask = '0;
        assign ssr_c_imp = 1'b0;
        assign ssr_c_store = 1'b0;
        assign ssr_c_ready = 1'b0;
        assign ssr_c_addr = '0;
        assign ssr_c_wdata = '0;
        assign ssr_r_on = 1'b0;
        assign ssr_raw_bad = 1'b0;
        assign ssr_raw_block = 1'b0;
        assign ssr_r_ok = '1;
        assign ssr_join_ok = '1;
        assign ssr_inflight = '0;
        assign ssr_budget_ok = '1;
        assign s2_ssr_fault = 1'b0;
        assign ssr_dec = '0;
    end endgenerate

    // Exactly one waiting FIFO: the memory admission unit's requests go straight to the cluster's
    // common LSU queue. A store to the host port waits until the partition is quiescent.
    always_comb begin
        im_tohost=0;
        for(int l=0;l<LANES;l++)if(im_req_mask[l]&&im_store&&im_addr[l*32+:32]==TOHOST_ADDR)im_tohost=1;
    end
    assign im_tohost_ready=!d_busy&&!fp_busy&&!fp_rsp_valid&&!mul_busy&&!convert_busy&&
        !collective_busy&&!collective_rsp_valid&&rf_wb_idle&&rf_reads_drained&&memq_empty&&lsu_idle&&
        (!SSR || ssr_all_quiet);
    assign im_select=im_req_valid&&(!im_tohost||im_tohost_ready);
    assign im_req_ready=im_select&&lsu_req_ready;
    assign lsu_req_valid=im_select;
    assign lsu_req_mask=im_req_mask;
    assign lsu_req_load=im_load;
    assign lsu_req_store=im_store;
    assign lsu_req_mem_fp=im_fp;
    assign lsu_req_size=im_size;
    assign lsu_req_unsigned=im_unsigned;
    assign lsu_req_rd=im_rd;
    assign lsu_req_warp=im_warp;
    assign lsu_req_addr=im_addr;
    assign lsu_req_store_data=im_data;
    assign memq_empty = (common_mem_queue_count == 0);

    // The LSU already contains a stable one-entry response register. Keep its
    // completion channel live and arbitrate register-file ports below.
    // Capacity-only ready avoids a cluster valid/ready combinational loop.
    // An FP load response needs the load channel's capacity; FLD/FSD halves return to the unit.
    assign im_rsp_match=i_cluster_rsp_side;
    // SSR: a stream load's response (rd 0/1 with a stream load of that warp in flight) fills its FIFO
    // entry and never takes an RF write channel or the load scoreboards.
    assign lsu_rsp_ready = (SSR && ssr_rsp) ? 1'b1 :
        (im_rsp_match ? im_rsp_ready : ((lsu_rsp_load && lsu_rsp_mem_fp) ? lw_ready : rf_wb_ready));
    assign lw_mask = lsu_load_f_fire ? (lsu_rsp_mask & ~lsu_rsp_fault_mask) : '0;
    assign lsu_rsp_fire  = lsu_rsp_valid && lsu_rsp_ready && !im_rsp_match && !(SSR && ssr_rsp);
    assign lsu_load_x_fire = lsu_rsp_fire && lsu_rsp_load && !lsu_rsp_mem_fp;
    assign lsu_load_f_fire = lsu_rsp_fire && lsu_rsp_load && lsu_rsp_mem_fp;
    // With a waiting FIFO, ready means capacity, not completion/drain.
    assign memory_drained = memq_empty && lsu_idle && !im_busy;

    // Drain priority. Collectives and fence/halt need the whole
    // cluster memory system drained. When such an instruction has every other
    // start condition and waits only for memory, a sticky request (per
    // partition, first warp wins) holds new ordinary loads/stores in every
    // partition until that warp's instruction starts, so warps spinning on
    // memory cannot starve it. The request is withdrawn whenever the
    // requester is offered again but waits on anything else (a collective in
    // progress, the RF collector, a writeback): those may need memory traffic
    // the hold would block. An instruction that cannot yield must not be held:
    // replays of already-collected memory instructions are exempt (bounded by
    // the collector depth), and no new memory instruction is collected under
    // the hold, so it yields like any other blocked load or store.
    assign drain_type = (state_q == CORE_EXECUTE) && fetch_rsp_valid && (group_mask_q != '0) &&
        ((dec.legal && dec.collective) ||
         !dec.legal || dec.system_halt || dec.fence || (dec.fp_helper && !helper_group_supported) ||
         frep_fault);
    assign drain_ready = quiesce_other_ok &&
        ((dec.legal && dec.collective)
            ? (!writeback_conflict && collective_req_ready && !unit_hold)
            : (!d_busy && !fp_busy && !fp_rsp_valid && !collective_processing &&
               !collective_rsp_valid && !mul_busy && !convert_busy && rf_wb_idle && rf_reads_drained));
    assign drain_start = (group_warp_q == drain_warp_q) &&
        ((collective_req_valid && collective_req_ready) ||
         (execute_fire && (!dec.legal || dec.system_halt || dec.fence ||
                           (dec.fp_helper && !helper_group_supported) || frep_fault)));
    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            drain_req_q <= 1'b0;
            drain_warp_q <= '0;
        end else if (drain_req_q) begin
            if (drain_start || ((~halted_q[(int'(drain_warp_q) * LANES) +: LANES]) == '0) ||
                (drain_type && (group_warp_q == drain_warp_q) && !drain_ready))
                drain_req_q <= 1'b0;
        end else if (drain_type && drain_ready && !memory_drained) begin
            drain_req_q <= 1'b1;
            drain_warp_q <= group_warp_q;
        end
    end
    assign o_cluster_drain_req = drain_req_q || im_tohost;
    assign mem_hold = i_cluster_drain_hold;
    // FENCE, halts and illegal instructions wait for a collective generation only while it computes or
    // responds, not while it collects arrivals: other lanes, possibly of the same warp, may have arrived at a
    // barrier that this instruction's lanes reach afterwards, or that waits for lanes this instruction halts
    // (the collective unit completes a collecting generation when the lanes it still waits for have halted).
    assign all_operations_drained = memory_drained && !d_busy && !fp_busy && !fp_rsp_valid &&
        !collective_processing && !collective_rsp_valid && !mul_busy && !convert_busy &&
        rf_wb_idle && rf_reads_drained;

    assign o_cluster_req_side=im_select&&im_req_side;
    // A word/half/byte load accepted from the memory admission unit: reserved and counted like a
    // primary-path load; its response takes the tagged load path.
    assign im_load_issue=im_req_valid&&im_req_ready&&im_load&&!im_req_side&&!(SSR&&ssr_c_imp);
    assign o_cluster_req_valid = lsu_req_valid;
    assign lsu_req_ready = i_cluster_req_ready;
    assign o_cluster_req_mask = lsu_req_mask;
    assign o_cluster_req_load = lsu_req_load;
    assign o_cluster_req_store = lsu_req_store;
    assign o_cluster_req_mem_fp = lsu_req_mem_fp;
    assign o_cluster_req_size = lsu_req_size;
    assign o_cluster_req_unsigned = lsu_req_unsigned;
    assign o_cluster_req_rd = lsu_req_rd;
    assign o_cluster_req_warp = lsu_req_warp;
    assign o_cluster_req_addr = lsu_req_addr;
    assign o_cluster_req_store_data = lsu_req_store_data;
    assign lsu_rsp_valid = i_cluster_rsp_valid;
    assign o_cluster_rsp_ready = lsu_rsp_ready;
    assign lsu_rsp_mask = i_cluster_rsp_mask;
    assign lsu_rsp_fault_mask = i_cluster_rsp_fault_mask;
    assign lsu_rsp_load = i_cluster_rsp_load;
    assign lsu_rsp_mem_fp = i_cluster_rsp_mem_fp;
    assign lsu_rsp_rd = i_cluster_rsp_rd;
    assign lsu_rsp_warp = i_cluster_rsp_warp;
    assign lsu_rsp_data = i_cluster_rsp_data;
    assign lsu_idle = i_cluster_mem_idle;
    assign common_mem_queue_count = i_cluster_mem_queue_count;

    assign fp_req_valid = (state_q == CORE_EXECUTE) && fetch_rsp_valid &&
        dec.legal && dec.fp_req && rf_operands_ready && !load_policy_block && !dependency_hazard &&
        !writeback_conflict && rm_halt_ready && !unit_hold;
    // A completed FP load owns the FRF write port for this cycle. The backend
    // holds its response until the following cycle.
    // One asynchronous retirement slot: LSU > integer multiply > FP > collective.
    assign mul_req_valid = (state_q == CORE_EXECUTE) && fetch_rsp_valid &&
        dec.legal && dec.int_mul && !load_policy_block &&
        !dependency_hazard && !writeback_conflict && !unit_hold;
    assign mul_rsp_ready = !lsu_rsp_fire;
    assign mul_rsp_fire = mul_rsp_valid && mul_rsp_ready;
    Gpu_intMulBackend #(.LANES(LANES), .SLICES(SLICE_COUNT)) u_int_mul (
        .i_clk(i_clk), .i_rst_n(i_rst),
        .i_req_valid(mul_req_valid), .o_req_ready(mul_req_ready),
        .i_req_warp(group_warp_q), .i_req_rd(dec.rd), .i_req_mask(group_mask_q),
        .i_op(dec.int_mul_op), .i_a(x_rs1_data), .i_b(x_rs2_data),
        .o_rsp_valid(mul_rsp_valid), .i_rsp_ready(mul_rsp_ready),
        .o_rsp_warp(mul_rsp_warp), .o_rsp_rd(mul_rsp_rd), .o_rsp_mask(mul_rsp_mask),
        .o_result(mul_rsp_result), .o_busy(mul_busy)
    );
    assign convert_instruction = dec.fp_helper &&
        ((fetch_rsp_instr[31:25] == 7'b1100000) ||
         (fetch_rsp_instr[31:25] == 7'b1101000));
    assign convert_req_valid = (state_q == CORE_EXECUTE) && fetch_rsp_valid &&
        dec.legal && convert_instruction && helper_group_supported && rf_operands_ready &&
        !load_policy_block && !dependency_hazard && !writeback_conflict && rm_halt_ready && !unit_hold;
    assign convert_rsp_ready = !lsu_rsp_fire && !mul_rsp_fire &&
        (!convert_rsp_to_fp || rf_wb_ready);
    assign convert_rsp_fire = convert_rsp_valid && convert_rsp_ready;
    Gpu_fpConvertBackend #(.LANES(LANES), .SLICES(SLICE_COUNT)) u_fp_convert (
        .i_clk(i_clk), .i_rst_n(i_rst), .i_req_valid(convert_req_valid),
        .o_req_ready(convert_req_ready), .i_warp(group_warp_q),
        .i_rd(dec.rd), .i_mask(group_mask_q & ~rm_fault),
        .i_to_fp(fetch_rsp_instr[28]), .i_signed(!fetch_rsp_instr[20]),
        .i_rm((fetch_rsp_instr[14:12] <= 3'b100) ? fetch_rsp_instr[14:12] : 3'b000),
        .i_lane_rm(lane_rm),
        .i_values(fetch_rsp_instr[28] ? x_rs1_data : f_rs1_data),
        .o_rsp_valid(convert_rsp_valid), .i_rsp_ready(convert_rsp_ready),
        .o_warp(convert_rsp_warp), .o_rd(convert_rsp_rd), .o_mask(convert_rsp_mask),
        .o_to_fp(convert_rsp_to_fp), .o_results(convert_rsp_results),
        .o_fflags(convert_rsp_fflags), .o_busy(convert_busy)
    );
    // An FP load written on the load channel does not hold the FP result back (the debug retire2
    // port then reports only the load).
    assign fp_rsp_ready = !(lsu_rsp_fire && !(lsu_rsp_load && lsu_rsp_mem_fp)) && !mul_rsp_fire &&
        !convert_rsp_fire && rf_wb_ready && !simple_f_first;
    assign fp_rsp_fire  = fp_rsp_valid && fp_rsp_ready;

    Gpu_fpBackend #(
        .LANES       (LANES),
        .SLICES       (SLICE_COUNT),
        .REG_ADDR    (REG_ADDR),
        .MAX_INFLIGHT(FP_MAX_INFLIGHT)
    ) u_fp_backend (
        .i_clk        (i_clk),
        .i_rst_n      (i_rst),
        .i_req_valid  (fp_req_valid),
        .o_req_ready  (fp_req_ready),
        .i_req_warp   (group_warp_q),
        .i_req_rd     (dec.rd),
        .i_active_mask(fp_req_mask),
        .i_op         (dec.fp_op),
        .i_rm         (dec.fp_rm),
        .i_lane_rm    (lane_rm),
        .i_src1       (f_rs1_data),
        .i_src2       (f_rs2_data),
        .i_src3       (f_rs3_data),
        .o_rsp_valid  (fp_rsp_valid),
        .i_rsp_ready  (fp_rsp_ready),
        .o_rsp_warp   (fp_rsp_warp),
        .o_rsp_rd     (fp_rsp_rd),
        .o_rsp_mask   (fp_rsp_mask),
        .o_results    (fp_rsp_results),
        .o_fflags     (fp_rsp_fflags),
        .o_busy       (fp_busy)
    );

    // Collectives are accepted only after older memory traffic has drained,
    // giving the barrier a simple acquire/release contract for this in-order
    // research core. Arrived lanes disappear from the scheduler until their
    // tagged barrier/reduction response is consumed.
    assign collective_req_valid = (state_q == CORE_EXECUTE) &&
        fetch_rsp_valid && dec.legal && dec.collective && rf_operands_ready &&
        !load_policy_block && !dependency_hazard && !writeback_conflict && memory_drained &&
        (!SSR || ssr_ctx_quiet) && !unit_hold;
    assign collective_rsp_ready = !lsu_rsp_fire && !mul_rsp_fire &&
        !convert_rsp_fire && !fp_rsp_fire && (!collective_rsp_reduce || rf_wb_ready);
    assign collective_rsp_fire = collective_rsp_valid && collective_rsp_ready;

    assign o_cluster_coll_valid = collective_req_valid;
    assign collective_req_ready = i_cluster_coll_ready;
    assign o_cluster_coll_reduce = dec.collective_reduce;
    assign o_cluster_coll_max = dec.collective_max;
    assign o_cluster_coll_warp = group_warp_q;
    assign o_cluster_coll_rd = dec.rd;
    assign o_cluster_coll_mask = group_mask_q;
    assign o_cluster_coll_values = f_rs1_data;
    assign collective_blocked_lanes = i_cluster_coll_blocked;
    assign collective_rsp_valid = i_cluster_coll_rsp_valid;
    assign o_cluster_coll_rsp_ready = collective_rsp_ready;
    assign collective_rsp_reduce = i_cluster_coll_rsp_reduce;
    assign collective_rsp_warp = i_cluster_coll_rsp_warp;
    assign collective_rsp_rd = i_cluster_coll_rsp_rd;
    assign collective_rsp_mask = i_cluster_coll_rsp_mask;
    assign collective_rsp_result = i_cluster_coll_rsp_result;
    assign collective_rsp_fflags = i_cluster_coll_rsp_fflags;
    assign collective_busy = i_cluster_coll_busy;
    assign collective_processing = i_cluster_coll_processing;

    assign o_dbg_fp_busy = fp_busy || d_busy;

    always_comb begin
        instruction_ready = 1'b0;
        if ((state_q == CORE_EXECUTE) && fetch_rsp_valid) begin
            if (load_policy_block || !rf_operands_ready) begin
                instruction_ready = 1'b0;
            end else if(dec.fp64&&dec.legal) begin
                instruction_ready=d_done && rf_wb_ready &&
                    !(dec.write_x && (lsu_load_x_fire||mul_rsp_fire||
                      (convert_rsp_fire&&!convert_rsp_to_fp))) &&
                    !(dec.write_f && (fp_rsp_fire||
                      (convert_rsp_fire&&convert_rsp_to_fp)||
                      (collective_rsp_fire&&collective_rsp_reduce)));
            end else if (!dec.legal || (dec.fp_helper && !helper_group_supported) ||
                dec.system_halt || dec.fence || frep_fault) begin
                // Do not let termination/fence overtake queued stores or a
                // potentially faulting load (SSR: nor the write stream's elements).
                instruction_ready = all_operations_drained && (!SSR || ssr_drain_ok);
            end else if (dependency_hazard || writeback_conflict || csr_fp_wait) begin
                instruction_ready = 1'b0;
            end else if (unit_hold && (dec.int_mul || dec.fp_req || convert_instruction || dec.collective)) begin
                instruction_ready = 1'b0;   // unit start priority (unit_req_q)
            end else if (dec.int_mul) begin
                instruction_ready = mul_req_ready;
            end else if (dec.fp_req) begin
                instruction_ready = fp_req_ready && rm_halt_ready;
            end else if (convert_instruction) begin
                instruction_ready = convert_req_ready && rm_halt_ready;
            end else if (dec.collective) begin
                instruction_ready = collective_req_ready && memory_drained && (!SSR || ssr_ctx_quiet);
            end else begin
                instruction_ready = 1'b1;
            end
        end
    end
    // With more than one resident warp, a blocked instruction is consumed
    // from the fetch response but its PC is left unchanged. The scheduler has
    // already rotated to another warp, so the blocked group will be retried
    // after useful work from its peers. One-warp mode retains the old hold
    // behavior for a blocked fetched instruction.
    assign fetch_rsp_ready = (state_q == CORE_EXECUTE) && fetch_rsp_valid &&
        (instruction_ready ||
         ((SLICE_COUNT > 1) && !d_busy && !d_start && !rf_replay && !rf_collect_candidate &&
          !beat_hold && !frep_hold) ||
         (group_mask_q == '0));
    assign execute_fire = (state_q == CORE_EXECUTE) &&
        fetch_rsp_valid && fetch_rsp_ready && instruction_ready;
    assign yield_fire = (state_q == CORE_EXECUTE) && fetch_rsp_valid &&
        fetch_rsp_ready && !instruction_ready;
    assign o_dbg_load_scoreboard_stall =
        (state_q == CORE_EXECUTE) && fetch_rsp_valid &&
        dependency_hazard;

    // FREP execute-side loop state of every instruction stream (context). A FREP (frep.o/frep.i: rs1 =
    // repeat - 1, instr[24:20] = body length - 1, instr[31:25] = stagger: [3:0] rd/rs1/rs2/rs3 mask,
    // [6:4] smax) executes beat by beat on the primary path like an integer instruction. Each beat checks
    // that x[rs1] is the same in all its lanes and equal to the value of the earlier beats; otherwise the
    // FREP is illegal for all its lanes (it drains and halts them, earlier beats' lanes included). When the
    // FREP leaves the instruction buffer, the loop of its lanes (mask_q) becomes active: start = pc + 4,
    // end = pc + 4 * length, rem = x[rs1] (frep.o: redirects left; frep.i: repetitions left of the current
    // body instruction) and scount = iteration mod (smax + 1). While it is active, the lane-PC update of a
    // body instruction sends end back to start (frep.o) or keeps the PC (frep.i) while rem > 0, and the
    // instruction's pop (after its last beat) advances the state; the instruction buffer copies the state
    // at every stream start and mirrors it at fetch. The other lanes of the stream wait (frep_wait_lanes),
    // so the loop's lanes stay the stream's only lane group until the loop ends: after its last iteration,
    // or when every lane of it has halted. Each iteration is fetched, collected and scheduled again, so it
    // reads the latest register values through the normal scoreboards.
    logic [4:0] frep_xev;
    if (FREP) begin : g_frep
        logic [INSN_ADDR-1:0] start_q [0:STREAMS-1];
        logic [INSN_ADDR-1:0] end_q [0:STREAMS-1];
        logic [31:0] rep_q [0:STREAMS-1];
        logic [31:0] rem_q [0:STREAMS-1];
        logic [6:0] stagger_q [0:STREAMS-1];
        logic [2:0] scount_q [0:STREAMS-1];
        logic [SL-1:0] mask_q [0:STREAMS-1];
        // pend_q: a beat of the stream's FREP has executed; bad_q: one of its beats faulted.
        logic [STREAMS-1:0] active_q, inner_q, pend_q, bad_q, live;
        logic [STREAM_W-1:0] xs, ps;
        logic [SL-1:0] xmask;
        logic [31:0] first;
        logic uniform, body_p, redirect_p;

        function automatic logic in_body(input logic [STREAM_W-1:0] s, input logic [INSN_ADDR-1:0] pc);
            return active_q[s] && pc >= start_q[s] && pc <= end_q[s];
        endfunction
        // Body instruction at pc of stream s is redirected (to start, or to itself) under the current state.
        function automatic logic redirected(input logic [STREAM_W-1:0] s, input logic [INSN_ADDR-1:0] pc);
            return in_body(s, pc) && rem_q[s] != '0 && (inner_q[s] || pc == end_q[s]);
        endfunction
        function automatic logic [INSN_ADDR-1:0] next_pc(input logic [STREAM_W-1:0] s, input logic [INSN_ADDR-1:0] pc);
            if (redirected(s, pc)) return inner_q[s] ? pc : start_q[s];
            return pc + INSN_ADDR'(4);
        endfunction
        assign xs = STREAM_W'(int'(group_warp_q) / BEATS);
        assign ps = ib_pop_warp;
        assign xmask = SL'(group_mask_q) << ((int'(group_warp_q) % BEATS) * LANES);
        assign frep_seq_pc = next_pc(xs, group_pc_q);
        always_comb begin
            logic found;
            found = 1'b0;
            first = '0;
            uniform = 1'b1;
            for (int l = 0; l < LANES; l++)
                if (group_mask_q[l]) begin
                    if (!found) begin
                        found = 1'b1;
                        first = x_rs1_data[l*32 +: 32];
                    end else if (x_rs1_data[l*32 +: 32] != first) uniform = 1'b0;
                end
        end
        // Judged on settled operands only (no integer hazard on rs1).
        assign frep_fault = dec.frep && !dependency_hazard &&
            (!uniform || bad_q[xs] || (pend_q[xs] && first != rep_q[xs]));
        // The popped instruction is the presented one (fetch_rsp_*: a replay or a direct beat).
        assign body_p = ib_pop && in_body(ps, fetch_rsp_pc);
        assign redirect_p = body_p && redirected(ps, fetch_rsp_pc);
        always_comb begin
            frep_wait_lanes = '0;
            frep_retro_halt = '0;
            for (int s = 0; s < STREAMS; s++) begin
                live[s] = (mask_q[s] & ~halted_q[s*SL +: SL]) != '0;
                if (active_q[s]) frep_wait_lanes[s*SL +: SL] = ~mask_q[s];
            end
            if (execute_fire && frep_fault && pend_q[xs]) frep_retro_halt[int'(xs)*SL +: SL] = mask_q[xs];
        end
        // WARP_SLICES: a body instruction that keeps its PC (frep.i, or a frep.o body of one instruction)
        // must not yield after one of its beats executed: the buffer would offer it again with the lanes
        // at its PC, the executed ones included. It waits instead (as beat_hold does).
        if (BEATS > 1) begin : g_hold
            logic [STREAM_W-1:0] rs;
            assign rs = s_rsp_warp;
            assign frep_hold = !rf_replay && raw_fetch_rsp_valid && redirected(rs, raw_fetch_rsp_pc) &&
                (inner_q[rs] || start_q[rs] == end_q[rs]) && g_beats.emask_q[rs] != '0;
        end else begin : g_no_hold
            assign frep_hold = 1'b0;
        end
        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) begin
                active_q <= '0;
                inner_q <= '0;
                pend_q <= '0;
                bad_q <= '0;
                for (int s = 0; s < STREAMS; s++) begin
                    start_q[s] <= '0;
                    end_q[s] <= '0;
                    rep_q[s] <= '0;
                    rem_q[s] <= '0;
                    stagger_q[s] <= '0;
                    scount_q[s] <= '0;
                    mask_q[s] <= '0;
                end
            end else begin
                if (execute_fire && dec.frep) begin
                    if (frep_fault) bad_q[xs] <= 1'b1;
                    else begin
                        pend_q[xs] <= 1'b1;
                        rep_q[xs] <= first;
                        mask_q[xs] <= (pend_q[xs] ? mask_q[xs] : '0) | xmask;
                        inner_q[xs] <= fetch_rsp_instr[12];
                        stagger_q[xs] <= fetch_rsp_instr[31:25];
                        start_q[xs] <= group_pc_q + INSN_ADDR'(4);
                        end_q[xs] <= group_pc_q + INSN_ADDR'(4) * (INSN_ADDR'(fetch_rsp_instr[23:20]) + INSN_ADDR'(1));
                    end
                    // The FREP leaves the buffer after its last beat: its loop starts.
                    if (ib_pop && ps == xs) begin
                        pend_q[xs] <= 1'b0;
                        bad_q[xs] <= 1'b0;
                        if (!frep_fault && !bad_q[xs]) begin
                            active_q[xs] <= 1'b1;
                            rem_q[xs] <= first;
                            scount_q[xs] <= '0;
                        end
                    end
                end else if (redirect_p) begin
                    rem_q[ps] <= rem_q[ps] - 32'd1;
                    scount_q[ps] <= (scount_q[ps] == stagger_q[ps][6:4]) ? '0 : scount_q[ps] + 3'd1;
                end else if (body_p) begin
                    if (inner_q[ps]) begin
                        rem_q[ps] <= rep_q[ps];
                        scount_q[ps] <= '0;
                    end
                    if (fetch_rsp_pc == end_q[ps]) active_q[ps] <= 1'b0;
                end
                for (int s = 0; s < STREAMS; s++)
                    if (active_q[s] && !live[s]) active_q[s] <= 1'b0;
            end
        end
        // HEAD_INT_PRIORITY: a FREP chosen before a replay that does not execute (it faults and waits for the
        // drain) is not chosen first again until a FREP executes, so that the replays can drain.
        logic raw_block_q;
        always_ff @(posedge i_clk or negedge i_rst)
            if (!i_rst) raw_block_q <= 1'b0;
            else if (execute_fire && dec.frep) raw_block_q <= 1'b0;
            else if (raw_int_first && fetch_rsp_valid && dec.frep) raw_block_q <= 1'b1;
        assign frep_raw_ok = !raw_block_q;
        assign lp_active = active_q;
        assign lp_inner = inner_q;
        for (genvar s = 0; s < STREAMS; s++) begin : g_export
            assign lp_start_flat[s*INSN_ADDR +: INSN_ADDR] = start_q[s];
            assign lp_end_flat[s*INSN_ADDR +: INSN_ADDR] = end_q[s];
            assign lp_rep_flat[s*32 +: 32] = rep_q[s];
            assign lp_rem_flat[s*32 +: 32] = rem_q[s];
            assign lp_stagger_flat[s*7 +: 7] = stagger_q[s];
            assign lp_scount_flat[s*3 +: 3] = scount_q[s];
        end
        // Simulation statistics: loops started, body pops, body pops of iteration (repetition) >= 1,
        // faulting FREP beats, cycles a beat waited instead of yielding.
        assign frep_xev = {frep_hold && fetch_rsp_valid && !instruction_ready,
                           execute_fire && frep_fault,
                           body_p && rem_q[ps] != rep_q[ps],
                           body_p,
                           execute_fire && dec.frep && ib_pop && ps == xs && !frep_fault && !bad_q[xs]};
`ifndef SYNTHESIS
        // Checks: no FREP while its stream's loop runs; only rewritten body words execute in a body; after
        // a body pop every live lane of the loop is at the instruction's successor (the loop's lanes stay
        // one lane group).
        logic chk_q;
        logic [STREAM_W-1:0] chk_s_q;
        logic [INSN_ADDR-1:0] chk_pc_q;
        always_ff @(posedge i_clk) if (i_rst) begin
            if (execute_fire && dec.frep)
                assert(!active_q[xs]) else $fatal(1, "GPU FREP: FREP executed while its stream's loop is active");
            if (execute_fire && in_body(xs, group_pc_q))
                assert(Gpu_types::gpu_frep_body_insn(fetch_rsp_instr) || fetch_rsp_instr == 32'b0)
                    else $fatal(1, "GPU FREP: body executed a word the instruction buffer did not rewrite");
            chk_q <= body_p;
            chk_s_q <= ps;
            chk_pc_q <= next_pc(ps, fetch_rsp_pc);
            if (chk_q)
                for (int j = 0; j < BEATS; j++)
                    for (int l = 0; l < LANES; l++)
                        if (mask_q[chk_s_q][j*LANES+l] && !halted_q[int'(chk_s_q)*SL + j*LANES + l])
                            assert(lane_pc_q[int'(chk_s_q)*BEATS+j][l] == chk_pc_q)
                                else $fatal(1, "GPU FREP: loop lanes of stream %0d split (lane %0d at %h, expected %h)",
                                            chk_s_q, j*LANES+l, lane_pc_q[int'(chk_s_q)*BEATS+j][l], chk_pc_q);
        end
`endif
    end else begin : g_no_frep
        assign frep_seq_pc = group_pc_q + INSN_ADDR'(4);
        assign frep_fault = 1'b0;
        assign frep_hold = 1'b0;
        assign frep_raw_ok = 1'b1;
        assign frep_wait_lanes = '0;
        assign frep_retro_halt = '0;
        assign lp_active = '0;
        assign lp_inner = '0;
        assign lp_start_flat = '0;
        assign lp_end_flat = '0;
        assign lp_rep_flat = '0;
        assign lp_rem_flat = '0;
        assign lp_stagger_flat = '0;
        assign lp_scount_flat = '0;
        assign frep_xev = '0;
    end
    // Measurement events (the same definitions as the simulation-only FMA lane and instruction totals below).
    assign o_fma_lanes = (fp_req_valid && fp_req_ready &&
        (dec.fp_op inside {GPU_FP_OP_FMADD, GPU_FP_OP_FMSUB, GPU_FP_OP_FNMSUB, GPU_FP_OP_FNMADD})) ? fp_req_mask : '0;
    assign o_admitted = 2'(primary_new_fire) + 2'(s2_valid && s2_ready);
`ifndef SYNTHESIS
    // Instruction and FREP event totals since reset (simulation only), summed over the partitions and the
    // harness's kernel window by Gpu_partitionedCore ([gpu-frep], [gpu-frep-kernel]). In order: FP32 FMA
    // lane accepts of the FP backend (FMADD/FMSUB/FNMSUB/FNMADD, active lanes), FP32 arithmetic lane
    // accepts, FP32 arithmetic beat accepts, new instruction admissions (both outputs), fetch requests,
    // fetched words buffered, body words fetched again (FREP iteration or repetition >= 1), fetch-side loop
    // redirects, then frep_xev.
    localparam int unsigned FREP_EVENTS = 13;
    logic [FREP_EVENTS-1:0][63:0] frep_events, frep_inc;
    always_comb begin
        frep_inc = '0;
        if (fp_req_valid && fp_req_ready) begin
            if (dec.fp_op inside {GPU_FP_OP_FMADD, GPU_FP_OP_FMSUB, GPU_FP_OP_FNMSUB, GPU_FP_OP_FNMADD})
                frep_inc[0] = 64'($countones(fp_req_mask));
            frep_inc[1] = 64'($countones(fp_req_mask));
            frep_inc[2] = 64'd1;
        end
        frep_inc[3] = 64'(int'(primary_new_fire) + int'(s2_valid && s2_ready));
        frep_inc[4] = 64'(o_fetch_req_valid && i_fetch_req_ready);
        if (|u_fetch.arrive_accept) begin
            frep_inc[5] = 64'(u_fetch.arrive_count);
            frep_inc[6] = 64'(u_fetch.arrive_lp_replayed);
            frep_inc[7] = 64'(u_fetch.arrive_lp_redirect);
        end
        for (int e = 0; e < 5; e++) frep_inc[8+e] = 64'(frep_xev[e]);
    end
    always_ff @(posedge i_clk or negedge i_rst)
        if (!i_rst) frep_events <= '0;
        else for (int e = 0; e < FREP_EVENTS; e++) frep_events[e] <= frep_events[e] + frep_inc[e];
`endif

    assign im_wb_ready=im_fp ? (i_cluster_rf_lw_ready&&!(|lw_mask)) :
        (!lsu_load_x_fire&&!mul_rsp_fire&&!(convert_rsp_fire&&!convert_rsp_to_fp)&&
         !(execute_fire&&dec.write_x));
    assign im_wb_fire=im_wb_valid&&im_wb_ready;
    // Independent XRF/FRF arbitration. LSU completion may overlap an
    // instruction or FP completion targeting the other register file.
    always_comb begin
        x_wb_mask = '0;
        x_wb_warp = group_warp_q;
        x_wb_rd   = dec.rd;
        x_wb_data = simple_result;
        f_wb_mask = '0;
        f_wb_warp = group_warp_q;
        f_wb_rd   = dec.rd;
        f_wb_data = helper_result;

        if (lsu_load_x_fire) begin
            x_wb_mask = lsu_rsp_mask & ~lsu_rsp_fault_mask;
            x_wb_warp = lsu_rsp_warp;
            x_wb_rd   = lsu_rsp_rd;
            x_wb_data = lsu_rsp_data;
        end else if (mul_rsp_fire) begin
            x_wb_mask = mul_rsp_mask;
            x_wb_warp = mul_rsp_warp;
            x_wb_rd = mul_rsp_rd;
            x_wb_data = mul_rsp_result;
        end else if (convert_rsp_fire && !convert_rsp_to_fp) begin
            x_wb_mask = convert_rsp_mask;
            x_wb_warp = convert_rsp_warp;
            x_wb_rd = convert_rsp_rd;
            x_wb_data = convert_rsp_results;
        end else if (execute_fire && dec.legal && !dec.system_halt && !convert_instruction &&
                     !dec.fp_req && !dec.int_mul && !dec.collective) begin
            if (dec.fp_helper && helper_group_supported) begin
                x_wb_mask = group_mask_q & helper_write_int;
                x_wb_data = helper_result;
            end else if (!dec.fp_helper && dec.write_x) begin
                x_wb_mask = group_mask_q;
                x_wb_data = simple_result;
            end
        end

        if(execute_fire && dec.fp64 && dec.write_x)begin
            x_wb_mask=group_mask_q&~d_fault;
            for(int l=0;l<LANES;l++)x_wb_data[l*32+:32]=d_result[l*64+:32];
        end

        if(im_wb_fire&&!im_fp)begin
            x_wb_mask=im_rd=='0?'0:im_wb_mask;x_wb_warp=im_warp;x_wb_rd=im_rd;
            for(int l=0;l<LANES;l++)x_wb_data[l*32+:32]=im_wb_data[l*FLEN+:32];
        end
        if (convert_rsp_fire && convert_rsp_to_fp) begin
            f_wb_mask = convert_rsp_mask;
            f_wb_warp = convert_rsp_warp;
            f_wb_rd = convert_rsp_rd;
            f_wb_data = convert_rsp_results;
        end else if (fp_rsp_fire) begin
            f_wb_mask = fp_rsp_mask;
            f_wb_warp = fp_rsp_warp;
            f_wb_rd   = fp_rsp_rd;
            f_wb_data = fp_rsp_results;
        end else if (collective_rsp_fire && collective_rsp_reduce) begin
            f_wb_mask = collective_rsp_mask;
            f_wb_warp = collective_rsp_warp;
            f_wb_rd   = collective_rsp_rd;
            f_wb_data = {LANES{collective_rsp_result}};
        end else if (execute_fire && dec.legal && !dec.system_halt &&
                     !dec.fp_req && !dec.collective &&
                     dec.fp_helper && helper_group_supported && !convert_instruction) begin
            f_wb_mask = group_mask_q & helper_write_fp;
            f_wb_data = helper_result;
        end
        if(execute_fire && dec.fp64 && dec.write_f)begin
            f_wb_mask=group_mask_q&~d_fault;
            for(int l=0;l<LANES;l++)f_wb_data[l*32+:32]=d_result[l*64+:32];
        end
    end

    always_comb begin
        halted_set_mask = '0;
        if (execute_fire &&
            (!dec.legal || (dec.fp_helper && !helper_group_supported) ||
             dec.system_halt || frep_fault)) begin
            halted_set_mask = halted_set_mask | group_mask_q;
        end
        if(execute_fire&&dec.fp64)halted_set_mask|=d_fault&group_mask_q;
        if(execute_fire)halted_set_mask|=rm_fault&group_mask_q;
    end

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            state_q              <= CORE_EXECUTE;
            halted_q             <= '0;
            load_pending_q       <= '0;
            for (int w = 0; w < SLICE_COUNT; w++) load_inflight_q[w] <= '0;
            o_dbg_retire_valid   <= 1'b0;
            o_dbg_retire_mask    <= '0;
            o_dbg_retire_warp    <= '0;
            o_dbg_retire2_valid  <= 1'b0;
            o_dbg_retire2_mask   <= '0;
            o_dbg_retire2_warp   <= '0;
            o_dbg_last_wb_valid  <= 1'b0;
            o_dbg_last_wb_mask   <= '0;
            o_dbg_last_wb_rd     <= '0;
            o_dbg_last_wb_data   <= '0;
            for (int warp = 0; warp < SLICE_COUNT; warp++) begin
                for (int lane = 0; lane < LANES; lane++) begin
                    lane_pc_q[warp][lane] <= '0;
                end
                for (int reg_idx = 0; reg_idx < REG_COUNT; reg_idx++) begin
                    x_load_busy_q[warp][reg_idx] <= '0;
                    x_mul_busy_q[warp][reg_idx] <= '0;
                    x_convert_busy_q[warp][reg_idx] <= '0;
                    f_convert_busy_q[warp][reg_idx] <= '0;
                    f_load_busy_q[warp][reg_idx] <= '0;
                    f_fp_busy_q[warp][reg_idx] <= '0;
                end
            end
        end else begin
            // The LSU owns the highest-priority RF write port: response fire
            // is the actual architectural write edge, not merely data arrival.
            // x0 and fault-only loads complete on this edge without an RF write.
            if (lsu_rsp_fire && lsu_rsp_load) load_pending_q[lsu_rsp_warp] <= 1'b0;
            // Memory admission unit: faulting lanes were removed before the request.
            if (im_load_issue) load_pending_q[im_warp] <= 1'b1;
            if (GS_MODE)
                for (int w = 0; w < SLICE_COUNT; w++)
                    load_inflight_q[w] <= load_inflight_q[w] +
                        GS_CNT_W'(im_load_issue && im_warp == SLICE_W'(w)) -
                        GS_CNT_W'(lsu_rsp_fire && lsu_rsp_load && lsu_rsp_warp == SLICE_W'(w));
            o_dbg_retire_valid  <= 1'b0;
            o_dbg_retire_mask   <= '0;
            o_dbg_retire2_valid <= 1'b0;
            o_dbg_retire2_mask  <= '0;
            o_dbg_last_wb_valid <= 1'b0;
            o_dbg_last_wb_mask  <= '0;

            // LSU responses never fault (the memory admission unit removes faulting lanes before
            // the request; asserted below).
            if (halted_set_mask != '0)
                halted_q[(int'(group_warp_q) * LANES) +: LANES] <=
                    halted_q[(int'(group_warp_q) * LANES) +: LANES] | halted_set_mask;

            // Clear completed lanes; the memory admission unit reserves the destination of a newly
            // issued load.
            if (lsu_rsp_fire && lsu_rsp_load) begin
                if (lsu_rsp_mem_fp) begin
                    f_load_busy_q[lsu_rsp_warp][lsu_rsp_rd] <=
                        f_load_busy_q[lsu_rsp_warp][lsu_rsp_rd] &
                        ~(lsu_rsp_mask | lsu_rsp_fault_mask);
                end else if (lsu_rsp_rd != '0) begin
                    x_load_busy_q[lsu_rsp_warp][lsu_rsp_rd] <=
                        x_load_busy_q[lsu_rsp_warp][lsu_rsp_rd] &
                        ~(lsu_rsp_mask | lsu_rsp_fault_mask);
                end
            end
            // Memory admission unit: its destination had no load in flight (WAW check), so no
            // response clears the same entry on this edge.
            if (im_load_issue) begin
                if (im_fp)
                    f_load_busy_q[im_warp][im_rd] <= f_load_busy_q[im_warp][im_rd] | im_req_mask;
                else if (im_rd != '0)
                    x_load_busy_q[im_warp][im_rd] <= x_load_busy_q[im_warp][im_rd] | im_req_mask;
            end

            if (convert_rsp_fire) begin
                if (convert_rsp_to_fp)
                    f_convert_busy_q[convert_rsp_warp][convert_rsp_rd] <=
                        f_convert_busy_q[convert_rsp_warp][convert_rsp_rd] & ~convert_rsp_mask;
                else if (convert_rsp_rd != 0)
                    x_convert_busy_q[convert_rsp_warp][convert_rsp_rd] <=
                        x_convert_busy_q[convert_rsp_warp][convert_rsp_rd] & ~convert_rsp_mask;
            end
            if (execute_fire && convert_instruction) begin
                if (fetch_rsp_instr[28]) begin
                    f_convert_busy_q[group_warp_q][dec.rd] <=
                        (f_convert_busy_q[group_warp_q][dec.rd] &
                         ~((convert_rsp_fire && convert_rsp_to_fp &&
                            convert_rsp_warp == group_warp_q && convert_rsp_rd == dec.rd)
                            ? convert_rsp_mask : {LANES{1'b0}})) | (group_mask_q & ~rm_fault);
                end else if (dec.rd != 0) begin
                    x_convert_busy_q[group_warp_q][dec.rd] <=
                        (x_convert_busy_q[group_warp_q][dec.rd] &
                         ~((convert_rsp_fire && !convert_rsp_to_fp &&
                            convert_rsp_warp == group_warp_q && convert_rsp_rd == dec.rd)
                            ? convert_rsp_mask : {LANES{1'b0}})) | (group_mask_q & ~rm_fault);
                end
            end

            if (mul_rsp_fire && mul_rsp_rd != 0) begin
                x_mul_busy_q[mul_rsp_warp][mul_rsp_rd] <=
                    x_mul_busy_q[mul_rsp_warp][mul_rsp_rd] & ~mul_rsp_mask;
            end
            if (execute_fire && dec.int_mul && dec.rd != 0) begin
                x_mul_busy_q[group_warp_q][dec.rd] <=
                    (x_mul_busy_q[group_warp_q][dec.rd] &
                     ~((mul_rsp_fire && mul_rsp_warp == group_warp_q && mul_rsp_rd == dec.rd)
                         ? mul_rsp_mask : {LANES{1'b0}})) | group_mask_q;
            end

            if (fp_rsp_fire) begin
                f_fp_busy_q[fp_rsp_warp][fp_rsp_rd] <=
                    f_fp_busy_q[fp_rsp_warp][fp_rsp_rd] & ~fp_rsp_mask;
            end
            if (collective_rsp_fire && collective_rsp_reduce) begin
                f_fp_busy_q[collective_rsp_warp][collective_rsp_rd] <=
                    f_fp_busy_q[collective_rsp_warp][collective_rsp_rd] &
                    ~collective_rsp_mask;
            end
            if (execute_fire && (dec.fp_req || dec.collective_reduce) && !pipe_replay) begin
                f_fp_busy_q[group_warp_q][dec.rd] <=
                    (f_fp_busy_q[group_warp_q][dec.rd] &
                     ~((fp_rsp_fire && fp_rsp_warp == group_warp_q && fp_rsp_rd == dec.rd)
                       ? fp_rsp_mask : {LANES{1'b0}}) &
                     ~((collective_rsp_fire && collective_rsp_reduce &&
                        collective_rsp_warp == group_warp_q && collective_rsp_rd == dec.rd)
                       ? collective_rsp_mask : {LANES{1'b0}})) | (group_mask_q & ~rm_fault);
            end else if (execute_fire && pipe_replay && (|rm_fault)) begin
                // A pipelined instruction reserved its destination at collection: release the lanes that
                // fault at the replay (they produce no result).
                f_fp_busy_q[group_warp_q][dec.rd] <=
                    f_fp_busy_q[group_warp_q][dec.rd] & ~(rm_fault & group_mask_q) &
                    ~((fp_rsp_fire && fp_rsp_warp == group_warp_q && fp_rsp_rd == dec.rd)
                      ? fp_rsp_mask : {LANES{1'b0}}) &
                    ~((collective_rsp_fire && collective_rsp_reduce &&
                       collective_rsp_warp == group_warp_q && collective_rsp_rd == dec.rd)
                      ? collective_rsp_mask : {LANES{1'b0}});
            end

            if (lsu_rsp_fire) begin
                o_dbg_retire2_valid <= 1'b1;
                o_dbg_retire2_mask  <= lsu_rsp_mask | lsu_rsp_fault_mask;
                o_dbg_retire2_warp  <= lsu_rsp_warp;
            end else if (mul_rsp_fire) begin
                o_dbg_retire2_valid <= 1'b1;
                o_dbg_retire2_mask <= mul_rsp_mask;
                o_dbg_retire2_warp <= mul_rsp_warp;
            end else if (convert_rsp_fire) begin
                o_dbg_retire2_valid <= 1'b1;
                o_dbg_retire2_mask <= convert_rsp_mask;
                o_dbg_retire2_warp <= convert_rsp_warp;
            end else if (fp_rsp_fire) begin
                o_dbg_retire2_valid <= 1'b1;
                o_dbg_retire2_mask  <= fp_rsp_mask;
                o_dbg_retire2_warp  <= fp_rsp_warp;
            end else if (collective_rsp_fire) begin
                o_dbg_retire2_valid <= 1'b1;
                o_dbg_retire2_mask  <= collective_rsp_mask;
                o_dbg_retire2_warp  <= collective_rsp_warp;
            end

            if ((x_wb_mask != '0) || (f_wb_mask != '0)) begin
                o_dbg_last_wb_valid <= 1'b1;
                o_dbg_last_wb_mask  <= x_wb_mask | f_wb_mask;
                o_dbg_last_wb_rd    <= (x_wb_mask != '0) ? x_wb_rd : f_wb_rd;
                o_dbg_last_wb_data  <= (x_wb_mask != '0) ? x_wb_data : f_wb_data;
            end

            if(im_finish)begin
                for(int j=0;j<BEATS;j++)for(int l=0;l<LANES;l++)begin
                    if(im_finish_mask[j*LANES+l]&&!(SSR&&ssr_c_imp))
                        lane_pc_q[int'(im_finish_stream)*BEATS+j][l]<=im_pc+INSN_ADDR'(4);
                    if(im_fault_mask[j*LANES+l])halted_q[(int'(im_finish_stream)*BEATS+j)*LANES+l]<=1'b1;
                end
            end
            // FREP: a FREP whose later beat faults halts the lanes of its earlier beats as well, at the
            // FREP (they have executed nothing since; the stream holds the FREP until it pops).
            if (FREP)
                for (int w = 0; w < SLICE_COUNT; w++)
                    for (int l = 0; l < LANES; l++)
                        if (frep_retro_halt[w*LANES+l]) begin
                            halted_q[w*LANES+l] <= 1'b1;
                            lane_pc_q[w][l] <= group_pc_q;
                        end

            case (state_q)
                CORE_EXECUTE: begin
                    if (execute_fire) begin
                        if (!dec.legal || (dec.fp_helper && !helper_group_supported) ||
                            dec.system_halt || frep_fault) begin
                        end else if (dec.fp_req || dec.int_mul || convert_instruction) begin
                            // A pipelined instruction's lanes moved on when it was collected.
                            for (int lane = 0; lane < LANES; lane++) begin
                                if (group_mask_q[lane] && !pipe_replay) begin
                                    lane_pc_q[group_warp_q][lane] <= frep_seq_pc;
                                end
                            end
                            state_q <= CORE_EXECUTE;
                        end else if (dec.collective) begin
                            for (int lane = 0; lane < LANES; lane++) begin
                                if (group_mask_q[lane]) begin
                                    lane_pc_q[group_warp_q][lane] <= frep_seq_pc;
                                end
                            end
                            state_q <= CORE_EXECUTE;
                        end else begin
                            for (int lane = 0; lane < LANES; lane++) begin
                                if (group_mask_q[lane]) begin
                                    if (dec.branch) begin
                                        lane_pc_q[group_warp_q][lane] <= branch_taken(
                                            fetch_rsp_instr[14:12],
                                            x_rs1_data[(lane * 32) +: 32],
                                            x_rs2_data[(lane * 32) +: 32])
                                            ? (group_pc_q + dec.imm[INSN_ADDR-1:0])
                                            : (group_pc_q + INSN_ADDR'(4));
                                    end else if (dec.jal) begin
                                        lane_pc_q[group_warp_q][lane] <=
                                            group_pc_q + dec.imm[INSN_ADDR-1:0];
                                    end else if (dec.jalr) begin
                                        lane_pc_q[group_warp_q][lane] <= INSN_ADDR'(
                                            (x_rs1_data[(lane * 32) +: 32] + dec.imm) &
                                            32'hffff_fffe);
                                    end else begin
                                        lane_pc_q[group_warp_q][lane] <= frep_seq_pc;
                                    end
                                end
                            end
                        end

                        if (!(dec.load || dec.store) && !dec.fp_req && !dec.int_mul && !convert_instruction &&
                            !dec.collective) begin
                            o_dbg_retire_valid <= 1'b1;
                            o_dbg_retire_mask  <= group_mask_q;
                            o_dbg_retire_warp  <= group_warp_q;
                            state_q <= CORE_EXECUTE;
                        end
                    end
                end

                CORE_LSU_WAIT: begin
                    if (all_operations_drained) begin
                        state_q <= CORE_EXECUTE;
                    end
                end

                default: state_q <= CORE_EXECUTE;
            endcase
            // A pipelined instruction leaves the instruction buffer at collection: its lanes move to the next
            // instruction and its destination is reserved now (released by its FP response, as at execution).
            if (pipe_collect)
                for (int j = 0; j < BEATS; j++)
                    for (int l = 0; l < LANES; l++)
                        if (cmd_mask_sl[j*LANES + l]) begin
                            lane_pc_q[int'(o_cluster_rf_cmd_warp) + j][l] <= raw_fetch_rsp_pc + INSN_ADDR'(4);
                            f_fp_busy_q[int'(o_cluster_rf_cmd_warp) + j][pipe_rd][l] <= 1'b1;
                        end
        end
    end
`ifndef SYNTHESIS
    longint unsigned issue_new_count=0,issue_pair_count=0,issue_load_pairs=0,issue_store_pairs=0;
    longint unsigned issue_fp32_pairs=0,issue_fp64_pairs=0,issue_mem_fp32_overlap=0,issue_mem_fp64_overlap=0;
    longint unsigned issue_side_count=0,issue_mem_count=0;
    logic [1:0][7:0] kev_ssr;
    always_ff @(posedge i_clk)if(i_rst)begin
        if(primary_new_fire)issue_new_count<=issue_new_count+1;
        if(s2_valid&&s2_ready)begin
            issue_side_count<=issue_side_count+1;
        end
        if(issue_pair_fire)begin
            issue_pair_count<=issue_pair_count+1;
            if(s2_dec.store||s2_dec.fp64_store)issue_store_pairs<=issue_store_pairs+1;
            else issue_load_pairs<=issue_load_pairs+1;
            if(!rf_overlap_candidate&&dec.fp64)issue_fp64_pairs<=issue_fp64_pairs+1;
            else issue_fp32_pairs<=issue_fp32_pairs+1;
        end
        if(im_req_valid&&im_req_ready)begin
            issue_mem_count<=issue_mem_count+1;
            if(fp_req_valid&&fp_req_ready)issue_mem_fp32_overlap<=issue_mem_fp32_overlap+1;
            if(d_busy)issue_mem_fp64_overlap<=issue_mem_fp64_overlap+1;
        end
    end
    final $display("[gpu-issue] {\"hart_base\":%0d,\"window\":\"whole_program\",\"issue_slots\":%0d,\"backend_decouple\":%0d,\"new_instructions\":%0d,\"paired_cycles\":%0d,\"load_pairs\":%0d,\"store_pairs\":%0d,\"fp32_pairs\":%0d,\"fp64_pairs\":%0d,\"memory_requests\":%0d,\"fp32_accept_memory_overlap\":%0d,\"fp64_busy_memory_overlap\":%0d}",
        HARTID_BASE,ISSUE_SLOTS,1,issue_new_count+issue_side_count,issue_pair_count,issue_load_pairs,
        issue_store_pairs,issue_fp32_pairs,issue_fp64_pairs,issue_mem_count,issue_mem_fp32_overlap,issue_mem_fp64_overlap);
    always_ff @(posedge i_clk)if(i_rst&&im_req_valid&&im_req_ready&&im_store&&!(SSR&&ssr_c_imp))
        assert(!load_busy_w[im_warp]&&!rf_load_any[im_warp]&&
               (im_req_mask&halted_q[int'(im_warp)*LANES+:LANES])=='0)
            else $fatal(1,"GPU side store issued before older loads resolved or after a lane halted");
    always_ff @(posedge i_clk)if(i_rst&&lsu_load_x_fire)
        assert(x_wb_mask==(lsu_rsp_mask&~lsu_rsp_fault_mask)&&x_wb_warp==lsu_rsp_warp&&
               x_wb_rd==lsu_rsp_rd&&x_wb_data==lsu_rsp_data)
            else $fatal(1,"GPU integer LSU writeback was overwritten");
    always_ff @(posedge i_clk)if(i_rst)
        assert(int'(primary_new_fire)+int'(s2_valid&&s2_ready)<=ISSUE_SLOTS)
            else $fatal(1,"GPU new instruction admission exceeds ISSUE_SLOTS");
    always_ff @(posedge i_clk)if(i_rst&&fetch_rsp_valid&&dec.legal)
        assert(!(dec.load||dec.store||dec.fp64_load||dec.fp64_store))
            else $fatal(1,"GPU primary path presented a memory instruction");
    // The memory admission unit's address checks cover every LSU fault, so a load fault never
    // arrives with a response: faulting lanes are halted when their instruction is reported,
    // before any younger instruction of the stream is admitted.
    always_ff @(posedge i_clk)if(i_rst&&lsu_rsp_valid)
        assert(lsu_rsp_fault_mask=='0)else $fatal(1,"GPU LSU response faulted");
    always_ff @(posedge i_clk)if(i_rst&&im_load_issue&&lsu_rsp_fire&&lsu_rsp_load&&
                                 lsu_rsp_warp==im_warp&&lsu_rsp_rd==im_rd&&lsu_rsp_mem_fp==im_fp)
        assert(im_rd=='0&&!im_fp)else $fatal(1,"GPU memory admission reserved a destination with a load in flight");
    bit issue_mem_trace=$test$plusargs("ISSUE_MEM_TRACE");
    always_ff @(posedge i_clk)if(i_rst)
        assert(!(im_xport&&!rf_replay&&dec.legal&&(rf_collect_fire||execute_fire||d_start)&&
                 (dec.read_x_rs1||dec.read_x_rs2)))
            else $fatal(1,"GPU issue memory: address read collided with primary snapshot");
    always_ff @(posedge i_clk)if(i_rst && issue_mem_trace)
        $display("[issue-mem] %0t %m busy=%b finish=%b stream=%0d warp=%0d op=%b%b operands=%b/%b source=%b/%b/%b request=%b/%b response=%b/%b wb=%b/%b d=%b/%b raw=%h pc=%h ssr=%b/%b/%b take=%b mask=%h addr=%h data=%h rsp=%b/%0d/%0d push=%b/%0d/%h",
            $time,im_busy,im_finish,im_stream,im_warp,im_load,im_store,im_operands_valid,im_operands_ready,
            o_cluster_rf_sr_valid,i_cluster_rf_sr_ready,i_cluster_rf_sr_done_valid,im_req_valid,im_req_ready,
            lsu_rsp_valid,im_rsp_match,im_wb_valid,im_wb_ready,d_busy,1'b0,
            raw_fetch_rsp_instr,raw_fetch_rsp_pc,ssr_sel,ssr_c_imp,ssr_c_store,im_take&&im_cmd_ready,im_req_mask,
            im_addr,im_data,ssr_rsp,lsu_rsp_warp,lsu_rsp_rd,ssr_push,f_wb_warp,f_wb_mask);
    // Issue-slot trace for the GEMM peak analysis (11-06; simulation only). +ISSUE_TRACE prints one
    // line per cycle: cycle (harness count), instance, the executing instruction class (F fma, f other
    // fp, L load, S store, B branch/jump, A other, - none), the raw head class, the warps, a bit
    // string (see the list below), a constant '-' and four FP-write bits (FRF write channel used,
    // FP load written, FP result blocked, FP unit ready). No effect otherwise. The '-' column was
    // the removed DUAL_ISSUE second output's class (archived 11-07); it stays so that the column
    // layout of earlier traces is unchanged.
    bit issue_trace_on = $test$plusargs("ISSUE_TRACE");
    int unsigned issue_trace_cycle = 1;
    function automatic byte issue_class(input gpu_decode_t d);
        if (d.fp_req && d.read_f_rs3) return "F";
        if (d.fp_req || d.fp_helper) return "f";
        if (d.load) return "L";
        if (d.store) return "S";
        if (d.branch || d.jal || d.jalr) return "B";
        return "A";
    endfunction
    always_ff @(posedge i_clk) if (i_rst) begin
        issue_trace_cycle <= issue_trace_cycle + 1;
        if (issue_trace_on)
            $display("[issue] %0d %m %c %c %0d %0d %b%b%b%b%b%b%b%b%b%b%b%b%b%b%b%b%b %c %b%b%b%b", issue_trace_cycle,
                     fetch_rsp_valid ? issue_class(dec) : "-", raw_fetch_rsp_valid ? issue_class(raw_dec) : "-",
                     fetch_rsp_warp, raw_warp,
                     state_q == CORE_EXECUTE, fetch_rsp_valid, rf_replay, execute_fire, yield_fire,
                     rf_collect_fire, rf_overlap_candidate, 1'b0, raw_fetch_rsp_valid, dependency_hazard,
                     load_policy_block, raw_hazard, raw_load_block, instruction_ready, d_busy,
                     rf_collect_candidate, 1'b0, "-",
                     |f_wb_mask, lsu_load_f_fire, fp_rsp_valid && !fp_rsp_ready, fp_req_ready);
    end
    // Loss-trace state of this partition (11-09, simulation only; no effect on the design). The top,
    // Gpu_partitionedCore, prints it with the RF collector's state under +LOSS_TRACE; the bit list of
    // trc_bits is given there. trc_ex/trc_raw: class (issue_class, 'D' FP64) of the executing
    // instruction ('-' when nothing executes) and of the raw head ('-' when empty). trc_dep and
    // trc_raw_dep: the scoreboards that hold the presented instruction and the raw head (bit 0 FP load
    // in flight, 1 FP RF write not yet acknowledged, 2 FP result in flight, 3 FP conversion, 4 an
    // integer scoreboard). trc_ib_*: streams of the instruction buffer that are inactive, hold a
    // collected head, have buffered instructions, or wait for a fetch.
    byte trc_ex, trc_raw;
    logic [63:0] trc_bits;
    logic [4:0] trc_dep, trc_raw_dep;
    logic [7:0] trc_ib_ready, trc_ib_collected, trc_ib_empty, trc_ib_inactive, trc_fp_outstanding;
    logic trc_raw_loads_full, trc_loads_full;
    function automatic logic [3:0] trc_f(input logic [SLICE_W-1:0] w, input logic [REG_ADDR-1:0] r, input int l);
        return {f_convert_busy_q[w][r][l], f_fp_busy_q[w][r][l], f_rf_busy_q[w][r][l], f_load_busy_q[w][r][l]};
    endfunction
    function automatic logic trc_x(input logic [SLICE_W-1:0] w, input logic [REG_ADDR-1:0] r, input int l);
        return r != '0 && (x_load_busy_q[w][r][l] || x_mul_busy_q[w][r][l] || x_convert_busy_q[w][r][l]);
    endfunction
    function automatic logic trc_full(input logic [SLICE_W-1:0] w);
        return GS_MODE ? int'(load_occ[w]) >= int'(LOADS_PER_SLICE) : (load_pending_q[w] || (|rf_load_pending_q[w]));
    endfunction
    always_comb begin
        trc_ex = execute_fire ? ((ENABLE_FP64 && dec.fp64) ? "D" : issue_class(dec)) : "-";
        trc_raw = raw_fetch_rsp_valid ? issue_class(raw_dec) : "-";
        trc_dep = '0;
        trc_raw_dep = '0;
        for (int l = 0; l < LANES; l++) begin
            if (group_mask_q[l]) begin
                if (dec.read_f_rs1) trc_dep[3:0] = trc_dep[3:0] | trc_f(group_warp_q, dec.rs1, l);
                if (dec.read_f_rs2) trc_dep[3:0] = trc_dep[3:0] | trc_f(group_warp_q, dec.rs2, l);
                if (dec.read_f_rs3) trc_dep[3:0] = trc_dep[3:0] | trc_f(group_warp_q, dec.rs3, l);
                if (dec.write_f) trc_dep[3:0] = trc_dep[3:0] | trc_f(group_warp_q, dec.rd, l);
                if ((dec.read_x_rs1 && trc_x(group_warp_q, dec.rs1, l)) ||
                    (dec.read_x_rs2 && trc_x(group_warp_q, dec.rs2, l)) ||
                    (dec.write_x && trc_x(group_warp_q, dec.rd, l))) trc_dep[4] = 1'b1;
            end
            if (raw_mask[l]) begin
                if (raw_dec.read_f_rs1) trc_raw_dep[3:0] = trc_raw_dep[3:0] | trc_f(raw_warp, raw_dec.rs1, l);
                if (raw_dec.read_f_rs2) trc_raw_dep[3:0] = trc_raw_dep[3:0] | trc_f(raw_warp, raw_dec.rs2, l);
                if (raw_dec.read_f_rs3) trc_raw_dep[3:0] = trc_raw_dep[3:0] | trc_f(raw_warp, raw_dec.rs3, l);
                if (raw_dec.write_f) trc_raw_dep[3:0] = trc_raw_dep[3:0] | trc_f(raw_warp, raw_dec.rd, l);
                if ((raw_dec.read_x_rs1 && trc_x(raw_warp, raw_dec.rs1, l)) ||
                    (raw_dec.read_x_rs2 && trc_x(raw_warp, raw_dec.rs2, l)) ||
                    (raw_dec.write_x && trc_x(raw_warp, raw_dec.rd, l))) trc_raw_dep[4] = 1'b1;
            end
        end
        trc_ib_ready = '0;
        trc_ib_collected = '0;
        trc_ib_empty = '0;
        trc_ib_inactive = '0;
        for (int s = 0; s < STREAMS; s++) begin
            if (!u_fetch.active_q[s]) trc_ib_inactive = trc_ib_inactive + 8'd1;
            else if (u_fetch.collected_q[s]) trc_ib_collected = trc_ib_collected + 8'd1;
            else if (u_fetch.count_q[s] != '0) trc_ib_ready = trc_ib_ready + 8'd1;
            else trc_ib_empty = trc_ib_empty + 8'd1;
        end
        trc_fp_outstanding = 8'(u_fp_backend.outstanding_count_q);
        trc_raw_loads_full = trc_full(raw_warp);
        trc_loads_full = trc_full(group_warp_q);
        trc_bits = {5'd0, 3'($countones(cmd_cover)), replay_last, trc_raw_dep, trc_dep,
            drain_req_q, o_cluster_rf_cmd_valid, u_fp_backend.iter_active_q || (|u_fp_backend.shared_busy),
            trc_loads_full, trc_raw_loads_full, state_q == CORE_EXECUTE, 1'b0, csr_fp_wait,
            lsu_rsp_fire, lsu_rsp_valid, cmd_rest, writeback_conflict, lw_ready,
            lsu_load_f_fire, |f_wb_mask, rf_wb_ready, fp_rsp_valid && !fp_rsp_ready,
            u_fp_backend.capacity_available, u_fp_backend.warp_available, fp_req_ready, fp_req_valid,
            mem_hold, beat_hold, d_busy, 1'b0, raw_int_first,
            1'b0, 1'b0, 1'b0, 1'b0, instruction_ready,
            raw_load_block, raw_hazard, load_policy_block, dependency_hazard,
            i_cluster_rf_done_valid, i_cluster_rf_cmd_ready, rf_collect_fire, rf_overlap_candidate,
            rf_collect_candidate, raw_fetch_rsp_valid, yield_fire, execute_fire, rf_replay, fetch_rsp_valid};
    end
    // Kernel-window events of this partition (simulation only; Gpu_partitionedCore sums them over the
    // +MARK_* window and prints [gpu-kernel]). kev[i] is the increment of this cycle:
    //  0 FMA-family lane operations accepted by the FP backend (active lanes), 1 all FP backend lane
    //  operations, 2 architectural instructions admitted (primary and memory admission), 3 memory
    //  instructions admitted, 4 explicit memory beat requests, 5 their lanes, 6 SSR read element
    //  commands, 7 SSR read beat requests, 8 their lanes, 9 SSR lane pops (both read streams), 10 SSR
    //  lane pushes, 11 SSR write element commands, 12 SSR write beat requests, 13 their lanes; cycles
    //  (loss classes of the execute slot): 14 an FP backend accept, 15 an FP request refused by the
    //  backend (completion credits, a DIV/SQRT's slice, the units), 16 a replay that waits, 17 a yield, 18 nothing
    //  presented, 19 the presented instruction waits on SSR (stream element or write slot); exclusive
    //  classes of each cycle (one of 20-27 is 1): 20 an FP backend accept, 21 another instruction executes,
    //  22 the presented instruction waits on SSR, 23 a replay waits, 24 a yield, 25 nothing presented,
    //  26 an instruction is only collected, 27 any other wait of the presented instruction.
    logic [27:0][7:0] kev;
    always_comb begin
        logic fp_fire, fma, imp;
        fp_fire = fp_req_valid && fp_req_ready;
        fma = dec.fp_op inside {GPU_FP_OP_FMADD, GPU_FP_OP_FMSUB, GPU_FP_OP_FNMSUB, GPU_FP_OP_FNMADD};
        imp = SSR && ssr_c_imp;
        kev = '0;
        kev[0] = (fp_fire && fma) ? 8'($countones(group_mask_q)) : 8'd0;
        kev[1] = fp_fire ? 8'($countones(group_mask_q)) : 8'd0;
        kev[2] = 8'(primary_new_fire) + 8'(s2_valid && s2_ready);
        kev[3] = 8'(s2_valid && s2_ready);
        kev[4] = 8'(im_req_valid && im_req_ready && !imp);
        kev[5] = (im_req_valid && im_req_ready && !imp) ? 8'($countones(im_req_mask)) : 8'd0;
        kev[6] = 8'(SSR && ssr_sel && im_cmd_ready && !ssr_o_store);
        kev[7] = 8'(im_req_valid && im_req_ready && imp && !ssr_c_store);
        kev[8] = (im_req_valid && im_req_ready && imp && !ssr_c_store) ? 8'($countones(im_req_mask)) : 8'd0;
        kev[9] = kev_ssr[0];
        kev[10] = kev_ssr[1];
        kev[11] = 8'(SSR && ssr_sel && im_cmd_ready && ssr_o_store);
        kev[12] = 8'(im_req_valid && im_req_ready && imp && ssr_c_store);
        kev[13] = (im_req_valid && im_req_ready && imp && ssr_c_store) ? 8'($countones(im_req_mask)) : 8'd0;
        kev[14] = 8'(fp_fire);
        kev[15] = 8'(fp_req_valid && !fp_req_ready);
        kev[16] = 8'(rf_replay && !fetch_rsp_ready);
        kev[17] = 8'(yield_fire);
        kev[18] = 8'(!fetch_rsp_valid);
        kev[19] = 8'(SSR && fetch_rsp_valid && dec.legal && ssr_p_wait);
        if (fp_fire) kev[20] = 8'd1;
        else if (execute_fire) kev[21] = 8'd1;
        else if (SSR && fetch_rsp_valid && dec.legal && ssr_p_wait) kev[22] = 8'd1;
        else if (rf_replay && !fetch_rsp_ready) kev[23] = 8'd1;
        else if (yield_fire) kev[24] = 8'd1;
        else if (!fetch_rsp_valid) kev[25] = 8'd1;
        else if (rf_collect_fire) kev[26] = 8'd1;
        else kev[27] = 8'd1;
    end
    if (SSR) begin : g_ssr_events
        assign kev_ssr = {g_ssr.u_ssr.ev_push, g_ssr.u_ssr.ev_pop};
    end else begin : g_no_ssr_events
        assign kev_ssr = '0;
    end
`endif
endmodule

/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on IMPORTSTAR */
/* verilator lint_on DECLFILENAME */
