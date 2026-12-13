/* verilator lint_off DECLFILENAME */
/* verilator lint_off PINCONNECTEMPTY */
/* verilator lint_off UNUSEDSIGNAL */
// The GPU top. Each partition is a Gpu_partitionCore (GpuCore.sv, compiled
// separately from the filelist).
//
// P = 4*PARTITIONS physically independent SIMT issue/execute partitions.
// SLICE_COUNT is resident slices PER PARTITION, not total physical width.
// All partitions share one widened Common_globalLsu (one waiting FIFO; serial
// or, with LSU_PIPELINED, pipelined line service), one common banked FP RF
// pool, and one cluster-wide barrier/reduction coordinator.
module Gpu_partitionedCore #(
    // Main memory: one per core, one address space [0, 2^DATA_ADDR) that holds code and data (the
    // harness's one array; tools/lib/memory_config.py). The instruction port (o_ext_imem_*) and the
    // data port (o_ext_dmem_*) are two ports of that memory: INSN_ADDR is the instruction side's
    // reach, the whole main memory or its code region from address 0 (memory.fetch_reach). No address
    // is decoded as code or data. TOHOST_ADDR is the byte address of the host word, a word of main
    // memory. The instruction side does not observe stores (no self-modifying code). i_imem_we and
    // i_dmem_we load the in-core memories of EXTERNAL_MEM = 0 (benches) and are tied off otherwise.
    // The defaults (a 64 KiB space, host word 0xfff8) are those of the unit benches; the experiment flow
    // and the synthesis points set every width and TOHOST_ADDR from the main memory map.
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,
    parameter int unsigned PARTITIONS = 2,
    parameter bit ENABLE_FP64 = 1'b0,
    parameter int unsigned FP64_FMA_UNITS = 2,
    // FP64 DIV/SQRT units: per partition, or with FP64_DIVSQRT_SHARED per core.
    parameter int unsigned FP64_DIVSQRT_UNITS = 1,
    // fp_resources pool_scope core_shared (11-08): FP64_DIVSQRT_UNITS DIV/SQRT workers in one pool
    // (Gpu_fp64DivSqrtPool) serve the D engines of all partitions; each partition keeps its
    // FP64_FMA_UNITS FMA workers and has no DIV/SQRT unit of its own. 0: partition-local (unchanged).
    parameter bit FP64_DIVSQRT_SHARED = 1'b0,
    parameter int unsigned FLEN = ENABLE_FP64 ? 64 : 32,
    parameter int unsigned LANES = 4,
    parameter int unsigned SLICE_COUNT = 1,
    parameter int unsigned SLICE_W = SLICE_COUNT > 1 ? $clog2(SLICE_COUNT) : 1,
    // FP backend completion credits per partition (Gpu_partitionCore).
    parameter int unsigned FP_MAX_INFLIGHT = SLICE_COUNT > 8 ? SLICE_COUNT : 8,
    parameter int unsigned LOAD_POLICY = 0,
    parameter int unsigned INSN_ADDR = 16,
    parameter int unsigned DATA_ADDR = 16,
    parameter int unsigned REG_ADDR = 5,
    parameter int unsigned XLEN = 32,
    parameter int unsigned INSN_MEM_DEPTH = 16384,
    parameter int unsigned DATA_MEM_DEPTH = 16384,
    parameter int unsigned MEM_QUEUE_DEPTH = 4,
    // Common LSU service: 0 serial (one group at a time), 1 pipelined.
    parameter bit          LSU_PIPELINED = 1'b0,
    // Ideal memory, simulation only (11-07 unlimited-bandwidth special case): the common LSU's
    // IDEAL_MEM engine; needs LSU_PIPELINED and the DPI harness workloads/runtime/ideal_sim.cpp.
    // 0 keeps the core unchanged.
    parameter bit          IDEAL_MEM = 1'b0,
    // Data cache inside the common LSU, set from the experiment's
    // cache block (tools/lib/dcache_config.py); 0 keeps the cache-less LSU.
    // DSIDE 2: the partitions are the sources of the wide D-side layer on the data cache.
    // DSIDE 3: the scratchpad organization (rtl-common/tcdm): the PARTITIONS partitions are the sources of
    // the wide front end on the scratchpad fabric (Common_dsideWideL1 BACKEND = 1: one 32-bit word
    // requester per lane, P in all; same-word lanes of one request merge, no merge across partitions;
    // responses in request order per partition; ceil(DCACHE_LSU_SLOTS / PARTITIONS) completion slots each): a
    // word-interleaved TCDM of TCDM_BYTES in TCDM_BANKS single-cycle banks (0: 2P) at TCDM_BASE, the DMA
    // engine with its registers at DMA_BASE (DMA_QUEUE, DMA_BURST, DMA_FIFO, DMA_CONC; one staging copy
    // of the registers per partition; DCACHE_MAX_OUTSTANDING burst reads in flight) and the external memory
    // model (DCACHE_REFILL_LATENCY, no request cap) for every other address below 2^DATA_ADDR. Needs LSU_PIPELINED,
    // EXTERNAL_MEM, no data cache, no IDEAL_MEM and MEM_LINE_BYTES = DCACHE_REFILL_BYTES = 4P (the
    // external beat); SSR and FREP may be set (organization C on the scratchpad: the stream element commands
    // of a partition leave through its own source, see SSR below). The partitions' address checks accept the
    // two apertures (Gpu_issueMem); a
    // partition's memory is idle (barriers, FENCE, halt) when its own source is drained, independent of
    // the DMA. o_measure then holds the fabric's counters (tcdm) and the partitions' work while the DMA is
    // busy (dma_overlap), as the MIMD cluster's and the RVV core's, and then the wide layer's (dside_wide).
    // TCDM_MAPPING = 1 (DSIDE 3, two or more partitions; the Mimd_cluster's name): private per-partition regions
    // (Common_dsideWideL1 PER_SOURCE): partition p reaches only region p, TCDM_BYTES / PARTITIONS bytes from
    // TCDM_BASE + p * TCDM_BYTES / PARTITIONS in its own TCDM_BANKS / PARTITIONS banks (the fabric's simulation
    // assertion stops an access to another region); the DMA reaches every region. TCDM_BROADCAST = 1 (with
    // TCDM_MAPPING = 1) adds the DMA broadcast (the BCAST register: one inbound command written into several
    // regions). 0: the word-interleaved TCDM shared by the partitions.
    parameter int unsigned DSIDE = 0,
    parameter logic [31:0] TCDM_BASE = 32'h1000_0000,
    parameter int unsigned TCDM_BYTES = 65536,
    parameter int unsigned TCDM_BANKS = 0,
    parameter int unsigned TCDM_MAPPING = 0,
    parameter int unsigned TCDM_BROADCAST = 0,
    parameter logic [31:0] DMA_BASE = 32'h1100_0000,
    parameter int unsigned DMA_QUEUE = 4,
    parameter int unsigned DMA_BURST = 8,
    parameter int unsigned DMA_FIFO = 8,
    parameter int unsigned DMA_CONC = 1,
    parameter bit          DCACHE_ENABLE = 1'b0,
    parameter int unsigned DCACHE_CAPACITY_BYTES = 65536,
    parameter int unsigned DCACHE_LINE_BYTES = 64,
    parameter int unsigned DCACHE_WAYS = 8,
    parameter int unsigned DCACHE_BANKS = 4,
    parameter int unsigned DCACHE_BANK_MAP = 0,
    parameter int unsigned DCACHE_PORTS = 1,
    parameter int unsigned DCACHE_MSHRS = 8,
    parameter int unsigned DCACHE_SECONDARY = 4,
    parameter int unsigned DCACHE_WRITE_POLICY = 0,
    parameter int unsigned DCACHE_WB_DEPTH = 8,
    parameter int unsigned DCACHE_HIT_LATENCY = 1,
    parameter int unsigned DCACHE_REQ_NET = 0,
    parameter int unsigned DCACHE_RSP_NET = 0,
    parameter int unsigned DCACHE_REFILL_LATENCY = 50,
    parameter int unsigned DCACHE_REFILL_BYTES = 16,
    parameter int unsigned DCACHE_MAX_OUTSTANDING = 8,
    // Completion slots of the core's D-side (request groups accepted whose response was not taken yet):
    // DSIDE 2 and 3, ceil(DCACHE_LSU_SLOTS / PARTITIONS) per partition source of the wide layer; DSIDE 0
    // with the data cache, DCACHE_LSU_SLOTS in the shared LSU's cached engine.
    parameter int unsigned DCACHE_LSU_SLOTS = 16,
    // Front end: per-stream instruction buffers (Gpu_warpIBuffer); FETCH_IBUF_WIDTH instruction
    // words per fetch and per partition fetch port, FETCH_IBUF_DEPTH entries per buffer.
    parameter int unsigned FETCH_IBUF_DEPTH = 8,
    parameter int unsigned FETCH_IBUF_WIDTH = 4,
    parameter int unsigned MEM_LINE_BYTES = 4*LANES*PARTITIONS,
    parameter bit MEASURE_ENABLE = 1'b0,
    parameter int unsigned GLOBAL_MEM_LATENCY = 1,
    // Sustained external bandwidth, bytes per cycle, of every D-side organization (Common_bwLimiter; 0: none).
    parameter int unsigned EXT_BW_BYTES = 0,
    parameter bit EXTERNAL_MEM = 1'b0,
    parameter bit RESET_STORAGE = 1'b0,
    // Integer register file storage per partition (GpuCore.sv, Gpu_regFile): 0 flip-flops; 1 synchronous-read
    // arrays (CommonRfSram; SRAM macros with rf.storage "sram"), read one cycle ahead.
    parameter bit RF_SRAM = 1'b0,
    // Per partition: collect the fetch head while a collected instruction replays (GpuCore.sv).
    parameter bit RF_COLLECT_OVERLAP = 1'b0,
    // Per partition: the fetch head's plain integer/control work before a pending replay (GpuCore.sv).
    parameter bit HEAD_INT_PRIORITY = 1'b0,
    // Per partition: WARP_SLICES (2 or 4) four-thread slices per warp, one slice per beat (GpuCore.sv);
    // needs RF_COLLECT_OVERLAP and a SLICE_COUNT divisible by WARP_SLICES. 1: one slice per warp.
    parameter int unsigned WARP_SLICES = 1,
    parameter int unsigned ISSUE_SLOTS = 1,
    // Load instructions in flight per warp (GpuCore.sv); 1 is the baseline.
    parameter int unsigned LOADS_PER_SLICE = 1,
    parameter int unsigned RF_BANKS = 8,
    parameter int unsigned RF_BANK_READ_PORTS = 3,
    parameter int unsigned RF_BANK_WRITE_PORTS = 1,
    // RF networks (rtl-common/interconnect/README.md): 0 crossbar, 1 grouped, 2 local.
    parameter int unsigned RF_READ_NETWORK = 0,
    parameter int unsigned RF_WRITE_NETWORK = 0,
    parameter int unsigned RF_NETWORK_GROUPS = 1,
    // RF bank mapping (tools/lib/interconnect_config.py MAPPINGS): 0 M0, 1 M1 (lane-major, GpuCommonFpRf).
    parameter int unsigned RF_BANK_MAPPING = 0,
    parameter int unsigned RF_COLLECTOR_SLOTS = 4,
    parameter int unsigned RF_LANE_WB_DEPTH = 2,
    // Per partition: an FP helper's FP-register write before the FP backend's response (1), and with
    // HEAD_INT_PRIORITY also an FMV.W.X before a pending replay (2) (GpuCore.sv). 0: unchanged.
    parameter int unsigned FP_MOVE_PRIORITY = 0,
    // PC-group leader policy per partition (GpuCore.sv, Gpu_warpScheduler): 0 round-robin (unchanged),
    // 1 min-PC; MINPC_GUARD consecutive diverged min-PC selections before one round-robin selection.
    parameter int unsigned GROUP_POLICY = 0,
    parameter int unsigned MINPC_GUARD = 64,
    // Instruction cache (rtl-common/icache/CommonIcache; a research axis, 11-09). 0: the ideal instruction
    // memory, unchanged. 1: one fetch unit per partition (windows of FETCH_IBUF_WIDTH words) behind a
    // CommonIcache with 32-byte lines and 2 ways; ICACHE_SHARE partitions per cache instance (1: private,
    // PARTITIONS: one shared cache), ICACHE_BANKS banks and ICACHE_CAPACITY bytes per instance, same-line
    // merging (ICACHE_MERGE), ICACHE_MSHRS per bank. The external instruction port then carries the
    // cache's refills: ICACHE_REFILL_BYTES/4 words at consecutive word addresses one cycle after their
    // address (ICACHE_REFILL_LATENCY, the main memory's latency; ICACHE_MAX_OUTSTANDING: the refill port).
    // The refill beats share the main memory's read budget with the data side (see "Main memory").
    // Needs EXTERNAL_MEM.
    parameter bit ICACHE = 1'b0,
    parameter int unsigned ICACHE_SHARE = 1,
    parameter int unsigned ICACHE_BANKS = 1,
    parameter bit ICACHE_MERGE = 1'b1,
    parameter int unsigned ICACHE_CAPACITY = 2048,
    parameter int unsigned ICACHE_MSHRS = 2,
    parameter int unsigned ICACHE_REFILL_LATENCY = 50,
    parameter int unsigned ICACHE_REFILL_BYTES = 16,
    parameter int unsigned ICACHE_MAX_OUTSTANDING = 8,
    // GPU-specific front-end options (11-09): ICACHE_L0_PER_STREAM, one line buffer per warp
    // (SLICE_COUNT/WARP_SLICES per partition) instead of one per fetch unit; FETCH_ALIGN, fetch windows
    // aligned to 4*FETCH_IBUF_WIDTH bytes, so that a window never spans two cache lines (also usable on
    // the ideal memory). 0: unchanged.
    parameter bit ICACHE_L0_PER_STREAM = 1'b0,
    parameter bit FETCH_ALIGN = 1'b0,
    // Per partition: stream semantic registers (GpuCore.sv SSR, GPU-RTL/ssr/GpuSsr.sv) with SSR_DEPTH-element
    // read FIFOs and an SSR_WDEPTH-element write FIFO per instruction stream. The streams use the
    // partition's memory admission unit and its memory port (no added bandwidth). The engine matches a
    // stream response to its FIFO entry by order, not by a tag: the responses of every four-thread slice
    // must return in the order of its requests, one response per request with all its lanes. The
    // cache-less shared LSU (DSIDE 0 without the data cache: one in-order response stream) and the
    // scratchpad's wide front end (DSIDE 3: the partition is one source, which exposes only its oldest
    // completion slot, so a TCDM response waits behind an older external one) give that order; the data-cache
    // configurations are not qualified for SSR. 0: unchanged.
    parameter bit SSR = 1'b0,
    parameter int unsigned SSR_DEPTH = 8,
    parameter int unsigned SSR_WDEPTH = 4,
    // FREP (frep.o/frep.i on custom-1, docs/ssr_frep.md section 5.3; GpuCore.sv): a re-fetched hardware loop
    // per instruction stream. 0: custom-1 is illegal and the core is unchanged.
    parameter bit FREP = 1'b0,
    parameter string INSN_FILEPATH = "",
    parameter string DATA_FILEPATH = ""
) (
    input logic i_clk, i_rst,
    input logic i_imem_we,
    input logic [INSN_ADDR-1:0] i_imem_waddr,
    input logic [31:0] i_imem_wdata,
    input logic i_dmem_we,
    input logic [DATA_ADDR-1:0] i_dmem_waddr,
    input logic [31:0] i_dmem_wdata,
    // Counters (MEASURE_ENABLE): o_measure concatenates the counter blocks of the D-side units, word 0
    // first, and o_measure_layout names their counter sets, byte i the set of block i, 0 for none
    // (rtl-common/measure/counter_sets.hpp): DSIDE 0 the shared LSU's (lsu; none with IDEAL_MEM, whose
    // per-partition ideal LSUs count nothing), 2 the wide layer's (dside_wide), 3 the fabric's (tcdm),
    // then dma_overlap and the wide layer's (dside_wide).
    output logic [32*((DSIDE == 3) ? 8 + 5 + 8 : 8)-1:0] o_measure,
    output logic [31:0] o_measure_layout,
    // Issue events per partition for measurement only (zero in synthesis; GpuCore.sv o_perf_*): the
    // stream instructions leaving the instruction buffers (primary and memory pops: stream, PC, the
    // stream's executed lanes; yields: beats executed in a presentation without a pop), scheduler
    // stream starts and min-PC guard fallbacks; o_dbg_issue_cfg = {INSN_ADDR, WARP_SLICES,
    // LANES, SLICE_COUNT, PARTITIONS} in bytes (bits 39:32 .. 7:0) for the harness.
    output logic [47:0] o_dbg_issue_cfg,
    output logic [PARTITIONS-1:0] o_dbg_issue_start,
    output logic [PARTITIONS-1:0] o_dbg_issue_guard,
    output logic [PARTITIONS*SLICE_W-1:0] o_dbg_issue_start_stream,
    output logic [PARTITIONS-1:0] o_dbg_issue_pop_valid,
    output logic [PARTITIONS*SLICE_W-1:0] o_dbg_issue_pop_stream,
    output logic [PARTITIONS*INSN_ADDR-1:0] o_dbg_issue_pop_pc,
    output logic [PARTITIONS*LANES*WARP_SLICES-1:0] o_dbg_issue_pop_mask,
    output logic [PARTITIONS-1:0] o_dbg_issue_pop2_valid,
    output logic [PARTITIONS*SLICE_W-1:0] o_dbg_issue_pop2_stream,
    output logic [PARTITIONS*INSN_ADDR-1:0] o_dbg_issue_pop2_pc,
    output logic [PARTITIONS*LANES*WARP_SLICES-1:0] o_dbg_issue_pop2_mask,
    output logic [PARTITIONS-1:0] o_dbg_issue_yield_valid,
    output logic [PARTITIONS*SLICE_W-1:0] o_dbg_issue_yield_stream,
    output logic [PARTITIONS*INSN_ADDR-1:0] o_dbg_issue_yield_pc,
    output logic [PARTITIONS*LANES*WARP_SLICES-1:0] o_dbg_issue_yield_mask,
    // Partition-major: partition p serves words p*FETCH_IBUF_WIDTH and up.
    output logic [PARTITIONS*FETCH_IBUF_WIDTH*(INSN_ADDR-2)-1:0] o_ext_imem_raddr,
    input logic [PARTITIONS*FETCH_IBUF_WIDTH*32-1:0] i_ext_imem_rdata,
    output logic [DATA_ADDR-$clog2(MEM_LINE_BYTES)-1:0] o_ext_dmem_raddr,
    input logic [MEM_LINE_BYTES*8-1:0] i_ext_dmem_rdata,
    output logic o_ext_dmem_we,
    output logic [DATA_ADDR-$clog2(MEM_LINE_BYTES)-1:0] o_ext_dmem_waddr,
    output logic [MEM_LINE_BYTES*8-1:0] o_ext_dmem_wdata,
    output logic [MEM_LINE_BYTES-1:0] o_ext_dmem_wstrb,
    output logic [31:0] o_tohost_data,
    output logic o_tohost_valid,
    output logic [PARTITIONS*SLICE_COUNT*LANES*INSN_ADDR-1:0] o_dbg_lane_pc,
    output logic [PARTITIONS*SLICE_COUNT*LANES-1:0] o_dbg_halted,
    output logic [PARTITIONS*LANES-1:0] o_dbg_active_mask,
    output logic [PARTITIONS*SLICE_W-1:0] o_dbg_active_warp,
    output logic [PARTITIONS*4-1:0] o_dbg_state,
    output logic [PARTITIONS-1:0] o_dbg_retire_valid,
    output logic [PARTITIONS*LANES-1:0] o_dbg_retire_mask,
    output logic [PARTITIONS*SLICE_W-1:0] o_dbg_retire_warp,
    output logic [PARTITIONS-1:0] o_dbg_retire2_valid,
    output logic [PARTITIONS*LANES-1:0] o_dbg_retire2_mask,
    output logic [PARTITIONS*SLICE_W-1:0] o_dbg_retire2_warp,
    output logic [PARTITIONS-1:0] o_dbg_last_wb_valid,
    output logic [PARTITIONS*LANES-1:0] o_dbg_last_wb_mask,
    output logic [PARTITIONS*REG_ADDR-1:0] o_dbg_last_wb_rd,
    output logic [PARTITIONS*LANES*32-1:0] o_dbg_last_wb_data,
    output logic o_dbg_mem_transaction_valid,
    output logic o_dbg_mem_transaction_write,
    output logic [PARTITIONS*LANES-1:0] o_dbg_mem_transaction_mask,
    output logic [31:0] o_dbg_mem_queue_count,
    output logic [PARTITIONS-1:0] o_dbg_load_scoreboard_stall,
    output logic o_dbg_barrier_wait,
    output logic [PARTITIONS-1:0] o_dbg_fp_busy,
    output logic o_dbg_global_mem_wait
);
    localparam int unsigned PHYSICAL_LANES = LANES*PARTITIONS;
    localparam int unsigned TOTAL_SLICES = SLICE_COUNT*PARTITIONS;
    localparam int unsigned GLOBAL_WARP_W = TOTAL_SLICES > 1 ? $clog2(TOTAL_SLICES) : 1;
    localparam int unsigned PART_W = PARTITIONS > 1 ? $clog2(PARTITIONS) : 1;
    localparam int unsigned LOCAL_META_W = SLICE_W+7;
    // Presence is separate from lane masks so even a fault-only completion
    // preserves its owner, destination register and integer/FP namespace.
    localparam int unsigned META_W = PARTITIONS*(LOCAL_META_W+1);
    // The collector snapshot of a command (Gpu_partitionCore rf_snapshot_t), with the pipelining marker and
    // the index of its pipelined-instruction entry.
    localparam int unsigned RF_META_BITS = 32+INSN_ADDR+SLICE_W+LANES*WARP_SLICES+2*LANES*32+1+
        ((RF_COLLECTOR_SLOTS > 1) ? $clog2(RF_COLLECTOR_SLOTS) : 1);
    localparam int unsigned FETCH_PORT_WORDS = PARTITIONS*FETCH_IBUF_WIDTH;
    // Instruction streams per partition (GpuCore STREAMS) and the cache's line buffers per fetch unit.
    localparam int unsigned STREAMS_PER_PART = SLICE_COUNT / ((WARP_SLICES > 1) ? WARP_SLICES : 1);
    localparam int unsigned ICACHE_CONTEXTS = ICACHE_L0_PER_STREAM ? STREAMS_PER_PART : 1;
    localparam int unsigned ICACHE_CTX_W = (ICACHE_CONTEXTS > 1) ? $clog2(ICACHE_CONTEXTS) : 1;

    // Instruction side: each partition's fetch port (window word addresses and data) and fetch request.
    logic [FETCH_PORT_WORDS*(INSN_ADDR-2)-1:0] core_imem_raddr;
    logic [FETCH_PORT_WORDS*32-1:0] core_imem_rdata;
    logic [PARTITIONS-1:0] fetch_req_valid, fetch_req_ready;
    logic [PARTITIONS-1:0][INSN_ADDR-1:0] fetch_req_addr;
    logic [PARTITIONS-1:0][SLICE_W-1:0] fetch_req_stream;

    // Collectors remain independent per partition; only the physical RF banks
    // and access fabric are shared. No command arbiter serializes partitions.
    logic [PARTITIONS-1:0] rf_cmd_valid, rf_cmd_ready, rf_done_valid, rf_done_ready;
    logic [PARTITIONS-1:0] drain_req;
    logic [PARTITIONS-1:0][SLICE_W-1:0] rf_cmd_warp;
    logic [PARTITIONS-1:0][LANES*WARP_SLICES-1:0] rf_cmd_mask;
    logic [PARTITIONS-1:0][2:0] rf_cmd_read_sources, rf_cmd_pair;
    logic [PARTITIONS-1:0][REG_ADDR-1:0] rf_cmd_rs1, rf_cmd_rs2, rf_cmd_rs3;
    logic [PARTITIONS-1:0][RF_META_BITS-1:0] rf_cmd_meta, rf_done_meta;
    // Source words and (FLEN 64 register pairs) the odd words of pair sources.
    logic [PARTITIONS-1:0][3*LANES*WARP_SLICES-1:0][31:0] rf_done_values, rf_done_high;
    logic [PARTITIONS-1:0] rf_wb_valid, rf_wb_ready, rf_wb_idle, rf_wb_pair;
    logic [PARTITIONS-1:0][LANES-1:0] rf_wb_mask, rf_ack_valid;
    logic [PARTITIONS-1:0][SLICE_W-1:0] rf_wb_warp;
    logic [PARTITIONS-1:0][REG_ADDR-1:0] rf_wb_rd;
    logic [PARTITIONS-1:0][LANES-1:0][FLEN-1:0] rf_wb_data;
    logic [PARTITIONS-1:0][LANES-1:0][SLICE_W-1:0] rf_ack_warp;
    logic [PARTITIONS-1:0][LANES-1:0][REG_ADDR-1:0] rf_ack_rd;
    // FP load write channel and its acknowledgements.
    logic [PARTITIONS-1:0] rf_lw_valid, rf_lw_ready, rf_lw_pair;
    logic [PARTITIONS-1:0][LANES-1:0] rf_lw_mask, rf_ack2_valid;
    logic [PARTITIONS-1:0][SLICE_W-1:0] rf_lw_warp;
    logic [PARTITIONS-1:0][REG_ADDR-1:0] rf_lw_rd;
    logic [PARTITIONS-1:0][LANES-1:0][FLEN-1:0] rf_lw_data;
    logic [PARTITIONS-1:0][LANES-1:0][SLICE_W-1:0] rf_ack2_warp;
    logic [PARTITIONS-1:0][LANES-1:0][REG_ADDR-1:0] rf_ack2_rd;

    logic [PARTITIONS-1:0] rf_sr_valid,rf_sr_double,rf_sr_ready,rf_sr_done_valid,rf_sr_done_ready;
    logic [PARTITIONS-1:0][SLICE_W-1:0] rf_sr_warp;
    logic [PARTITIONS-1:0][REG_ADDR-1:0] rf_sr_reg;
    logic [PARTITIONS-1:0][LANES-1:0] rf_sr_mask;
    logic [PARTITIONS-1:0][LANES-1:0][FLEN-1:0] rf_sr_data;
    logic [PARTITIONS-1:0] req_valid, req_ready, req_load, req_store, req_fp;
    logic [PARTITIONS-1:0] req_unsigned, rsp_ready, req_side, rsp_side;
    logic [LANES-1:0] req_mask [PARTITIONS];
    logic [1:0] req_size [PARTITIONS];
    logic [4:0] req_rd [PARTITIONS];
    logic [SLICE_W-1:0] req_warp [PARTITIONS];
    logic [LANES*32-1:0] req_addr [PARTITIONS], req_store_data [PARTITIONS];
    logic [PARTITIONS-1:0][LOCAL_META_W:0] req_metadata;
    for(genvar p=0;p<PARTITIONS;p++)begin:g_issue_memory_tag
        assign req_metadata[p]={1'b1,req_side[p],req_warp[p],req_rd[p],req_fp[p]};
    end
    logic [PARTITIONS-1:0] selected_parts;
    logic [PART_W-1:0] mem_rr_q, mem_leader;
    logic leader_valid;
    logic common_req_ready, common_rsp_valid, common_rsp_ready, common_idle;
    logic common_tohost_valid;
    logic [31:0] common_tohost_data, common_queue_count;
    logic [PHYSICAL_LANES-1:0] common_req_mask, common_rsp_mask, common_fault_mask;
    logic [PHYSICAL_LANES*32-1:0] common_req_addr, common_req_store_data, common_rsp_data;
    logic [META_W-1:0] common_req_meta, common_rsp_meta;
    logic common_rsp_load;

    logic [PARTITIONS-1:0] coll_valid, coll_ready, coll_reduce, coll_max, coll_rsp_ready;
    logic [SLICE_W-1:0] coll_warp [PARTITIONS];
    logic [REG_ADDR-1:0] coll_rd [PARTITIONS];
    logic [LANES-1:0] coll_mask [PARTITIONS];
    logic [LANES*32-1:0] coll_values [PARTITIONS];
    logic [PART_W-1:0] coll_rr_q, coll_leader;
    logic coll_leader_valid, global_coll_ready, global_coll_valid;
    logic global_coll_rsp_ready, global_coll_rsp_reduce, global_coll_busy, global_coll_processing;
    logic [GLOBAL_WARP_W-1:0] global_coll_warp, global_coll_rsp_warp;
    // FP64_DIVSQRT_SHARED: lane requests of every partition (port partition*LANES+lane) and responses.
    logic [PARTITIONS-1:0][LANES-1:0] div_valid, div_ready, div_rsp_valid, div_rsp_ready, div_rsp_illegal;
    logic [PARTITIONS-1:0][LANES-1:0][4:0] div_op, div_rsp_flags;
    logic [PARTITIONS-1:0][LANES-1:0][63:0] div_a, div_b, div_rsp_result;
    logic [PARTITIONS-1:0][LANES-1:0][2:0] div_rm;
    logic [TOTAL_SLICES*LANES-1:0] global_coll_blocked;
    logic [REG_ADDR-1:0] global_coll_rsp_rd;
    logic [LANES-1:0] global_coll_rsp_mask;
    logic [31:0] global_coll_rsp_result;
    logic [4:0] global_coll_rsp_flags;

    GpuCommonFpRf #(
        .FLEN(FLEN),
        .PARTITIONS(PARTITIONS), .LANES(LANES), .SLICE_COUNT(SLICE_COUNT),
        .REG_ADDR(REG_ADDR), .META_BITS(RF_META_BITS), .BANKS(RF_BANKS),
        .BANK_READ_PORTS(RF_BANK_READ_PORTS),
        .BANK_WRITE_PORTS(RF_BANK_WRITE_PORTS),
        .READ_TOPOLOGY(RF_READ_NETWORK), .WRITE_TOPOLOGY(RF_WRITE_NETWORK), .NETWORK_GROUPS(RF_NETWORK_GROUPS),
        .COLLECTOR_SLOTS(RF_COLLECTOR_SLOTS), .WB_DEPTH(RF_LANE_WB_DEPTH),
        .RESET_STORAGE(RESET_STORAGE), .MEASURE_ENABLE(MEASURE_ENABLE),
        .SPLIT_WRITES(1'b1), .BEATS(WARP_SLICES), .BANK_MAPPING(RF_BANK_MAPPING)
    ) u_rf (
        .clk(i_clk), .rst_n(i_rst),
        .cmd_valid(rf_cmd_valid), .cmd_ready(rf_cmd_ready),
        .cmd_warp(rf_cmd_warp), .cmd_mask(rf_cmd_mask),
        .cmd_read_sources(rf_cmd_read_sources), .cmd_pair(rf_cmd_pair),
        .cmd_rs1(rf_cmd_rs1), .cmd_rs2(rf_cmd_rs2), .cmd_rs3(rf_cmd_rs3),
        .cmd_meta(rf_cmd_meta), .done_valid(rf_done_valid),
        .done_ready(rf_done_ready), .done_meta(rf_done_meta),
        .done_values(rf_done_values), .done_high(rf_done_high), .wb_valid(rf_wb_valid),
        .wb_ready(rf_wb_ready), .wb_mask(rf_wb_mask), .wb_warp(rf_wb_warp),
        .wb_rd(rf_wb_rd), .wb_pair(rf_wb_pair), .wb_data(rf_wb_data),
        .ack_valid(rf_ack_valid), .ack_warp(rf_ack_warp), .ack_rd(rf_ack_rd),
        .wb_idle(rf_wb_idle),
        .lw_valid(rf_lw_valid), .lw_ready(rf_lw_ready), .lw_mask(rf_lw_mask), .lw_warp(rf_lw_warp),
        .lw_rd(rf_lw_rd), .lw_pair(rf_lw_pair), .lw_data(rf_lw_data),
        .ack2_valid(rf_ack2_valid), .ack2_warp(rf_ack2_warp), .ack2_rd(rf_ack2_rd),
        .sr_valid(rf_sr_valid),.sr_double(rf_sr_double),.sr_ready(rf_sr_ready),
        .sr_done_valid(rf_sr_done_valid),.sr_done_ready(rf_sr_done_ready),
        .sr_warp(rf_sr_warp),.sr_reg(rf_sr_reg),.sr_mask(rf_sr_mask),.sr_data(rf_sr_data)
    );

    // Main memory: one per core. The data side's external-memory model of the selected DSIDE holds the
    // core's main-memory read budget (Common_bwShared, EXT_BW_BYTES); the instruction cache's refill beats
    // (IREF_BYTES each) draw on it through mm_iref_req/mm_iref_ok. Without the cache there is no
    // instruction client.
    localparam int unsigned IREF_BYTES = ICACHE ? ICACHE_REFILL_BYTES : 0;
    logic mm_iref_req, mm_iref_ok;

    generate if (ICACHE) begin : g_icache
        localparam int unsigned BEAT_WORDS = ICACHE_REFILL_BYTES / 4;
        localparam int unsigned EXT_AW = INSN_ADDR - $clog2(ICACHE_REFILL_BYTES);
        localparam int unsigned UE = 11, BE = 6, REQUESTERS = (PARTITIONS / ICACHE_SHARE) * ICACHE_BANKS;
        logic [PARTITIONS-1:0][ICACHE_CTX_W-1:0] f_ctx;
        logic [PARTITIONS-1:0] f_rsp_valid;
        logic [PARTITIONS-1:0][FETCH_IBUF_WIDTH*32-1:0] f_rsp_data;
        logic ext_ren, idle;
        logic [EXT_AW-1:0] ext_raddr;
        logic [PARTITIONS-1:0][UE-1:0] ev_unit;
        logic [REQUESTERS-1:0][BE-1:0] ev_bank;
        for (genvar part = 0; part < PARTITIONS; part++) begin : g_ctx
            assign f_ctx[part] = ICACHE_CTX_W'(fetch_req_stream[part]);
            assign core_imem_rdata[part*FETCH_IBUF_WIDTH*32 +: FETCH_IBUF_WIDTH*32] = f_rsp_data[part];
        end
        CommonIcache #(
            .UNITS(PARTITIONS), .WORDS(FETCH_IBUF_WIDTH), .SHARE(ICACHE_SHARE), .BANKS(ICACHE_BANKS),
            .MERGE(ICACHE_MERGE), .CAPACITY_BYTES(ICACHE_CAPACITY), .LINE_BYTES(32), .MSHRS(ICACHE_MSHRS),
            .REFILL_LATENCY(ICACHE_REFILL_LATENCY), .REFILL_BYTES(ICACHE_REFILL_BYTES),
            .MAX_OUTSTANDING(ICACHE_MAX_OUTSTANDING), .AW(INSN_ADDR), .L0_CONTEXTS(ICACHE_CONTEXTS)
        ) u_icache (
            .clk(i_clk), .rst_n(i_rst), .f_req_valid(fetch_req_valid), .f_req_ready(fetch_req_ready),
            .f_req_addr(fetch_req_addr), .f_req_ctx(f_ctx), .f_rsp_valid(f_rsp_valid), .f_rsp_data(f_rsp_data),
            .ext_rreq(mm_iref_req), .ext_rok(mm_iref_ok),
            .ext_ren(ext_ren), .ext_raddr(ext_raddr), .ext_rdata(i_ext_imem_rdata[BEAT_WORDS*32-1:0]),
            .ev_unit(ev_unit), .ev_bank(ev_bank), .idle(idle));
        // The external port reads one refill beat: BEAT_WORDS consecutive words; the remaining word
        // addresses of the port repeat them.
        for (genvar k = 0; k < FETCH_PORT_WORDS; k++) begin : g_ext
            assign o_ext_imem_raddr[k*(INSN_ADDR-2) +: INSN_ADDR-2] =
                (INSN_ADDR-2)'(ext_raddr) * (INSN_ADDR-2)'(BEAT_WORDS) + (INSN_ADDR-2)'(k % BEAT_WORDS);
        end
        initial if (!EXTERNAL_MEM || BEAT_WORDS < 1 || BEAT_WORDS > FETCH_PORT_WORDS ||
                    ICACHE_REFILL_BYTES > 32 || (ICACHE_REFILL_BYTES & (ICACHE_REFILL_BYTES - 1)) != 0)
            $fatal(1, "Gpu_partitionedCore ICACHE needs EXTERNAL_MEM and a power-of-two refill beat of at most 32 B and at most the fetch port's %0d words", FETCH_PORT_WORDS);
`ifndef SYNTHESIS
        // Simulation only: event totals of the whole run and of the kernel window. The window is the
        // harness's: from the first store of 1 to the measurement_start markers (+MARK_START, one word
        // per thread, +MARK_THREADS up to 128) to the store that completes the measurement_end markers.
        // +ICACHE_STATS prints them at the end as [icache-gpu] and [icache-gpu-kernel] (JSON).
        localparam int unsigned NE = UE + BE;
        longint unsigned total [NE], at_start [NE], at_end [NE], inc [NE];
        longint unsigned cycle, start_cycle, end_cycle;
        longint unsigned mark_start, mark_end;
        int unsigned mark_threads;
        logic markers, started, ended;
        logic [127:0] starts, ends;
        always_comb begin
            for (int e = 0; e < UE; e++) begin
                inc[e] = 0;
                for (int u = 0; u < PARTITIONS; u++) inc[e] += longint'(ev_unit[u][e]);
            end
            for (int e = 0; e < BE; e++) begin
                inc[UE + e] = 0;
                for (int r = 0; r < REQUESTERS; r++) inc[UE + e] += longint'(ev_bank[r][e]);
            end
        end
        initial markers = $value$plusargs("MARK_START=%h", mark_start) && $value$plusargs("MARK_END=%h", mark_end) &&
                          $value$plusargs("MARK_THREADS=%d", mark_threads) && mark_threads >= 1 && mark_threads <= 128;
        always_ff @(posedge i_clk) if (!i_rst) begin
            for (int e = 0; e < NE; e++) total[e] <= 0;
            {cycle, start_cycle, end_cycle, started, ended, starts, ends} <= '0;
        end else begin
            logic [127:0] starts_next, ends_next;
            cycle <= cycle + 1;
            for (int e = 0; e < NE; e++) total[e] <= total[e] + inc[e];
            starts_next = starts;
            ends_next = ends;
            if (markers && o_ext_dmem_we)
                for (int w = 0; w < MEM_LINE_BYTES / 4; w++) begin
                    longint unsigned address;
                    address = longint'(o_ext_dmem_waddr) * MEM_LINE_BYTES + 4 * w;
                    if (o_ext_dmem_wstrb[4*w +: 4] == 4'hf && o_ext_dmem_wdata[32*w +: 32] == 32'd1) begin
                        if (address >= mark_start && address < mark_start + 4 * longint'(mark_threads))
                            starts_next[7'((address - mark_start) / 4)] = 1'b1;
                        if (address >= mark_end && address < mark_end + 4 * longint'(mark_threads))
                            ends_next[7'((address - mark_end) / 4)] = 1'b1;
                    end
                end
            starts <= starts_next;
            ends <= ends_next;
            if (markers && !started && starts_next != '0) begin
                started <= 1'b1;
                start_cycle <= cycle;
                for (int e = 0; e < NE; e++) at_start[e] <= total[e] + inc[e];
            end
            if (markers && !ended && ends_next == (mark_threads >= 128 ? '1 : ((128'd1 << mark_threads) - 1))) begin
                ended <= 1'b1;
                end_cycle <= cycle;
                for (int e = 0; e < NE; e++) at_end[e] <= total[e] + inc[e];
            end
        end
        function automatic string record(input longint unsigned values [NE], input longint unsigned base [NE]);
            string names [NE];
            string text;
            names = '{"requests", "accepted", "l0_hits", "accesses", "merged", "wait_conflict", "wait_same_line",
                      "wait_pending", "wait_busy", "wait_miss", "prefills", "lookups", "hits", "misses",
                      "misses_blocked", "fills", "refills"};
            text = "";
            for (int e = 0; e < NE; e++)
                text = {text, (e == 0) ? "" : ",", $sformatf("\"%s\":%0d", names[e], values[e] - base[e])};
            return text;
        endfunction
        final if ($test$plusargs("ICACHE_STATS")) begin
            longint unsigned zero [NE];
            for (int e = 0; e < NE; e++) zero[e] = 0;
            $display("[icache-gpu] {\"units\":%0d,\"instances\":%0d,\"banks\":%0d,\"l0_contexts\":%0d,%s}",
                     PARTITIONS, PARTITIONS / ICACHE_SHARE, ICACHE_BANKS, ICACHE_CONTEXTS, record(total, zero));
            if (started && ended)
                $display("[icache-gpu-kernel] {\"span_cycles\":%0d,%s}", end_cycle - start_cycle,
                         record(at_end, at_start));
        end
`endif
    end else begin : g_imem
        assign o_ext_imem_raddr = core_imem_raddr;
        assign core_imem_rdata = i_ext_imem_rdata;
        assign fetch_req_ready = '1;
        assign mm_iref_req = 1'b0;
        /* verilator lint_off UNUSEDSIGNAL */
        logic unused_iref_ok;
        assign unused_iref_ok = mm_iref_ok;
        /* verilator lint_on UNUSEDSIGNAL */
    end endgenerate

    initial begin
        if (DSIDE != 0 && DSIDE != 2 && DSIDE != 3) $fatal(1,"GPU: unsupported DSIDE mode");
        if (LANES != 4 || (PARTITIONS != 1 && PARTITIONS != 2 && PARTITIONS != 4))
            $error("Gpu_partitionedCore supports 1/2/4 independent four-lane partitions");
        if ((MEM_LINE_BYTES < 4) || ((MEM_LINE_BYTES & (MEM_LINE_BYTES - 1)) != 0) ||
            ($clog2(MEM_LINE_BYTES) >= DATA_ADDR))
            $error("MEM_LINE_BYTES must be a power of two fitting the data address space");
        if (XLEN != 32)
            $error("Gpu_partitionedCore supports FP32/RV32 datapaths only");
        if (SLICE_W != ((SLICE_COUNT > 1) ? $clog2(SLICE_COUNT) : 1))
            $fatal(1, "Common GPU RF requires the derived warp tag width");
        if (SSR && !((DSIDE == 0 && !DCACHE_ENABLE) || DSIDE == 3))
            $fatal(1, "GPU SSR needs in-order responses per partition: the cache-less LSU (DSIDE 0, DCACHE_ENABLE 0) or the scratchpad (DSIDE 3)");
        if (TCDM_MAPPING > 1 || (TCDM_MAPPING == 1 && (DSIDE != 3 || PARTITIONS < 2 ||
            ((TCDM_BANKS == 0) ? 2 * LANES * PARTITIONS : TCDM_BANKS) % PARTITIONS != 0)))
            $fatal(1, "Gpu_partitionedCore: TCDM_MAPPING is 0 or 1; 1 (private per-partition regions) needs DSIDE 3, two or more partitions (a single partition's one region is the shared mapping) and TCDM_BANKS divisible by PARTITIONS");
        if (TCDM_BROADCAST > 1 || (TCDM_BROADCAST == 1 && TCDM_MAPPING != 1))
            $fatal(1, "Gpu_partitionedCore: TCDM_BROADCAST is 0 or 1; 1 (DMA broadcast) needs TCDM_MAPPING = 1");
    end

    // Simulation only (directed checks, tools/checks/gpu/run_gpu_ssr_checks.py): +GPU_RSP_STALL=<percent>
    // withholds the common LSU's response at random cycles. Without the plusarg it is constant 0.
`ifndef SYNTHESIS
    int unsigned sim_rsp_stall_pct = 0;
    logic sim_rsp_stall;
    initial begin
        sim_rsp_stall = 1'b0;
        void'($value$plusargs("GPU_RSP_STALL=%d", sim_rsp_stall_pct));
    end
    always @(negedge i_clk) if (sim_rsp_stall_pct != 0) sim_rsp_stall <= ($urandom % 100) < sim_rsp_stall_pct;
`else
    localparam bit sim_rsp_stall = 1'b0;
`endif

    // Select a round-robin anchor, then pack every currently available request
    // with compatible service attributes. Destinations and warp IDs need not
    // match: their metadata remains separate all the way to writeback.
    always_comb begin
        leader_valid = 1'b0;
        mem_leader = '0;
        for (int offset = 0; offset < PARTITIONS; offset++) begin
            int index;
            index = (int'(mem_rr_q)+offset) % PARTITIONS;
            if (!leader_valid && req_valid[index]) begin
                leader_valid = 1'b1;
                mem_leader = PART_W'(index);
            end
        end
        selected_parts = '0;
        req_ready = '0;
        common_req_mask = '0;
        common_req_addr = '0;
        common_req_store_data = '0;
        common_req_meta = '0;
        for (int part = 0; part < PARTITIONS; part++) begin
            if (leader_valid && req_valid[part] &&
                req_load[part] == req_load[mem_leader] &&
                req_store[part] == req_store[mem_leader] &&
                req_size[part] == req_size[mem_leader] &&
                req_unsigned[part] == req_unsigned[mem_leader]) begin
                selected_parts[part] = 1'b1;
                req_ready[part] = common_req_ready;
                common_req_mask[part*LANES +: LANES] = req_mask[part];
                common_req_addr[part*LANES*32 +: LANES*32] = req_addr[part];
                common_req_store_data[part*LANES*32 +: LANES*32] = req_store_data[part];
                common_req_meta[part*(LOCAL_META_W+1) +: LOCAL_META_W+1] =
                    req_metadata[part];
            end
        end
        common_rsp_ready = !sim_rsp_stall;
        for (int part = 0; part < PARTITIONS; part++)
            if (common_rsp_meta[part*(LOCAL_META_W+1)+LOCAL_META_W])
                common_rsp_ready &= rsp_ready[part];
    end

    generate if (DSIDE == 0) begin : g_legacy_dside
    logic [7:0] lsu_measure_set;
    Common_globalLsu #(.TOHOST_ADDR(TOHOST_ADDR), 
        .LANES(PHYSICAL_LANES), .LINE_BYTES(MEM_LINE_BYTES), .META_W(META_W),
        .REQ_QUEUE_DEPTH(MEM_QUEUE_DEPTH), .PIPELINED(LSU_PIPELINED), .MEASURE_ENABLE(MEASURE_ENABLE && !IDEAL_MEM),
        .DCACHE_ENABLE(DCACHE_ENABLE), .DCACHE_CAPACITY_BYTES(DCACHE_CAPACITY_BYTES),
        .DCACHE_LINE_BYTES(DCACHE_LINE_BYTES), .DCACHE_WAYS(DCACHE_WAYS), .DCACHE_BANKS(DCACHE_BANKS),
        .DCACHE_BANK_MAP(DCACHE_BANK_MAP), .DCACHE_PORTS(DCACHE_PORTS), .DCACHE_MSHRS(DCACHE_MSHRS),
        .DCACHE_SECONDARY(DCACHE_SECONDARY), .DCACHE_WRITE_POLICY(DCACHE_WRITE_POLICY),
        .DCACHE_WB_DEPTH(DCACHE_WB_DEPTH), .DCACHE_HIT_LATENCY(DCACHE_HIT_LATENCY),
        .DCACHE_REQ_NET(DCACHE_REQ_NET), .DCACHE_RSP_NET(DCACHE_RSP_NET),
        .DCACHE_REFILL_LATENCY(DCACHE_REFILL_LATENCY), .DCACHE_REFILL_BYTES(DCACHE_REFILL_BYTES),
        .DCACHE_MAX_OUTSTANDING(DCACHE_MAX_OUTSTANDING), .DCACHE_LSU_SLOTS(DCACHE_LSU_SLOTS),
        .DATA_ADDR(DATA_ADDR), .DATA_MEM_DEPTH(DATA_MEM_DEPTH),
        .GLOBAL_MEM_LATENCY(GLOBAL_MEM_LATENCY), .EXTERNAL_MEM(EXTERNAL_MEM), .EXT_BW_BYTES(EXT_BW_BYTES),
        .IREF_BYTES(IREF_BYTES), .RESET_STORAGE(RESET_STORAGE), .DATA_FILEPATH(DATA_FILEPATH)
    ) u_common_global_lsu (
        .i_clk(i_clk), .i_rst(i_rst), .i_dmem_we(i_dmem_we),
        .i_dmem_waddr(i_dmem_waddr), .i_dmem_wdata(i_dmem_wdata),
        .i_req_valid(leader_valid && !IDEAL_MEM), .o_req_ready(common_req_ready),
        .i_req_mask(common_req_mask), .i_req_load(req_load[mem_leader]),
        .i_req_store(req_store[mem_leader]), .i_req_size(req_size[mem_leader]),
        .i_req_unsigned(req_unsigned[mem_leader]), .i_req_meta(common_req_meta),
        .i_req_addr(common_req_addr), .i_req_store_data(common_req_store_data),
        .o_rsp_valid(common_rsp_valid), .i_rsp_ready(common_rsp_ready),
        .o_rsp_mask(common_rsp_mask), .o_rsp_fault_mask(common_fault_mask),
        .o_rsp_load(common_rsp_load), .o_rsp_meta(common_rsp_meta),
        .o_rsp_data(common_rsp_data), .o_ext_dmem_raddr(o_ext_dmem_raddr),
        .i_ext_dmem_rdata(i_ext_dmem_rdata), .o_ext_dmem_we(o_ext_dmem_we),
        .o_ext_dmem_waddr(o_ext_dmem_waddr), .o_ext_dmem_wdata(o_ext_dmem_wdata),
        .o_ext_dmem_wstrb(o_ext_dmem_wstrb), .o_tohost_data(common_tohost_data),
        .o_tohost_valid(common_tohost_valid), .o_transaction_valid(o_dbg_mem_transaction_valid),
        .o_transaction_write(o_dbg_mem_transaction_write),
        .o_transaction_mask(o_dbg_mem_transaction_mask), .o_fixed_wait(o_dbg_global_mem_wait),
        .o_idle(common_idle), .o_queue_count(common_queue_count),
        .o_transaction_meta(), .o_measure(o_measure), .o_measure_set(lsu_measure_set), .o_dma_busy(),
        .i_iref_req(mm_iref_req), .o_iref_ok(mm_iref_ok)
    );
    assign o_measure_layout = {24'b0, lsu_measure_set};

    end else begin : g_unused_legacy
        assign common_req_ready=1'b0;
        assign common_rsp_valid=1'b0;
        assign common_rsp_mask='0; assign common_fault_mask='0; assign common_rsp_load=1'b0;
        assign common_rsp_meta='0; assign common_rsp_data='0;
        assign common_idle=1'b1; assign common_queue_count='0;
        assign common_tohost_data='0; assign common_tohost_valid=1'b0;
    end endgenerate

    // Memory ports seen by the partitions. Ordinary build: the shared LSU's response, as before.
    // IDEAL_MEM (simulation only, 11-07): one ideal LSU per partition (one request group per
    // partition and cycle, any addresses); the shared LSU above receives no requests. Partitions
    // run different warps, which order memory only through barriers, and every barrier waits for
    // all ideal LSUs to drain (prt_mem_idle).
    logic [PARTITIONS-1:0] prt_req_ready, prt_rsp_valid, prt_rsp_load, prt_rsp_fp;
    logic [LANES-1:0] prt_rsp_mask [PARTITIONS], prt_rsp_fault [PARTITIONS];
    logic [4:0] prt_rsp_rd [PARTITIONS];
    logic [SLICE_W-1:0] prt_rsp_warp [PARTITIONS];
    logic [LANES*32-1:0] prt_rsp_data [PARTITIONS];
    logic prt_mem_idle;
    logic [31:0] prt_mem_queue_count;
    // Completion slots of every partition's source (DSIDE 2 and 3); DSIDE 3: those in use (Common_dsideWideL1
    // src_count).
    localparam int unsigned SRC_SLOTS = (DCACHE_LSU_SLOTS + PARTITIONS - 1) / PARTITIONS;
    localparam int unsigned SRC_CW = $clog2(SRC_SLOTS + 1);
    logic [PARTITIONS-1:0][SRC_CW-1:0] src_slots;
    // Measurement events of the partitions: FMA-family lanes accepted, instructions admitted.
    logic [PARTITIONS-1:0][LANES-1:0] part_fma_lanes;
    logic [PARTITIONS-1:0][1:0] part_admitted;
    if (DSIDE == 2) begin : g_dside_ports
        logic [PARTITIONS-1:0][LOCAL_META_W:0] meta_in, meta_out;
        logic [PARTITIONS-1:0][LANES-1:0] masks, faults, event_mask;
        logic [PARTITIONS-1:0][LANES*32-1:0] addresses, values, results;
        logic [PARTITIONS-1:0][1:0] sizes;
        logic [PARTITIONS-1:0] loads, stores, unsigneds;
        logic [DCACHE_PORTS-1:0] access, writes;
        /* verilator lint_off UNUSEDSIGNAL */
        logic [DCACHE_PORTS-1:0] refused;                   // counted in Common_dsideWideL1 (dside_wide)
        /* verilator lint_on UNUSEDSIGNAL */
        logic [7:0] wide_set;
        for (genvar part=0;part<PARTITIONS;part++) begin : g_source
            assign meta_in[part]=req_metadata[part];
            assign addresses[part]=req_addr[part]; assign values[part]=req_store_data[part];
            assign sizes[part]=req_size[part]; assign loads[part]=req_load[part];
            assign stores[part]=req_store[part]; assign unsigneds[part]=req_unsigned[part];
            assign masks[part]=req_mask[part];
            assign prt_rsp_mask[part]=response_masks[part];
            assign prt_rsp_fault[part]=faults[part]; assign prt_rsp_data[part]=results[part];
            assign prt_rsp_fp[part]=meta_out[part][0]; assign prt_rsp_rd[part]=meta_out[part][1+:5];
            assign prt_rsp_warp[part]=meta_out[part][6+:SLICE_W];
            assign rsp_side[part]=meta_out[part][6+SLICE_W];
        end
        logic [PARTITIONS-1:0][LANES-1:0] response_masks;
        Common_dsideWideL1 #(.TOHOST_ADDR(TOHOST_ADDR), .SRC(PARTITIONS),.LANES(LANES),.K(DCACHE_PORTS),.W(MEM_LINE_BYTES),
            .META_W(LOCAL_META_W+1),.AW(DATA_ADDR),.SLOTS(SRC_SLOTS),
            .CAPACITY_BYTES(DCACHE_CAPACITY_BYTES),.LINE_BYTES(DCACHE_LINE_BYTES),.WAYS(DCACHE_WAYS),
            .BANKS(DCACHE_BANKS),.BANK_MAP(DCACHE_BANK_MAP),.MSHRS(DCACHE_MSHRS),.SECONDARY(DCACHE_SECONDARY),
            .WB_DEPTH(DCACHE_WB_DEPTH),.HIT_LATENCY(DCACHE_HIT_LATENCY),
            .REFILL_LATENCY(DCACHE_REFILL_LATENCY),.MAX_OUTSTANDING(DCACHE_MAX_OUTSTANDING),
            .EXT_BW_BYTES(EXT_BW_BYTES),.IREF_BYTES(IREF_BYTES),.MEASURE_ENABLE(MEASURE_ENABLE)) u_wide (
            .clk(i_clk),.rst_n(i_rst),.req_valid(req_valid),.req_ready(prt_req_ready),
            .req_load(loads),.req_store(stores),.req_unsigned(unsigneds),.req_size(sizes),.req_mask(masks),
            .req_addr(addresses),.req_data(values),.req_meta(meta_in),.rsp_valid(prt_rsp_valid),
            .rsp_ready(rsp_ready),.rsp_load(prt_rsp_load),.rsp_mask(response_masks),.rsp_fault(faults),
            .rsp_data(results),.rsp_meta(meta_out),.ext_raddr(o_ext_dmem_raddr),.ext_rdata(i_ext_dmem_rdata),
            .ext_we(o_ext_dmem_we),.ext_waddr(o_ext_dmem_waddr),.ext_wdata(o_ext_dmem_wdata),
            .ext_wstrb(o_ext_dmem_wstrb),.tohost_valid(o_tohost_valid),.tohost_data(o_tohost_data),
            .iref_req(mm_iref_req),.iref_ok(mm_iref_ok),.idle(prt_mem_idle),.queue_count(prt_mem_queue_count),.ev_access(access),.ev_refused(refused),
            .ev_store(writes),.ev_mask(event_mask),.measure(o_measure),.measure_set(wide_set),
            .measure_fabric(),.measure_fabric_set());
        assign o_measure_layout={24'b0,wide_set};
        assign o_dbg_mem_transaction_valid=|access;
        assign o_dbg_mem_transaction_write=|writes;
        assign o_dbg_mem_transaction_mask=event_mask;
        assign o_dbg_global_mem_wait=1'b0;
        initial if (!DCACHE_ENABLE || !LSU_PIPELINED || !EXTERNAL_MEM || IDEAL_MEM ||
                    DCACHE_REFILL_BYTES != MEM_LINE_BYTES || DCACHE_WRITE_POLICY != 0 ||
                    DCACHE_REQ_NET != 0 || DCACHE_RSP_NET != 0)
            $fatal(1,"GPU DSIDE=2 requires cached external memory, matching refill width and crossbars");
    end else if (DSIDE == 3) begin : g_tcdm_ports
        // The scratchpad organization: partition p is source p of the wide front end, its lane l word
        // requester 4p + l on the fabric (the partition's DMA register port group, REG_STRIDE = LANES).
        localparam int unsigned TC_BANKS = (TCDM_BANKS == 0) ? 2 * PHYSICAL_LANES : TCDM_BANKS;
        localparam int unsigned EVW = $clog2(PHYSICAL_LANES + 1);
        logic [PARTITIONS-1:0][LOCAL_META_W:0] meta_in, meta_out;
        logic [PARTITIONS-1:0][LANES-1:0] masks, faults, response_masks, event_mask;
        logic [PARTITIONS-1:0][LANES*32-1:0] addresses, values, results;
        logic [PARTITIONS-1:0][1:0] sizes;
        logic [PARTITIONS-1:0] loads, stores, unsigneds;
        logic [PHYSICAL_LANES-1:0] access, writes;
        /* verilator lint_off UNUSEDSIGNAL */
        // The fabric's events: counted in the fabric itself (its counter set tcdm).
        logic [PHYSICAL_LANES-1:0] refused;
        logic [EVW-1:0] ev_grant, ev_conflict, ev_l2, ev_lane_refused, ev_loads, ev_stores;
        logic [1:0] ev_beats;
        /* verilator lint_on UNUSEDSIGNAL */
        logic dma_busy, core_idle, fabric_idle, dma_error;
        logic [7:0] fabric_set, overlap_set, wide_set;
        for (genvar part=0;part<PARTITIONS;part++) begin : g_source
            assign meta_in[part]=req_metadata[part];
            assign addresses[part]=req_addr[part]; assign values[part]=req_store_data[part];
            assign sizes[part]=req_size[part]; assign loads[part]=req_load[part];
            assign stores[part]=req_store[part]; assign unsigneds[part]=req_unsigned[part];
            assign masks[part]=req_mask[part];
            assign prt_rsp_mask[part]=response_masks[part];
            assign prt_rsp_fault[part]=faults[part]; assign prt_rsp_data[part]=results[part];
            assign prt_rsp_fp[part]=meta_out[part][0]; assign prt_rsp_rd[part]=meta_out[part][1+:5];
            assign prt_rsp_warp[part]=meta_out[part][6+:SLICE_W];
            assign rsp_side[part]=meta_out[part][6+SLICE_W];
        end
        Common_dsideWideL1 #(.TOHOST_ADDR(TOHOST_ADDR), .SRC(PARTITIONS),.LANES(LANES),.K(PHYSICAL_LANES),.W(4),.META_W(LOCAL_META_W+1),
            .AW(DATA_ADDR),.SLOTS(SRC_SLOTS),.REFILL_LATENCY(DCACHE_REFILL_LATENCY),
            .MAX_OUTSTANDING(DCACHE_MAX_OUTSTANDING),.BACKEND(1),.TCDM_BASE(TCDM_BASE),.TCDM_BYTES(TCDM_BYTES),
            .TCDM_BANKS(TC_BANKS),.PER_SOURCE(TCDM_MAPPING == 1),.DMA_BROADCAST(TCDM_BROADCAST == 1),
            .DMA_BASE(DMA_BASE),.DMA_QUEUE(DMA_QUEUE),.DMA_BURST(DMA_BURST),
            .DMA_FIFO(DMA_FIFO),.DMA_CONC(DMA_CONC),.EXT_BW_BYTES(EXT_BW_BYTES),.IREF_BYTES(IREF_BYTES),
            .MEASURE_ENABLE(MEASURE_ENABLE)) u_wide (
            .clk(i_clk),.rst_n(i_rst),.req_valid(req_valid),.req_ready(prt_req_ready),
            .req_load(loads),.req_store(stores),.req_unsigned(unsigneds),.req_size(sizes),.req_mask(masks),
            .req_addr(addresses),.req_data(values),.req_meta(meta_in),.rsp_valid(prt_rsp_valid),
            .rsp_ready(rsp_ready),.rsp_load(prt_rsp_load),.rsp_mask(response_masks),.rsp_fault(faults),
            .rsp_data(results),.rsp_meta(meta_out),.ext_raddr(o_ext_dmem_raddr),.ext_rdata(i_ext_dmem_rdata),
            .ext_we(o_ext_dmem_we),.ext_waddr(o_ext_dmem_waddr),.ext_wdata(o_ext_dmem_wdata),
            .ext_wstrb(o_ext_dmem_wstrb),.tohost_valid(o_tohost_valid),.tohost_data(o_tohost_data),
            .iref_req(mm_iref_req),.iref_ok(mm_iref_ok),.idle(fabric_idle),.queue_count(prt_mem_queue_count),.ev_access(access),.ev_refused(refused),
            .ev_store(writes),.ev_mask(event_mask),.core_idle(core_idle),.src_count(src_slots),
            .dma_busy(dma_busy),.dma_error(dma_error),.ev_tcdm_grant(ev_grant),.ev_tcdm_refused(ev_conflict),
            .ev_l2_core(ev_l2),.ev_dma_beats(ev_beats),.ev_dma_refused(ev_lane_refused),
            .ev_loads(ev_loads),.ev_stores(ev_stores),.measure(o_measure[416+:256]),.measure_set(wide_set),
            .measure_fabric(o_measure[255:0]),.measure_fabric_set(fabric_set));
        // The cluster as a whole (debug queue count): the core side drained, without the DMA.
        assign prt_mem_idle=core_idle;
        assign o_dbg_mem_transaction_valid=|access;
        assign o_dbg_mem_transaction_write=|writes;
        assign o_dbg_mem_transaction_mask=event_mask;
        assign o_dbg_global_mem_wait=1'b0;
        // The overlap counters (dma_overlap) of the partitions' events: FP32 FMA-family lane operations and
        // admitted instructions of the cycle.
        logic [EVW-1:0] fma_ops;
        logic [3:0] admitted;
        always_comb begin
            fma_ops='0;
            admitted='0;
            for (int part=0;part<PARTITIONS;part++) begin
                fma_ops+=EVW'($countones(part_fma_lanes[part]));
                admitted+=4'(part_admitted[part]);
            end
        end
        Common_dmaOverlapCounters #(.MEASURE_ENABLE(MEASURE_ENABLE),.FMA_W(EVW),.INSN_W(4)) u_overlap (
            .clk(i_clk),.rst_n(i_rst),.dma_busy(dma_busy),.fma_ops(fma_ops),.instructions(admitted),
            .measure(o_measure[256+:160]),.measure_set(overlap_set));
        assign o_measure_layout={8'b0,wide_set,overlap_set,fabric_set};
        initial if (DCACHE_ENABLE || !LSU_PIPELINED || !EXTERNAL_MEM || IDEAL_MEM ||
                    MEM_LINE_BYTES != 4 * PHYSICAL_LANES || DCACHE_REFILL_BYTES != MEM_LINE_BYTES ||
                    TCDM_BYTES < 4 * TC_BANKS || DCACHE_LSU_SLOTS < 1 ||
                    64'(TCDM_BASE) < (64'd1 << DATA_ADDR) || 64'(DMA_BASE) < (64'd1 << DATA_ADDR))
            $fatal(1,"GPU DSIDE=3 requires the pipelined LSU setting on external memory without a data cache or IDEAL_MEM, a 4P-byte external beat (MEM_LINE_BYTES = DCACHE_REFILL_BYTES), a word per TCDM bank and the apertures above the 2^DATA_ADDR-byte external memory");
    end else if (!IDEAL_MEM) begin : g_shared_ports
        for (genvar part = 0; part < PARTITIONS; part++) begin : g_part
            assign prt_req_ready[part] = req_ready[part];
            assign prt_rsp_valid[part] = common_rsp_valid && common_rsp_ready &&
                common_rsp_meta[part*(LOCAL_META_W+1)+LOCAL_META_W];
            assign prt_rsp_mask[part] = common_rsp_mask[part*LANES +: LANES];
            assign prt_rsp_fault[part] = common_fault_mask[part*LANES +: LANES];
            assign prt_rsp_load[part] = common_rsp_load;
            assign prt_rsp_fp[part] = common_rsp_meta[part*(LOCAL_META_W+1)];
            assign prt_rsp_rd[part] = common_rsp_meta[part*(LOCAL_META_W+1)+1 +: 5];
            assign prt_rsp_warp[part] = common_rsp_meta[part*(LOCAL_META_W+1)+6 +: SLICE_W];
            assign rsp_side[part]=common_rsp_meta[part*(LOCAL_META_W+1)+6+SLICE_W];
            assign prt_rsp_data[part] = common_rsp_data[part*LANES*32 +: LANES*32];
        end
        assign prt_mem_idle = common_idle;
        assign prt_mem_queue_count = common_queue_count;
        assign o_tohost_data = common_tohost_data;
        assign o_tohost_valid = common_tohost_valid;
    end else begin : g_ideal_ports
        // DSIDE 0: the shared LSU above is the main memory; otherwise there is none to share.
        if (DSIDE != 0) begin : g_no_main_memory
            assign mm_iref_ok = 1'b1;
        end
        logic [PARTITIONS-1:0] i_idle, i_rsp_valid, i_tohost_valid;
        logic [31:0] i_tohost_data [PARTITIONS];
        logic [31:0] i_queue_count [PARTITIONS];
        logic [LOCAL_META_W:0] i_rsp_meta [PARTITIONS];
        /* verilator lint_off UNUSEDSIGNAL */
        logic [7:0] i_measure_set_unused [PARTITIONS];     // no counters (MEASURE_ENABLE off)
        /* verilator lint_on UNUSEDSIGNAL */
        for (genvar part = 0; part < PARTITIONS; part++) begin : g_part
            Common_globalLsu #(.TOHOST_ADDR(TOHOST_ADDR), 
                .LANES(LANES), .LINE_BYTES(MEM_LINE_BYTES), .META_W(LOCAL_META_W+1),
                .REQ_QUEUE_DEPTH(MEM_QUEUE_DEPTH), .PIPELINED(1'b1), .IDEAL_MEM(1'b1),
                .DATA_ADDR(DATA_ADDR), .DATA_MEM_DEPTH(DATA_MEM_DEPTH),
                .GLOBAL_MEM_LATENCY(GLOBAL_MEM_LATENCY), .EXTERNAL_MEM(1'b1)
            ) u_ideal_lsu (
                .i_clk(i_clk), .i_rst(i_rst), .i_dmem_we(1'b0), .i_dmem_waddr('0), .i_dmem_wdata('0),
                .i_req_valid(req_valid[part]), .o_req_ready(prt_req_ready[part]),
                .i_req_mask(req_mask[part]), .i_req_load(req_load[part]), .i_req_store(req_store[part]),
                .i_req_size(req_size[part]), .i_req_unsigned(req_unsigned[part]),
                .i_req_meta(req_metadata[part]),
                .i_req_addr(req_addr[part]), .i_req_store_data(req_store_data[part]),
                .o_rsp_valid(i_rsp_valid[part]), .i_rsp_ready(rsp_ready[part]),
                .o_rsp_mask(prt_rsp_mask[part]), .o_rsp_fault_mask(prt_rsp_fault[part]),
                .o_rsp_load(prt_rsp_load[part]), .o_rsp_meta(i_rsp_meta[part]),
                .o_rsp_data(prt_rsp_data[part]), .o_ext_dmem_raddr(), .i_ext_dmem_rdata('0),
                .o_ext_dmem_we(), .o_ext_dmem_waddr(), .o_ext_dmem_wdata(), .o_ext_dmem_wstrb(),
                .o_tohost_data(i_tohost_data[part]), .o_tohost_valid(i_tohost_valid[part]),
                .o_transaction_valid(), .o_transaction_write(), .o_transaction_mask(), .o_fixed_wait(),
                .o_idle(i_idle[part]), .o_queue_count(i_queue_count[part]), .o_transaction_meta(),
                .o_measure(), .o_measure_set(i_measure_set_unused[part]), .i_iref_req(1'b0), .o_iref_ok()
            );
            assign prt_rsp_valid[part] = i_rsp_valid[part] && rsp_ready[part];
            assign prt_rsp_fp[part] = i_rsp_meta[part][0];
            assign prt_rsp_rd[part] = i_rsp_meta[part][1 +: 5];
            assign prt_rsp_warp[part] = i_rsp_meta[part][6 +: SLICE_W];
            assign rsp_side[part]=i_rsp_meta[part][6+SLICE_W];
        end
        always_comb begin
            prt_mem_queue_count = '0;
            o_tohost_valid = 1'b0;
            o_tohost_data = '0;
            for (int part = 0; part < PARTITIONS; part++) begin
                prt_mem_queue_count += i_queue_count[part];
                if (i_tohost_valid[part]) begin
                    o_tohost_valid = 1'b1;
                    o_tohost_data = i_tohost_data[part];
                end
            end
        end
        assign prt_mem_idle = &i_idle;
    end
    assign o_dbg_mem_queue_count = prt_mem_queue_count;
    // The memory state each partition waits for (memory_drained: barriers, collectives, FENCE, halt, the
    // host store): the shared LSU's or the wide layer's, one for all partitions; with the scratchpad
    // (DSIDE 3) the partition's own source: no current request and no completion slot in use (an
    // external load holds its request's slot until it returns), independent of the DMA, so a barrier
    // does not wait for prefetches in flight.
    logic [PARTITIONS-1:0] part_mem_idle;
    logic [PARTITIONS-1:0][31:0] part_mem_queue_count;
    for (genvar part = 0; part < PARTITIONS; part++) begin : g_part_mem
        assign part_mem_idle[part] = (DSIDE == 3) ? (src_slots[part] == '0) : prt_mem_idle;
        assign part_mem_queue_count[part] = (DSIDE == 3) ? 32'(src_slots[part]) : prt_mem_queue_count;
    end
    if (DSIDE != 3) begin : g_no_sources
        assign src_slots = '0;
    end

    // Collectives include ALL live threads across partitions. Only arrival and
    // completion traffic is serialized here; ordinary execution is independent.
    always_comb begin
        coll_leader_valid = 1'b0;
        coll_leader = '0;
        for (int offset = 0; offset < PARTITIONS; offset++) begin
            int index;
            index = (int'(coll_rr_q)+offset) % PARTITIONS;
            if (!coll_leader_valid && coll_valid[index]) begin
                coll_leader_valid = 1'b1;
                coll_leader = PART_W'(index);
            end
        end
    end
    assign coll_ready = (coll_leader_valid && global_coll_ready)
        ? (PARTITIONS'(1) << coll_leader) : '0;
    assign global_coll_warp = GLOBAL_WARP_W'(int'(coll_leader)*SLICE_COUNT + int'(coll_warp[coll_leader]));
    assign global_coll_rsp_ready = coll_rsp_ready[int'(global_coll_rsp_warp)/SLICE_COUNT];

    Gpu_collectiveUnit #(
        .LANES(LANES), .TREE_LANES(PHYSICAL_LANES),
        .SLICES(TOTAL_SLICES), .REG_ADDR(REG_ADDR)
    ) u_collective (
        .i_clk(i_clk), .i_rst_n(i_rst), .i_live_lanes(~o_dbg_halted),
        .i_req_valid(coll_leader_valid), .o_req_ready(global_coll_ready),
        .i_req_reduce(coll_reduce[coll_leader]), .i_req_warp(global_coll_warp),
        .i_req_max(coll_max[coll_leader]),
        .i_req_rd(coll_rd[coll_leader]), .i_req_mask(coll_mask[coll_leader]),
        .i_req_values(coll_values[coll_leader]), .o_blocked_lanes(global_coll_blocked),
        .o_rsp_valid(global_coll_valid), .i_rsp_ready(global_coll_rsp_ready),
        .o_rsp_reduce(global_coll_rsp_reduce), .o_rsp_warp(global_coll_rsp_warp),
        .o_rsp_rd(global_coll_rsp_rd), .o_rsp_mask(global_coll_rsp_mask),
        .o_rsp_result(global_coll_rsp_result), .o_rsp_fflags(global_coll_rsp_flags),
        .o_busy(global_coll_busy), .o_barrier_wait(o_dbg_barrier_wait), .o_processing(global_coll_processing)
    );

    if (ENABLE_FP64 && FP64_DIVSQRT_SHARED) begin : g_fp64_divsqrt_pool
        Gpu_fp64DivSqrtPool #(.PORTS(PHYSICAL_LANES), .UNITS(FP64_DIVSQRT_UNITS)) u_fp64_divsqrt_pool (
            .i_clk(i_clk), .i_rst_n(i_rst), .i_valid(div_valid), .o_ready(div_ready),
            .i_op(div_op), .i_a(div_a), .i_b(div_b), .i_rm(div_rm),
            .o_valid(div_rsp_valid), .i_ready(div_rsp_ready), .o_result(div_rsp_result),
            .o_fflags(div_rsp_flags), .o_illegal(div_rsp_illegal));
    end else begin : g_no_fp64_divsqrt_pool
        assign div_ready = '0;
        assign div_rsp_valid = '0;
        assign div_rsp_result = '0;
        assign div_rsp_flags = '0;
        assign div_rsp_illegal = '0;
`ifndef SYNTHESIS
        initial if (FP64_DIVSQRT_SHARED) $fatal(1, "FP64_DIVSQRT_SHARED needs ENABLE_FP64");
`endif
    end

`ifndef SYNTHESIS
    // Kernel-window events (simulation only; no effect on the design): the partitions' GpuCore kev
    // increments summed from the first store of 1 to the measurement_start markers to the store that
    // completes the measurement_end markers (+MARK_START, +MARK_END, +MARK_THREADS, as the harness and the
    // instruction-cache statistics). Printed at the end as [gpu-kernel] (JSON) when the window closed.
    if (1) begin : g_kernel_events
        localparam int unsigned NK = 28;
        longint unsigned kev_total [NK], kev_start [NK], kev_end [NK];
        longint unsigned k_cycle, k_start_cycle, k_end_cycle, k_mark_start, k_mark_end;
        int unsigned k_threads;
        logic k_markers, k_started, k_ended;
        logic [127:0] k_starts, k_ends;
        logic [PARTITIONS-1:0][NK-1:0][7:0] kev_part;
        for (genvar q = 0; q < PARTITIONS; q++) begin : g_part
            assign kev_part[q] = g_partition[q].u_core.kev;
        end
        initial k_markers = $value$plusargs("MARK_START=%h", k_mark_start) && $value$plusargs("MARK_END=%h", k_mark_end) &&
                            $value$plusargs("MARK_THREADS=%d", k_threads) && k_threads >= 1 && k_threads <= 128;
        always_ff @(posedge i_clk) if (!i_rst) begin
            for (int e = 0; e < NK; e++) kev_total[e] <= 0;
            {k_cycle, k_start_cycle, k_end_cycle, k_started, k_ended, k_starts, k_ends} <= '0;
        end else begin
            logic [127:0] starts_next, ends_next;
            longint unsigned inc [NK];
            for (int e = 0; e < NK; e++) begin
                inc[e] = 0;
                for (int q = 0; q < PARTITIONS; q++) inc[e] += longint'(kev_part[q][e]);
            end
            k_cycle <= k_cycle + 1;
            for (int e = 0; e < NK; e++) kev_total[e] <= kev_total[e] + inc[e];
            starts_next = k_starts;
            ends_next = k_ends;
            if (k_markers && o_ext_dmem_we)
                for (int w = 0; w < MEM_LINE_BYTES / 4; w++) begin
                    longint unsigned address;
                    address = longint'(o_ext_dmem_waddr) * MEM_LINE_BYTES + 4 * w;
                    if (o_ext_dmem_wstrb[4*w +: 4] == 4'hf && o_ext_dmem_wdata[32*w +: 32] == 32'd1) begin
                        if (address >= k_mark_start && address < k_mark_start + 4 * longint'(k_threads))
                            starts_next[7'((address - k_mark_start) / 4)] = 1'b1;
                        if (address >= k_mark_end && address < k_mark_end + 4 * longint'(k_threads))
                            ends_next[7'((address - k_mark_end) / 4)] = 1'b1;
                    end
                end
            k_starts <= starts_next;
            k_ends <= ends_next;
            if (k_markers && !k_started && starts_next != '0) begin
                k_started <= 1'b1;
                k_start_cycle <= k_cycle;
                for (int e = 0; e < NK; e++) kev_start[e] <= kev_total[e] + inc[e];
            end
            if (k_markers && !k_ended && ends_next == (k_threads >= 128 ? '1 : ((128'd1 << k_threads) - 1))) begin
                k_ended <= 1'b1;
                k_end_cycle <= k_cycle;
                for (int e = 0; e < NK; e++) kev_end[e] <= kev_total[e] + inc[e];
            end
        end
        final if (k_started && k_ended) begin
            string names [NK];
            string text;
            names = '{"fma_lane_ops", "fp_lane_ops", "instructions", "memory_instructions", "memory_requests",
                      "memory_request_lanes", "ssr_read_elements", "ssr_read_requests", "ssr_read_lanes",
                      "ssr_pop_lanes", "ssr_push_lanes", "ssr_write_elements", "ssr_write_requests",
                      "ssr_write_lanes", "fp_accept_cycles", "fp_refused_cycles", "replay_wait_cycles",
                      "yield_cycles", "empty_cycles", "ssr_wait_cycles", "slot_fp_accept", "slot_other_execute",
                      "slot_ssr_wait", "slot_replay_wait", "slot_yield", "slot_empty", "slot_collect_only",
                      "slot_other_wait"};
            text = $sformatf("\"ssr\":%0d,\"span_cycles\":%0d", SSR, k_end_cycle - k_start_cycle);
            for (int e = 0; e < NK; e++) text = {text, $sformatf(",\"%s\":%0d", names[e], kev_end[e] - kev_start[e])};
            $display("[gpu-kernel] {%s}", text);
        end
    end
`endif

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            mem_rr_q <= '0;
            coll_rr_q <= '0;
        end else begin
            if (leader_valid && common_req_ready)
                mem_rr_q <= PART_W'((int'(mem_leader)+1) % PARTITIONS);
            if (coll_leader_valid && global_coll_ready)
                coll_rr_q <= PART_W'((int'(coll_leader)+1) % PARTITIONS);
        end
    end


    assign o_dbg_issue_cfg = {8'(0), 8'(INSN_ADDR), 8'(WARP_SLICES), 8'(LANES), 8'(SLICE_COUNT), 8'(PARTITIONS)};

`ifndef SYNTHESIS
    // Instruction and FREP statistics (simulation only): the partitions' event totals (GpuCore
    // frep_events, summed) over the whole run and over the harness's kernel window, printed at the end
    // as [gpu-frep] and [gpu-frep-kernel] (JSON). The window is the harness's, as for
    // [icache-gpu-kernel]: from the first store of 1 to the measurement_start markers (+MARK_START, one
    // word per thread, +MARK_THREADS up to 128) to the store that completes the measurement_end markers.
    localparam int unsigned FREP_EVENTS = 13;
    logic [PARTITIONS-1:0][FREP_EVENTS-1:0][63:0] frep_part;
    for (genvar part = 0; part < PARTITIONS; part++) begin : g_frep_stats
        assign frep_part[part] = g_partition[part].u_core.frep_events;
    end
    longint unsigned frep_now [FREP_EVENTS], frep_at_start [FREP_EVENTS], frep_at_end [FREP_EVENTS];
    longint unsigned frep_cycle, frep_start_cycle, frep_end_cycle;
    longint unsigned frep_mark_start, frep_mark_end;
    int unsigned frep_mark_threads;
    logic frep_markers, frep_started, frep_ended;
    logic [127:0] frep_starts, frep_ends;
    always_comb
        for (int e = 0; e < FREP_EVENTS; e++) begin
            frep_now[e] = 0;
            for (int part = 0; part < PARTITIONS; part++) frep_now[e] += frep_part[part][e];
        end
    initial frep_markers = $value$plusargs("MARK_START=%h", frep_mark_start) &&
        $value$plusargs("MARK_END=%h", frep_mark_end) && $value$plusargs("MARK_THREADS=%d", frep_mark_threads) &&
        frep_mark_threads >= 1 && frep_mark_threads <= 128;
    always_ff @(posedge i_clk) if (!i_rst) begin
        {frep_cycle, frep_start_cycle, frep_end_cycle, frep_started, frep_ended, frep_starts, frep_ends} <= '0;
    end else begin
        logic [127:0] starts_next, ends_next;
        frep_cycle <= frep_cycle + 1;
        starts_next = frep_starts;
        ends_next = frep_ends;
        if (frep_markers && o_ext_dmem_we)
            for (int w = 0; w < MEM_LINE_BYTES / 4; w++) begin
                longint unsigned address;
                address = longint'(o_ext_dmem_waddr) * MEM_LINE_BYTES + 4 * w;
                if (o_ext_dmem_wstrb[4*w +: 4] == 4'hf && o_ext_dmem_wdata[32*w +: 32] == 32'd1) begin
                    if (address >= frep_mark_start && address < frep_mark_start + 4 * longint'(frep_mark_threads))
                        starts_next[7'((address - frep_mark_start) / 4)] = 1'b1;
                    if (address >= frep_mark_end && address < frep_mark_end + 4 * longint'(frep_mark_threads))
                        ends_next[7'((address - frep_mark_end) / 4)] = 1'b1;
                end
            end
        frep_starts <= starts_next;
        frep_ends <= ends_next;
        if (frep_markers && !frep_started && starts_next != '0) begin
            frep_started <= 1'b1;
            frep_start_cycle <= frep_cycle;
            for (int e = 0; e < FREP_EVENTS; e++) frep_at_start[e] <= frep_now[e];
        end
        if (frep_markers && !frep_ended &&
            ends_next == (frep_mark_threads >= 128 ? '1 : ((128'd1 << frep_mark_threads) - 1))) begin
            frep_ended <= 1'b1;
            frep_end_cycle <= frep_cycle;
            for (int e = 0; e < FREP_EVENTS; e++) frep_at_end[e] <= frep_now[e];
        end
    end
    function automatic string frep_record(input longint unsigned values [FREP_EVENTS],
                                          input longint unsigned base [FREP_EVENTS]);
        string names [FREP_EVENTS];
        string text;
        names = '{"fma_lane_accepts", "fp_lane_accepts", "fp_beat_accepts", "new_instructions",
                  "fetch_requests", "fetched_words", "frep_refetched_words", "frep_fetch_redirects",
                  "frep_loops", "frep_body_pops", "frep_replay_pops", "frep_faults", "frep_hold_cycles"};
        text = "";
        for (int e = 0; e < FREP_EVENTS; e++)
            text = {text, (e == 0) ? "" : ",", $sformatf("\"%s\":%0d", names[e], values[e] - base[e])};
        return text;
    endfunction
    final begin
        longint unsigned zero [FREP_EVENTS];
        for (int e = 0; e < FREP_EVENTS; e++) zero[e] = 0;
        $display("[gpu-frep] {\"frep\":%0d,\"window\":\"whole_program\",%s}", FREP, frep_record(frep_now, zero));
        if (frep_started && frep_ended)
            $display("[gpu-frep-kernel] {\"frep\":%0d,\"span_cycles\":%0d,%s}", FREP,
                     frep_end_cycle - frep_start_cycle, frep_record(frep_at_end, frep_at_start));
    end
`endif

    for (genvar part = 0; part < PARTITIONS; part++) begin : g_partition
`ifndef SYNTHESIS
        // GEMM loss trace (11-09, simulation only; no effect on the design). +LOSS_TRACE prints one
        // line per partition and cycle, optionally only for harness cycles +LOSS_TRACE_FROM=a ..
        // +LOSS_TRACE_TO=b (decimal): cycle, partition, class of the executing instruction and of the
        // raw head (GpuCore trc_ex/trc_raw), their warps and PCs (hex), the GpuCore state bits trc_bits
        // (hex; bit 0 fetch_rsp_valid, 1 rf_replay, 2 execute_fire, 3 yield_fire, 4 raw head valid,
        // 5 rf_collect_candidate, 6 rf_overlap_candidate, 7 rf_collect_fire, 8 RF cmd_ready, 9 RF
        // done_valid, 10 dependency_hazard, 11 load_policy_block, 12 raw_hazard, 13 raw_load_block,
        // 14 instruction_ready, 15 dual_candidate, 16 dual_fire, 17 memq_enq_valid, 18 memq_enq_ready,
        // 19 raw_int_first, 20 raw_mem_hold_q, 21 d_busy, 22 beat_hold, 23 mem_hold, 24 fp_req_valid,
        // 25 fp_req_ready, 26 FP backend warp_available, 27 FP backend capacity_available, 28 FP result
        // blocked, 29 rf_wb_ready, 30 FP result-channel write, 31 FP load response, 32 lw_ready,
        // 33 writeback_conflict, 34 cmd_rest, 35 LSU response valid, 36 LSU response fire, 37
        // csr_fp_wait, 38 rf_tohost_reserved, 39 CORE_EXECUTE, 40 raw warp at its loads in flight, 41
        // presented warp at its loads in flight, 42 FP iterative/shared FMA busy, 43 RF cmd_valid, 44
        // drain request, 45-49 trc_dep, 50-54 trc_raw_dep, 55 replay_last, 56-58 beats a wide
        // command takes beside the presented one), the lanes of the executing group, collected entries
        // (collected_q), then the collector (GpuCommonFpRf trc_*: slots in use, complete slots, items
        // to read, bank-stalled item requests), instruction-buffer streams (ready, collected head,
        // waiting for fetch, inactive) and FP backend instructions outstanding.
        // The cycle is GpuCore's harness-cycle count of +ISSUE_TRACE (issue_trace_cycle).
        bit loss_trace_on = $test$plusargs("LOSS_TRACE");
        int unsigned loss_trace_from = 0, loss_trace_to = 32'hffffffff;
        initial begin
            void'($value$plusargs("LOSS_TRACE_FROM=%d", loss_trace_from));
            void'($value$plusargs("LOSS_TRACE_TO=%d", loss_trace_to));
        end
        always_ff @(posedge i_clk) if (i_rst) begin
            if (loss_trace_on && u_core.issue_trace_cycle >= loss_trace_from &&
                u_core.issue_trace_cycle <= loss_trace_to)
                $display("[loss] %0d %0d %c%c %0d %0d %h %h %h %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                    u_core.issue_trace_cycle, part, u_core.trc_ex, u_core.trc_raw, u_core.fetch_rsp_warp, u_core.raw_warp,
                    u_core.fetch_rsp_pc, u_core.raw_fetch_rsp_pc, u_core.trc_bits, $countones(u_core.group_mask_q),
                    u_core.collected_q, u_rf.trc_slots[part], u_rf.trc_complete[part], u_rf.trc_items[part],
                    u_rf.trc_bank_wait[part], u_core.trc_ib_ready, u_core.trc_ib_collected, u_core.trc_ib_empty,
                    u_core.trc_ib_inactive, u_core.trc_fp_outstanding);
        end
`endif
        Gpu_partitionCore #(.TOHOST_ADDR(TOHOST_ADDR), 
            .ENABLE_FP64(ENABLE_FP64),.FP64_FMA_UNITS(FP64_FMA_UNITS),
            .FP64_DIVSQRT_UNITS(FP64_DIVSQRT_SHARED ? 0 : FP64_DIVSQRT_UNITS),
            .FP64_DIVSQRT_SHARED(FP64_DIVSQRT_SHARED),.FLEN(FLEN),
            // Same local warp across partitions owns adjacent groups: packing
            // remains useful at W>1 instead of spacing groups by W*4 words.
            .HARTID_BASE(part*LANES), .HARTID_WARP_STRIDE(PHYSICAL_LANES),
            .LANES(LANES), .SLICE_COUNT(SLICE_COUNT),
            .FP_MAX_INFLIGHT(FP_MAX_INFLIGHT),
            .LOAD_POLICY(LOAD_POLICY), .INSN_ADDR(INSN_ADDR), .DATA_ADDR(DATA_ADDR),
            .REG_ADDR(REG_ADDR), .XLEN(XLEN), .INSN_MEM_DEPTH(INSN_MEM_DEPTH),
            .DATA_MEM_DEPTH(DATA_MEM_DEPTH),
            .FETCH_IBUF_DEPTH(FETCH_IBUF_DEPTH), .FETCH_IBUF_WIDTH(FETCH_IBUF_WIDTH),
            .FETCH_HANDSHAKE(ICACHE), .FETCH_ALIGN(FETCH_ALIGN), .FP_MOVE_PRIORITY(FP_MOVE_PRIORITY),
            .GROUP_POLICY(GROUP_POLICY), .MINPC_GUARD(MINPC_GUARD),
            .MEASURE_ENABLE(MEASURE_ENABLE), .EXTERNAL_MEM(EXTERNAL_MEM),
            .RF_COLLECTOR_SLOTS(RF_COLLECTOR_SLOTS), .RF_META_BITS(RF_META_BITS),
            .RF_COLLECT_OVERLAP(RF_COLLECT_OVERLAP),
            .HEAD_INT_PRIORITY(HEAD_INT_PRIORITY), .WARP_SLICES(WARP_SLICES), .FREP(FREP),
            .LOADS_PER_SLICE(LOADS_PER_SLICE),.ISSUE_SLOTS(ISSUE_SLOTS),
            .SSR(SSR), .SSR_DEPTH(SSR_DEPTH), .SSR_WDEPTH(SSR_WDEPTH),
            .DSIDE(DSIDE), .TCDM_BASE(TCDM_BASE), .TCDM_BYTES(TCDM_BYTES), .DMA_BASE(DMA_BASE),
            .RESET_STORAGE(RESET_STORAGE), .RF_SRAM(RF_SRAM), .INSN_FILEPATH(INSN_FILEPATH)
        ) u_core (
            .i_clk(i_clk), .i_rst(i_rst), .i_imem_we(i_imem_we),
            .i_imem_waddr(i_imem_waddr), .i_imem_wdata(i_imem_wdata),
            .o_ext_imem_raddr(core_imem_raddr[part*FETCH_IBUF_WIDTH*(INSN_ADDR-2) +:
                                              FETCH_IBUF_WIDTH*(INSN_ADDR-2)]),
            .i_ext_imem_rdata(core_imem_rdata[part*FETCH_IBUF_WIDTH*32 +: FETCH_IBUF_WIDTH*32]),
            .o_fetch_req_valid(fetch_req_valid[part]), .o_fetch_req_addr(fetch_req_addr[part]),
            .o_fetch_req_stream(fetch_req_stream[part]), .i_fetch_req_ready(fetch_req_ready[part]),
            .o_dbg_lane_pc(o_dbg_lane_pc[part*SLICE_COUNT*LANES*INSN_ADDR +: SLICE_COUNT*LANES*INSN_ADDR]),
            .o_dbg_halted(o_dbg_halted[part*SLICE_COUNT*LANES +: SLICE_COUNT*LANES]),
            .o_dbg_active_mask(o_dbg_active_mask[part*LANES +: LANES]),
            .o_dbg_active_warp(o_dbg_active_warp[part*SLICE_W +: SLICE_W]),
            .o_dbg_state(o_dbg_state[part*4 +: 4]),
            .o_dbg_retire_valid(o_dbg_retire_valid[part]),
            .o_dbg_retire_mask(o_dbg_retire_mask[part*LANES +: LANES]),
            .o_dbg_retire_warp(o_dbg_retire_warp[part*SLICE_W +: SLICE_W]),
            .o_dbg_retire2_valid(o_dbg_retire2_valid[part]),
            .o_dbg_retire2_mask(o_dbg_retire2_mask[part*LANES +: LANES]),
            .o_dbg_retire2_warp(o_dbg_retire2_warp[part*SLICE_W +: SLICE_W]),
            .o_dbg_last_wb_valid(o_dbg_last_wb_valid[part]),
            .o_dbg_last_wb_mask(o_dbg_last_wb_mask[part*LANES +: LANES]),
            .o_dbg_last_wb_rd(o_dbg_last_wb_rd[part*REG_ADDR +: REG_ADDR]),
            .o_dbg_last_wb_data(o_dbg_last_wb_data[part*LANES*32 +: LANES*32]),
            .o_dbg_load_scoreboard_stall(o_dbg_load_scoreboard_stall[part]),
            .o_dbg_fp_busy(o_dbg_fp_busy[part]),
            .o_perf_start(o_dbg_issue_start[part]),
            .o_perf_guard(o_dbg_issue_guard[part]),
            .o_perf_start_stream(o_dbg_issue_start_stream[part*SLICE_W +: SLICE_W]),
            .o_perf_pop_valid(o_dbg_issue_pop_valid[part]),
            .o_perf_pop_stream(o_dbg_issue_pop_stream[part*SLICE_W +: SLICE_W]),
            .o_perf_pop_pc(o_dbg_issue_pop_pc[part*INSN_ADDR +: INSN_ADDR]),
            .o_perf_pop_mask(o_dbg_issue_pop_mask[part*LANES*WARP_SLICES +: LANES*WARP_SLICES]),
            .o_perf_pop2_valid(o_dbg_issue_pop2_valid[part]),
            .o_perf_pop2_stream(o_dbg_issue_pop2_stream[part*SLICE_W +: SLICE_W]),
            .o_perf_pop2_pc(o_dbg_issue_pop2_pc[part*INSN_ADDR +: INSN_ADDR]),
            .o_perf_pop2_mask(o_dbg_issue_pop2_mask[part*LANES*WARP_SLICES +: LANES*WARP_SLICES]),
            .o_perf_yield_valid(o_dbg_issue_yield_valid[part]),
            .o_perf_yield_stream(o_dbg_issue_yield_stream[part*SLICE_W +: SLICE_W]),
            .o_perf_yield_pc(o_dbg_issue_yield_pc[part*INSN_ADDR +: INSN_ADDR]),
            .o_perf_yield_mask(o_dbg_issue_yield_mask[part*LANES*WARP_SLICES +: LANES*WARP_SLICES]),
            .o_fma_lanes(part_fma_lanes[part]), .o_admitted(part_admitted[part]),
            .o_cluster_req_valid(req_valid[part]), .i_cluster_req_ready(prt_req_ready[part]),
            .o_cluster_req_side(req_side[part]),.i_cluster_rsp_side(rsp_side[part]),
            .o_cluster_req_mask(req_mask[part]), .o_cluster_req_load(req_load[part]),
            .o_cluster_req_store(req_store[part]), .o_cluster_req_mem_fp(req_fp[part]),
            .o_cluster_req_size(req_size[part]), .o_cluster_req_unsigned(req_unsigned[part]),
            .o_cluster_req_rd(req_rd[part]), .o_cluster_req_warp(req_warp[part]),
            .o_cluster_req_addr(req_addr[part]), .o_cluster_req_store_data(req_store_data[part]),
            .i_cluster_rsp_valid(prt_rsp_valid[part]),
            .o_cluster_rsp_ready(rsp_ready[part]),
            .i_cluster_rsp_mask(prt_rsp_mask[part]),
            .i_cluster_rsp_fault_mask(prt_rsp_fault[part]),
            .i_cluster_rsp_load(prt_rsp_load[part]),
            .i_cluster_rsp_mem_fp(prt_rsp_fp[part]),
            .i_cluster_rsp_rd(prt_rsp_rd[part]),
            .i_cluster_rsp_warp(prt_rsp_warp[part]),
            .i_cluster_rsp_data(prt_rsp_data[part]),
            .i_cluster_mem_idle(part_mem_idle[part]), .i_cluster_mem_queue_count(part_mem_queue_count[part]),
            // Any partition's drain request holds ordinary memory requests in all of them.
            .o_cluster_drain_req(drain_req[part]), .i_cluster_drain_hold(|drain_req),

            .o_cluster_coll_valid(coll_valid[part]), .i_cluster_coll_ready(coll_ready[part]),
            .o_cluster_coll_reduce(coll_reduce[part]), .o_cluster_coll_warp(coll_warp[part]),
            .o_cluster_coll_max(coll_max[part]),
            .o_cluster_coll_rd(coll_rd[part]), .o_cluster_coll_mask(coll_mask[part]),
            .o_cluster_coll_values(coll_values[part]),
            .i_cluster_coll_blocked(global_coll_blocked[part*SLICE_COUNT*LANES +: SLICE_COUNT*LANES]),
            .i_cluster_coll_rsp_valid(global_coll_valid &&
                int'(global_coll_rsp_warp)/SLICE_COUNT == part),
            .o_cluster_coll_rsp_ready(coll_rsp_ready[part]),
            .i_cluster_coll_rsp_reduce(global_coll_rsp_reduce),
            .i_cluster_coll_rsp_warp(SLICE_W'(int'(global_coll_rsp_warp) % SLICE_COUNT)),
            .i_cluster_coll_rsp_rd(global_coll_rsp_rd), .i_cluster_coll_rsp_mask(global_coll_rsp_mask),
            .i_cluster_coll_rsp_result(global_coll_rsp_result),
            .i_cluster_coll_rsp_fflags(global_coll_rsp_flags),
            .i_cluster_coll_busy(global_coll_busy), .i_cluster_coll_processing(global_coll_processing),
            .o_cluster_rf_cmd_valid(rf_cmd_valid[part]),
            .i_cluster_rf_cmd_ready(rf_cmd_ready[part]),
            .o_cluster_rf_cmd_warp(rf_cmd_warp[part]),
            .o_cluster_rf_cmd_mask(rf_cmd_mask[part]),
            .o_cluster_rf_cmd_read_sources(rf_cmd_read_sources[part]),
            .o_cluster_rf_cmd_pair(rf_cmd_pair[part]),
            .o_cluster_rf_cmd_rs1(rf_cmd_rs1[part]),
            .o_cluster_rf_cmd_rs2(rf_cmd_rs2[part]),
            .o_cluster_rf_cmd_rs3(rf_cmd_rs3[part]),
            .o_cluster_rf_cmd_meta(rf_cmd_meta[part]),
            .i_cluster_rf_done_valid(rf_done_valid[part]),
            .o_cluster_rf_done_ready(rf_done_ready[part]),
            .i_cluster_rf_done_meta(rf_done_meta[part]),
            .i_cluster_rf_done_values(rf_done_values[part]),
            .i_cluster_rf_done_high(rf_done_high[part]),
            .o_cluster_rf_wb_valid(rf_wb_valid[part]),
            .i_cluster_rf_wb_ready(rf_wb_ready[part]),
            .o_cluster_rf_wb_mask(rf_wb_mask[part]),
            .o_cluster_rf_wb_warp(rf_wb_warp[part]),
            .o_cluster_rf_wb_rd(rf_wb_rd[part]),
            .o_cluster_rf_wb_pair(rf_wb_pair[part]),
            .o_cluster_rf_wb_data(rf_wb_data[part]),
            .i_cluster_rf_ack_valid(rf_ack_valid[part]),
            .i_cluster_rf_ack_warp(rf_ack_warp[part]),
            .i_cluster_rf_ack_rd(rf_ack_rd[part]),
            .i_cluster_rf_wb_idle(rf_wb_idle[part]),
            .o_cluster_rf_lw_valid(rf_lw_valid[part]),
            .i_cluster_rf_lw_ready(rf_lw_ready[part]),
            .o_cluster_rf_lw_mask(rf_lw_mask[part]),
            .o_cluster_rf_lw_warp(rf_lw_warp[part]),
            .o_cluster_rf_lw_rd(rf_lw_rd[part]),
            .o_cluster_rf_lw_pair(rf_lw_pair[part]),
            .o_cluster_rf_lw_data(rf_lw_data[part]),
            .i_cluster_rf_ack2_valid(rf_ack2_valid[part]),
            .i_cluster_rf_ack2_warp(rf_ack2_warp[part]),
            .i_cluster_rf_ack2_rd(rf_ack2_rd[part]),
            .o_cluster_rf_sr_valid(rf_sr_valid[part]),.o_cluster_rf_sr_double(rf_sr_double[part]),
            .i_cluster_rf_sr_ready(rf_sr_ready[part]),.i_cluster_rf_sr_done_valid(rf_sr_done_valid[part]),
            .o_cluster_rf_sr_done_ready(rf_sr_done_ready[part]),.o_cluster_rf_sr_warp(rf_sr_warp[part]),
            .o_cluster_rf_sr_reg(rf_sr_reg[part]),.o_cluster_rf_sr_mask(rf_sr_mask[part]),
            .i_cluster_rf_sr_data(rf_sr_data[part]),
            .o_cluster_div_valid(div_valid[part]), .i_cluster_div_ready(div_ready[part]),
            .o_cluster_div_op(div_op[part]), .o_cluster_div_a(div_a[part]), .o_cluster_div_b(div_b[part]),
            .o_cluster_div_rm(div_rm[part]), .i_cluster_div_rsp_valid(div_rsp_valid[part]),
            .o_cluster_div_rsp_ready(div_rsp_ready[part]), .i_cluster_div_rsp_result(div_rsp_result[part]),
            .i_cluster_div_rsp_fflags(div_rsp_flags[part]), .i_cluster_div_rsp_illegal(div_rsp_illegal[part])
        );
    end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on PINCONNECTEMPTY */
/* verilator lint_on DECLFILENAME */
