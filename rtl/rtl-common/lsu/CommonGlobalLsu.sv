/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */

// Reusable global LSU used behind RVV, Carillon, and GPU adapters.
// Requests may span several LINE_BYTES lines; one physical line transaction is
// emitted for each unique line and the response rejoins all lane data under an
// opaque architecture-owned tag.
module Common_globalLsu #(
    parameter int unsigned LANES          = 4,
    parameter int unsigned LINE_BYTES     = 16,
    parameter int unsigned META_W         = 1,
    // Waiting groups only; the service/response slot is separate. Zero keeps
    // the legacy unqueued interface for adapters with their own request FIFO.
    parameter int unsigned REQ_QUEUE_DEPTH = 4,
    parameter bit MEASURE_ENABLE = 1'b0,
    parameter int unsigned DATA_ADDR      = 16,
    parameter int unsigned DATA_MEM_DEPTH = 16384,
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    parameter int unsigned GLOBAL_MEM_LATENCY = 1,
    parameter bit          EXTERNAL_MEM   = 1'b0,
    parameter bit          EXTERNAL_READ_DELAY = EXTERNAL_MEM,
    parameter bit          CHECK_ADDRESS_RANGE = !EXTERNAL_MEM,
    parameter bit          RESET_STORAGE  = 1'b0,
    parameter string       DATA_FILEPATH  = "",
    // 1: pipelined in-order service, one line transaction per cycle (I -> M ->
    // R -> latency stages -> response FIFO). 0: the original serial service,
    // one request group at a time. External memory only.
    parameter bit          PIPELINED      = 1'b0,
    // Pipelined mode: response FIFO entries, reserved per started request.
    // The accept check counts the entry popped in the same cycle, so a request
    // holds budget for (pipeline depth + 1) cycles. The default therefore adds one
    // entry to the pipeline depth (4 + latency - 1); with that, single-line requests
    // sustain one line per cycle. The old default capped them at depth/(depth+1)
    // (0.8 line/cycle at latency 1).
    // Changed 2026-11-08 (restructure step 4); it changes real-memory cycle counts.
    parameter int unsigned RSP_DEPTH      = 5 + ((GLOBAL_MEM_LATENCY > 1) ? GLOBAL_MEM_LATENCY - 1 : 0),
    // Ideal memory, simulation only (11-07 unlimited-bandwidth special case; needs PIPELINED=1,
    // EXTERNAL_MEM=1, no data cache, the DPI harness workloads/runtime/ideal_sim.cpp and the
    // simulation-only engine rtl-common/lsu/CommonIdealLsuEngine.sv with its DPI imports): a request
    // group of any addresses is accepted whenever fewer than IDEAL_DEPTH groups are in flight and
    // all its lanes access memory at acceptance; no line splitting, coalescing or single active
    // group. Responses keep request order and the pipelined engine's lone-request latency.
    // 0 keeps the engines unchanged.
    parameter bit          IDEAL_MEM      = 1'b0,
    parameter int unsigned IDEAL_DEPTH    = 64,
    // Data cache between the line transactions and the external memory (rtl-common/dcache).
    // Needs PIPELINED=1 and EXTERNAL_MEM=1; GLOBAL_MEM_LATENCY is
    // then unused, the backing model's refill latency applies. DCACHE_PORTS line transactions
    // may issue per cycle. 0 keeps the cache-less engines unchanged.
    // 2 selects the source-preserving D-side port layer; 0 retains every legacy engine.
    // 3 selects the scratchpad organization (rtl-common/tcdm): the request is one wide source on the
    // scratchpad fabric (Common_dsideWideL1 BACKEND = 1, one 32-bit word requester per lane): a
    // word-interleaved TCDM of TCDM_BYTES in TCDM_BANKS single-cycle banks (0: 2 * LANES) at TCDM_BASE,
    // the DMA engine with its registers at DMA_BASE (DMA_QUEUE, DMA_BURST, DMA_FIFO, DMA_CONC: the
    // Common_tcdmDma queue, burst, beat buffer and commands in flight; DCACHE_MAX_OUTSTANDING burst reads in
    // flight) and the external memory model (DCACHE_REFILL_LATENCY, no request cap) for every other address
    // below 2^DATA_ADDR.
    // Needs PIPELINED=1, EXTERNAL_MEM=1, no data cache, no IDEAL_MEM and LINE_BYTES = 4 * LANES (the
    // external beat, = DCACHE_REFILL_BYTES). The source has one DMA register port (one staging copy)
    // and DCACHE_LSU_SLOTS completion slots; responses keep request order. Lanes outside the TCDM, the
    // DMA registers and the external memory fault. o_idle is the core side drained (no DMA); a store to
    // the host port waits for the DMA too. o_measure: the scratchpad fabric's counter set (tcdm,
    // Common_tcdmFabric) instead of the LSU's; o_measure_layer: the wide layer's own (dside_wide). o_dma_busy: the DMA engine is busy this cycle (0 with
    // every other DSIDE).
    parameter int unsigned DSIDE = 0,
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
    // Requests in flight in the cached engine (completion slots).
    parameter int unsigned DCACHE_LSU_SLOTS = 16,
    // DSIDE = 3 only.
    parameter logic [31:0] TCDM_BASE = 32'h1000_0000,
    parameter int unsigned TCDM_BYTES = 65536,
    parameter int unsigned TCDM_BANKS = 0,
    parameter logic [31:0] DMA_BASE = 32'h1100_0000,
    parameter int unsigned DMA_QUEUE = 4,
    parameter int unsigned DMA_BURST = 8,
    parameter int unsigned DMA_FIFO = 8,
    parameter int unsigned DMA_CONC = 1,
    // Sustained bandwidth of the external memory, bytes per cycle, read data and write data each
    // (0: no limit): the pipelined engine's line transactions (one LINE_BYTES beat each) and the
    // external-memory models of the data cache and the scratchpad organization. The serial engine
    // has no limit (0 required). The read budget (Common_bwShared) is the core's main-memory read
    // budget, shared with the instruction cache's refills of IREF_BYTES per beat (0: no instruction
    // client): i_iref_req, a refill beat waits; o_iref_ok, it may be addressed this cycle. Without an
    // external-memory model (the ideal and the serial engines) o_iref_ok is constant 1.
    parameter int unsigned EXT_BW_BYTES = 0,
    parameter int unsigned IREF_BYTES = 0
) (
    input  logic                         i_clk,
    input  logic                         i_rst,
    input  logic                         i_dmem_we,
    input  logic [DATA_ADDR-1:0]         i_dmem_waddr,
    input  logic [31:0]                  i_dmem_wdata,

    input  logic                         i_req_valid,
    output logic                         o_req_ready,
    input  logic [LANES-1:0]             i_req_mask,
    input  logic                         i_req_load,
    input  logic                         i_req_store,
    input  logic [1:0]                   i_req_size,
    input  logic                         i_req_unsigned,
    input  logic [META_W-1:0]            i_req_meta,
    input  logic [LANES*32-1:0]          i_req_addr,
    input  logic [LANES*32-1:0]          i_req_store_data,

    output logic                         o_rsp_valid,
    input  logic                         i_rsp_ready,
    output logic [LANES-1:0]             o_rsp_mask,
    output logic [LANES-1:0]             o_rsp_fault_mask,
    output logic                         o_rsp_load,
    output logic [META_W-1:0]            o_rsp_meta,
    output logic [LANES*32-1:0]          o_rsp_data,

    output logic [DATA_ADDR-$clog2(LINE_BYTES)-1:0] o_ext_dmem_raddr,
    input  logic [LINE_BYTES*8-1:0]       i_ext_dmem_rdata,
    output logic                         o_ext_dmem_we,
    output logic [DATA_ADDR-$clog2(LINE_BYTES)-1:0] o_ext_dmem_waddr,
    output logic [LINE_BYTES*8-1:0]       o_ext_dmem_wdata,
    output logic [LINE_BYTES-1:0]         o_ext_dmem_wstrb,

    output logic [31:0]                  o_tohost_data,
    output logic                         o_tohost_valid,
    output logic                         o_transaction_valid,
    output logic                         o_transaction_write,
    output logic [LANES-1:0]             o_transaction_mask,
    output logic                         o_fixed_wait,
    output logic                         o_idle,
    output logic [31:0]                  o_queue_count,
    output logic [META_W-1:0]            o_transaction_meta,
    // MEASURE_ENABLE: the counters of o_measure and their counter set (rtl-common/measure/counter_sets.hpp:
    // lsu, or tcdm with DSIDE = 3); 0 and set 0 without MEASURE_ENABLE.
    output logic [255:0]                 o_measure,
    output logic [7:0]                   o_measure_set,
    // MEASURE_ENABLE and DSIDE = 2 or 3: the counter block of the wide layer (Common_dsideWideL1, its own set
    // dside_wide; DSIDE = 2 on the data cache, DSIDE = 3 on the scratchpad fabric), beside the LSU's or the
    // fabric's; 0 and set 0 otherwise.
    output logic [255:0]                 o_measure_layer,
    output logic [7:0]                   o_measure_layer_set,
    output logic                         o_dma_busy,
    input  logic                         i_iref_req,
    output logic                         o_iref_ok
);
    initial begin
        if (DSIDE != 0 && DSIDE != 2 && DSIDE != 3) $fatal(1,"Common_globalLsu: unsupported DSIDE mode");
        if (DSIDE == 2 && (!PIPELINED || !DCACHE_ENABLE || !EXTERNAL_MEM || IDEAL_MEM ||
            DCACHE_REFILL_BYTES != LINE_BYTES || DCACHE_WRITE_POLICY != 0 || DCACHE_REQ_NET != 0 || DCACHE_RSP_NET != 0))
            $fatal(1,"Common_globalLsu DSIDE=2 requires cached external memory, matching refill width and crossbars");
        if (DSIDE == 3 && (!PIPELINED || DCACHE_ENABLE || !EXTERNAL_MEM || IDEAL_MEM || LINE_BYTES != 4 * LANES ||
            DCACHE_REFILL_BYTES != LINE_BYTES || TCDM_BYTES < 4 * ((TCDM_BANKS == 0) ? 2 * LANES : TCDM_BANKS)))
            $fatal(1,"Common_globalLsu DSIDE=3 requires the pipelined LSU on external memory without a data cache, a 4*LANES-byte line (= DCACHE_REFILL_BYTES, the external beat) and a word per TCDM bank");
        if (EXT_BW_BYTES != 0 && !PIPELINED)
            $fatal(1,"Common_globalLsu: EXT_BW_BYTES needs the pipelined engine");
    end
    localparam logic [1:0] MEM_BYTE = 2'd0;
    localparam logic [1:0] MEM_HALF = 2'd1;
    localparam logic [1:0] MEM_WORD = 2'd2;
    localparam int unsigned LINE_OFF_W = $clog2(LINE_BYTES);
    localparam int unsigned LINE_WORDS = LINE_BYTES / 4;
    localparam int unsigned LINE_BITS = LINE_BYTES * 8;
    localparam int unsigned LOCAL_DEPTH = EXTERNAL_MEM ? 1 : DATA_MEM_DEPTH;
    localparam int unsigned MEM_INDEX_W =
        (LOCAL_DEPTH > 1) ? $clog2(LOCAL_DEPTH) : 1;
    localparam int unsigned FIXED_WAIT_CYCLES =
        (GLOBAL_MEM_LATENCY > 1) ? (GLOBAL_MEM_LATENCY - 1) : 0;
    localparam int unsigned SERVICE_WAIT_CYCLES =
        FIXED_WAIT_CYCLES + (EXTERNAL_READ_DELAY ? 1 : 0);
    localparam int unsigned WAIT_W = (SERVICE_WAIT_CYCLES > 1)
        ? $clog2(SERVICE_WAIT_CYCLES + 1) : 1;

    typedef enum logic [2:0] {
        LSU_IDLE,
        LSU_PICK,
        LSU_WAIT,
        LSU_READ,
        LSU_WRITE,
        LSU_RESPONSE
    } lsu_state_t;

    logic [31:0] dmem [0:LOCAL_DEPTH-1];
    lsu_state_t state_q;
    logic [LANES-1:0] remaining_q;
    logic [LANES*32-1:0] req_addr_q;
    logic [LANES*32-1:0] req_store_data_q;
    logic req_load_q;
    logic req_store_q;
    logic [1:0] req_size_q;
    logic req_unsigned_q;
    logic [META_W-1:0] req_meta_q;

    logic [LANES-1:0] coalescer_fault_mask;
    logic coalesced_valid;
    logic [LANES-1:0] coalesced_mask;
    logic [DATA_ADDR-LINE_OFF_W-1:0] coalesced_line_addr;
    logic [LANES-1:0] access_mask_q;
    logic [DATA_ADDR-LINE_OFF_W-1:0] line_addr_q;
    logic [LINE_BITS-1:0] write_line_q;
    logic [LINE_BYTES-1:0] write_strobe_q;
    logic access_tohost_q;
    logic [31:0] access_tohost_data_q;
    logic [WAIT_W-1:0] wait_q;

    logic rsp_valid_q;
    logic [LANES-1:0] rsp_mask_q;
    logic [LANES-1:0] rsp_fault_mask_q;
    logic [LANES*32-1:0] rsp_data_q;

    typedef struct packed {
        logic [LANES-1:0] mask;
        logic load;
        logic store;
        logic [1:0] size;
        logic unsigned_load;
        logic [META_W-1:0] meta;
        logic [LANES*32-1:0] addr;
        logic [LANES*32-1:0] data;
    } request_t;
    request_t input_req, service_req;
    logic service_valid, service_ready;
    assign input_req = {i_req_mask, i_req_load, i_req_store, i_req_size,
                        i_req_unsigned, i_req_meta, i_req_addr, i_req_store_data};
    // Serial engine signals; the selected engine drives the outputs below.
    logic s_service_ready;
    logic s_tohost_valid_q;
    logic [31:0] s_tohost_data_q;
    logic p_service_ready, p_idle, p_rsp_valid, p_rsp_load, p_tohost_valid;
    logic [LANES-1:0] p_rsp_mask, p_rsp_fault_mask, p_transaction_mask;
    logic [META_W-1:0] p_rsp_meta, p_transaction_meta;
    logic [LANES*32-1:0] p_rsp_data;
    logic [DATA_ADDR-LINE_OFF_W-1:0] p_ext_dmem_raddr, p_ext_dmem_waddr;
    logic p_ext_dmem_we, p_transaction_valid, p_transaction_write, p_fixed_wait;
    logic [LINE_BITS-1:0] p_ext_dmem_wdata;
    logic [LINE_BYTES-1:0] p_ext_dmem_wstrb;
    logic [31:0] p_tohost_data;
    // Line transactions accepted this cycle (several per cycle with a multi-port cache).
    logic [7:0] p_reads_issued, p_writes_issued;
    assign s_service_ready = (state_q == LSU_IDLE) && !rsp_valid_q;
    assign service_ready = PIPELINED ? p_service_ready : s_service_ready;
    assign o_idle = (PIPELINED ? p_idle : s_service_ready) && (o_queue_count == 0);
    assign o_transaction_meta = PIPELINED ? p_transaction_meta : req_meta_q;
    generate if (DSIDE != 3) begin : g_no_dma
        assign o_dma_busy = 1'b0;
    end endgenerate
    // Non-intrusive, optional measurement bank: counter set lsu (names, units and meanings:
    // rtl-common/measure/counter_sets.hpp). Default off removes the counters from ASIC profiles.
    // DSIDE = 3 forwards the scratchpad fabric's counter set instead (g_tcdm).
    generate if (MEASURE_ENABLE && DSIDE != 3) begin : g_measure
        localparam logic [7:0] MEASURE_SET = 8'd1;
        localparam int unsigned M_REQUEST_GROUPS = 0, M_LANE_ACCESSES = 1, M_READ_TRANSACTIONS = 2,
            M_WRITE_TRANSACTIONS = 3, M_FIXED_WAIT_CYCLES = 4, M_QUEUE_ENTRY_CYCLES = 5, M_BACKEND_BUSY_CYCLES = 6,
            M_RESPONSE_BLOCKED_CYCLES = 7;
        localparam int unsigned M_WORDS = 8;
        logic [31:0] counters [0:M_WORDS-1];
        for (genvar k=0;k<M_WORDS;k++) assign o_measure[k*32+:32] = counters[k];
        assign o_measure_set = MEASURE_SET;
        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) begin
                for (int k=0;k<M_WORDS;k++) counters[k] <= 0;
            end else begin
                counters[M_REQUEST_GROUPS] <= counters[M_REQUEST_GROUPS] + 32'(i_req_valid && o_req_ready);
                counters[M_LANE_ACCESSES] <= counters[M_LANE_ACCESSES] +
                    ((i_req_valid && o_req_ready) ? 32'($countones(i_req_mask)) : 0);
                counters[M_READ_TRANSACTIONS] <= counters[M_READ_TRANSACTIONS] + (DCACHE_ENABLE ? 32'(p_reads_issued) :
                    32'(o_transaction_valid && !o_transaction_write));
                counters[M_WRITE_TRANSACTIONS] <= counters[M_WRITE_TRANSACTIONS] + (DCACHE_ENABLE ? 32'(p_writes_issued) :
                    32'(o_transaction_valid && o_transaction_write));
                counters[M_FIXED_WAIT_CYCLES] <= counters[M_FIXED_WAIT_CYCLES] + 32'(o_fixed_wait);
                counters[M_QUEUE_ENTRY_CYCLES] <= counters[M_QUEUE_ENTRY_CYCLES] + o_queue_count;
                counters[M_BACKEND_BUSY_CYCLES] <= counters[M_BACKEND_BUSY_CYCLES] + 32'(!o_idle);
                counters[M_RESPONSE_BLOCKED_CYCLES] <= counters[M_RESPONSE_BLOCKED_CYCLES] +
                    32'(o_rsp_valid && !i_rsp_ready);
            end
        end
    end else if (DSIDE != 3) begin : g_no_measure
        assign o_measure = '0;
        assign o_measure_set = '0;
    end endgenerate
    // DSIDE = 2 or 3: the wide layer counts its own set (g_dside, g_tcdm).
    generate if (DSIDE != 2 && DSIDE != 3) begin : g_no_layer_measure
        assign o_measure_layer = '0;
        assign o_measure_layer_set = '0;
    end endgenerate

    generate
        if (REQ_QUEUE_DEPTH == 0) begin : g_no_queue
            assign o_req_ready = service_ready;
            assign service_valid = i_req_valid;
            assign service_req = input_req;
            assign o_queue_count = 0;
        end else begin : g_request_queue
            localparam int PTR_W = (REQ_QUEUE_DEPTH > 1) ? $clog2(REQ_QUEUE_DEPTH) : 1;
            localparam int COUNT_W = $clog2(REQ_QUEUE_DEPTH + 1);
            request_t entries [0:REQ_QUEUE_DEPTH-1];
            logic [PTR_W-1:0] head_q, tail_q;
            logic [COUNT_W-1:0] count_q;
            logic bypass, push, pop;
            function automatic logic [PTR_W-1:0] advance(input logic [PTR_W-1:0] ptr);
                return (ptr == PTR_W'(REQ_QUEUE_DEPTH-1)) ? '0 : ptr + 1'b1;
            endfunction
            // Empty-queue bypass preserves the legacy uncontended latency.
            // A full queue does not look through to the consumer's ready path.
            assign o_req_ready = (count_q < COUNT_W'(REQ_QUEUE_DEPTH));
            assign bypass = (count_q == 0) && service_ready;
            assign push = i_req_valid && o_req_ready && !bypass;
            assign pop = (count_q != 0) && service_ready;
            assign service_valid = (count_q != 0) || i_req_valid;
            assign service_req = (count_q != 0) ? entries[head_q] : input_req;
            assign o_queue_count = 32'(count_q);
            always_ff @(posedge i_clk or negedge i_rst) begin
                if (!i_rst) begin
                    head_q <= '0;
                    tail_q <= '0;
                    count_q <= '0;
                end else begin
                    if (push) begin
                        entries[tail_q] <= input_req;
                        tail_q <= advance(tail_q);
                    end
                    if (pop) head_q <= advance(head_q);
                    case ({push, pop})
                        2'b10: count_q <= count_q + 1'b1;
                        2'b01: count_q <= count_q - 1'b1;
                        default: ;
                    endcase
                end
            end
        end
    endgenerate

    function automatic logic [31:0] extract_load(
        input logic [31:0] word,
        input logic [1:0] offset,
        input logic [1:0] size,
        input logic is_unsigned
    );
        logic [31:0] shifted;
        begin
            shifted = word >> (offset * 8);
            case (size)
                MEM_BYTE: extract_load = is_unsigned
                    ? {24'b0, shifted[7:0]}
                    : {{24{shifted[7]}}, shifted[7:0]};
                MEM_HALF: extract_load = is_unsigned
                    ? {16'b0, shifted[15:0]}
                    : {{16{shifted[15]}}, shifted[15:0]};
                default: extract_load = word;
            endcase
        end
    endfunction

    initial begin
        if ((LINE_BYTES < 4) || ((LINE_BYTES & (LINE_BYTES - 1)) != 0) ||
            (DATA_ADDR <= LINE_OFF_W)) begin
            $error("Common_globalLsu requires a power-of-two line >=4 bytes within the address space");
        end
        if ((LANES < 1) || (LANES > 32)) begin
            $error("Common_globalLsu requires 1..32 lanes");
        end
        if (RESET_STORAGE) begin
            for (int idx = 0; idx < LOCAL_DEPTH; idx++) begin
                dmem[idx] = 32'b0;
            end
        end
        if (!EXTERNAL_MEM && (DATA_FILEPATH != "")) begin
            $readmemh(DATA_FILEPATH, dmem);
        end
    end

    Common_lsuCoalescer #(
        .LANES          (LANES),
        .LINE_BYTES     (LINE_BYTES),
        .DATA_ADDR      (DATA_ADDR),
        .DATA_MEM_DEPTH(DATA_MEM_DEPTH),
        .EXTERNAL_MEM   (EXTERNAL_MEM),
        .CHECK_ADDRESS_RANGE(CHECK_ADDRESS_RANGE)
    ) u_coalescer (
        .i_remaining       (remaining_q),
        .i_req_load        (req_load_q),
        .i_req_store       (req_store_q),
        .i_req_size        (req_size_q),
        .i_req_addr        (req_addr_q),
        .o_fault_mask      (coalescer_fault_mask),
        .o_group_valid     (coalesced_valid),
        .o_group_mask      (coalesced_mask),
        .o_group_line_addr (coalesced_line_addr)
    );

    assign o_rsp_valid      = PIPELINED ? p_rsp_valid : rsp_valid_q;
    assign o_rsp_mask       = PIPELINED ? p_rsp_mask : rsp_mask_q;
    assign o_rsp_fault_mask = PIPELINED ? p_rsp_fault_mask : rsp_fault_mask_q;
    assign o_rsp_load       = PIPELINED ? p_rsp_load : req_load_q;
    assign o_rsp_meta       = PIPELINED ? p_rsp_meta : req_meta_q;
    assign o_rsp_data       = PIPELINED ? p_rsp_data : rsp_data_q;
    assign o_ext_dmem_raddr = PIPELINED ? p_ext_dmem_raddr : line_addr_q;
    assign o_ext_dmem_we    = PIPELINED ? p_ext_dmem_we : (EXTERNAL_MEM && (state_q == LSU_WRITE));
    assign o_ext_dmem_waddr = PIPELINED ? p_ext_dmem_waddr : line_addr_q;
    assign o_ext_dmem_wdata = PIPELINED ? p_ext_dmem_wdata : write_line_q;
    assign o_ext_dmem_wstrb = PIPELINED ? p_ext_dmem_wstrb : write_strobe_q;
    assign o_transaction_valid = PIPELINED ? p_transaction_valid :
                                 ((state_q == LSU_READ) || (state_q == LSU_WRITE));
    assign o_transaction_write = PIPELINED ? p_transaction_write : (state_q == LSU_WRITE);
    assign o_transaction_mask  = PIPELINED ? p_transaction_mask : access_mask_q;
    assign o_tohost_valid      = PIPELINED ? p_tohost_valid : s_tohost_valid_q;
    assign o_tohost_data       = PIPELINED ? p_tohost_data : s_tohost_data_q;
    generate
        if (PIPELINED) begin : gen_pipelined_fixed_wait
            assign o_fixed_wait = p_fixed_wait;
        end else if (FIXED_WAIT_CYCLES == 0) begin : gen_no_fixed_wait
            assign o_fixed_wait = 1'b0;
        end else begin : gen_fixed_wait
            assign o_fixed_wait = (state_q == LSU_WAIT) &&
                (wait_q > WAIT_W'(EXTERNAL_READ_DELAY ? 1 : 0));
        end
    endgenerate

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            state_q              <= LSU_IDLE;
            remaining_q          <= '0;
            req_addr_q           <= '0;
            req_store_data_q     <= '0;
            req_load_q           <= 1'b0;
            req_store_q          <= 1'b0;
            req_size_q           <= MEM_WORD;
            req_unsigned_q       <= 1'b0;
            req_meta_q           <= '0;
            access_mask_q        <= '0;
            line_addr_q          <= '0;
            write_line_q         <= '0;
            write_strobe_q       <= '0;
            access_tohost_q      <= 1'b0;
            access_tohost_data_q <= '0;
            wait_q               <= '0;
            rsp_valid_q          <= 1'b0;
            rsp_mask_q           <= '0;
            rsp_fault_mask_q     <= '0;
            rsp_data_q           <= '0;
            s_tohost_data_q      <= 32'b0;
            s_tohost_valid_q     <= 1'b0;
            if (!EXTERNAL_MEM && i_dmem_we &&
                (int'(i_dmem_waddr[DATA_ADDR-1:2]) < DATA_MEM_DEPTH)) begin
                dmem[i_dmem_waddr[MEM_INDEX_W+1:2]] <= i_dmem_wdata;
            end
        end else begin
            s_tohost_valid_q <= 1'b0;
            if (!EXTERNAL_MEM && i_dmem_we &&
                (int'(i_dmem_waddr[DATA_ADDR-1:2]) < DATA_MEM_DEPTH)) begin
                dmem[i_dmem_waddr[MEM_INDEX_W+1:2]] <= i_dmem_wdata;
            end

            case (state_q)
                LSU_IDLE: begin
                    if (!PIPELINED && service_valid && service_ready) begin
                        remaining_q      <= service_req.mask;
                        req_addr_q       <= service_req.addr;
                        req_store_data_q <= service_req.data;
                        req_load_q       <= service_req.load;
                        req_store_q      <= service_req.store;
                        req_size_q       <= service_req.size;
                        req_unsigned_q   <= service_req.unsigned_load;
                        req_meta_q       <= service_req.meta;
                        rsp_mask_q       <= '0;
                        rsp_fault_mask_q <= '0;
                        rsp_data_q       <= '0;
                        state_q          <= LSU_PICK;
                    end
                end

                LSU_PICK: begin
                    rsp_fault_mask_q <= rsp_fault_mask_q |
                                        coalescer_fault_mask;
                    remaining_q <= remaining_q & ~coalescer_fault_mask;
                    if (!coalesced_valid) begin
                        rsp_valid_q <= 1'b1;
                        state_q <= LSU_RESPONSE;
                    end else begin
                        logic [LINE_BITS-1:0] line_store_data;
                        logic [LINE_BYTES-1:0] line_store_strobe;
                        logic tohost_hit;
                        logic [31:0] tohost_data;

                        line_store_data = '0;
                        line_store_strobe = '0;
                        tohost_hit = 1'b0;
                        tohost_data = '0;
                        for (int lane = 0; lane < LANES; lane++) begin
                            if (coalesced_mask[lane]) begin
                                for (int byte_idx = 0; byte_idx < 4; byte_idx++) begin
                                    if (((req_size_q == MEM_BYTE) && (byte_idx < 1)) ||
                                        ((req_size_q == MEM_HALF) && (byte_idx < 2)) ||
                                        ((req_size_q == MEM_WORD) && (byte_idx < 4))) begin
                                        line_store_data[
                                            ((int'(req_addr_q[(lane * 32) +: LINE_OFF_W]) +
                                              byte_idx) * 8) +: 8] =
                                            req_store_data_q[
                                                (lane * 32) + (byte_idx * 8) +: 8];
                                        line_store_strobe[
                                            int'(req_addr_q[(lane * 32) +: LINE_OFF_W]) +
                                            byte_idx] = 1'b1;
                                    end
                                end
                                if (req_addr_q[(lane * 32) +: 32] ==
                                    TOHOST_ADDR) begin
                                    tohost_hit = req_store_q;
                                    tohost_data = req_store_data_q[(lane * 32) +: 32];
                                end
                            end
                        end

                        access_mask_q        <= coalesced_mask;
                        line_addr_q          <= coalesced_line_addr;
                        write_line_q         <= line_store_data;
                        write_strobe_q       <= line_store_strobe;
                        access_tohost_q      <= tohost_hit;
                        access_tohost_data_q <= tohost_data;
                        wait_q <= WAIT_W'(SERVICE_WAIT_CYCLES);
                        if (SERVICE_WAIT_CYCLES != 0) begin
                            state_q <= LSU_WAIT;
                        end else begin
                            state_q <= req_load_q ? LSU_READ : LSU_WRITE;
                        end
                    end
                end

                LSU_WAIT: begin
                    if (wait_q != WAIT_W'(1)) begin
                        wait_q <= wait_q - 1'b1;
                    end else begin
                        wait_q <= '0;
                        state_q <= req_load_q ? LSU_READ : LSU_WRITE;
                    end
                end

                LSU_READ: begin
                    logic [LINE_BITS-1:0] raw_line;

                    raw_line = i_ext_dmem_rdata;
                    if (!EXTERNAL_MEM) begin
                        raw_line = '0;
                        for (int word = 0; word < LINE_WORDS; word++) begin
                            if (((int'(line_addr_q) * LINE_WORDS) + word) <
                                DATA_MEM_DEPTH) begin
                                raw_line[(word * 32) +: 32] =
                                    dmem[(int'(line_addr_q) * LINE_WORDS) + word];
                            end
                        end
                    end
                    for (int lane = 0; lane < LANES; lane++) begin
                        if (access_mask_q[lane]) begin
                            rsp_data_q[(lane * 32) +: 32] <= extract_load(
                                raw_line[
                                    ((int'(req_addr_q[(lane * 32) +: LINE_OFF_W]) >> 2) *
                                     32) +: 32],
                                req_addr_q[(lane * 32) +: 2],
                                req_size_q,
                                req_unsigned_q);
                        end
                    end
                    rsp_mask_q  <= rsp_mask_q | access_mask_q;
                    remaining_q <= remaining_q & ~access_mask_q;
                    state_q     <= LSU_PICK;
                end

                LSU_WRITE: begin
                    if (!EXTERNAL_MEM) begin
                        for (int byte_idx = 0; byte_idx < LINE_BYTES; byte_idx++) begin
                            if (write_strobe_q[byte_idx] &&
                                (((int'(line_addr_q) * LINE_WORDS) +
                                  (byte_idx / 4)) < DATA_MEM_DEPTH)) begin
                                dmem[(int'(line_addr_q) * LINE_WORDS) +
                                     (byte_idx / 4)]
                                    [((byte_idx % 4) * 8) +: 8] <=
                                    write_line_q[(byte_idx * 8) +: 8];
                            end
                        end
                    end
                    if (access_tohost_q) begin
                        s_tohost_data_q  <= access_tohost_data_q;
                        s_tohost_valid_q <= 1'b1;
                    end
                    rsp_mask_q  <= rsp_mask_q | access_mask_q;
                    remaining_q <= remaining_q & ~access_mask_q;
                    state_q     <= LSU_PICK;
                end

                LSU_RESPONSE: begin
                    if (rsp_valid_q && i_rsp_ready) begin
                        rsp_valid_q <= 1'b0;
                        state_q <= LSU_IDLE;
                    end
                end

                default: state_q <= LSU_IDLE;
            endcase
        end
    end

    // Pipelined in-order engine. Stage I selects one line of the current
    // request per cycle; stage M drives the external port (read address, or
    // the write); stage R samples read data one cycle later; FIXED_WAIT_CYCLES
    // delay stages model the remaining memory latency; the last stage merges
    // the line into the request's response, which enters a FIFO. Every started
    // request reserves a FIFO entry, so nothing after stage I ever stalls, and
    // all memory effects occur in order at stage M.
    generate if (PIPELINED && IDEAL_MEM) begin : g_ideal
        // Ideal engine (IDEAL_MEM), simulation only: Common_idealLsuEngine
        // (rtl-common/lsu/CommonIdealLsuEngine.sv, with the DPI imports; no filelist lists it, the
        // simulation builds that link the ideal harness add it, synthesis never reads it). Every
        // lane of an accepted group reads or writes the harness's main memory in the acceptance
        // cycle, in lane order; responses leave in request order 4 + FIXED_WAIT_CYCLES cycles after
        // the request cycle (a lone request's latency on the pipelined engine). The engine returns
        // the loaded words; their byte and half-word extraction is the LSU's extract_load.
        logic [LANES-1:0] ifault;
        logic [LANES*32-1:0] irsp_word;
        logic [LANES*2-1:0] irsp_offset;
        logic [1:0] irsp_size;
        logic irsp_unsigned, iaccept;

        initial begin
            if (!EXTERNAL_MEM || DCACHE_ENABLE || ((IDEAL_DEPTH & (IDEAL_DEPTH - 1)) != 0))
                $error("Common_globalLsu IDEAL_MEM=1 requires EXTERNAL_MEM=1, no data cache and a power-of-two IDEAL_DEPTH");
        end

        // Fault rules of the ordinary engines (alignment, address width, load xor store).
        Common_lsuCoalescer #(
            .LANES          (LANES),
            .LINE_BYTES     (LINE_BYTES),
            .DATA_ADDR      (DATA_ADDR),
            .DATA_MEM_DEPTH (DATA_MEM_DEPTH),
            .EXTERNAL_MEM   (EXTERNAL_MEM),
            .CHECK_ADDRESS_RANGE(CHECK_ADDRESS_RANGE)
        ) u_ideal_check (
            .i_remaining       (service_req.mask),
            .i_req_load        (service_req.load),
            .i_req_store       (service_req.store),
            .i_req_size        (service_req.size),
            .i_req_addr        (service_req.addr),
            .o_fault_mask      (ifault),
            .o_group_valid     (),
            .o_group_mask      (),
            .o_group_line_addr ()
        );

        Common_idealLsuEngine #(.TOHOST_ADDR(TOHOST_ADDR), 
            .LANES   (LANES),
            .META_W  (META_W),
            .DEPTH   (IDEAL_DEPTH),
            .LATENCY (4 + FIXED_WAIT_CYCLES)
        ) u_ideal_engine (
            .i_clk          (i_clk),
            .i_rst          (i_rst),
            .i_req_valid    (service_valid),
            .o_req_ready    (p_service_ready),
            .i_req_mask     (service_req.mask & ~ifault),
            .i_req_fault    (ifault),
            .i_req_load     (service_req.load),
            .i_req_size     (service_req.size),
            .i_req_unsigned (service_req.unsigned_load),
            .i_req_meta     (service_req.meta),
            .i_req_addr     (service_req.addr),
            .i_req_data     (service_req.data),
            .o_rsp_valid    (p_rsp_valid),
            .i_rsp_ready    (i_rsp_ready),
            .o_rsp_mask     (p_rsp_mask),
            .o_rsp_fault    (p_rsp_fault_mask),
            .o_rsp_load     (p_rsp_load),
            .o_rsp_meta     (p_rsp_meta),
            .o_rsp_word     (irsp_word),
            .o_rsp_offset   (irsp_offset),
            .o_rsp_size     (irsp_size),
            .o_rsp_unsigned (irsp_unsigned),
            .o_tohost_valid (p_tohost_valid),
            .o_tohost_data  (p_tohost_data),
            .o_idle         (p_idle)
        );

        for (genvar lane = 0; lane < LANES; lane++) begin : g_ideal_lane
            assign p_rsp_data[(lane * 32) +: 32] = extract_load(irsp_word[(lane * 32) +: 32],
                irsp_offset[(lane * 2) +: 2], irsp_size, irsp_unsigned);
        end
        assign iaccept = service_valid && p_service_ready;
        assign p_ext_dmem_raddr = '0;
        assign p_ext_dmem_waddr = '0;
        assign p_ext_dmem_wdata = '0;
        assign p_ext_dmem_wstrb = '0;
        assign p_ext_dmem_we = 1'b0;
        assign p_transaction_valid = iaccept && (|(service_req.mask & ~ifault));
        assign p_transaction_write = iaccept && service_req.store && (|(service_req.mask & ~ifault));
        assign p_transaction_mask = iaccept ? (service_req.mask & ~ifault) : '0;
        assign p_transaction_meta = service_req.meta;
        assign p_fixed_wait = 1'b0;
        assign p_reads_issued = '0;
        assign p_writes_issued = '0;
        assign o_iref_ok = 1'b1;
    end else if (PIPELINED && DSIDE == 3) begin : g_tcdm
        // One wide source on the scratchpad fabric: LANES word ports (K = LANES, W = 4), the
        // completion slots of the cached engine, the external beat LINE_BYTES = 4 * LANES.
        localparam int unsigned TC_BANKS = (TCDM_BANKS == 0) ? 2 * LANES : TCDM_BANKS;
        localparam int unsigned EVW = $clog2(LANES + 1);
        logic [LANES-1:0] access, refused, stores;
        logic dma_busy, core_idle;
        /* verilator lint_off UNUSEDSIGNAL */
        logic fabric_idle_unused, dma_error_unused;
        logic [31:0] queue_count_unused;
        // The fabric's events: counted in the fabric itself (its counter set tcdm).
        logic [EVW-1:0] ev_grant, ev_conflict, ev_l2, ev_lane_refused, ev_loads, ev_stores;
        logic [1:0] ev_beats;
        /* verilator lint_on UNUSEDSIGNAL */
        // o_measure: the fabric's counter set (tcdm), forwarded through the wide layer; o_measure_layer: the
        // wide layer's own (dside_wide).
        Common_dsideWideL1 #(.TOHOST_ADDR(TOHOST_ADDR), .SRC(1),.LANES(LANES),.K(LANES),.W(4),.META_W(META_W),.AW(DATA_ADDR),
            .SLOTS(DCACHE_LSU_SLOTS),.REFILL_LATENCY(DCACHE_REFILL_LATENCY),.MAX_OUTSTANDING(DCACHE_MAX_OUTSTANDING),
            .BACKEND(1),.TCDM_BASE(TCDM_BASE),.TCDM_BYTES(TCDM_BYTES),.TCDM_BANKS(TC_BANKS),
            .DMA_BASE(DMA_BASE),.DMA_QUEUE(DMA_QUEUE),.DMA_BURST(DMA_BURST),.DMA_FIFO(DMA_FIFO),
            .DMA_CONC(DMA_CONC),.EXT_BW_BYTES(EXT_BW_BYTES),.IREF_BYTES(IREF_BYTES),
            .MEASURE_ENABLE(MEASURE_ENABLE)) u_wide (
            .clk(i_clk),.rst_n(i_rst),.req_valid(service_valid),.req_ready(p_service_ready),
            .req_load(service_req.load),.req_store(service_req.store),.req_unsigned(service_req.unsigned_load),
            .req_size(service_req.size),.req_mask(service_req.mask),.req_addr(service_req.addr),
            .req_data(service_req.data),.req_meta(service_req.meta),.rsp_valid(p_rsp_valid),
            .rsp_ready(i_rsp_ready),.rsp_load(p_rsp_load),.rsp_mask(p_rsp_mask),.rsp_fault(p_rsp_fault_mask),
            .rsp_data(p_rsp_data),.rsp_meta(p_rsp_meta),.ext_raddr(p_ext_dmem_raddr),.ext_rdata(i_ext_dmem_rdata),
            .ext_we(p_ext_dmem_we),.ext_waddr(p_ext_dmem_waddr),.ext_wdata(p_ext_dmem_wdata),
            .ext_wstrb(p_ext_dmem_wstrb),.tohost_valid(p_tohost_valid),.tohost_data(p_tohost_data),
            .iref_req(i_iref_req),.iref_ok(o_iref_ok),.idle(fabric_idle_unused),.queue_count(queue_count_unused),.ev_access(access),.ev_refused(refused),
            .ev_store(stores),.ev_mask(p_transaction_mask),.core_idle(core_idle),.dma_busy(dma_busy),
            .dma_error(dma_error_unused),.ev_tcdm_grant(ev_grant),.ev_tcdm_refused(ev_conflict),
            .ev_l2_core(ev_l2),.ev_dma_beats(ev_beats),.ev_dma_refused(ev_lane_refused),
            .ev_loads(ev_loads),.ev_stores(ev_stores),.measure(o_measure_layer),.measure_set(o_measure_layer_set),
            .measure_fabric(o_measure),.measure_fabric_set(o_measure_set));
        assign p_idle = core_idle;
        assign o_dma_busy = dma_busy;
        assign p_transaction_valid = |access;
        assign p_transaction_write = |stores;
        assign p_transaction_meta = '0;
        assign p_reads_issued = 8'($countones(access & ~stores));
        assign p_writes_issued = 8'($countones(stores));
        assign p_fixed_wait = 1'b0;
    end else if (PIPELINED && !DCACHE_ENABLE) begin : g_pipelined
        localparam int unsigned DELAY = FIXED_WAIT_CYCLES;
        localparam int unsigned RSP_PTR_W = (RSP_DEPTH > 1) ? $clog2(RSP_DEPTH) : 1;
        localparam int unsigned RSP_COUNT_W = $clog2(RSP_DEPTH + 1);

        typedef struct packed {
            logic                          valid;
            logic                          first;
            logic                          last;
            logic                          load;
            logic                          store;
            logic [1:0]                    size;
            logic                          unsigned_load;
            logic [META_W-1:0]             meta;
            logic [LANES-1:0]              access;
            logic [LANES-1:0]              fault;
            logic [LANES*LINE_OFF_W-1:0]   offs;
        } uop_t;
        typedef struct packed {
            logic [LANES-1:0]              mask;
            logic [LANES-1:0]              fault;
            logic                          load;
            logic [META_W-1:0]             meta;
            logic [LANES*32-1:0]           data;
        } rsp_t;

        // Stage I: current request.
        logic cur_valid_q, cur_first_q;
        request_t cur_q;
        logic [LANES-1:0] cur_remaining_q;
        logic [LANES-1:0] p_fault, p_group_mask, remaining_after;
        logic p_group_valid;
        logic [DATA_ADDR-LINE_OFF_W-1:0] p_group_line;
        uop_t i_uop;
        logic [LINE_BITS-1:0] i_wline;
        logic [LINE_BYTES-1:0] i_wstrb;
        logic i_tohost;
        logic [31:0] i_tohost_data;
        // Stage M, R and latency stages.
        uop_t m_q, r_q, last_uop;
        logic [DATA_ADDR-LINE_OFF_W-1:0] m_line_q;
        logic [LINE_BITS-1:0] m_wline_q;
        logic [LINE_BYTES-1:0] m_wstrb_q;
        logic m_tohost_q;
        logic [31:0] m_tohost_data_q;
        uop_t d_uop_q [0:(DELAY > 0 ? DELAY : 1)-1];
        logic [LINE_BITS-1:0] d_line_q [0:(DELAY > 0 ? DELAY : 1)-1];
        logic [LINE_BITS-1:0] last_line;
        // Response assembly and FIFO.
        logic [LANES-1:0] asm_mask_q, asm_fault_q;
        logic [LANES*32-1:0] asm_data_q;
        rsp_t new_rsp;
        rsp_t rsp_q [0:RSP_DEPTH-1];
        logic [RSP_PTR_W-1:0] rsp_head_q, rsp_tail_q;
        logic [RSP_COUNT_W-1:0] rsp_count_q, inflight_q;
        logic accept, complete, pop, any_delay_valid;
        // External bandwidth: stage I issues a line transaction only with the tokens of its direction.
        logic issue, bw_rd_want, bw_rd_ok, bw_wr_ok;
        logic tohost_valid_q;
        logic [31:0] tohost_data_q;

        initial begin
            if (!EXTERNAL_MEM)
                $error("Common_globalLsu PIPELINED=1 requires EXTERNAL_MEM=1");
            if (RSP_DEPTH < 1)
                $error("Common_globalLsu PIPELINED=1 requires RSP_DEPTH >= 1");
        end

        Common_lsuCoalescer #(
            .LANES          (LANES),
            .LINE_BYTES     (LINE_BYTES),
            .DATA_ADDR      (DATA_ADDR),
            .DATA_MEM_DEPTH (DATA_MEM_DEPTH),
            .EXTERNAL_MEM   (EXTERNAL_MEM),
            .CHECK_ADDRESS_RANGE(CHECK_ADDRESS_RANGE)
        ) u_pipe_coalescer (
            .i_remaining       (cur_remaining_q),
            .i_req_load        (cur_q.load),
            .i_req_store       (cur_q.store),
            .i_req_size        (cur_q.size),
            .i_req_addr        (cur_q.addr),
            .o_fault_mask      (p_fault),
            .o_group_valid     (p_group_valid),
            .o_group_mask      (p_group_mask),
            .o_group_line_addr (p_group_line)
        );

        assign issue = cur_valid_q && (!p_group_valid || (cur_q.store ? bw_wr_ok : bw_rd_ok));
        assign bw_rd_want = cur_valid_q && p_group_valid && !cur_q.store;
        Common_bwShared #(.RATE(EXT_BW_BYTES), .D_BYTES(LINE_BYTES), .I_BYTES(IREF_BYTES)) u_read_bw (
            .clk(i_clk), .rst_n(i_rst), .d_req(bw_rd_want), .d_ok(bw_rd_ok), .i_req(i_iref_req), .i_ok(o_iref_ok));
        Common_bwLimiter #(.RATE(EXT_BW_BYTES), .BEAT_BYTES(LINE_BYTES), .WRITE(1'b1)) u_write_bw (
            .clk(i_clk), .rst_n(i_rst), .ok(bw_wr_ok), .take(issue && p_group_valid && cur_q.store));

        always_comb begin
            remaining_after = cur_remaining_q & ~p_fault & ~(p_group_valid ? p_group_mask : '0);
            i_uop = '0;
            i_uop.valid = issue;
            i_uop.first = cur_first_q;
            i_uop.last = (remaining_after == '0);
            i_uop.load = cur_q.load;
            i_uop.store = cur_q.store;
            i_uop.size = cur_q.size;
            i_uop.unsigned_load = cur_q.unsigned_load;
            i_uop.meta = cur_q.meta;
            i_uop.access = p_group_valid ? p_group_mask : '0;
            i_uop.fault = p_fault;
            for (int lane = 0; lane < LANES; lane++)
                i_uop.offs[lane*LINE_OFF_W +: LINE_OFF_W] = cur_q.addr[(lane * 32) +: LINE_OFF_W];
            i_wline = '0;
            i_wstrb = '0;
            i_tohost = 1'b0;
            i_tohost_data = '0;
            for (int lane = 0; lane < LANES; lane++) begin
                if (i_uop.access[lane]) begin
                    for (int byte_idx = 0; byte_idx < 4; byte_idx++) begin
                        if (((cur_q.size == MEM_BYTE) && (byte_idx < 1)) ||
                            ((cur_q.size == MEM_HALF) && (byte_idx < 2)) ||
                            ((cur_q.size == MEM_WORD) && (byte_idx < 4))) begin
                            i_wline[((int'(cur_q.addr[(lane * 32) +: LINE_OFF_W]) + byte_idx) * 8) +: 8] =
                                cur_q.data[(lane * 32) + (byte_idx * 8) +: 8];
                            i_wstrb[int'(cur_q.addr[(lane * 32) +: LINE_OFF_W]) + byte_idx] = 1'b1;
                        end
                    end
                    if (cur_q.addr[(lane * 32) +: 32] == TOHOST_ADDR) begin
                        i_tohost = cur_q.store;
                        i_tohost_data = cur_q.data[(lane * 32) +: 32];
                    end
                end
            end
        end

        // A new request may enter stage I when the current one issues its last
        // line this cycle (or none is held) and a FIFO entry is free for it.
        assign p_service_ready = (!cur_valid_q || (issue && i_uop.last)) &&
            ((32'(inflight_q) + 32'(rsp_count_q)) < RSP_DEPTH);
        assign accept = service_valid && p_service_ready;

        // The uop reaching the final stage, with its read line.
        if (DELAY == 0) begin : g_no_delay
            assign last_uop = r_q;
            assign last_line = i_ext_dmem_rdata;
            assign any_delay_valid = 1'b0;
        end else begin : g_delay
            assign last_uop = d_uop_q[DELAY-1];
            assign last_line = d_line_q[DELAY-1];
            always_comb begin
                any_delay_valid = 1'b0;
                for (int k = 0; k < DELAY; k++) any_delay_valid |= d_uop_q[k].valid;
            end
        end
        assign complete = last_uop.valid && last_uop.last;

        always_comb begin
            new_rsp.mask = (last_uop.first ? '0 : asm_mask_q) | last_uop.access;
            new_rsp.fault = (last_uop.first ? '0 : asm_fault_q) | last_uop.fault;
            new_rsp.load = last_uop.load;
            new_rsp.meta = last_uop.meta;
            new_rsp.data = last_uop.first ? '0 : asm_data_q;
            if (last_uop.load) begin
                for (int lane = 0; lane < LANES; lane++) begin
                    if (last_uop.access[lane]) begin
                        new_rsp.data[(lane * 32) +: 32] = extract_load(
                            last_line[((int'(last_uop.offs[lane*LINE_OFF_W +: LINE_OFF_W]) >> 2) * 32) +: 32],
                            last_uop.offs[lane*LINE_OFF_W +: 2],
                            last_uop.size,
                            last_uop.unsigned_load);
                    end
                end
            end
        end

        assign pop = (rsp_count_q != 0) && i_rsp_ready;

        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) begin
                cur_valid_q <= 1'b0;
                cur_first_q <= 1'b0;
                cur_q <= '0;
                cur_remaining_q <= '0;
                m_q <= '0;
                r_q <= '0;
                m_line_q <= '0;
                m_wline_q <= '0;
                m_wstrb_q <= '0;
                m_tohost_q <= 1'b0;
                m_tohost_data_q <= '0;
                for (int k = 0; k < (DELAY > 0 ? DELAY : 1); k++) begin
                    d_uop_q[k] <= '0;
                    d_line_q[k] <= '0;
                end
                asm_mask_q <= '0;
                asm_fault_q <= '0;
                asm_data_q <= '0;
                rsp_head_q <= '0;
                rsp_tail_q <= '0;
                rsp_count_q <= '0;
                inflight_q <= '0;
                tohost_valid_q <= 1'b0;
                tohost_data_q <= '0;
            end else begin
                // Stage I.
                if (issue) cur_remaining_q <= remaining_after;
                if (issue) cur_first_q <= 1'b0;
                if (issue && i_uop.last) cur_valid_q <= 1'b0;
                if (accept) begin
                    cur_valid_q <= 1'b1;
                    cur_first_q <= 1'b1;
                    cur_q <= service_req;
                    cur_remaining_q <= service_req.mask;
                end
                // Stage M.
                m_q <= i_uop;
                if (i_uop.valid) begin
                    if (p_group_valid) m_line_q <= p_group_line;
                    m_wline_q <= i_wline;
                    m_wstrb_q <= i_wstrb;
                    m_tohost_q <= i_tohost;
                    m_tohost_data_q <= i_tohost_data;
                end
                tohost_valid_q <= m_q.valid && m_q.store && (|m_q.access) && m_tohost_q;
                if (m_q.valid && m_q.store && (|m_q.access) && m_tohost_q)
                    tohost_data_q <= m_tohost_data_q;
                // Stage R and the latency stages.
                r_q <= m_q;
                if (DELAY > 0) begin
                    d_uop_q[0] <= r_q;
                    d_line_q[0] <= i_ext_dmem_rdata;
                    for (int k = 1; k < DELAY; k++) begin
                        d_uop_q[k] <= d_uop_q[k-1];
                        d_line_q[k] <= d_line_q[k-1];
                    end
                end
                // Final stage: assemble, then complete into the FIFO.
                if (last_uop.valid) begin
                    asm_mask_q <= new_rsp.mask;
                    asm_fault_q <= new_rsp.fault;
                    asm_data_q <= new_rsp.data;
                end
                if (complete) begin
                    rsp_q[rsp_tail_q] <= new_rsp;
                    rsp_tail_q <= (rsp_tail_q == RSP_PTR_W'(RSP_DEPTH-1)) ? '0 : rsp_tail_q + 1'b1;
                end
                if (pop)
                    rsp_head_q <= (rsp_head_q == RSP_PTR_W'(RSP_DEPTH-1)) ? '0 : rsp_head_q + 1'b1;
                rsp_count_q <= rsp_count_q + RSP_COUNT_W'(complete) - RSP_COUNT_W'(pop);
                inflight_q <= inflight_q + RSP_COUNT_W'(accept) - RSP_COUNT_W'(complete);
            end
        end

        assign p_rsp_valid = (rsp_count_q != 0);
        assign p_rsp_mask = rsp_q[rsp_head_q].mask;
        assign p_rsp_fault_mask = rsp_q[rsp_head_q].fault;
        assign p_rsp_load = rsp_q[rsp_head_q].load;
        assign p_rsp_meta = rsp_q[rsp_head_q].meta;
        assign p_rsp_data = rsp_q[rsp_head_q].data;
        assign p_ext_dmem_raddr = m_line_q;
        assign p_ext_dmem_waddr = m_line_q;
        assign p_ext_dmem_wdata = m_wline_q;
        assign p_ext_dmem_wstrb = m_wstrb_q;
        assign p_ext_dmem_we = m_q.valid && m_q.store && (|m_q.access);
        assign p_transaction_valid = m_q.valid && (|m_q.access);
        assign p_transaction_write = m_q.valid && m_q.store && (|m_q.access);
        assign p_transaction_mask = m_q.access;
        assign p_transaction_meta = m_q.meta;
        assign p_fixed_wait = any_delay_valid;
        assign p_tohost_valid = tohost_valid_q;
        assign p_tohost_data = tohost_data_q;
        assign p_idle = !cur_valid_q && !m_q.valid && !r_q.valid && !any_delay_valid &&
                        (rsp_count_q == 0) && (inflight_q == 0);
        assign p_reads_issued = '0;
        assign p_writes_issued = '0;
    end else if (PIPELINED && DCACHE_ENABLE && DSIDE == 2) begin : g_dside
        logic [DCACHE_PORTS-1:0] access, refused, stores;
        // The layer counts its own set (dside_wide) on o_measure_layer; the LSU's set (lsu) counts the LSU's events.
        Common_dsideWideL1 #(.TOHOST_ADDR(TOHOST_ADDR), .SRC(1),.LANES(LANES),.K(DCACHE_PORTS),.W(LINE_BYTES),
            .META_W(META_W),.AW(DATA_ADDR),.SLOTS(DCACHE_LSU_SLOTS),
            .CAPACITY_BYTES(DCACHE_CAPACITY_BYTES),.LINE_BYTES(DCACHE_LINE_BYTES),.WAYS(DCACHE_WAYS),
            .BANKS(DCACHE_BANKS),.BANK_MAP(DCACHE_BANK_MAP),.MSHRS(DCACHE_MSHRS),.SECONDARY(DCACHE_SECONDARY),
            .WB_DEPTH(DCACHE_WB_DEPTH),.HIT_LATENCY(DCACHE_HIT_LATENCY),
            .REFILL_LATENCY(DCACHE_REFILL_LATENCY),.MAX_OUTSTANDING(DCACHE_MAX_OUTSTANDING),
            .EXT_BW_BYTES(EXT_BW_BYTES),.IREF_BYTES(IREF_BYTES),.MEASURE_ENABLE(MEASURE_ENABLE)) u_wide (
            .clk(i_clk),.rst_n(i_rst),.req_valid(service_valid),.req_ready(p_service_ready),
            .req_load(service_req.load),.req_store(service_req.store),.req_unsigned(service_req.unsigned_load),
            .req_size(service_req.size),.req_mask(service_req.mask),.req_addr(service_req.addr),
            .req_data(service_req.data),.req_meta(service_req.meta),.rsp_valid(p_rsp_valid),
            .rsp_ready(i_rsp_ready),.rsp_load(p_rsp_load),.rsp_mask(p_rsp_mask),.rsp_fault(p_rsp_fault_mask),
            .rsp_data(p_rsp_data),.rsp_meta(p_rsp_meta),.ext_raddr(p_ext_dmem_raddr),.ext_rdata(i_ext_dmem_rdata),
            .ext_we(p_ext_dmem_we),.ext_waddr(p_ext_dmem_waddr),.ext_wdata(p_ext_dmem_wdata),
            .ext_wstrb(p_ext_dmem_wstrb),.tohost_valid(p_tohost_valid),.tohost_data(p_tohost_data),
            .iref_req(i_iref_req),.iref_ok(o_iref_ok),.idle(p_idle),.queue_count(),.ev_access(access),.ev_refused(refused),.ev_store(stores),
            .ev_mask(p_transaction_mask),.measure(o_measure_layer),.measure_set(o_measure_layer_set),
            .measure_fabric(),.measure_fabric_set());
        assign p_transaction_valid=|access;
        assign p_transaction_write=|stores;
        assign p_transaction_meta='0;
        assign p_reads_issued=8'($countones(access&~stores));
        assign p_writes_issued=8'($countones(stores));
        assign p_fixed_wait=1'b0;
    end else if (PIPELINED && DCACHE_ENABLE) begin : g_cached
        // Cached engine (phases 1 and 3 of the data-cache work). Stage I splits the current
        // request with DCACHE_PORTS chained coalescers and offers up to that many line accesses
        // per cycle to the cache, the oldest on port 0. The next request enters stage I only when
        // the cache has accepted every access of the current one, so accesses to one line reach
        // the cache, and take effect there, in program order. Each request holds a completion
        // slot from acceptance until its response pops; cache responses return out of order,
        // tagged {slot, lowest lane of the access}, and merge into their slot. Slots respond in
        // request order.
        // A store to the host port (TOHOST_ADDR) waits until every earlier access has completed and
        // the cache has drained; the backing model raises tohost when that store reaches external
        // memory, so external memory is complete at tohost.
        localparam int unsigned K = DCACHE_PORTS;
        localparam int unsigned SLOTS = DCACHE_LSU_SLOTS;
        localparam int unsigned SLOT_W = (SLOTS > 1) ? $clog2(SLOTS) : 1;
        localparam int unsigned SLOT_CNT_W = $clog2(SLOTS + 1);
        localparam int unsigned LANE_W = (LANES > 1) ? $clog2(LANES) : 1;
        localparam int unsigned PEND_W = $clog2(LANES + K + 1);
        localparam int unsigned OUT_W = $clog2(SLOTS * LANES + 1);
        localparam int unsigned AW = DATA_ADDR - LINE_OFF_W;
        localparam int unsigned TAG_W = SLOT_W + LANE_W;

        typedef struct packed {
            logic                        load;
            logic                        store;
            logic [1:0]                  size;
            logic                        unsigned_load;
            logic [META_W-1:0]           meta;
            logic [LANES*LINE_OFF_W-1:0] offs;
        } slot_t;

        // Stage I.
        logic cur_valid_q;
        request_t cur_q;
        logic [LANES-1:0] cur_remaining_q;
        logic [SLOT_W-1:0] cur_slot_q;
        logic [LANES-1:0] chain_rem [0:K] /*verilator split_var*/;
        logic [LANES-1:0] grp_fault [0:K-1];
        logic [LANES-1:0] grp_mask [0:K-1];
        logic grp_valid [0:K-1];
        logic [AW-1:0] grp_line [0:K-1];
        logic [K-1:0][LANE_W-1:0] grp_lead;
        logic [K-1:0][LINE_BITS-1:0] grp_wline;
        logic [K-1:0][LINE_BYTES-1:0] grp_wstrb;
        logic [LANES-1:0] cur_fault, accepted_mask, remaining_next;
        logic [PEND_W-1:0] accepted_count;
        logic cur_tohost, hold, cur_done, accept;
        slot_t new_slot;
        // Cache ports.
        logic [K-1:0] dc_req_valid, dc_req_ready, dc_req_store, dc_rsp_valid;
        logic [K-1:0][AW-1:0] dc_req_addr;
        logic [K-1:0][TAG_W-1:0] dc_req_tag, dc_rsp_tag;
        logic [K-1:0][LINE_BITS-1:0] dc_rsp_data;
        logic dc_drained;
        // Completion slots, a ring from head (oldest) to tail.
        slot_t sl_q [SLOTS];
        logic [SLOTS-1:0] sl_issued_q;
        logic [PEND_W-1:0] sl_pend_q [SLOTS];
        logic [LANES-1:0] sl_mask_q [SLOTS];
        logic [LANES-1:0] sl_fault_q [SLOTS];
        logic [LANES*32-1:0] sl_data_q [SLOTS];
        logic [LANES-1:0][LANE_W-1:0] sl_lead_q [SLOTS];
        logic [SLOT_W-1:0] sl_head_q, sl_tail_q;
        logic [SLOT_CNT_W-1:0] sl_count_q;
        logic [OUT_W-1:0] outstanding_q;
        logic [PEND_W-1:0] rsp_count [SLOTS];
        logic [PEND_W-1:0] rsp_total;
        logic head_done, pop;

        function automatic logic [SLOT_W-1:0] slot_advance(input logic [SLOT_W-1:0] ptr);
            return (ptr == SLOT_W'(SLOTS-1)) ? '0 : ptr + 1'b1;
        endfunction

        initial begin
            if (!EXTERNAL_MEM)
                $error("Common_globalLsu DCACHE_ENABLE=1 requires EXTERNAL_MEM=1");
            if ((K < 1) || (K > DCACHE_BANKS) || (SLOTS < 1) || (DCACHE_LINE_BYTES <= LINE_BYTES) ||
                (DCACHE_REFILL_BYTES != LINE_BYTES) || (DCACHE_WRITE_POLICY != 0) ||
                (DCACHE_REQ_NET != 0) || (DCACHE_RSP_NET != 0))
                $error("Common_globalLsu: unsupported data-cache configuration (1..BANKS ports, line wider than the access, refill width = access width, write-through, crossbar networks)");
        end

        assign chain_rem[0] = cur_valid_q ? cur_remaining_q : '0;
        for (genvar k = 0; k < K; k++) begin : g_port
            Common_lsuCoalescer #(
                .LANES          (LANES),
                .LINE_BYTES     (LINE_BYTES),
                .DATA_ADDR      (DATA_ADDR),
                .DATA_MEM_DEPTH (DATA_MEM_DEPTH),
                .EXTERNAL_MEM   (EXTERNAL_MEM),
                .CHECK_ADDRESS_RANGE(CHECK_ADDRESS_RANGE)
            ) u_port_coalescer (
                .i_remaining       (chain_rem[k]),
                .i_req_load        (cur_q.load),
                .i_req_store       (cur_q.store),
                .i_req_size        (cur_q.size),
                .i_req_addr        (cur_q.addr),
                .o_fault_mask      (grp_fault[k]),
                .o_group_valid     (grp_valid[k]),
                .o_group_mask      (grp_mask[k]),
                .o_group_line_addr (grp_line[k])
            );
            assign chain_rem[k+1] = chain_rem[k] & ~grp_fault[k] & ~(grp_valid[k] ? grp_mask[k] : '0);
        end

        // Requests offered to the cache this cycle.
        always_comb begin
            cur_tohost = 1'b0;
            for (int lane = 0; lane < LANES; lane++)
                if (cur_remaining_q[lane] && cur_q.store && (cur_q.addr[(lane * 32) +: 32] == TOHOST_ADDR))
                    cur_tohost = cur_valid_q;
            hold = cur_tohost && !((outstanding_q == '0) && dc_drained);
            cur_fault = '0;
            for (int k = 0; k < K; k++) begin
                cur_fault |= grp_fault[k];
                dc_req_valid[k] = grp_valid[k] && !hold;
                dc_req_addr[k] = grp_line[k];
                dc_req_store[k] = cur_q.store;
                grp_lead[k] = '0;
                for (int lane = LANES - 1; lane >= 0; lane--)
                    if (grp_mask[k][lane]) grp_lead[k] = LANE_W'(lane);
                dc_req_tag[k] = {cur_slot_q, grp_lead[k]};
                grp_wline[k] = '0;
                grp_wstrb[k] = '0;
                for (int lane = 0; lane < LANES; lane++) begin
                    if (grp_mask[k][lane]) begin
                        for (int byte_idx = 0; byte_idx < 4; byte_idx++) begin
                            if (((cur_q.size == MEM_BYTE) && (byte_idx < 1)) ||
                                ((cur_q.size == MEM_HALF) && (byte_idx < 2)) ||
                                ((cur_q.size == MEM_WORD) && (byte_idx < 4))) begin
                                grp_wline[k][((int'(cur_q.addr[(lane * 32) +: LINE_OFF_W]) + byte_idx) * 8) +: 8] =
                                    cur_q.data[(lane * 32) + (byte_idx * 8) +: 8];
                                grp_wstrb[k][int'(cur_q.addr[(lane * 32) +: LINE_OFF_W]) + byte_idx] = 1'b1;
                            end
                        end
                    end
                end
            end
        end

        // What the cache accepted; the request leaves stage I when nothing remains.
        always_comb begin
            accepted_mask = '0;
            accepted_count = '0;
            for (int k = 0; k < K; k++) begin
                if (dc_req_valid[k] && dc_req_ready[k]) begin
                    accepted_mask |= grp_mask[k];
                    accepted_count += 1'b1;
                end
            end
            remaining_next = cur_remaining_q & ~cur_fault & ~accepted_mask;
            cur_done = cur_valid_q && (remaining_next == '0);
        end

        assign p_service_ready = (!cur_valid_q || cur_done) && (sl_count_q < SLOT_CNT_W'(SLOTS));
        assign accept = service_valid && p_service_ready;

        always_comb begin
            new_slot.load = service_req.load;
            new_slot.store = service_req.store;
            new_slot.size = service_req.size;
            new_slot.unsigned_load = service_req.unsigned_load;
            new_slot.meta = service_req.meta;
            for (int lane = 0; lane < LANES; lane++)
                new_slot.offs[lane*LINE_OFF_W +: LINE_OFF_W] = service_req.addr[(lane * 32) +: LINE_OFF_W];
        end

        always_comb begin
            rsp_total = '0;
            for (int s = 0; s < SLOTS; s++) rsp_count[s] = '0;
            for (int p = 0; p < K; p++) begin
                if (dc_rsp_valid[p]) begin
                    rsp_count[int'(dc_rsp_tag[p][TAG_W-1 -: SLOT_W])] += 1'b1;
                    rsp_total += 1'b1;
                end
            end
        end

        assign head_done = (sl_count_q != '0) && sl_issued_q[sl_head_q] && (sl_pend_q[sl_head_q] == '0);
        assign pop = head_done && i_rsp_ready;

        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) begin
                cur_valid_q <= 1'b0;
                cur_q <= '0;
                cur_remaining_q <= '0;
                cur_slot_q <= '0;
                sl_issued_q <= '0;
                for (int s = 0; s < SLOTS; s++) begin
                    sl_q[s] <= '0;
                    sl_pend_q[s] <= '0;
                    sl_mask_q[s] <= '0;
                    sl_fault_q[s] <= '0;
                    sl_data_q[s] <= '0;
                    sl_lead_q[s] <= '0;
                end
                sl_head_q <= '0;
                sl_tail_q <= '0;
                sl_count_q <= '0;
                outstanding_q <= '0;
            end else begin
                // Stage I: record what the cache accepted in the current slot.
                if (cur_valid_q) begin
                    cur_remaining_q <= remaining_next;
                    sl_mask_q[cur_slot_q] <= sl_mask_q[cur_slot_q] | accepted_mask;
                    sl_fault_q[cur_slot_q] <= sl_fault_q[cur_slot_q] | cur_fault;
                    for (int k = 0; k < K; k++)
                        if (dc_req_valid[k] && dc_req_ready[k])
                            for (int lane = 0; lane < LANES; lane++)
                                if (grp_mask[k][lane]) sl_lead_q[cur_slot_q][lane] <= grp_lead[k];
                    if (cur_done) begin
                        cur_valid_q <= 1'b0;
                        sl_issued_q[cur_slot_q] <= 1'b1;
                    end
                end
                // Cache responses merge their lanes into the slot.
                for (int p = 0; p < K; p++) begin
                    if (dc_rsp_valid[p]) begin
                        int s;
                        s = int'(dc_rsp_tag[p][TAG_W-1 -: SLOT_W]);
                        if (sl_q[s].load) begin
                            for (int lane = 0; lane < LANES; lane++) begin
                                if (sl_lead_q[s][lane] == dc_rsp_tag[p][LANE_W-1:0]) begin
                                    sl_data_q[s][(lane * 32) +: 32] <= extract_load(
                                        dc_rsp_data[p][((int'(sl_q[s].offs[lane*LINE_OFF_W +: LINE_OFF_W]) >> 2) * 32) +: 32],
                                        sl_q[s].offs[lane*LINE_OFF_W +: 2],
                                        sl_q[s].size,
                                        sl_q[s].unsigned_load);
                                end
                            end
                        end
                    end
                end
                for (int s = 0; s < SLOTS; s++)
                    sl_pend_q[s] <= sl_pend_q[s] - rsp_count[s] +
                        ((cur_valid_q && (s == int'(cur_slot_q))) ? accepted_count : '0);
                outstanding_q <= outstanding_q + OUT_W'(accepted_count) - OUT_W'(rsp_total);
                // Acceptance allocates the tail slot.
                if (accept) begin
                    cur_valid_q <= 1'b1;
                    cur_q <= service_req;
                    cur_remaining_q <= service_req.mask;
                    cur_slot_q <= sl_tail_q;
                    sl_q[sl_tail_q] <= new_slot;
                    sl_issued_q[sl_tail_q] <= 1'b0;
                    sl_pend_q[sl_tail_q] <= '0;
                    sl_mask_q[sl_tail_q] <= '0;
                    sl_fault_q[sl_tail_q] <= '0;
                    sl_data_q[sl_tail_q] <= '0;
                    for (int lane = 0; lane < LANES; lane++) sl_lead_q[sl_tail_q][lane] <= LANE_W'(lane);
                    sl_tail_q <= slot_advance(sl_tail_q);
                end
                if (pop) sl_head_q <= slot_advance(sl_head_q);
                sl_count_q <= sl_count_q + SLOT_CNT_W'(accept) - SLOT_CNT_W'(pop);
            end
        end

`ifndef SYNTHESIS
        always_ff @(posedge i_clk)
            if (i_rst && cur_valid_q && cur_tohost && !hold && ($countones(cur_remaining_q & ~cur_fault) != 1))
                $error("Common_globalLsu: with the data cache a host-port store must be a one-lane request");
`endif

        Common_dcache #(.TOHOST_ADDR(TOHOST_ADDR), 
            .AW(AW), .ACCESS_BYTES(LINE_BYTES), .LINE_BYTES(DCACHE_LINE_BYTES),
            .CAPACITY_BYTES(DCACHE_CAPACITY_BYTES), .WAYS(DCACHE_WAYS), .BANKS(DCACHE_BANKS),
            .BANK_MAP(DCACHE_BANK_MAP), .PORTS(K), .MSHRS(DCACHE_MSHRS), .SECONDARY(DCACHE_SECONDARY),
            .WB_DEPTH(DCACHE_WB_DEPTH), .HIT_LATENCY(DCACHE_HIT_LATENCY),
            .REFILL_LATENCY(DCACHE_REFILL_LATENCY), .REFILL_BYTES(DCACHE_REFILL_BYTES),
            .MAX_OUTSTANDING(DCACHE_MAX_OUTSTANDING), .EXT_BW_BYTES(EXT_BW_BYTES), .IREF_BYTES(IREF_BYTES),
            .TAG_W(TAG_W)
        ) u_dcache (
            .clk(i_clk), .rst_n(i_rst),
            .req_valid(dc_req_valid), .req_ready(dc_req_ready), .req_addr(dc_req_addr),
            .req_store(dc_req_store), .req_wdata(grp_wline), .req_wstrb(grp_wstrb), .req_tag(dc_req_tag),
            .rsp_valid(dc_rsp_valid), .rsp_tag(dc_rsp_tag), .rsp_data(dc_rsp_data),
            .ext_raddr(p_ext_dmem_raddr), .ext_rdata(i_ext_dmem_rdata), .ext_we(p_ext_dmem_we),
            .ext_waddr(p_ext_dmem_waddr), .ext_wdata(p_ext_dmem_wdata), .ext_wstrb(p_ext_dmem_wstrb),
            .tohost_valid(p_tohost_valid), .tohost_data(p_tohost_data), .iref_req(i_iref_req),
            .iref_ok(o_iref_ok), .drained(dc_drained));

        assign p_rsp_valid = head_done;
        assign p_rsp_mask = sl_mask_q[sl_head_q];
        assign p_rsp_fault_mask = sl_fault_q[sl_head_q];
        assign p_rsp_load = sl_q[sl_head_q].load;
        assign p_rsp_meta = sl_q[sl_head_q].meta;
        assign p_rsp_data = sl_data_q[sl_head_q];
        // Transaction outputs report the accesses the cache accepted this cycle.
        assign p_transaction_valid = accepted_count != '0;
        assign p_transaction_write = cur_q.store && (accepted_count != '0);
        assign p_transaction_mask = accepted_mask;
        assign p_transaction_meta = cur_q.meta;
        assign p_reads_issued = cur_q.load ? 8'(accepted_count) : '0;
        assign p_writes_issued = cur_q.store ? 8'(accepted_count) : '0;
        assign p_fixed_wait = 1'b0;
        assign p_idle = !cur_valid_q && (sl_count_q == '0) && dc_drained;
    end else begin : g_serial_only
        assign o_iref_ok = 1'b1;
        assign p_service_ready = 1'b0;
        assign p_idle = 1'b1;
        assign p_rsp_valid = 1'b0;
        assign p_rsp_mask = '0;
        assign p_rsp_fault_mask = '0;
        assign p_rsp_load = 1'b0;
        assign p_rsp_meta = '0;
        assign p_rsp_data = '0;
        assign p_ext_dmem_raddr = '0;
        assign p_ext_dmem_waddr = '0;
        assign p_ext_dmem_wdata = '0;
        assign p_ext_dmem_wstrb = '0;
        assign p_ext_dmem_we = 1'b0;
        assign p_transaction_valid = 1'b0;
        assign p_transaction_write = 1'b0;
        assign p_transaction_mask = '0;
        assign p_transaction_meta = '0;
        assign p_fixed_wait = 1'b0;
        assign p_tohost_valid = 1'b0;
        assign p_tohost_data = '0;
        assign p_reads_issued = '0;
        assign p_writes_issued = '0;
    end endgenerate
endmodule

/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
