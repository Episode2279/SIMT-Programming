// Memory admission unit of one partition: every memory instruction of the
// partition enters here and proceeds beat by beat through the existing partition LSU request port.
// The core admits an instruction only when its first beat can start (operands ready), so a
// waiting store does not hold other streams' loads back.
//
// Word, half and byte accesses (integer loads and stores, FLW) leave in their address cycle and
// are released once every beat's request is accepted: a load's destination is reserved by the
// core's load scoreboard on that acceptance and its response returns through the partition's
// tagged load path, so several loads of a warp may be in flight (LOADS_PER_SLICE). FSW and FSD
// start their source read in the address cycle; FSW is released when its request is accepted.
// FLD and FSD keep the unit until both 32-bit halves of a beat complete; their responses carry
// the side tag and return here. They move a register pair (FLEN 64): FSD reads the pair {rs2|1, rs2}
// (source_data, 64 bits per lane) and FLD writes {rd|1, rd} in one write of the load channel.
//
// The instruction is reported finished (finish, finish_stream, finish_pc, finish_mask, fault_mask)
// in the cycle its last beat completes, and the next instruction may be accepted in that cycle.
// When the unit is idle, an offered load (word/half/byte or FLW) of more than one beat whose first
// beat can start (cmd_offer, independent of the primary path) already drives the operand port, so
// its first beat leaves in the cycle it is accepted; an instruction never completes in its accept
// cycle.
// Sources are read only after older writers complete; the stream stays parked until that report,
// so no younger instruction of the stream can overwrite them.
//
// SSR (Gpu_partitionCore SSR=1): cmd_implicit marks a stream element command of the SSR engine (a
// synthesized FLW or SW whose address and store data the core supplies on x1/x2); it is not an
// instruction of the stream. cmd_fault makes every lane of the command fault at its address check
// (an FP load or store that names a stream register while SSR is enabled). Both are 0 otherwise.
//
// SYNC_OPERANDS (the core's integer register file reads synchronously, RF_SRAM): the operands of a cycle
// are addressed in the cycle before, so the unit reports its operand use of the next cycle (next_operands:
// it will be in its address state with an instruction's beat, with the registers next_rs1, next_rs2 and
// whether it reads rs2; next_idle: it will be idle), and an idle unit starts a load's first beat in its
// accept cycle only when the core holds that beat's operands (cmd_operands: read for an offer the core
// predicted, or none needed as the beat has no live lane); otherwise the first beat leaves one cycle after
// acceptance, as a store's does. 0: unchanged.
//
// Address check: an aligned access of a lane faults outside the memory it can address (the 2^DATA_ADDR bytes of
// main memory with EXTERNAL_MEM, otherwise DATA_MEM_DEPTH words). DSIDE 3 (the scratchpad
// organization, rtl-common/tcdm) also accepts the TCDM aperture (TCDM_BYTES at TCDM_BASE) and, for
// 32-bit word accesses only, the 256-byte DMA register window at DMA_BASE (a byte, halfword or
// FLD/FSD access to it faults), as the RVV core does. Both apertures are aligned to at least 256 bytes,
// so an aligned access of up to 8 bytes lies in one exactly when its first byte does. A DMA register
// access must also be the only lane of its request (one staging copy of the registers per partition;
// simulation assertion). Every other DSIDE keeps the check unchanged.
module Gpu_issueMem #(
    parameter int LANES=4, BEATS=1, SLICE_W=1, STREAM_W=1,
    parameter int INSN_ADDR=16, DATA_ADDR=16, DATA_MEM_DEPTH=16384,
    parameter int REG_ADDR=5, FLEN=32,
    parameter bit EXTERNAL_MEM=0,
    parameter int DSIDE=0,
    parameter logic [31:0] TCDM_BASE=32'h1000_0000,
    parameter int TCDM_BYTES=65536,
    parameter logic [31:0] DMA_BASE=32'h1100_0000,
    parameter bit SYNC_OPERANDS=0,
    localparam int SL=LANES*BEATS,
    localparam int BW=(BEATS>1)?$clog2(BEATS):1
) (
    input logic clk,rst_n,
    input logic cmd_valid,
    // cmd_offer: an offered instruction that can be admitted apart from cmd_ready and the issue
    // slot; cmd_grant: cmd_offer plus the slot. Neither depends on cmd_ready (equal to cmd_valid
    // while idle).
    input logic cmd_offer,
    input logic cmd_grant,
    input logic cmd_implicit,
    input logic cmd_fault,
    // SYNC_OPERANDS: the offered command's integer operands are read (ignored otherwise).
    input logic cmd_operands,
    output logic cmd_ready,
    input Gpu_types::gpu_decode_t cmd_dec,
    input logic [STREAM_W-1:0] cmd_stream,
    input logic [INSN_ADDR-1:0] cmd_pc,
    input logic [SL-1:0] cmd_mask,
    // Live lanes of the offered command's stream (cmd_live_mask) and of the unit's instruction
    // (live_mask, stream `stream`). They are separate inputs so that the offer selects between two
    // lane sets formed beside it instead of first selecting the stream they are read from.
    input logic [SL-1:0] cmd_live_mask,
    input logic [SL-1:0] live_mask,
    output logic busy,
    // Stream of the unit's instruction (registered; the offered command's stream is cmd_stream).
    output logic [STREAM_W-1:0] stream,
    // Finished instruction (reported in the cycle its last beat completes).
    output logic finish,
    output logic [STREAM_W-1:0] finish_stream,
    output logic [INSN_ADDR-1:0] finish_pc,
    output logic [SL-1:0] finish_mask,fault_mask,
    output logic operands_valid,
    input logic operands_ready,
    output logic [SLICE_W-1:0] operand_warp,
    output logic [REG_ADDR-1:0] rs1,rs2,rd,
    output logic load,store,mem_fp,is_double,
    output logic [LANES-1:0] active_mask,
    input logic [LANES*32-1:0] x1,x2,
    // SYNC_OPERANDS: the operand port of the next cycle.
    output logic next_operands,
    output logic next_idle,
    output logic [STREAM_W-1:0] next_stream,
    output logic [REG_ADDR-1:0] next_rs1,next_rs2,
    output logic next_rs2_read,
    output logic source_valid,
    input logic source_ready,
    input logic source_done_valid,
    output logic source_done_ready,
    input logic [LANES*FLEN-1:0] source_data,
    // req_side: the response returns to this unit (FLD/FSD halves); otherwise it takes the
    // partition's tagged load path (loads) or is a plain store acknowledgement.
    output logic req_valid,
    input logic req_ready,
    output logic req_side,
    output logic [1:0] req_size,
    output logic req_unsigned,
    output logic [LANES-1:0] req_mask,
    output logic [LANES*32-1:0] req_addr,req_data,
    input logic rsp_valid,
    output logic rsp_ready,
    input logic [LANES-1:0] rsp_fault,
    input logic [LANES*32-1:0] rsp_data,
    output logic wb_valid,
    input logic wb_ready,
    output logic [LANES-1:0] wb_mask,
    output logic [LANES*FLEN-1:0] wb_data
);
    import Gpu_types::*;
    typedef enum logic [2:0] {IDLE,ADDR,SOURCE_WAIT,REQUEST,RESPONSE,WRITE} state_t;
    state_t state_q;
    gpu_decode_t dec_q,cur_dec;
    logic [STREAM_W-1:0] stream_q;
    logic [SL-1:0] fault_base;
    logic [BW-1:0] cur_beat;
    logic offer_now,idle_start,start_done;
    logic [LANES-1:0] start_fault;
    logic [INSN_ADDR-1:0] pc_q;
    logic [BW-1:0] beat_q;
    logic [SL-1:0] mask_q,fault_q,fault_all;
    logic [LANES-1:0] beat_fault_q,done_fault;
    logic [LANES*32-1:0] addr_q,direct_addr;
    logic [LANES*64-1:0] data_q,result_q;
    logic half_q;
    logic implicit_q,force_fault_q,force_fault;
    // An implicit command runs beside the instructions of its stream, so a younger instruction can halt one of
    // its lanes while it is in flight: it keeps the live lanes it was accepted with (implicit_live_q), and its
    // request does not change while it waits. An instruction's own lanes cannot halt meanwhile (its stream is
    // parked until the unit reports it).
    logic [SL-1:0] implicit_live_q,unit_live;
    assign unit_live=implicit_q ? implicit_live_q : live_mask;
    logic [LANES-1:0] address_fault,direct_mask,live_lanes;
    // direct: the request leaves in the address cycle and the unit does not wait for a response.
    // source: FSW/FSD read their data through the store-read port.
    logic direct,source,last_beat,beat_done,instr_done,cmd_take;
    // A word/half/byte load or FLW of more than one beat may start in its accept cycle. Stores keep
    // the next cycle: the core recognizes a store to the host port from its request, and that
    // must not raise a drain hold before the store is admitted.
    assign offer_now=(!SYNC_OPERANDS || cmd_operands) && (BEATS>1) && state_q==IDLE && cmd_offer && cmd_dec.load && !cmd_dec.fp64_load;
    assign idle_start=offer_now && cmd_grant;
    assign cur_dec=offer_now ? cmd_dec : dec_q;
    assign stream=stream_q;
    assign cur_beat=offer_now ? '0 : beat_q;
    assign fault_base=offer_now ? '0 : fault_q;
    assign force_fault=offer_now ? cmd_fault : force_fault_q;
    assign busy=state_q!=IDLE;
    assign finish=instr_done;
    assign finish_stream=stream_q;
    assign finish_pc=pc_q;
    assign finish_mask=mask_q & ~fault_all & live_mask;
    assign fault_mask=fault_all;
    // An offered command starts with its first beat.
    assign operand_warp=offer_now ? SLICE_W'(int'(cmd_stream)*BEATS) : SLICE_W'(int'(stream_q)*BEATS+int'(beat_q));
    assign active_mask=offer_now ? (cmd_mask[LANES-1:0] & cmd_live_mask[LANES-1:0]) :
        (mask_q[int'(beat_q)*LANES+:LANES] & unit_live[int'(beat_q)*LANES+:LANES]);
    assign rs1=cur_dec.rs1; assign rs2=cur_dec.rs2; assign rd=cur_dec.rd;
    assign load=cur_dec.load||cur_dec.fp64_load;
    assign store=cur_dec.store||cur_dec.fp64_store;
    assign mem_fp=cur_dec.mem_fp||cur_dec.fp64_load||cur_dec.fp64_store;
    assign is_double=cur_dec.fp64_load||cur_dec.fp64_store;
    assign direct=!is_double && !(store&&mem_fp);
    assign source=store&&mem_fp;
    assign last_beat=int'(cur_beat)==BEATS-1;
    // The offer selects between two prepared conditions (an offer is made only while idle).
    assign operands_valid=offer_now ? (|(cmd_mask[LANES-1:0] & cmd_live_mask[LANES-1:0])) :
        (state_q==ADDR && (|(mask_q[int'(beat_q)*LANES+:LANES] & unit_live[int'(beat_q)*LANES+:LANES])));
    assign live_lanes=active_mask & ~address_fault;
    assign source_valid=state_q==ADDR && source && operands_valid && operands_ready && (|live_lanes);
    assign source_done_ready=state_q==SOURCE_WAIT;
    assign direct_mask=live_lanes;
    assign req_valid=direct ? ((state_q==ADDR || idle_start) && operands_valid && operands_ready && (|direct_mask)) :
        (state_q==REQUEST && (|req_mask));
    assign req_side=is_double;
    assign req_mask=direct ? direct_mask : (active_mask & ~beat_fault_q);
    assign req_size=is_double ? GPU_MEM_WORD : cur_dec.mem_size;
    assign req_unsigned=cur_dec.load_unsigned;
    assign rsp_ready=state_q==RESPONSE;
    assign wb_valid=state_q==WRITE && (|wb_mask);
    assign wb_mask=active_mask & ~beat_fault_q;
    for(genvar l=0;l<LANES;l++)begin:g_lane
        assign direct_addr[l*32+:32]=x1[l*32+:32]+cur_dec.imm;
        assign req_addr[l*32+:32]=direct ? direct_addr[l*32+:32] :
            addr_q[l*32+:32]+(half_q?32'd4:32'd0);
        assign req_data[l*32+:32]=direct ? x2[l*32+:32] : data_q[l*64+int'(half_q)*32+:32];
        assign wb_data[l*FLEN+:FLEN]=FLEN'(result_q[l*64+:64]);
    end
    // DSIDE 3: the scratchpad apertures (constant 0 otherwise).
    localparam int TCDM_OFF_W=$clog2(TCDM_BYTES);
    function automatic logic tcdm_aperture(input logic [31:0] byte_addr);
        return DSIDE==3 && (byte_addr>>TCDM_OFF_W)==(TCDM_BASE>>TCDM_OFF_W);
    endfunction
    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic dma_aperture(input logic [31:0] byte_addr);
        return DSIDE==3 && byte_addr[31:8]==DMA_BASE[31:8];
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */
    always_comb begin
        address_fault='0;
        for(int l=0;l<LANES;l++)begin
            logic [31:0] a;
            logic [63:0] last;
            a=x1[l*32+:32]+cur_dec.imm;
            last=64'(a)+(is_double?64'd7:(cur_dec.mem_size==GPU_MEM_WORD?64'd3:
                 cur_dec.mem_size==GPU_MEM_HALF?64'd1:64'd0));
            if(active_mask[l]) address_fault[l]=force_fault ||
                (is_double ? a[2:0]!='0 :
                 cur_dec.mem_size==GPU_MEM_WORD ? a[1:0]!='0 :
                 cur_dec.mem_size==GPU_MEM_HALF ? a[0] : 1'b0) ||
                ((EXTERNAL_MEM ? last>=(64'd1<<DATA_ADDR) : last>=64'(DATA_MEM_DEPTH)*4) &&
                 !tcdm_aperture(a) && !(dma_aperture(a) && !is_double && cur_dec.mem_size==GPU_MEM_WORD));
        end
    end
    // First beat done in the accept cycle (never the last beat). Kept apart from beat_done so that
    // cmd_ready and finish do not depend on the admission of this cycle.
    always_comb begin
        start_done=1'b0;start_fault='0;
        if(idle_start)begin
            if(active_mask=='0)start_done=1'b1;
            else if(operands_ready && live_lanes=='0)begin start_done=1'b1;start_fault=address_fault;end
            else if(operands_ready && req_ready)begin start_done=1'b1;start_fault=address_fault;end
        end
    end
    // Completion of the current beat, with its faulted lanes.
    always_comb begin
        beat_done=1'b0;done_fault='0;
        case(state_q)
            ADDR:if(active_mask=='0)beat_done=1'b1;
                else if(operands_ready && live_lanes=='0)begin beat_done=1'b1;done_fault=address_fault;end
                else if(direct && operands_ready && req_ready)begin beat_done=1'b1;done_fault=address_fault;end
            REQUEST:if(req_mask=='0 || (req_ready && !is_double))begin beat_done=1'b1;done_fault=beat_fault_q;end
            RESPONSE:if(rsp_valid && half_q && !load)begin beat_done=1'b1;done_fault=beat_fault_q|rsp_fault;end
            WRITE:if(wb_mask=='0 || wb_ready)begin beat_done=1'b1;done_fault=beat_fault_q;end
            default:;
        endcase
    end
    assign instr_done=beat_done && last_beat;
    assign cmd_ready=state_q==IDLE || instr_done;
    assign cmd_take=cmd_valid && cmd_ready;
    // The next cycle's operand port (the state, instruction and beat after this edge, as the process below forms
    // them): an accepted command and a beat that follows start in the address state, which an FSW, FLD or
    // FSD beat leaves once its address is taken; the port is used only by a beat with live lanes (operands_valid;
    // lanes that are live now, as a lane never becomes live again).
    /* verilator lint_off UNUSEDSIGNAL */
    gpu_decode_t next_dec;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [BW-1:0] next_beat;
    logic [SL-1:0] next_lanes;
    assign next_dec=cmd_take ? cmd_dec : dec_q;
    assign next_beat=cmd_take ? (start_done ? BW'(1) : '0) : ((beat_done && !last_beat) ? beat_q+BW'(1) : beat_q);
    assign next_lanes=cmd_take ? (cmd_mask & cmd_live_mask) : (mask_q & unit_live);
    assign next_operands=!(cmd_take ? cmd_implicit : implicit_q) && (|next_lanes[int'(next_beat)*LANES+:LANES]) &&
        (cmd_take || (beat_done && !last_beat) ||
         (!beat_done && state_q==ADDR && !(!direct && operands_valid && operands_ready && (source ? source_ready : 1'b1))));
    assign next_idle=!cmd_take && (state_q==IDLE || (beat_done && last_beat));
    assign next_stream=cmd_take ? cmd_stream : stream_q;
    assign next_rs1=next_dec.rs1;
    assign next_rs2=next_dec.rs2;
    assign next_rs2_read=next_dec.store && !next_dec.mem_fp;
    always_comb begin
        fault_all=fault_base;
        fault_all[int'(cur_beat)*LANES+:LANES]=(offer_now ? start_fault : done_fault) & active_mask;
    end
    always_ff @(posedge clk or negedge rst_n)begin
        if(!rst_n)begin
            state_q<=IDLE;dec_q<='0;stream_q<='0;pc_q<='0;mask_q<='0;fault_q<='0;
            beat_q<='0;beat_fault_q<='0;addr_q<='0;data_q<='0;result_q<='0;half_q<=0;
            implicit_q<=1'b0;force_fault_q<=1'b0;implicit_live_q<='0;
        end else begin
            if(beat_done)begin
                fault_q<=fault_all;
                if(!last_beat)begin beat_q<=beat_q+BW'(1);state_q<=ADDR;end
                else state_q<=IDLE;
            end else case(state_q)
                ADDR:if(!direct && operands_valid && operands_ready && (source ? source_ready : 1'b1))begin
                    for(int l=0;l<LANES;l++)begin
                        addr_q[l*32+:32]<=x1[l*32+:32]+dec_q.imm;
                        data_q[l*64+:64]<='0;
                    end
                    beat_fault_q<=address_fault;result_q<='0;half_q<=0;
                    state_q<=source ? SOURCE_WAIT : REQUEST;
                end
                SOURCE_WAIT:if(source_done_valid)begin
                    for(int l=0;l<LANES;l++)data_q[l*64+:64]<=64'(source_data[l*FLEN+:FLEN]);
                    state_q<=REQUEST;
                end
                REQUEST:if(req_ready)state_q<=RESPONSE;   // FLD/FSD (FSW completes above)
                RESPONSE:if(rsp_valid)begin
                    beat_fault_q<=beat_fault_q|rsp_fault;
                    if(load)for(int l=0;l<LANES;l++)result_q[l*64+int'(half_q)*32+:32]<=rsp_data[l*32+:32];
                    if(!half_q)begin half_q<=1;state_q<=REQUEST;end
                    else state_q<=WRITE;               // FLD (FSD completes above)
                end
                default:;
            endcase
            if(cmd_take)begin
                dec_q<=cmd_dec;stream_q<=cmd_stream;pc_q<=cmd_pc;mask_q<=cmd_mask;state_q<=ADDR;
                implicit_q<=cmd_implicit;force_fault_q<=cmd_fault;implicit_live_q<=cmd_live_mask;
                // A first beat done in the accept cycle (idle_start) moves on to the second beat.
                fault_q<=start_done ? fault_all : '0;
                beat_q<=start_done ? BW'(1) : '0;
            end
        end
    end
`ifndef SYNTHESIS
    logic held_request;
    logic [LANES-1:0] held_mask;
    logic [LANES*32-1:0] held_addr,held_data;
    always_ff @(posedge clk or negedge rst_n)begin
        if(!rst_n)begin held_request<=0;held_mask<='0;held_addr<='0;held_data<='0;end
        else begin
            // A load's data field is not part of its request (no consumer reads it): it is the register that
            // the load's immediate bits name and may be written meanwhile by an older load of the warp.
            if(held_request)assert(req_valid&&req_mask==held_mask&&req_addr==held_addr&&(!store||req_data==held_data))
                else $fatal(1,"GPU side memory request changed under backpressure (valid %b implicit %b mask %h/%h addr %h/%h data %h/%h)",
                    req_valid,implicit_q,req_mask,held_mask,req_addr,held_addr,req_data,held_data);
            held_request<=req_valid&&!req_ready;
            held_mask<=req_mask;held_addr<=req_addr;held_data<=req_data;
        end
    end
    always_ff @(posedge clk)if(rst_n)begin
        if(cmd_valid&&cmd_ready)assert(cmd_dec.legal&&(cmd_dec.load||cmd_dec.store||
            cmd_dec.fp64_load||cmd_dec.fp64_store))else $fatal(1,"GPU issue memory: invalid command");
        if(rsp_valid)assert(state_q==RESPONSE)else $fatal(1,"GPU issue memory: unexpected response");
        if(req_valid)assert(state_q==ADDR||state_q==REQUEST||idle_start)else $fatal(1,"GPU issue memory: request outside a beat");
        if(idle_start)assert(!instr_done)else $fatal(1,"GPU issue memory: instruction completed in its accept cycle");
        if(state_q==IDLE)assert(cmd_valid==cmd_grant)else $fatal(1,"GPU issue memory: grant differs from admission while idle");
        if(cmd_valid&&cmd_ready&&finish&&!cmd_implicit&&!implicit_q)assert(cmd_stream!=stream_q)
            else $fatal(1,"GPU issue memory: stream admitted before its previous instruction was reported");
        // DSIDE 3: the partition has one staging copy of the DMA registers; a register access is one lane.
        if(req_valid)for(int l=0;l<LANES;l++)
            if(req_mask[l]&&dma_aperture(req_addr[l*32+:32]))assert($countones(req_mask)==1)
                else $fatal(1,"GPU issue memory: DMA register access with more than one lane (mask %b addr %h)",
                    req_mask,req_addr);
    end
`endif
endmodule
