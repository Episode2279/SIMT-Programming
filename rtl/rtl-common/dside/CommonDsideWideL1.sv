/* verilator lint_off DECLFILENAME */
// Independent wide request sources, fixed source-to-port groups, and ordered completion per source.
// K*W = SRC*LANES*4. Narrow ports split a source; wide ports stitch neighbouring sources.
// BACKEND selects what the K ports reach:
//   0: the shared data cache (Common_dcache);
//   1: the scratchpad fabric (Common_tcdmFabric: TCDM, DMA, external-memory model), with one 32-bit
//      word requester per port (K = SRC*LANES, W = 4): each source owns LANES requesters, which form
//      its DMA register port group and, with PER_SOURCE, its private region. A load port access is
//      answered on the fabric's one-cycle channel (TCDM, DMA register) or its external channel;
//      the requester tag is the port's member mask and slot. Stores complete when granted (no
//      response). Lanes outside the TCDM and DMA apertures and the 2^AW external memory fault.
//      core_idle excludes the DMA; idle and the host store wait for it.
// MEASURE_ENABLE: measure and measure_set carry this layer's counter set (dside_wide,
// rtl-common/measure/counter_sets.hpp) with either backend; with BACKEND = 1, measure_fabric and
// measure_fabric_set forward the fabric's (tcdm). 0 and set 0 without MEASURE_ENABLE (measure_fabric: also
// with BACKEND = 0).
module Common_dsideWideL1 #(
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    parameter int SRC=1, LANES=8, K=1, W=32, META_W=1, AW=16, SLOTS=16,
    parameter int CAPACITY_BYTES=65536, LINE_BYTES=64, WAYS=8, BANKS=8, BANK_MAP=0,
    parameter int MSHRS=8, SECONDARY=4, WB_DEPTH=8, HIT_LATENCY=1,
    // MAX_OUTSTANDING: BACKEND = 0 the backing's refills in flight; BACKEND = 1 the DMA's burst reads in flight
    // (the external memory takes the sources' word reads without a request cap: SLOTS * LANES per source).
    parameter int REFILL_LATENCY=50, MAX_OUTSTANDING=8,
    // External bandwidth limit of the external-memory model of either backend (0: none).
    parameter int EXT_BW_BYTES=0,
    // Instruction refill beat sharing the read budget of that model (0: no instruction client).
    parameter int IREF_BYTES=0,
    // BACKEND = 1 only: the scratchpad fabric (external latency and the DMA's reads in flight as above).
    parameter int BACKEND=0,
    parameter logic [31:0] TCDM_BASE=32'h1000_0000,
    parameter int TCDM_BYTES=65536, TCDM_BANKS=16,
    parameter bit PER_SOURCE=1'b0, DMA_BROADCAST=1'b0,
    parameter logic [31:0] DMA_BASE=32'h1100_0000,
    parameter int DMA_QUEUE=4, DMA_BURST=8, DMA_FIFO=8, DMA_CONC=1,
    parameter bit MEASURE_ENABLE=1'b0,
    localparam int OFF=$clog2(W), CAW=AW-OFF,
    localparam int SW=(SLOTS>1)?$clog2(SLOTS):1,
    localparam int CW=$clog2(SLOTS+1), PW=$clog2(LANES+K+1),
    localparam int RW=(SRC>1)?$clog2(SRC):1,
    localparam int TAG_W=SRC*(LANES+SW),
    localparam int PAW=(BACKEND==1 ? 32 : AW)-OFF,          // port (chunk) address width
    localparam int XB=(BACKEND==1) ? K*W : W,               // external beat bytes
    localparam int XAW=AW-$clog2(XB),                       // external beat address width
    localparam int NRSP=K+((BACKEND==1) ? 1 : 0),           // response channels
    localparam int EVW=$clog2(K+1)
) (
    input logic clk, rst_n,
    input logic [SRC-1:0] req_valid, req_load, req_store, req_unsigned,
    output logic [SRC-1:0] req_ready,
    input logic [SRC-1:0][1:0] req_size,
    input logic [SRC-1:0][LANES-1:0] req_mask,
    input logic [SRC-1:0][LANES*32-1:0] req_addr, req_data,
    input logic [SRC-1:0][META_W-1:0] req_meta,
    output logic [SRC-1:0] rsp_valid, rsp_load,
    input logic [SRC-1:0] rsp_ready,
    output logic [SRC-1:0][LANES-1:0] rsp_mask, rsp_fault,
    output logic [SRC-1:0][LANES*32-1:0] rsp_data,
    output logic [SRC-1:0][META_W-1:0] rsp_meta,
    output logic [XAW-1:0] ext_raddr, ext_waddr,
    input logic [XB*8-1:0] ext_rdata,
    output logic ext_we,
    output logic [XB*8-1:0] ext_wdata,
    output logic [XB-1:0] ext_wstrb,
    output logic tohost_valid, idle,
    output logic [31:0] tohost_data, queue_count,
    // Main-memory read budget of the instruction cache's refills (the external-memory model).
    input logic iref_req,
    output logic iref_ok,
    output logic [K-1:0] ev_access, ev_refused, ev_store,
    output logic [SRC-1:0][LANES-1:0] ev_mask,
    // Core side drained: no current request and no completion slot in use (BACKEND = 1: and no
    // external load of the sources in flight, independent of the DMA; BACKEND = 0: equals idle).
    output logic core_idle,
    // Completion slots in use per source: its accepted requests whose response was not taken yet. The
    // current request holds a slot, and an access answered later (BACKEND = 1: an external load) keeps
    // its request's slot until it returns, so 0 means the source is drained (independent of the DMA).
    output logic [SRC-1:0][CW-1:0] src_count,
    // BACKEND = 1: DMA state and the fabric's events of this cycle (Common_tcdmFabric); zero otherwise.
    output logic dma_busy, dma_error,
    output logic [EVW-1:0] ev_tcdm_grant, ev_tcdm_refused, ev_l2_core,
    output logic [1:0] ev_dma_beats,
    output logic [EVW-1:0] ev_dma_refused,
    // BACKEND = 1: word loads and stores the fabric accepted this cycle (any aperture; the lanes of one
    // word merged into one access count once); zero otherwise.
    output logic [EVW-1:0] ev_loads, ev_stores,
    // Counters (see MEASURE_ENABLE above).
    output logic [255:0] measure,
    output logic [7:0] measure_set,
    output logic [255:0] measure_fabric,
    output logic [7:0] measure_fabric_set
);
    typedef struct packed {
        logic load, store, uns;
        logic [1:0] size;
        logic [META_W-1:0] meta;
        logic [LANES*32-1:0] addr, data;
    } request_t;
    request_t cur [SRC], slot [SRC][SLOTS];
    logic [SRC-1:0] active, accept, done, pop, host;
    logic [SRC-1:0][LANES-1:0] host_lanes;
    logic ordinary_pending;
    logic [RW-1:0] host_source;
    logic [SRC-1:0][LANES-1:0] remaining, faults, taken, left;
    logic [SRC-1:0][SW-1:0] ex;
    logic [SRC-1:0][LANES-1:0] eligible;
    logic [SRC-1:0][SW-1:0] cur_slot, head, tail;
    logic [SRC-1:0][CW-1:0] count;
    logic [SLOTS-1:0] issued [SRC];
    logic [LANES-1:0] masks [SRC][SLOTS], bad [SRC][SLOTS];
    logic [LANES*32-1:0] data [SRC][SLOTS];
    // Answered accesses of a slot: issued and returned so far, modulo 2^PW (each counter only counts up,
    // so this cycle's returns never meet this cycle's issues in one adder); the slot is complete when they
    // are equal (no answered access pending). A slot is reused only after it was complete, so the counters
    // need no clearing when a request takes the slot.
    logic [PW-1:0] sent [SRC][SLOTS], back [SRC][SLOTS], returned [SRC][SLOTS];
    logic [SLOTS-1:0] complete [SRC];
    logic [SRC-1:0][PW-1:0] issued_count;
    logic [SRC-1:0][K-1:0] answered;    // ports carrying an answered access of the source
    logic [K-1:0][RW-1:0] rr, leader;
    logic [K-1:0] cv, cr, cs;
    logic [K-1:0][PAW-1:0] ca;
    logic [K-1:0][W*8-1:0] cd;
    logic [K-1:0][W-1:0] cb;
    logic [K-1:0][TAG_W-1:0] ct;
    // Response channels: the K ports (BACKEND = 1: the one-cycle channels), then the external channel.
    logic [NRSP-1:0] rv;
    logic [NRSP-1:0][W*8-1:0] rd;
    logic [NRSP-1:0][TAG_W-1:0] rt;
    logic [K-1:0][SRC-1:0][LANES-1:0] members;
    logic drained, traffic, core_quiet, backend_core_idle;

    always_comb
        for (int s=0;s<SRC;s++)
            for (int q=0;q<SLOTS;q++) complete[s][q]=sent[s][q]==back[s][q];

    function automatic logic [SW-1:0] next_slot(input logic [SW-1:0] p);
        return p==SW'(SLOTS-1) ? '0 : p+1'b1;
    endfunction
    function automatic logic [31:0] extract(input logic [31:0] word_data,
                                            input logic [1:0] offset, size, input logic uns);
        logic [31:0] shifted;
        shifted=word_data >> (8*int'(offset));
        case (size)
            0: return uns ? {24'd0,shifted[7:0]} : {{24{shifted[7]}},shifted[7:0]};
            1: return uns ? {16'd0,shifted[15:0]} : {{16{shifted[15]}},shifted[15:0]};
            default: return word_data;
        endcase
    endfunction
    initial begin
        if (SRC<1 || LANES<1 || SLOTS<1 || K<1 || (BACKEND==0 && K>BANKS) || W<4 || (W&(W-1))!=0 ||
            K*W!=SRC*LANES*4 || (K>=SRC ? K%SRC!=0 : SRC%K!=0))
            $fatal(1,"Common_dsideWideL1: invalid source/port organization");
        if (BACKEND!=0 && (BACKEND!=1 || W!=4 || K!=SRC*LANES))
            $fatal(1,"Common_dsideWideL1: BACKEND 1 (scratchpad fabric) needs K = SRC*LANES word ports (W = 4)");
    end

    // Validate every active lane before coalescing; faults consume no bank access.
    for (genvar s=0;s<SRC;s++) begin : g_fault
        if (BACKEND==0) begin : g_cache
            Common_lsuCoalescer #(.LANES(LANES),.LINE_BYTES(W),.DATA_ADDR(AW),
                .DATA_MEM_DEPTH(1),.EXTERNAL_MEM(1),.CHECK_ADDRESS_RANGE(0)) check_lane (
                .i_remaining(active[s]?remaining[s]:'0),.i_req_load(cur[s].load),
                .i_req_store(cur[s].store),.i_req_size(cur[s].size),.i_req_addr(cur[s].addr),
                .o_fault_mask(faults[s]),.o_group_valid(),.o_group_mask(),.o_group_line_addr());
        end else begin : g_fabric
            // Alignment and direction as above; the address range is the three apertures.
            logic [LANES-1:0] lane_fault, range_fault;
            Common_lsuCoalescer #(.LANES(LANES),.LINE_BYTES(W),.DATA_ADDR(32),
                .DATA_MEM_DEPTH(1),.EXTERNAL_MEM(1),.CHECK_ADDRESS_RANGE(0)) check_lane (
                .i_remaining(active[s]?remaining[s]:'0),.i_req_load(cur[s].load),
                .i_req_store(cur[s].store),.i_req_size(cur[s].size),.i_req_addr(cur[s].addr),
                .o_fault_mask(lane_fault),.o_group_valid(),.o_group_mask(),.o_group_line_addr());
            for (genvar l=0;l<LANES;l++) begin : g_lane
                logic [31:0] a;
                assign a=cur[s].addr[32*l+:32];
                assign range_fault[l]=active[s] && remaining[s][l] &&
                    (a>>$clog2(TCDM_BYTES))!=(TCDM_BASE>>$clog2(TCDM_BYTES)) && a[31:8]!=DMA_BASE[31:8] &&
                    AW<32 && (64'(a)>>AW)!=64'd0;
            end
            assign faults[s]=lane_fault|range_fault;
        end
    end

    // Host stores are a completion boundary. Issue ordinary lanes first, even when they
    // share a source request with host lanes, then drain and grant one host source at a time.
    always_comb begin
        host='0; host_lanes='0; host_source='0;
        traffic=1'b0; ordinary_pending=1'b0;
        for (int s=0;s<SRC;s++) begin
            for (int l=0;l<LANES;l++)
                if (active[s] && remaining[s][l] && !faults[s][l] && cur[s].store &&
                    cur[s].addr[32*l+:32]==TOHOST_ADDR) host_lanes[s][l]=1'b1;
            host[s]=|host_lanes[s];
            ordinary_pending |= active[s] && (remaining[s]&~faults[s]&~host_lanes[s])!='0;
            traffic |= ~complete[s]!='0;
        end
        for (int s=SRC-1;s>=0;s--) if (host[s]) host_source=RW'(s);
    end

    // Same-word merging, computed for all ports in parallel (no chain over the ports). A port serves its
    // group: one source with K/SRC ports (K >= SRC) or SRC/K sources sharing one port (K < SRC). A lane
    // leads its word when no lower eligible lane of its source addresses the same word; the leaders take
    // their source's ports in lane order (the j-th leader port j of the source), leaders beyond the
    // source's ports wait. With K < SRC the first source of the group in round-robin order from rr[p]
    // with an eligible lane leads with its lowest lane. Every eligible lane of the group with the
    // leader's direction and word joins its access: a load returns the word to all of them, a store
    // carries their bytes (on overlap the higher source, then the higher lane wins). A lane joins at most
    // one access per cycle, so it cannot issue twice.
    localparam int LW=$clog2(LANES+1);
    logic [SRC-1:0][LANES-1:0] first;
    logic [SRC-1:0][LANES-1:0][LW-1:0] rank;
    logic [SRC-1:0][LANES-1:0][SRC-1:0][LANES-1:0] joins;   // lanes that join an access led by the lane
    logic [SRC-1:0][LANES-1:0][W-1:0] lane_strb, keep, word_strb;
    logic [SRC-1:0][LANES-1:0][W*8-1:0] lane_data, word_data;
    logic [K-1:0][SRC-1:0][LANES-1:0] lead;
    function automatic bit grouped(input int s, input int t);
        return (K>=SRC) ? s==t : s/(SRC/K)==t/(SRC/K);
    endfunction
    function automatic bit owned(input int p, input int s);
        return (K>=SRC) ? s==p/(K/SRC) : s/(SRC/K)==p;
    endfunction
    // Source s comes before source t in the round-robin order that starts at source r.
    function automatic logic precedes(input int s, input int t, input logic [RW-1:0] r);
        return ((s>=int'(r))==(t>=int'(r))) ? s<t : s>=int'(r);
    endfunction
    // Population count as a balanced adder tree (lane ranks, accesses issued and returned per source).
    localparam int NV=(LANES>NRSP) ? LANES : NRSP;
    function automatic logic [PW-1:0] ones(input logic [NV-1:0] v);
        logic [NV-1:0][PW-1:0] sum;
        for (int i=0;i<NV;i++) sum[i]=PW'(v[i]);
        for (int d=1;d<NV;d*=2)
            for (int i=0;i+d<NV;i+=2*d) sum[i]=sum[i]+sum[i+d];
        return sum[0];
    endfunction
    always_comb begin
        for (int s=0;s<SRC;s++) begin
            eligible[s]=active[s] ? remaining[s]&~faults[s] : '0;
            if (ordinary_pending || traffic || !drained || s!=int'(host_source))
                eligible[s] &= ~host_lanes[s];
        end
        joins='0; lane_strb='0; lane_data='0;
        for (int s=0;s<SRC;s++)
            for (int l=0;l<LANES;l++) begin
                for (int b=0;b<4;b++)
                    if ((cur[s].size==0 && b<1)||(cur[s].size==1 && b<2)||cur[s].size==2) begin
                        lane_data[s][l][(int'(cur[s].addr[32*l+:OFF])+b)*8+:8]=cur[s].data[32*l+8*b+:8];
                        lane_strb[s][l][int'(cur[s].addr[32*l+:OFF])+b]=1'b1;
                    end
                for (int t=0;t<SRC;t++)
                    if (grouped(s,t))
                        for (int m=0;m<LANES;m++)
                            joins[s][l][t][m]=eligible[t][m] && ((s==t && l==m) ||
                                ((s==t || cur[s].store==cur[t].store) &&
                                 cur[s].addr[32*l+OFF+:PAW]==cur[t].addr[32*m+OFF+:PAW]));
            end
        for (int s=0;s<SRC;s++)
            for (int l=0;l<LANES;l++) begin
                first[s][l]=eligible[s][l];
                for (int i=0;i<l;i++) if (joins[s][l][s][i]) first[s][l]=1'b0;
            end
        for (int s=0;s<SRC;s++)
            for (int l=0;l<LANES;l++) begin
                logic [LANES-1:0] below;
                below=(LANES'(1)<<l)-LANES'(1);
                rank[s][l]=LW'(ones(NV'(first[s] & below)));
            end
        // A lane's bytes that no later lane of its access overwrites; the merged strobes and data of the
        // access a lane leads.
        for (int s=0;s<SRC;s++)
            for (int l=0;l<LANES;l++) begin
                keep[s][l]=lane_strb[s][l];
                for (int t=0;t<SRC;t++)
                    for (int m=0;m<LANES;m++)
                        if (t>s || (t==s && m>l)) keep[s][l] &= ~({W{joins[s][l][t][m]}} & lane_strb[t][m]);
            end
        word_strb='0; word_data='0;
        for (int s=0;s<SRC;s++)
            for (int l=0;l<LANES;l++)
                for (int t=0;t<SRC;t++)
                    for (int m=0;m<LANES;m++)
                        for (int y=0;y<W;y++) begin
                            word_strb[s][l][y] |= joins[s][l][t][m] && lane_strb[t][m][y];
                            word_data[s][l][8*y+:8] |= {8{joins[s][l][t][m] && keep[t][m][y]}} &
                                lane_data[t][m][8*y+:8];
                        end
        lead='0; cv='0; cs='0; ca='0; cd='0; cb='0; ct='0; members='0; leader='0;
        for (int p=0;p<K;p++) begin
            int j;
            logic [SRC-1:0] has;
            j=(K>=SRC) ? p%(K/SRC) : 0;
            has='0;
            for (int s=0;s<SRC;s++)
                for (int l=0;l<LANES;l++)
                    if (owned(p,s) && first[s][l] && int'(rank[s][l])==j) has[s]=1'b1;
            for (int s=0;s<SRC;s++)
                if (owned(p,s))
                    for (int l=0;l<LANES;l++) begin
                        lead[p][s][l]=first[s][l] && int'(rank[s][l])==j;
                        for (int t=0;t<SRC;t++)
                            if (t!=s && owned(p,t) && has[t] && precedes(t,s,rr[p])) lead[p][s][l]=1'b0;
                    end
            for (int s=0;s<SRC;s++) begin
                ct[p][s*(LANES+SW)+LANES+:SW]=cur_slot[s];
                for (int l=0;l<LANES;l++) begin
                    cv[p] |= lead[p][s][l];
                    cs[p] |= lead[p][s][l] && cur[s].store;
                    ca[p] |= {PAW{lead[p][s][l]}} & cur[s].addr[32*l+OFF+:PAW];
                    leader[p] |= {RW{lead[p][s][l]}} & RW'(s);
                    cd[p] |= {W*8{lead[p][s][l]}} & word_data[s][l];
                    cb[p] |= {W{lead[p][s][l]}} & word_strb[s][l];
                    members[p] |= {SRC*LANES{lead[p][s][l]}} & joins[s][l];
                end
            end
            for (int s=0;s<SRC;s++)
                for (int l=0;l<LANES;l++) ct[p][s*(LANES+SW)+l]=members[p][s][l];
        end
    end
    logic [NV-1:0] ret_hit;
    always_comb begin
        taken='0; answered='0; ret_hit='0;
        ev_access=cv&cr; ev_refused=cv&~cr; ev_store=cs&ev_access;
        for (int p=0;p<K;p++) if (ev_access[p])
            for (int s=0;s<SRC;s++) begin
                taken[s] |= members[p][s];
                // A scratchpad-fabric store completes at its grant; every other access is answered.
                answered[s][p]=members[p][s]!='0 && (BACKEND==0 || !cs[p]);
            end
        for (int s=0;s<SRC;s++) issued_count[s]=ones(NV'(answered[s]));
        ev_mask=taken;
        for (int s=0;s<SRC;s++) begin
            left[s]=remaining[s]&~faults[s]&~taken[s];
            done[s]=active[s] && left[s]=='0;
            req_ready[s]=(!active[s]||done[s]) && count[s]<CW'(SLOTS);
            accept[s]=req_valid[s]&&req_ready[s];
            // A source exposes only its oldest slot.
            ex[s]=head[s];
            rsp_valid[s]=count[s]!='0 && issued[s][ex[s]] && complete[s][ex[s]];
            rsp_mask[s]=masks[s][ex[s]];
            rsp_fault[s]=bad[s][ex[s]];
            rsp_load[s]=slot[s][ex[s]].load;
            rsp_meta[s]=slot[s][ex[s]].meta;
            rsp_data[s]=data[s][ex[s]];
            // Accesses of each slot returned this cycle (one per response channel at most).
            for (int q=0;q<SLOTS;q++) begin
                ret_hit='0;
                for (int p=0;p<NRSP;p++)
                    ret_hit[p]=rv[p] && rt[p][s*(LANES+SW)+:LANES]!='0 && int'(rt[p][s*(LANES+SW)+LANES+:SW])==q;
                returned[s][q]=ones(ret_hit);
            end
        end
        queue_count=0;
        for (int s=0;s<SRC;s++) queue_count+=32'(count[s]);
        idle=active=='0 && queue_count==0 && drained;
        core_quiet=1'b1;
        for (int s=0;s<SRC;s++)
            if (active[s] || count[s]!='0) core_quiet=1'b0;
    end
    assign core_idle=core_quiet && backend_core_idle;
    assign src_count=count;
    // Keep readiness feedback out of the combinational block producing response valid.
    assign pop=rsp_valid&rsp_ready;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active<='0; remaining<='0; cur_slot<='0; head<='0; tail<='0; count<='0; rr<='0;
            for (int s=0;s<SRC;s++) begin
                cur[s]<='0; issued[s]<='0;
                for (int q=0;q<SLOTS;q++) begin
                    slot[s][q]<='0; masks[s][q]<='0; bad[s][q]<='0; data[s][q]<='0; sent[s][q]<='0; back[s][q]<='0;
                end
            end
        end else begin
            for (int p=0;p<K;p++) if (ev_access[p]) rr[p]<=RW'((int'(leader[p])+1)%SRC);
            for (int s=0;s<SRC;s++) begin
                for (int q=0;q<SLOTS;q++) begin
                    back[s][q]<=back[s][q]+returned[s][q];
                    if (active[s] && q==int'(cur_slot[s])) sent[s][q]<=sent[s][q]+issued_count[s];
                end
                if (active[s]) begin
                    remaining[s]<=left[s];
                    masks[s][cur_slot[s]]<=masks[s][cur_slot[s]]|taken[s];
                    bad[s][cur_slot[s]]<=bad[s][cur_slot[s]]|faults[s];
                    if (done[s]) begin active[s]<=0; issued[s][cur_slot[s]]<=1; end
                end
                for (int p=0;p<NRSP;p++) if (rv[p]) begin
                    int q;
                    q=int'(rt[p][s*(LANES+SW)+LANES+:SW]);
                    for (int l=0;l<LANES;l++)
                        if (rt[p][s*(LANES+SW)+l] && slot[s][q].load)
                            data[s][q][32*l+:32]<=extract(
                                rd[p][(int'(slot[s][q].addr[32*l+:OFF])>>2)*32+:32],
                                slot[s][q].addr[32*l+:2],slot[s][q].size,slot[s][q].uns);
                end
                if (accept[s]) begin
                    active[s]<=1; remaining[s]<=req_mask[s]; cur_slot[s]<=tail[s];
                    cur[s]<='{req_load[s],req_store[s],req_unsigned[s],req_size[s],req_meta[s],req_addr[s],req_data[s]};
                    slot[s][tail[s]]<='{req_load[s],req_store[s],req_unsigned[s],req_size[s],req_meta[s],req_addr[s],req_data[s]};
                    issued[s][tail[s]]<=0; masks[s][tail[s]]<='0;
                    bad[s][tail[s]]<='0; data[s][tail[s]]<='0; tail[s]<=next_slot(tail[s]);
                end
                if (pop[s]) head[s]<=next_slot(head[s]);
                count[s]<=count[s]+CW'(accept[s])-CW'(pop[s]);
            end
        end
    end
    if (BACKEND==0) begin : g_cache
        Common_dcache #(.TOHOST_ADDR(TOHOST_ADDR), .AW(CAW),.ACCESS_BYTES(W),.LINE_BYTES(LINE_BYTES),.CAPACITY_BYTES(CAPACITY_BYTES),
            .WAYS(WAYS),.BANKS(BANKS),.BANK_MAP(BANK_MAP),.PORTS(K),.MSHRS(MSHRS),.SECONDARY(SECONDARY),
            .WB_DEPTH(WB_DEPTH),.HIT_LATENCY(HIT_LATENCY),.REFILL_LATENCY(REFILL_LATENCY),.REFILL_BYTES(W),
            .MAX_OUTSTANDING(MAX_OUTSTANDING),.EXT_BW_BYTES(EXT_BW_BYTES),.IREF_BYTES(IREF_BYTES),.TAG_W(TAG_W)) u_cache (
            .clk,.rst_n,.req_valid(cv),.req_ready(cr),.req_addr(ca),.req_store(cs),.req_wdata(cd),.req_wstrb(cb),
            .req_tag(ct),.rsp_valid(rv),.rsp_tag(rt),.rsp_data(rd),.ext_raddr,.ext_rdata,.ext_we,.ext_waddr,
            .ext_wdata,.ext_wstrb,.tohost_valid,.tohost_data,.iref_req,.iref_ok,.drained);
        assign backend_core_idle=drained;
        assign dma_busy=1'b0;
        assign dma_error=1'b0;
        assign ev_tcdm_grant='0;
        assign ev_tcdm_refused='0;
        assign ev_l2_core='0;
        assign ev_dma_beats='0;
        assign ev_dma_refused='0;
        assign ev_loads='0;
        assign ev_stores='0;
        assign measure_fabric='0;
        assign measure_fabric_set='0;
    end else begin : g_fabric
        // Port p is word requester p of source p / LANES; its tag is that source's member mask and slot.
        localparam int XTW=LANES+SW;
        localparam int RQW=(K>1) ? $clog2(K) : 1;
        logic [K-1:0][31:0] rq_addr;
        logic [K-1:0][XTW-1:0] rq_tag, r1_tag;
        logic [K-1:0] r1_valid;
        logic [K-1:0][31:0] r1_data;
        logic rx_valid;
        logic [RQW-1:0] rx_rq;
        logic [XTW-1:0] rx_tag;
        logic [31:0] rx_data;
        always_comb begin
            for (int p=0;p<K;p++) begin
                rq_addr[p]=32'(ca[p])<<OFF;
                rq_tag[p]=ct[p][(p/LANES)*XTW+:XTW];
                rv[p]=r1_valid[p];
                rt[p]='0;
                rt[p][(p/LANES)*XTW+:XTW]=r1_tag[p];
                rd[p]=r1_data[p];
            end
            rv[K]=rx_valid;
            rt[K]='0;
            rt[K][(int'(rx_rq)/LANES)*XTW+:XTW]=rx_tag;
            rd[K]=rx_data;
        end
        Common_tcdmFabric #(.TOHOST_ADDR(TOHOST_ADDR), .NRQ(K),.REG_STRIDE(LANES),.REGIONS(PER_SOURCE ? SRC : 1),.RQ_PER_REGION(LANES),
            .XTAG_W(XTW),.SRC_LOADS(SLOTS*LANES),.AW(AW),.BEAT_BYTES(XB),.TCDM_BASE(TCDM_BASE),
            .TCDM_BYTES(TCDM_BYTES),.BANKS(TCDM_BANKS),.DMA_BROADCAST(DMA_BROADCAST),.DMA_BASE(DMA_BASE),
            .DMA_QUEUE(DMA_QUEUE),.DMA_BURST(DMA_BURST),.DMA_FIFO(DMA_FIFO),.DMA_CONC(DMA_CONC),
            .L2_LATENCY(REFILL_LATENCY),.DMA_OUTSTANDING(MAX_OUTSTANDING),.EXT_BW_BYTES(EXT_BW_BYTES),
            .IREF_BYTES(IREF_BYTES),.MEASURE_ENABLE(MEASURE_ENABLE)) u_fabric (
            .clk,.rst_n,.rq_valid(cv),.rq_ready(cr),.rq_we(cs),.rq_addr,.rq_wdata(cd),.rq_wstrb(cb),.rq_tag,
            .r1_valid,.r1_tag,.r1_data,.rx_valid,.rx_rq,.rx_tag,.rx_data,
            .ext_raddr,.ext_rdata,.ext_we,.ext_waddr,.ext_wdata,.ext_wstrb,.tohost_valid,.tohost_data,
            .iref_req,.iref_ok,.idle(drained),.core_idle(backend_core_idle),.dma_busy,.dma_error,
            .ev_tcdm_grant,.ev_tcdm_refused,.ev_loads,.ev_stores,
            .ev_dma_beats,.ev_l2_core,.ev_dma_refused,.measure(measure_fabric),.measure_set(measure_fabric_set));
    end
    // Counter set dside_wide (names, units and meanings: rtl-common/measure/counter_sets.hpp), with either backend.
    if (MEASURE_ENABLE) begin : g_measure
        localparam logic [7:0] MEASURE_SET = 8'd3;
        localparam int unsigned M_DSIDE_SOURCE_REQUESTS = 0, M_DSIDE_SOURCE_LANES = 1, M_DSIDE_PORT_READS = 2,
            M_DSIDE_PORT_WRITES = 3, M_DSIDE_PORT_REFUSALS = 4, M_DSIDE_COMPLETION_SLOT_CYCLES = 5,
            M_DSIDE_BUSY_CYCLES = 6, M_DSIDE_SOURCE_RESPONSE_BLOCKED_CYCLES = 7;
        localparam int unsigned M_WORDS = 8;
        logic [31:0] counters [M_WORDS];
        for (genvar c=0;c<M_WORDS;c++) begin : g_out
            assign measure[32*c+:32]=counters[c];
        end
        assign measure_set=MEASURE_SET;
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) for (int c=0;c<M_WORDS;c++) counters[c]<=0;
            else begin
                int lanes_accepted;
                lanes_accepted=0;
                for (int s=0;s<SRC;s++)
                    if (req_valid[s]&&req_ready[s]) lanes_accepted+=$countones(req_mask[s]);
                counters[M_DSIDE_SOURCE_REQUESTS]<=counters[M_DSIDE_SOURCE_REQUESTS]+
                    32'($countones(req_valid&req_ready));
                counters[M_DSIDE_SOURCE_LANES]<=counters[M_DSIDE_SOURCE_LANES]+32'(lanes_accepted);
                counters[M_DSIDE_PORT_READS]<=counters[M_DSIDE_PORT_READS]+32'($countones(ev_access&~ev_store));
                counters[M_DSIDE_PORT_WRITES]<=counters[M_DSIDE_PORT_WRITES]+32'($countones(ev_store));
                counters[M_DSIDE_PORT_REFUSALS]<=counters[M_DSIDE_PORT_REFUSALS]+32'($countones(ev_refused));
                counters[M_DSIDE_COMPLETION_SLOT_CYCLES]<=counters[M_DSIDE_COMPLETION_SLOT_CYCLES]+queue_count;
                counters[M_DSIDE_BUSY_CYCLES]<=counters[M_DSIDE_BUSY_CYCLES]+32'(!idle);
                counters[M_DSIDE_SOURCE_RESPONSE_BLOCKED_CYCLES]<=counters[M_DSIDE_SOURCE_RESPONSE_BLOCKED_CYCLES]+
                    32'($countones(rsp_valid&~rsp_ready));
            end
        end
    end else begin : g_no_measure
        assign measure='0;
        assign measure_set='0;
    end
endmodule
/* verilator lint_on DECLFILENAME */
