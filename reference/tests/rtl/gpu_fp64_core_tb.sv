/* verilator lint_off PINMISSING */
// Full-core RV32D qualification of Gpu_partitionedCore. Programs: the built-in "numeric" program (and
// its fault and illegal variants), or an assembled image (+IMEM=<hex>, $readmemh words) with +PROGRAM=mix,
// +PROGRAM=pair, +PROGRAM=issue or +PROGRAM=start (tests/rtl/gpu_fp64_mix.S, gpu_fp64_pair.S, gpu_fp64_issue.S,
// gpu_fp64_start.S). The start program bounds the start latency of the instructions that wait for idle
// FP32/MUL/CVT/collective units (a D instruction without an FP source, FENCE, halt or illegal instruction,
// the host-port store) beside streams that keep the FP32 FMA pipeline busy (START_BOUND, below). FP64 uses
// register pairs: a double is in {f[r+1], f[r]} of an even specifier r, and the ODD_* variants check that
// an odd specifier in a double position is illegal (halt-drain, no memory side effect). The fair-mode
// parameters (RF_COLLECT_OVERLAP ... LSU_PIPELINED), PARTITIONS and the core-shared DIV/SQRT pool
// (DIV_SHARED) default to the original configuration.
module Gpu_fp64_core_tb #(
    parameter int SLICES=2,BANKS=4,READ_PORTS=1,WRITE_PORTS=1,FMA_UNITS=2,DIV_UNITS=1,
    parameter int FETCH_WIDTH=4,
    parameter int PARTITIONS=2,
    // DIV_UNITS per partition, or with DIV_SHARED in one pool per core (fp_resources core_shared).
    parameter bit DIV_SHARED=0,
    parameter bit RF_COLLECT_OVERLAP=0,HEAD_INT_PRIORITY=0,
    parameter int WARP_SLICES=1,LOADS_PER_SLICE=1,ISSUE_SLOTS=1,
    parameter bit LSU_PIPELINED=0,
    parameter int GROUP_POLICY=0,
    // 1 (the fair point since 11-13): a simple FP-register write goes before the FP backend's result.
    parameter int FP_MOVE_PRIORITY=0
);
    // Since the 11-07 pruning the GPU always has the banked FP RF and the instruction buffer.
    localparam bit BANKED=1;
    localparam int THREADS=4*PARTITIONS*SLICES;
    localparam int IW=FETCH_WIDTH;  // instruction words per partition
    initial assert(THREADS<=32)else $fatal(1,"GPU FP64 directed input/output map supports at most 32 threads");
    logic clk=0,rst=0;
    logic[PARTITIONS*IW*14-1:0] ia;logic[PARTITIONS*IW*32-1:0] idata;
    logic[11:0] da,wa;logic[127:0] ddata,wdata;logic[15:0] strobe;logic we;
    logic[THREADS-1:0] halted;
    logic[31:0] imem[256],dmem[4096];
    int cycles,retired,parallel_d;
    // Observation (passive): fair-mode events, and those beside D instructions.
    int n_d_start,n_d_start_odd,n_overlap,n_overlap_beside_d;
    int n_raw_first,n_raw_first_d_busy,n_lw,n_wide,n_pool_wait;
    // WARP_SLICES 4 (11-09): wide commands that take three or more beats.
    int n_wide4;
    // Register pairs: RF commands that read pair sources, and pair writes (D results, FLD).
    int n_pair_read,n_pair_write;
    // FP_MOVE_PRIORITY: cycles in which a simple FP-register write went first while a backend result waited.
    int n_move_first;
    // Waits of the instructions that start only when the FP32/MUL/CVT/collective units are idle, the
    // largest over all partitions and the number of offers that had to wait: a D instruction (d_*: cycles
    // from its first offer, not a replay and no D in progress, to its start), FENCE, halts and illegal
    // instructions (q_*: per warp, the cycles between the first offer and the execution in which those
    // units were busy; they also wait for memory, which the drain request bounds) and the host-port store
    // (h_*: cycles from its first cycle in the memory admission unit to its issue). A waiter of the start
    // program may wait for the work admitted before the partition's start request (the FP32 FMA pipeline,
    // the replays of the collected instructions and their writebacks) and one round of the scheduler;
    // START_BOUND bounds that with margin. Without the start priority the first one waits until the FMA
    // streams finish (several hundred cycles). The host-port store needs no request (GpuCore.sv, unit
    // start priority); its bound is checked all the same.
    localparam int START_BOUND=64;
    int d_wait_max,n_d_waited,q_wait_max,n_q_waited,h_wait_max,n_h_waited;
    int issue_pairs,issue_f32_load,issue_f32_store,issue_f64_load,issue_f64_store;
    int issue_mem_requests,issue_mem_darith,issue_mem_fp32,issue_source_reads;
    int issue_old_store_ack,issue_fetch_windows,issue_first_pair=-1,issue_last_pair=-1;
    int issue_nonfma32,issue_nonfma64,issue_memory_busy_accepts,issue_memory_max_pending;
    final $display("[gpu-issue-test] pairs=%0d f32_load=%0d f32_store=%0d f64_load=%0d f64_store=%0d memory_requests=%0d memory_darith=%0d memory_fp32=%0d source_reads=%0d older_store_ack_same_warp=%0d fetch_windows=%0d first_pair_cycle=%0d last_pair_cycle=%0d nonfma32_pairs=%0d nonfma64_pairs=%0d memory_busy_accepts=%0d memory_max_pending=%0d",
        issue_pairs,issue_f32_load,issue_f32_store,issue_f64_load,issue_f64_store,
        issue_mem_requests,issue_mem_darith,issue_mem_fp32,issue_source_reads,issue_old_store_ack,
        issue_fetch_windows,issue_first_pair,issue_last_pair,issue_nonfma32,issue_nonfma64,issue_memory_busy_accepts,issue_memory_max_pending);

    string prog;
    Gpu_partitionedCore #(.PARTITIONS(PARTITIONS),.SLICE_COUNT(SLICES),.ENABLE_FP64(1),
        .FP64_FMA_UNITS(FMA_UNITS),.FP64_DIVSQRT_UNITS(DIV_UNITS),.FP64_DIVSQRT_SHARED(DIV_SHARED),
        .EXTERNAL_MEM(1),.RESET_STORAGE(1),.GLOBAL_MEM_LATENCY(3),
        .MEM_LINE_BYTES(16),.RF_BANKS(BANKS),
        .RF_BANK_READ_PORTS(READ_PORTS),.RF_BANK_WRITE_PORTS(WRITE_PORTS),.LOAD_POLICY(1),
        .FETCH_IBUF_WIDTH(FETCH_WIDTH),.LSU_PIPELINED(LSU_PIPELINED),
        .RF_COLLECT_OVERLAP(RF_COLLECT_OVERLAP),.HEAD_INT_PRIORITY(HEAD_INT_PRIORITY),
        .WARP_SLICES(WARP_SLICES),.ISSUE_SLOTS(ISSUE_SLOTS),.LOADS_PER_SLICE(LOADS_PER_SLICE),
        .GROUP_POLICY(GROUP_POLICY),.FP_MOVE_PRIORITY(FP_MOVE_PRIORITY))dut(
        .i_clk(clk),.i_rst(rst),.i_imem_we(1'b0),.i_imem_waddr('0),.i_imem_wdata('0),
        .i_dmem_we(1'b0),.i_dmem_waddr('0),.i_dmem_wdata('0),
        .o_ext_imem_raddr(ia),.i_ext_imem_rdata(idata),.o_ext_dmem_raddr(da),
        .i_ext_dmem_rdata(ddata),.o_ext_dmem_we(we),.o_ext_dmem_waddr(wa),
        .o_ext_dmem_wdata(wdata),.o_ext_dmem_wstrb(strobe),.o_dbg_halted(halted));
    logic[PARTITIONS-1:0] dbusy;
    // Lane PCs (16-bit byte addresses) of every partition, slice and lane (the odd-specifier halt check).
    logic[PARTITIONS-1:0][SLICES*4*16-1:0] lane_pcs;
    for(genvar p=0;p<PARTITIONS;p++)begin:g_observe
        assign dbusy[p]=dut.g_partition[p].u_core.d_busy;
        assign lane_pcs[p]=dut.g_partition[p].u_core.lane_pc_flat;
        // Hold the first faulting load response (or, for MULTILOAD_FAULT, the first load response)
        // before its handshake. Every load enters the memory admission unit, whose address checks
        // remove faulting lanes before the request (GpuCore asserts that no response faults), so the
        // hold delays older valid loads while younger memory instructions are admitted.
        int fault_delay=-1,request_delay=-1;

        always @(negedge clk)if(rst&&($test$plusargs("MISALIGNED_LW")||$test$plusargs("MISALIGNED_FLW")||$test$plusargs("PARTIAL_LW_FAULT")||$test$plusargs("MULTILOAD_FAULT")))begin
            if(fault_delay>0)begin
                fault_delay--;
                if(fault_delay==0)begin
                    release dut.g_partition[p].u_core.i_cluster_rsp_valid;
                    release dut.g_partition[p].u_core.o_cluster_rsp_ready;
                    $display("[gpu-fault-order] time=%0t partition=%0d response_release",$time,p);
                end
            end else if(fault_delay<0&&dut.g_partition[p].u_core.i_cluster_rsp_valid&&
                        dut.g_partition[p].u_core.i_cluster_rsp_load&&
                        ((|dut.g_partition[p].u_core.i_cluster_rsp_fault_mask)||$test$plusargs("MULTILOAD_FAULT")))begin
                fault_delay=64;
                force dut.g_partition[p].u_core.i_cluster_rsp_valid=0;
                force dut.g_partition[p].u_core.o_cluster_rsp_ready=0;
                $display("[gpu-fault-order] time=%0t partition=%0d response_hold",$time,p);
            end
        end

        always @(negedge clk)if(rst&&$test$plusargs("PARTIAL_LW_FAULT"))begin
            if(request_delay>0)begin
                request_delay--;
                if(request_delay==0)begin
                    release dut.g_partition[p].u_core.i_cluster_req_ready;
                    release dut.g_partition[p].u_core.o_cluster_req_valid;
                    $display("[gpu-fault-order] time=%0t partition=%0d request_release",$time,p);
                end
            end else if(request_delay<0&&dut.g_partition[p].u_core.im_req_valid&&dut.g_partition[p].u_core.im_store)begin
                request_delay=7;
                force dut.g_partition[p].u_core.i_cluster_req_ready=0;
                force dut.g_partition[p].u_core.o_cluster_req_valid=0;
                $display("[gpu-fault-order] time=%0t partition=%0d request_hold mask=%h",$time,p,
                    dut.g_partition[p].u_core.im_req_mask);
            end
        end
        always @(posedge clk)if(rst)begin
            if($test$plusargs("MISALIGNED_LW")||$test$plusargs("MISALIGNED_FLW")||$test$plusargs("PARTIAL_LW_FAULT")||$test$plusargs("MULTILOAD_FAULT"))begin
                if(dut.g_partition[p].u_core.s2_valid&&dut.g_partition[p].u_core.s2_ready)
                    $display("[gpu-fault-order] time=%0t partition=%0d side_accept stream=%0d load_busy=%h",$time,p,
                        dut.g_partition[p].u_core.s2_stream,dut.g_partition[p].u_core.load_busy_w);
                if(dut.g_partition[p].u_core.lsu_rsp_fire&&(|dut.g_partition[p].u_core.lsu_rsp_fault_mask))
                    $display("[gpu-fault-order] time=%0t partition=%0d fault_accept warp=%0d mask=%h",$time,p,
                        dut.g_partition[p].u_core.lsu_rsp_warp,dut.g_partition[p].u_core.lsu_rsp_fault_mask);
                if(dut.g_partition[p].u_core.im_req_valid&&dut.g_partition[p].u_core.im_req_ready&&dut.g_partition[p].u_core.im_store)
                    $display("[gpu-fault-order] time=%0t partition=%0d side_store_request warp=%0d mask=%h",$time,p,
                        dut.g_partition[p].u_core.im_warp,dut.g_partition[p].u_core.im_req_mask);
            end

            if(dut.g_partition[p].u_core.s2_valid&&dut.g_partition[p].u_core.s2_ready)
                for(int b=0;b<WARP_SLICES;b++)begin
                    int w;w=int'(dut.g_partition[p].u_core.s2_stream)*WARP_SLICES+b;
                    if(dut.g_partition[p].u_core.load_busy_w[w]||dut.g_partition[p].u_core.rf_load_any[w])
                        issue_memory_busy_accepts++;
                    if(int'(dut.g_partition[p].u_core.load_occ[w])>issue_memory_max_pending)
                        issue_memory_max_pending=int'(dut.g_partition[p].u_core.load_occ[w]);
                end
            if(dut.g_partition[p].u_core.issue_pair_fire)begin
                logic [31:0] pair_instr;
                pair_instr=dut.g_partition[p].u_core.rf_overlap_candidate ?
                    dut.g_partition[p].u_core.raw_fetch_rsp_instr : dut.g_partition[p].u_core.fetch_rsp_instr;
                if(pair_instr[6:0]==7'h53)begin
                    if(!dut.g_partition[p].u_core.rf_overlap_candidate && dut.g_partition[p].u_core.dec.fp64)
                        issue_nonfma64++;
                    else issue_nonfma32++;
                end
                issue_pairs++;
                if(issue_first_pair<0)issue_first_pair=cycles;
                issue_last_pair=cycles;
                if(!dut.g_partition[p].u_core.rf_overlap_candidate && dut.g_partition[p].u_core.dec.fp64)begin
                    if(dut.g_partition[p].u_core.s2_dec.store||dut.g_partition[p].u_core.s2_dec.fp64_store)issue_f64_store++;
                    else issue_f64_load++;
                end else begin
                    if(dut.g_partition[p].u_core.s2_dec.store||dut.g_partition[p].u_core.s2_dec.fp64_store)issue_f32_store++;
                    else issue_f32_load++;
                end
            end
            if(dut.g_partition[p].u_core.o_fetch_req_valid&&dut.g_partition[p].u_core.i_fetch_req_ready)
                issue_fetch_windows++;
            if(dut.g_partition[p].u_core.lsu_rsp_fire&&!dut.g_partition[p].u_core.lsu_rsp_load&&
               dut.g_partition[p].u_core.im_busy&&
               dut.g_partition[p].u_core.lsu_rsp_warp==dut.g_partition[p].u_core.im_warp)
                issue_old_store_ack++;
            if(dut.g_partition[p].u_core.im_req_valid&&dut.g_partition[p].u_core.im_req_ready)begin
                issue_mem_requests++;
                if(dut.g_partition[p].u_core.g_fp64.engine.state==1)issue_mem_darith++;
                if(dut.g_partition[p].u_core.fp_req_valid&&dut.g_partition[p].u_core.fp_req_ready)issue_mem_fp32++;
            end
            if(dut.g_partition[p].u_core.o_cluster_rf_sr_valid&&dut.g_partition[p].u_core.i_cluster_rf_sr_ready)issue_source_reads++;
            if(dut.g_partition[p].u_core.d_start)begin
                n_d_start++;
                if(dut.g_partition[p].u_core.group_warp_q[0])n_d_start_odd++;
            end
            if(dut.g_partition[p].u_core.rf_collect_fire&&dut.g_partition[p].u_core.rf_overlap_candidate)begin
                n_overlap++;
                if(dut.g_partition[p].u_core.dec.fp64)n_overlap_beside_d++;
            end
            if(dut.g_partition[p].u_core.execute_fire&&dut.g_partition[p].u_core.raw_int_first)begin
                n_raw_first++;
                if(dut.g_partition[p].u_core.d_busy)n_raw_first_d_busy++;
            end
            if(|dut.g_partition[p].u_core.lw_mask)n_lw++;
            if(dut.g_partition[p].u_core.rf_collect_fire&&dut.g_partition[p].u_core.cmd_wide)n_wide++;
            if(dut.g_partition[p].u_core.rf_collect_fire&&$countones(dut.g_partition[p].u_core.cmd_cover)>=2)n_wide4++;
            if(|(dut.g_partition[p].u_core.o_cluster_div_valid&~dut.g_partition[p].u_core.i_cluster_div_ready))
                n_pool_wait++;
            if(dut.g_partition[p].u_core.rf_collect_fire&&(|dut.g_partition[p].u_core.o_cluster_rf_cmd_pair))
                n_pair_read++;
            if((dut.u_rf.wb_valid[p]&&dut.u_rf.wb_ready[p]&&dut.u_rf.wb_pair[p])||
               (dut.u_rf.lw_valid[p]&&dut.u_rf.lw_ready[p]&&dut.u_rf.lw_pair[p]))
                n_pair_write++;
            if(dut.g_partition[p].u_core.simple_f_first&&dut.g_partition[p].u_core.fp_rsp_valid)n_move_first++;
        end
        int d_wait_from=-1;
        always @(posedge clk)if(rst)begin
            if(dut.g_partition[p].u_core.d_start)begin
                if(d_wait_from>=0&&cycles-d_wait_from>d_wait_max)d_wait_max=cycles-d_wait_from;
                d_wait_from=-1;
            end else if(d_wait_from<0&&dut.g_partition[p].u_core.fetch_rsp_valid&&
                dut.g_partition[p].u_core.dec.legal&&dut.g_partition[p].u_core.dec.fp64&&
                !dut.g_partition[p].u_core.dec.fp64_load&&!dut.g_partition[p].u_core.dec.fp64_store&&
                !dut.g_partition[p].u_core.d_busy&&!dut.g_partition[p].u_core.rf_replay)begin
                d_wait_from=cycles;n_d_waited++;
            end
        end
        int q_busy[SLICES],h_wait_from=-1;
        bit q_pending[SLICES];
        initial for(int w=0;w<SLICES;w++)begin q_busy[w]=0;q_pending[w]=0;end
        always @(posedge clk)if(rst)begin
            int w;
            bit units_busy;
            w=int'(dut.g_partition[p].u_core.group_warp_q);
            units_busy=dut.g_partition[p].u_core.fp_busy||dut.g_partition[p].u_core.fp_rsp_valid||
                dut.g_partition[p].u_core.mul_busy||dut.g_partition[p].u_core.convert_busy||
                dut.g_partition[p].u_core.collective_processing||dut.g_partition[p].u_core.collective_rsp_valid;
            for(int v=0;v<SLICES;v++)if(q_pending[v]&&units_busy)q_busy[v]++;
            if(dut.g_partition[p].u_core.drain_type&&
               !(dut.g_partition[p].u_core.dec.legal&&dut.g_partition[p].u_core.dec.collective))begin
                if(dut.g_partition[p].u_core.execute_fire)begin
                    if(q_pending[w]&&q_busy[w]>q_wait_max)q_wait_max=q_busy[w];
                    q_pending[w]=0;q_busy[w]=0;
                end else if(!q_pending[w])begin
                    q_pending[w]=1;q_busy[w]=units_busy;n_q_waited++;
                end
            end
            if(dut.g_partition[p].u_core.im_req_valid&&dut.g_partition[p].u_core.im_tohost)begin
                if(dut.g_partition[p].u_core.im_req_ready)begin
                    if(h_wait_from>=0&&cycles-h_wait_from>h_wait_max)h_wait_max=cycles-h_wait_from;
                    h_wait_from=-1;
                end else if(h_wait_from<0)begin
                    h_wait_from=cycles;n_h_waited++;
                end
            end
        end
    end
    always #5 clk=~clk;
    always_ff @(posedge clk)begin
        for(int w=0;w<PARTITIONS*IW;w++)idata[w*32+:32]<=ia[w*14+:14]<256?imem[ia[w*14+:14]]:32'h00100073;
        for(int w=0;w<4;w++)ddata[w*32+:32]<=da*4+w<4096?dmem[da*4+w]:32'hbad00000;
        if(rst&&we)for(int b=0;b<16;b++)if(strobe[b]&&wa*4+b/4<4096)
            dmem[wa*4+b/4][(b%4)*8+:8]<=wdata[b*8+:8];
    end
    function automatic logic[31:0] addi(input int rd,rs,imm);
        return {12'(imm),5'(rs),3'b000,5'(rd),7'h13};
    endfunction
    function automatic logic[31:0] fp(input int f7,rd,a,b=0,rm=0);
        return {7'(f7),5'(b),5'(a),3'(rm),5'(rd),7'h53};
    endfunction
    function automatic logic[31:0] st(input int rs,base,imm,sz=3,input bit isfp=1);
        return {7'(imm>>5),5'(rs),5'(base),3'(sz),5'(imm),isfp?7'h27:7'h23};
    endfunction
    function automatic logic[31:0] fma(input int opc,rd,a,b,c);
        return {5'(c),2'b01,5'(b),5'(a),3'b000,5'(rd),7'(opc)};
    endfunction
    task automatic check64(input int t,off,input logic[63:0] expected);
        logic[63:0] got;got={dmem[256+t*32+off/4+1],dmem[256+t*32+off/4]};
        if($test$plusargs("CORRUPT_REFERENCE")&&t==0&&off==0)expected^=1;
        assert(got===expected)else $fatal(1,"GPU D tid=%0d offset=%0d got=%h expected=%h",t,off,got,expected);
    endtask
    // Assembled programs: exact FP32 bits of a small integer, and word/double checks at a byte address.
    function automatic logic[31:0] f32(input int value);
        int e,m;logic[31:0] sig;
        if(value==0)return 0;
        m=value<0 ? -value : value;e=0;
        while((m>>e)>1)e++;
        sig=32'(m)<<(23-e);
        return {value<0,8'(127+e),sig[22:0]};
    endfunction
    function automatic logic[63:0] f64(input int value);
        return $realtobits(real'(value));
    endfunction
    // X[t] of the pair program: (t+1) + 2^-40, a double with a nonzero low word.
    function automatic logic[63:0] xval(input int t);
        return $realtobits(real'(t+1)+2.0**(-40));
    endfunction
    // The double of a normal single (exact).
    function automatic logic[63:0] single_to_double(input logic[31:0] v);
        assert(v[30:23]!=0&&v[30:23]!=8'hff)else $fatal(1,"single_to_double: not a normal single %h",v);
        return {v[31],11'(int'(v[30:23])+1023-127),v[22:0],29'b0};
    endfunction
    function automatic logic[63:0] dadd(input logic[63:0] a,b);
        return $realtobits($bitstoreal(a)+$bitstoreal(b));
    endfunction
    bit corrupted;
    function automatic bit odd_variant();
        return $test$plusargs("ODD_RD")||$test$plusargs("ODD_RS1")||$test$plusargs("ODD_RS2")||
            $test$plusargs("ODD_RS3")||$test$plusargs("ODD_FLD")||$test$plusargs("ODD_FSD")||
            $test$plusargs("ODD_CVT_DW")||$test$plusargs("ODD_CVT_SD")||$test$plusargs("ODD_CVT_DS")||
            $test$plusargs("ODD_CMP")||$test$plusargs("ODD_CLASS")||$test$plusargs("ODD_CVT_WD");
    endfunction
    task automatic expect32(input string what,input int t,input int byte_addr,input logic[31:0] expected);
        logic[31:0] got;got=dmem[byte_addr/4];
        if($test$plusargs("CORRUPT_REFERENCE")&&!corrupted)begin expected^=1;corrupted=1;end
        assert(got===expected)else $fatal(1,"GPU %s %s tid=%0d address=%h got=%h expected=%h",
            prog,what,t,byte_addr,got,expected);
    endtask
    task automatic expect64(input string what,input int t,input int byte_addr,input logic[63:0] expected);
        expect32({what,".lo"},t,byte_addr,expected[31:0]);
        expect32({what,".hi"},t,byte_addr+4,expected[63:32]);
    endtask
    task automatic init_inputs();
        for(int t=0;t<THREADS;t++)begin
            logic[63:0] a;a=f64(t+1);
            dmem['h1800/4+2*t]=a[31:0];dmem['h1800/4+2*t+1]=a[63:32];
            dmem['h1a00/4+t]=f32(2*t+1);
            a=xval(t);dmem['h1b00/4+2*t]=a[31:0];dmem['h1b00/4+2*t+1]=a[63:32];
        end
        for(int t=0;t<THREADS;t++)begin
            dmem['h1f00/4+t]=((t/(4*PARTITIONS))/2)%2;dmem['h1f80/4+t]=(t/(4*PARTITIONS))%2;
        end
    endtask
    task automatic check_mix();
        for(int t=0;t<THREADS;t++)begin
            int o;bit odd;o='h2000+128*t;odd=t%2==1;
            expect64("acc.d",t,o,f64(4*(t+1)*(t+1)));
            expect32("acc.s",t,o+8,f32(4*(2*t+1)*(2*t+1)));
            expect64("fadd.d",t,o+16,f64(3*t+2));
            // FSW of a single writes one word; the next word keeps the initial pattern.
            expect64("fadd.s",t,o+24,{32'hdeadbeef,f32(5*t+3)});
            expect64("flw",t,o+32,{32'hdeadbeef,f32(2*t+1)});
            expect64("fdiv.d",t,o+40,f64(4*(t+1)));
            expect64("fsqrt.d",t,o+48,f64(2*(t+1)));
            expect64("divergent.d",t,o+56,odd ? f64((t+1)*(2*t+1)) : f64(-(t+1)));
            expect64("divergent.s",t,o+64,{32'hdeadbeef,odd ? f32(3*t+2) : f32((2*t+1)*(2*t+1))});
            expect32("int",t,o+72,4*(f32(2*t+1)+1));
            expect32("feq.d",t,o+76,1);
            expect32("fcvt.w.d",t,o+80,3*t+2);
            expect32("fclass.d",t,o+84,odd ? 32'h40 : 32'h2);
            expect64("fcvt.s.d",t,o+88,{32'hdeadbeef,f32(3*t+2)});
            expect32("role.int",t,o+96,dmem['h1f00/4+t] ? 96 : 0);
            expect64("role.fdiv.d",t,o+104,dmem['h1f00/4+t] ? 64'h0 : f64(4));
            expect64("role.fsqrt.d",t,o+112,dmem['h1f00/4+t] ? 64'h0 : f64(2*(t+1)));
            expect32("role2.lw",t,o+120,dmem['h1f80/4+t] ? 32'(16*f32(2*t+1)) : 32'h0);
            expect32("role2.fmadd.s",t,o+124,dmem['h1f80/4+t] ? 32'h0 : f32(16*(2*t+1)*(2*t+1)));
        end
    endtask
    task automatic check_pair();
        for(int t=0;t<THREADS;t++)begin
            int o;logic[63:0] x,a,two,dx,xa;logic[31:0] b;
            o='h2000+256*t;x=xval(t);a=f64(t+1);b=f32(2*t+1);two=f64(2);
            dx=$realtobits(2.0*$bitstoreal(x));xa=dadd(x,a);
            expect64("fld/fsd",t,o+0,x);
            expect32("fsw.even",t,o+8,x[31:0]);expect32("fsw.odd",t,o+12,x[63:32]);
            expect32("fmv.x.w.odd",t,o+16,x[63:32]);expect32("fmv.x.w.even",t,o+20,x[31:0]);
            expect32("fsgnjn.s.odd",t,o+24,a[63:32]^32'h80000000);expect32("unused",t,o+28,32'hdeadbeef);
            expect64("fcvt.d.s.odd_single",t,o+32,f64(2*t+1));
            expect64("fcvt.d.s.odd_word",t,o+40,single_to_double(x[63:32]));
            expect64("fcvt.s.d.one_word",t,o+48,{f32(t+1),two[31:0]});
            expect32("fcvt.w.d",t,o+56,t+1);expect32("fcvt.wu.d",t,o+60,t+1);
            expect64("fcvt.d.wu",t,o+64,$realtobits(4294967293.0));expect64("fcvt.d.w",t,o+72,f64(-3));
            expect32("feq.d",t,o+80,1);expect32("flt.d.low_word",t,o+84,1);expect32("fle.d.low_word",t,o+88,0);
            expect32("fclass.d",t,o+92,32'h2);
            expect64("fmadd.d",t,o+96,$realtobits(3.0*$bitstoreal(x)));
            expect64("fsub.d",t,o+104,$realtobits(2.0**(-40)));
            expect32("raw.d_then_fsw_odd",t,o+112,dx[63:32]);expect32("raw.d_then_fmv_odd",t,o+116,dx[63:32]);
            expect32("raw.d_then_fp32_odd",t,o+120,dx[63:32]^32'h80000000);expect32("unused",t,o+124,32'hdeadbeef);
            expect64("raw.fp32_odd_then_d",t,o+128,dadd({32'h40000000,x[31:0]},two));
            expect64("waw.d_then_fp32_odd",t,o+136,{32'h40000000,xa[31:0]});
            expect64("waw.fdiv_odd_then_d",t,o+144,a);
            expect64("raw.flw_odd_then_fsd",t,o+152,{b,a[31:0]});
            expect64("raw.fdiv_odd_then_fsd",t,o+160,{32'h3f800000,two[31:0]});
            expect64("raw.fdiv_odd_then_d",t,o+168,$realtobits(2.0*$bitstoreal({32'h3f800000,x[31:0]})));
            expect64("d_then_d",t,o+176,$realtobits(4.0*$bitstoreal(x)));
            expect64("fmin.d",t,o+184,a);expect64("fmax.d",t,o+192,x);
            expect64("fsgnjx.d",t,o+200,a^64'h8000000000000000);
            expect32("raw.fld_then_fsw_odd",t,o+208,a[63:32]);expect32("unused",t,o+212,32'hdeadbeef);
            expect32("fmadd.s",t,o+216,f32((2*t+1)*(2*t+2)));expect32("fmv.w.x",t,o+220,32'h40000000);
            expect32("fmul.s",t,o+224,f32((2*t+1)*(2*t+1)));expect32("fsgnjn.s",t,o+228,f32(-(2*t+1)));
            expect32("fadd.s",t,o+232,f32(2*(2*t+1)));expect32("fmv.w.x",t,o+236,32'h40000000);
            expect32("fmin.s",t,o+240,f32(2*t+1));expect32("unused",t,o+244,32'hdeadbeef);
        end
    endtask
    initial begin
        int n;bit finished,restarted;string image;
        n_d_start=0;n_d_start_odd=0;n_overlap=0;n_overlap_beside_d=0;
        n_raw_first=0;n_raw_first_d_busy=0;n_lw=0;n_wide=0;n_pool_wait=0;n_pair_read=0;n_pair_write=0;corrupted=0;n_wide4=0;n_move_first=0;
        d_wait_max=0;n_d_waited=0;q_wait_max=0;n_q_waited=0;h_wait_max=0;n_h_waited=0;
        if(!$value$plusargs("PROGRAM=%s",prog))prog="numeric";
        for(int i=0;i<4096;i++)dmem[i]=32'hdeadbeef;
        for(int i=0;i<256;i++)imem[i]=32'h00100073;
        for(int t=0;t<THREADS;t++)begin
            logic[63:0] v;v=$realtobits(real'(t+1));dmem[64+2*t]=v[31:0];dmem[65+2*t]=v[63:32];
        end
        n=0;imem[n++]=32'hf1402373; // csrr x6,mhartid
        imem[n++]={12'd3,5'd6,3'b001,5'd7,7'h13};
        imem[n++]=addi(1,7,256);
        imem[n++]={12'd7,5'd6,3'b001,5'd7,7'h13};
        imem[n++]=addi(2,7,1024);imem[n++]=addi(10,0,2);
        // Doubles in even pairs (f2 A, f0 0.0, f4 2.0, ...); singles may use odd registers (f9, f27).
        imem[n++]={12'd0,5'd1,3'b011,5'd2,7'h07}; // 6: fld f2,0(x1)
        imem[n++]=fp('h69,0,0);imem[n++]=fp('h69,4,10);     // fcvt.d.w f0,x0; fcvt.d.w f4,x10
        imem[n++]=fma('h43,6,2,4,2);imem[n++]=st(6,2,0);     // fmadd.d f6,f2,f4,f2 = 3(t+1)
        imem[n++]=fp('h05,8,6,2);imem[n++]=fp('h01,10,8,4);imem[n++]=st(10,2,8);  // fsub.d, fadd.d: 2t+4
        imem[n++]=fp('h09,12,4,4);imem[n++]=fp('h2d,14,12);imem[n++]=fp('h0d,16,12,14); // 4, 2, 2
        imem[n++]=st(16,2,16);imem[n++]=fp('h51,12,14,16,2);imem[n++]=st(12,2,24,2,0);  // feq.d x12
        imem[n++]=fp('h61,13,6);imem[n++]=st(13,2,28,2,0);                         // fcvt.w.d x13
        imem[n++]=fp('h20,9,6,1);imem[n++]=st(9,2,32,2);    // fcvt.s.d f9 (odd single); fsw f9
        imem[n++]=fp('h21,18,9);imem[n++]=st(18,2,40);      // fcvt.d.s f18,f9 (odd single source)
        imem[n++]=fp('h11,20,18,18,1);imem[n++]=st(20,2,48); // fsgnjn.d f20 = -3(t+1)
        imem[n++]=fp('h71,14,20,0,1);imem[n++]=st(14,2,56,2,0); // fclass.d x14
        imem[n++]=fp('h15,22,18,20,0);imem[n++]=st(22,2,64);   // fmin.d
        imem[n++]=fp('h15,22,18,20,1);imem[n++]=st(22,2,72);   // fmax.d
        imem[n++]=fma('h47,22,2,4,2);imem[n++]=st(22,2,80);    // fmsub.d
        imem[n++]=fma('h4b,22,2,4,2);imem[n++]=st(22,2,88);    // fnmsub.d
        imem[n++]=fma('h4f,22,2,4,2);imem[n++]=st(22,2,96);    // fnmadd.d
        imem[n++]=fp('h0d,24,4,0);imem[n++]=st(24,2,104);      // fdiv.d 2/0
        imem[n++]=32'h001027f3;imem[n++]=st(15,2,112,2,0); // csrr x15,fflags
        imem[n++]=32'h3f800a37;imem[n++]=fp('h78,27,20); // lui x20; fmv.w.x f27 (the odd word of pair 26)
        imem[n++]=fp('h00,26,27,27);imem[n++]=st(26,2,116,2);imem[n++]=st(26,2,120); // fadd.s f26; fsw; fsd pair 26
        imem[n++]=32'h00100073;
        if(prog!="numeric")begin
            assert(prog=="mix"||prog=="pair"||prog=="issue"||prog=="start")else $fatal(1,"Unknown +PROGRAM=%s",prog);
            assert($value$plusargs("IMEM=%s",image))else $fatal(1,"+PROGRAM=%s needs +IMEM=<hex>",prog);
            for(int i=0;i<256;i++)imem[i]=32'h00100073;
            $readmemh(image,imem);
            init_inputs();
            if(prog=="issue")for(int t=0;t<THREADS;t++)begin
                logic [63:0] a;a=f64(t+1);
                dmem['h1800/4+2*t]=a[31:0];dmem['h1800/4+2*t+1]=a[63:32];
                dmem['h1a00/4+t]=f32(2*t+1);
                dmem['h1f00/4+t]=(t/(4*PARTITIONS*WARP_SLICES))%2;
            end
            // The last instruction stream of every partition runs the D instructions (hart t is lane t%4 of
            // slice t/(4*PARTITIONS) of its partition; a stream is WARP_SLICES consecutive slices).
            if(prog=="start")for(int t=0;t<THREADS;t++)
                dmem['h1f00/4+t]=(t/(4*PARTITIONS))/WARP_SLICES==SLICES/WARP_SLICES-1;
        end
        if($test$plusargs("MISALIGNED_LOAD"))begin
            imem[6]={12'd4,5'd1,3'b011,5'd2,7'h07}; // fld f2,4(x1)
            imem[7]=st(0,2,0); // poison younger store
        end
        if($test$plusargs("MISALIGNED_LW")||$test$plusargs("MISALIGNED_FLW"))begin
            imem[6]={12'd2,5'd1,3'b010,5'd5,($test$plusargs("MISALIGNED_LW")?7'h03:7'h07)};
            imem[7]=st(0,2,0,2,0); // younger ordinary SW must never write after an older load fault
        end
        if($test$plusargs("PARTIAL_LW_FAULT"))begin
            imem[6]=32'h00137a13; // andi x20,x6,1 (odd lanes fault)
            imem[7]=32'h001a1a13; // slli x20,x20,1
            imem[8]=32'h014080b3; // add x1,x1,x20
            imem[9]=32'h0000a283; // lw x5,0(x1)
            imem[10]=st(0,2,0,2,0);imem[11]=32'h00100073;
        end
        if($test$plusargs("MULTILOAD_FAULT"))begin
            imem[6]=32'h0000a283; // valid older LW
            imem[7]=32'h0020a303; // second outstanding LW faults
            imem[8]=st(0,2,0,2,0);imem[9]=32'h00100073;
        end
        if($test$plusargs("MISALIGNED_STORE"))begin
            imem[6]=st(0,2,4);imem[7]=st(0,2,0);
        end
        if($test$plusargs("OUT_OF_RANGE"))begin
            imem[2]=32'h000100b7; // lui x1,0x10: outside 16-bit external address space
            imem[7]=st(0,2,0);
        end
        if($test$plusargs("ILLEGAL_RM"))begin
            imem[7]=fp('h01,2,2,2,5);imem[8]=st(0,2,0);
        end
        if($test$plusargs("ILLEGAL_FP"))begin
            imem[7]=32'hfe108153;imem[8]=st(0,2,0);
        end
        // Register pairs: an odd specifier in a double position is illegal (the lanes drain and halt; the
        // younger store never writes). FCVT.D.S rs1 and FCVT.S.D rd are singles (legal odd: numeric program).
        if($test$plusargs("ODD_RD"))begin imem[7]=fp('h01,3,2,2);imem[8]=st(0,2,0);end       // fadd.d f3
        if($test$plusargs("ODD_RS1"))begin imem[7]=fp('h01,2,3,2);imem[8]=st(0,2,0);end      // fadd.d f2,f3,f2
        if($test$plusargs("ODD_RS2"))begin imem[7]=fp('h01,2,2,3);imem[8]=st(0,2,0);end      // fadd.d f2,f2,f3
        if($test$plusargs("ODD_RS3"))begin imem[7]=fma('h43,2,2,2,3);imem[8]=st(0,2,0);end   // fmadd.d ...,f3
        if($test$plusargs("ODD_FLD"))begin imem[6]={12'd0,5'd1,3'b011,5'd3,7'h07};imem[7]=st(0,2,0);end // fld f3
        if($test$plusargs("ODD_FSD"))begin imem[7]=st(1,2,0);imem[8]=st(0,2,8);end           // fsd f1
        if($test$plusargs("ODD_CVT_DW"))begin imem[7]=fp('h69,3,10);imem[8]=st(0,2,0);end    // fcvt.d.w f3
        if($test$plusargs("ODD_CVT_SD"))begin imem[7]=fp('h20,8,3,1);imem[8]=st(0,2,0);end   // fcvt.s.d f8,f3
        if($test$plusargs("ODD_CVT_DS"))begin imem[7]=fp('h21,3,8);imem[8]=st(0,2,0);end     // fcvt.d.s f3,f8
        if($test$plusargs("ODD_CMP"))begin imem[7]=fp('h51,12,3,2,2);imem[8]=st(0,2,0);end   // feq.d x12,f3,f2
        if($test$plusargs("ODD_CLASS"))begin imem[7]=fp('h71,14,1,0,1);imem[8]=st(0,2,0);end // fclass.d x14,f1
        if($test$plusargs("ODD_CVT_WD"))begin imem[7]=fp('h61,13,5);imem[8]=st(0,2,0);end    // fcvt.w.d x13,f5
        repeat(5)@(negedge clk);rst=1;finished=0;parallel_d=0;restarted=0;
        for(cycles=0;cycles<60000;cycles++)begin
            @(posedge clk);#1;
            if($test$plusargs("RESET_BUSY")&&!restarted&&cycles>50&&
                (|dbusy))begin
                @(negedge clk);rst=0;repeat(3)@(negedge clk);rst=1;restarted=1;
            end
            if($countones(dbusy)>=2)parallel_d++;
            if($test$plusargs("DEBUG")&&(cycles%1000==0))$display("cycle=%0d pc0=%h d0=%0d busy=%b halt=%h",
                cycles,dut.g_partition[0].u_core.group_pc_q,
                dut.g_partition[0].u_core.g_fp64.engine.state,dbusy,halted);
            if(&halted)begin finished=1;break;end
        end
        assert(finished)else $fatal(1,"GPU FP64 core timeout halted=%h",halted);
        if($test$plusargs("MISALIGNED_LW")||$test$plusargs("MISALIGNED_FLW")||$test$plusargs("PARTIAL_LW_FAULT")||$test$plusargs("MULTILOAD_FAULT"))repeat(100)@(negedge clk);
        else repeat(4)@(negedge clk);
        if(prog!="numeric")begin
            if(prog=="mix")check_mix();else if(prog=="pair")check_pair();
            else if(prog=="start")begin
                // +WAITER=<n>: the waiter class of the image (gpu_fp64_start.S, WAITER).
                int waiter;
                if(!$value$plusargs("WAITER=%d",waiter))waiter=0;
                for(int t=0;t<THREADS;t++)begin
                    int o;o='h2000+128*t;
                    if(dmem['h1f00/4+t]!=0)begin
                        if(waiter==0)for(int i=0;i<4;i++)begin
                            expect64("fcvt.d.w",t,o+8+8*i,f64(t+3+i));
                            expect64("fcvt.d.wu",t,o+40+8*i,f64(t+3+i));
                        end
                        if(waiter<=1)expect32("after.fence",t,o+72,32'h600d);
                    end else expect32("fmadd.s",t,o,f32(256));
                end
                $display("GPU FP64 start waits: d=%0d (%0d offers) fence/halt=%0d (%0d) host_store=%0d (%0d), bound %0d",
                    d_wait_max,n_d_waited,q_wait_max,n_q_waited,h_wait_max,n_h_waited,START_BOUND);
                assert(d_wait_max<=START_BOUND)else $fatal(1,
                    "GPU FP64 start: a D instruction waited %0d cycles for its start (bound %0d)",d_wait_max,START_BOUND);
                assert(q_wait_max<=START_BOUND)else $fatal(1,
                    "GPU FP64 start: a FENCE, halt or illegal instruction waited %0d cycles for busy units (bound %0d)",q_wait_max,START_BOUND);
                assert(h_wait_max<=START_BOUND)else $fatal(1,
                    "GPU FP64 start: the host-port store waited %0d cycles (bound %0d)",h_wait_max,START_BOUND);
                // With an FP32 stream beside the waiter stream every class of the image must have waited.
                assert(SLICES/WARP_SLICES<2||((waiter!=0||n_d_waited>0)&&n_q_waited>0&&
                    (waiter!=0||n_h_waited>0)))else
                    $fatal(1,"GPU FP64 start: a waiter class never waited");
            end else for(int t=0;t<THREADS;t++)begin
                int o;bit role;o='h2000+64*t;role=dmem['h1f00/4+t]!=0;
                expect32("raw.waw.s",t,o+32,f32(2*t+2));
                expect32("war.s",t,o+36,f32(2*t+3));
                expect64("raw.waw.d",t,o+40,f64(t+2));
                expect64("war.d",t,o+48,f64(t+3));
                expect32("fence.load",t,o+56,f32(2*t+2));
                expect32("fflags",t,o+60,32'd8);
                expect32("sum.s",t,o,role?32'b0:f32(64*(2*t+1)));
                expect64("sum.d",t,o+8,role?64'b0:f64(64*(t+1)));
                if(role)begin
                    expect32("memory.s",t,o+16,f32(2*t+1));
                    expect64("memory.d",t,o+24,f64(t+1));
                end
            end
            // The counters below report how often the fair modes acted (beside D instructions); the
            // checks runner requires each to be nonzero somewhere in its case matrix.
            $display("PASS GPU FP64 program=%s threads=%0d partitions=%0d warps=%0d beats=%0d overlap=%0d raw_priority=%0d loads=%0d div_shared=%0d cycles=%0d d_start=%0d d_start_odd=%0d overlap=%0d overlap_beside_d=%0d raw_first=%0d raw_first_d_busy=%0d lw=%0d wide=%0d pool_wait=%0d parallel_d=%0d pair_read=%0d pair_write=%0d wide4=%0d move_first=%0d d_wait_max=%0d d_waited=%0d q_wait_max=%0d q_waited=%0d h_wait_max=%0d h_waited=%0d",
                prog,THREADS,PARTITIONS,SLICES,WARP_SLICES,RF_COLLECT_OVERLAP,HEAD_INT_PRIORITY,
                LOADS_PER_SLICE,DIV_SHARED,cycles,n_d_start,n_d_start_odd,n_overlap,
                n_overlap_beside_d,n_raw_first,n_raw_first_d_busy,n_lw,n_wide,n_pool_wait,parallel_d,n_pair_read,n_pair_write,n_wide4,n_move_first,
                d_wait_max,n_d_waited,q_wait_max,n_q_waited,h_wait_max,n_h_waited);
            $finish;
        end else if($test$plusargs("MISALIGNED_LOAD")||$test$plusargs("MISALIGNED_STORE")||
            $test$plusargs("MISALIGNED_LW")||$test$plusargs("MISALIGNED_FLW")||$test$plusargs("PARTIAL_LW_FAULT")||$test$plusargs("MULTILOAD_FAULT")||
            $test$plusargs("OUT_OF_RANGE")||$test$plusargs("ILLEGAL_RM")||$test$plusargs("ILLEGAL_FP")||odd_variant())begin
            for(int t=0;t<THREADS;t++)for(int k=0;k<32;k++)
                assert(dmem[256+t*32+k]==(($test$plusargs("PARTIAL_LW_FAULT")&&!(t%2)&&k==0)?32'b0:32'hdeadbeef))
                    else $fatal(1,"Fault allowed memory side effect or suppressed a live lane: tid=%0d word=%0d got=%h",t,k,dmem[256+t*32+k]);
            // An odd specifier halts every lane at the illegal instruction itself (word 7; ODD_FLD word 6).
            if(odd_variant())for(int p=0;p<PARTITIONS;p++)for(int w=0;w<SLICES;w++)for(int l=0;l<4;l++)
                assert(int'(lane_pcs[p][(w*4+l)*16+:16])==4*($test$plusargs("ODD_FLD")?6:7))
                    else $fatal(1,"Odd specifier: lane p=%0d w=%0d l=%0d halted at %h, not at the illegal instruction",
                        p,w,l,lane_pcs[p][(w*4+l)*16+:16]);
            $display("PASS GPU FP64 fault/illegal halt-drain cycles=%0d",cycles);$finish;
        end else begin
        // $finish does not stop this process: the numeric checks run only for the numeric program.
        for(int t=0;t<THREADS;t++)begin
            check64(t,0,$realtobits(real'(3*(t+1))));check64(t,8,$realtobits(real'(2*t+4)));
            check64(t,16,$realtobits(2.0));check64(t,40,$realtobits(real'(3*(t+1))));
            check64(t,48,$realtobits(real'(-3*(t+1))));check64(t,64,$realtobits(real'(-3*(t+1))));
            check64(t,72,$realtobits(real'(3*(t+1))));check64(t,80,$realtobits(real'(t+1)));
            check64(t,88,$realtobits(real'(-(t+1))));check64(t,96,$realtobits(real'(-3*(t+1))));
            check64(t,104,64'h7ff0000000000000);check64(t,120,64'h3f800000_40000000);
            assert(dmem[256+t*32+6]==1&&dmem[256+t*32+7]==3*(t+1)&&dmem[256+t*32+8]==f32(3*(t+1))&&
                dmem[256+t*32+14]==2&&dmem[256+t*32+28]==8&&dmem[256+t*32+29]==32'h40000000)
                else $fatal(1,"GPU FP64 int/flags/FP32 mismatch tid=%0d cmp=%h cvt=%h cls=%h flags=%h single=%h",
                    t,dmem[256+t*32+6],dmem[256+t*32+7],dmem[256+t*32+14],dmem[256+t*32+28],dmem[256+t*32+29]);
        end
        assert(PARTITIONS<2||parallel_d>0)else $fatal(1,"Partition-local concurrency not exercised");
        if($test$plusargs("RESET_BUSY"))assert(restarted)else $fatal(1,"Reset did not exercise active D state");
        $display("PASS GPU FP64 fullcore threads=%0d banks=%0d banked=%0d fma_per_partition=%0d div_per_partition=%0d cycles=%0d parallel_d=%0d pair_read=%0d pair_write=%0d",
            THREADS,BANKS,BANKED,FMA_UNITS,DIV_UNITS,cycles,parallel_d,n_pair_read,n_pair_write);$finish;
        end
    end
endmodule
