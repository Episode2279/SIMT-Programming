/* verilator lint_off DECLFILENAME */
/* verilator lint_off PINMISSING */
// Black-box FP architectural qualification. Only passive drain/retirement
// observers refer inside the core; all values are checked via stored memory.
module Gpu_common_rf_tb #(
    parameter int SLICES = 1,
    parameter int RF_BANKS = 8,
    parameter int RF_BANK_READ_PORTS = 3,
    parameter int RF_COLLECTOR_SLOTS = 4,
    parameter int RF_LANE_WB_DEPTH = 2,
    parameter int LOAD_POLICY = 1,
    parameter int FETCH_WIDTH = 4,
    parameter bit RF_COLLECT_OVERLAP = 0,
    // 11-06 issue parameters: raw-head priority, write ports, loads per warp, beats.
    parameter bit HEAD_INT_PRIORITY = 0,
    parameter int RF_BANK_WRITE_PORTS = 1,
    parameter int LOADS_PER_SLICE = 1,
    parameter int WARP_SLICES = 1,
    parameter int ISSUE_SLOTS = 1,
    // 11-09: FP move priority, and the instruction cache with the GPU front-end options. The cache's
    // refills read the external port of partition 0, whose image both partitions share.
    parameter int FP_MOVE_PRIORITY = 0,
    parameter bit ICACHE = 0,
    parameter int ICACHE_SHARE = 1,
    parameter int ICACHE_BANKS = 1,
    parameter bit ICACHE_MERGE = 1,
    parameter int ICACHE_CAPACITY = 2048,
    parameter int ICACHE_REFILL_LATENCY = 50,
    parameter bit ICACHE_L0_PER_STREAM = 0,
    parameter bit FETCH_ALIGN = 0,
    // RF networks and bank mapping: 0 crossbar / 1 grouped, groups, 0 M0 / 1 M1 (lane-major).
    parameter int RF_READ_NETWORK = 0,
    parameter int RF_WRITE_NETWORK = 0,
    parameter int RF_NETWORK_GROUPS = 1,
    parameter int RF_BANK_MAPPING = 0
);
    localparam int PARTITIONS = 2, P = 8, THREADS = P*SLICES;
    localparam int IW = FETCH_WIDTH;  // instruction words per partition
    logic clk=0, rst=0;
    logic [2*IW*14-1:0] ia;
    logic [2*IW*32-1:0] idata;
    logic [10:0] da, wa;
    logic [255:0] ddata, wdata;
    logic [31:0] strobe;
    logic we;
    logic [THREADS-1:0] halted;
    logic [1:0] retire, drained, partial_event, write_blocked;
    logic [31:0] imem [2][256], dmem [1024];
    int scenario, parallel_retire, partial_retire, lsu_held_cycles, write_blocked_cycles;
    int illegal_rm=5;
    bit corrupt_reference;
    Gpu_partitionedCore #(
        .PARTITIONS(2), .SLICE_COUNT(SLICES), .LOAD_POLICY(LOAD_POLICY),
        .EXTERNAL_MEM(1), .RESET_STORAGE(1), .GLOBAL_MEM_LATENCY(7),
        .MEM_LINE_BYTES(32), .MEM_QUEUE_DEPTH(4),
        .RF_BANKS(RF_BANKS), .RF_BANK_READ_PORTS(RF_BANK_READ_PORTS),
        .RF_COLLECTOR_SLOTS(RF_COLLECTOR_SLOTS), .RF_LANE_WB_DEPTH(RF_LANE_WB_DEPTH),
        .FETCH_IBUF_WIDTH(FETCH_WIDTH),
        .RF_COLLECT_OVERLAP(RF_COLLECT_OVERLAP), .HEAD_INT_PRIORITY(HEAD_INT_PRIORITY),
        .RF_BANK_WRITE_PORTS(RF_BANK_WRITE_PORTS), .LOADS_PER_SLICE(LOADS_PER_SLICE),
        .WARP_SLICES(WARP_SLICES),.ISSUE_SLOTS(ISSUE_SLOTS), .FP_MOVE_PRIORITY(FP_MOVE_PRIORITY),
        .ICACHE(ICACHE), .ICACHE_SHARE(ICACHE_SHARE), .ICACHE_BANKS(ICACHE_BANKS),
        .ICACHE_MERGE(ICACHE_MERGE), .ICACHE_CAPACITY(ICACHE_CAPACITY),
        .ICACHE_REFILL_LATENCY(ICACHE_REFILL_LATENCY), .ICACHE_L0_PER_STREAM(ICACHE_L0_PER_STREAM),
        .FETCH_ALIGN(FETCH_ALIGN), .RF_READ_NETWORK(RF_READ_NETWORK), .RF_WRITE_NETWORK(RF_WRITE_NETWORK),
        .RF_NETWORK_GROUPS(RF_NETWORK_GROUPS), .RF_BANK_MAPPING(RF_BANK_MAPPING)
    ) dut (
        .i_clk(clk), .i_rst(rst), .i_imem_we(1'b0), .i_imem_waddr('0), .i_imem_wdata('0),
        .i_dmem_we(1'b0), .i_dmem_waddr('0), .i_dmem_wdata('0),
        .o_ext_imem_raddr(ia), .i_ext_imem_rdata(idata),
        .o_ext_dmem_raddr(da), .i_ext_dmem_rdata(ddata),
        .o_ext_dmem_we(we), .o_ext_dmem_waddr(wa), .o_ext_dmem_wdata(wdata),
        .o_ext_dmem_wstrb(strobe), .o_dbg_halted(halted), .o_dbg_retire_valid(retire)
    );
    for (genvar part=0; part<2; part++) begin : g_observe
        assign drained[part] = dut.g_partition[part].u_core.all_operations_drained;
        assign partial_event[part] = dut.g_partition[part].u_core.execute_fire &&
            dut.g_partition[part].u_core.group_mask_q != 4'hf &&
            dut.g_partition[part].u_core.group_mask_q != 0;
        assign write_blocked[part] = !dut.g_partition[part].u_core.rf_wb_ready;
        // BLOCKING remains blocking until FP load data actually reaches banks,
        // not just until the LSU has passed its response to the write queues.
        always @(posedge clk) if (rst && LOAD_POLICY==0 &&
            (|dut.g_partition[part].u_core.rf_load_pending_q[dut.g_partition[part].u_core.group_warp_q]))
            assert (!dut.g_partition[part].u_core.execute_fire)
                else $fatal(1,"BLOCKING issued before the FP load reached RF banks");
    end
    always #5 clk=~clk;
    always_ff @(posedge clk) begin
        for (int part=0; part<2; part++)
            for (int word=0; word<IW; word++)
                idata[(part*IW+word)*32+:32] <= ia[(part*IW+word)*14+:14] < 256
                    ? imem[part][ia[(part*IW+word)*14+:8]] : 32'h00100073;
        for (int w=0; w<P; w++)
            ddata[w*32+:32] <= int'(da)*P+w < 1024 ? dmem[int'(da)*P+w] : 32'hbad00000;
        if (rst && we) for (int b=0; b<32; b++)
            if (strobe[b] && int'(wa)*P+b/4 < 1024)
                dmem[int'(wa)*P+b/4][b%4*8+:8] <= wdata[b*8+:8];
    end
    always @(posedge clk) begin
        if (!rst) begin parallel_retire=0; partial_retire=0; lsu_held_cycles=0; write_blocked_cycles=0; end
        else begin
            if (&retire) parallel_retire++;
            partial_retire+=$countones(partial_event);
            write_blocked_cycles+=$countones(write_blocked);
            if (dut.common_rsp_valid && !dut.common_rsp_ready) lsu_held_cycles++;
        end
    end
    function automatic logic [31:0] addi(input int rd, rs, imm);
        return {12'(imm),5'(rs),3'b000,5'(rd),7'h13};
    endfunction
    function automatic logic [31:0] flw(input int rd, rs, imm);
        return {12'(imm),5'(rs),3'b010,5'(rd),7'h07};
    endfunction
    function automatic logic [31:0] store(input int rs2, rs1, imm, input bit fp);
        return {7'(imm>>5),5'(rs2),5'(rs1),3'b010,5'(imm),fp?7'h27:7'h23};
    endfunction
    function automatic logic [31:0] fma(input int rd, a, b, c);
        return {5'(c),2'b00,5'(b),5'(a),3'b000,5'(rd),7'h43};
    endfunction
    function automatic logic [31:0] fphelper(input int kind, rd, rs);
        return {7'(kind),5'b0,5'(rs),3'b000,5'(rd),7'h53};
    endfunction
    function automatic logic [31:0] exact_float(input int value);
        int exponent, magnitude;
        logic [31:0] significand;
        if (value==0) return 0;
        exponent=0; magnitude=value;
        while (magnitude>1) begin magnitude>>=1; exponent++; end
        significand=32'(value) << (23-exponent);
        return {1'b0,8'(127+exponent),significand[22:0]};
    endfunction
    task automatic prepare(input int test_id);
        @(negedge clk); rst=0; scenario=test_id;
        for (int k=0; k<1024; k++) dmem[k]=32'hdeadbeef;
        for (int t=0; t<THREADS; t++) dmem[64+t]=exact_float(t+1);
        for (int part=0; part<2; part++) begin
            int n;
            n=0;
            for (int k=0; k<256; k++) imem[part][k]=32'h00100073;
            imem[part][n++]=32'hf1402373; // csrr x6,mhartid
            imem[part][n++]={12'd2,5'd6,3'b001,5'd7,7'h13}; // x7=4*tid
            imem[part][n++]=addi(1,7,256);
            imem[part][n++]=addi(2,7,1024);
            imem[part][n++]=32'h40000a37; // x20=bits(2.0)
            imem[part][n++]=32'h3f800ab7; // x21=bits(1.0)
            imem[part][n++]=fphelper('h78,2,20); // fmv.w.x f2,x20
            imem[part][n++]=fphelper('h78,3,21); // fmv.w.x f3,x21
            imem[part][n++]=flw(1,1,0);
            imem[part][n++]=addi(10,6,3);
            imem[part][n++]=fphelper('h68,4,10); // fcvt.s.w f4,x10
            imem[part][n++]=fma(5,1,2,4); // f5=3*tid+5
            if (test_id==0) begin
                imem[part][n++]=store(5,2,0,1); // dependent FSW
                imem[part][n++]=fphelper('h70,12,5); // fmv.x.w x12,f5
                imem[part][n++]=store(12,2,128,0);
                imem[part][n++]=fphelper('h60,13,5); // fcvt.w.s x13,f5
                imem[part][n++]=store(13,2,256,0);
                imem[part][n++]=store(2,2,384,1);
                imem[part][n++]=fphelper('h78,5,20); // helper WAW replacement
                imem[part][n++]=fma(5,1,2,3); // f5=2*tid+3, destination reused
                imem[part][n++]=store(5,2,512,1);
                imem[part][n++]=32'h0000000f; // fence waits for queued stores
            end else if (test_id==1) begin
                imem[part][n++]=fphelper('h78,6,21); // f6=1
                imem[part][n++]={12'd1,5'd6,3'b111,5'd15,7'h13}; // andi x15,x6,1
                imem[part][n++]=32'h00078663; // beq x15,x0,+12
                imem[part][n++]=fphelper('h78,6,20); // odd lanes f6=2
                imem[part][n++]=32'h0080006f; // jal x0,+8
                imem[part][n++]=fma(6,5,2,3); // even lanes f6=6*tid+11
                imem[part][n++]=store(6,2,0,1);
                imem[part][n++]=store(5,2,128,1); // other destination preserved
            end else if (test_id==2) begin
                // No younger read forces completion: HALT itself must wait for
                // the result to leave backend and all common-RF write queues.
                imem[part][n++]=fma(7,1,2,3);
            end else if (test_id==3) begin
                // Reserved rounding mode remains an illegal instruction even
                // when decoder source-use bits request FP operands. It must
                // halt after older work drains, not wait forever for a
                // collector command that legal-instruction gating rejects.
                imem[part][n++]={7'b0000000,5'd2,5'd1,3'(illegal_rm),5'd8,7'h53};
                imem[part][n++]=store(5,2,0,1); // poison: must never execute
            end
            imem[part][n++]=32'h00100073;
        end
        repeat (4) @(posedge clk);
        @(negedge clk); rst=1;
    endtask
    initial begin
        corrupt_reference=$test$plusargs("CORRUPT_REFERENCE");
        for (int test_id=0; test_id<3; test_id++) begin
            int cycles;
            bit finished;
            prepare(test_id); finished=0; cycles=0;
            for (int cycle=0; cycle<30000; cycle++) begin
                @(posedge clk); #1; cycles++;
                if (&halted) begin finished=1; break; end
            end
            if (!finished) $fatal(1,"GPU RF timeout W=%0d case=%0d halted=%h",SLICES,test_id,halted);
            if (drained!==2'b11) $fatal(1,"HALT overtook outstanding operations");
            repeat (4) @(negedge clk);
            for (int t=0; t<THREADS; t++) begin
                logic [31:0] expected;
                expected=exact_float(test_id==1 ? (((t%2)!=0)?2:6*t+11) : 3*t+5);
                if (corrupt_reference && t==0) expected^=1;
                if (test_id<2 && dmem[256+t]!==expected)
                    $fatal(1,"RF case=%0d tid=%0d got=%h expected=%h",test_id,t,dmem[256+t],expected);
                if (test_id==0 && (dmem[288+t]!==exact_float(3*t+5) ||
                    dmem[320+t]!==32'(3*t+5) || dmem[352+t]!==32'h40000000 ||
                    dmem[384+t]!==exact_float(2*t+3))) $fatal(1,"FP helper/conversion/RAW/WAW result mismatch tid=%0d",t);
                if (test_id==1 && dmem[288+t]!==exact_float(3*t+5)) $fatal(1,"Masked write changed other FP destination");
            end
            if (parallel_retire==0) $fatal(1,"Independent partition concurrency was not exercised");
            if (test_id==1 && partial_retire==0) $fatal(1,"Divergent lane masks were not exercised");
            for (int k=0; k<1024; k++) $display("[gpu-common-rf-memory] %0d %0d %08x",test_id,k,dmem[k]);
            $display("[gpu-common-rf] {\"status\":\"PASS\",\"scenario\":%0d,\"warps\":%0d,\"banked\":%0d,\"cycles\":%0d,\"parallel_retire\":%0d,\"partial_retire\":%0d,\"lsu_held_cycles\":%0d,\"write_blocked_partition_cycles\":%0d}",
                test_id,SLICES,1,cycles,parallel_retire,partial_retire,lsu_held_cycles,write_blocked_cycles);
        end
        if ($test$plusargs("CHECK_ILLEGAL_RM")) begin
            for (int rm=5; rm<=6; rm++) begin
                bit finished;
                int cycles;
                illegal_rm=rm; prepare(3); finished=0; cycles=0;
                for (int cycle=0; cycle<30000; cycle++) begin
                    @(posedge clk); #1; cycles++;
                    if (&halted) begin finished=1; break; end
                end
                if (!finished || drained!==2'b11)
                    $fatal(1,"Illegal rounding-mode instruction failed to halt/drain rm=%0d",rm);
                repeat (4) @(negedge clk);
                for (int t=0; t<THREADS; t++)
                    if (dmem[256+t]!==32'hdeadbeef)
                        $fatal(1,"Instruction younger than illegal FP rounding mode executed rm=%0d tid=%0d",rm,t);
                $display("[gpu-common-rf-illegal] {\"status\":\"PASS\",\"rounding_mode\":%0d,\"warps\":%0d,\"banked\":%0d,\"cycles\":%0d}",
                    rm,SLICES,1,cycles);
            end
        end
        $finish;
    end
endmodule
