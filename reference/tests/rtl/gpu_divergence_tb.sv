/* verilator lint_off DECLFILENAME */
/* verilator lint_off PINMISSING */
// Directed GPU divergence check: where diverged PC groups reconverge under the scheduler's
// PC-group leader policy (GROUP_POLICY 0 round-robin, 1 min-PC), and forward progress of a
// spin-wait inside one warp.
//   CASE 0 (reconvergence): an if/else on the thread parity (the then side ends in a JAL to the
//     join J, the else side falls through to J), straight-line code after J, a uniform forward
//     branch, then a loop with a lane-dependent trip count (1..4), straight-line code after the
//     loop and another uniform forward branch. Every result is checked against a reference.
//   CASE 1 (spin-wait): even threads spin on a flag (a load and a backward branch at the lower
//     PCs) that their odd neighbour sets after a forward branch (higher PCs). Min-PC without its
//     guard never schedules the producer: the expected result is a timeout.
//   CASE 2 (FENCE before a barrier): odd threads branch straight to a barrier at a low PC; even
//     threads jump to a 20-trip loop at high PCs, execute a FENCE and then join the barrier, so the
//     barrier generation is collecting arrivals (odd lanes, possibly of the same warp) when the
//     FENCE executes. CASE 3: the same with FP64 instructions (fcvt.d.w, fadd.d, fcvt.w.d) in place
//     of the FENCE (FP64 hardware). Neither may wait for the collecting generation.
//   CASE 4/5 (a lane group halts while a barrier collects): odd threads reach a barrier at a low PC at
//     once. Threads with tid%4 == 0 (the halt group) count a short loop, store their result and halt,
//     by ECALL in partition 0 and by an illegal word in partition 1; threads with tid%4 == 2 (the late
//     group) count a loop and then join the barrier. CASE 4: the halt group (4 trips, lower PCs, so
//     min-PC runs it first) halts while the late group (30 trips) still has to reach the barrier; the
//     halt must not wait for the collecting generation, which then completes at the late group's
//     arrival. CASE 5: the late group (4 trips, lower PCs) arrives first and the halt group (30 trips)
//     halts last: the collecting generation must complete when the lanes it still waits for have halted,
//     without another arrival.
// +TRACE prints every scheduler stream start and every executed instruction (cycle, partition,
// warp, instruction index, lane mask). The summary line counts executed instructions, those with a
// lane mask below the warp's live lanes, and stream starts.
module Gpu_divergence_tb #(
    parameter int SLICES = 1,
    parameter int CASE = 0,
    parameter int GROUP_POLICY = 0,
    parameter int MINPC_GUARD = 64,
    parameter int TIMEOUT = 20000,
    parameter bit ENABLE_FP64 = (CASE == 3),
    parameter int FP_MOVE_PRIORITY = 0
);
    localparam int P = 8, LANES = 4, THREADS = P*SLICES;
    localparam int IW = 4;
    logic clk=0, rst=0;
    logic [2*IW*14-1:0] ia;
    logic [2*IW*32-1:0] idata;
    logic [10:0] da, wa;
    logic [255:0] ddata, wdata;
    logic [31:0] strobe;
    logic we;
    logic [THREADS-1:0] halted;
    logic [31:0] imem [256], dmem [1024];
    int executed, partial, starts, guard_fires;
    logic [1:0] guard;
    Gpu_partitionedCore #(
        .PARTITIONS(2), .SLICE_COUNT(SLICES), .LOAD_POLICY(1),
        .EXTERNAL_MEM(1), .RESET_STORAGE(1), .GLOBAL_MEM_LATENCY(3),
        .MEM_LINE_BYTES(32), .MEM_QUEUE_DEPTH(4),
        .FETCH_IBUF_WIDTH(IW), .FETCH_IBUF_DEPTH(8),
        .GROUP_POLICY(GROUP_POLICY), .MINPC_GUARD(MINPC_GUARD), .FP_MOVE_PRIORITY(FP_MOVE_PRIORITY),
        .ENABLE_FP64(ENABLE_FP64), .FP64_FMA_UNITS(1), .FP64_DIVSQRT_UNITS(1)
    ) dut (
        .i_clk(clk), .i_rst(rst), .i_imem_we(1'b0), .i_imem_waddr('0), .i_imem_wdata('0),
        .i_dmem_we(1'b0), .i_dmem_waddr('0), .i_dmem_wdata('0),
        .o_ext_imem_raddr(ia), .i_ext_imem_rdata(idata),
        .o_ext_dmem_raddr(da), .i_ext_dmem_rdata(ddata),
        .o_ext_dmem_we(we), .o_ext_dmem_waddr(wa), .o_ext_dmem_wdata(wdata),
        .o_ext_dmem_wstrb(strobe), .o_dbg_halted(halted), .o_dbg_issue_guard(guard)
    );
    always #5 clk=~clk;
    always_ff @(posedge clk) begin
        for (int word=0; word<2*IW; word++)
            idata[word*32+:32] <= ia[word*14+:14] < 256 ? imem[ia[word*14+:8]] : 32'h00100073;
        for (int w=0; w<P; w++)
            ddata[w*32+:32] <= int'(da)*P+w < 1024 ? dmem[int'(da)*P+w] : 32'hbad00000;
        if (rst && we) for (int b=0; b<32; b++)
            if (strobe[b] && int'(wa)*P+b/4 < 1024)
                dmem[int'(wa)*P+b/4][b%4*8+:8] <= wdata[b*8+:8];
    end

    // Observation (both partitions): executed instructions with their lane masks, the live lanes
    // of their warp, and scheduler stream starts.
    logic [1:0] fire, start;
    logic [LANES-1:0] fire_mask [2], live [2], start_mask [2];
    logic [15:0] fire_pc [2], start_pc [2];
    int fire_warp [2], start_warp [2];
    for (genvar part=0; part<2; part++) begin : g_observe
        assign fire[part] = dut.g_partition[part].u_core.execute_fire &&
                            dut.g_partition[part].u_core.group_mask_q != 0;
        assign fire_mask[part] = dut.g_partition[part].u_core.group_mask_q;
        assign fire_pc[part] = 16'(dut.g_partition[part].u_core.group_pc_q);
        assign fire_warp[part] = int'(dut.g_partition[part].u_core.group_warp_q);
        assign live[part] = ~dut.g_partition[part].u_core.halted_q[
            int'(dut.g_partition[part].u_core.group_warp_q)*LANES +: LANES];
        assign start[part] = dut.g_partition[part].u_core.sched_advance;
        assign start_mask[part] = dut.g_partition[part].u_core.sched_group_mask;
        assign start_pc[part] = 16'(dut.g_partition[part].u_core.sched_group_pc);
        assign start_warp[part] = int'(dut.g_partition[part].u_core.sched_group_warp);
    end
    int cycle_count;
    bit trace;
    initial trace=$test$plusargs("TRACE");
    always @(posedge clk) begin
        if (!rst) begin executed=0; partial=0; starts=0; guard_fires=0; cycle_count=0; end
        else begin
            cycle_count++;
            guard_fires+=$countones(guard);
            for (int part=0; part<2; part++) begin
                if (start[part]) begin
                    starts++;
                    if (trace) $display("[trace] %0d S p%0d w%0d i%0d m%b", cycle_count, part,
                                        start_warp[part], start_pc[part]/4, start_mask[part]);
                end
                if (fire[part]) begin
                    executed++;
                    if (fire_mask[part] != live[part]) partial++;
                    if (trace) $display("[trace] %0d X p%0d w%0d i%0d m%b", cycle_count, part,
                                        fire_warp[part], fire_pc[part]/4, fire_mask[part]);
                end
            end
        end
    end

    function automatic logic [31:0] itype(input int imm, rs1, f3, rd, op);
        return {12'(imm),5'(rs1),3'(f3),5'(rd),7'(op)};
    endfunction
    function automatic logic [31:0] add(input int rd, rs1, rs2);
        return {7'b0,5'(rs2),5'(rs1),3'b000,5'(rd),7'h33};
    endfunction
    function automatic logic [31:0] branch(input int f3, rs1, rs2, offset);
        logic [12:0] imm;
        imm=13'(offset);
        return {imm[12],imm[10:5],5'(rs2),5'(rs1),3'(f3),imm[4:1],imm[11],7'h63};
    endfunction
    function automatic logic [31:0] jal(input int rd, offset);
        logic [20:0] imm;
        imm=21'(offset);
        return {imm[20],imm[10:1],imm[11],imm[19:12],5'(rd),7'h6f};
    endfunction
    function automatic logic [31:0] sw(input int rs2, rs1, imm);
        return {7'(imm>>5),5'(rs2),5'(rs1),3'b010,5'(imm),7'h23};
    endfunction
    function automatic logic [31:0] lw(input int rd, rs1, imm);
        return itype(imm,rs1,2,rd,'h03);
    endfunction
    // CASE 4/5: trip counts of the halt group and the late group.
    localparam int HALT_TRIPS = (CASE == 5) ? 30 : 4;
    localparam int LATE_TRIPS = (CASE == 5) ? 4 : 30;

    // Two passes: the first records label positions, the second emits.
    int label [8];
    task automatic emit_program();
        int n;
        for (int pass=0; pass<2; pass++) begin
            n=0;
            imem[n++]=32'hf1402373;                   // 0  csrr x6,mhartid
            imem[n++]=itype(2,6,1,7,'h13);            // 1  x7=4*tid
            imem[n++]=itype(1024,7,0,2,'h13);         // 2  x2=1024+4*tid (result)
            imem[n++]=itype(1,6,7,13,'h13);           // 3  x13=tid&1
            imem[n++]=itype(0,0,0,11,'h13);           // 4  acc=0
            if (CASE == 0) begin
                imem[n]=branch(3'b001,13,0,(label[0]-n)*4); n++; // 5  bne x13,x0,else
                imem[n++]=itype(100,11,0,11,'h13);    // 6  then: acc+=100
                imem[n++]=itype(1,11,0,11,'h13);      // 7        acc+=1
                imem[n]=jal(0,(label[1]-n)*4); n++;   // 8        j join
                label[0]=n;
                imem[n++]=itype(1000,11,0,11,'h13);   // 9  else: acc+=1000
                imem[n++]=itype(2,11,0,11,'h13);      // 10       acc+=2
                label[1]=n;                           //    join J:
                imem[n++]=itype(3,11,0,11,'h13);      // 11 acc+=3
                imem[n++]=itype(4,11,0,11,'h13);      // 12 acc+=4
                imem[n++]=itype(5,11,0,11,'h13);      // 13 acc+=5
                imem[n++]=itype(6,11,0,11,'h13);      // 14 acc+=6
                imem[n]=branch(3'b100,6,0,(label[3]-n)*4); n++; // 15 blt tid,x0,never (uniform)
                imem[n++]=itype(3,6,7,10,'h13);       // 16 x10=tid&3
                imem[n++]=itype(1,10,0,10,'h13);      // 17 trip=x10+1
                imem[n++]=itype(0,0,0,12,'h13);       // 18 i=0
                label[2]=n;                           //    loop:
                imem[n++]=itype(1,12,0,12,'h13);      // 19   i++
                imem[n++]=add(11,11,12);              // 20   acc+=i
                imem[n]=branch(3'b100,12,10,(label[2]-n)*4); n++; // 21 blt i,trip,loop
                imem[n++]=itype(7,11,0,11,'h13);      // 22 acc+=7
                imem[n++]=itype(8,11,0,11,'h13);      // 23 acc+=8
                imem[n++]=itype(9,11,0,11,'h13);      // 24 acc+=9
                imem[n++]=itype(10,11,0,11,'h13);     // 25 acc+=10
                imem[n]=branch(3'b100,6,0,(label[3]-n)*4); n++; // 26 blt tid,x0,never (uniform)
                imem[n++]=sw(11,2,0);                 // 27 result
                imem[n++]=32'h00100073;               // 28 ebreak
                label[3]=n;                           //    never:
                imem[n++]=32'h00100073;               // 29 ebreak
            end else if (CASE == 2 || CASE == 3) begin
                imem[n]=branch(3'b001,13,0,(label[0]-n)*4); n++; // 5  bne x13,x0,barrier (odd)
                imem[n]=jal(0,(label[1]-n)*4); n++;   // 6  j work (even)
                label[0]=n;                           //    barrier:
                imem[n++]=32'h0000000b;               // 7  barrier
                imem[n++]=itype(7,11,0,11,'h13);      // 8  acc+=7
                imem[n++]=sw(11,2,0);                 // 9  result
                imem[n++]=32'h00100073;               // 10 ebreak
                label[1]=n;                           //    work (even threads):
                imem[n++]=itype(20,0,0,12,'h13);      // 11 i=20
                label[2]=n;                           //    loop:
                imem[n++]=itype(1,11,0,11,'h13);      // 12   acc+=1
                imem[n++]=itype(-1,12,0,12,'h13);     // 13   i--
                imem[n]=branch(3'b001,12,0,(label[2]-n)*4); n++; // 14 bne i,x0,loop
                if (CASE == 2) begin
                    imem[n++]=32'h0ff0000f;           // 15 fence
                end else begin
                    imem[n++]={7'h69,5'd0,5'd11,3'b000,5'd2,7'h53}; // 15 fcvt.d.w f2,x11 (doubles in even pairs)
                    imem[n++]={7'h01,5'd2,5'd2,3'b000,5'd4,7'h53};  // 16 fadd.d f4,f2,f2
                    imem[n++]={7'h61,5'd0,5'd4,3'b001,5'd11,7'h53}; // 17 fcvt.w.d x11,f4,rtz
                end
                imem[n]=jal(0,(label[0]-n)*4); n++;   //    j barrier
            end else if (CASE == 4 || CASE == 5) begin
                imem[n]=branch(3'b001,13,0,(label[0]-n)*4); n++; // 5  bne x13,x0,barrier (odd)
                imem[n++]=itype(2,6,7,14,'h13);       // 6  x14=tid&2
                imem[n]=jal(0,(label[1]-n)*4); n++;   // 7  j work (even)
                label[0]=n;                           //    barrier:
                imem[n++]=32'h0000000b;               // 8  barrier
                imem[n++]=itype(7,11,0,11,'h13);      // 9  acc+=7
                imem[n++]=sw(11,2,0);                 // 10 result
                imem[n++]=32'h00100073;               // 11 ebreak
                label[1]=n;                           //    work: the first group at the lower PCs
                // CASE 4: tid%4 == 2 (late) goes to the second group; CASE 5: tid%4 == 0 (halt) does.
                imem[n]=branch(CASE == 4 ? 3'b001 : 3'b000,14,0,(label[2]-n)*4); n++;
                for (int group=0; group<2; group++) begin
                    bit halt_group;
                    int trips, top;
                    halt_group=(CASE == 4) == (group == 0);
                    trips=halt_group ? HALT_TRIPS : LATE_TRIPS;
                    if (group == 1) label[2]=n;       //    second group:
                    imem[n++]=itype(trips,0,0,12,'h13); //  i=trips
                    top=n;                            //    loop:
                    imem[n++]=itype(1,11,0,11,'h13);  //      acc+=1
                    imem[n++]=itype(-1,12,0,12,'h13); //      i--
                    imem[n]=branch(3'b001,12,0,(top-n)*4); n++; // bne i,x0,loop
                    if (halt_group) begin
                        imem[n++]=sw(11,2,0);         //    result
                        imem[n++]=itype(4,6,7,15,'h13); //  x15=tid&4 (partition 1)
                        imem[n]=branch(3'b001,15,0,8); n++; // bne x15,x0,illegal
                        imem[n++]=32'h00000073;       //    ecall (partition 0)
                        imem[n++]=32'h00000000;       //    illegal word (partition 1)
                    end else begin
                        imem[n]=jal(0,(label[0]-n)*4); n++; // j barrier
                    end
                end
            end else begin
                imem[n++]=itype(-2,6,7,8,'h13);       // 5  x8=tid&~1 (the pair's flag)
                imem[n++]=itype(2,8,1,8,'h13);        // 6  x8=4*(tid&~1)
                imem[n]=branch(3'b001,13,0,(label[0]-n)*4); n++; // 7 bne x13,x0,producer
                label[1]=n;                           //    spin (even threads):
                imem[n++]=lw(20,8,1536);              // 8    x20=flag
                imem[n]=branch(3'b000,20,0,(label[1]-n)*4); n++; // 9 beq x20,x0,spin
                imem[n++]=itype(0,20,0,11,'h13);      // 10   acc=flag
                imem[n]=jal(0,(label[2]-n)*4); n++;   // 11   j join
                label[0]=n;                           //    producer (odd threads):
                imem[n++]=itype(1000,6,0,9,'h13);     // 12   x9=tid+1000
                imem[n++]=sw(9,8,1536);               // 13   flag=x9
                imem[n++]=itype(0,9,0,11,'h13);       // 14   acc=x9
                label[2]=n;                           //    join:
                imem[n++]=sw(11,2,0);                 // 15 result
                imem[n++]=32'h00100073;               // 16 ebreak
            end
        end
    endtask

    function automatic int expected(input int t);
        int acc, trip;
        if (CASE == 0) begin
            trip=(t&3)+1;
            acc=((t&1) ? 1002 : 101) + 3+4+5+6 + trip*(trip+1)/2 + 7+8+9+10;
        end else if (CASE == 2 || CASE == 3) begin
            acc=(t&1) ? 7 : (CASE == 2 ? 20 : 40) + 7;
        end else if (CASE == 4 || CASE == 5) begin
            acc=(t&1) ? 7 : ((t&2) ? LATE_TRIPS + 7 : HALT_TRIPS);
        end else begin
            acc=(t|1)+1000;
        end
        return acc;
    endfunction

    initial begin
        bit finished;
        int errors;
        bit corrupt;
        corrupt=$test$plusargs("CORRUPT_REFERENCE");
        for (int k=0; k<256; k++) imem[k]=32'h00100073;
        for (int k=0; k<1024; k++) dmem[k]=32'hdeadbeef;
        for (int k=384; k<384+THREADS; k++) dmem[k]=0;          // flags (byte 1536 and up)
        emit_program();
        repeat (4) @(posedge clk);
        @(negedge clk); rst=1;
        finished=0;
        for (int cycle=0; cycle<TIMEOUT; cycle++) begin
            @(posedge clk); #1;
            if (&halted) begin finished=1; break; end
        end
        if (!finished) begin
            $display("[gpu-divergence] {\"status\":\"TIMEOUT\",\"case\":%0d,\"policy\":%0d,\"guard\":%0d,\"warps\":%0d,\"cycles\":%0d,\"executed\":%0d,\"partial\":%0d,\"starts\":%0d,\"guard_fires\":%0d}",
                CASE,GROUP_POLICY,MINPC_GUARD,SLICES,cycle_count,executed,partial,starts,guard_fires);
            $fatal(1,"GPU divergence timeout case=%0d policy=%0d guard=%0d halted=%h",CASE,GROUP_POLICY,MINPC_GUARD,halted);
        end
        repeat (8) @(negedge clk);
        errors=0;
        for (int t=0; t<THREADS; t++) begin
            int want;
            want=expected(t) ^ ((corrupt && t==0) ? 1 : 0);
            if (dmem[256+t]!==32'(want)) begin
                if (errors<4) $display("FAIL tid=%0d result=%0d expected=%0d",t,dmem[256+t],want);
                errors++;
            end
        end
        if (errors!=0) $fatal(1,"GPU divergence mismatches=%0d",errors);
        if (partial==0) $fatal(1,"Divergent lane masks were not exercised");
        $display("[gpu-divergence] {\"status\":\"PASS\",\"case\":%0d,\"policy\":%0d,\"guard\":%0d,\"warps\":%0d,\"cycles\":%0d,\"executed\":%0d,\"partial\":%0d,\"starts\":%0d,\"guard_fires\":%0d}",
            CASE,GROUP_POLICY,MINPC_GUARD,SLICES,cycle_count,executed,partial,starts,guard_fires);
        $finish;
    end
endmodule
/* verilator lint_on PINMISSING */
/* verilator lint_on DECLFILENAME */
