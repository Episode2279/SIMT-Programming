/* verilator lint_off DECLFILENAME */
/* verilator lint_off PINMISSING */
// Directed GPU front-end check: integer control flow with lane divergence.
// Per thread: a backward-branch loop with a tid-dependent trip count, a
// forward if/else joined by a forward JAL, a JAL call and JALR return, a
// Collatz walk (nested forward branches, backward JAL), a barrier, and a
// post-barrier load of the neighbour's result. Every value is checked in
// memory against a reference computed here; the same program runs with the
// instruction-buffer width/depth variants (banked RF; prediction and bypass are fixed).
module Gpu_ibuf_control_tb #(
    parameter int SLICES = 2,
    parameter int FETCH_WIDTH = 4,
    parameter int DEPTH = 8,
    parameter int GROUP_POLICY = 0,
    parameter int FP_MOVE_PRIORITY = 0
);
    localparam int P = 8, THREADS = P*SLICES;
    localparam int IW = FETCH_WIDTH;
    logic clk=0, rst=0;
    logic [2*IW*14-1:0] ia;
    logic [2*IW*32-1:0] idata;
    logic [10:0] da, wa;
    logic [255:0] ddata, wdata;
    logic [31:0] strobe;
    logic we;
    logic [THREADS-1:0] halted;
    logic [31:0] imem [256], dmem [1024];
    int partial_issue;
    Gpu_partitionedCore #(
        .PARTITIONS(2), .SLICE_COUNT(SLICES), .LOAD_POLICY(1),
        .EXTERNAL_MEM(1), .RESET_STORAGE(1), .GLOBAL_MEM_LATENCY(3),
        .MEM_LINE_BYTES(32), .MEM_QUEUE_DEPTH(4),
        .FETCH_IBUF_WIDTH(FETCH_WIDTH), .FETCH_IBUF_DEPTH(DEPTH), .GROUP_POLICY(GROUP_POLICY),
        .FP_MOVE_PRIORITY(FP_MOVE_PRIORITY)
    ) dut (
        .i_clk(clk), .i_rst(rst), .i_imem_we(1'b0), .i_imem_waddr('0), .i_imem_wdata('0),
        .i_dmem_we(1'b0), .i_dmem_waddr('0), .i_dmem_wdata('0),
        .o_ext_imem_raddr(ia), .i_ext_imem_rdata(idata),
        .o_ext_dmem_raddr(da), .i_ext_dmem_rdata(ddata),
        .o_ext_dmem_we(we), .o_ext_dmem_waddr(wa), .o_ext_dmem_wdata(wdata),
        .o_ext_dmem_wstrb(strobe), .o_dbg_halted(halted)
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
    logic [1:0] partial_event;
    for (genvar part=0; part<2; part++) begin : g_observe
        assign partial_event[part] = dut.g_partition[part].u_core.execute_fire &&
            dut.g_partition[part].u_core.group_mask_q != 4'hf &&
            dut.g_partition[part].u_core.group_mask_q != 0;
    end
    always @(posedge clk) begin
        if (!rst) partial_issue=0;
        else partial_issue+=$countones(partial_event);
    end

    function automatic logic [31:0] itype(input int imm, rs1, f3, rd, op);
        return {12'(imm),5'(rs1),3'(f3),5'(rd),7'(op)};
    endfunction
    function automatic logic [31:0] add(input int rd, rs1, rs2);
        return {7'b0,5'(rs2),5'(rs1),3'b000,5'(rd),7'h33};
    endfunction
    function automatic logic [31:0] shift(input int rd, rs1, shamt, input bit right);
        return {7'b0,5'(shamt),5'(rs1),right?3'b101:3'b001,5'(rd),7'h13};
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

    // Two passes: the first records label positions, the second emits.
    int label [16];
    task automatic emit_program();
        int n;
        for (int pass=0; pass<2; pass++) begin
            n=0;
            imem[n++]=32'hf1402373;                   // csrr x6,mhartid
            imem[n++]=shift(7,6,2,0);                 // x7=4*tid
            imem[n++]=itype(1024,7,0,2,'h13);         // x2=1024+4*tid
            imem[n++]=itype(7,6,7,10,'h13);           // x10=tid&7
            imem[n++]=itype(1,10,0,10,'h13);          // trip=x10+1
            imem[n++]=itype(0,0,0,11,'h13);           // acc=0
            imem[n++]=itype(0,0,0,12,'h13);           // i=0
            label[0]=n;                               // loop:
            imem[n++]=add(11,11,12);                  //   acc+=i
            imem[n++]=itype(3,11,0,11,'h13);          //   acc+=3
            imem[n++]=itype(1,12,0,12,'h13);          //   i++
            imem[n]=branch(3'b100,12,10,(label[0]-n)*4); n++;  // blt i,trip,loop
            imem[n++]=itype(1,6,7,13,'h13);           // x13=tid&1
            imem[n]=branch(3'b001,13,0,(label[1]-n)*4); n++;   // bne x13,x0,odd
            imem[n++]=itype(100,11,0,11,'h13);        // even: acc+=100
            imem[n]=jal(0,(label[2]-n)*4); n++;       // j join
            label[1]=n;                               // odd:
            imem[n++]=itype(1000,11,0,11,'h13);       //   acc+=1000
            label[2]=n;                               // join:
            imem[n]=jal(1,(label[3]-n)*4); n++;       // call double
            imem[n++]=sw(11,2,0);                     // result A
            imem[n++]=itype(1,6,0,14,'h13);           // x=tid+1
            imem[n++]=itype(0,0,0,15,'h13);           // steps=0
            imem[n++]=itype(1,0,0,16,'h13);           // one=1
            label[4]=n;                               // collatz:
            imem[n]=branch(3'b000,14,16,(label[5]-n)*4); n++;  // beq x,one,done
            imem[n++]=itype(1,14,7,17,'h13);          //   x17=x&1
            imem[n]=branch(3'b000,17,0,(label[6]-n)*4); n++;   // beq x17,x0,even
            imem[n++]=shift(18,14,1,0);               //   x18=2x
            imem[n++]=add(14,18,14);                  //   x=3x
            imem[n++]=itype(1,14,0,14,'h13);          //   x=3x+1
            imem[n]=jal(0,(label[7]-n)*4); n++;       //   j next
            label[6]=n;
            imem[n++]=shift(14,14,1,1);               //   even: x>>=1
            label[7]=n;
            imem[n++]=itype(1,15,0,15,'h13);          //   steps++
            imem[n]=jal(0,(label[4]-n)*4); n++;       //   j collatz (backward JAL)
            label[5]=n;                               // done:
            imem[n++]=sw(15,2,256);                   // Collatz steps
            imem[n++]=32'h0000000b;                   // barrier
            imem[n++]=itype(1,6,4,19,'h13);           // x19=tid^1
            imem[n++]=shift(19,19,2,0);               // 4*(tid^1)
            imem[n++]=itype(1024,19,2,20,'h03);       // lw x20,1024(x19)
            imem[n++]=sw(20,2,512);                   // neighbour's result A
            imem[n++]=32'h00100073;                   // ebreak
            label[3]=n;                               // double:
            imem[n++]=shift(11,11,1,0);               //   acc<<=1
            imem[n++]=itype(0,1,0,0,'h67);            //   ret
        end
    endtask

    function automatic int result_a(input int t);
        int trip, acc;
        trip=(t&7)+1;
        acc=trip*(trip-1)/2+3*trip;
        acc+=(t&1) ? 1000 : 100;
        return 2*acc;
    endfunction
    function automatic int collatz(input int t);
        int x, steps;
        x=t+1; steps=0;
        while (x!=1) begin x=(x&1) ? 3*x+1 : x/2; steps++; end
        return steps;
    endfunction

    initial begin
        bit finished;
        int cycles, errors;
        bit corrupt;
        corrupt=$test$plusargs("CORRUPT_REFERENCE");
        for (int k=0; k<256; k++) imem[k]=32'h00100073;
        for (int k=0; k<1024; k++) dmem[k]=32'hdeadbeef;
        emit_program();
        repeat (4) @(posedge clk);
        @(negedge clk); rst=1;
        finished=0; cycles=0;
        for (int cycle=0; cycle<200000; cycle++) begin
            @(posedge clk); #1; cycles++;
            if (&halted) begin finished=1; break; end
        end
        if (!finished) $fatal(1,"GPU control timeout W=%0d halted=%h",SLICES,halted);
        repeat (8) @(negedge clk);
        errors=0;
        for (int t=0; t<THREADS; t++) begin
            int expected_a;
            expected_a=result_a(t) ^ ((corrupt && t==0) ? 1 : 0);
            if (dmem[256+t]!==32'(expected_a) || dmem[320+t]!==32'(collatz(t)) ||
                dmem[384+t]!==32'(result_a(t^1))) begin
                if (errors<4) $display("FAIL tid=%0d A=%0d expected=%0d steps=%0d expected=%0d neighbour=%0d expected=%0d",
                    t,dmem[256+t],expected_a,dmem[320+t],collatz(t),dmem[384+t],result_a(t^1));
                errors++;
            end
        end
        if (errors!=0) $fatal(1,"GPU control mismatches=%0d",errors);
        if (partial_issue==0) $fatal(1,"Divergent lane masks were not exercised");
        $display("[gpu-ibuf-control] {\"status\":\"PASS\",\"group_policy\":%0d,\"warps\":%0d,\"fetch_ibuf\":%0d,\"width\":%0d,\"depth\":%0d,\"predict\":%0d,\"bypass\":%0d,\"banked\":%0d,\"cycles\":%0d,\"partial_issue\":%0d}",
            GROUP_POLICY,SLICES,1,FETCH_WIDTH,DEPTH,1,1,1,cycles,partial_issue);
        $finish;
    end
endmodule
/* verilator lint_on PINMISSING */
/* verilator lint_on DECLFILENAME */
