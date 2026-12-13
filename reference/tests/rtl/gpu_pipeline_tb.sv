/* verilator lint_off PINMISSING */
// Directed intra-warp pipelining bench of Gpu_partitionedCore (tools/checks/gpu/run_gpu_pipeline_checks.py).
// It runs one assembled program (+IMEM=<hex>, words) on an initial data image (+DMEM=<hex>, words) until every
// thread has halted, writes the data memory (+DUMP=<file>) and prints the pipelining events of the run, summed
// over the partitions ([pipe-tb], one JSON record):
//   pipe_collects       instructions that left the instruction buffer at collection (pipelined)
//   same_warp_overlaps  pipelined collections beside the pipelined replay of their own warp
//   pipe_replays        executed beats of pipelined instructions
//   war_present         cycles a presented instruction waits for an older pipelined reader of its destination
//   war_pair            the same for a pair destination (FP64 result)
//   war_mem             cycles the memory admission unit's FLW/FLD waits for an older pipelined reader
//   war_raw             cycles the raw head beside a replay waits for an older pipelined reader
//   credit_waits        cycles an FP request waits for a completion credit
//   div_slice_waits     cycles a DIV/SQRT waits for the requests of its slice
//   fma_div_waits       cycles a fixed-latency or empty-mask request waits for its slice (a DIV/SQRT of the
//                       slice in flight, or requests ahead of an empty-mask request)
//   max_slice_inflight  most FP requests of one slice in flight at once
//   csr_waits           cycles an FP CSR access waits for a pipelined instruction of its lanes in the collector
//   ssr_named, frep_body pipelined collections of an instruction naming f0-f2 with SSR, or of a stream whose
//                       FREP loop is active (both must stay 0: those instructions keep the one-instruction path)
module Gpu_pipeline_tb #(
    parameter int PARTITIONS = 1, SLICES = 2, WARP_SLICES = 1,
    parameter bit RF_COLLECT_OVERLAP = 0, HEAD_INT_PRIORITY = 0,
    parameter int LOADS_PER_SLICE = 1, ISSUE_SLOTS = 1, LOAD_POLICY = 1,
    parameter bit ENABLE_FP64 = 0, FREP = 0,
    parameter int BANKS = 8, READ_PORTS = 3, WRITE_PORTS = 1, COLLECTOR_SLOTS = 4,
    parameter int FETCH_WIDTH = 4, IBUF_DEPTH = 8, MEM_LATENCY = 3,
    parameter int GROUP_POLICY = 0,
    parameter bit SSR = 0,
    parameter int FP_MOVE_PRIORITY = 0,
    // 0: the core's default (max(SLICE_COUNT, 8) completion credits per partition).
    parameter int FP_CREDITS = 0
);
    localparam int THREADS = 4 * PARTITIONS * SLICES;
    localparam int IW = FETCH_WIDTH;
    localparam int WORDS = 16384;  // 64 KiB instruction and data memories
    localparam int CREDITS = (FP_CREDITS > 0) ? FP_CREDITS : ((SLICES > 8) ? SLICES : 8);
    logic clk = 0, rst = 0;
    logic [PARTITIONS*IW*14-1:0] ia;
    logic [PARTITIONS*IW*32-1:0] idata;
    logic [11:0] da, wa;
    logic [127:0] ddata, wdata;
    logic [15:0] strobe;
    logic we;
    logic [THREADS-1:0] halted;
    logic [31:0] imem [WORDS], dmem [WORDS];
    int cycles;

    Gpu_partitionedCore #(.PARTITIONS(PARTITIONS), .SLICE_COUNT(SLICES), .ENABLE_FP64(ENABLE_FP64),
        .FP64_FMA_UNITS(1), .FP64_DIVSQRT_UNITS(1), .FP_MAX_INFLIGHT(CREDITS),
        .EXTERNAL_MEM(1), .RESET_STORAGE(1), .GLOBAL_MEM_LATENCY(MEM_LATENCY),
        .MEM_LINE_BYTES(16), .RF_BANKS(BANKS), .RF_BANK_READ_PORTS(READ_PORTS),
        .RF_BANK_WRITE_PORTS(WRITE_PORTS), .RF_COLLECTOR_SLOTS(COLLECTOR_SLOTS), .LOAD_POLICY(LOAD_POLICY),
        .FETCH_IBUF_WIDTH(FETCH_WIDTH), .FETCH_IBUF_DEPTH(IBUF_DEPTH), .LSU_PIPELINED(1),
        .RF_COLLECT_OVERLAP(RF_COLLECT_OVERLAP), .HEAD_INT_PRIORITY(HEAD_INT_PRIORITY), .WARP_SLICES(WARP_SLICES),
        .ISSUE_SLOTS(ISSUE_SLOTS), .LOADS_PER_SLICE(LOADS_PER_SLICE), .FREP(FREP),
        .GROUP_POLICY(GROUP_POLICY), .SSR(SSR), .FP_MOVE_PRIORITY(FP_MOVE_PRIORITY)) dut (
        .i_clk(clk), .i_rst(rst), .i_imem_we(1'b0), .i_imem_waddr('0), .i_imem_wdata('0),
        .i_dmem_we(1'b0), .i_dmem_waddr('0), .i_dmem_wdata('0),
        .o_ext_imem_raddr(ia), .i_ext_imem_rdata(idata), .o_ext_dmem_raddr(da),
        .i_ext_dmem_rdata(ddata), .o_ext_dmem_we(we), .o_ext_dmem_waddr(wa),
        .o_ext_dmem_wdata(wdata), .o_ext_dmem_wstrb(strobe), .o_dbg_halted(halted));

    always #5 clk = ~clk;
    always_ff @(posedge clk) begin
        for (int w = 0; w < PARTITIONS*IW; w++) idata[w*32 +: 32] <= imem[ia[w*14 +: 14]];
        for (int w = 0; w < 4; w++) ddata[w*32 +: 32] <= dmem[da*4 + w];
        if (rst && we)
            for (int b = 0; b < 16; b++) if (strobe[b]) dmem[wa*4 + b/4][(b%4)*8 +: 8] <= wdata[b*8 +: 8];
    end

    // Pipelining events per partition.
    longint ev [PARTITIONS][14];
    for (genvar p = 0; p < PARTITIONS; p++) begin : g_obs
        localparam int B = (WARP_SLICES > 1) ? WARP_SLICES : 1;
        logic named, lp, csr_wait;
        always_comb begin
            named = 1'b0;
            if (SSR) begin
                if (dut.g_partition[p].u_core.o_cluster_rf_cmd_read_sources[0] && dut.g_partition[p].u_core.o_cluster_rf_cmd_rs1 <= 5'd2) named = 1'b1;
                if (dut.g_partition[p].u_core.o_cluster_rf_cmd_read_sources[1] && dut.g_partition[p].u_core.o_cluster_rf_cmd_rs2 <= 5'd2) named = 1'b1;
                if (dut.g_partition[p].u_core.o_cluster_rf_cmd_read_sources[2] && dut.g_partition[p].u_core.o_cluster_rf_cmd_rs3 <= 5'd2) named = 1'b1;
                if (dut.g_partition[p].u_core.pipe_rd <= 5'd2) named = 1'b1;
            end
            lp = FREP && dut.g_partition[p].u_core.lp_active[dut.g_partition[p].u_core.s_rsp_warp];
            // An FP CSR access presented while a pipelined instruction of its lanes is still in the collector.
            csr_wait = 1'b0;
            if (dut.g_partition[p].u_core.fetch_rsp_valid && !dut.g_partition[p].u_core.rf_replay &&
                dut.g_partition[p].u_core.dec.legal && dut.g_partition[p].u_core.dec.csr_fp)
                for (int e = 0; e < COLLECTOR_SLOTS; e++)
                    if (int'(dut.g_partition[p].u_core.pipe_stream_q[e]) == int'(dut.g_partition[p].u_core.group_warp_q) / B &&
                        (dut.g_partition[p].u_core.pipe_mask_q[e][(int'(dut.g_partition[p].u_core.group_warp_q) % B)*4 +: 4] &
                         dut.g_partition[p].u_core.group_mask_q) != '0)
                        csr_wait = 1'b1;
        end
        always @(posedge clk) if (rst) begin
            int most;
            if (dut.g_partition[p].u_core.pipe_collect) ev[p][0]++;
            if (dut.g_partition[p].u_core.pipe_collect && dut.g_partition[p].u_core.rf_overlap_candidate &&
                dut.g_partition[p].u_core.pipe_replay &&
                (int'(dut.g_partition[p].u_core.raw_fetch_rsp_warp) / ((WARP_SLICES > 1) ? WARP_SLICES : 1)) ==
                (int'(dut.g_partition[p].u_core.rf_snapshot.warp) / ((WARP_SLICES > 1) ? WARP_SLICES : 1))) ev[p][1]++;
            if (dut.g_partition[p].u_core.pipe_replay && dut.g_partition[p].u_core.execute_fire) ev[p][2]++;
            if (dut.g_partition[p].u_core.fetch_rsp_valid && dut.g_partition[p].u_core.war_hazard) begin
                ev[p][3]++;
                if (dut.g_partition[p].u_core.pair_rd) ev[p][4]++;
            end
            if (dut.g_partition[p].u_core.obs_war_mem) ev[p][5]++;
            if (dut.g_partition[p].u_core.obs_war_raw) ev[p][6]++;
            if (dut.g_partition[p].u_core.fp_req_valid && !dut.g_partition[p].u_core.u_fp_backend.capacity_available) ev[p][7]++;
            if (dut.g_partition[p].u_core.fp_req_valid && !dut.g_partition[p].u_core.u_fp_backend.warp_available) begin
                if (dut.g_partition[p].u_core.u_fp_backend.req_is_iter) ev[p][8]++;
                else ev[p][9]++;
            end
            most = 0;
            for (int s = 0; s < SLICES; s++)
                if (int'(dut.g_partition[p].u_core.u_fp_backend.slice_count_q[s]) > most)
                    most = int'(dut.g_partition[p].u_core.u_fp_backend.slice_count_q[s]);
            if (longint'(most) > ev[p][10]) ev[p][10] = longint'(most);
            if (dut.g_partition[p].u_core.pipe_collect && named) ev[p][11]++;
            if (dut.g_partition[p].u_core.pipe_collect && lp) ev[p][12]++;
            if (csr_wait) ev[p][13]++;
        end
    end

    initial begin
        string image, data, dump;
        int max_cycles, fd;
        bit finished;
        longint tot [14];
        cycles = 0;
        for (int p = 0; p < PARTITIONS; p++) for (int e = 0; e < 14; e++) ev[p][e] = 0;
        if (!$value$plusargs("MAX_CYCLES=%d", max_cycles)) max_cycles = 200000;
        for (int i = 0; i < WORDS; i++) begin
            imem[i] = 32'h00100073;
            dmem[i] = 32'h0;
        end
        assert($value$plusargs("IMEM=%s", image)) else $fatal(1, "+IMEM=<hex> required");
        assert($value$plusargs("DMEM=%s", data)) else $fatal(1, "+DMEM=<hex> required");
        assert($value$plusargs("DUMP=%s", dump)) else $fatal(1, "+DUMP=<file> required");
        $readmemh(image, imem);
        $readmemh(data, dmem);
        repeat (5) @(negedge clk);
        rst = 1;
        finished = 0;
        for (cycles = 0; cycles < max_cycles; cycles++) begin
            @(posedge clk); #1;
            if (&halted) begin
                finished = 1;
                break;
            end
        end
        if (!finished) $fatal(1, "GPU pipeline bench timeout after %0d cycles, halted=%h", cycles, halted);
        repeat (8) @(negedge clk);
        fd = $fopen(dump, "w");
        for (int i = 0; i < WORDS; i++) $fdisplay(fd, "%h", dmem[i]);
        $fclose(fd);
        for (int e = 0; e < 14; e++) begin
            tot[e] = 0;
            for (int p = 0; p < PARTITIONS; p++) tot[e] = (e == 10) ? ((ev[p][e] > tot[e]) ? ev[p][e] : tot[e]) : tot[e] + ev[p][e];
        end
        $display("[pipe-tb] {\"cycles\":%0d,\"threads\":%0d,\"credits\":%0d,\"pipe_collects\":%0d,\"same_warp_overlaps\":%0d,\"pipe_replays\":%0d,\"war_present\":%0d,\"war_pair\":%0d,\"war_mem\":%0d,\"war_raw\":%0d,\"credit_waits\":%0d,\"div_slice_waits\":%0d,\"fma_div_waits\":%0d,\"max_slice_inflight\":%0d,\"ssr_named\":%0d,\"frep_body\":%0d,\"csr_waits\":%0d}",
                 cycles, THREADS, CREDITS, tot[0], tot[1], tot[2], tot[3], tot[4], tot[5], tot[6], tot[7], tot[8],
                 tot[9], tot[10], tot[11], tot[12], tot[13]);
        $finish;
    end
endmodule
/* verilator lint_on PINMISSING */
