/* verilator lint_off PINMISSING */
/* verilator lint_off UNUSEDSIGNAL */
// Directed and random SSR checks of Gpu_partitionedCore (SSR=1; tools/checks/gpu/run_gpu_ssr_checks.py).
// The program (+IMEM, $readmemh words) and the initial data memory (+DMEM, 64 KiB as words) come from the
// check script; every thread ends with ebreak. The run ends when all lanes have halted (+MAX_CYCLES
// bounds it); the data memory is then dumped to +DUMP and the halted lanes, cycles and SSR event counts
// are printed as one [gpu-ssr-tb] JSON line. Backpressure: +GPU_RSP_STALL=<percent> (Gpu_partitionedCore)
// withholds the common LSU's responses at random cycles (+SEED).
module Gpu_ssr_tb #(
    parameter int PARTITIONS = 2,
    parameter int SLICES = 4,
    parameter int WARP_SLICES = 2,
    parameter int LOADS_PER_SLICE = 4,
    parameter bit ENABLE_FP64 = 1,
    parameter bit HEAD_INT_PRIORITY = 1,
    parameter bit SSR = 1,
    parameter int GROUP_POLICY = 0,
    // 1 (the fair point since 11-13): a simple FP-register write goes before the FP backend's result.
    parameter int FP_MOVE_PRIORITY = 0
);
    localparam int THREADS = 4 * PARTITIONS * SLICES;
    localparam int IW = 4;
    localparam int IWORDS = 4096, DWORDS = 16384;
    localparam int SLICE_W = SLICES > 1 ? $clog2(SLICES) : 1;
    localparam int STREAMS = SLICES / (WARP_SLICES > 1 ? WARP_SLICES : 1);
    logic clk = 0, rst = 0;
    logic [PARTITIONS*IW*14-1:0] ia;
    logic [PARTITIONS*IW*32-1:0] idata;
    logic [11:0] da, wa;
    logic [127:0] ddata, wdata;
    logic [15:0] strobe;
    logic we;
    logic [THREADS-1:0] halted;
    logic [31:0] imem [IWORDS], dmem [DWORDS];

    Gpu_partitionedCore #(.PARTITIONS(PARTITIONS), .SLICE_COUNT(SLICES), .ENABLE_FP64(ENABLE_FP64),
        .FP64_FMA_UNITS(1), .FP64_DIVSQRT_UNITS(1), .EXTERNAL_MEM(1), .RESET_STORAGE(1),
        .GLOBAL_MEM_LATENCY(3), .MEM_LINE_BYTES(16), .RF_BANKS(8), .RF_BANK_READ_PORTS(3),
        .RF_BANK_WRITE_PORTS(2), .RF_COLLECTOR_SLOTS(6), .LOAD_POLICY(1), .FETCH_IBUF_WIDTH(IW),
        .LSU_PIPELINED(1), .RF_COLLECT_OVERLAP(1), .HEAD_INT_PRIORITY(HEAD_INT_PRIORITY), .WARP_SLICES(WARP_SLICES),
        .ISSUE_SLOTS(1), .LOADS_PER_SLICE(LOADS_PER_SLICE), .SSR(SSR), .INSN_ADDR(16), .DATA_ADDR(16),
        .GROUP_POLICY(GROUP_POLICY), .FP_MOVE_PRIORITY(FP_MOVE_PRIORITY))
    dut (.i_clk(clk), .i_rst(rst), .i_imem_we(1'b0), .i_imem_waddr('0), .i_imem_wdata('0),
        .i_dmem_we(1'b0), .i_dmem_waddr('0), .i_dmem_wdata('0),
        .o_ext_imem_raddr(ia), .i_ext_imem_rdata(idata), .o_ext_dmem_raddr(da),
        .i_ext_dmem_rdata(ddata), .o_ext_dmem_we(we), .o_ext_dmem_waddr(wa),
        .o_ext_dmem_wdata(wdata), .o_ext_dmem_wstrb(strobe), .o_dbg_halted(halted));

    always #5 clk = ~clk;
    always_ff @(posedge clk) begin
        for (int w = 0; w < PARTITIONS*IW; w++)
            idata[w*32 +: 32] <= ia[w*14 +: 14] < IWORDS ? imem[ia[w*14 +: 14]] : 32'h00100073;
        for (int w = 0; w < 4; w++) ddata[w*32 +: 32] <= dmem[da*4 + w];
        if (rst && we)
            for (int b = 0; b < 16; b++)
                if (strobe[b]) dmem[wa*4 + b/4][(b%4)*8 +: 8] <= wdata[b*8 +: 8];
    end

    // Random backpressure on each partition's LSU response and request handshakes.
    int seed = 1;
    longint unsigned cycles = 0;
    // Observation (passive): SSR events and, per (context, stream) candidate of the engine, the longest
    // run of cycles in which it was offered-ready but not taken (fairness across contexts).
    longint unsigned n_take [3], n_req, n_rsp, n_push, n_pop, n_yield_ssr, n_wide_ssr, n_replay_ssr;
    longint unsigned n_stall_wait, n_rsp_held, n_req_held, n_overlap_ssr, n_req_lanes;
    // FP_MOVE_PRIORITY: cycles in which a simple FP-register write went first while a backend result waited.
    longint unsigned n_move_first;
    int max_wait = 0;
    // Response backpressure: +GPU_RSP_STALL (Gpu_partitionedCore, simulation only) withholds the common
    // LSU's response at random cycles; its request queue then fills, which backpressures the partitions'
    // requests as well (counted in req_held).
    always @(posedge clk) if (rst) begin
        if (dut.sim_rsp_stall) n_rsp_held++;
        for (int p = 0; p < PARTITIONS; p++)
            if (dut.req_valid[p] && !dut.prt_req_ready[p]) n_req_held++;
    end
    for (genvar p = 0; p < PARTITIONS; p++) begin : g_move_obs
        always @(posedge clk)
            if (rst && dut.g_partition[p].u_core.simple_f_first && dut.g_partition[p].u_core.fp_rsp_valid) n_move_first++;
    end
    for (genvar p = 0; p < PARTITIONS; p++) begin : g_obs
        int wait_run [3*STREAMS];
        initial for (int i = 0; i < 3*STREAMS; i++) wait_run[i] = 0;

        if (SSR) begin : g_ssr_obs
            always @(posedge clk) if (rst) begin
                if (dut.g_partition[p].u_core.g_ssr.u_ssr.u_take && dut.g_partition[p].u_core.ssr_sel)
                    n_take[dut.g_partition[p].u_core.ssr_o_store ? 2 : int'(dut.g_partition[p].u_core.ssr_o_rd)]++;
                if (dut.g_partition[p].u_core.im_req_valid && dut.g_partition[p].u_core.im_req_ready &&
                    dut.g_partition[p].u_core.ssr_c_imp) begin
                    n_req++;
                    if (!dut.g_partition[p].u_core.ssr_c_store) n_req_lanes += $countones(dut.g_partition[p].u_core.im_req_mask);
                end
                if (dut.g_partition[p].u_core.lsu_rsp_valid && dut.g_partition[p].u_core.ssr_rsp) n_rsp++;
                n_push += dut.g_partition[p].u_core.g_ssr.u_ssr.ev_push;
                n_pop += dut.g_partition[p].u_core.g_ssr.u_ssr.ev_pop;
                if (dut.g_partition[p].u_core.yield_fire && dut.g_partition[p].u_core.ssr_p_wait) n_yield_ssr++;
                if (dut.g_partition[p].u_core.rf_replay && !dut.g_partition[p].u_core.fetch_rsp_ready &&
                    dut.g_partition[p].u_core.ssr_p_wait) n_stall_wait++;
                if (dut.g_partition[p].u_core.rf_collect_fire && dut.g_partition[p].u_core.cmd_wide &&
                    (dut.g_partition[p].u_core.g_ssr.r_src0 || dut.g_partition[p].u_core.g_ssr.r_src1)) n_wide_ssr++;
                if (dut.g_partition[p].u_core.rf_collect_fire && dut.g_partition[p].u_core.rf_overlap_candidate &&
                    (dut.g_partition[p].u_core.g_ssr.r_src0 || dut.g_partition[p].u_core.g_ssr.r_src1)) n_overlap_ssr++;
                if (dut.g_partition[p].u_core.rf_replay && dut.g_partition[p].u_core.execute_fire &&
                    dut.g_partition[p].u_core.ssr_p_on &&
                    (dut.g_partition[p].u_core.ssr_src0 || dut.g_partition[p].u_core.ssr_src1)) n_replay_ssr++;
                for (int i = 0; i < 3*STREAMS; i++) begin
                    if (dut.g_partition[p].u_core.g_ssr.u_ssr.cand[i] &&
                        !(dut.g_partition[p].u_core.g_ssr.u_ssr.u_take && dut.g_partition[p].u_core.ssr_sel &&
                          int'(dut.g_partition[p].u_core.g_ssr.u_ssr.sel) == i)) wait_run[i]++;
                    else wait_run[i] = 0;
                    if (wait_run[i] > max_wait) max_wait = wait_run[i];
                end
            end
        end
    end

    initial begin
        string image, dimage, dump;
        longint unsigned max_cycles;
        int fd;
        bit finished;
        for (int i = 0; i < IWORDS; i++) imem[i] = 32'h00100073;
        for (int i = 0; i < DWORDS; i++) dmem[i] = 32'h0;
        for (int i = 0; i < 3; i++) n_take[i] = 0;
        {n_req, n_rsp, n_push, n_pop, n_yield_ssr, n_wide_ssr, n_replay_ssr, n_stall_wait, n_rsp_held, n_req_held,
         n_overlap_ssr, n_req_lanes, n_move_first} = '0;
        if (!$value$plusargs("IMEM=%s", image)) $fatal(1, "+IMEM=<hex> required");
        $readmemh(image, imem);
        if ($value$plusargs("DMEM=%s", dimage)) $readmemh(dimage, dmem);
        if (!$value$plusargs("MAX_CYCLES=%d", max_cycles)) max_cycles = 200000;
        if ($value$plusargs("SEED=%d", seed)) void'($urandom(seed));
        repeat (5) @(negedge clk);
        rst = 1;
        finished = 0;
        while (cycles < max_cycles) begin
            @(negedge clk);
            cycles++;
            if (&halted) begin
                finished = 1;
                break;
            end
        end
        // A lane halted by a memory fault does not wait for the stores already in the LSU: dump once the
        // LSU is idle. (An element left in a write FIFO is not stored after its lanes halted.)
        while (!dut.prt_mem_idle && cycles < max_cycles + 1000) begin
            @(negedge clk);
            cycles++;
        end
        repeat (2) @(negedge clk);
        if ($value$plusargs("DUMP=%s", dump)) begin
            fd = $fopen(dump, "w");
            for (int i = 0; i < DWORDS; i++) $fdisplay(fd, "%08h", dmem[i]);
            $fclose(fd);
        end
        $display("[gpu-ssr-tb] {\"finished\":%0d,\"cycles\":%0d,\"halted\":\"%h\",\"read_elements\":%0d,\"read_elements1\":%0d,\"write_elements\":%0d,\"stream_requests\":%0d,\"stream_request_lanes\":%0d,\"stream_responses\":%0d,\"pops\":%0d,\"pushes\":%0d,\"yields_waiting\":%0d,\"replay_stalls_waiting\":%0d,\"wide_stream_commands\":%0d,\"overlap_stream_collects\":%0d,\"stream_replays\":%0d,\"max_offer_wait\":%0d,\"rsp_held\":%0d,\"req_held\":%0d,\"move_first\":%0d}",
            finished, cycles, halted, n_take[0], n_take[1], n_take[2], n_req, n_req_lanes, n_rsp, n_pop, n_push, n_yield_ssr,
            n_stall_wait, n_wide_ssr, n_overlap_ssr, n_replay_ssr, max_wait, n_rsp_held, n_req_held, n_move_first);
        $finish;
    end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on PINMISSING */
