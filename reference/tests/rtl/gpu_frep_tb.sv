/* verilator lint_off PINMISSING */
// Directed FREP qualification bench of Gpu_partitionedCore (tools/checks/gpu/run_gpu_frep_checks.py).
// It runs one assembled program (+IMEM=<hex>, words) on an initial data image (+DMEM=<hex>, words) until
// every thread has halted, then writes the data memory (+DUMP=<file>). The checks runner compares the
// dump of a FREP program with the dump of its expanded reference program (no FREP) on the same model.
// +FLUSH_INJECT=<period>: every <period> cycles, when no partition pops an instruction, no stream holds a
// presented head (or, WARP_SLICES, a partly executed or collected one), the instruction buffers see no live lane for one
// cycle, so the head they select is flushed and its stream restarts from the lane PCs (a stale-head
// flush on demand; it exercises the FREP loop-state copy at every stream start).
// +FLUSH_INJECT_LOOP: a stale-head flush of one stream whose loop is past the start of its body
// (iteration or repetition count advanced, or a stagger offset), up to 64 times: in a cycle in which that
// stream has a buffered head or an arriving window but no presented, collected, partly executed or
// popping head, its lanes look dead to the instruction buffer for one cycle, so the stream restarts from
// its lane PCs in the middle of the loop. midloop_starts counts the stream starts of a stream whose loop
// is active and advanced (the starts that must copy a mid-loop state).
module Gpu_frep_tb #(
    parameter int PARTITIONS = 1, SLICES = 2, WARP_SLICES = 1,
    parameter bit RF_COLLECT_OVERLAP = 0, HEAD_INT_PRIORITY = 0,
    parameter int LOADS_PER_SLICE = 1, ISSUE_SLOTS = 1,
    parameter bit ENABLE_FP64 = 0, FREP = 1,
    parameter int BANKS = 8, READ_PORTS = 3, WRITE_PORTS = 1, COLLECTOR_SLOTS = 4,
    parameter int FETCH_WIDTH = 4, IBUF_DEPTH = 8, MEM_LATENCY = 3,
    parameter int GROUP_POLICY = 0,
    parameter bit SSR = 0,
    // 1 (the fair point since 11-13): a simple FP-register write goes before the FP backend's result.
    parameter int FP_MOVE_PRIORITY = 0
);
    localparam int THREADS = 4 * PARTITIONS * SLICES;
    localparam int IW = FETCH_WIDTH;
    localparam int WORDS = 16384;  // 64 KiB instruction and data memories
    localparam int STREAMS = SLICES / ((WARP_SLICES > 1) ? WARP_SLICES : 1);
    logic clk = 0, rst = 0;
    logic [PARTITIONS*IW*14-1:0] ia;
    logic [PARTITIONS*IW*32-1:0] idata;
    logic [11:0] da, wa;
    logic [127:0] ddata, wdata;
    logic [15:0] strobe;
    logic we;
    logic [THREADS-1:0] halted;
    logic [31:0] imem [WORDS], dmem [WORDS];
    int cycles, injected, body_yields;
    // FP_MOVE_PRIORITY: cycles in which a simple FP-register write went first while a backend result waited.
    int move_first;
    for (genvar p = 0; p < PARTITIONS; p++) begin : g_move_obs
        always @(posedge clk)
            if (rst && dut.g_partition[p].u_core.simple_f_first && dut.g_partition[p].u_core.fp_rsp_valid) move_first++;
    end

    Gpu_partitionedCore #(.PARTITIONS(PARTITIONS), .SLICE_COUNT(SLICES), .ENABLE_FP64(ENABLE_FP64),
        .FP64_FMA_UNITS(1), .FP64_DIVSQRT_UNITS(1),
        .EXTERNAL_MEM(1), .RESET_STORAGE(1), .GLOBAL_MEM_LATENCY(MEM_LATENCY),
        .MEM_LINE_BYTES(16), .RF_BANKS(BANKS), .RF_BANK_READ_PORTS(READ_PORTS),
        .RF_BANK_WRITE_PORTS(WRITE_PORTS), .RF_COLLECTOR_SLOTS(COLLECTOR_SLOTS), .LOAD_POLICY(1),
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

    // Flush injection and body-yield coverage, per partition.
    int period, midloop_starts;
    bit loop_mode;
    logic [PARTITIONS-1:0] quiet;
    logic inject;
    assign inject = quiet == '1 && period > 0 && cycles % period == 0;
    for (genvar p = 0; p < PARTITIONS; p++) begin : g_part
        logic clean;
        logic [STREAMS-1:0] stream_busy;
        if (WARP_SLICES > 1) begin : g_beats
            always_comb begin
                clean = 1'b1;
                for (int s = 0; s < STREAMS; s++) begin
                    stream_busy[s] = dut.g_partition[p].u_core.g_beats.emask_q[s] != '0 ||
                                     dut.g_partition[p].u_core.g_beats.pend_q[s] != '0;
                    if (stream_busy[s]) clean = 1'b0;
                end
            end
        end else begin : g_one
            assign clean = 1'b1;
            assign stream_busy = '0;
        end
        // No head may have been presented without leaving (front_seen_q), nor be presented in this cycle:
        // a stale-head flush never removes a presented head, and the core's issue accounting relies on that.
        assign quiet[p] = clean && !dut.g_partition[p].u_core.ib_pop && !dut.g_partition[p].u_core.ib_pop2 &&
            dut.g_partition[p].u_core.front_seen_q == '0 && !dut.g_partition[p].u_core.raw_fetch_rsp_valid;
        localparam int SL = 4 * ((WARP_SLICES > 1) ? WARP_SLICES : 1);
        // kill: the lanes of the targeted streams (sampled at the falling edge into kill_q, so that the
        // forced lane mask does not depend combinationally on the buffer it drives).
        logic [STREAMS*SL-1:0] kill, kill_q = '0;
        always @(negedge clk) if (rst) begin
            kill_q = kill;
            if (inject) force dut.g_partition[p].u_core.u_fetch.i_lane_valid = '0;
            else if (kill_q != '0) begin
                force dut.g_partition[p].u_core.u_fetch.i_lane_valid =
                    (~dut.g_partition[p].u_core.halted_q) & (~dut.g_partition[p].u_core.collective_blocked_lanes) &
                    (~dut.g_partition[p].u_core.frep_wait_lanes) & ~kill_q;
                injected++;
            end else release dut.g_partition[p].u_core.u_fetch.i_lane_valid;
        end
        if (FREP) begin : g_mid
            // Mid-loop targets (+FLUSH_INJECT_LOOP), and stream starts that land in an advanced loop.
            always_comb begin
                kill = '0;
                for (int s = 0; s < STREAMS; s++)
                    if (loop_mode && injected < 64 && dut.g_partition[p].u_core.g_frep.active_q[s] &&
                        (dut.g_partition[p].u_core.g_frep.rem_q[s] != dut.g_partition[p].u_core.g_frep.rep_q[s] ||
                         dut.g_partition[p].u_core.g_frep.scount_q[s] != '0) &&
                        !(dut.g_partition[p].u_core.u_fetch.rsp_valid_q &&
                          int'(dut.g_partition[p].u_core.u_fetch.rsp_warp_q) == s) &&
                        !dut.g_partition[p].u_core.front_seen_q[s] && !stream_busy[s] &&
                        !(dut.g_partition[p].u_core.ib_pop && int'(dut.g_partition[p].u_core.ib_pop_warp) == s) &&
                        !(dut.g_partition[p].u_core.ib_pop2 && int'(dut.g_partition[p].u_core.ib_pop2_warp) == s) &&
                        !dut.g_partition[p].u_core.u_fetch.collected_q[s] &&
                        (dut.g_partition[p].u_core.u_fetch.count_q[s] != '0 ||
                         (dut.g_partition[p].u_core.u_fetch.arrive_valid &&
                          int'(dut.g_partition[p].u_core.u_fetch.arrive_warp) == s)))
                        kill[s*SL +: SL] = '1;
            end
            always @(posedge clk) if (rst && dut.g_partition[p].u_core.u_fetch.launch &&
                                      dut.g_partition[p].u_core.u_fetch.launch_start) begin
                int s;
                s = int'(dut.g_partition[p].u_core.u_fetch.launch_warp);
                if (dut.g_partition[p].u_core.g_frep.active_q[s] &&
                    (dut.g_partition[p].u_core.g_frep.rem_q[s] != dut.g_partition[p].u_core.g_frep.rep_q[s] ||
                     dut.g_partition[p].u_core.g_frep.scount_q[s] != '0)) midloop_starts++;
            end
        end else begin : g_no_mid
            assign kill = '0;
        end
        if (FREP) begin : g_cover
            logic in_body;
            always_comb begin
                int s;
                s = int'(dut.g_partition[p].u_core.g_frep.xs);
                in_body = dut.g_partition[p].u_core.g_frep.active_q[s] &&
                    dut.g_partition[p].u_core.group_pc_q >= dut.g_partition[p].u_core.g_frep.start_q[s] &&
                    dut.g_partition[p].u_core.group_pc_q <= dut.g_partition[p].u_core.g_frep.end_q[s];
            end
            always @(posedge clk) if (rst && dut.g_partition[p].u_core.yield_fire && in_body) body_yields++;
        end
    end
    always @(negedge clk) if (rst && inject) injected++;
    // Timeout diagnostics: lane PCs and halted lanes, collective-blocked lanes, FREP loop state.
    bit hang = 0;
    for (genvar p = 0; p < PARTITIONS; p++) begin : g_hang
        always @(posedge hang) begin
            $display("[frep-tb-hang] partition %0d halted=%h coll_blocked=%h", p,
                     dut.g_partition[p].u_core.halted_q, dut.g_partition[p].u_core.collective_blocked_lanes);
            for (int w = 0; w < SLICES; w++)
                $display("[frep-tb-hang]   warp %0d pcs %h %h %h %h", w, dut.g_partition[p].u_core.lane_pc_q[w][0],
                         dut.g_partition[p].u_core.lane_pc_q[w][1], dut.g_partition[p].u_core.lane_pc_q[w][2],
                         dut.g_partition[p].u_core.lane_pc_q[w][3]);
            $display("[frep-tb-hang]   frep_wait=%h lp_active=%b ibuf_active=%b collected=%b stopped=%b front_seen=%b",
                     dut.g_partition[p].u_core.frep_wait_lanes, dut.g_partition[p].u_core.lp_active,
                     dut.g_partition[p].u_core.u_fetch.active_q, dut.g_partition[p].u_core.u_fetch.collected_q,
                     dut.g_partition[p].u_core.u_fetch.stopped_q, dut.g_partition[p].u_core.front_seen_q);
            for (int s = 0; s < STREAMS; s++)
                $display("[frep-tb-hang]   stream %0d count=%0d head_pc=%h next_pc=%h", s,
                         dut.g_partition[p].u_core.u_fetch.count_q[s],
                         dut.g_partition[p].u_core.u_fetch.buf_pc_q[s][dut.g_partition[p].u_core.u_fetch.head_q[s]],
                         dut.g_partition[p].u_core.u_fetch.next_pc_q[s]);
        end
    end

    initial begin
        string image, data, dump;
        int max_cycles, fd;
        bit finished;
        cycles = 0;
        injected = 0;
        body_yields = 0;
        move_first = 0;
        midloop_starts = 0;
        if (!$value$plusargs("FLUSH_INJECT=%d", period)) period = 0;
        loop_mode = $test$plusargs("FLUSH_INJECT_LOOP");
        if (!$value$plusargs("MAX_CYCLES=%d", max_cycles)) max_cycles = 2000000;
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
        if (!finished) begin
            hang = 1;
            #1;
            $fatal(1, "GPU FREP bench timeout after %0d cycles, halted=%h", cycles, halted);
        end
        repeat (8) @(negedge clk);
        fd = $fopen(dump, "w");
        for (int i = 0; i < WORDS; i++) $fdisplay(fd, "%h", dmem[i]);
        $fclose(fd);
        $display("[frep-tb] cycles=%0d threads=%0d injected=%0d body_yields=%0d midloop_starts=%0d move_first=%0d",
                 cycles, THREADS, injected, body_yields, midloop_starts, move_first);
        $finish;
    end
endmodule
/* verilator lint_on PINMISSING */
