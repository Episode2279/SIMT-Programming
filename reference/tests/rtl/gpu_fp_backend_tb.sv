/* verilator lint_off DECLFILENAME */
/* verilator lint_off IMPORTSTAR */
/* verilator lint_off BLKSEQ */
import Gpu_types::*;

// Directed tests of the SIMT FP backend (Gpu_fpBackend; run by tools/checks/common/run_fp32_divsqrt_checks.py),
// then FMA / DIV-SQRT overlap tests (sixteen slices, so that fixed-latency requests can arrive in every
// cycle): FMA-family requests of other slices accepted while a DIV/SQRT is in progress and a DIV/SQRT
// accepted while FMA work is outstanding;
// an FMA completion in the cycle a DIV/SQRT result completes (swept offsets; both results kept);
// a DIV/SQRT result under a saturating FMA stream (bounded latency: no starvation); back-to-back
// DIV/SQRT of different slices without consuming responses; a slice's FMA after its own DIV/SQRT to
// the same register (in order); fixed-latency requests of one slice accepted back to back (FMA
// family and EXP mixed, responses in request order); a DIV/SQRT that waits for the FMAs of its own
// slice and keeps the slice to itself; an empty-mask request behind FMAs of its slice; completion
// credits exhausted by one slice; and a random mix with exactly representable results and random
// response backpressure (several requests per slice in flight), every response checked per lane
// (result and flags) and against its slice's request order.
module Gpu_fpBackend_tb;
    localparam int unsigned LANES = 4;
    localparam int unsigned SLICES = 16;
    localparam int unsigned SLICE_W = $clog2(SLICES);

    logic clk;
    logic rst_n;
    logic req_valid;
    logic req_ready;
    logic [SLICE_W-1:0] req_warp;
    logic [4:0] req_rd;
    logic [LANES-1:0] active_mask;
    logic [GPU_FP_OP_W-1:0] op;
    logic [2:0] rm;
    logic [(LANES*32)-1:0] src1;
    logic [(LANES*32)-1:0] src2;
    logic [(LANES*32)-1:0] src3;
    logic rsp_valid;
    logic rsp_ready;
    logic [SLICE_W-1:0] rsp_warp;
    logic [4:0] rsp_rd;
    logic [LANES-1:0] rsp_mask;
    logic [(LANES*32)-1:0] results;
    logic [(LANES*5)-1:0] fflags;
    logic busy;

    Gpu_fpBackend #(
        .LANES       (LANES),
        .SLICES       (SLICES),
        .MAX_INFLIGHT(SLICES)
    ) dut (
        .i_clk         (clk),
        .i_rst_n       (rst_n),
        .i_req_valid   (req_valid),
        .o_req_ready   (req_ready),
        .i_req_warp    (req_warp),
        .i_req_rd      (req_rd),
        .i_active_mask (active_mask),
        .i_op          (op),
        .i_rm          (rm),
        .i_lane_rm     ('0),
        .i_src1        (src1),
        .i_src2        (src2),
        .i_src3        (src3),
        .o_rsp_valid   (rsp_valid),
        .i_rsp_ready   (rsp_ready),
        .o_rsp_warp    (rsp_warp),
        .o_rsp_rd      (rsp_rd),
        .o_rsp_mask    (rsp_mask),
        .o_results     (results),
        .o_fflags      (fflags),
        .o_busy        (busy)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    task automatic launch_request(
        input logic [GPU_FP_OP_W-1:0] request_op,
        input logic [LANES-1:0] request_mask,
        input logic [SLICE_W-1:0] request_warp,
        input logic [4:0] request_rd
    );
        int timeout;
        begin
            op = request_op;
            active_mask = request_mask;
            req_warp = request_warp;
            req_rd = request_rd;
            timeout = 0;
            while (!req_ready) begin
                @(posedge clk);
                #1;
                timeout++;
                if (timeout > 20) begin
                    $fatal(1, "request ready timeout op=%0d warp=%0d rd=%0d",
                        request_op, request_warp, request_rd);
                end
            end
            req_valid = 1'b1;
            @(posedge clk);
            #1;
            req_valid = 1'b0;
        end
    endtask

    task automatic wait_for_response(input int max_cycles);
        int cycles;
        begin
            cycles = 0;
            while (!rsp_valid) begin
                @(posedge clk);
                #1;
                cycles++;
                if (cycles > max_cycles) begin
                    $fatal(1, "response timeout after %0d cycles", cycles);
                end
            end
        end
    endtask

    task automatic consume_response;
        begin
            rsp_ready = 1'b1;
            @(posedge clk);
            #1;
            rsp_ready = 1'b0;
            if (rsp_valid) begin
                $fatal(1, "response valid did not clear after handshake");
            end
        end
    endtask

    task automatic expect_lane(
        input int lane,
        input logic [31:0] expected_result,
        input logic [4:0] expected_flags
    );
        begin
            if (results[(lane*32) +: 32] !== expected_result) begin
                $fatal(1, "lane %0d result %08x, expected %08x",
                    lane, results[(lane*32) +: 32], expected_result);
            end
            if (fflags[(lane*5) +: 5] !== expected_flags) begin
                $fatal(1, "lane %0d fflags %02x, expected %02x",
                    lane, fflags[(lane*5) +: 5], expected_flags);
            end
        end
    endtask

    initial begin
        logic [(LANES*32)-1:0] held_results;
        logic [(LANES*5)-1:0] held_fflags;

        rst_n = 1'b0;
        req_valid = 1'b0;
        req_warp = '0;
        req_rd = '0;
        active_mask = '0;
        op = GPU_FP_OP_NONE;
        rm = 3'b000; // RISC-V RNE
        src1 = '0;
        src2 = '0;
        src3 = '0;
        rsp_ready = 1'b0;
        repeat (3) @(posedge clk);
        #1;
        rst_n = 1'b1;
        @(posedge clk);
        #1;

        // Masked FADD: lane 2 must remain inactive and return cleared data.
        src1[0 +: 32] = 32'h3f80_0000;   // 1.0
        src2[0 +: 32] = 32'h4000_0000;   // 2.0
        src1[32 +: 32] = 32'hbf80_0000;  // -1.0
        src2[32 +: 32] = 32'h3f00_0000;  // 0.5
        src1[96 +: 32] = 32'h4000_0000;  // 2.0
        src2[96 +: 32] = 32'h4040_0000;  // 3.0
        launch_request(GPU_FP_OP_FADD, 4'b1011, SLICE_W'(0), 5'd1);
        wait_for_response(20);
        if (rsp_mask !== 4'b1011) $fatal(1, "FADD response mask mismatch");
        expect_lane(0, 32'h4040_0000, 5'b0); // 3.0
        expect_lane(1, 32'hbf00_0000, 5'b0); // -0.5
        expect_lane(2, 32'h0000_0000, 5'b0);
        expect_lane(3, 32'h40a0_0000, 5'b0); // 5.0

        // Backpressure must hold the entire slice response stable. The slice's next fixed-latency
        // request may still be accepted meanwhile (no per-slice limit; completion credits are left).
        held_results = results;
        held_fflags = fflags;
        repeat (3) begin
            @(posedge clk);
            #1;
            if (!rsp_valid || (results !== held_results) || (fflags !== held_fflags)) begin
                $fatal(1, "response changed while backpressured");
            end
            if (!req_ready || !busy) begin
                $fatal(1, "backend availability changed with pending response");
            end
        end
        consume_response();

        // Fused operation: 2.0 * 3.0 + 4.0 = 10.0.
        src1 = {LANES{32'h4000_0000}};
        src2 = {LANES{32'h4040_0000}};
        src3 = {LANES{32'h4080_0000}};
        launch_request(GPU_FP_OP_FMADD, 4'b1111, SLICE_W'(0), 5'd2);
        wait_for_response(20);
        for (int lane = 0; lane < LANES; lane++) begin
            expect_lane(lane, 32'h4120_0000, 5'b0);
        end
        consume_response();

        // Six-stage approximate EXP is exact for exp(0) in this implementation.
        src1 = '0;
        src2 = '0;
        src3 = '0;
        launch_request(GPU_FP_OP_EXP, 4'b1111, SLICE_W'(0), 5'd3);
        wait_for_response(20);
        for (int lane = 0; lane < LANES; lane++) begin
            expect_lane(lane, 32'h3f80_0000, 5'b0);
        end
        consume_response();

        // DIV and SQRT use each lane's FP32 DIV/SQRT unit (Common_fp32DivSqrt).
        src1 = {LANES{32'h40c0_0000}}; // 6.0
        src2 = {LANES{32'h4000_0000}}; // 2.0
        launch_request(GPU_FP_OP_FDIV, 4'b1111, SLICE_W'(0), 5'd4);
        wait_for_response(300);
        for (int lane = 0; lane < LANES; lane++) begin
            expect_lane(lane, 32'h4040_0000, 5'b0); // 3.0
        end
        consume_response();

        // Per-lane completion gathering must retain special-case responses
        // while the other lanes continue their divisions.
        src1[0 +: 32] = 32'h3f80_0000;   // 1 / 0 -> +inf, DZ
        src2[0 +: 32] = 32'h0000_0000;
        src1[32 +: 32] = 32'h40c0_0000;  // 6 / 2 -> 3
        src2[32 +: 32] = 32'h4000_0000;
        src1[64 +: 32] = 32'h0000_0000;  // 0 / 0 -> qNaN, NV
        src2[64 +: 32] = 32'h0000_0000;
        src1[96 +: 32] = 32'hc0c0_0000;  // -6 / 2 -> -3
        src2[96 +: 32] = 32'h4000_0000;
        launch_request(GPU_FP_OP_FDIV, 4'b1111, SLICE_W'(0), 5'd5);
        wait_for_response(300);
        expect_lane(0, 32'h7f80_0000, 5'b0_1000);
        expect_lane(1, 32'h4040_0000, 5'b0);
        expect_lane(2, 32'h7fc0_0000, 5'b1_0000);
        expect_lane(3, 32'hc040_0000, 5'b0);
        consume_response();

        src1 = {LANES{32'h4080_0000}}; // 4.0
        src2 = '0;
        launch_request(GPU_FP_OP_FSQRT, 4'b1111, SLICE_W'(0), 5'd6);
        wait_for_response(300);
        for (int lane = 0; lane < LANES; lane++) begin
            expect_lane(lane, 32'h4000_0000, 5'b0); // 2.0
        end
        consume_response();

        // Finite square roots of odd and even exponents finish in different
        // cycles; the lanes are still gathered into one response.
        src1[0 +: 32] = 32'h4000_0000;   // sqrt(2)
        src1[32 +: 32] = 32'h4080_0000;  // sqrt(4) = 2, exact
        src1[64 +: 32] = 32'h4100_0000;  // sqrt(8)
        src1[96 +: 32] = 32'h3e99_999a;  // sqrt(0.3)
        launch_request(GPU_FP_OP_FSQRT, 4'b1111, SLICE_W'(0), 5'd6);
        wait_for_response(300);
        expect_lane(0, 32'h3fb5_04f3, 5'b0_0001);
        expect_lane(1, 32'h4000_0000, 5'b0);
        expect_lane(2, 32'h4035_04f3, 5'b0_0001);
        expect_lane(3, 32'h3f0c_378c, 5'b0_0001);
        consume_response();

        // Empty-mask transactions complete without touching arithmetic lanes.
        src1 = '0;
        launch_request(GPU_FP_OP_FADD, 4'b0000, SLICE_W'(0), 5'd7);
        wait_for_response(2);
        if (rsp_mask !== 4'b0000 || results !== '0 || fflags !== '0) begin
            $fatal(1, "empty-mask response mismatch");
        end
        consume_response();

        // Four independent warps may occupy the five-stage FMA pipeline at
        // once. Keep responses backpressured until all requests have entered,
        // then verify that every completion retains its warp/rd tag and data.
        for (int warp = 0; warp < SLICES; warp++) begin
            src1 = {LANES{32'h3f80_0000}}; // 1.0
            src2 = {LANES{32'h4000_0000}}; // 2.0
            src3 = '0;
            launch_request(GPU_FP_OP_FMADD, 4'b1111,
                SLICE_W'(warp), 5'(8 + warp));
        end
        if (!busy) $fatal(1, "backend dropped multi-warp busy state");

        for (int warp = 0; warp < SLICES; warp++) begin
            wait_for_response(20);
            if ((rsp_warp !== SLICE_W'(warp)) ||
                (rsp_rd !== 5'(8 + warp)) || (rsp_mask !== 4'b1111)) begin
                $fatal(1, "multi-warp tag mismatch: got warp=%0d rd=%0d",
                    rsp_warp, rsp_rd);
            end
            for (int lane = 0; lane < LANES; lane++) begin
                expect_lane(lane, 32'h4000_0000, 5'b0);
            end
            rsp_ready = 1'b1;
            @(posedge clk);
            #1;
            rsp_ready = 1'b0;
        end
        if (rsp_valid || busy) begin
            $fatal(1, "multi-warp responses did not fully drain");
        end

        run_overlap_tests();

        $display("Gpu_fpBackend_tb PASS");
        $finish;
    end

    // ------------------------------------------------------------------------------------
    // FMA / DIV-SQRT overlap tests.
    // ------------------------------------------------------------------------------------
    // Exactly representable operands: small integers (and special DIV/SQRT operands).
    function automatic logic [31:0] i2f(input int n);
        int m, e;
        if (n == 0) return 32'h0000_0000;
        m = (n < 0) ? -n : n;
        e = 0;
        while ((m >> (e + 1)) != 0) e++;
        return {n < 0, 8'(127 + e), 23'((m << (23 - e)) & 32'h007f_ffff)};
    endfunction

    // Expectations of the requests a slice has in flight, in request order (responses of one slice
    // must leave in that order).
    typedef struct packed {
        logic [4:0]              rd;
        logic [LANES-1:0]        mask;
        logic [(LANES*32)-1:0]   results;
        logic [(LANES*5)-1:0]    flags;
        logic [GPU_FP_OP_W-1:0]  op;
        longint                  issue_cycle;
    } expect_t;
    expect_t                 exp_q [SLICES][$];
    longint                  cycle_count;
    int                      ovl_errors;
    int                      rsp_ready_pct = 100;   // response consumer: percent of ready cycles
    logic                    consumer_on = 1'b0;
    logic                    overlap_on = 1'b0;     // the overlap tests are running
    // Counters (two-state, zero at time 0).
    int                      responses;
    longint                  last_div_latency;
    longint                  max_div_latency;
    int cov_fma_during_div, cov_div_with_outstanding, cov_collision, cov_wait;

    always @(posedge clk) cycle_count <= cycle_count + 1;

    // Coverage of the backend's internal events.
    always @(posedge clk) if (overlap_on) begin
        if (req_valid && req_ready && (op inside {GPU_FP_OP_FADD, GPU_FP_OP_FSUB, GPU_FP_OP_FMUL,
                GPU_FP_OP_FMADD, GPU_FP_OP_FMSUB, GPU_FP_OP_FNMSUB, GPU_FP_OP_FNMADD, GPU_FP_OP_EXP}) &&
                dut.iter_active_q)
            cov_fma_during_div++;
        if (req_valid && req_ready && (op inside {GPU_FP_OP_FDIV, GPU_FP_OP_FSQRT}) && active_mask != '0 &&
                dut.outstanding_count_q != '0)
            cov_div_with_outstanding++;
        if (dut.iter_completion_valid && dut.fixed_completion_valid) cov_collision++;
        if (dut.iter_completion_wait) cov_wait++;
    end

    // Response consumer and checker (runs while consumer_on).
    always @(negedge clk) begin
        if (consumer_on) rsp_ready <= ($urandom_range(99) < rsp_ready_pct);
    end
    always @(posedge clk) if (consumer_on && rsp_valid && rsp_ready) begin
        int w;
        expect_t e;
        w = int'(rsp_warp);
        responses++;
        if (exp_q[w].size() == 0) begin
            ovl_errors++;
            $display("ERROR response for slice %0d without a request", w);
        end else begin
            e = exp_q[w].pop_front();
            if (rsp_rd !== e.rd || rsp_mask !== e.mask || results !== e.results || fflags !== e.flags) begin
                ovl_errors++;
                if (ovl_errors <= 20)
                    $display("ERROR slice %0d op %0d: rd %0d/%0d mask %b/%b results %h/%h flags %h/%h", w,
                             e.op, rsp_rd, e.rd, rsp_mask, e.mask, results, e.results, fflags, e.flags);
            end
            if (e.op inside {GPU_FP_OP_FDIV, GPU_FP_OP_FSQRT}) begin
                last_div_latency = cycle_count - e.issue_cycle;
                if (last_div_latency > max_div_latency) max_div_latency = last_div_latency;
            end
        end
    end
    function automatic bit pending(input int w);
        return exp_q[w].size() != 0;
    endfunction

    // Present one request (signals are applied after the positive edge) and wait up to `patience`
    // cycles for acceptance; returns 1 when it was accepted, else withdraws it.
    task automatic try_issue(
        input logic [GPU_FP_OP_W-1:0] request_op, input logic [LANES-1:0] request_mask,
        input int w, input logic [4:0] request_rd,
        input logic [(LANES*32)-1:0] a, input logic [(LANES*32)-1:0] b, input logic [(LANES*32)-1:0] c,
        input logic [(LANES*32)-1:0] want, input logic [(LANES*5)-1:0] want_flags,
        input int patience, output bit accepted
    );
        int waited;
        op = request_op; active_mask = request_mask; req_warp = SLICE_W'(w); req_rd = request_rd;
        src1 = a; src2 = b; src3 = c;
        req_valid = 1'b1;
        waited = 0;
        accepted = 1'b0;
        while (1) begin
            @(posedge clk);
            accepted = req_ready;
            #1;   // after the response checker of this edge
            if (accepted) begin
                expect_t e;
                e.rd = request_rd; e.mask = request_mask; e.results = want; e.flags = want_flags;
                e.op = request_op; e.issue_cycle = cycle_count;
                exp_q[w].push_back(e);
            end
            if (accepted || waited >= patience) break;
            waited++;
        end
        req_valid = 1'b0;
    endtask

    // Random exactly representable request for warp w: FMA family, EXP(0), DIV or SQRT (some lanes
    // with special operands), or an empty mask.
    task automatic random_request(input int w, input int patience, input int div_pct, output bit accepted);
        logic [GPU_FP_OP_W-1:0] o;
        logic [LANES-1:0] mask;
        logic [(LANES*32)-1:0] a, b, c, want;
        logic [(LANES*5)-1:0] want_flags;
        int k, x, y, z, r;
        k = $urandom_range(99);
        mask = (k % 9 == 0) ? 4'b0000 : 4'($urandom_range(1, 15));
        if (k < div_pct) o = ($urandom_range(2) == 0) ? GPU_FP_OP_FSQRT : GPU_FP_OP_FDIV;
        else begin
            unique case ($urandom_range(7))
                0: o = GPU_FP_OP_FADD; 1: o = GPU_FP_OP_FSUB; 2: o = GPU_FP_OP_FMUL; 3: o = GPU_FP_OP_FMADD;
                4: o = GPU_FP_OP_FMSUB; 5: o = GPU_FP_OP_FNMSUB; 6: o = GPU_FP_OP_FNMADD;
                default: o = GPU_FP_OP_EXP;
            endcase
        end
        a = '0; b = '0; c = '0; want = '0; want_flags = '0;
        for (int l = 0; l < LANES; l++) begin
            logic [31:0] lw;
            logic [4:0] lf;
            x = $urandom_range(1, 8); y = $urandom_range(1, 8); z = $urandom_range(1, 8);
            lf = 5'b0;
            unique case (o)
                GPU_FP_OP_FADD:   begin a[l*32 +: 32] = i2f(x); b[l*32 +: 32] = i2f(y); lw = i2f(x + y); end
                GPU_FP_OP_FSUB:   begin a[l*32 +: 32] = i2f(x); b[l*32 +: 32] = i2f(y); lw = i2f(x - y); end
                GPU_FP_OP_FMUL:   begin a[l*32 +: 32] = i2f(x); b[l*32 +: 32] = i2f(y); lw = i2f(x * y); end
                GPU_FP_OP_FMADD:  begin a[l*32 +: 32] = i2f(x); b[l*32 +: 32] = i2f(y); c[l*32 +: 32] = i2f(z);
                                        lw = i2f(x * y + z); end
                GPU_FP_OP_FMSUB:  begin a[l*32 +: 32] = i2f(x); b[l*32 +: 32] = i2f(y); c[l*32 +: 32] = i2f(z);
                                        lw = i2f(x * y - z); end
                GPU_FP_OP_FNMSUB: begin a[l*32 +: 32] = i2f(x); b[l*32 +: 32] = i2f(y); c[l*32 +: 32] = i2f(z);
                                        lw = i2f(z - x * y); end
                GPU_FP_OP_FNMADD: begin a[l*32 +: 32] = i2f(x); b[l*32 +: 32] = i2f(y); c[l*32 +: 32] = i2f(z);
                                        lw = i2f(-(x * y) - z); end
                GPU_FP_OP_EXP:    begin a[l*32 +: 32] = 32'h0000_0000; lw = 32'h3f80_0000; end
                GPU_FP_OP_FDIV: begin
                    unique case ($urandom_range(5))
                        0: begin a[l*32 +: 32] = i2f(x); b[l*32 +: 32] = 32'h0; lw = 32'h7f80_0000; lf = 5'b0_1000; end
                        1: begin a[l*32 +: 32] = 32'h0; b[l*32 +: 32] = 32'h0; lw = 32'h7fc0_0000; lf = 5'b1_0000; end
                        default: begin a[l*32 +: 32] = i2f(x * y * z); b[l*32 +: 32] = i2f(y); lw = i2f(x * z); end
                    endcase
                end
                default: begin // FSQRT
                    r = $urandom_range(1, 64);
                    unique case ($urandom_range(5))
                        0: begin a[l*32 +: 32] = i2f(-x); lw = 32'h7fc0_0000; lf = 5'b1_0000; end
                        1: begin a[l*32 +: 32] = 32'h7f80_0000; lw = 32'h7f80_0000; end
                        default: begin a[l*32 +: 32] = i2f(r * r); lw = i2f(r); end
                    endcase
                end
            endcase
            if (mask[l]) begin
                want[l*32 +: 32] = lw;
                want_flags[l*5 +: 5] = lf;
            end
        end
        try_issue(o, mask, w, 5'($urandom_range(31)), a, b, c, want, want_flags, patience, accepted);
    endtask

    function automatic int free_warp(input int first, input int last, input int start);
        for (int k = 0; k <= last - first; k++) begin
            int w;
            w = first + (start + k) % (last - first + 1);
            if (!pending(w)) return w;
        end
        return -1;
    endfunction

    task automatic wait_idle(input int max_cycles, input string what);
        int n;
        n = 0;
        while (busy || rsp_valid || req_valid) begin
            @(posedge clk); #1;
            if (++n > max_cycles) $fatal(1, "overlap test '%s': backend did not drain", what);
        end
        for (int w = 0; w < SLICES; w++)
            if (pending(w)) $fatal(1, "overlap test '%s': slice %0d response missing", what, w);
    endtask

    task automatic run_overlap_tests;
        bit ok;
        int w, d, sent;
        longint t0;
        logic [(LANES*32)-1:0] ones, twos, threes, sixes, zeros;
        ones = {LANES{32'h3f80_0000}}; twos = {LANES{32'h4000_0000}}; threes = {LANES{32'h4040_0000}};
        sixes = {LANES{32'h40c0_0000}}; zeros = '0;
        for (int k = 0; k < SLICES; k++) exp_q[k].delete();
        rsp_ready_pct = 100;
        overlap_on = 1'b1;
        consumer_on = 1'b1;

        // 1. A DIV/SQRT accepted behind outstanding FMAs, then FMAs of other warps during it.
        for (w = 1; w <= 3; w++) begin
            try_issue(GPU_FP_OP_FMADD, 4'b1111, w, 5'(w), ones, twos, zeros, twos, '0, 20, ok);
            if (!ok) $fatal(1, "overlap 1: FMA of warp %0d not accepted", w);
        end
        try_issue(GPU_FP_OP_FDIV, 4'b1111, 0, 5'd1, sixes, twos, zeros, threes, '0, 2, ok);
        if (!ok) $fatal(1, "overlap 1: FDIV not accepted behind outstanding FMAs");
        for (int k = 0; k < 24; k++) begin
            w = free_warp(1, SLICES - 1, k);
            if (w >= 0) try_issue(GPU_FP_OP_FMADD, 4'b1111, w, 5'd2, ones, twos, ones, threes, '0, 0, ok);
            else begin @(posedge clk); #1; end
        end
        wait_idle(200, "fma during div");
        if (cov_fma_during_div < 10 || cov_div_with_outstanding < 1)
            $fatal(1, "overlap 1: FMAs during the DIV/SQRT %0d, DIV/SQRT behind FMAs %0d",
                   cov_fma_during_div, cov_div_with_outstanding);

        // 2. An FMA completion in the cycle a special-operand DIV/SQRT result completes (swept).
        for (d = 0; d < 8; d++) begin
            try_issue(GPU_FP_OP_FMUL, 4'b1111, 1, 5'd3, twos, threes, zeros, sixes, '0, 20, ok);
            repeat (d) begin @(posedge clk); #1; end
            try_issue(GPU_FP_OP_FDIV, 4'b0111, 0, 5'd4, {32'h0, 32'h0, 32'h3f80_0000, 32'hbf80_0000},
                      zeros, zeros, {32'h0, 32'h7fc0_0000, 32'h7f80_0000, 32'hff80_0000},
                      {5'b0, 5'b1_0000, 5'b0_1000, 5'b0_1000}, 20, ok);
            if (!ok) $fatal(1, "overlap 2: FDIV not accepted");
            wait_idle(100, "collision sweep");
        end
        if (cov_collision == 0) $fatal(1, "overlap 2: no FMA completion met a DIV/SQRT completion");

        // 3. A DIV/SQRT under a saturating FMA stream must finish within a bounded time.
        for (int round = 0; round < 2; round++) begin
            int wait_before;
            wait_before = cov_wait;
            sent = 0;
            for (int k = 0; k < 300; k++) begin
                if (k == 20)
                    try_issue(GPU_FP_OP_FDIV, 4'b1111, 0, 5'd5, (round == 0) ? sixes : ones,
                              (round == 0) ? twos : zeros, zeros, (round == 0) ? threes : {LANES{32'h7f80_0000}},
                              (round == 0) ? '0 : {LANES{5'b0_1000}}, 3, ok);
                w = free_warp(1, SLICES - 1, k);
                if (w >= 0) begin
                    try_issue(GPU_FP_OP_FADD, 4'b1111, w, 5'd6, ones, ones, zeros, twos, '0, 0, ok);
                    sent += ok;
                end else begin
                    @(posedge clk); #1;
                end
                if (k == 200 && pending(0))
                    $fatal(1, "overlap 3: DIV/SQRT result starved by the FMA stream (round %0d)", round);
            end
            wait_idle(200, "saturating stream");
            if (sent < 200 || cov_wait == wait_before || last_div_latency > 40)
                $fatal(1, "overlap 3: stream %0d FMAs, admission stops %0d, DIV/SQRT latency %0d",
                       sent, cov_wait - wait_before, last_div_latency);
        end

        // 4. Back-to-back DIV/SQRT of different warps while no response is consumed.
        consumer_on = 1'b0;
        rsp_ready = 1'b0;
        try_issue(GPU_FP_OP_FDIV, 4'b1111, 4, 5'd7, sixes, twos, zeros, threes, '0, 2, ok);
        if (!ok) $fatal(1, "overlap 4: first FDIV not accepted");
        try_issue(GPU_FP_OP_FSQRT, 4'b1111, 5, 5'd8, {LANES{32'h4080_0000}}, zeros, zeros, twos, '0, 60, ok);
        if (!ok) $fatal(1, "overlap 4: second DIV/SQRT waited for a response to be consumed");
        try_issue(GPU_FP_OP_FDIV, 4'b0001, 6, 5'd9, ones, zeros, zeros, {96'b0, 32'h7f80_0000},
                  {15'b0, 5'b0_1000}, 60, ok);
        if (!ok) $fatal(1, "overlap 4: third DIV/SQRT waited for a response to be consumed");
        repeat (5) @(posedge clk);
        #1;
        consumer_on = 1'b1;
        wait_idle(200, "back-to-back");

        // 5. A slice's FMA to the register of its own DIV/SQRT completes after it (a DIV/SQRT keeps its
        //    slice to itself); an empty-mask request of another slice passes the DIV/SQRT.
        try_issue(GPU_FP_OP_FDIV, 4'b1111, 3, 5'd20, sixes, twos, zeros, threes, '0, 2, ok);
        t0 = cycle_count;
        fork
            begin
                bit ok2;
                try_issue(GPU_FP_OP_FMADD, 4'b1111, 3, 5'd20, twos, twos, twos, sixes, '0, 80, ok2);
                if (!ok2 || cycle_count - t0 < 20) $fatal(1, "overlap 5: same-warp FMA did not wait");
            end
        join
        try_issue(GPU_FP_OP_FDIV, 4'b1111, 3, 5'd21, sixes, twos, zeros, threes, '0, 40, ok);
        try_issue(GPU_FP_OP_FADD, 4'b0000, 7, 5'd22, zeros, zeros, zeros, zeros, '0, 4, ok);
        if (!ok) $fatal(1, "overlap 5: empty-mask request waited for the DIV/SQRT");
        wait_idle(200, "same warp");

        // 6. Fixed-latency requests of one slice back to back: each is accepted in the cycle it is
        //    presented (no per-slice limit; an FMA directly behind an EXP waits its one cycle), the EXPs
        //    among them included; the responses leave in order.
        for (int k = 0; k < 12; k++) begin
            if (k == 5 || k == 9)
                try_issue(GPU_FP_OP_EXP, 4'b1111, 2, 5'(k), zeros, zeros, zeros, ones, '0, 0, ok);
            else
                try_issue(GPU_FP_OP_FMADD, 4'b1111, 2, 5'(k), ones, twos,
                          (k % 2 == 0) ? ones : zeros, (k % 2 == 0) ? threes : twos, '0,
                          (k == 6 || k == 10) ? 1 : 0, ok);
            if (!ok) $fatal(1, "overlap 6: request %0d of one slice was not accepted at once", k);
        end
        if (exp_q[2].size() < 4) $fatal(1, "overlap 6: only %0d requests of the slice in flight", exp_q[2].size());
        wait_idle(100, "one slice back to back");

        // 7. A DIV/SQRT waits for the FMAs of its own slice and then keeps the slice: the slice's next
        //    FMA waits for the DIV/SQRT's response, while another slice's FMA does not.
        for (int k = 0; k < 3; k++) begin
            try_issue(GPU_FP_OP_FMUL, 4'b1111, 4, 5'(10 + k), twos, threes, zeros, sixes, '0, 0, ok);
            if (!ok) $fatal(1, "overlap 7: FMA %0d not accepted", k);
        end
        try_issue(GPU_FP_OP_FDIV, 4'b1111, 4, 5'd13, sixes, twos, zeros, threes, '0, 0, ok);
        if (ok) $fatal(1, "overlap 7: DIV/SQRT accepted while FMAs of its slice were in flight");
        try_issue(GPU_FP_OP_FDIV, 4'b1111, 4, 5'd13, sixes, twos, zeros, threes, '0, 40, ok);
        if (!ok || pending(4) && exp_q[4].size() != 1) $fatal(1, "overlap 7: DIV/SQRT not accepted after the slice drained");
        try_issue(GPU_FP_OP_FMADD, 4'b1111, 4, 5'd14, ones, twos, ones, threes, '0, 4, ok);
        if (ok) $fatal(1, "overlap 7: FMA accepted while the DIV/SQRT of its slice was in flight");
        try_issue(GPU_FP_OP_FMADD, 4'b1111, 5, 5'd14, ones, twos, ones, threes, '0, 0, ok);
        if (!ok) $fatal(1, "overlap 7: FMA of another slice waited for the DIV/SQRT");
        try_issue(GPU_FP_OP_FMADD, 4'b1111, 4, 5'd14, ones, twos, ones, threes, '0, 60, ok);
        if (!ok) $fatal(1, "overlap 7: FMA after the DIV/SQRT of its slice not accepted");
        wait_idle(100, "DIV/SQRT keeps its slice");

        // 8. An empty-mask request completes in its accept cycle, so it waits for the FMAs of its slice.
        try_issue(GPU_FP_OP_FADD, 4'b1111, 6, 5'd15, ones, ones, zeros, twos, '0, 0, ok);
        if (!ok) $fatal(1, "overlap 8: FMA not accepted");
        try_issue(GPU_FP_OP_FADD, 4'b0000, 6, 5'd16, zeros, zeros, zeros, zeros, '0, 0, ok);
        if (ok) $fatal(1, "overlap 8: empty-mask request accepted beside an FMA of its slice");
        try_issue(GPU_FP_OP_FADD, 4'b0000, 6, 5'd16, zeros, zeros, zeros, zeros, '0, 20, ok);
        if (!ok) $fatal(1, "overlap 8: empty-mask request not accepted after its slice drained");
        wait_idle(100, "empty mask behind FMAs");

        // 9. Completion credits: one slice fills all MAX_INFLIGHT; the next request (of any slice) waits
        //    until a response is taken.
        consumer_on = 1'b0;
        rsp_ready = 1'b0;
        for (int k = 0; k < SLICES; k++) begin
            try_issue(GPU_FP_OP_FADD, 4'b1111, 7, 5'(k), ones, twos, zeros, threes, '0, 0, ok);
            if (!ok) $fatal(1, "overlap 9: request %0d within the credits not accepted", k);
        end
        try_issue(GPU_FP_OP_FADD, 4'b1111, 8, 5'd1, ones, twos, zeros, threes, '0, 10, ok);
        if (ok) $fatal(1, "overlap 9: request accepted beyond the completion credits");
        consumer_on = 1'b1;
        try_issue(GPU_FP_OP_FADD, 4'b1111, 8, 5'd1, ones, twos, zeros, threes, '0, 10, ok);
        if (!ok) $fatal(1, "overlap 9: request not accepted after a response was taken");
        wait_idle(100, "credits");

        // 10. Random mix with response backpressure; requests also go to slices with requests in flight.
        for (int phase = 0; phase < 3; phase++) begin
            rsp_ready_pct = (phase == 0) ? 100 : (phase == 1) ? 60 : 25;
            for (int k = 0; k < 4000; k++) begin
                w = (k % 2 == 0) ? int'($urandom_range(SLICES - 1)) :
                    free_warp(0, SLICES - 1, $urandom_range(SLICES - 1));
                if (w >= 0) random_request(w, $urandom_range(2), 25, ok);
                else begin @(posedge clk); #1; end
            end
            wait_idle(400, "random");
        end
        rsp_ready_pct = 100;
        consumer_on = 1'b0;
        rsp_ready = 1'b0;
        if (ovl_errors != 0) $fatal(1, "overlap tests: %0d errors", ovl_errors);
        $display("Gpu_fpBackend_tb overlap: responses=%0d fma_during_div=%0d div_behind_fma=%0d collisions=%0d admission_stops=%0d max_div_latency=%0d",
                 responses, cov_fma_during_div, cov_div_with_outstanding, cov_collision, cov_wait, max_div_latency);
    endtask

endmodule
/* verilator lint_on BLKSEQ */
/* verilator lint_on IMPORTSTAR */
/* verilator lint_on DECLFILENAME */
