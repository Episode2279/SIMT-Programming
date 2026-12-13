/* verilator lint_off DECLFILENAME */
// Gpu_collectiveUnit sum and max collectives against an exact oracle (tools/checks/gpu/run_gpu_collective_checks.py).
//
// Every case is one generation: the participating lanes arrive slice by slice (in a random slice order,
// some slices in two halves), the lanes outside it are halted (not live), and every participating slice
// must receive one response with the expected result bits, flags, rd and lane mask. Lanes that do not
// take part carry a signaling NaN in the request, so a lane that leaks into the arithmetic is visible.
// The sum oracle is exact: every case is built so that every partial sum of any association is exactly
// representable (small integers, also scaled into the subnormal range or by 2^100), so the result is the
// exact sum S of the participants; for S == 0 it is -0.0 when every participant is -0.0 and +0.0
// otherwise (RNE), and no flag is raised. Directed flag cases: a signaling NaN (NV, canonical NaN), a
// quiet NaN (no flag), +inf with -inf (NV), overflow (OF|NX), an inexact sum (NX). Max cases use an
// independent raw-bit oracle of maximumNumber (NV for a signaling NaN). "halt" cases complete without
// an arrival: all lanes are live while the participants arrive, then the others halt.
// Latency of a sum, from the completing edge to the first response: the participating slices are
// launched TREE_LANES/LANES adjacent slices at a time from the lowest pending one (one launch per
// cycle), and exactly the written partials are merged, TREE_LANES at a time, until one value remains:
//   bound = 2 + (launches - 1) + TL + merges * (TL + 1),  TL = COMMON_FMA_STAGES * log2(TREE_LANES).
// +CORRUPT flips one bit of the first expected result (negative control: the run must fail).
module Gpu_collective_tb #(parameter int LANES = 4, parameter int TREE_LANES = 8, parameter int SLICES = 8,
                           parameter int RANDOM_ROUNDS = 160);
    localparam int TOTAL = LANES * SLICES;
    localparam int WW = (SLICES > 1) ? $clog2(SLICES) : 1;
    localparam int WPT = TREE_LANES / LANES;
    localparam int TL = Common_fp_config::COMMON_FMA_STAGES * $clog2(TREE_LANES);
    localparam logic [31:0] SNAN = 32'h7fa00001, QNAN = 32'h7fc00000;

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic [TOTAL-1:0] live = '1;
    logic req_valid = 0, req_ready, req_max = 0;
    logic [WW-1:0] req_warp = '0;
    logic [4:0] req_rd = '0;
    logic [LANES-1:0] req_mask = '0;
    logic [LANES*32-1:0] req_values = '0;
    logic [TOTAL-1:0] blocked;
    logic rsp_valid, rsp_ready = 0, rsp_reduce, busy, bwait, processing;
    logic [WW-1:0] rsp_warp;
    logic [4:0] rsp_rd;
    logic [LANES-1:0] rsp_mask;
    logic [31:0] rsp_result;
    logic [4:0] rsp_fflags;

    Gpu_collectiveUnit #(.LANES(LANES), .TREE_LANES(TREE_LANES), .SLICES(SLICES)) dut (
        .i_clk(clk), .i_rst_n(rst_n), .i_live_lanes(live),
        .i_req_valid(req_valid), .o_req_ready(req_ready), .i_req_reduce(1'b1), .i_req_max(req_max),
        .i_req_warp(req_warp), .i_req_rd(req_rd), .i_req_mask(req_mask), .i_req_values(req_values),
        .o_blocked_lanes(blocked), .o_rsp_valid(rsp_valid), .i_rsp_ready(rsp_ready),
        .o_rsp_reduce(rsp_reduce), .o_rsp_warp(rsp_warp), .o_rsp_rd(rsp_rd), .o_rsp_mask(rsp_mask),
        .o_rsp_result(rsp_result), .o_rsp_fflags(rsp_fflags), .o_busy(busy), .o_barrier_wait(bwait),
        .o_processing(processing));

    longint cycle = 0;
    always @(posedge clk) cycle <= cycle + 1;
    task automatic tick; @(posedge clk); #1; endtask

    int cases = 0, value_errors = 0, flag_errors = 0, latency_errors = 0, protocol_errors = 0;
    bit corrupt_pending = 0;
    logic [31:0] rng = 32'h2545f491;
    function automatic logic [31:0] next_rand();
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    endfunction

    // ---- exact oracles ----
    // binary32 bits of the exact value s * 2^e (s != 0, |s| < 2^24, representable: checked).
    function automatic logic [31:0] exact_f32(input longint s, input int e);
        longint m;
        int p, ue;
        logic [31:0] r;
        m = (s < 0) ? -s : s;
        if (m == 0 || m >= (longint'(1) << 24)) $fatal(1, "exact_f32: magnitude out of range");
        p = 0;
        while ((m >> (p + 1)) != 0) p++;
        ue = p + e;
        if (ue >= -126) begin
            if (ue > 127) $fatal(1, "exact_f32: overflow");
            r = {(s < 0), 8'(ue + 127), 23'((m << (23 - p)) & 64'h7fffff)};
        end else begin
            if (e + 149 < 0) $fatal(1, "exact_f32: below the subnormal grid");
            r = {(s < 0), 8'd0, 23'(m << (e + 149))};
        end
        return r;
    endfunction
    function automatic logic is_nan(input logic [31:0] x); return x[30:23] == 8'hff && x[22:0] != 0; endfunction
    function automatic logic is_snan(input logic [31:0] x); return is_nan(x) && !x[22]; endfunction
    // maximumNumber on raw bits (independent of the DUT's helpers).
    function automatic logic [31:0] max32(input logic [31:0] a, b);
        logic [31:0] ka, kb;
        if (is_nan(a) && is_nan(b)) return QNAN;
        if (is_nan(a)) return b;
        if (is_nan(b)) return a;
        if (a[30:0] == 0 && b[30:0] == 0) return {a[31] & b[31], 31'b0};
        ka = a[31] ? ~a : (a ^ 32'h80000000);
        kb = b[31] ? ~b : (b ^ 32'h80000000);
        return (ka > kb) ? a : b;
    endfunction

    // Sum latency bound of a participation (see the header).
    function automatic int sum_bound(input logic [TOTAL-1:0] arrive);
        logic [SLICES-1:0] pending;
        int launches, n, merges, k;
        pending = '0;
        for (int w = 0; w < SLICES; w++) pending[w] = |arrive[w*LANES +: LANES];
        launches = 0;
        for (int w = 0; w < SLICES; w++)
            if (pending[w]) begin
                launches++;
                for (int s = 0; s < WPT; s++) if (w + s < SLICES) pending[w + s] = 1'b0;
            end
        n = launches; merges = 0;
        while (n > 1) begin k = (n + TREE_LANES - 1) / TREE_LANES; merges += k; n = k; end
        return 2 + (launches - 1) + TL + merges * (TL + 1);
    endfunction

    // One generation. arrive: participating lanes; halt: all lanes are live while they arrive, then the
    // others halt (completion without an arrival). check_latency: sums only.
    task automatic run_case(input string name, input bit is_max, input logic [TOTAL*32-1:0] vals,
                            input logic [TOTAL-1:0] arrive, input bit halt_others,
                            input logic [31:0] expected, input logic [4:0] expected_flags);
        longint complete_edge, first_rsp;
        bit halt;
        int responses, bound, order [SLICES];
        logic [SLICES-1:0] part, answered;
        logic [4:0] rd_of [SLICES];
        part = '0;
        for (int w = 0; w < SLICES; w++) part[w] = |arrive[w*LANES +: LANES];
        if (part == '0) $fatal(1, "%s: no participant", name);
        halt = halt_others && (arrive != '1);
        if (corrupt_pending) begin expected ^= 32'h1; corrupt_pending = 0; end
        while (busy) tick();
        live = halt ? '1 : arrive;
        req_max = is_max;
        // A random slice order (Fisher-Yates); some slices arrive in two halves.
        for (int w = 0; w < SLICES; w++) order[w] = w;
        for (int w = SLICES - 1; w > 0; w--) begin
            int j, t;
            j = int'(next_rand() % (w + 1)); t = order[w]; order[w] = order[j]; order[j] = t;
        end
        complete_edge = -1;
        for (int i = 0; i < SLICES; i++) begin
            int w;
            logic [LANES-1:0] m, first;
            w = order[i];
            m = arrive[w*LANES +: LANES];
            if (m == '0) continue;
            first = (next_rand() % 3 == 0) ? (m & LANES'(4'b0101)) : m;
            if (first == '0) first = m;
            for (int half = 0; half < 2; half++) begin
                logic [LANES-1:0] mh;
                mh = (half == 0) ? first : (m & ~first);
                if (mh == '0) continue;
                rd_of[w] = 5'(w + 3);
                req_warp = WW'(w); req_rd = rd_of[w]; req_mask = mh;
                for (int l = 0; l < LANES; l++)
                    req_values[l*32 +: 32] = mh[l] ? vals[(w*LANES + l)*32 +: 32] : SNAN;
                req_valid = 1;
                #1;
                while (!req_ready) tick();
                complete_edge = cycle;   // the fire edge is the next rising edge
                tick();
                req_valid = 0;
            end
        end
        if (halt) begin
            repeat (4) tick();
            if (rsp_valid || !busy || processing) begin
                $display("FAIL %s: completed before the waiting lanes halted", name); protocol_errors++;
            end
            live = arrive;
            complete_edge = cycle;
        end
        while (!rsp_valid) tick();
        first_rsp = cycle;
        responses = 0; answered = '0;
        while (responses < $countones(part)) begin
            while (!rsp_valid) tick();
            if (!rsp_reduce || !part[rsp_warp] || answered[rsp_warp] ||
                rsp_mask !== arrive[int'(rsp_warp)*LANES +: LANES] || rsp_rd !== rd_of[rsp_warp]) begin
                $display("FAIL %s: response warp=%0d mask=%h rd=%0d reduce=%0d", name, rsp_warp, rsp_mask,
                         rsp_rd, rsp_reduce);
                protocol_errors++;
            end
            if (rsp_result !== expected) begin
                $display("FAIL %s value warp=%0d got=%08h expected=%08h", name, rsp_warp, rsp_result, expected);
                value_errors++;
            end
            if (rsp_fflags !== expected_flags) begin
                $display("FAIL %s flags warp=%0d got=%02h expected=%02h", name, rsp_warp, rsp_fflags, expected_flags);
                flag_errors++;
            end
            answered[rsp_warp] = 1'b1;
            rsp_ready = 1; tick(); rsp_ready = 0;
            responses++;
        end
        bound = sum_bound(arrive);
        if (!is_max && int'(first_rsp - complete_edge) > bound) begin
            $display("FAIL %s latency=%0d bound=%0d", name, int'(first_rsp - complete_edge), bound);
            latency_errors++;
        end
        cases++;
        $display("CASE %-30s %s result=%08h expected=%08h flags=%02h expected_flags=%02h latency=%0d bound=%0d",
                 name, is_max ? "max" : "sum", rsp_result, expected, rsp_fflags, expected_flags,
                 int'(first_rsp - complete_edge), is_max ? 0 : bound);
        live = '1;
    endtask

    function automatic logic [TOTAL*32-1:0] fill(input logic [31:0] v);
        logic [TOTAL*32-1:0] r;
        for (int t = 0; t < TOTAL; t++) r[t*32 +: 32] = v;
        return r;
    endfunction

    // Exact sum of the participants of integers k_t scaled by 2^e (k_t = 0 is +0.0 or -0.0 by neg_zero).
    task automatic sum_case(input string name, input int k [TOTAL], input bit neg_zero [TOTAL], input int e,
                            input logic [TOTAL-1:0] arrive, input bit halt);
        logic [TOTAL*32-1:0] v;
        longint s;
        bit all_neg_zero;
        logic [31:0] expected;
        s = 0; all_neg_zero = 1;
        for (int t = 0; t < TOTAL; t++) begin
            v[t*32 +: 32] = (k[t] == 0) ? {neg_zero[t], 31'b0} : exact_f32(longint'(k[t]), e);
            if (arrive[t]) begin
                s += longint'(k[t]);
                if (!(k[t] == 0 && neg_zero[t])) all_neg_zero = 0;
            end
        end
        expected = (s != 0) ? exact_f32(s, e) : {all_neg_zero, 31'b0};
        run_case(name, 1'b0, v, arrive, halt, expected, 5'h00);
    endtask

    task automatic uniform(input string name, input logic [31:0] v, input logic [TOTAL-1:0] arrive,
                           input logic [31:0] expected);
        run_case(name, 1'b0, fill(v), arrive, 1'b0, expected, 5'h00);
    endtask

    initial begin
        logic [TOTAL*32-1:0] v;
        logic [TOTAL-1:0] m, full;
        int k [TOTAL];
        bit nz [TOTAL];
        int seed;
        if ($value$plusargs("SEED=%d", seed)) rng = 32'(seed) | 32'h1;
        corrupt_pending = $test$plusargs("CORRUPT");
        full = '1;
        repeat (3) tick(); rst_n = 1; tick();
        $display("CONFIG LANES=%0d TREE_LANES=%0d SLICES=%0d slices_per_launch=%0d TL=%0d", LANES, TREE_LANES,
                 SLICES, WPT, TL);
        // Zero signs and exact sums, every slice taking part.
        uniform("sum.all_one", 32'h3f800000, full, exact_f32(longint'(TOTAL), 0));
        uniform("sum.all_neg_zero", 32'h80000000, full, 32'h80000000);
        uniform("sum.all_pos_zero", 32'h00000000, full, 32'h00000000);
        uniform("sum.all_minus_one", 32'hbf800000, full, exact_f32(-longint'(TOTAL), 0));
        v = fill(32'h80000000); v[(TOTAL-1)*32 +: 32] = 32'h0;
        run_case("sum.neg_zeros_one_pos_last", 0, v, full, 0, 32'h0, 5'h00);
        v = fill(32'h80000000); v[0 +: 32] = 32'h0;
        run_case("sum.neg_zeros_one_pos_first", 0, v, full, 0, 32'h0, 5'h00);
        v = fill(32'h80000000); v[0 +: 32] = 32'h80000001;
        run_case("sum.neg_zeros_neg_subnormal", 0, v, full, 0, 32'h80000001, 5'h00);
        for (int t = 0; t < TOTAL; t++) v[t*32 +: 32] = (t % 2 != 0) ? 32'hbf800000 : 32'h3f800000;
        run_case("sum.cancel_to_pos_zero", 0, v, full, 0, 32'h0, 5'h00);
        // Sparse participation (the other lanes halted), all -0.0.
        m = '0; m[0 +: LANES] = '1;                      uniform("sum.slice0_neg_zero", 32'h80000000, m, 32'h80000000);
        m = '0; m[(SLICES-1)*LANES +: LANES] = '1;       uniform("sum.last_slice_neg_zero", 32'h80000000, m, 32'h80000000);
        m = '0; m[(SLICES > 1) ? LANES + 1 : 1] = 1'b1;  uniform("sum.one_lane_neg_zero", 32'h80000000, m, 32'h80000000);
        m = '0; for (int w = 0; w < SLICES; w += 2) m[w*LANES +: LANES] = '1;
        uniform("sum.even_slices_neg_zero", 32'h80000000, m, 32'h80000000);
        m = '0; for (int w = 1; w < SLICES; w += 2) m[w*LANES +: LANES] = '1;
        if (m != '0) uniform("sum.odd_slices_neg_zero", 32'h80000000, m, 32'h80000000);
        m = '0; for (int t = 1; t < TOTAL; t += 2) m[t] = 1'b1;
        uniform("sum.odd_lanes_neg_zero", 32'h80000000, m, 32'h80000000);
        m = '0; for (int t = 0; t < TOTAL; t += 2) m[t] = 1'b1;
        uniform("sum.even_lanes_one", 32'h3f800000, m, exact_f32(longint'(TOTAL / 2), 0));
        // Completion by halting: the participants arrive while every lane is live, then the rest halt.
        m = '0; m[0 +: LANES] = '1;
        run_case("halt.slice0_neg_zero", 0, fill(32'h80000000), m, 1, 32'h80000000, 5'h00);
        m = full; m[(SLICES-1)*LANES +: LANES] = '0;
        if (m != '0) run_case("halt.last_slice_neg_zero", 0, fill(32'h80000000), m, 1, 32'h80000000, 5'h00);
        m = '0; for (int w = 0; w < SLICES; w += 2) m[w*LANES +: LANES] = '1;
        run_case("halt.even_slices_one", 0, fill(32'h3f800000), m, 1, exact_f32(longint'($countones(m)), 0), 5'h00);
        // Random exact sums: small integers (zeros of either sign), also scaled into the subnormal range,
        // across the subnormal/normal boundary and by 2^100, over random participations.
        for (int round = 0; round < RANDOM_ROUNDS; round++) begin
            int e, spread;
            bit halt;
            string name;
            case (round % 4)
                0: e = 0;
                1: e = -149;
                2: e = -130;
                default: e = 100;
            endcase
            spread = (round % 5 == 0) ? 0 : ((round % 5 == 1) ? 1 : 6);   // 0: zeros only
            m = '0;
            for (int w = 0; w < SLICES; w++) begin
                case (next_rand() % 4)
                    0: m[w*LANES +: LANES] = '0;
                    1: m[w*LANES +: LANES] = LANES'(next_rand());
                    default: m[w*LANES +: LANES] = '1;
                endcase
            end
            if (m == '0) m[int'(next_rand() % TOTAL)] = 1'b1;
            for (int t = 0; t < TOTAL; t++) begin
                k[t] = (spread == 0) ? 0 : int'(next_rand() % (2 * spread + 1)) - spread;
                nz[t] = (round % 10 == 0) ? 1'b1 : 1'((next_rand() >> 7) & 1);
            end
            halt = (round % 7 == 3);
            name = $sformatf("random.%0d.e%0d", round, e);
            sum_case(name, k, nz, e, m, halt);
        end
        // Flags of the whole reduction (IEEE binary32, RNE by encoding).
        v = fill(32'h3f800000); v[(TOTAL/2)*32 +: 32] = SNAN;
        run_case("flags.snan", 0, v, full, 0, QNAN, 5'h10);
        m = '0; m[(SLICES-1)*LANES +: LANES] = '1; v = fill(32'h3f800000); v[((SLICES-1)*LANES)*32 +: 32] = SNAN;
        run_case("flags.snan_last_slice_only", 0, v, m, 0, QNAN, 5'h10);
        v = fill(32'h3f800000); v[(TOTAL-1)*32 +: 32] = 32'h7fc00123;
        run_case("flags.qnan", 0, v, full, 0, QNAN, 5'h00);
        v = fill(32'h0); v[0 +: 32] = 32'h7f800000; v[(TOTAL-1)*32 +: 32] = 32'hff800000;
        run_case("flags.inf_minus_inf", 0, v, full, 0, QNAN, 5'h10);
        run_case("flags.overflow", 0, fill(32'h7f7fffff), full, 0, 32'h7f800000, 5'h05);
        run_case("flags.negative_overflow", 0, fill(32'hff7fffff), full, 0, 32'hff800000, 5'h05);
        v = fill(32'h2b800000); v[0 +: 32] = 32'h3f800000;    // 1 + (TOTAL-1) * 2^-40
        run_case("flags.inexact", 0, v, full, 0, 32'h3f800000, 5'h01);
        // Max: maximumNumber, NV for a signaling NaN.
        for (int t = 0; t < TOTAL; t++) v[t*32 +: 32] = exact_f32(longint'(t + 1), 0);
        v[0 +: 32] = SNAN;
        run_case("max.snan", 1, v, full, 0, exact_f32(longint'(TOTAL), 0), 5'h10);
        v = fill(32'hbf800000); v[(TOTAL-1)*32 +: 32] = SNAN;
        run_case("max.snan_last", 1, v, full, 0, 32'hbf800000, 5'h10);
        v = fill(QNAN); v[32 +: 32] = 32'hc0000000;
        run_case("max.qnan_number", 1, v, full, 0, 32'hc0000000, 5'h00);
        uniform("sum.after_max_neg_zero", 32'h80000000, full, 32'h80000000);
        run_case("max.all_neg_zero", 1, fill(32'h80000000), full, 0, 32'h80000000, 5'h00);
        v = fill(32'h80000000); v[(TOTAL-1)*32 +: 32] = 32'h0;
        run_case("max.mixed_zero", 1, v, full, 0, 32'h0, 5'h00);
        m = '0; m[0 +: TOTAL/2] = '1; v = fill(32'h3f800000); v[(TOTAL-1)*32 +: 32] = SNAN;   // not participating
        run_case("max.snan_not_participating", 1, v, m, 0, 32'h3f800000, 5'h00);
        $display("SUMMARY LANES=%0d TREE_LANES=%0d SLICES=%0d cases=%0d value_errors=%0d flag_errors=%0d latency_errors=%0d protocol_errors=%0d",
                 LANES, TREE_LANES, SLICES, cases, value_errors, flag_errors, latency_errors, protocol_errors);
        if (value_errors + flag_errors + latency_errors + protocol_errors == 0) $display("PASS gpu collective");
        $finish;
    end
    initial begin #50000000; $fatal(1, "timeout"); end
endmodule
