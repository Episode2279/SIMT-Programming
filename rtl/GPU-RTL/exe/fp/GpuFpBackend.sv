/* verilator lint_off DECLFILENAME */
/* verilator lint_off IMPORTSTAR */
import Gpu_types::*;
import Rvv_types::*;

// Pipelined SIMT floating-point backend.
//
// FMA-family operations use the five-stage shared FMA and EXP uses a six-stage
// pipeline. Tags travel beside each fixed-latency pipeline and a completion FIFO
// of MAX_INFLIGHT entries (the completion credits) absorbs register-file
// backpressure. Fixed-latency requests of one slice (four threads) may be in
// flight together, as those of different slices: they complete in request order
// (EXP is one stage longer than FMA, and an FMA directly behind an EXP waits a
// cycle), so every slice's responses leave in request order. The core's
// per-register scoreboards order dependent instructions.
//
// DIV/SQRT run on each lane's FP32 DIV/SQRT unit (Common_fp32DivSqrt, beside the
// lane FMA in Rvv_fpSharedFma), one slice-wide DIV/SQRT at a time. Its latency
// varies, so it keeps a slice to itself: it is accepted only when its slice has
// nothing in flight, and no other request of that slice is accepted until its
// response leaves (an immediate request, an empty mask or an unsupported
// operation, also needs its slice empty, because it completes in its accept
// cycle). FMA-family and EXP requests of other slices keep issuing and completing
// while it is in progress. A DIV/SQRT waits only for the units (the structural
// hazard) and its own slice, not for older FMA/EXP work of other slices. The lane
// results are gathered in the iteration context, which holds the warp result
// until the completion FIFO's single enqueue port is free: fixed-latency
// completions, which cannot wait, have priority; in a cycle in which a complete
// DIV/SQRT result loses that port no new FMA/EXP request is admitted, so the
// fixed pipelines empty and the result enqueues within EXP_STAGES cycles.
module Gpu_fpBackend #(
    parameter int unsigned LANES          = 4,
    parameter int unsigned SLICES          = 1,
    parameter int unsigned SLICE_W         = (SLICES > 1) ? $clog2(SLICES) : 1,
    parameter int unsigned REG_ADDR       = 5,
    parameter int unsigned MAX_INFLIGHT   = 4
) (
    input  logic                    i_clk,
    input  logic                    i_rst_n,

    input  logic                    i_req_valid,
    output logic                    o_req_ready,
    input  logic [SLICE_W-1:0]       i_req_warp,
    input  logic [REG_ADDR-1:0]     i_req_rd,
    input  logic [LANES-1:0]        i_active_mask,
    input  logic [GPU_FP_OP_W-1:0]  i_op,
    input  logic [2:0]              i_rm,
    input logic [LANES*3-1:0] i_lane_rm,
    input  logic [(LANES*32)-1:0]   i_src1,
    input  logic [(LANES*32)-1:0]   i_src2,
    input  logic [(LANES*32)-1:0]   i_src3,

    output logic                    o_rsp_valid,
    input  logic                    i_rsp_ready,
    output logic [SLICE_W-1:0]       o_rsp_warp,
    output logic [REG_ADDR-1:0]     o_rsp_rd,
    output logic [LANES-1:0]        o_rsp_mask,
    output logic [(LANES*32)-1:0]   o_results,
    output logic [(LANES*5)-1:0]    o_fflags,
    output logic                    o_busy
);

    localparam int unsigned FMA_STAGES = Common_fp_config::COMMON_FMA_STAGES;
    localparam int unsigned EXP_STAGES = 6;
    localparam int unsigned PTR_W = (MAX_INFLIGHT > 1)
        ? $clog2(MAX_INFLIGHT) : 1;
    localparam int unsigned COUNT_W = $clog2(MAX_INFLIGHT + 1);
    localparam logic [31:0] FP_QNAN = 32'h7fc0_0000;

    typedef struct packed {
        logic [SLICE_W-1:0]   warp;
        logic [REG_ADDR-1:0] rd;
        logic [LANES-1:0]    mask;
    } fp_tag_t;

    logic req_is_fma;
    logic req_is_exp;
    logic req_is_iter;
    logic req_is_user;         // SIMT-LAB: a user operator; it shares the DIV/SQRT (iteration) context
    logic req_is_supported;
    logic req_fire;
    logic rsp_fire;
    logic [2:0] effective_rm;
    logic [RVV_FP_OP_W-1:0] rvv_arch_op;

    logic [LANES-1:0] shared_req_ready;   // a lane's DIV/SQRT unit accepts a request
    logic [LANES-1:0] shared_busy;        // a lane's DIV/SQRT unit is busy or holds a result
    logic [LANES-1:0] arch_rsp_valid;
    logic [LANES-1:0] iter_rsp_valid;
    logic [LANES-1:0] exp_rsp_valid;
    // SIMT-LAB: the lanes' user-operator slots, and the DIV/SQRT units' own results (iter_rsp_* is
    // now whichever of the two answered: only one variable-latency request is in flight at a time).
    logic [LANES-1:0] user_ready;
    logic [LANES-1:0] user_rsp_valid;
    logic [31:0] user_rsp_result [0:LANES-1];
    logic [4:0] user_rsp_fflags [0:LANES-1];
    logic [LANES-1:0] div_rsp_valid;
    logic [31:0] div_rsp_result [0:LANES-1];
    logic [4:0] div_rsp_fflags [0:LANES-1];
    logic [31:0] arch_rsp_result [0:LANES-1];
    logic [31:0] iter_rsp_result [0:LANES-1];
    logic [31:0] exp_rsp_result [0:LANES-1];
    logic [4:0] arch_rsp_fflags [0:LANES-1];
    logic [4:0] iter_rsp_fflags [0:LANES-1];
    logic [4:0] exp_rsp_fflags [0:LANES-1];
    logic all_active_shared_ready;

    logic [FMA_STAGES-1:0] fma_tag_valid_q;
    fp_tag_t fma_tag_q [0:FMA_STAGES-1];
    logic [EXP_STAGES-1:0] exp_tag_valid_q;
    fp_tag_t exp_tag_q [0:EXP_STAGES-1];
    logic fma_completion_valid;
    logic exp_completion_valid;
    logic fixed_completion_valid;
    fp_tag_t fixed_completion_tag;
    logic [(LANES*32)-1:0] fixed_completion_results;
    logic [(LANES*5)-1:0] fixed_completion_fflags;

    logic iter_active_q;
    fp_tag_t iter_tag_q;
    logic [LANES-1:0] iter_done_mask_q;
    logic [(LANES*32)-1:0] iter_results_q;
    logic [(LANES*5)-1:0] iter_fflags_q;
    logic [LANES-1:0] iter_completion_mask_c;
    logic iter_completion_valid;
    logic iter_enqueue;
    logic iter_completion_wait;
    logic [(LANES*32)-1:0] iter_completion_results_c;
    logic [(LANES*5)-1:0] iter_completion_fflags_c;

    // Requests of each slice accepted and not yet answered, and the slices whose DIV/SQRT is in flight.
    logic [COUNT_W-1:0] slice_count_q [0:SLICES-1];
    logic [SLICES-1:0] slice_iter_q;
    logic slice_rsp;
    logic [COUNT_W-1:0] outstanding_count_q;
    logic capacity_available;
    logic warp_available;
    logic fixed_slot_available;
    logic immediate_request;

    logic enqueue_valid;
    fp_tag_t enqueue_tag;
    logic [(LANES*32)-1:0] enqueue_results;
    logic [(LANES*5)-1:0] enqueue_fflags;


    initial begin
        if ((LANES == 0) || (SLICES == 0) || (MAX_INFLIGHT == 0)) begin
            $error("Gpu_fpBackend requires positive LANES/SLICES/MAX_INFLIGHT");
        end
    end

    always_comb begin
        req_is_fma = 1'b0;
        req_is_exp = 1'b0;
        req_is_iter = 1'b0;
        req_is_user = 1'b0;
        req_is_supported = 1'b1;
        rvv_arch_op = RVV_FP_OP_NONE;

        unique case (i_op)
            GPU_FP_OP_FADD: begin
                req_is_fma = 1'b1;
                rvv_arch_op = RVV_FP_OP_FADD;
            end
            GPU_FP_OP_FSUB: begin
                req_is_fma = 1'b1;
                rvv_arch_op = RVV_FP_OP_FSUB;
            end
            GPU_FP_OP_FMUL: begin
                req_is_fma = 1'b1;
                rvv_arch_op = RVV_FP_OP_FMUL;
            end
            GPU_FP_OP_FMADD: begin
                req_is_fma = 1'b1;
                rvv_arch_op = RVV_FP_OP_FMADD;
            end
            GPU_FP_OP_EXP: req_is_exp = 1'b1;
            GPU_FP_OP_FMSUB: begin
                req_is_fma = 1'b1;
                rvv_arch_op = RVV_FP_OP_FMSUB;
            end
            GPU_FP_OP_FNMSUB: begin
                req_is_fma = 1'b1;
                rvv_arch_op = RVV_FP_OP_FNMSUB;
            end
            GPU_FP_OP_FNMADD: begin
                req_is_fma = 1'b1;
                rvv_arch_op = RVV_FP_OP_FNMADD;
            end
            GPU_FP_OP_FDIV,
            GPU_FP_OP_FSQRT: req_is_iter = 1'b1;
            // SIMT-LAB: variable latency, like DIV/SQRT: the request keeps its slice to itself.
            GPU_FP_OP_USER: begin
                req_is_iter = 1'b1;
                req_is_user = 1'b1;
            end
            default: req_is_supported = 1'b0;
        endcase
    end

    assign effective_rm = (i_rm <= 3'b100) ? i_rm : 3'b000;

    always_comb begin
        all_active_shared_ready = 1'b1;
        for (int lane = 0; lane < LANES; lane++) begin
            if (i_active_mask[lane] && !(req_is_user ? user_ready[lane] : shared_req_ready[lane])) begin
                all_active_shared_ready = 1'b0;
            end
        end
    end

    Common_computeQueue #(.LANES(LANES),.K(MAX_INFLIGHT),.TAG_W($bits(fp_tag_t))) u_completion (
        .i_clk(i_clk),.i_rst(i_rst_n),.i_reserve(req_fire),.o_reserve_ready(capacity_available),
        .i_finish(enqueue_valid),.i_tag(enqueue_tag),.i_results(enqueue_results),.i_flags(enqueue_fflags),
        .o_valid(o_rsp_valid),.i_ready(i_rsp_ready),
        .o_tag({o_rsp_warp,o_rsp_rd,o_rsp_mask}),
        .o_results(o_results),.o_flags(o_fflags),.o_outstanding(outstanding_count_q));
    assign rsp_fire=o_rsp_valid && i_rsp_ready;
    // The requesting slice (warp_available): a fixed-latency request needs no DIV/SQRT of its slice in flight;
    // a DIV/SQRT or an immediate request needs its slice empty. A response of the slice leaving in this cycle
    // counts as gone (it is that DIV/SQRT, or the slice's last request).
    assign slice_rsp = rsp_fire && (o_rsp_warp == i_req_warp);
    always_comb begin
        if (immediate_request || req_is_iter)
            warp_available = (slice_count_q[i_req_warp] == '0) ||
                ((slice_count_q[i_req_warp] == COUNT_W'(1)) && slice_rsp);
        else
            warp_available = !slice_iter_q[i_req_warp] || slice_rsp;
    end

    // EXP is one stage longer than FMA. An EXP accepted on the immediately
    // preceding cycle would otherwise collide with a new FMA completion. A
    // one-cycle admission bubble preserves the one-enqueue completion FIFO.
    assign fixed_slot_available = !req_is_fma || !exp_tag_valid_q[0];
    assign immediate_request = (i_active_mask == '0) || !req_is_supported;
    // A complete DIV/SQRT result that loses the enqueue port to a fixed-latency
    // completion stops fixed-latency admission until it is enqueued.
    assign iter_completion_wait = iter_completion_valid && fixed_completion_valid;

    always_comb begin
        o_req_ready = 1'b0;
        if (capacity_available && warp_available) begin
            if (immediate_request) begin
                o_req_ready = !fixed_completion_valid && !iter_completion_valid;
            end else if (req_is_iter) begin
                o_req_ready = !iter_active_q && all_active_shared_ready;
            end else if (req_is_fma || req_is_exp) begin
                o_req_ready = fixed_slot_available && !iter_completion_wait;
            end
        end
    end
    assign req_fire = i_req_valid && o_req_ready;

    generate
        genvar lane_gen;
        for (lane_gen = 0; lane_gen < LANES; lane_gen++) begin : gen_fp_lane
            Rvv_fpSharedFma u_shared_fma (
                .i_clk          (i_clk),
                .i_rst          (i_rst_n),
                .i_arch_valid   (req_fire && i_active_mask[lane_gen] && req_is_fma),
                .i_arch_a       (i_src1[(lane_gen*32) +: 32]),
                .i_arch_b       (i_src2[(lane_gen*32) +: 32]),
                .i_arch_c       (i_src3[(lane_gen*32) +: 32]),
                .i_arch_op      (rvv_arch_op),
                .i_arch_rm      (Common_fp_config::COMMON_FP_SEMANTICS==2 ?
                    i_lane_rm[lane_gen*3 +: 3] : effective_rm),
                .i_iter_valid   (req_fire && i_active_mask[lane_gen] && req_is_iter && !req_is_user),
                .i_iter_sqrt    (i_op == GPU_FP_OP_FSQRT),
                .i_iter_lhs     (i_src1[(lane_gen*32) +: 32]),
                .i_iter_rhs     (i_src2[(lane_gen*32) +: 32]),
                .i_iter_rm      (Common_fp_config::COMMON_FP_SEMANTICS==2 ?
                    i_lane_rm[lane_gen*3 +: 3] : effective_rm),
                .o_iter_ready   (shared_req_ready[lane_gen]),
                .o_busy         (shared_busy[lane_gen]),
                /* verilator lint_off PINCONNECTEMPTY */
                .o_fma_busy     (),   // the backend's tags order its completions
                /* verilator lint_on PINCONNECTEMPTY */
                .o_arch_valid   (arch_rsp_valid[lane_gen]),
                .o_arch_result  (arch_rsp_result[lane_gen]),
                .o_arch_fflags  (arch_rsp_fflags[lane_gen]),
                .o_iter_valid   (div_rsp_valid[lane_gen]),
                // The iteration context below takes every lane result at once.
                .i_iter_ready   (1'b1),
                .o_iter_result  (div_rsp_result[lane_gen]),
                .o_iter_fflags  (div_rsp_fflags[lane_gen])
            );

            // SIMT-LAB: this lane's user-operator slot (rtl/ops).  i_rm carries the slot number.
            Simt_userOpLane u_user_op (
                .i_clk    (i_clk),
                .i_rst_n  (i_rst_n),
                .i_valid  (req_fire && i_active_mask[lane_gen] && req_is_user),
                .i_slot   (i_rm[1:0]),
                .i_a      (i_src1[(lane_gen*32) +: 32]),
                .i_b      (i_src2[(lane_gen*32) +: 32]),
                .i_c      (i_src3[(lane_gen*32) +: 32]),
                .o_ready  (user_ready[lane_gen]),
                .o_valid  (user_rsp_valid[lane_gen]),
                .o_result (user_rsp_result[lane_gen]),
                .o_fflags (user_rsp_fflags[lane_gen])
            );
            assign iter_rsp_valid[lane_gen]  = div_rsp_valid[lane_gen] || user_rsp_valid[lane_gen];
            assign iter_rsp_result[lane_gen] = user_rsp_valid[lane_gen] ? user_rsp_result[lane_gen]
                                                                         : div_rsp_result[lane_gen];
            assign iter_rsp_fflags[lane_gen] = user_rsp_valid[lane_gen] ? user_rsp_fflags[lane_gen]
                                                                         : div_rsp_fflags[lane_gen];

            Rvv_fpExpApprox #(
                .PIPE_STAGES(6)
            ) u_exp (
                .i_clk    (i_clk),
                .i_rst    (i_rst_n),
                .i_valid  (req_fire && i_active_mask[lane_gen] && req_is_exp),
                .i_x      (i_src1[(lane_gen*32) +: 32]),
                .o_valid  (exp_rsp_valid[lane_gen]),
                .o_result (exp_rsp_result[lane_gen]),
                .o_fflags (exp_rsp_fflags[lane_gen])
            );
        end
    endgenerate

    assign fma_completion_valid = fma_tag_valid_q[FMA_STAGES-1];
    assign exp_completion_valid = exp_tag_valid_q[EXP_STAGES-1];
    assign fixed_completion_valid = fma_completion_valid || exp_completion_valid;

    always_comb begin
        fixed_completion_tag = fma_completion_valid
            ? fma_tag_q[FMA_STAGES-1] : exp_tag_q[EXP_STAGES-1];
        fixed_completion_results = '0;
        fixed_completion_fflags = '0;
        for (int lane = 0; lane < LANES; lane++) begin
            if (fixed_completion_tag.mask[lane]) begin
                if (fma_completion_valid) begin
                    fixed_completion_results[(lane*32) +: 32] =
                        arch_rsp_result[lane];
                    fixed_completion_fflags[(lane*5) +: 5] =
                        arch_rsp_fflags[lane];
                end else begin
                    fixed_completion_results[(lane*32) +: 32] =
                        exp_rsp_result[lane];
                    fixed_completion_fflags[(lane*5) +: 5] =
                        exp_rsp_fflags[lane];
                end
            end
        end
    end

    always_comb begin
        iter_completion_mask_c = iter_done_mask_q | iter_rsp_valid;
        iter_completion_results_c = iter_results_q;
        iter_completion_fflags_c = iter_fflags_q;
        for (int lane = 0; lane < LANES; lane++) begin
            if (iter_rsp_valid[lane] && iter_tag_q.mask[lane]) begin
                iter_completion_results_c[(lane*32) +: 32] = iter_rsp_result[lane];
                iter_completion_fflags_c[(lane*5) +: 5] = iter_rsp_fflags[lane];
            end
        end
    end
    assign iter_completion_valid = iter_active_q && (&iter_completion_mask_c);
    assign iter_enqueue = iter_completion_valid && !fixed_completion_valid;

    always_comb begin
        enqueue_valid = 1'b0;
        enqueue_tag = '0;
        enqueue_results = '0;
        enqueue_fflags = '0;

        if (fixed_completion_valid) begin
            enqueue_valid = 1'b1;
            enqueue_tag = fixed_completion_tag;
            enqueue_results = fixed_completion_results;
            enqueue_fflags = fixed_completion_fflags;
        end else if (iter_enqueue) begin
            enqueue_valid = 1'b1;
            enqueue_tag = iter_tag_q;
            enqueue_results = iter_completion_results_c;
            enqueue_fflags = iter_completion_fflags_c;
        end else if (req_fire && immediate_request) begin
            enqueue_valid = 1'b1;
            enqueue_tag.warp = (SLICES == 1) ? '0 : i_req_warp;
            enqueue_tag.rd = i_req_rd;
            enqueue_tag.mask = i_active_mask;
            if (!req_is_supported) begin
                for (int lane = 0; lane < LANES; lane++) begin
                    if (i_active_mask[lane]) begin
                        enqueue_results[(lane*32) +: 32] = FP_QNAN;
                        enqueue_fflags[(lane*5) +: 5] = 5'b1_0000;
                    end
                end
            end
        end
    end

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            fma_tag_valid_q <= '0;
            exp_tag_valid_q <= '0;
            iter_active_q <= 1'b0;
            iter_tag_q <= '0;
            iter_done_mask_q <= '0;
            iter_results_q <= '0;
            iter_fflags_q <= '0;
            slice_iter_q <= '0;
            for (int slice = 0; slice < SLICES; slice++) slice_count_q[slice] <= '0;
            for (int stage = 0; stage < FMA_STAGES; stage++) begin
                fma_tag_q[stage] <= '0;
            end
            for (int stage = 0; stage < EXP_STAGES; stage++) begin
                exp_tag_q[stage] <= '0;
            end
        end else begin
            fma_tag_valid_q[0] <= req_fire && req_is_fma &&
                (i_active_mask != '0);
            exp_tag_valid_q[0] <= req_fire && req_is_exp &&
                (i_active_mask != '0);
            if (req_fire && (req_is_fma || req_is_exp)) begin
                if (req_is_fma) begin
                    fma_tag_q[0].warp <= (SLICES == 1) ? '0 : i_req_warp;
                    fma_tag_q[0].rd <= i_req_rd;
                    fma_tag_q[0].mask <= i_active_mask;
                end else begin
                    exp_tag_q[0].warp <= (SLICES == 1) ? '0 : i_req_warp;
                    exp_tag_q[0].rd <= i_req_rd;
                    exp_tag_q[0].mask <= i_active_mask;
                end
            end
            for (int stage = 1; stage < FMA_STAGES; stage++) begin
                fma_tag_valid_q[stage] <= fma_tag_valid_q[stage-1];
                fma_tag_q[stage] <= fma_tag_q[stage-1];
            end
            for (int stage = 1; stage < EXP_STAGES; stage++) begin
                exp_tag_valid_q[stage] <= exp_tag_valid_q[stage-1];
                exp_tag_q[stage] <= exp_tag_q[stage-1];
            end

            if (req_fire && req_is_iter && (i_active_mask != '0)) begin
                iter_active_q <= 1'b1;
                iter_tag_q.warp <= (SLICES == 1) ? '0 : i_req_warp;
                iter_tag_q.rd <= i_req_rd;
                iter_tag_q.mask <= i_active_mask;
                iter_done_mask_q <= ~i_active_mask;
                iter_results_q <= '0;
                iter_fflags_q <= '0;
            end else if (iter_active_q) begin
                iter_done_mask_q <= iter_completion_mask_c;
                iter_results_q <= iter_completion_results_c;
                iter_fflags_q <= iter_completion_fflags_c;
                if (iter_enqueue) iter_active_q <= 1'b0;
            end

            for (int slice = 0; slice < SLICES; slice++)
                slice_count_q[slice] <= slice_count_q[slice] +
                    COUNT_W'(req_fire && ((SLICES == 1) || (int'(i_req_warp) == slice))) -
                    COUNT_W'(rsp_fire && ((SLICES == 1) || (int'(o_rsp_warp) == slice)));
            // A DIV/SQRT is its slice's only request in flight: its response clears the bit.
            if (rsp_fire) slice_iter_q[o_rsp_warp] <= 1'b0;
            if (req_fire && req_is_iter && !immediate_request) slice_iter_q[i_req_warp] <= 1'b1;

`ifndef SYNTHESIS
            if (fma_completion_valid && exp_completion_valid) begin
                $error("Gpu_fpBackend fixed-latency completion collision");
            end
            if (fma_completion_valid &&
                ((arch_rsp_valid & fixed_completion_tag.mask) !=
                 fixed_completion_tag.mask)) begin
                $error("Gpu_fpBackend missing active-lane FMA completion");
            end
            if (exp_completion_valid &&
                ((exp_rsp_valid & fixed_completion_tag.mask) !=
                 fixed_completion_tag.mask)) begin
                $error("Gpu_fpBackend missing active-lane EXP completion");
            end
            if (|(iter_rsp_valid & ~iter_tag_q.mask) ||
                (|iter_rsp_valid && !iter_active_q)) begin
                $error("Gpu_fpBackend DIV/SQRT result without an active lane");
            end
            if (|(iter_rsp_valid & iter_done_mask_q & iter_tag_q.mask)) begin
                $error("Gpu_fpBackend second DIV/SQRT result of one lane");
            end
            if (rsp_fire && slice_iter_q[o_rsp_warp] && slice_count_q[o_rsp_warp] != COUNT_W'(1))
                $fatal(1, "Gpu_fpBackend DIV/SQRT slice with another request in flight");
            for (int slice = 0; slice < SLICES; slice++)
                if (int'(slice_count_q[slice]) > MAX_INFLIGHT)
                    $fatal(1, "Gpu_fpBackend slice %0d exceeds the completion credits", slice);
`endif
        end
    end

    assign o_busy = (outstanding_count_q != '0) || iter_active_q ||
        (|shared_busy) || !(&user_ready);

`ifndef SYNTHESIS
    // Simulation check: the responses of every slice leave in the order of its requests (destination
    // register and lane mask of each request, per slice).
    logic [REG_ADDR+LANES-1:0] order_q [0:SLICES-1][$];
    always_ff @(posedge i_clk) if (i_rst_n) begin
        if (rsp_fire) begin
            assert (order_q[o_rsp_warp].size() != 0 && order_q[o_rsp_warp][0] == {o_rsp_rd, o_rsp_mask})
                else $fatal(1, "Gpu_fpBackend response of slice %0d out of request order", o_rsp_warp);
            if (order_q[o_rsp_warp].size() != 0) void'(order_q[o_rsp_warp].pop_front());
        end
        if (req_fire) order_q[(SLICES == 1) ? '0 : i_req_warp].push_back({i_req_rd, i_active_mask});
    end
`endif

endmodule
/* verilator lint_on IMPORTSTAR */
/* verilator lint_on DECLFILENAME */
