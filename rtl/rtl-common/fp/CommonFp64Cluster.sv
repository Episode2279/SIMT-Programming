// Partition-local resource pool of SERIAL_REFERENCE workers.
// Instantiate once per GPU partition: this module does not implement any
// cross-partition sharing or promise a pipelined FMA initiation interval.
// NUM_FMA_UNITS counts FMA/helper workers; NUM_DIVSQRT_UNITS independently
// counts iterative DIV/SQRT workers. DIV/SQRT workers contain no FMA/helpers.
// At most one response per requester per cycle; responses may complete out of
// order, so adapters MUST retain ownership/dependencies until tagged completion.
module CommonFp64Cluster #(
    parameter integer REQUEST_PORTS = 4,
    parameter integer NUM_FMA_UNITS = 2,
    parameter integer NUM_DIVSQRT_UNITS = 1,
    parameter bit PIPELINED_FMA = 1'b1,
    parameter integer TAG_WIDTH = 8
) (
    input logic i_clk, i_rst_n,
    input logic [REQUEST_PORTS-1:0] i_valid,
    output logic [REQUEST_PORTS-1:0] o_ready,
    input logic [REQUEST_PORTS-1:0][4:0] i_op,
    input logic [REQUEST_PORTS-1:0][63:0] i_a, i_b, i_c,
    input logic [REQUEST_PORTS-1:0][2:0] i_rm,
    input logic [REQUEST_PORTS-1:0] i_int64, i_signed,
    input logic [REQUEST_PORTS-1:0][TAG_WIDTH-1:0] i_tag,
    output logic [REQUEST_PORTS-1:0] o_valid,
    input logic [REQUEST_PORTS-1:0] i_ready,
    output logic [REQUEST_PORTS-1:0][63:0] o_result,
    output logic [REQUEST_PORTS-1:0][4:0] o_fflags,
    output logic [REQUEST_PORTS-1:0] o_illegal,
    output logic [REQUEST_PORTS-1:0][TAG_WIDTH-1:0] o_tag
);
    import Common_fp64_types::*;
    localparam integer UNITS = NUM_FMA_UNITS + NUM_DIVSQRT_UNITS;
    localparam integer PORT_W = REQUEST_PORTS > 1 ? $clog2(REQUEST_PORTS) : 1;
    localparam integer UNIT_W = UNITS > 1 ? $clog2(UNITS) : 1;
    localparam integer WORKER_TAG_W = PORT_W + TAG_WIDTH;
    logic [UNITS-1:0] req_valid, req_ready, rsp_valid, rsp_ready;
    logic [UNITS-1:0][4:0] req_op, rsp_flags;
    logic [UNITS-1:0][63:0] req_a, req_b, req_c, rsp_result;
    logic [UNITS-1:0][2:0] req_rm;
    logic [UNITS-1:0] req_int64, req_signed, rsp_illegal;
    logic [UNITS-1:0][WORKER_TAG_W-1:0] req_tag, rsp_tag;
    logic [UNITS-1:0][PORT_W-1:0] issue_rr_q, issue_port;
    logic [REQUEST_PORTS-1:0][UNIT_W-1:0] response_rr_q, response_unit;
    logic [REQUEST_PORTS-1:0] response_locked_q;
    logic [REQUEST_PORTS-1:0][UNIT_W-1:0] response_lock_q;
    logic [REQUEST_PORTS-1:0] consumed;
    function automatic logic [REQUEST_PORTS-1:0] pick_request(
        input logic [REQUEST_PORTS-1:0] candidates, input logic [PORT_W-1:0] cursor);
        logic [REQUEST_PORTS-1:0] masked, prefix, all_prefix;
        logic [PORT_W-1:0] normalized;
        normalized=PORT_W'(int'(cursor)%REQUEST_PORTS);
        for(int p=0;p<REQUEST_PORTS;p++) masked[p]=candidates[p]&&PORT_W'(p)>=normalized;
        prefix=masked; all_prefix=candidates;
        for(int step=1;step<REQUEST_PORTS;step*=2)begin
            prefix |= prefix<<step; all_prefix |= all_prefix<<step;
        end
        return (|masked) ? masked & ~(prefix<<1) : candidates & ~(all_prefix<<1);
    endfunction
    function automatic logic [UNITS-1:0] pick_response(
        input logic [UNITS-1:0] candidates, input logic [UNIT_W-1:0] cursor);
        logic [UNITS-1:0] masked, prefix, all_prefix;
        logic [UNIT_W-1:0] normalized;
        normalized=UNIT_W'(int'(cursor)%UNITS);
        for(int u=0;u<UNITS;u++) masked[u]=candidates[u]&&UNIT_W'(u)>=normalized;
        prefix=masked; all_prefix=candidates;
        for(int step=1;step<UNITS;step*=2)begin
            prefix |= prefix<<step; all_prefix |= all_prefix<<step;
        end
        return (|masked) ? masked & ~(prefix<<1) : candidates & ~(all_prefix<<1);
    endfunction

    initial begin
        if (REQUEST_PORTS < 1 || NUM_FMA_UNITS < 1 || NUM_DIVSQRT_UNITS < 0 || TAG_WIDTH < 1)
            $fatal(1, "Invalid partition-local FP64 resource configuration");
    end

    always_comb begin
        o_ready = '0;
        consumed = '0;
        req_valid = '0;
        req_op = '0;
        req_a = '0;
        req_b = '0;
        req_c = '0;
        req_rm = '0;
        req_int64 = '0;
        req_signed = '0;
        req_tag = '0;
        issue_port = issue_rr_q;
        for (int u = 0; u < UNITS; u++) begin
            logic [REQUEST_PORTS-1:0] candidates, pick, selected;
            logic [PORT_W-1:0] selected_port;
            for (int p = 0; p < REQUEST_PORTS; p++) begin
                logic is_div;
                logic eligible;
                is_div = i_op[p] == FP64_DIV || i_op[p] == FP64_SQRT;
                // If DIV/SQRT capacity is zero, return an explicit illegal
                // response through a normal worker rather than hang forever.
                eligible = u < NUM_FMA_UNITS ? (!is_div || NUM_DIVSQRT_UNITS == 0) : is_div;
                candidates[p] = !consumed[p] && i_valid[p] && eligible;
            end
            // The port this worker would take is chosen without the worker's own readiness;
            // readiness only decides whether the choice is taken (selected). The request payload
            // follows the choice, so a worker's ready (which depends on its response being
            // consumed) does not pass through the operand multiplexer into the arithmetic. A
            // worker reads the payload only together with its valid.
            pick=pick_request(candidates,issue_rr_q[u]);
            selected=(i_rst_n && req_ready[u]) ? pick : '0;
            consumed |= selected; o_ready |= selected; selected_port='0;
            req_valid[u] = |selected;
            for (int p=0;p<REQUEST_PORTS;p++)begin
                if(pick[p])begin
                    req_op[u] |= i_op[p];
                    req_a[u] |= i_a[p];
                    req_b[u] |= i_b[p];
                    req_c[u] |= i_c[p];
                    req_rm[u] |= i_rm[p];
                    req_int64[u] |= i_int64[p];
                    req_signed[u] |= i_signed[p];
                    req_tag[u] |= {PORT_W'(p), i_tag[p]};
                    selected_port |= PORT_W'(p);
                end
            end
            if(|selected) issue_port[u]=selected_port;
        end
    end

    always_comb begin
        o_valid = '0;
        o_result = '0;
        o_fflags = '0;
        o_illegal = '0;
        o_tag = '0;
        response_unit = response_rr_q;
        for (int p = 0; p < REQUEST_PORTS; p++) begin
            logic [UNITS-1:0] candidates, selected;
            logic [UNIT_W-1:0] selected_unit;
            for (int u=0;u<UNITS;u++)
                candidates[u] = i_rst_n && rsp_valid[u] &&
                    rsp_tag[u][TAG_WIDTH +: PORT_W] == PORT_W'(p) &&
                    (!response_locked_q[p] || response_lock_q[p] == UNIT_W'(u));
            selected=pick_response(candidates,response_rr_q[p]); selected_unit='0;
            for(int u=0;u<UNITS;u++)begin
                if(selected[u])begin
                    o_valid[p] = 1'b1;
                    o_result[p] |= rsp_result[u];
                    o_fflags[p] |= rsp_flags[u];
                    o_illegal[p] |= rsp_illegal[u];
                    o_tag[p] |= rsp_tag[u][TAG_WIDTH-1:0];
                    selected_unit |= UNIT_W'(u);
                end
            end
            if(|selected) response_unit[p]=selected_unit;
        end
    end

    // Selection/valid never depends on downstream ready. Keep this separate
    // from the payload block for callers whose ready depends on valid.
    always_comb begin
        rsp_ready = '0;
        for (int p = 0; p < REQUEST_PORTS; p++)
            if (o_valid[p]) rsp_ready[response_unit[p]] = i_ready[p];
    end

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            issue_rr_q <= '0;
            response_rr_q <= '0;
            response_locked_q <= '0;
            response_lock_q <= '0;
        end else begin
            for (int u = 0; u < UNITS; u++) begin
                if (req_valid[u] && req_ready[u])
                    issue_rr_q[u] <= issue_port[u] == PORT_W'(REQUEST_PORTS-1) ? '0 : issue_port[u] + 1'b1;
            end
            for (int p = 0; p < REQUEST_PORTS; p++) begin
                if (o_valid[p] && i_ready[p]) begin
                    response_rr_q[p] <= response_unit[p] == UNIT_W'(UNITS-1) ? '0 : response_unit[p] + 1'b1;
                    response_locked_q[p] <= 1'b0;
                end else if (o_valid[p] && !i_ready[p]) begin
                    response_lock_q[p] <= response_unit[p];
                    response_locked_q[p] <= 1'b1;
                end
            end
        end
    end

    for (genvar u = 0; u < UNITS; u++) begin : g_worker
        if (PIPELINED_FMA && u < NUM_FMA_UNITS) begin : g_pipeline
            CommonFp64Lane #(.TAG_WIDTH(WORKER_TAG_W)) worker (
                .i_clk, .i_rst_n, .i_valid(req_valid[u]), .o_ready(req_ready[u]),
                .i_op(Common_fp64_types::fp64_op_t'(req_op[u])),
                .i_a(req_a[u]), .i_b(req_b[u]), .i_c(req_c[u]), .i_rm(req_rm[u]),
                .i_int64(req_int64[u]), .i_signed(req_signed[u]), .i_tag(req_tag[u]),
                .o_valid(rsp_valid[u]), .i_ready(rsp_ready[u]), .o_result(rsp_result[u]),
                .o_fflags(rsp_flags[u]), .o_illegal(rsp_illegal[u]), .o_tag(rsp_tag[u]));
        end else begin : g_serial
        CommonFp64Serial #(
            .TAG_WIDTH(WORKER_TAG_W),
            .ENABLE_FMA(u < NUM_FMA_UNITS),
            .ENABLE_HELPERS(u < NUM_FMA_UNITS),
            .ENABLE_DIVSQRT(u >= NUM_FMA_UNITS)
        ) worker (
            .i_clk, .i_rst_n, .i_valid(req_valid[u]), .o_ready(req_ready[u]),
            .i_op(Common_fp64_types::fp64_op_t'(req_op[u])),
            .i_a(req_a[u]), .i_b(req_b[u]), .i_c(req_c[u]), .i_rm(req_rm[u]),
            .i_int64(req_int64[u]), .i_signed(req_signed[u]), .i_tag(req_tag[u]),
            .o_valid(rsp_valid[u]), .i_ready(rsp_ready[u]), .o_result(rsp_result[u]),
            .o_fflags(rsp_flags[u]), .o_illegal(rsp_illegal[u]), .o_tag(rsp_tag[u])
        );
        end
    end
endmodule
