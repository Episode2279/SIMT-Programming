// Core-shared FP64 DIV/SQRT pool (fp_resources pool_scope core_shared, 11-08): UNITS iterative
// DIV/SQRT workers serve the D engines of every partition of Gpu_partitionedCore. FMA and the other
// D operations stay in each partition's CommonFp64Cluster, which is then built with no DIV/SQRT
// worker. The workers are the same CommonFp64Serial DIV/SQRT-only workers that CommonFp64Cluster
// builds for its partition-local DIV/SQRT units.
//
// Requests: PORTS = partitions x lanes, port partition*LANES+lane, at most one outstanding request
// per port (the engine sends each lane once per D instruction and waits for its response). Each
// free worker takes the next valid port after its round-robin cursor; a port is taken by at most one
// worker per cycle. Responses return to their port (tagged); a worker holds its response until that
// port is ready. A worker is busy until its response is consumed, so with one worker the requests of
// all partitions are served one at a time.
module Gpu_fp64DivSqrtPool #(
    parameter int PORTS = 8,
    parameter int UNITS = 1,
    localparam int PORT_W = (PORTS > 1) ? $clog2(PORTS) : 1
) (
    input logic i_clk, i_rst_n,
    input logic [PORTS-1:0] i_valid,
    output logic [PORTS-1:0] o_ready,
    input logic [PORTS-1:0][4:0] i_op,
    input logic [PORTS-1:0][63:0] i_a, i_b,
    input logic [PORTS-1:0][2:0] i_rm,
    output logic [PORTS-1:0] o_valid,
    input logic [PORTS-1:0] i_ready,
    output logic [PORTS-1:0][63:0] o_result,
    output logic [PORTS-1:0][4:0] o_fflags,
    output logic [PORTS-1:0] o_illegal
);
    logic [UNITS-1:0] req_valid, req_ready, rsp_valid, rsp_ready, rsp_illegal;
    logic [UNITS-1:0][4:0] req_op, rsp_flags;
    logic [UNITS-1:0][63:0] req_a, req_b, rsp_result;
    logic [UNITS-1:0][2:0] req_rm;
    logic [UNITS-1:0][PORT_W-1:0] req_tag, rsp_tag, issue_rr_q, issue_port;

    always_comb begin
        logic [PORTS-1:0] consumed;
        consumed = '0;
        o_ready = '0;
        req_valid = '0;
        req_op = '0;
        req_a = '0;
        req_b = '0;
        req_rm = '0;
        req_tag = '0;
        issue_port = issue_rr_q;
        for (int u = 0; u < UNITS; u++) begin
            logic found;
            found = 1'b0;
            for (int off = 0; off < PORTS; off++) begin
                int port;
                port = (int'(issue_rr_q[u]) + off) % PORTS;
                if (!found && i_rst_n && req_ready[u] && i_valid[port] && !consumed[port]) begin
                    found = 1'b1;
                    consumed[port] = 1'b1;
                    o_ready[port] = 1'b1;
                    req_valid[u] = 1'b1;
                    req_op[u] = i_op[port];
                    req_a[u] = i_a[port];
                    req_b[u] = i_b[port];
                    req_rm[u] = i_rm[port];
                    req_tag[u] = PORT_W'(port);
                    issue_port[u] = PORT_W'(port);
                end
            end
        end
    end

    always_comb begin
        o_valid = '0;
        o_result = '0;
        o_fflags = '0;
        o_illegal = '0;
        rsp_ready = '0;
        for (int u = 0; u < UNITS; u++)
            if (rsp_valid[u]) begin
                o_valid[rsp_tag[u]] = 1'b1;
                o_result[rsp_tag[u]] = rsp_result[u];
                o_fflags[rsp_tag[u]] = rsp_flags[u];
                o_illegal[rsp_tag[u]] = rsp_illegal[u];
                rsp_ready[u] = i_ready[rsp_tag[u]];
            end
    end

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) issue_rr_q <= '0;
        else for (int u = 0; u < UNITS; u++)
            if (req_valid[u] && req_ready[u])
                issue_rr_q[u] <= PORT_W'((int'(issue_port[u]) + 1) % PORTS);
    end

    for (genvar u = 0; u < UNITS; u++) begin : g_worker
        CommonFp64Serial #(.TAG_WIDTH(PORT_W), .ENABLE_FMA(1'b0), .ENABLE_HELPERS(1'b0),
                           .ENABLE_DIVSQRT(1'b1)) worker (
            .i_clk, .i_rst_n, .i_valid(req_valid[u]), .o_ready(req_ready[u]),
            .i_op(Common_fp64_types::fp64_op_t'(req_op[u])),
            .i_a(req_a[u]), .i_b(req_b[u]), .i_c(64'b0), .i_rm(req_rm[u]),
            .i_int64(1'b0), .i_signed(1'b0), .i_tag(req_tag[u]),
            .o_valid(rsp_valid[u]), .i_ready(rsp_ready[u]), .o_result(rsp_result[u]),
            .o_fflags(rsp_flags[u]), .o_illegal(rsp_illegal[u]), .o_tag(rsp_tag[u]));
    end

    initial if (PORTS < 1 || UNITS < 1)
        $fatal(1, "Gpu_fp64DivSqrtPool needs at least one port and one DIV/SQRT unit");
`ifndef SYNTHESIS
    // One outstanding request per port: two workers never answer the same port.
    always_ff @(posedge i_clk) if (i_rst_n)
        for (int a = 0; a < UNITS; a++)
            for (int b = a + 1; b < UNITS; b++)
                assert (!(rsp_valid[a] && rsp_valid[b] && rsp_tag[a] == rsp_tag[b]))
                    else $fatal(1, "FP64 DIV/SQRT pool: two responses for one port");
`endif
endmodule
