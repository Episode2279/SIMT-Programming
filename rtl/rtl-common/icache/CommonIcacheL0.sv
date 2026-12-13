// One-line buffer (L0) of one fetch unit in front of the instruction cache
// (rtl-common/icache/README.md, fetch-port protocol).
//
// The unit requests a window of WORDS consecutive instruction words at a word-aligned byte address
// (f_req_*); the window is returned exactly one cycle after the request is accepted (f_rsp_*).
// The buffer holds one line. A window inside it needs no cache access; otherwise the buffer reads
// the missing line through its cache port (c_req_* accepted -> c_rsp_* next cycle, whole line).
// A window that spans two lines needs one access if the buffer holds either of them; if it holds
// neither, the first line is read into the buffer first ("prefill", the unit is not accepted that
// cycle) and the second on a later cycle. After a window the buffer holds the line of the window's
// last word, where sequential fetch continues. The tag is updated when the access is accepted and
// the data when the line arrives a cycle later; every response reads the data a cycle after
// acceptance, so the two always agree.
//
// CONTEXTS > 1 (a power of two): the unit has one such line per context, and each request names its
// context (f_req_ctx); everything above applies to the line of that context (GPU: one line per warp
// instruction stream). CONTEXTS = 1 is the single line of the fixed design.
module CommonIcacheL0 #(
    parameter int AW = 16,
    parameter int WORDS = 1,
    parameter int LINE_BYTES = 32,
    parameter int CONTEXTS = 1,
    localparam int CTX_W = (CONTEXTS > 1) ? $clog2(CONTEXTS) : 1,
    localparam int LINE_WORDS = LINE_BYTES / 4,
    localparam int OFF_W = $clog2(LINE_WORDS),
    localparam int LW = AW - $clog2(LINE_BYTES),
    localparam int LINE_BITS = LINE_BYTES * 8
) (
    input logic clk,
    input logic rst_n,
    input logic f_req_valid,
    output logic f_req_ready,
    input logic [AW-1:0] f_req_addr,
    input logic [CTX_W-1:0] f_req_ctx,
    output logic f_rsp_valid,
    output logic [WORDS*32-1:0] f_rsp_data,
    output logic c_req_valid,
    input logic c_req_ready,
    output logic [LW-1:0] c_req_line,
    input logic c_rsp_valid,
    input logic [LINE_BITS-1:0] c_rsp_data,
    // Accepted without a cache access; an accepted access that only refills the buffer.
    output logic ev_l0_hit,
    output logic ev_prefill
);
    // Where the response takes its two lines from: the buffer or this cycle's cache response.
    typedef enum logic [1:0] {M_L0, M_CACHE, M_LO_L0, M_HI_L0} mode_t;

    logic [CONTEXTS-1:0] l0_valid_q;
    logic [CONTEXTS-1:0][LW-1:0] l0_line_q;
    logic [LINE_BITS-1:0] l0_data_q [CONTEXTS];
    logic fill_q, rsp_q, acc_q;
    mode_t mode_q;
    logic [OFF_W-1:0] off_q;
    // The request's line (context); registered, that of this cycle's response and buffer fill.
    logic [CTX_W-1:0] ctx, ctx_q;
    assign ctx = (CONTEXTS > 1) ? f_req_ctx : '0;

    logic [AW-3:0] first_word;
    logic [LW-1:0] x_line, y_line;
    logic span, has_x, has_y, hit_only, complete, fill_l0;
    mode_t mode;
    always_comb begin
        first_word = f_req_addr[AW-1:2];
        x_line = first_word[AW-3:OFF_W];
        y_line = LW'((first_word + (AW-2)'(WORDS - 1)) >> OFF_W);
        span = x_line != y_line;
        has_x = l0_valid_q[ctx] && l0_line_q[ctx] == x_line;
        has_y = l0_valid_q[ctx] && l0_line_q[ctx] == y_line;
        hit_only = !span && has_x;
        complete = !span || has_x || has_y;
        if (span && has_x) begin
            c_req_line = y_line;
            fill_l0 = 1'b1;
            mode = M_LO_L0;
        end else if (span && has_y) begin
            c_req_line = x_line;
            fill_l0 = 1'b0;
            mode = M_HI_L0;
        end else begin
            c_req_line = x_line;
            fill_l0 = 1'b1;
            mode = hit_only ? M_L0 : M_CACHE;
        end
        c_req_valid = f_req_valid && !hit_only;
        f_req_ready = f_req_valid && (hit_only || (complete && c_req_ready));
        ev_l0_hit = f_req_valid && hit_only;
        ev_prefill = c_req_valid && c_req_ready && !complete;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            l0_valid_q <= '0;
            l0_line_q <= '0;
            fill_q <= 1'b0;
            acc_q <= 1'b0;
            rsp_q <= 1'b0;
            mode_q <= M_L0;
            off_q <= '0;
            ctx_q <= '0;
        end else begin
            if (c_req_valid && c_req_ready && fill_l0) begin
                l0_valid_q[ctx] <= 1'b1;
                l0_line_q[ctx] <= c_req_line;
            end
            fill_q <= c_req_valid && c_req_ready && fill_l0;
            acc_q <= c_req_valid && c_req_ready;
            rsp_q <= f_req_ready;
            mode_q <= mode;
            off_q <= first_word[OFF_W-1:0];
            ctx_q <= ctx;
        end
    end
    always_ff @(posedge clk) if (fill_q) l0_data_q[ctx_q] <= c_rsp_data;

    always_comb begin
        logic [LINE_BITS-1:0] lo, hi;
        logic [2*LINE_BITS-1:0] both;
        lo = (mode_q == M_CACHE || mode_q == M_HI_L0) ? c_rsp_data : l0_data_q[ctx_q];
        hi = (mode_q == M_LO_L0) ? c_rsp_data : l0_data_q[ctx_q];
        both = {hi, lo};
        for (int k = 0; k < WORDS; k++) f_rsp_data[32*k +: 32] = both[32*(int'(off_q) + k) +: 32];
        f_rsp_valid = rsp_q;
    end

`ifndef SYNTHESIS
    initial if (WORDS < 1 || WORDS > LINE_WORDS || (LINE_WORDS & (LINE_WORDS - 1)) != 0 || LW < 1)
        $fatal(1, "CommonIcacheL0: a window is 1..LINE_BYTES/4 words of a power-of-two line");
    initial if (CONTEXTS < 1 || (CONTEXTS & (CONTEXTS - 1)) != 0)
        $fatal(1, "CommonIcacheL0: CONTEXTS must be a power of two >= 1");
    always_ff @(posedge clk or negedge rst_n) if (rst_n) begin
        if (f_req_valid && f_req_addr[1:0] != 2'b00)
            $error("CommonIcacheL0: fetch address %h is not word aligned", f_req_addr);
        if (c_rsp_valid != acc_q)
            $error("CommonIcacheL0: cache response without an accepted access, or missing");
    end
`endif
endmodule
