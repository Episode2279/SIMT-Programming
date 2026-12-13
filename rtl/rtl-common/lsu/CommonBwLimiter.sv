/* verilator lint_off DECLFILENAME */
// Sustained-bandwidth limit of one direction (read data or write data) of an external-memory model,
// the one rule of every data-side external memory (the cache-less shared LSU's external memory in
// Common_globalLsu, Common_dcacheBacking, Common_l2Model): a token bucket in bytes. Every cycle adds
// RATE bytes; a transfer of one beat of BEAT_BYTES bytes needs BEAT_BYTES tokens and is allowed (ok)
// in a cycle in which the tokens held plus that cycle's RATE reach BEAT_BYTES. The bucket holds at
// most one beat: tokens beyond BEAT_BYTES are lost while no beat transfers, so no burst can be
// saved up; after a transfer the remainder is kept, so a rate that does not divide the beat (for
// example 12 B/cycle on a 32-byte beat) is met exactly over a long run. The bucket starts full.
// Over any n cycles at most BEAT_BYTES + n * RATE bytes transfer.
// RATE = 0 (no limit) or RATE >= BEAT_BYTES (at most one beat per cycle, which every model already
// has) builds no state and ok is constant 1: the model is cycle-identical to a model without it.
// The latency and the outstanding-request rules of the model are unchanged; the limit is one more
// condition on a beat's transfer. The user drives take only in a cycle with ok (asserted).
//
// Simulation only, with COMMON_EXT_BYTES_DPI defined (the experiment harnesses): every transfer is
// reported to the harness by the DPI import common_ext_bytes(BEAT_BYTES, kind) (kind 0 data read,
// 1 data write, 2 instruction refill read), so the external bytes of every organization are counted by
// the same rule. Data reads share the main memory's read budget with instruction refills and are
// limited by Common_bwShared; this limiter remains the data side's write budget.
module Common_bwLimiter #(
    parameter int unsigned RATE = 0,            // bytes per cycle; 0: no limit
    parameter int unsigned BEAT_BYTES = 32,     // bytes of one transfer
    /* verilator lint_off UNUSEDPARAM */
    parameter bit          WRITE = 1'b0         // direction: 0 read data, 1 write data (the DPI report)
    /* verilator lint_on UNUSEDPARAM */
) (
    input  logic clk,
    input  logic rst_n,
    output logic ok,                            // a beat may transfer this cycle
    input  logic take                           // a beat transfers this cycle (only with ok)
);
    localparam bit LIMITED = RATE != 0 && RATE < BEAT_BYTES;
    if (LIMITED) begin : g_bucket
        localparam int unsigned TW = $clog2(BEAT_BYTES + RATE + 1);
        logic [TW-1:0] tokens_q, sum;
        assign sum = tokens_q + TW'(RATE);
        assign ok = sum >= TW'(BEAT_BYTES);
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) tokens_q <= TW'(BEAT_BYTES);
            else if (take) tokens_q <= sum - TW'(BEAT_BYTES);
            else tokens_q <= (sum > TW'(BEAT_BYTES)) ? TW'(BEAT_BYTES) : sum;
        end
    end else begin : g_open
        assign ok = 1'b1;
        /* verilator lint_off UNUSEDSIGNAL */
        logic unused_rst;                       // no state without a limit
        assign unused_rst = rst_n;
        /* verilator lint_on UNUSEDSIGNAL */
    end

`ifndef SYNTHESIS
    initial if (BEAT_BYTES < 1)
        $fatal(1, "Common_bwLimiter: BEAT_BYTES must be positive");
    always_ff @(posedge clk)
        if (take && !ok) $fatal(1, "Common_bwLimiter: a beat transferred without its tokens");
`ifdef COMMON_EXT_BYTES_DPI
    import "DPI-C" function void common_ext_bytes(input int unsigned bytes, input byte unsigned kind);
    always_ff @(posedge clk)
        if (take) common_ext_bytes(BEAT_BYTES, WRITE ? 8'd1 : 8'd0);
`endif
`endif
endmodule
/* verilator lint_on DECLFILENAME */
