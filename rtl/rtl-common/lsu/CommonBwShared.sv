/* verilator lint_off DECLFILENAME */
// Read-bandwidth budget of a core's main memory, shared by its two read clients: the data side's
// external-memory model (client D: one beat of D_BYTES per transfer) and the instruction cache's refill
// port (client I: one beat of I_BYTES per transfer; I_BYTES = 0: no instruction client). It is the read
// limiter of every data-side external memory (Common_globalLsu, Common_dcacheBacking, Common_l2Model),
// so instruction refills and data reads draw from one budget of RATE bytes per cycle.
//
// Token rule (Common_bwLimiter's, for two beat sizes): a bucket in bytes gains RATE every cycle and holds
// at most MAX_BEAT = max(D_BYTES, I_BYTES) bytes. The client the tokens are held for (the owner) transfers
// (ok) in a cycle in which the tokens plus RATE reach its beat; a client that requests alone sees at most
// one of its own beats of the tokens (min(tokens, its beat)), so it cannot save up a burst beyond one of
// its beats. The remainder is kept (at most MAX_BEAT), so a rate that does not divide a beat is met
// exactly over a long run. The other client transfers in the same cycle only if the owner transferred
// and the remainder still holds its beat. The bucket starts full. Over any n cycles the two clients
// together transfer at most MAX_BEAT + n * RATE bytes.
//
// Arbitration (fair, starvation-free, no priority): a turn pointer names the client served next. The
// owner is the turn's client if it requests, else the other client if it requests. After the owner
// transfers, the turn passes to the other client. While both request, the tokens accumulate for the
// turn's client and the other cannot take them, so the two alternate beat by beat and a small-beat
// client cannot starve a large-beat one: a requesting client transfers within ceil(MAX_BEAT / RATE) + 1
// cycles of the other's transfer. A client alone (the other never requests) gets exactly the ok
// sequence of a Common_bwLimiter of its beat.
//
// RATE = 0 (no limit) or RATE >= D_BYTES + I_BYTES (both clients may transfer every cycle) builds no
// state and both ok are constant 1, cycle-identical to no limit. Each client's request must not depend
// on its ok; a client transfers exactly in the cycles with req && ok.
//
// Simulation only, with COMMON_EXT_BYTES_DPI defined: every data transfer is reported through the DPI
// import common_ext_bytes(D_BYTES, 0), as by Common_bwLimiter. Instruction refill beats are reported by
// the refill model itself (CommonIcacheBacking), which also counts them when no data model is present.
module Common_bwShared #(
    parameter int unsigned RATE = 0,            // bytes per cycle; 0: no limit
    parameter int unsigned D_BYTES = 32,        // bytes of one data beat
    parameter int unsigned I_BYTES = 0          // bytes of one instruction refill beat; 0: no such client
) (
    input  logic clk,
    input  logic rst_n,
    input  logic d_req,                         // the data side has a beat to transfer
    output logic d_ok,                          // it transfers this cycle if d_req
    input  logic i_req,                         // the instruction side has a beat to transfer
    output logic i_ok                           // it transfers this cycle if i_req
);
    localparam int unsigned MAX_BEAT = (D_BYTES > I_BYTES) ? D_BYTES : I_BYTES;
    localparam bit LIMITED = RATE != 0 && RATE < D_BYTES + I_BYTES;
    if (LIMITED) begin : g_bucket
        localparam int unsigned TW = $clog2(MAX_BEAT + RATE + 1);
        localparam logic [TW-1:0] DB = TW'(D_BYTES), IB = TW'(I_BYTES), MB = TW'(MAX_BEAT);
        logic [TW-1:0] tokens_q, held, sum, rest, left, own_beat, other_beat;
        logic turn_i_q;                         // the turn is the instruction side's
        logic owner_i, own_req, other_req, own_ok, other_ok;
        always_comb begin
            // Without an instruction client (I_BYTES = 0) the data side owns the tokens: Common_bwLimiter.
            owner_i = (I_BYTES == 0) ? 1'b0 : turn_i_q ? (i_req || !d_req) : (i_req && !d_req);
            own_req = owner_i ? i_req : d_req;
            other_req = owner_i ? d_req : i_req;
            own_beat = owner_i ? IB : DB;
            other_beat = owner_i ? DB : IB;
            held = (!other_req && tokens_q > own_beat) ? own_beat : tokens_q;
            sum = held + TW'(RATE);
            own_ok = sum >= own_beat;
            rest = sum - own_beat;
            other_ok = own_ok && own_req && rest >= other_beat;
            left = (other_req && other_ok) ? rest - other_beat : rest;
            i_ok = owner_i ? own_ok : other_ok;
            d_ok = owner_i ? other_ok : own_ok;
        end
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                tokens_q <= MB;
                turn_i_q <= 1'b0;
            end else if (own_req && own_ok) begin
                tokens_q <= (left > MB) ? MB : left;
                turn_i_q <= !owner_i;
            end else begin
                tokens_q <= (tokens_q + TW'(RATE) > MB) ? MB : tokens_q + TW'(RATE);
            end
        end
    end else begin : g_open
        assign d_ok = 1'b1;
        assign i_ok = 1'b1;
        /* verilator lint_off UNUSEDSIGNAL */
        logic unused_open;                      // no state without a limit
        assign unused_open = ^{rst_n, d_req, i_req};
        /* verilator lint_on UNUSEDSIGNAL */
    end

`ifndef SYNTHESIS
    initial if (D_BYTES < 1)
        $fatal(1, "Common_bwShared: D_BYTES must be positive");
    always_ff @(posedge clk)
        if (I_BYTES == 0 && i_req) $fatal(1, "Common_bwShared: an instruction request without an instruction client");
`ifdef COMMON_EXT_BYTES_DPI
    import "DPI-C" function void common_ext_bytes(input int unsigned bytes, input byte unsigned kind);
    always_ff @(posedge clk)
        if (d_req && d_ok) common_ext_bytes(D_BYTES, 8'd0);
`endif
`endif
endmodule
/* verilator lint_on DECLFILENAME */
