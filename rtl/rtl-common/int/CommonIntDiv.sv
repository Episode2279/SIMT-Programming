/* verilator lint_off DECLFILENAME */
// Shared sequential integer divider: signed/unsigned quotient or remainder of two operands of
// up to WIDTH bits by radix-2 restoring division, one quotient bit per cycle.
// One operation at a time: a request is accepted when idle (o_ready); the result appears
// i_bits + 1 cycles later on o_valid (i_bits + 3 with STAGED) and is held until i_ready.
// Division by zero and signed overflow give the RISC-V results (x / 0: quotient all ones,
// remainder x; MIN / -1: quotient MIN, remainder 0), which are the same for the M extension and
// for vdiv/vrem at every SEW.
//
// i_bits is the operand width of this request, 1 to WIDTH; only that many iterations run. A
// full-width user ties it to WIDTH and passes both operands as they are. For narrower operands:
//   i_a  the dividend left-aligned, its i_bits bits at the top of the input and zeros below
//        (the divider consumes the dividend from its most significant bit);
//   i_b  the divisor extended to WIDTH bits (sign extension for the signed operations, zero
//        extension for the unsigned ones);
//   o_result  the WIDTH-bit result of the two operands extended to WIDTH bits, the same value a
//        full-width run on the extended operands gives; its low i_bits bits are the result at
//        the operand width, special cases included.
// The tag is opaque (for example the destination register and thread of the requester).
//
// STAGED = 0: the magnitudes are taken in the accepting cycle and the result sign is applied in
// the last iteration cycle (two carry chains of WIDTH bits in that cycle).
// STAGED = 1, for wide operands or a short clock period: no cycle holds more than one carry chain
// of about WIDTH / 2 bits. The operands are registered as they arrive, their magnitudes are
// taken in a cycle of their own, the trial subtraction is split into two carry-select halves,
// and the result sign is applied in a cycle after the last iteration. Same results, two cycles
// more.
module Common_intDiv #(
    parameter int unsigned WIDTH = 32,
    parameter int unsigned TAG_W = 6,
    parameter bit          STAGED = 1'b0
) (
    input  logic             i_clk,
    input  logic             i_rst_n,
    input  logic             i_valid,
    output logic             o_ready,
    input  logic [1:0]       i_op,      // {remainder, unsigned}: 00 DIV, 01 DIVU, 10 REM, 11 REMU
    input  logic [$clog2(WIDTH + 1)-1:0] i_bits,   // operand width, 1 to WIDTH
    input  logic [WIDTH-1:0] i_a,
    input  logic [WIDTH-1:0] i_b,
    input  logic [TAG_W-1:0] i_tag,
    output logic             o_valid,
    input  logic             i_ready,
    output logic [WIDTH-1:0] o_result,
    output logic [TAG_W-1:0] o_tag
);
    localparam int unsigned COUNT_W = $clog2(WIDTH + 1);
    // Halves of a WIDTH-bit and of the (WIDTH + 1)-bit carry chain (STAGED).
    localparam int unsigned HALF = WIDTH / 2;
    localparam int unsigned TRIAL_LOW = (WIDTH + 1) / 2;

    // S_PREP and S_FIX are used with STAGED only.
    typedef enum logic [2:0] {S_IDLE, S_PREP, S_RUN, S_FIX, S_DONE} state_e;
    state_e state_q;
    logic [COUNT_W-1:0] count_q;
    logic [WIDTH-1:0]   quotient_q, divisor_q;
    logic [WIDTH-1:0]   remainder_q;   // always below the divisor
    logic               neg_q_q, neg_r_q, want_rem_q;
    logic               zero_q;               // zero divisor: the quotient is all ones at any width
    logic               sign_a_q, sign_b_q;   // STAGED: operand signs until the magnitudes are taken
    logic [TAG_W-1:0]   tag_q;
    logic [WIDTH-1:0]   result_q;

    // Two's-complement negation; with STAGED the increment is carry-select over two halves.
    function automatic logic [WIDTH-1:0] negate(input logic [WIDTH-1:0] value);
        logic [HALF:0] low;
        logic [WIDTH-HALF-1:0] high;
        begin
            if (STAGED) begin
                low = {1'b0, ~value[HALF-1:0]} + (HALF + 1)'(1);
                high = ~value[WIDTH-1:HALF];
                negate = {low[HALF] ? high + (WIDTH - HALF)'(1) : high, low[HALF-1:0]};
            end else begin
                negate = ~value + WIDTH'(1);
            end
        end
    endfunction

    logic             sign_a, sign_b, is_signed;
    logic [WIDTH-1:0] abs_a, abs_b;
    logic [WIDTH:0]   trial_x, trial_d, trial;
    assign is_signed = !i_op[0];
    assign sign_a = is_signed && i_a[WIDTH-1];
    assign sign_b = is_signed && i_b[WIDTH-1];
    assign abs_a = sign_a ? negate(i_a) : i_a;
    assign abs_b = sign_b ? negate(i_b) : i_b;
    // Shift the next dividend bit (the MSB of the quotient register) into the remainder.
    assign trial_x = {remainder_q, quotient_q[WIDTH-1]};
    assign trial_d = {1'b0, divisor_q};
    generate if (STAGED) begin : g_trial_select
        // The high half is computed for both borrows of the low half, each with a carry chain of
        // its own: x - d - 1 is written as x + ~d so that synthesis does not derive it from
        // x - d with a decrement behind that chain.
        logic [TRIAL_LOW:0]       low;
        logic [WIDTH-TRIAL_LOW:0] high_keep, high_borrow;
        assign low = {1'b0, trial_x[TRIAL_LOW-1:0]} - {1'b0, trial_d[TRIAL_LOW-1:0]};
        assign high_keep = trial_x[WIDTH:TRIAL_LOW] - trial_d[WIDTH:TRIAL_LOW];
        assign high_borrow = trial_x[WIDTH:TRIAL_LOW] + ~trial_d[WIDTH:TRIAL_LOW];
        assign trial = {low[TRIAL_LOW] ? high_borrow : high_keep, low[TRIAL_LOW-1:0]};
    end else begin : g_trial
        assign trial = trial_x - trial_d;
    end endgenerate

    // The state after this iteration step. After i_bits steps the quotient register holds the
    // quotient in its low i_bits bits and zeros above (the zeros below the aligned dividend); a
    // zero divisor leaves i_bits ones there, which zero_q completes to WIDTH ones in the result.
    logic [WIDTH-1:0] q_step, r_step;
    assign q_step = {quotient_q[WIDTH-2:0], !trial[WIDTH]};
    assign r_step = !trial[WIDTH] ? trial[WIDTH-1:0] : {remainder_q[WIDTH-2:0], quotient_q[WIDTH-1]};

    assign o_ready = state_q == S_IDLE;
    assign o_valid = state_q == S_DONE;
    assign o_result = result_q;
    assign o_tag = tag_q;
`ifndef SYNTHESIS
    always_ff @(posedge i_clk) if (i_rst_n && i_valid && o_ready) begin
        assert(i_bits != '0 && int'(i_bits) <= WIDTH) else $fatal(1, "Common_intDiv: i_bits must be 1 to WIDTH");
    end
`endif

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            state_q <= S_IDLE;
            count_q <= '0;
        end else begin
            unique case (state_q)
                S_IDLE: if (i_valid) begin
                    state_q <= STAGED ? S_PREP : S_RUN;
                    count_q <= i_bits;
                end
                S_PREP: state_q <= S_RUN;
                S_RUN: begin
                    count_q <= count_q - COUNT_W'(1);
                    if (count_q == COUNT_W'(1)) state_q <= STAGED ? S_FIX : S_DONE;
                end
                S_FIX: state_q <= S_DONE;
                S_DONE: if (i_ready) state_q <= S_IDLE;
                default: state_q <= S_IDLE;
            endcase
        end
    end

    // Datapath registers are not reset: they are qualified by state_q.
    always_ff @(posedge i_clk) begin
        unique case (state_q)
            S_IDLE: if (i_valid) begin
                // STAGED: the operands as they are; their magnitudes follow in S_PREP.
                quotient_q  <= STAGED ? i_a : abs_a;
                divisor_q   <= STAGED ? i_b : abs_b;
                remainder_q <= '0;
                sign_a_q    <= sign_a;
                sign_b_q    <= sign_b;
                // Quotient sign: operands of different sign; never for a zero divisor
                // (the all-ones quotient of x/0 must not be negated). STAGED: set in S_PREP.
                if (!STAGED) begin
                    neg_q_q <= (sign_a ^ sign_b) && (i_b != '0);
                    zero_q  <= i_b == '0;
                end
                neg_r_q     <= sign_a;
                want_rem_q  <= i_op[1];
                tag_q       <= i_tag;
            end
            S_PREP: if (STAGED) begin
                if (sign_a_q) quotient_q <= negate(quotient_q);
                if (sign_b_q) divisor_q  <= negate(divisor_q);
                neg_q_q <= (sign_a_q ^ sign_b_q) && (divisor_q != '0);
                zero_q  <= divisor_q == '0;
            end
            S_RUN: begin
                remainder_q <= r_step;
                quotient_q  <= q_step;
                // Without STAGED the result is taken from the state after this last step.
                if (!STAGED && count_q == COUNT_W'(1)) begin
                    if (want_rem_q) result_q <= neg_r_q ? negate(r_step) : r_step;
                    else            result_q <= neg_q_q ? negate(q_step) : (q_step | {WIDTH{zero_q}});
                end
            end
            S_FIX: if (STAGED) begin
                if (want_rem_q) result_q <= neg_r_q ? negate(remainder_q) : remainder_q;
                else            result_q <= neg_q_q ? negate(quotient_q) : (quotient_q | {WIDTH{zero_q}});
            end
            default: ;
        endcase
    end
endmodule
/* verilator lint_on DECLFILENAME */
