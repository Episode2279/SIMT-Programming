// Architecture-neutral binary64 SERIAL_REFERENCE backend.
// One outstanding operation, in registered steps:
//   accept   the request (operation, operands, rounding mode, tag) is registered, so the
//            requester's operand selection and the request arbitration in front of the worker
//            end at registers and do not continue into the arithmetic;
//   PREP     the operands are recoded (fNToRecFN) and an integer source is normalized
//            (iNToRawFN); the recoded and raw values are registered;
//   EXEC     compare, conversion rounding, min/max, classification and result packing from the
//            PREP registers; the result is registered (RESPONSE). A DIV/SQRT starts the iterative
//            unit here with the recoded operands and registers its result when the unit finishes.
// A helper answers three cycles after acceptance. The HardFloat integer conversion is used in
// its own two parts (iNToRawFN, roundAnyRawFNToRecFN), with the PREP register between them; the
// numerical results are those of the one-part module.
// This is NOT an II=1 pipeline and makes no throughput claim.
// Source numerical semantics are the existing RvvFp64Serial reference backend.
// Compile-time enables allow dedicated DIV/SQRT workers without hidden FMAs.
module CommonFp64Serial #(
    parameter integer TAG_WIDTH = 8,
    parameter bit ENABLE_FMA = 1'b1,
    parameter bit ENABLE_DIVSQRT = 1'b1,
    parameter bit ENABLE_HELPERS = 1'b1
) (
    input  logic i_clk, i_rst_n,
    input  logic i_valid,
    output logic o_ready,
    input  Common_fp64_types::fp64_op_t i_op,
    input  logic [63:0] i_a, i_b, i_c,
    input  logic [TAG_WIDTH-1:0] i_tag,
    // Resolved architectural rounding mode, not the dynamic encoding 111.
    input  logic [2:0] i_rm,
    input  logic i_int64, i_signed,
    output logic o_valid,
    input  logic i_ready,
    output logic [63:0] o_result,
    output logic [4:0] o_fflags,
    output logic o_illegal,
    output logic [TAG_WIDTH-1:0] o_tag
);
    import Common_fp64_types::*;
    localparam logic [63:0] ONE = 64'h3ff0_0000_0000_0000;
    localparam logic [63:0] QNAN = 64'h7ff8_0000_0000_0000;
    // HardFloat control bit zero selects tininess after rounding when set.
    localparam logic CONTROL = 1'b1;
    typedef enum logic [2:0] {IDLE, PREP, EXEC, DIV_WAIT, RESPONSE} state_t;
    state_t state_q;
    // The accepted request (datapath registers, no reset).
    fp64_op_t op_q;
    logic [63:0] a_q, b_q, c_q;
    logic [2:0] rm_q;
    logic int64_q, signed_q;
    // PREP registers: recoded operands, the recoded binary32 source and the normalized integer
    // source (iNToRawFN of a 64-bit integer: 9-bit signed exponent, 65-bit significand).
    logic [64:0] ar_q, br_q;
    logic [32:0] f32_rec_q;
    logic int_zero, int_sign, int_zero_q, int_sign_q;
    logic signed [8:0] int_sexp, int_sexp_q;
    logic [64:0] int_sig, int_sig_q;
    logic [63:0] fma_a, fma_b, fma_c;
    logic [1:0] fma_op;
    logic [64:0] ar, br, far, fbr, fcr, fma_rec, div_rec;
    logic [63:0] fma_result, div_result;
    logic [4:0] fma_flags, div_flags;
    logic div_ready, div_valid, div_start;
    logic is_div, uses_rm, illegal;
    logic cmp_lt, cmp_eq, cmp_gt, cmp_unordered;
    logic [4:0] cmp_flags;
    logic a_nan, b_nan, a_snan, b_snan, a_zero, b_zero;
    logic [63:0] comb_result;
    logic [4:0] comb_flags;
    logic [9:0] class_result;
    logic [63:0] int_input, to_int64;
    logic [31:0] to_int32;
    logic [2:0] int64_flags, int32_flags, selected_int_flags;
    logic [64:0] from_int_rec, from_f32_rec;
    logic [63:0] from_int_result, from_f32_result;
    logic [4:0] from_int_flags, from_f32_flags, to_f32_flags;
    logic [32:0] f32_rec, to_f32_rec;
    logic [31:0] to_f32_result;
    logic [32:0] from_int_f32_rec;
    logic [31:0] from_int_f32_result;
    logic [4:0] from_int_f32_flags;

    assign a_nan = (&a_q[62:52]) && (|a_q[51:0]);
    assign b_nan = (&b_q[62:52]) && (|b_q[51:0]);
    assign a_snan = a_nan && !a_q[51];
    assign b_snan = b_nan && !b_q[51];
    assign a_zero = !(|a_q[62:0]);
    assign b_zero = !(|b_q[62:0]);
    assign is_div = op_q == FP64_DIV || op_q == FP64_SQRT;
    assign o_ready = i_rst_n && state_q == IDLE && div_ready;
    assign o_valid = state_q == RESPONSE;
    // The divider is idle while the worker is (o_ready), so it takes the recoded operands.
    assign div_start = state_q == EXEC && is_div && !illegal;

    always_comb begin
        fma_a = a_q;
        fma_b = b_q;
        fma_c = c_q;
        fma_op = 2'b00;
        case (op_q)
            FP64_ADD: begin fma_b = ONE; fma_c = b_q; end
            FP64_SUB: begin fma_b = ONE; fma_c = b_q; fma_op = 2'b01; end
            // A same-sign zero addend preserves a negative product zero.
            FP64_MUL: fma_c = {a_q[63] ^ b_q[63], 63'b0};
            FP64_MSUB: fma_op = 2'b01;
            FP64_NMSUB: fma_op = 2'b10;
            FP64_NMADD: fma_op = 2'b11;
            default: begin end
        endcase
    end

    fNToRecFN #(11, 53) rec_a (.in(a_q), .out(ar));
    fNToRecFN #(11, 53) rec_b (.in(b_q), .out(br));
    generate if (ENABLE_FMA) begin : g_fma
    fNToRecFN #(11, 53) rec_fa (.in(fma_a), .out(far));
    fNToRecFN #(11, 53) rec_fb (.in(fma_b), .out(fbr));
    fNToRecFN #(11, 53) rec_fc (.in(fma_c), .out(fcr));
    mulAddRecFN #(11, 53) fma (
        .control(CONTROL), .op(fma_op), .a(far), .b(fbr), .c(fcr),
        .roundingMode(rm_q), .out(fma_rec), .exceptionFlags(fma_flags));
    recFNToFN #(11, 53) unpack_fma (.in(fma_rec), .out(fma_result));
    end else begin : g_no_fma
        assign fma_result = '0;
        assign fma_flags = '0;
    end endgenerate
    generate if (ENABLE_DIVSQRT) begin : g_divsqrt
    divSqrtRecFN_small #(11, 53, 0) divsqrt (
        .nReset(i_rst_n), .clock(i_clk), .control(CONTROL),
        .inReady(div_ready), .inValid(div_start), .sqrtOp(op_q == FP64_SQRT),
        .a(ar_q), .b(br_q), .roundingMode(rm_q), .outValid(div_valid),
        .sqrtOpOut(), .out(div_rec), .exceptionFlags(div_flags));
    recFNToFN #(11, 53) unpack_div (.in(div_rec), .out(div_result));
    end else begin : g_no_divsqrt
        assign div_ready = 1'b1;
        assign div_valid = 1'b0;
        assign div_result = '0;
        assign div_flags = '0;
    end endgenerate
    generate if (ENABLE_HELPERS) begin : g_helpers
    compareRecFN #(11, 53) compare (
        .a(ar_q), .b(br_q), .signaling(op_q == FP64_LT || op_q == FP64_LE ||
                                 op_q == FP64_GT || op_q == FP64_GE),
        .lt(cmp_lt), .eq(cmp_eq), .gt(cmp_gt), .unordered(cmp_unordered),
        .exceptionFlags(cmp_flags));

    assign int_input = int64_q ? a_q :
        {{32{signed_q && a_q[31]}}, a_q[31:0]};
    // iNToRecFN in its two parts: normalization in PREP, rounding in EXEC (the rounding options
    // of iNToRecFN: significand MSB always zero, never underflows).
    iNToRawFN #(64) int_to_raw (
        .signedIn(signed_q), .in(int_input), .isZero(int_zero), .sign(int_sign),
        .sExp(int_sexp), .sig(int_sig));
    roundAnyRawFNToRecFN #(7, 64, 11, 53, 5) from_int (
        .control(CONTROL), .invalidExc(1'b0), .infiniteExc(1'b0), .in_isNaN(1'b0), .in_isInf(1'b0),
        .in_isZero(int_zero_q), .in_sign(int_sign_q), .in_sExp(int_sexp_q), .in_sig(int_sig_q),
        .roundingMode(rm_q), .out(from_int_rec), .exceptionFlags(from_int_flags));
    recFNToFN #(11, 53) unpack_int (.in(from_int_rec), .out(from_int_result));
    // Narrowing integer64 to binary32 must round directly, not through a
    // rounded binary64 intermediate (which can double-round).
    roundAnyRawFNToRecFN #(7, 64, 8, 24, 5) from_int_f32 (
        .control(CONTROL), .invalidExc(1'b0), .infiniteExc(1'b0), .in_isNaN(1'b0), .in_isInf(1'b0),
        .in_isZero(int_zero_q), .in_sign(int_sign_q), .in_sExp(int_sexp_q), .in_sig(int_sig_q),
        .roundingMode(rm_q), .out(from_int_f32_rec),
        .exceptionFlags(from_int_f32_flags));
    recFNToFN #(8, 24) unpack_int_f32 (
        .in(from_int_f32_rec), .out(from_int_f32_result));
    recFNToIN #(11, 53, 64) convert_int64 (
        .control(CONTROL), .in(ar_q), .roundingMode(rm_q), .signedOut(signed_q),
        .out(to_int64), .intExceptionFlags(int64_flags));
    recFNToIN #(11, 53, 32) convert_int32 (
        .control(CONTROL), .in(ar_q), .roundingMode(rm_q), .signedOut(signed_q),
        .out(to_int32), .intExceptionFlags(int32_flags));
    assign selected_int_flags = int64_q ? int64_flags : int32_flags;
    fNToRecFN #(8, 24) rec_f32 (.in(a_q[31:0]), .out(f32_rec));
    recFNToRecFN #(8, 24, 11, 53) from_f32 (
        .control(CONTROL), .in(f32_rec_q), .roundingMode(rm_q),
        .out(from_f32_rec), .exceptionFlags(from_f32_flags));
    recFNToFN #(11, 53) unpack_from_f32 (.in(from_f32_rec), .out(from_f32_result));
    recFNToRecFN #(11, 53, 8, 24) to_f32 (
        .control(CONTROL), .in(ar_q),
        .roundingMode(op_q == FP64_TO_F32_ROD ? 3'b110 : rm_q),
        .out(to_f32_rec), .exceptionFlags(to_f32_flags));
    recFNToFN #(8, 24) unpack_to_f32 (.in(to_f32_rec), .out(to_f32_result));

    end else begin : g_no_helpers
        assign int_input = '0;
        assign f32_rec = '0;
        assign int_zero = 1'b0;
        assign int_sign = 1'b0;
        assign int_sexp = '0;
        assign int_sig = '0;
        assign cmp_lt = 1'b0;
        assign cmp_eq = 1'b0;
        assign cmp_gt = 1'b0;
        assign cmp_unordered = 1'b0;
        assign cmp_flags = '0;
        assign from_int_result = '0;
        assign from_int_flags = '0;
        assign from_int_f32_result = '0;
        assign from_int_f32_flags = '0;
        assign to_int64 = '0;
        assign to_int32 = '0;
        assign selected_int_flags = '0;
        assign from_f32_result = '0;
        assign from_f32_flags = '0;
        assign to_f32_result = '0;
        assign to_f32_flags = '0;
    end endgenerate

    always_comb begin
        class_result = '0;
        if (a_nan) class_result[a_q[51] ? 9 : 8] = 1'b1;
        else if (&a_q[62:52]) class_result[a_q[63] ? 0 : 7] = 1'b1;
        else if (a_zero) class_result[a_q[63] ? 3 : 4] = 1'b1;
        else if (!(|a_q[62:52])) class_result[a_q[63] ? 2 : 5] = 1'b1;
        else class_result[a_q[63] ? 1 : 6] = 1'b1;

        comb_result = '0;
        comb_flags = '0;
        uses_rm = 1'b0;
        illegal = 1'b0;
        case (op_q)
            FP64_ADD, FP64_SUB, FP64_MUL, FP64_MADD, FP64_MSUB,
            FP64_NMSUB, FP64_NMADD: begin
                uses_rm = 1'b1; comb_result = fma_result; comb_flags = fma_flags;
            end
            FP64_DIV, FP64_SQRT: uses_rm = 1'b1;
            FP64_SGNJ: comb_result = {b_q[63], a_q[62:0]};
            FP64_SGNJN: comb_result = {!b_q[63], a_q[62:0]};
            FP64_SGNJX: comb_result = {a_q[63] ^ b_q[63], a_q[62:0]};
            FP64_MIN, FP64_MAX: begin
                comb_flags[4] = a_snan || b_snan;
                if (a_nan && b_nan) comb_result = QNAN;
                else if (a_nan) comb_result = b_q;
                else if (b_nan) comb_result = a_q;
                else if (a_zero && b_zero)
                    comb_result = {(op_q == FP64_MIN) ? (a_q[63] | b_q[63]) :
                                   (a_q[63] & b_q[63]), 63'b0};
                else comb_result = ((op_q == FP64_MIN) ? cmp_lt : cmp_gt) ? a_q : b_q;
            end
            FP64_EQ, FP64_NE, FP64_LT, FP64_LE, FP64_GT, FP64_GE: begin
                comb_flags = cmp_flags;
                case (op_q)
                    FP64_EQ: comb_result[0] = cmp_eq;
                    FP64_NE: comb_result[0] = !cmp_eq;
                    FP64_LT: comb_result[0] = cmp_lt;
                    FP64_LE: comb_result[0] = cmp_lt || cmp_eq;
                    FP64_GT: comb_result[0] = cmp_gt;
                    default: comb_result[0] = cmp_gt || cmp_eq;
                endcase
            end
            FP64_CLASS: comb_result = {54'b0, class_result};
            FP64_FROM_INT: begin
                uses_rm = 1'b1;
                comb_result = from_int_result; comb_flags = from_int_flags;
            end
            FP64_FROM_INT_F32: begin
                uses_rm = 1'b1;
                comb_result = {32'b0, from_int_f32_result};
                comb_flags = from_int_f32_flags;
            end
            FP64_TO_INT: begin
                uses_rm = 1'b1;
                comb_result = int64_q ? to_int64 : {{32{to_int32[31]}}, to_int32};
                // HardFloat separates invalid and integer overflow. RISC-V
                // reports either as NV, and never NX on a clipped conversion.
                comb_flags = {|selected_int_flags[2:1], 3'b0,
                              selected_int_flags[0] && !(|selected_int_flags[2:1])};
            end
            FP64_FROM_F32: begin
                uses_rm = 1'b1;
                comb_result = from_f32_result; comb_flags = from_f32_flags;
            end
            FP64_TO_F32, FP64_TO_F32_ROD: begin
                uses_rm = op_q == FP64_TO_F32;
                comb_result = {32'b0, to_f32_result}; comb_flags = to_f32_flags;
            end
            default: illegal = 1'b1;
        endcase
        illegal = illegal || (uses_rm && rm_q > 3'd4)
            || (is_div && !ENABLE_DIVSQRT)
            || (op_q <= FP64_NMADD && !ENABLE_FMA)
            || (op_q > FP64_SQRT && !ENABLE_HELPERS);
        if (illegal) begin comb_result = '0; comb_flags = '0; end
    end

    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            state_q <= IDLE;
            o_result <= '0;
            o_fflags <= '0;
            o_illegal <= 1'b0;
            o_tag <= '0;
        end else begin
            case (state_q)
                IDLE: if (i_valid && o_ready) begin
                    o_tag <= i_tag;
                    state_q <= PREP;
                end
                PREP: state_q <= EXEC;
                EXEC: begin
                    if (is_div && !illegal) state_q <= DIV_WAIT;
                    else begin
                        state_q <= RESPONSE;
                        o_result <= comb_result;
                        o_fflags <= comb_flags;
                        o_illegal <= illegal;
                    end
                end
                DIV_WAIT: if (div_valid) begin
                    state_q <= RESPONSE;
                    o_result <= div_result;
                    o_fflags <= div_flags;
                    o_illegal <= 1'b0;
                end
                RESPONSE: if (i_ready) state_q <= IDLE;
                default: state_q <= IDLE;
            endcase
        end
    end
    always_ff @(posedge i_clk) begin
        if (state_q == IDLE && i_valid && o_ready) begin
            op_q <= i_op;
            a_q <= i_a;
            b_q <= i_b;
            c_q <= i_c;
            rm_q <= i_rm;
            int64_q <= i_int64;
            signed_q <= i_signed;
        end
        if (state_q == PREP) begin
            ar_q <= ar;
            br_q <= br;
            f32_rec_q <= f32_rec;
            int_zero_q <= int_zero;
            int_sign_q <= int_sign;
            int_sexp_q <= int_sexp;
            int_sig_q <= int_sig;
        end
    end
endmodule
