/* verilator lint_off DECLFILENAME */
/* verilator lint_off IMPORTSTAR */
/* verilator lint_off WIDTH */
import Common_fp_types::*;

// Pipelined FP fused multiply-add datapath.
// The external interface is intentionally small: valid in, valid out, and a 32-bit result.
// Thread/rd bookkeeping lives in the surrounding exec pipeline so this block can stay focused
// on arithmetic staging.
// Two implementations with the same interface, latency and early-tap timing:
//   STRICT_IEEE=1 (the default, Common_fp_config::COMMON_FP_IEEE_FMA): the pipelined IEEE
//     binary32 datapath Common_fpFmaIeeePipe below;
//   STRICT_IEEE=0: the portable datapath, which differs from IEEE in edge cases (addend-
//     dominant results unrounded without NX/UF, total underflow without flags, no overflow
//     under directed rounding near the largest finite value, NV on fma(NaN, inf, -inf)).
// TININESS_AFTER_ROUNDING applies to both; the default follows the IEEE selection (RISC-V
// detects tininess after rounding). LEGACY_CARILLON (historical Carillon zero/overflow
// packing, COMMON_FP_SEMANTICS 0 only) exists only in the portable datapath.
module Common_fpFma #(
    parameter int unsigned PIPE_STAGES = 4,
    parameter bit LEGACY_CARILLON = 1'b0,
    parameter bit ENABLE_FFLAGS = 1'b1,
    parameter bit TININESS_AFTER_ROUNDING = Common_fp_config::COMMON_FP_IEEE_FMA,
    parameter bit STRICT_IEEE = Common_fp_config::COMMON_FP_IEEE_FMA && !LEGACY_CARILLON,
    parameter int unsigned BACKEND = Common_fp_config::COMMON_FP_BACKEND
) (
    input  logic i_clk,
    input  logic i_rst,
    input  logic i_valid,
    input  logic [31:0] i_a,
    input  logic [31:0] i_b,
    input  logic [31:0] i_c,
    input  logic [FP_OP_W-1:0] i_fp_op,
    input  logic [2:0] i_rm,
    output logic o_early_valid,
    output logic [31:0] o_early_result,
    output logic o_valid,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);

    // Fail closed: no silent substitution for an unavailable commercial backend.
    if (BACKEND != 0) begin : g_unsupported_backend
        COMMON_FP_BACKEND_NOT_IMPLEMENTED backend_selection_must_fail();
    end
    // Fail closed: the legacy Carillon packing has no IEEE counterpart.
    if (STRICT_IEEE && LEGACY_CARILLON) begin : g_legacy_conflict
        COMMON_FP_LEGACY_CARILLON_REQUIRES_PORTABLE_FMA legacy_selection_must_fail();
    end
    generate if(STRICT_IEEE) begin:g_ieee
        Common_fpFmaIeeePipe #(.PIPE_STAGES(PIPE_STAGES),.ENABLE_FFLAGS(ENABLE_FFLAGS),
            .TININESS_AFTER_ROUNDING(TININESS_AFTER_ROUNDING)) u_ieee (
            .i_clk(i_clk),.i_rst(i_rst),.i_valid(i_valid),.i_a(i_a),.i_b(i_b),.i_c(i_c),
            .i_fp_op(i_fp_op),.i_rm(i_rm),.o_early_valid(o_early_valid),
            .o_early_result(o_early_result),.o_valid(o_valid),.o_result(o_result),.o_fflags(o_fflags));
    end else begin:g_portable
    logic legacy_zero_sign_s1_q, legacy_zero_sign_s2_q;
    logic legacy_zero_sign_s3_q, legacy_zero_sign_s4_q;
    // An exact zero keeps the common sign of two like-signed zero terms; only a
    // cancellation (opposite signs) takes the rounding-mode sign (IEEE 754 6.3).
    logic zero_subtract_s2_q, zero_subtract_s3_q, zero_subtract_s4_q;
    initial begin
        if (Common_fp_config::COMMON_FP_SEMANTICS > 2)
            $fatal(1, "Unknown common FMA semantics");
        if ((PIPE_STAGES != 4) && (PIPE_STAGES != 5)) begin
            $error("Common_fpFma supports PIPE_STAGES=4 or PIPE_STAGES=5 only");
        end
    end

    // Constants used to express add/sub/mul as FMA operations.
    localparam logic [31:0] FP_ONE  = 32'h3f80_0000;
    localparam logic [31:0] FP_ZERO = 32'h0000_0000;

    // Small priority encoder used by normalization after the wide fused result is formed.
    // Balanced 128-leaf priority tree (76 data leaves, then zero padding).
    // Leaves are in MSB-first order; no sequential priority-search dependency.
    // Keep the all-zero result at 76, as required by the normalization logic.
    function automatic logic [6:0] leading_zeros_count(input logic [75:0] value);
        logic [255:1] present;
        logic [6:0] first [1:255];
        begin
            for (int leaf = 0; leaf < 128; leaf++) begin
                if (leaf < 76)
                    present[128 + leaf] = value[75 - leaf];
                else
                    present[128 + leaf] = 1'b0;
                first[128 + leaf] = 7'(leaf);
            end
            for (int node = 127; node > 0; node--) begin
                present[node] = present[2 * node] | present[2 * node + 1];
                first[node] = present[2 * node] ? first[2 * node] : first[2 * node + 1];
            end
            leading_zeros_count = present[1] ? first[1] : 7'd76;
        end
    endfunction


    // Exact leading-zero count of abs(raw[75:0]) without waiting for the wide
    // two's-complement carry chain. For each balanced segment retain first-one,
    // first-zero, and first-one of its modular negation. If low != 0, -{hi,lo}
    // has upper ~hi; otherwise its upper segment is -hi. These two identities
    // let magnitude priority and magnitude data run in parallel.
    function automatic logic [6:0] leading_zeros_signed_magnitude(
        input logic [76:0] raw
    );
        logic [255:1] present, complement_present;
        logic [6:0] first_one [1:255], first_zero [1:255], first_negative [1:255];
        begin
            for (int leaf = 0; leaf < 128; leaf++) begin
                if (leaf < 76) begin
                    present[128+leaf] = raw[75-leaf];
                    complement_present[128+leaf] = !raw[75-leaf];
                end else begin
                    // Padding is an empty segment, not a complemented zero bit.
                    present[128+leaf] = 1'b0;
                    complement_present[128+leaf] = 1'b0;
                end
                first_one[128+leaf] = 7'(leaf);
                first_zero[128+leaf] = 7'(leaf);
                first_negative[128+leaf] = 7'(leaf);
            end
            for (int node = 127; node > 0; node--) begin
                present[node] = present[2*node] | present[2*node+1];
                complement_present[node] = complement_present[2*node] |
                    complement_present[2*node+1];
                first_one[node] = present[2*node] ? first_one[2*node] : first_one[2*node+1];
                first_zero[node] = complement_present[2*node] ?
                    first_zero[2*node] : first_zero[2*node+1];
                first_negative[node] = present[2*node+1] ?
                    (complement_present[2*node] ? first_zero[2*node] : first_negative[2*node+1]) :
                    first_negative[2*node];
            end
            leading_zeros_signed_magnitude = present[1] ?
                (raw[76] ? first_negative[1] : first_one[1]) : 7'd76;
        end
    endfunction

    // Stage 0: decode the requested FP op into the canonical FMA form
    //   (mul_lhs * mul_rhs) +/- addend
    logic [31:0] mul_lhs_c;
    logic [31:0] mul_rhs_c;
    logic [31:0] addend_c;
    logic        valid_in_c;

    logic        mul_lhs_sign_c;
    logic        mul_rhs_sign_c;
    logic        addend_sign_c;
    logic [7:0]  mul_lhs_expo_c;
    logic [7:0]  mul_rhs_expo_c;
    logic [7:0]  addend_expo_c;
    logic [22:0] mul_lhs_mant_c;
    logic [22:0] mul_rhs_mant_c;
    logic [22:0] addend_mant_c;

    logic        mul_lhs_is_zero_c;
    logic        mul_rhs_is_zero_c;
    logic        addend_is_zero_c;
    logic        mul_lhs_is_inf_c;
    logic        mul_rhs_is_inf_c;
    logic        addend_is_inf_c;
    logic        mul_lhs_is_nan_c;
    logic        mul_rhs_is_nan_c;
    logic        addend_is_nan_c;

    logic        is_subtract_c;
    logic        result_is_nan_c;
    logic        result_is_inf_c;
    logic        invalid_c;
    logic        prop_inf_sign_c;
    logic        mul_sign_c;
    logic [31:0] nan_value_c;
    logic [9:0]  mulres_expo_c;
    logic        res_is_addend_c;
    logic [31:0] addend_passthrough_c;
    logic [25:0] mlhs_c;
    logic [24:0] mrhs_c;
    logic [76:0] maddend_c;

    // Stage 1 registers: special-case metadata plus the wide multiplicand/addend payload.
    logic        valid_s1_q;
    logic [2:0]  rm_s1_q;
    logic        invalid_s1_q;
    logic        is_subtract_s1_q;
    logic        result_is_nan_s1_q;
    logic        result_is_inf_s1_q;
    logic        res_is_addend_s1_q;
    logic        mul_sign_s1_q;
    logic        prop_inf_sign_s1_q;
    logic [31:0] nan_value_s1_q;
    logic [31:0] addend_s1_q;
    logic [9:0]  mulres_expo_s1_q;
    logic [25:0] mlhs_s1_q;
    logic [24:0] mrhs_s1_q;
    logic [76:0] maddend_s1_q;

    // Stage 2: register the wide signed fused result; magnitude formation is
    // retimed into the existing stage-3 normalization cone (no added cycle).
    logic [50:0] mul_product_c;
    logic [76:0] fma_result_c;
    logic        res_is_zero_c;
    logic        res_is_negative_c;
    logic [75:0] abs_fma_result_c;
    logic        result_sign_c;

    logic        valid_s2_q;
    logic [2:0]  rm_s2_q;
    logic        invalid_s2_q;
    logic        result_is_nan_s2_q;
    logic        result_is_inf_s2_q;
    logic        res_is_addend_s2_q;
    logic        res_is_zero_s2_q;
    logic        result_sign_s2_q;
    logic        prop_inf_sign_s2_q;
    logic [31:0] nan_value_s2_q;
    logic [31:0] addend_s2_q;
    logic [9:0]  norm_expo_s2_q;
    logic [76:0] fma_result_s2_q;

    // Stage 3: derive normalization shift/exponent from the absolute fused result.
    logic [7:0]  leading_zeros_c;
    logic [9:0]  virtual_expo_c;
    logic        subnormal_c;
    logic [7:0]  fmares_shift_c;

    logic        valid_s3_q;
    logic [2:0]  rm_s3_q;
    logic        invalid_s3_q;
    logic        result_is_nan_s3_q;
    logic        result_is_inf_s3_q;
    logic        res_is_addend_s3_q;
    logic        res_is_zero_s3_q;
    logic        result_sign_s3_q;
    logic        prop_inf_sign_s3_q;
    logic        subnormal_s3_q;
    logic [31:0] nan_value_s3_q;
    logic [31:0] addend_s3_q;
    logic [9:0]  virtual_expo_s3_q;
    logic [7:0]  fmares_shift_s3_q;
    logic [75:0] abs_fma_result_s3_q;

    // Optional stage 4: register the variable normalization shift before rounding.  In
    // four-stage mode these registers are bypassed, preserving the original latency.  The
    // five-stage mode cuts the wide variable-shift/sticky cone away from the round/pack cone.
    logic [23:0] shifter_result_c;
    logic        sticky_c;

    logic        valid_s4_q;
    logic [2:0]  rm_s4_q;
    logic        invalid_s4_q;
    logic        result_is_nan_s4_q;
    logic        result_is_inf_s4_q;
    logic        res_is_addend_s4_q;
    logic        res_is_zero_s4_q;
    logic        result_sign_s4_q;
    logic        prop_inf_sign_s4_q;
    logic        subnormal_s4_q;
    logic [31:0] nan_value_s4_q;
    logic [31:0] addend_s4_q;
    logic [9:0]  virtual_expo_s4_q;
    logic [23:0] shifter_result_s4_q;
    logic        sticky_s4_q;

    // The round/pack inputs select either the original stage-3 payload or the optional
    // normalization register. PIPE_STAGES is a constant, so synthesis removes the unused arm.
    logic        valid_round_c;
    logic [2:0]  rm_round_c;
    logic        invalid_round_c;
    logic        result_is_nan_round_c;
    logic        result_is_inf_round_c;
    logic        res_is_addend_round_c;
    logic        res_is_zero_round_c;
    logic        result_sign_round_c;
    logic        prop_inf_sign_round_c;
    logic        subnormal_round_c;
    logic [31:0] nan_value_round_c;
    logic [31:0] addend_round_c;
    logic [9:0]  virtual_expo_round_c;
    logic [23:0] shifter_result_round_c;
    logic        sticky_round_c;

    // Final stage: rounding and IEEE-754 packing.
    logic        round_to_away_c;
    logic        exp_plus_one_c;
    logic        inexact_c;
    logic        overflow_c;
    logic        underflow_c;
    logic        unbounded_guard_c, unbounded_sticky_c;
    logic        unbounded_carry_c, unbounded_carry_s4_q, unbounded_carry_round_c;
    logic        overflow_to_inf_c;
    logic [22:0] result_mant_c;
    logic [7:0]  result_expo_c;
    logic [31:0] inf_value_c;
    logic [31:0] zero_value_c;
    logic [31:0] overflow_value_c;
    logic [31:0] final_result_c;
    logic [4:0]  final_fflags_c;

    always_comb begin
        valid_in_c = i_valid;
        mul_lhs_c  = FP_ZERO;
        mul_rhs_c  = FP_ZERO;
        addend_c   = FP_ZERO;

        // Reuse one datapath for add/sub/mul/FMA by mapping each instruction onto a common
        // fused form. This keeps the arithmetic pipeline uniform.
        unique case (i_fp_op)
            FP_OP_FADD: begin
                mul_lhs_c = FP_ONE;
                mul_rhs_c = i_a;
                addend_c  = i_b;
            end
            FP_OP_FSUB: begin
                mul_lhs_c = FP_ONE;
                mul_rhs_c = i_a;
                addend_c  = {~i_b[31], i_b[30:0]};
            end
            FP_OP_FMUL: begin
                mul_lhs_c = i_a;
                mul_rhs_c = i_b;
                // A zero addend of the product's sign: a zero product keeps its
                // sign in every rounding mode, and x*y+0 is exact otherwise.
                addend_c  = {i_a[31] ^ i_b[31], FP_ZERO[30:0]};
            end
            FP_OP_FMADD: begin
                mul_lhs_c = i_a;
                mul_rhs_c = i_b;
                addend_c  = i_c;
            end
            FP_OP_FMSUB: begin
                mul_lhs_c = i_a;
                mul_rhs_c = i_b;
                addend_c  = {~i_c[31], i_c[30:0]};
            end
            FP_OP_FNMSUB: begin
                mul_lhs_c = {~i_a[31], i_a[30:0]};
                mul_rhs_c = i_b;
                addend_c  = i_c;
            end
            FP_OP_FNMADD: begin
                mul_lhs_c = {~i_a[31], i_a[30:0]};
                mul_rhs_c = i_b;
                addend_c  = {~i_c[31], i_c[30:0]};
            end
            default: begin
                valid_in_c = 1'b0;
            end
        endcase

        mul_lhs_sign_c = mul_lhs_c[31];
        mul_rhs_sign_c = mul_rhs_c[31];
        addend_sign_c  = addend_c[31];
        mul_lhs_expo_c = mul_lhs_c[30:23];
        mul_rhs_expo_c = mul_rhs_c[30:23];
        addend_expo_c  = addend_c[30:23];
        mul_lhs_mant_c = mul_lhs_c[22:0];
        mul_rhs_mant_c = mul_rhs_c[22:0];
        addend_mant_c  = addend_c[22:0];

        mul_lhs_is_zero_c = (mul_lhs_expo_c == 8'h00) && (mul_lhs_mant_c == '0);
        mul_rhs_is_zero_c = (mul_rhs_expo_c == 8'h00) && (mul_rhs_mant_c == '0);
        addend_is_zero_c  = (addend_expo_c == 8'h00) && (addend_mant_c == '0);
        mul_lhs_is_inf_c  = (mul_lhs_expo_c == 8'hff) && (mul_lhs_mant_c == '0);
        mul_rhs_is_inf_c  = (mul_rhs_expo_c == 8'hff) && (mul_rhs_mant_c == '0);
        addend_is_inf_c   = (addend_expo_c == 8'hff) && (addend_mant_c == '0);
        mul_lhs_is_nan_c  = (mul_lhs_expo_c == 8'hff) && (mul_lhs_mant_c != '0);
        mul_rhs_is_nan_c  = (mul_rhs_expo_c == 8'hff) && (mul_rhs_mant_c != '0);
        addend_is_nan_c   = (addend_expo_c == 8'hff) && (addend_mant_c != '0);

        is_subtract_c = mul_lhs_sign_c ^ mul_rhs_sign_c ^ addend_sign_c;
        // Resolve IEEE special cases before the wide datapath result is allowed to win.
        result_is_nan_c =
            mul_lhs_is_nan_c || mul_rhs_is_nan_c || addend_is_nan_c ||
            (mul_lhs_is_zero_c && mul_rhs_is_inf_c) ||
            (mul_lhs_is_inf_c && mul_rhs_is_zero_c) ||
            (is_subtract_c && (mul_lhs_is_inf_c || mul_rhs_is_inf_c) && addend_is_inf_c);
        invalid_c =
            fp_is_snan(mul_lhs_c) || fp_is_snan(mul_rhs_c) ||
            fp_is_snan(addend_c) ||
            (mul_lhs_is_zero_c && mul_rhs_is_inf_c) ||
            (mul_lhs_is_inf_c && mul_rhs_is_zero_c) ||
            (is_subtract_c && (mul_lhs_is_inf_c || mul_rhs_is_inf_c) && addend_is_inf_c);
        result_is_inf_c = addend_is_inf_c || mul_lhs_is_inf_c || mul_rhs_is_inf_c;
        prop_inf_sign_c = addend_is_inf_c ? addend_sign_c : (mul_lhs_sign_c ^ mul_rhs_sign_c);
        mul_sign_c      = mul_lhs_sign_c ^ mul_rhs_sign_c;
        nan_value_c     = 32'h7fc0_0000;

        mulres_expo_c = {2'b00, (mul_lhs_expo_c == 8'h00) ? 8'h01 : mul_lhs_expo_c} +
                        {2'b00, (mul_rhs_expo_c == 8'h00) ? 8'h01 : mul_rhs_expo_c} -
                        10'd127;

        begin
            // Align the addend to the product exponent and keep a sticky bit for rounding.
            logic [9:0] addend_shift;
            logic       addend_sticky;
            addend_shift = {2'b00, (addend_expo_c == 8'h00) ? 8'h01 : addend_expo_c} - mulres_expo_c + 10'd23;
            res_is_addend_c =
                (($signed(addend_shift) > 49) || mul_lhs_is_zero_c || mul_rhs_is_zero_c) &&
                !addend_is_zero_c;

            if ($signed(addend_shift) >= 0) begin
                addend_sticky = 1'b0;
            end else if ($signed(addend_shift) < -26) begin
                addend_sticky = ({(addend_expo_c != 8'h00), addend_mant_c} != 24'h0);
            end else begin
                addend_sticky =
                    ({(addend_expo_c != 8'h00), addend_mant_c} << (10'd26 + addend_shift)) != 24'h0;
            end

            maddend_c = {1'b0,
                         ({(addend_expo_c != 8'h00), addend_mant_c, 2'b00, 49'b0} >> (10'd49 - addend_shift)),
                         addend_sticky};
        end

        // Keep only the real mantissa payload in the multiplier operands. The previous
        // zero-extended 77x77 multiply was functionally correct but extremely expensive for
        // Vivado DSP mapping; this form infers the intended ~26x25 mantissa multiplier.
        addend_passthrough_c = addend_c;
        mlhs_c = {(mul_lhs_expo_c != 8'h00), mul_lhs_mant_c, 2'b00};
        mrhs_c = {(mul_rhs_expo_c != 8'h00), mul_rhs_mant_c, 1'b0};
    end

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            valid_s1_q <= 1'b0;
            valid_s2_q <= 1'b0;
            valid_s3_q <= 1'b0;
            valid_s4_q <= 1'b0;
            o_valid    <= 1'b0;
            o_result   <= '0;
            o_fflags   <= '0;
        end else begin
            // The arithmetic pipeline carries validity explicitly so bubbles travel cleanly
            // through the same stages as real FP work.
            valid_s1_q <= valid_in_c;
            legacy_zero_sign_s1_q <= is_subtract_c ? 1'b0 : addend_sign_c;
            legacy_zero_sign_s2_q <= legacy_zero_sign_s1_q;
            legacy_zero_sign_s3_q <= legacy_zero_sign_s2_q;
            legacy_zero_sign_s4_q <= legacy_zero_sign_s3_q;
            zero_subtract_s2_q <= is_subtract_s1_q;
            zero_subtract_s3_q <= zero_subtract_s2_q;
            zero_subtract_s4_q <= zero_subtract_s3_q;
            rm_s1_q <= i_rm;
            invalid_s1_q <= invalid_c;
            is_subtract_s1_q  <= is_subtract_c;
            result_is_nan_s1_q <= result_is_nan_c;
            result_is_inf_s1_q <= result_is_inf_c;
            res_is_addend_s1_q <= res_is_addend_c;
            mul_sign_s1_q      <= mul_sign_c;
            prop_inf_sign_s1_q <= prop_inf_sign_c;
            nan_value_s1_q     <= nan_value_c;
            addend_s1_q        <= addend_passthrough_c;
            mulres_expo_s1_q   <= mulres_expo_c;
            mlhs_s1_q          <= mlhs_c;
            mrhs_s1_q          <= mrhs_c;
            maddend_s1_q       <= maddend_c;

            valid_s2_q         <= valid_s1_q;
            rm_s2_q             <= rm_s1_q;
            invalid_s2_q        <= invalid_s1_q;
            result_is_nan_s2_q <= result_is_nan_s1_q;
            result_is_inf_s2_q <= result_is_inf_s1_q;
            res_is_addend_s2_q <= res_is_addend_s1_q;
            res_is_zero_s2_q   <= res_is_zero_c;
            result_sign_s2_q   <= result_sign_c;
            prop_inf_sign_s2_q <= prop_inf_sign_s1_q;
            nan_value_s2_q     <= nan_value_s1_q;
            addend_s2_q        <= addend_s1_q;
            // Bias is independent of the multiplier/add path and uses existing bits.
            norm_expo_s2_q     <= mulres_expo_s1_q + 10'd26;
            fma_result_s2_q    <= fma_result_c;

            valid_s3_q         <= valid_s2_q;
            rm_s3_q             <= rm_s2_q;
            invalid_s3_q        <= invalid_s2_q;
            result_is_nan_s3_q <= result_is_nan_s2_q;
            result_is_inf_s3_q <= result_is_inf_s2_q;
            res_is_addend_s3_q <= res_is_addend_s2_q;
            res_is_zero_s3_q   <= res_is_zero_s2_q;
            result_sign_s3_q   <= result_sign_s2_q;
            prop_inf_sign_s3_q <= prop_inf_sign_s2_q;
            subnormal_s3_q     <= subnormal_c;
            nan_value_s3_q     <= nan_value_s2_q;
            addend_s3_q        <= addend_s2_q;
            virtual_expo_s3_q  <= virtual_expo_c;
            fmares_shift_s3_q  <= fmares_shift_c;
            abs_fma_result_s3_q <= abs_fma_result_c;

            valid_s4_q         <= valid_s3_q;
            rm_s4_q            <= rm_s3_q;
            invalid_s4_q       <= invalid_s3_q;
            result_is_nan_s4_q <= result_is_nan_s3_q;
            result_is_inf_s4_q <= result_is_inf_s3_q;
            res_is_addend_s4_q <= res_is_addend_s3_q;
            res_is_zero_s4_q   <= res_is_zero_s3_q;
            result_sign_s4_q   <= result_sign_s3_q;
            prop_inf_sign_s4_q <= prop_inf_sign_s3_q;
            subnormal_s4_q     <= subnormal_s3_q;
            nan_value_s4_q     <= nan_value_s3_q;
            addend_s4_q        <= addend_s3_q;
            virtual_expo_s4_q  <= virtual_expo_s3_q;
            shifter_result_s4_q <= shifter_result_c;
            sticky_s4_q        <= sticky_c;
            unbounded_carry_s4_q <= unbounded_carry_c;

            // Final output is stage four in compatibility mode and stage five when the
            // normalization boundary is enabled.
            o_valid  <= valid_round_c;
            o_result <= result_is_nan_round_c ? nan_value_round_c : final_result_c;
            o_fflags <= (ENABLE_FFLAGS && valid_round_c) ? final_fflags_c : 5'b0;
        end
    end

    always_comb begin
        // Stage-local combinational transforms sit between pipeline registers. This keeps the
        // long FP datapath off the front-end issue path while still matching the architectural
        // latency expected by the exec wrapper.
        mul_product_c    = mlhs_s1_q * mrhs_s1_q;
        fma_result_c     = is_subtract_s1_q ? ({26'b0, mul_product_c} - maddend_s1_q)
                                            : ({26'b0, mul_product_c} + maddend_s1_q);
        // Detect cancellation in parallel with the wide add/sub carry chain.
        // The full product is 51b and maddend_s1_q[76] is structurally zero
        // (captured from {1'b0, aligned_addend, sticky}). Their 77b unsigned
        // sum cannot wrap to zero. Subtraction is zero iff operands are equal.
        res_is_zero_c = is_subtract_s1_q
            ? ({26'b0, mul_product_c} == maddend_s1_q)
            : ((mul_product_c == 51'b0) && (maddend_s1_q == 77'b0));
        res_is_negative_c = fma_result_c[76];
        // Stage 2 no longer serializes multiplication, 77b add/sub, and 76b
        // negate. Retain the sign bit with the raw result (+1 derived register
        // bit), then form its exact modulo-2^76 magnitude in existing stage 3.
        abs_fma_result_c = fma_result_s2_q[76]
            ? -fma_result_s2_q[75:0] : fma_result_s2_q[75:0];
        result_sign_c    = mul_sign_s1_q ^ res_is_negative_c;

        leading_zeros_c = {1'b0, leading_zeros_signed_magnitude(fma_result_s2_q)};
        virtual_expo_c  = norm_expo_s2_q - {2'b00, leading_zeros_c};
        subnormal_c     = ($signed(virtual_expo_c) <= 0);
        // 26-e == 52-(e+26) modulo 256, including all wrapped exponent values.
        fmares_shift_c  = subnormal_c ? (8'(52 - norm_expo_s2_q[7:0])) : (8'(51 - leading_zeros_c));

        // Normalize and round according to the architectural frm/rm selection.
        shifter_result_c = 24'({abs_fma_result_s3_q, 23'b0} >>
            (7'd23 + fmares_shift_s3_q));
        sticky_c         = (abs_fma_result_s3_q << (76 - fmares_shift_s3_q)) != '0;

        // Tininess-after-rounding uses precision 24 with an UNBOUNDED exponent,
        // not the final subnormal result. Only virtual exponent zero can carry
        // into the normal range. Its unbounded significand is the 24 bits
        // already retained here; its guard is one position below them.
        unbounded_guard_c = 1'({abs_fma_result_s3_q, 1'b0} >> fmares_shift_s3_q);
        unbounded_sticky_c = (abs_fma_result_s3_q << (77 - fmares_shift_s3_q)) != '0;
        unbounded_carry_c = TININESS_AFTER_ROUNDING && (virtual_expo_s3_q == 0) &&
            (&shifter_result_c) && fp_round_increment(rm_s3_q, result_sign_s3_q,
                shifter_result_c[0], unbounded_guard_c, 1'b0, unbounded_sticky_c);

        valid_round_c          = (PIPE_STAGES == 5) ? valid_s4_q          : valid_s3_q;
        rm_round_c             = (PIPE_STAGES == 5) ? rm_s4_q             : rm_s3_q;
        invalid_round_c        = (PIPE_STAGES == 5) ? invalid_s4_q        : invalid_s3_q;
        result_is_nan_round_c  = (PIPE_STAGES == 5) ? result_is_nan_s4_q  : result_is_nan_s3_q;
        result_is_inf_round_c  = (PIPE_STAGES == 5) ? result_is_inf_s4_q  : result_is_inf_s3_q;
        res_is_addend_round_c  = (PIPE_STAGES == 5) ? res_is_addend_s4_q  : res_is_addend_s3_q;
        res_is_zero_round_c    = (PIPE_STAGES == 5) ? res_is_zero_s4_q    : res_is_zero_s3_q;
        result_sign_round_c    = (PIPE_STAGES == 5) ? result_sign_s4_q    : result_sign_s3_q;
        prop_inf_sign_round_c  = (PIPE_STAGES == 5) ? prop_inf_sign_s4_q  : prop_inf_sign_s3_q;
        subnormal_round_c      = (PIPE_STAGES == 5) ? subnormal_s4_q      : subnormal_s3_q;
        nan_value_round_c      = (PIPE_STAGES == 5) ? nan_value_s4_q      : nan_value_s3_q;
        addend_round_c         = (PIPE_STAGES == 5) ? addend_s4_q         : addend_s3_q;
        virtual_expo_round_c   = (PIPE_STAGES == 5) ? virtual_expo_s4_q   : virtual_expo_s3_q;
        shifter_result_round_c = (PIPE_STAGES == 5) ? shifter_result_s4_q : shifter_result_c;
        sticky_round_c         = (PIPE_STAGES == 5) ? sticky_s4_q         : sticky_c;
        unbounded_carry_round_c = (PIPE_STAGES == 5) ? unbounded_carry_s4_q : unbounded_carry_c;

        inexact_c        = shifter_result_round_c[0] || sticky_round_c;
        round_to_away_c  = fp_round_increment(
            rm_round_c,
            result_sign_round_c,
            shifter_result_round_c[1],
            shifter_result_round_c[0],
            1'b0,
            sticky_round_c
        );
        exp_plus_one_c   = round_to_away_c &&
            (shifter_result_round_c[23:1] == 23'h7f_ffff);
        result_mant_c    = shifter_result_round_c[23:1] + {22'h0, round_to_away_c};
        result_expo_c    = (subnormal_round_c ? 8'h00 : virtual_expo_round_c[7:0]) +
                           {7'b0, exp_plus_one_c};
        overflow_c       = !result_is_nan_round_c && !result_is_inf_round_c &&
            !res_is_addend_round_c && !res_is_zero_round_c &&
            (($signed(virtual_expo_round_c) >= 255) ||
             (!subnormal_round_c && (result_expo_c == 8'hff)));
        underflow_c      = !result_is_nan_round_c && !result_is_inf_round_c &&
            subnormal_round_c && inexact_c && !unbounded_carry_round_c;
        overflow_to_inf_c = fp_overflow_to_inf(rm_round_c, result_sign_round_c);
        inf_value_c      = {result_is_inf_round_c ? prop_inf_sign_round_c : result_sign_round_c,
                            8'hff, 23'h0};
        zero_value_c     = {((PIPE_STAGES == 5) ? zero_subtract_s4_q : zero_subtract_s3_q)
                                ? (rm_round_c == FP_RM_RDN)
                                : ((PIPE_STAGES == 5) ? legacy_zero_sign_s4_q : legacy_zero_sign_s3_q),
                            8'h00, 23'h0};
        overflow_value_c = overflow_to_inf_c
            ? {result_sign_round_c, 8'hff, 23'h0}
            : {result_sign_round_c, 8'hfe, 23'h7f_ffff};

        final_result_c =
            result_is_inf_round_c ? inf_value_c :
            overflow_c         ? overflow_value_c :
            res_is_addend_round_c ? addend_round_c :
            res_is_zero_round_c   ? zero_value_c :
                                    {result_sign_round_c, result_expo_c, result_mant_c};
        // Preserve historic Carillon zero/overflow behaviour in native runs.
        // LEGACY_CARILLON is compile-time, not a runtime selector.
        if (LEGACY_CARILLON) begin
            zero_value_c = {(PIPE_STAGES == 5) ? legacy_zero_sign_s4_q :
                legacy_zero_sign_s3_q, 31'b0};
            final_result_c =
                (result_is_inf_round_c || ($signed(virtual_expo_round_c) >= 255))
                    ? inf_value_c :
                res_is_addend_round_c ? addend_round_c :
                res_is_zero_round_c ? zero_value_c :
                    {result_sign_round_c, result_expo_c, result_mant_c};
        end
        final_fflags_c = 5'b0;
        final_fflags_c[FP_FFLAG_NV] = invalid_round_c;
        final_fflags_c[FP_FFLAG_OF] = overflow_c;
        final_fflags_c[FP_FFLAG_UF] = underflow_c;
        final_fflags_c[FP_FFLAG_NX] = overflow_c || underflow_c ||
            (!result_is_nan_round_c && !result_is_inf_round_c && inexact_c);
    end

    // Combinational pre-register tap, NOT a second registered completion.
    assign o_early_valid = valid_round_c;
    assign o_early_result = result_is_nan_round_c ? nan_value_round_c : final_result_c;
    end endgenerate
endmodule
/* verilator lint_on WIDTH */
/* verilator lint_on IMPORTSTAR */
/* verilator lint_on DECLFILENAME */

// Pipelined IEEE 754 binary32 fused multiply-add; the default FP32 FMA datapath of every
// core since 2026-11-09 (Common_fp_config::COMMON_FP_STRICT_IEEE, selected in Common_fpFma).
//
// RISC-V F semantics: canonical NaN 0x7fc00000 (no payload propagation); NV for a signaling
// NaN input, for inf*0 (also with a quiet-NaN addend) and for inf-inf; tininess after rounding
// (TININESS_AFTER_ROUNDING=1, as RISC-V requires) or before rounding (0). Rounding modes RNE,
// RTZ, RDN, RUP, RMM, and 3'b110 round-to-odd; 3'b101 and 3'b111 are not RISC-V modes.
//
// The arithmetic is Berkeley HardFloat Release 1 mulAddRecFN for expWidth 8 / sigWidth 24
// (fNToRecFN, mulAddRecFNToRaw_preMul, the 24x24 multiply-add, mulAddRecFNToRaw_postMul,
// roundRawFNToRecFN, recFNToFN), rewritten with explicit widths and split into pipeline
// segments. It is bit-exact in values and flags with the combinational HardFloat backend
// Common_fpFmaIeee (tests/rtl/fp32_fma_ieee_pipe_tb.sv). HardFloat is Copyright 2019 The
// Regents of the University of California; its three-clause BSD license and disclaimer are
// reproduced in the source files under third_party/hardfloat and apply to the derived logic.
//
// Segments (R = pipeline register):
//   A  operation mapping, recoding of the three operands (subnormal normalization), exponent
//      sums, special cases                                                          -> R1
//   B  addend dominance, alignment distance, shift and sticky, in parallel with the 24x24
//      significand multiplier; multiply-add (49 bits)                               -> R2
//   C  sum assembly; addend-dominant path complete; other path: magnitude, 2-bit
//      compression and leading-zero count                                           (R3 in 5)
//   D  other path normalization shift and sticky; raw result selection              (R3 in 4)
//   E  rounding (round mask, increment, overflow, underflow and tininess)           (R4 in 5)
//   U  recoded result to binary32 (subnormal denormalization)                       -> output
// Five stages: A|R1|B|R2|C|R3|D,E|R4|U|out. Four stages: A|R1|B|R2|C,D|R3|E,U|out.
// A request sampled at edge t completes at t + PIPE_STAGES - 1, like Common_fpFma; o_early_*
// is the combinational segment-U output one cycle earlier (pre-output-register tap).
/* verilator lint_off DECLFILENAME */
// Some HardFloat intermediate vectors are wider than the bits the next step uses.
/* verilator lint_off UNUSEDSIGNAL */
module Common_fpFmaIeeePipe #(
    parameter int unsigned PIPE_STAGES = 4,
    parameter bit ENABLE_FFLAGS = 1'b1,
    parameter bit TININESS_AFTER_ROUNDING = 1'b1
) (
    input  logic i_clk,
    input  logic i_rst,
    input  logic i_valid,
    input  logic [31:0] i_a,
    input  logic [31:0] i_b,
    input  logic [31:0] i_c,
    input  logic [Common_fp_types::FP_OP_W-1:0] i_fp_op,
    input  logic [2:0] i_rm,
    output logic o_early_valid,
    output logic [31:0] o_early_result,
    output logic o_valid,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);
    import Common_fp_types::*;

    initial begin
        if ((PIPE_STAGES != 4) && (PIPE_STAGES != 5))
            $error("Common_fpFmaIeeePipe supports PIPE_STAGES=4 or PIPE_STAGES=5 only");
    end

    localparam logic [31:0] FP_ONE = 32'h3f80_0000;

    // Balanced MSB-first priority tree; returns 32 for an all-zero input.
    function automatic logic [5:0] clz32(input logic [31:0] value);
        logic [63:1] present;
        logic [5:0] first [1:63];
        begin
            for (int leaf = 0; leaf < 32; leaf++) begin
                present[32 + leaf] = value[31 - leaf];
                first[32 + leaf] = 6'(leaf);
            end
            for (int node = 31; node > 0; node--) begin
                present[node] = present[2 * node] | present[2 * node + 1];
                first[node] = present[2 * node] ? first[2 * node] : first[2 * node + 1];
            end
            clz32 = present[1] ? first[1] : 6'd32;
        end
    endfunction

    // HardFloat compressBy4 of a 27-bit vector: OR of each group of four, top group of three.
    function automatic logic [6:0] compress4_27(input logic [26:0] value);
        for (int group = 0; group < 6; group++)
            compress4_27[group] = |value[4 * group +: 4];
        compress4_27[6] = |value[26:24];
    endfunction

    // HardFloat fNToRecFN #(8, 24).
    function automatic logic [32:0] recode(input logic [31:0] value);
        logic [7:0] exp_in;
        logic [22:0] fract_in, subnormal_fract;
        logic zero_exp, zero_fract, special;
        logic [4:0] norm_dist;
        logic [8:0] adjusted_exp, exp_out;
        begin
            exp_in = value[30:23];
            fract_in = value[22:0];
            zero_exp = exp_in == 8'h00;
            zero_fract = fract_in == 23'h0;
            // Leading zeros of the fraction, 23 when it is zero.
            norm_dist = 5'(clz32({fract_in, 1'b1, 8'h00}));
            subnormal_fract = (fract_in << norm_dist) << 1;
            adjusted_exp = (zero_exp ? ({4'h0, norm_dist} ^ 9'h1ff) : {1'b0, exp_in}) +
                           (zero_exp ? 9'd130 : 9'd129);
            special = adjusted_exp[8:7] == 2'b11;
            exp_out[8:6] = special ? {2'b11, !zero_fract} :
                           (zero_exp && zero_fract) ? 3'b000 : adjusted_exp[8:6];
            exp_out[5:0] = adjusted_exp[5:0];
            recode = {value[31], exp_out, zero_exp ? subnormal_fract : fract_in};
        end
    endfunction

    // HardFloat recFNToRawFN #(8, 24) plus isSigNaNRecFN.
    typedef struct packed {
        logic is_nan;
        logic is_inf;
        logic is_zero;
        logic is_snan;
        logic sign;
        logic [8:0] exp;    // sExp is {1'b0, exp}
        logic [24:0] sig;   // {1'b0, !is_zero, fraction}
    } raw_t;
    function automatic raw_t raw_of(input logic [32:0] rec);
        raw_t raw;
        begin
            raw.sign = rec[32];
            raw.exp = rec[31:23];
            raw.is_nan = (rec[31:30] == 2'b11) && rec[29];
            raw.is_inf = (rec[31:30] == 2'b11) && !rec[29];
            raw.is_zero = rec[31:29] == 3'b000;
            raw.is_snan = (rec[31:29] == 3'b111) && !rec[22];
            raw.sig = {1'b0, !raw.is_zero, rec[22:0]};
            raw_of = raw;
        end
    endfunction

    // ------------------------------------------------------------------------------------
    // Segment A: operation mapping, recoding and pre-multiply alignment.
    // ------------------------------------------------------------------------------------
    logic [31:0] a_lhs, a_rhs, a_addend;
    logic [1:0]  a_op;          // HardFloat op: bit0 negates the addend, bit1 the product
    logic        a_valid;
    raw_t        a_ra, a_rb, a_rc;
    logic        a_sign_prod, a_do_sub_mags, a_op_sign_c, a_rm_min;
    logic signed [10:0] a_sexp_aligned_prod, a_snat_c_align_dist;
    logic        a_is_nan_a_or_b, a_is_nan_any, a_is_inf_a_or_b, a_invalid_prod;
    logic        a_not_snan_invalid, a_invalid_exc, a_not_nan_add_zeros, a_special_case;
    logic        a_special_sign_out;
    logic [5:0]  a_compact_state;

    always_comb begin
        a_lhs = i_a;
        a_rhs = i_b;
        a_addend = i_c;
        a_op = 2'd0;
        case (i_fp_op)
            FP_OP_FADD: begin a_lhs = FP_ONE; a_rhs = i_a; a_addend = i_b; end
            FP_OP_FSUB: begin a_lhs = FP_ONE; a_rhs = i_a; a_addend = i_b; a_op = 2'd1; end
            // A zero addend of the product's sign keeps the signed zero of x*y.
            FP_OP_FMUL: a_addend = {i_a[31] ^ i_b[31], 31'b0};
            FP_OP_FMSUB: a_op = 2'd1;
            FP_OP_FNMSUB: a_op = 2'd2;
            FP_OP_FNMADD: a_op = 2'd3;
            default: begin end
        endcase
        a_valid = i_valid && (i_fp_op != FP_OP_INVALID);

        a_ra = raw_of(recode(a_lhs));
        a_rb = raw_of(recode(a_rhs));
        a_rc = raw_of(recode(a_addend));

        a_sign_prod = a_ra.sign ^ a_rb.sign ^ a_op[1];
        a_sexp_aligned_prod = $signed({2'b00, a_ra.exp}) + $signed({2'b00, a_rb.exp}) - 11'sd229;
        a_do_sub_mags = a_sign_prod ^ a_rc.sign ^ a_op[0];
        a_op_sign_c = a_sign_prod ^ a_do_sub_mags;
        a_rm_min = i_rm == 3'b010;

        a_snat_c_align_dist = a_sexp_aligned_prod - $signed({2'b00, a_rc.exp});
        a_is_nan_a_or_b = a_ra.is_nan || a_rb.is_nan;
        a_is_nan_any = a_is_nan_a_or_b || a_rc.is_nan;
        a_is_inf_a_or_b = a_ra.is_inf || a_rb.is_inf;
        a_invalid_prod = (a_ra.is_inf && a_rb.is_zero) || (a_ra.is_zero && a_rb.is_inf);
        a_not_snan_invalid = a_invalid_prod ||
            (!a_is_nan_a_or_b && a_is_inf_a_or_b && a_rc.is_inf && a_do_sub_mags);
        a_invalid_exc = a_ra.is_snan || a_rb.is_snan || a_rc.is_snan || a_not_snan_invalid;
        a_not_nan_add_zeros = (a_ra.is_zero || a_rb.is_zero) && a_rc.is_zero;
        a_special_case = a_is_nan_any || a_is_inf_a_or_b || a_rc.is_inf || a_not_nan_add_zeros;
        a_special_sign_out = (a_is_inf_a_or_b && a_sign_prod) || (a_rc.is_inf && a_op_sign_c) ||
            (a_not_nan_add_zeros && !a_rm_min && a_sign_prod && a_op_sign_c) ||
            (a_not_nan_add_zeros && a_rm_min && (a_sign_prod || a_op_sign_c));
        // Special-case part of the compact state; B completes bits 2 and 1.
        a_compact_state = {a_special_case,
                           a_invalid_exc || (!a_special_case && a_sign_prod),
                           a_is_nan_any || (!a_special_case && a_do_sub_mags),
                           a_is_inf_a_or_b || a_rc.is_inf,
                           a_not_nan_add_zeros,
                           a_special_sign_out};
    end

    // R1
    logic        r1_valid;
    logic [2:0]  r1_rm;
    logic [23:0] r1_mul_a, r1_mul_b, r1_sig_c;
    logic        r1_do_sub_mags, r1_a_or_b_zero, r1_c_zero;
    logic signed [10:0] r1_sexp_aligned_prod, r1_snat_c_align_dist;
    logic [8:0]  r1_c_exp;
    logic [5:0]  r1_compact_state;

    // ------------------------------------------------------------------------------------
    // Segment B: addend alignment (HardFloat preMul, in parallel with the multiplier) and the
    // significand multiply-add.
    // ------------------------------------------------------------------------------------
    logic        b_is_min_c_align, b_c_is_dominant;
    logic [9:0]  b_pos_nat_c_align_dist, b_sexp_sum;
    logic [6:0]  b_c_align_dist;
    logic signed [77:0] b_ext_compl_sig_c;
    logic [76:0] b_main_aligned_sig_c;
    logic [6:0]  b_reduced4_sig_c;
    logic [5:0]  b_c_extra_mask;
    logic        b_reduced4_c_extra;
    logic [74:0] b_aligned_sig_c;
    logic [5:0]  b_compact_state;
    logic [48:0] b_mul_add;
    always_comb begin
        b_pos_nat_c_align_dist = r1_snat_c_align_dist[9:0];
        b_is_min_c_align = r1_a_or_b_zero || r1_snat_c_align_dist[10];
        b_c_is_dominant = !r1_c_zero &&
            (b_is_min_c_align || (b_pos_nat_c_align_dist <= 10'd24));
        b_sexp_sum = b_c_is_dominant ? {1'b0, r1_c_exp} : 10'(r1_sexp_aligned_prod - 11'sd24);
        b_c_align_dist = b_is_min_c_align ? 7'd0 :
            (b_pos_nat_c_align_dist < 10'd74) ? b_pos_nat_c_align_dist[6:0] : 7'd74;
        b_ext_compl_sig_c = {r1_do_sub_mags ? ~{1'b0, r1_sig_c} : {1'b0, r1_sig_c},
                             {53{r1_do_sub_mags}}};
        b_main_aligned_sig_c = 77'(b_ext_compl_sig_c >>> b_c_align_dist);
        b_reduced4_sig_c = compress4_27({1'b0, r1_sig_c, 2'b00});
        for (int bit_index = 0; bit_index < 6; bit_index++)
            b_c_extra_mask[bit_index] = b_c_align_dist[6:2] >= 5'(13 + bit_index);
        b_reduced4_c_extra = |(b_reduced4_sig_c[5:0] & b_c_extra_mask);
        b_aligned_sig_c = {b_main_aligned_sig_c[76:3], r1_do_sub_mags
            ? ((&b_main_aligned_sig_c[2:0]) && !b_reduced4_c_extra)
            : ((|b_main_aligned_sig_c[2:0]) || b_reduced4_c_extra)};
        b_compact_state = r1_compact_state;
        b_compact_state[2] = r1_compact_state[2] || (!r1_compact_state[5] && b_c_is_dominant);
        b_compact_state[1] = r1_compact_state[1] || (!r1_compact_state[5] && b_aligned_sig_c[0]);
        b_mul_add = r1_mul_a * r1_mul_b + b_aligned_sig_c[48:1];
    end

    // R2
    logic        r2_valid;
    logic [2:0]  r2_rm;
    logic [48:0] r2_mul_add;
    logic [5:0]  r2_compact_state;
    logic [9:0]  r2_sexp;
    logic [4:0]  r2_cdom_dist;
    logic [25:0] r2_high_c;

    // ------------------------------------------------------------------------------------
    // Segment C: sum assembly, addend-dominant path, magnitude and leading zeros of the other.
    // ------------------------------------------------------------------------------------
    logic        c_do_sub_mags, c_bit0;
    logic [25:0] c_inc_high;
    logic [74:0] c_sig_sum;
    logic [9:0]  c_cdom_sexp;
    logic [49:0] c_cdom_abs_sig_sum, c_cdom_shifted;
    logic        c_cdom_abs_sig_sum_extra;
    logic [28:0] c_cdom_main_sig;
    logic [6:0]  c_cdom_reduced4_low;
    logic [5:0]  c_cdom_extra_mask;
    logic        c_cdom_reduced4_extra;
    logic [26:0] c_cdom_sig;
    logic        c_ncd_sign_sig_sum;
    logic [50:0] c_ncd_abs_sig_sum;
    logic [25:0] c_ncd_reduced2;
    logic [4:0]  c_ncd_norm_dist_reduced2;

    always_comb begin
        c_do_sub_mags = r2_compact_state[3];
        c_bit0 = r2_compact_state[1];
        c_inc_high = r2_high_c + 26'd1;
        c_sig_sum = {r2_mul_add[48] ? c_inc_high : r2_high_c, r2_mul_add[47:0], c_bit0};

        c_cdom_sexp = r2_sexp - {9'b0, c_do_sub_mags};
        c_cdom_abs_sig_sum = c_do_sub_mags ? ~c_sig_sum[74:25]
                                           : {1'b0, r2_high_c[25:24], c_sig_sum[72:26]};
        c_cdom_abs_sig_sum_extra = c_do_sub_mags ? !(&c_sig_sum[24:1]) : (|c_sig_sum[25:1]);
        c_cdom_shifted = c_cdom_abs_sig_sum << r2_cdom_dist;
        c_cdom_main_sig = c_cdom_shifted[49:21];
        c_cdom_reduced4_low = compress4_27({c_cdom_abs_sig_sum[23:0], 3'b000});
        for (int bit_index = 0; bit_index < 6; bit_index++)
            c_cdom_extra_mask[bit_index] = ({1'b0, r2_cdom_dist[4:2]} + 4'(bit_index)) < 4'd6;
        c_cdom_reduced4_extra = |(c_cdom_reduced4_low[5:0] & c_cdom_extra_mask);
        c_cdom_sig = {c_cdom_main_sig[28:3], (|c_cdom_main_sig[2:0]) || c_cdom_reduced4_extra ||
                      c_cdom_abs_sig_sum_extra};

        c_ncd_sign_sig_sum = c_sig_sum[51];
        c_ncd_abs_sig_sum = c_ncd_sign_sig_sum ? ~c_sig_sum[50:0]
                                               : c_sig_sum[50:0] + {50'b0, c_do_sub_mags};
        for (int pair = 0; pair < 25; pair++)
            c_ncd_reduced2[pair] = |c_ncd_abs_sig_sum[2 * pair +: 2];
        c_ncd_reduced2[25] = c_ncd_abs_sig_sum[50];
        c_ncd_norm_dist_reduced2 = 5'(clz32({c_ncd_reduced2, 1'b1, 5'b0}));
    end

    // C/D boundary: registered in five-stage mode only.
    logic        d_valid;
    logic [2:0]  d_rm;
    logic [5:0]  d_compact_state;
    logic [9:0]  d_sexp, d_cdom_sexp;
    logic [26:0] d_cdom_sig;
    logic        d_ncd_sign_sig_sum;
    logic [50:0] d_ncd_abs_sig_sum;
    logic [4:0]  d_ncd_norm_dist_reduced2;

    // ------------------------------------------------------------------------------------
    // Segment D: normalization of the non-dominant path and raw result selection.
    // ------------------------------------------------------------------------------------
    logic        d_special_case, d_sign_prod, d_c_is_dominant, d_special_sign_out, d_rm_min;
    logic [5:0]  d_ncd_near_norm_dist;
    logic [9:0]  d_ncd_sexp;
    logic [51:0] d_ncd_shifted;
    logic [28:0] d_ncd_main_sig;
    logic [12:0] d_ncd_low_reduced2;
    logic [6:0]  d_ncd_reduced4;
    logic [5:0]  d_ncd_extra_mask;
    logic        d_ncd_reduced4_extra;
    logic [26:0] d_ncd_sig;
    logic        d_ncd_complete_cancellation, d_ncd_sign;
    logic        d_invalid_exc, d_out_is_nan, d_out_is_inf, d_out_is_zero, d_out_sign;
    logic [9:0]  d_out_sexp;
    logic [26:0] d_out_sig;

    always_comb begin
        d_special_case = d_compact_state[5];
        d_sign_prod = d_compact_state[4];
        d_c_is_dominant = d_compact_state[2];
        d_special_sign_out = d_compact_state[0];
        d_rm_min = d_rm == 3'b010;
        d_invalid_exc = d_special_case && d_compact_state[4];
        d_out_is_nan = d_special_case && d_compact_state[3];
        d_out_is_inf = d_special_case && d_compact_state[2];

        d_ncd_near_norm_dist = {d_ncd_norm_dist_reduced2, 1'b0};
        d_ncd_sexp = d_sexp - {4'b0, d_ncd_near_norm_dist};
        d_ncd_shifted = {1'b0, d_ncd_abs_sig_sum} << d_ncd_near_norm_dist;
        d_ncd_main_sig = d_ncd_shifted[51:23];
        for (int pair = 0; pair < 13; pair++)
            d_ncd_low_reduced2[pair] = |d_ncd_abs_sig_sum[2 * pair +: 2];
        for (int pair = 0; pair < 6; pair++)
            d_ncd_reduced4[pair] = |d_ncd_low_reduced2[2 * pair +: 2];
        d_ncd_reduced4[6] = d_ncd_low_reduced2[12];
        for (int bit_index = 0; bit_index < 6; bit_index++)
            d_ncd_extra_mask[bit_index] =
                ({1'b0, d_ncd_norm_dist_reduced2[4:1]} + 5'(bit_index)) < 5'd6;
        d_ncd_reduced4_extra = |(d_ncd_reduced4[5:0] & d_ncd_extra_mask);
        d_ncd_sig = {d_ncd_main_sig[28:3], (|d_ncd_main_sig[2:0]) || d_ncd_reduced4_extra};
        d_ncd_complete_cancellation = d_ncd_sig[26:25] == 2'b00;
        d_ncd_sign = d_ncd_complete_cancellation ? d_rm_min : (d_sign_prod ^ d_ncd_sign_sig_sum);

        d_out_is_zero = (d_special_case && d_compact_state[1]) ||
            (!d_c_is_dominant && d_ncd_complete_cancellation);
        d_out_sign = (d_special_case && d_special_sign_out) ||
            (!d_special_case && d_c_is_dominant && (d_compact_state[4] ^ d_compact_state[3])) ||
            (!d_special_case && !d_c_is_dominant && d_ncd_sign);
        d_out_sexp = d_c_is_dominant ? d_cdom_sexp : d_ncd_sexp;
        d_out_sig = d_c_is_dominant ? d_cdom_sig : d_ncd_sig;
    end

    // Rounding inputs: segment D itself (five stages) or the R3 register (four stages).
    logic        p_valid;
    logic [2:0]  p_rm;
    logic        p_invalid_exc, p_is_nan, p_is_inf, p_is_zero, p_sign;
    logic [9:0]  p_sexp;
    logic [26:0] p_sig;

    // ------------------------------------------------------------------------------------
    // Segment E: rounding, HardFloat roundAnyRawFNToRecFN #(8, 26, 8, 24) (recoded result).
    // ------------------------------------------------------------------------------------
    logic        e_rne, e_rmin, e_rmax, e_rmm, e_rodd, e_round_mag_up, e_is_nan_out;
    logic        e_shift_down1;
    logic [24:0] e_round_mask_main;
    logic [26:0] e_round_mask, e_shifted_round_mask, e_round_pos_mask;
    logic        e_round_pos_bit, e_any_round_extra, e_any_round, e_round_incr, e_tie_even;
    logic [26:0] e_sig_or_mask, e_sig_and_not_mask;
    logic [25:0] e_incremented, e_rounded_sig;
    logic signed [10:0] e_rounded_exp;
    logic [22:0] e_common_fract;
    logic        e_common_overflow, e_common_total_underflow, e_common_underflow;
    logic        e_unbounded_round_pos_bit, e_unbounded_any_round, e_unbounded_round_incr;
    logic        e_round_carry, e_common_case, e_overflow, e_underflow, e_inexact;
    logic        e_overflow_round_mag_up, e_peg_min_nonzero, e_peg_max_finite, e_inf_out;
    logic [8:0]  e_rec_exp;
    logic [22:0] e_rec_fract;
    logic        e_rec_sign;
    logic [4:0]  e_flags;
    logic [32:0] e_rec;

    always_comb begin
        e_rne = p_rm == 3'b000;
        e_rmin = p_rm == 3'b010;
        e_rmax = p_rm == 3'b011;
        e_rmm = p_rm == 3'b100;
        e_rodd = p_rm == 3'b110;
        e_round_mag_up = (e_rmin && p_sign) || (e_rmax && !p_sign);
        e_is_nan_out = p_invalid_exc || p_is_nan;
        e_shift_down1 = p_sig[26];
        // Mask of the bits below the result's precision: all ones from a biased recoded
        // exponent of 105 down, none from 130 (the minimum normal exponent) up.
        for (int bit_index = 0; bit_index < 25; bit_index++)
            e_round_mask_main[bit_index] =
                ({1'b0, p_sexp[8:0]} + 10'(bit_index)) <= 10'd129;
        e_round_mask = {e_round_mask_main[24:1], e_round_mask_main[0] | e_shift_down1, 2'b11};
        e_shifted_round_mask = {1'b0, e_round_mask[26:1]};
        e_round_pos_mask = ~e_shifted_round_mask & e_round_mask;
        e_round_pos_bit = |(p_sig & e_round_pos_mask);
        e_any_round_extra = |(p_sig & e_shifted_round_mask);
        e_any_round = e_round_pos_bit || e_any_round_extra;
        e_round_incr = ((e_rne || e_rmm) && e_round_pos_bit) || (e_round_mag_up && e_any_round);
        e_tie_even = e_rne && e_round_pos_bit && !e_any_round_extra;
        e_sig_or_mask = p_sig | e_round_mask;
        e_sig_and_not_mask = p_sig & ~e_round_mask;
        e_incremented = {1'b0, e_sig_or_mask[26:2]} + 26'd1;
        e_rounded_sig = e_round_incr
            ? (e_incremented & ~(e_tie_even ? e_round_mask[26:1] : 26'b0))
            : ({1'b0, e_sig_and_not_mask[26:2]} |
               ((e_rodd && e_any_round) ? e_round_pos_mask[26:1] : 26'b0));
        e_rounded_exp = $signed({p_sexp[9], p_sexp}) + $signed({9'b0, e_rounded_sig[25:24]});
        e_common_fract = e_shift_down1 ? e_rounded_sig[23:1] : e_rounded_sig[22:0];
        e_common_overflow = e_rounded_exp >= 11'sd384;
        e_common_total_underflow = e_rounded_exp < 11'sd107;
        e_unbounded_round_pos_bit = e_shift_down1 ? p_sig[2] : p_sig[1];
        e_unbounded_any_round = (e_shift_down1 && p_sig[2]) || (|p_sig[1:0]);
        e_unbounded_round_incr = ((e_rne || e_rmm) && e_unbounded_round_pos_bit) ||
            (e_round_mag_up && e_unbounded_any_round);
        e_round_carry = e_shift_down1 ? e_rounded_sig[25] : e_rounded_sig[24];
        e_common_underflow = e_common_total_underflow ||
            (e_any_round && ($signed(p_sexp) < 10'sd256) &&
             (e_shift_down1 ? e_round_mask[3] : e_round_mask[2]) &&
             !(TININESS_AFTER_ROUNDING &&
               !(e_shift_down1 ? e_round_mask[4] : e_round_mask[3]) &&
               e_round_carry && e_round_pos_bit && e_unbounded_round_incr));
        e_common_case = !e_is_nan_out && !p_is_inf && !p_is_zero;
        e_overflow = e_common_case && e_common_overflow;
        e_underflow = e_common_case && e_common_underflow;
        e_inexact = e_overflow || (e_common_case && (e_common_total_underflow || e_any_round));
        e_overflow_round_mag_up = e_rne || e_rmm || e_round_mag_up;
        e_peg_min_nonzero = e_common_case && e_common_total_underflow &&
            (e_round_mag_up || e_rodd);
        e_peg_max_finite = e_overflow && !e_overflow_round_mag_up;
        e_inf_out = p_is_inf || (e_overflow && e_overflow_round_mag_up);
        e_rec_sign = e_is_nan_out ? 1'b0 : p_sign;
        e_rec_exp = (e_rounded_exp[8:0]
                     & ~((p_is_zero || e_common_total_underflow) ? 9'h1c0 : 9'h000)
                     & ~(e_peg_min_nonzero ? ~9'd107 : 9'h000)
                     & ~(e_peg_max_finite ? 9'h080 : 9'h000)
                     & ~(e_inf_out ? 9'h040 : 9'h000))
                  | (e_peg_min_nonzero ? 9'd107 : 9'h000)
                  | (e_peg_max_finite ? 9'h17f : 9'h000)
                  | (e_inf_out ? 9'h180 : 9'h000)
                  | (e_is_nan_out ? 9'h1c0 : 9'h000);
        e_rec_fract = (e_is_nan_out ? 23'h40_0000 : 23'h0)
                    | ((!p_is_zero && !e_common_total_underflow)
                           ? (e_common_fract & 23'h40_0000) : 23'h0)
                    | ((!e_is_nan_out && !p_is_zero && !e_common_total_underflow)
                           ? (e_common_fract & 23'h3f_ffff) : 23'h0)
                    | {23{e_peg_max_finite}};
        e_flags = {p_invalid_exc, 1'b0, e_overflow, e_underflow, e_inexact};

        e_rec = {e_rec_sign, e_rec_exp, e_rec_fract};
    end

    // Unpack inputs: the rounding result itself (four stages) or the R4 register (five stages).
    logic        u_valid;
    logic [32:0] u_rec;
    logic [4:0]  u_flags;

    // ------------------------------------------------------------------------------------
    // Segment U: recFNToFN #(8, 24), recoded result to binary32 (subnormal denormalization).
    // ------------------------------------------------------------------------------------
    logic        u_nan, u_inf, u_zero, u_subnormal;
    logic [24:0] u_sig;
    logic [4:0]  u_denorm_shift;
    logic [7:0]  u_exp;
    logic [22:0] u_fract;
    logic [31:0] u_result;
    always_comb begin
        u_nan = (u_rec[31:30] == 2'b11) && u_rec[29];
        u_inf = (u_rec[31:30] == 2'b11) && !u_rec[29];
        u_zero = u_rec[31:29] == 3'b000;
        u_sig = {1'b0, !u_zero, u_rec[22:0]};
        u_subnormal = u_rec[31:23] < 9'd130;
        u_denorm_shift = 5'(9'd129 - u_rec[31:23]);
        u_exp = (u_subnormal ? 8'h00 : 8'(u_rec[31:23] - 9'd129)) | ((u_nan || u_inf) ? 8'hff : 8'h00);
        u_fract = u_subnormal ? 23'((u_sig >> 1) >> u_denorm_shift) : u_inf ? 23'h0 : u_sig[22:0];
        u_result = {u_rec[32], u_exp, u_fract};
    end

    // ------------------------------------------------------------------------------------
    // Registers. Validity and the output register are reset; payload registers are not.
    // ------------------------------------------------------------------------------------
    always_ff @(posedge i_clk) begin
        r1_rm <= i_rm;
        r1_mul_a <= a_ra.sig[23:0];
        r1_mul_b <= a_rb.sig[23:0];
        r1_sig_c <= a_rc.sig[23:0];
        r1_do_sub_mags <= a_do_sub_mags;
        r1_a_or_b_zero <= a_ra.is_zero || a_rb.is_zero;
        r1_c_zero <= a_rc.is_zero;
        r1_sexp_aligned_prod <= a_sexp_aligned_prod;
        r1_snat_c_align_dist <= a_snat_c_align_dist;
        r1_c_exp <= a_rc.exp;
        r1_compact_state <= a_compact_state;

        r2_rm <= r1_rm;
        r2_mul_add <= b_mul_add;
        r2_compact_state <= b_compact_state;
        r2_sexp <= b_sexp_sum;
        r2_cdom_dist <= b_c_align_dist[4:0];
        r2_high_c <= b_aligned_sig_c[74:49];
    end

    generate if (PIPE_STAGES == 5) begin : g_five
        // R3 between segments C and D, R4 between rounding and unpacking.
        logic        r3_valid, r4_valid;
        logic [2:0]  r3_rm;
        logic [5:0]  r3_compact_state;
        logic [9:0]  r3_sexp, r3_cdom_sexp;
        logic [26:0] r3_cdom_sig;
        logic        r3_ncd_sign_sig_sum;
        logic [50:0] r3_ncd_abs_sig_sum;
        logic [4:0]  r3_ncd_norm_dist_reduced2;
        logic [32:0] r4_rec;
        logic [4:0]  r4_flags;
        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) begin
                r3_valid <= 1'b0;
                r4_valid <= 1'b0;
            end else begin
                r3_valid <= r2_valid;
                r4_valid <= p_valid;
            end
        end
        always_ff @(posedge i_clk) begin
            r3_rm <= r2_rm;
            r3_compact_state <= r2_compact_state;
            r3_sexp <= r2_sexp;
            r3_cdom_sexp <= c_cdom_sexp;
            r3_cdom_sig <= c_cdom_sig;
            r3_ncd_sign_sig_sum <= c_ncd_sign_sig_sum;
            r3_ncd_abs_sig_sum <= c_ncd_abs_sig_sum;
            r3_ncd_norm_dist_reduced2 <= c_ncd_norm_dist_reduced2;
            r4_rec <= e_rec;
            r4_flags <= e_flags;
        end
        assign d_valid = r3_valid;
        assign d_rm = r3_rm;
        assign d_compact_state = r3_compact_state;
        assign d_sexp = r3_sexp;
        assign d_cdom_sexp = r3_cdom_sexp;
        assign d_cdom_sig = r3_cdom_sig;
        assign d_ncd_sign_sig_sum = r3_ncd_sign_sig_sum;
        assign d_ncd_abs_sig_sum = r3_ncd_abs_sig_sum;
        assign d_ncd_norm_dist_reduced2 = r3_ncd_norm_dist_reduced2;
        assign p_valid = d_valid;
        assign p_rm = d_rm;
        assign p_invalid_exc = d_invalid_exc;
        assign p_is_nan = d_out_is_nan;
        assign p_is_inf = d_out_is_inf;
        assign p_is_zero = d_out_is_zero;
        assign p_sign = d_out_sign;
        assign p_sexp = d_out_sexp;
        assign p_sig = d_out_sig;
        assign u_valid = r4_valid;
        assign u_rec = r4_rec;
        assign u_flags = r4_flags;
    end else begin : g_four
        // R3 between segment D and rounding; rounding and unpacking share the last cycle.
        logic        r3_valid;
        logic [2:0]  r3_rm;
        logic        r3_invalid_exc, r3_is_nan, r3_is_inf, r3_is_zero, r3_sign;
        logic [9:0]  r3_sexp;
        logic [26:0] r3_sig;
        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) r3_valid <= 1'b0;
            else r3_valid <= d_valid;
        end
        always_ff @(posedge i_clk) begin
            r3_rm <= d_rm;
            r3_invalid_exc <= d_invalid_exc;
            r3_is_nan <= d_out_is_nan;
            r3_is_inf <= d_out_is_inf;
            r3_is_zero <= d_out_is_zero;
            r3_sign <= d_out_sign;
            r3_sexp <= d_out_sexp;
            r3_sig <= d_out_sig;
        end
        assign d_valid = r2_valid;
        assign d_rm = r2_rm;
        assign d_compact_state = r2_compact_state;
        assign d_sexp = r2_sexp;
        assign d_cdom_sexp = c_cdom_sexp;
        assign d_cdom_sig = c_cdom_sig;
        assign d_ncd_sign_sig_sum = c_ncd_sign_sig_sum;
        assign d_ncd_abs_sig_sum = c_ncd_abs_sig_sum;
        assign d_ncd_norm_dist_reduced2 = c_ncd_norm_dist_reduced2;
        assign p_valid = r3_valid;
        assign p_rm = r3_rm;
        assign p_invalid_exc = r3_invalid_exc;
        assign p_is_nan = r3_is_nan;
        assign p_is_inf = r3_is_inf;
        assign p_is_zero = r3_is_zero;
        assign p_sign = r3_sign;
        assign p_sexp = r3_sexp;
        assign p_sig = r3_sig;
        assign u_valid = p_valid;
        assign u_rec = e_rec;
        assign u_flags = e_flags;
    end endgenerate

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            r1_valid <= 1'b0;
            r2_valid <= 1'b0;
            o_valid <= 1'b0;
            o_result <= '0;
            o_fflags <= '0;
        end else begin
            r1_valid <= a_valid;
            r2_valid <= r1_valid;
            o_valid <= u_valid;
            o_result <= u_result;
            o_fflags <= (ENABLE_FFLAGS && u_valid) ? u_flags : 5'b0;
        end
    end

    // Combinational pre-register tap, NOT a second registered completion.
    assign o_early_valid = u_valid;
    assign o_early_result = u_result;
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
