// Elastic binary64 FMA: alignment, multiplication, addition, normalization,
// rounding are separate registered stages. II=1 when the output drains.
// Uses HardFloat alignment and equivalent binary64 normalization/rounding
// helpers with explicit balanced arithmetic networks (see provenance below).
// This is an actual datapath pipeline, not delayed combinational results.
module CommonFp64FmaPipe #(
    parameter int TAG_WIDTH = 8
) (
    input logic i_clk, i_rst_n,
    input logic i_valid,
    output logic o_ready,
    input Common_fp64_types::fp64_op_t i_op,
    input logic [63:0] i_a, i_b, i_c,
    input logic [2:0] i_rm,
    input logic [TAG_WIDTH-1:0] i_tag,
    output logic o_valid,
    input logic i_ready,
    output logic [63:0] o_result,
    output logic [4:0] o_fflags,
    output logic o_illegal,
    output logic [TAG_WIDTH-1:0] o_tag
);
    import Common_fp64_types::*;
    typedef struct packed {
        logic [5:0] state;
        logic signed [12:0] exponent;
        logic [5:0] align_distance;
        logic [54:0] high_c;
        logic [2:0] rm;
        logic illegal;
        logic [TAG_WIDTH-1:0] tag;
    } meta_t;
    logic [63:0] a, b, c, rounded;
    logic [1:0] op;
    logic [64:0] ar, br, cr, rec_result;
    logic [52:0] mul_a, mul_b, a0_q, b0_q;
    logic [105:0] mul_c, c0_q, c1_q, product_q, product_comb;
    logic [106:0] product_addend_sum, sum_q;
    meta_t meta, m0_q, m1_q, m2_q;
    logic raw_invalid, raw_nan, raw_inf, raw_zero, raw_sign;
    logic signed [12:0] raw_exp;
    logic [55:0] raw_sig;
    logic raw_invalid_q, raw_nan_q, raw_inf_q, raw_zero_q, raw_sign_q;
    logic signed [12:0] raw_exp_q;
    logic [55:0] raw_sig_q;
    logic [2:0] rm3_q;
    logic illegal3_q;
    logic [TAG_WIDTH-1:0] tag3_q;
    logic [4:0] flags;
    logic [4:0] valid_q, ready;

    always_comb begin
        a = i_a; b = i_b; c = i_c; op = 0;
        case (i_op)
            FP64_ADD: begin b = 64'h3ff0000000000000; c = i_b; end
            FP64_SUB: begin b = 64'h3ff0000000000000; c = i_b; op = 1; end
            FP64_MUL: c = {i_a[63] ^ i_b[63], 63'b0};
            FP64_MSUB: op = 1;
            FP64_NMSUB: op = 2;
            FP64_NMADD: op = 3;
            default: begin end
        endcase
    end
    fNToRecFN #(11,53) rec_a(.in(a), .out(ar));
    fNToRecFN #(11,53) rec_b(.in(b), .out(br));
    fNToRecFN #(11,53) rec_c(.in(c), .out(cr));
    mulAddRecFNToRaw_preMul #(11,53) align (
        .control(1'b1), .op(op), .a(ar), .b(br), .c(cr), .roundingMode(i_rm),
        .mulAddA(mul_a), .mulAddB(mul_b), .mulAddC(mul_c),
        .intermed_compactState(meta.state), .intermed_sExp(meta.exponent),
        .intermed_CDom_CAlignDist(meta.align_distance), .intermed_highAlignedSigC(meta.high_c));
    assign meta.rm = i_rm;
    assign meta.illegal = i_rm > 4 || i_op > FP64_NMADD;
    assign meta.tag = i_tag;
    CommonFp64FmaMul53 multiply (
        .a(a0_q), .b(b0_q), .product(product_comb));
    CommonFp64FmaAdd accumulate (
        .a(product_q), .b(c1_q), .sum(product_addend_sum));
    CommonFp64FmaNormalize normalize (
        .intermed_compactState(m2_q.state), .intermed_sExp(m2_q.exponent),
        .intermed_CDom_CAlignDist(m2_q.align_distance), .intermed_highAlignedSigC(m2_q.high_c),
        .mulAddResult(sum_q), .roundingMode(m2_q.rm), .invalidExc(raw_invalid),
        .out_isNaN(raw_nan), .out_isInf(raw_inf), .out_isZero(raw_zero),
        .out_sign(raw_sign), .out_sExp(raw_exp), .out_sig(raw_sig));
    CommonFp64FmaRound round_result (
        .control(1'b1), .invalidExc(raw_invalid_q), .infiniteExc(1'b0),
        .in_isNaN(raw_nan_q), .in_isInf(raw_inf_q), .in_isZero(raw_zero_q),
        .in_sign(raw_sign_q), .in_sExp(raw_exp_q), .in_sig(raw_sig_q),
        .roundingMode(rm3_q), .out(rec_result), .exceptionFlags(flags));
    recFNToFN #(11,53) unpack(.in(rec_result), .out(rounded));

    always_comb begin
        ready = '0;
        ready[4] = !valid_q[4] || i_ready;
        for (int s = 3; s >= 0; s--) ready[s] = !valid_q[s] || ready[s+1];
    end
    assign o_ready = i_rst_n && ready[0];
    assign o_valid = i_rst_n && valid_q[4];
    always_ff @(posedge i_clk or negedge i_rst_n) begin
        if (!i_rst_n) begin
            valid_q <= '0;
            a0_q <= '0; b0_q <= '0; c0_q <= '0; c1_q <= '0; product_q <= '0; sum_q <= '0;
            m0_q <= '0; m1_q <= '0; m2_q <= '0;
            raw_invalid_q <= 0; raw_nan_q <= 0; raw_inf_q <= 0; raw_zero_q <= 0; raw_sign_q <= 0;
            raw_exp_q <= '0; raw_sig_q <= '0; rm3_q <= 0; illegal3_q <= 0; tag3_q <= '0;
            o_result <= '0; o_fflags <= '0; o_illegal <= 0; o_tag <= '0;
        end else begin
            if (ready[0]) begin
                valid_q[0] <= i_valid;
                if (i_valid) begin a0_q <= mul_a; b0_q <= mul_b; c0_q <= mul_c; m0_q <= meta; end
            end
            if (ready[1]) begin
                valid_q[1] <= valid_q[0];
                if (valid_q[0]) begin product_q <= product_comb; c1_q <= c0_q; m1_q <= m0_q; end
            end
            if (ready[2]) begin
                valid_q[2] <= valid_q[1];
                if (valid_q[1]) begin sum_q <= product_addend_sum; m2_q <= m1_q; end
            end
            if (ready[3]) begin
                valid_q[3] <= valid_q[2];
                if (valid_q[2]) begin
                    raw_invalid_q <= raw_invalid; raw_nan_q <= raw_nan; raw_inf_q <= raw_inf;
                    raw_zero_q <= raw_zero; raw_sign_q <= raw_sign;
                    raw_exp_q <= raw_exp; raw_sig_q <= raw_sig;
                    rm3_q <= m2_q.rm; illegal3_q <= m2_q.illegal; tag3_q <= m2_q.tag;
                end
            end
            if (ready[4]) begin
                valid_q[4] <= valid_q[3];
                if (valid_q[3]) begin
                    o_result <= illegal3_q ? 64'b0 : rounded;
                    o_fflags <= illegal3_q ? 5'b0 : flags;
                    o_illegal <= illegal3_q; o_tag <= tag3_q;
                end
            end
        end
    end
endmodule

// Exact 3:2 compression modulo 2^106; carry is already shifted by one bit.
module CommonFp64FmaCsa3 (
    input wire [105:0] a, b, c,
    output wire [105:0] sum, carry
);
    assign sum = a ^ b ^ c;
    assign carry = ((a & b) | (a & c) | (b & c)) << 1;
endmodule

// Unsigned mantissa multiplication with an explicit carry-save reduction and
// parallel-prefix final sum. This remains combinational BEFORE product_q;
// it adds no pipeline stage, request slot, arithmetic unit or state bit.
module CommonFp64FmaMul53 (
    input wire [52:0] a, b,
    output wire [105:0] product
);
    function automatic integer row_count(input integer level);
        integer n;
        n = 53;
        for (integer step = 0; step < level; step++)
            n = (n / 3) * 2 + (n % 3);
        return n;
    endfunction
    wire [105:0] partial_rows [0:52];
    for (genvar bit_idx = 0; bit_idx < 53; bit_idx++) begin : g_partial
        assign partial_rows[bit_idx] = {53'b0, (b & {53{a[bit_idx]}})} << bit_idx;
    end
    // 53 -> 36 -> 24 -> 16 -> 11 -> 8 -> 6 -> 4 -> 3 -> 2 rows.
    // Each level preserves the sum of rows modulo 2^106. The exact unsigned
    // 53x53 product fits 106 bits, so that modular result is the full product.
    for (genvar level = 0; level < 9; level++) begin : g_level
        localparam integer N = row_count(level);
        localparam integer GROUPS = N / 3;
        localparam integer NEXT_N = row_count(level + 1);
        wire [105:0] in_rows [0:N-1];
        wire [105:0] out_rows [0:NEXT_N-1];
        for (genvar row_idx = 0; row_idx < N; row_idx++) begin : g_input
            if (level == 0) begin : g_first
                assign in_rows[row_idx] = partial_rows[row_idx];
            end else begin : g_later
                assign in_rows[row_idx] = g_level[level-1].out_rows[row_idx];
            end
        end
        for (genvar group_idx = 0; group_idx < GROUPS; group_idx++) begin : g_csa
            CommonFp64FmaCsa3 compressor (
                .a(in_rows[3*group_idx]), .b(in_rows[3*group_idx+1]), .c(in_rows[3*group_idx+2]),
                .sum(out_rows[2*group_idx]), .carry(out_rows[2*group_idx+1]));
        end
        for (genvar rest = 0; rest < N % 3; rest++) begin : g_rest
            assign out_rows[2*GROUPS+rest] = in_rows[3*GROUPS+rest];
        end
    end
    wire [106:0] final_sum;
    CommonFp64FmaAdd finish_product (
        .a(g_level[8].out_rows[0]), .b(g_level[8].out_rows[1]), .sum(final_sum));
    assign product = final_sum[105:0];
endmodule

// Full-precision unsigned 106 + 106 -> 107-bit accumulation. Explicit parallel
// carry prefixes keep the carry path logarithmic; no arithmetic is truncated.
module CommonFp64FmaAdd (
    input wire [105:0] a, b,
    output wire [106:0] sum
);
    wire [105:0] propagate [0:7];
    wire [105:0] generate_carry [0:7];
    assign propagate[0] = a ^ b;
    assign generate_carry[0] = a & b;
    for (genvar level = 0; level < 7; level++) begin : g_prefix_level
        for (genvar bit_idx = 0; bit_idx < 106; bit_idx++) begin : g_bit
            if (bit_idx >= (1 << level)) begin : g_combine
                assign propagate[level+1][bit_idx] = propagate[level][bit_idx]
                    & propagate[level][bit_idx-(1 << level)];
                assign generate_carry[level+1][bit_idx] = generate_carry[level][bit_idx]
                    | (propagate[level][bit_idx] & generate_carry[level][bit_idx-(1 << level)]);
            end else begin : g_copy
                assign propagate[level+1][bit_idx] = propagate[level][bit_idx];
                assign generate_carry[level+1][bit_idx] = generate_carry[level][bit_idx];
            end
        end
    end
    assign sum = {generate_carry[7][105],
                  propagate[0] ^ {generate_carry[7][104:0], 1'b0}};
endmodule

// Binary64 specialization of Berkeley HardFloat's mulAddRecFNToRaw_postMul.
// Numerical formulas and widths are retained; the leading-zero encoder and
// conditional-increment carry network are balanced. Keep this local so the
// vendored serial reference stays intact.
// Derived from third_party/hardfloat/source/mulAddRecFN.v, Release 1.
//
// Copyright 2019 The Regents of the University of California. All rights
// reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions, and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions, and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the University nor the names of its contributors may
//    be used to endorse or promote products derived from this software without
//    specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE REGENTS AND CONTRIBUTORS "AS IS", AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE, ARE
// DISCLAIMED. IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
module CommonFp64FmaNormalize (
    input wire [5:0] intermed_compactState,
    input wire signed [12:0] intermed_sExp,
    input wire [5:0] intermed_CDom_CAlignDist,
    input wire [54:0] intermed_highAlignedSigC,
    input wire [106:0] mulAddResult,
    input wire [2:0] roundingMode,
    output wire invalidExc,
    output wire out_isNaN, out_isInf, out_isZero, out_sign,
    output wire signed [12:0] out_sExp,
    output wire [55:0] out_sig
);
    localparam int sigWidth = 53;
    localparam int prodWidth = 106;
    localparam int sigSumWidth = 162;

    // MSB-first priority tree: 55 real leaves and 9 absent padding leaves.
    // All-zero input must return 55, not the padded width of 64.
    function automatic logic [5:0] leading_zeros55(input logic [54:0] value);
        logic [127:1] present;
        logic [5:0] first [1:127];
        begin
            for (int leaf = 0; leaf < 64; leaf++) begin
                if (leaf < 55) present[64 + leaf] = value[54 - leaf];
                else present[64 + leaf] = 1'b0;
                first[64 + leaf] = 6'(leaf);
            end
            for (int node = 63; node > 0; node--) begin
                present[node] = present[2 * node] | present[2 * node + 1];
                first[node] = present[2 * node] ? first[2 * node] : first[2 * node + 1];
            end
            leading_zeros55 = present[1] ? first[1] : 6'd55;
        end
    endfunction

    wire specialCase = intermed_compactState[5];
    assign invalidExc = specialCase && intermed_compactState[4];
    assign out_isNaN = specialCase && intermed_compactState[3];
    assign out_isInf = specialCase && intermed_compactState[2];
    wire notNaN_addZeros = specialCase && intermed_compactState[1];
    wire signProd = intermed_compactState[4];
    wire doSubMags = intermed_compactState[3];
    wire CIsDominant = intermed_compactState[2];
    wire bit0AlignedSigC = intermed_compactState[1];
    wire special_signOut = intermed_compactState[0];
`ifdef HardFloat_propagateNaNPayloads
    wire [(sigWidth - 2):0] fractNaN = intermed_highAlignedSigC;
`endif
    wire opSignC = signProd ^ doSubMags;
    wire [(sigWidth + 1):0] incHighAlignedSigC = intermed_highAlignedSigC + 1;
    wire [(sigSumWidth - 1):0] sigSum =
        {mulAddResult[prodWidth] ? incHighAlignedSigC : intermed_highAlignedSigC,
         mulAddResult[(prodWidth - 1):0], bit0AlignedSigC};
    wire roundingMode_min = (roundingMode == 3'b010);
    wire CDom_sign = opSignC;
    wire signed [12:0] CDom_sExp = intermed_sExp - doSubMags;
    wire [(sigWidth*2 + 1):0] CDom_absSigSum =
        doSubMags ? ~sigSum[(sigSumWidth - 1):(sigWidth + 1)]
            : {1'b0, intermed_highAlignedSigC[(sigWidth + 1):sigWidth],
                   sigSum[(sigSumWidth - 3):(sigWidth + 2)]};
    wire CDom_absSigSumExtra =
        doSubMags ? !(&sigSum[sigWidth:1]) : |sigSum[(sigWidth + 1):1];
    wire [(sigWidth + 4):0] CDom_mainSig =
        (CDom_absSigSum << intermed_CDom_CAlignDist) >> (sigWidth - 3);
    wire [((sigWidth | 3) - 1):0] CDom_grainAlignedLowSig =
        CDom_absSigSum[(sigWidth - 1):0] << (~sigWidth & 3);
    wire [sigWidth/4:0] CDom_reduced4LowSig;
    compressBy4 #(sigWidth | 3) compress_CDom (
        CDom_grainAlignedLowSig, CDom_reduced4LowSig);
    wire [(sigWidth/4 - 1):0] CDom_sigExtraMask;
    lowMaskLoHi #(4, 0, sigWidth/4) mask_CDom (
        intermed_CDom_CAlignDist[5:2], CDom_sigExtraMask);
    wire CDom_reduced4SigExtra = |(CDom_reduced4LowSig & CDom_sigExtraMask);
    wire [(sigWidth + 2):0] CDom_sig =
        {CDom_mainSig >> 3,
         (|CDom_mainSig[2:0]) || CDom_reduced4SigExtra || CDom_absSigSumExtra};

    wire notCDom_signSigSum = sigSum[prodWidth + 3];
    // Exact modular x + doSubMags. Parallel prefix reductions avoid making
    // every upper magnitude bit wait for a serial increment carry chain.
    wire [(prodWidth + 2):0] incrementedSigSum;
    assign incrementedSigSum[0] = sigSum[0] ^ doSubMags;
    for (genvar bit_idx = 1; bit_idx <= prodWidth + 2; bit_idx++) begin : g_increment
        assign incrementedSigSum[bit_idx] = sigSum[bit_idx]
            ^ (doSubMags & (&sigSum[bit_idx-1:0]));
    end
    wire [(prodWidth + 2):0] notCDom_absSigSum =
        notCDom_signSigSum ? ~sigSum[(prodWidth + 2):0] : incrementedSigSum;
    wire [(prodWidth + 2)/2:0] notCDom_reduced2AbsSigSum;
    compressBy2 #(prodWidth + 3) compress_notCDom (
        notCDom_absSigSum, notCDom_reduced2AbsSigSum);
    wire [5:0] notCDom_normDistReduced2 = leading_zeros55(notCDom_reduced2AbsSigSum);
    wire [6:0] notCDom_nearNormDist = notCDom_normDistReduced2 << 1;
    wire signed [12:0] notCDom_sExp = intermed_sExp - notCDom_nearNormDist;
    wire [(sigWidth + 4):0] notCDom_mainSig =
        ({1'b0, notCDom_absSigSum} << notCDom_nearNormDist) >> (sigWidth - 1);
    wire [(((sigWidth/2 + 1) | 1) - 1):0] CDom_grainAlignedLowReduced2Sig =
        notCDom_reduced2AbsSigSum[sigWidth/2:0] << ((sigWidth/2) & 1);
    wire [(sigWidth + 2)/4:0] notCDom_reduced4AbsSigSum;
    compressBy2 #((sigWidth/2 + 1) | 1) compress_notCDom_low (
        CDom_grainAlignedLowReduced2Sig, notCDom_reduced4AbsSigSum);
    wire [((sigWidth + 2)/4 - 1):0] notCDom_sigExtraMask;
    lowMaskLoHi #(5, 0, (sigWidth + 2)/4) mask_notCDom (
        notCDom_normDistReduced2[5:1], notCDom_sigExtraMask);
    wire notCDom_reduced4SigExtra = |(notCDom_reduced4AbsSigSum & notCDom_sigExtraMask);
    wire [(sigWidth + 2):0] notCDom_sig =
        {notCDom_mainSig >> 3,
         (|notCDom_mainSig[2:0]) || notCDom_reduced4SigExtra};
    wire notCDom_completeCancellation = (notCDom_sig[(sigWidth + 2):(sigWidth + 1)] == 0);
    wire notCDom_sign = notCDom_completeCancellation ? roundingMode_min
        : signProd ^ notCDom_signSigSum;
    assign out_isZero = notNaN_addZeros || (!CIsDominant && notCDom_completeCancellation);
    assign out_sign = (specialCase && special_signOut)
        || (!specialCase && CIsDominant && CDom_sign)
        || (!specialCase && !CIsDominant && notCDom_sign);
    assign out_sExp = CIsDominant ? CDom_sExp : notCDom_sExp;
`ifdef HardFloat_propagateNaNPayloads
    assign out_sig = out_isNaN ? {1'b1, fractNaN, 2'b00}
        : CIsDominant ? CDom_sig : notCDom_sig;
`else
    assign out_sig = CIsDominant ? CDom_sig : notCDom_sig;
`endif
endmodule

// Binary64 specialization of Berkeley HardFloat's roundAnyRawFNToRecFN,
// configured exactly as roundRawFNToRecFN #(11,53,0): input precision 55,
// output precision 53. Only lowMask_roundMask is replaced by its exact
// unsigned threshold comparisons; all rounding and exception formulas remain.
// Derived from third_party/hardfloat/source/HardFloat_rawFN.v, Release 1.
//
// Copyright 2019 The Regents of the University of California. All rights
// reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions, and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions, and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the University nor the names of its contributors may
//    be used to endorse or promote products derived from this software without
//    specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE REGENTS AND CONTRIBUTORS "AS IS", AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE, ARE
// DISCLAIMED. IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
module CommonFp64FmaRound (
    input wire control,
    input wire invalidExc,
    input wire infiniteExc,
    input wire in_isNaN,
    input wire in_isInf,
    input wire in_isZero,
    input wire in_sign,
    input wire signed [12:0] in_sExp,
    input wire [55:0] in_sig,
    input wire [2:0] roundingMode,
    output wire [64:0] out,
    output wire [4:0] exceptionFlags
);
    localparam int inExpWidth = 11;
    localparam int inSigWidth = 55;
    localparam int outExpWidth = 11;
    localparam int outSigWidth = 53;
    localparam int options = 0;
    // Literal values from the vendored RISC-V specialization avoid adding
    // include-path requirements to the existing bundled core file lists.
    localparam logic [51:0] defaultNaNFract = {1'b1, 51'b0};

    localparam sigMSBitAlwaysZero =
        ((options & 1) != 0);
    localparam effectiveInSigWidth =
        sigMSBitAlwaysZero ? inSigWidth : inSigWidth + 1;
    localparam neverUnderflows =
        ((options
              & (4 | 2))
             != 0)
            || (inExpWidth < outExpWidth);
    localparam neverOverflows =
        ((options & 8) != 0)
            || (inExpWidth < outExpWidth);
    localparam adjustedExpWidth =
          (inExpWidth < outExpWidth) ? outExpWidth + 1
        : (inExpWidth == outExpWidth) ? inExpWidth + 2
        : inExpWidth + 3;
    localparam outNaNExp = 7<<(outExpWidth - 2);
    localparam outInfExp = 6<<(outExpWidth - 2);
    localparam outMaxFiniteExp = outInfExp - 1;
    localparam outMinNormExp = (1<<(outExpWidth - 1)) + 2;
    localparam outMinNonzeroExp = outMinNormExp - outSigWidth + 1;

    wire roundingMode_near_even   = (roundingMode == 3'b000);
    wire roundingMode_minMag      = (roundingMode == 3'b001);
    wire roundingMode_min         = (roundingMode == 3'b010);
    wire roundingMode_max         = (roundingMode == 3'b011);
    wire roundingMode_near_maxMag = (roundingMode == 3'b100);
    wire roundingMode_odd         = (roundingMode == 3'b110);
    wire roundMagUp =
        (roundingMode_min && in_sign) || (roundingMode_max && !in_sign);
    wire isNaNOut = invalidExc || (!infiniteExc && in_isNaN);
`ifdef HardFloat_propagateNaNPayloads
    wire propagateNaNPayload = isNaNOut;
`else
    wire propagateNaNPayload = 0;
`endif
    wire signed [(adjustedExpWidth - 1):0] sAdjustedExp =
        in_sExp + ((1<<outExpWidth) - (1<<inExpWidth));
    wire [(outSigWidth + 2):0] adjustedSig;
    generate
        if (inSigWidth <= outSigWidth + 2) begin
            assign adjustedSig = in_sig<<(outSigWidth - inSigWidth + 2);
        end else begin
            assign adjustedSig =
                {in_sig[inSigWidth:(inSigWidth - outSigWidth - 1)],
                 |in_sig[(inSigWidth - outSigWidth - 2):0]};
        end
    endgenerate
    wire doShiftSigDown1 =
        sigMSBitAlwaysZero ? 0 : adjustedSig[outSigWidth + 2];
    wire [outExpWidth:0] common_expOut;
    wire [(outSigWidth - 2):0] common_fractOut;
    wire common_overflow, common_totalUnderflow, common_underflow;
    wire common_inexact;
    generate
        if (
            neverOverflows && neverUnderflows
                && (effectiveInSigWidth <= outSigWidth)
        ) begin
            assign common_expOut = sAdjustedExp + doShiftSigDown1;
            assign common_fractOut =
                doShiftSigDown1 ? adjustedSig>>3 : adjustedSig>>2;
            assign common_overflow       = 0;
            assign common_totalUnderflow = 0;
            assign common_underflow      = 0;
            assign common_inexact        = 0;
        end else begin
            wire [(outSigWidth + 2):0] roundMask;
            if (neverUnderflows) begin
                assign roundMask = {doShiftSigDown1, 2'b11};
            end else begin
                wire [outSigWidth:0] roundMask_main;
                wire [11:0] roundMask_index = sAdjustedExp[11:0]
                    | {propagateNaNPayload, 11'b0};
                // lowMaskLoHi #(12,972,1026): bit i is one exactly when
                // the unsigned index is below 1026-i, for every 12-bit index.
                for (genvar mask_bit = 0; mask_bit <= outSigWidth; mask_bit++) begin : g_round_mask
                    assign roundMask_main[mask_bit] =
                        $unsigned(roundMask_index) < 12'(outMinNormExp - mask_bit);
                end
                assign roundMask = {roundMask_main | doShiftSigDown1, 2'b11};
            end
            wire [(outSigWidth + 2):0] shiftedRoundMask = roundMask>>1;
            wire [(outSigWidth + 2):0] roundPosMask =
                ~shiftedRoundMask & roundMask;
            wire roundPosBit =
                (|(adjustedSig[(outSigWidth + 2):3]
                       & roundPosMask[(outSigWidth + 2):3]))
                    || ((|(adjustedSig[2:0] & roundPosMask[2:0]))
                            && !propagateNaNPayload);
            wire anyRoundExtra =
                (|(adjustedSig[(outSigWidth + 2):3]
                       & shiftedRoundMask[(outSigWidth + 2):3]))
                    || ((|(adjustedSig[2:0] & shiftedRoundMask[2:0]))
                            && !propagateNaNPayload);
            wire anyRound = roundPosBit || anyRoundExtra;
            wire roundIncr =
                ((roundingMode_near_even || roundingMode_near_maxMag)
                     && roundPosBit)
                    || (roundMagUp && anyRound);
            wire [(outSigWidth + 1):0] roundedSig =
                roundIncr
                    ? (((adjustedSig | roundMask)>>2) + 1)
                          & ~(roundingMode_near_even && roundPosBit
                                  && !anyRoundExtra
                                  ? roundMask>>1 : 0)
                    : (adjustedSig & ~roundMask)>>2
                          | (roundingMode_odd && anyRound
                                 ? roundPosMask>>1 : 0);
            wire signed [adjustedExpWidth:0] sExtAdjustedExp = sAdjustedExp;
            wire signed [adjustedExpWidth:0] sRoundedExp =
                sExtAdjustedExp + (roundedSig>>outSigWidth);
            assign common_expOut = sRoundedExp;
            assign common_fractOut =
                doShiftSigDown1 ? roundedSig>>1 : roundedSig;
            assign common_overflow =
                neverOverflows ? 0 : (sRoundedExp>>>(outExpWidth - 1) >= 3);
            assign common_totalUnderflow =
                neverUnderflows ? 0 : (sRoundedExp < outMinNonzeroExp);
            wire unboundedRange_roundPosBit =
                doShiftSigDown1 ? adjustedSig[2] : adjustedSig[1];
            wire unboundedRange_anyRound =
                (doShiftSigDown1 && adjustedSig[2]) || (|adjustedSig[1:0]);
            wire unboundedRange_roundIncr =
                ((roundingMode_near_even || roundingMode_near_maxMag)
                     && unboundedRange_roundPosBit)
                    || (roundMagUp && unboundedRange_anyRound);
            wire roundCarry =
                doShiftSigDown1
                    ? roundedSig[outSigWidth + 1] : roundedSig[outSigWidth];
            assign common_underflow =
                neverUnderflows ? 0
                    : common_totalUnderflow
                          || (anyRound && (sAdjustedExp>>>outExpWidth <= 0)
                                  && (doShiftSigDown1
                                          ? roundMask[3] : roundMask[2])
                                  && !(((control
                                           & 1'b1)
                                            != 0)
                                           && !(doShiftSigDown1 ? roundMask[4]
                                                    : roundMask[3])
                                           && roundCarry && roundPosBit
                                           && unboundedRange_roundIncr));
            assign common_inexact = common_totalUnderflow || anyRound;
        end
    endgenerate
    wire notNaN_isSpecialInfOut = infiniteExc || in_isInf;
    wire commonCase = !isNaNOut && !notNaN_isSpecialInfOut && !in_isZero;
    wire overflow  = commonCase && common_overflow;
    wire underflow = commonCase && common_underflow;
    wire inexact = overflow || (commonCase && common_inexact);
    wire overflow_roundMagUp =
        roundingMode_near_even || roundingMode_near_maxMag || roundMagUp;
    wire pegMinNonzeroMagOut =
        commonCase && common_totalUnderflow
            && (roundMagUp || roundingMode_odd);
    wire pegMaxFiniteMagOut = overflow && !overflow_roundMagUp;
    wire notNaN_isInfOut =
        notNaN_isSpecialInfOut || (overflow && overflow_roundMagUp);
`ifdef HardFloat_propagateNaNPayloads
    wire signOut = in_sign;
`else
    wire signOut = isNaNOut ? 1'b0 : in_sign;
`endif
    wire [outExpWidth:0] expOut =
        (common_expOut
             & ~(in_isZero || common_totalUnderflow ? 7<<(outExpWidth - 2) : 0)
             & ~(pegMinNonzeroMagOut               ? ~outMinNonzeroExp    : 0)
             & ~(pegMaxFiniteMagOut                ? 1<<(outExpWidth - 1) : 0)
             & ~(notNaN_isInfOut                   ? 1<<(outExpWidth - 2) : 0))
            | (pegMinNonzeroMagOut ? outMinNonzeroExp : 0)
            | (pegMaxFiniteMagOut  ? outMaxFiniteExp  : 0)
            | (notNaN_isInfOut     ? outInfExp        : 0)
            | (isNaNOut            ? outNaNExp        : 0);
`ifdef HardFloat_propagateNaNPayloads
    wire [(outSigWidth - 2):0] fractOut =
        {isNaNOut
             || (!in_isZero && !common_totalUnderflow
                     && common_fractOut[outSigWidth - 2]),
         isNaNOut || (!in_isZero && !common_totalUnderflow)
             ? common_fractOut[(outSigWidth - 3):0] : 1'b0}
            | {(outSigWidth - 1){pegMaxFiniteMagOut}};
`else
    wire [(outSigWidth - 2):0] fractOut =
          (isNaNOut ? defaultNaNFract : 0)
        | (!in_isZero && !common_totalUnderflow
               ? common_fractOut & defaultNaNFract : 0)
        | (!isNaNOut && !in_isZero && !common_totalUnderflow
               ? common_fractOut & ~defaultNaNFract
               : 0)
        | {(outSigWidth - 1){pegMaxFiniteMagOut}};
`endif
    assign out = {signOut, expOut, fractOut};
    assign exceptionFlags =
        {invalidExc, infiniteExc, overflow, underflow, inexact};
endmodule
