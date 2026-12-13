// Copyright 2026 Ryota Shioya and Toru Koizumi
// SPDX-License-Identifier: Apache-2.0

// Vendored from https://github.com/shioyadan/hard-arith at commit
// 0ac3d9cbafd6634bba1ef896b0a9d0960c74d8b4 (fp32_exp/fp32_exp.sv). The upstream comments are in
// Japanese; here they are translated into English. The logic is token-identical to upstream
// (tests/assumption1/test_hard_arith_vendor.py); see third_party/hard-arith/PROVENANCE.md.
// Upstream lints with --Wno-DECLFILENAME --Wno-UNUSEDSIGNAL; the two lint-control comments below
// keep that setting local to this file.
/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */

// Combinational circuit for the natural exponential e^x of an IEEE 754 binary32 value.
// * Rounding: faithful rounding (returns one of the two binary32 values that bracket the
//   infinitely precise value)
// * Monotonicity: guaranteed (the function is monotonically non-decreasing over non-NaN inputs)
// * Accuracy: normal < 0.971 ULP, subnormal < 1.0 ULP (from a check of all 2^32 inputs)
// Exception flags, NaN payloads and a dynamic rounding-mode input are not supported.
// expf(NaN) returns the canonical qNaN.
// Outline of the algorithm:
// 1. find q, j, r such that x = (q + j/64) ln2 + r, and
// 2. compute e^x = 2^q * (Table[j] + Coeff[j] * (r + r^2/2))
module FP32Exp(x, result);
    input  wire[31:0] x;
    output wire[31:0] result;

    localparam logic[31:0] zero = 32'h00000000;
    localparam logic[31:0] one  = 32'h3f800000;
    localparam logic[31:0] inf  = 32'h7f800000;
    localparam logic[31:0] qnan = 32'h7fc00000;

    // The table values were chosen so that the errors of the final result are balanced between
    // positive and negative as far as possible. The corrections are positive overall because they
    // offset the downward bias of the approximating polynomial and of the truncated products, and
    // because the table already includes the addition for the final round-to-nearest. On most
    // paths the included final-rounding term amounts to +4.
    // The rows below depart from the error balance in favour of faithfulness, monotonicity or a
    // simpler circuit.
    // * j =  0 : the balanced values are +5.00 for r >= 0 and +3.00 for r < 0 (there the exponent of
    //   e^x is one smaller and the included rounding term becomes +2), but +4.00 was chosen because
    //   it balances the whole range without a case split.
    // * j =  1 : the balanced value is +4.38, but +5.38 was chosen because it removes a
    //   non-monotonicity at the table boundary.
    // * j =  5 : the balanced value is +4.29, but +5.29 was chosen because it repairs faithfulness
    //   violations at 3 inputs.
    // * j =  9 : the balanced value is +5.14, but +4.14 was chosen because it keeps Coeff from
    //   crossing an RNE boundary, which would complicate its computation.
    // * j = 13 : the balanced value is +4.53, but +5.53 was chosen because it removes a
    //   non-monotonicity at the table boundary.
    // * j = 53 : the balanced value is +5.41, but +6.41 was chosen because it repairs faithfulness
    //   violations at 2 inputs.
    // * j = 60 : the balanced value is +5.34, but +6.34 was chosen because it repairs the
    //   faithfulness violation at x = 0x1.5ff81ap+6.
    // * j = 63 : regardless of balance, +6.60 violates faithfulness at 6 inputs with x < 0 and +5.60
    //   at 16 inputs with x > 0. A separate case split on the sign of x is therefore needed.
    localparam logic [26:0] exp2_table_q26 [0:63] = '{
        27'h4000004, // 2^( 0/64)*2^26 + 4.00
        27'h40b2695, // 2^( 1/64)*2^26 + 5.38
        27'h4166c3a, // 2^( 2/64)*2^26 + 5.23
        27'h421d14b, // 2^( 3/64)*2^26 + 4.89
        27'h42d5620, // 2^( 4/64)*2^26 + 4.76
        27'h438fb12, // 2^( 5/64)*2^26 + 5.29
        27'h444c079, // 2^( 6/64)*2^26 + 4.98
        27'h450a6b0, // 2^( 7/64)*2^26 + 4.33
        27'h45cae14, // 2^( 8/64)*2^26 + 4.88
        27'h468d6ff, // 2^( 9/64)*2^26 + 4.14
        27'h47521d1, // 2^(10/64)*2^26 + 4.65
        27'h4818ee7, // 2^(11/64)*2^26 + 4.90
        27'h48e1ea0, // 2^(12/64)*2^26 + 4.39
        27'h49ad15f, // 2^(13/64)*2^26 + 5.53
        27'h4a7a782, // 2^(14/64)*2^26 + 4.72
        27'h4b4a16f, // 2^(15/64)*2^26 + 5.28
        27'h4c1bf87, // 2^(16/64)*2^26 + 4.45
        27'h4cf0231, // 2^(17/64)*2^26 + 4.40
        27'h4dc69d3, // 2^(18/64)*2^26 + 5.19
        27'h4e9f6d2, // 2^(19/64)*2^26 + 4.78
        27'h4f7a998, // 2^(20/64)*2^26 + 4.98
        27'h505828d, // 2^(21/64)*2^26 + 4.51
        27'h513821d, // 2^(22/64)*2^26 + 4.90
        27'h521a8b3, // 2^(23/64)*2^26 + 5.56
        27'h52ff6bb, // 2^(24/64)*2^26 + 5.70
        27'h53e6ca3, // 2^(25/64)*2^26 + 5.35
        27'h54d0adb, // 2^(26/64)*2^26 + 5.35
        27'h55bd1d3, // 2^(27/64)*2^26 + 5.32
        27'h56ac1fc, // 2^(28/64)*2^26 + 4.68
        27'h579dbca, // 2^(29/64)*2^26 + 4.58
        27'h5891fb1, // 2^(30/64)*2^26 + 4.94
        27'h5988e25, // 2^(31/64)*2^26 + 4.42
        27'h5a8279f, // 2^(32/64)*2^26 + 5.38
        27'h5b7ec95, // 2^(33/64)*2^26 + 5.90
        27'h5c7dd7f, // 2^(34/64)*2^26 + 4.77
        27'h5d7fadb, // 2^(35/64)*2^26 + 5.44
        27'h5e84522, // 2^(36/64)*2^26 + 5.02
        27'h5f8bcd3, // 2^(37/64)*2^26 + 5.30
        27'h609626c, // 2^(38/64)*2^26 + 5.67
        27'h61a366c, // 2^(39/64)*2^26 + 5.18
        27'h62b3956, // 2^(40/64)*2^26 + 5.46
        27'h63c6bab, // 2^(41/64)*2^26 + 4.73
        27'h64dcdf1, // 2^(42/64)*2^26 + 4.80
        27'h65f60ae, // 2^(43/64)*2^26 + 6.03
        27'h6712466, // 2^(44/64)*2^26 + 5.34
        27'h68319a4, // 2^(45/64)*2^26 + 5.16
        27'h69540f2, // 2^(46/64)*2^26 + 5.44
        27'h6a79adb, // 2^(47/64)*2^26 + 5.63
        27'h6ba27ec, // 2^(48/64)*2^26 + 5.66
        27'h6cce8b4, // 2^(49/64)*2^26 + 5.92
        27'h6dfddc2, // 2^(50/64)*2^26 + 5.25
        27'h6f307a9, // 2^(51/64)*2^26 + 4.93
        27'h70666fd, // 2^(52/64)*2^26 + 5.62
        27'h719fc52, // 2^(53/64)*2^26 + 6.41
        27'h72dc83d, // 2^(54/64)*2^26 + 5.77
        27'h741cb58, // 2^(55/64)*2^26 + 5.49
        27'h756063d, // 2^(56/64)*2^26 + 5.75
        27'h76a7986, // 2^(57/64)*2^26 + 5.04
        27'h77f25d3, // 2^(58/64)*2^26 + 6.13
        27'h7940bbf, // 2^(59/64)*2^26 + 5.11
        27'h7a92bef, // 2^(60/64)*2^26 + 6.34
        27'h7be8701, // 2^(61/64)*2^26 + 5.40
        27'h7d41d9c, // 2^(62/64)*2^26 + 5.14
        27'h7e9f067  // 2^(63/64)*2^26 + 6.60
    };

    // Extra information needed to derive the coefficients of the first-order and higher terms from
    // the table values by a semi-regular computation.
    localparam logic[63:0] coefficient_up_mask   = 64'h7e9d67157815e428;
    localparam logic[63:0] coefficient_bit5_mask = 64'h82f64e5e3b0d227c;

    // Input decomposition
    wire       x_sign = x[31];
    wire [7:0] x_expo = x[30:23];
    wire[22:0] x_mant = x[22:0];
    wire[23:0] x_sig  = { 1'b1, x_mant };
    wire       in_range = x_expo >= 8'd102 & x_expo < 8'd134;

    // To find q, j, r with x = (q + j/64) ln2 + r, compute n = round(x * 64/ln2) and take
    // q = floor(n/64), j = n mod 64.
    // In practice the r of strictly smallest magnitude need not be chosen near |r| ~ ln2/128, so n
    // may differ from the exact nearest integer. The argument reduction therefore uses a small
    // multiplier with low-order bits removed from both the x_sig and the inv_ln2_64 operands.
    // Simply truncating the low 6 bits of x_sig would bias the result too much, so midpoint
    // quantization is used: the dropped bits are represented by 6'b100000, the middle of the
    // interval.
    localparam logic[14:0] inv_ln2_64_q8 = 15'h5c55; // 64/ln2 = 0x5c.551d9...p+0
    wire[33:0] index_product   = { x_sig[23:6], 1'b1 } * inv_ln2_64_q8;
    wire [4:0] reduction_shift = 5'd5 - x_expo[4:0]; // equals 133 - x_expo when in_range
    wire[14:0] index_window    = index_product[33:19] >> reduction_shift;
    wire[13:0] n_abs           = index_window[14:1] + { 13'b0, index_window[0] }; // round half up
    wire signed[14:0] n        = x_sign ? -$signed({ 1'b0, n_abs }) : $signed({ 1'b0, n_abs });
    wire signed [8:0] q        = n[14:6];
    wire        [5:0] j        = n[5:0];

    // Compute s = |x| - n_abs*ln2/64 in signed Q28 (computed to one extra low-order bit, which is
    // then dropped). Two non-obvious optimizations keep the circuit small:
    //
    // 1. Trim the bottom of the multiplier. A plain multiplication by ln2/64 would need the Q35
    // constant 0x162e42ff for accuracy, because the error of this constant is multiplied by n_abs
    // and reaches the final result. Here the multiplication is treated as one by 0x162e4300 - 0x1
    // (a partial radix-2 Booth encoding), and an approximate multiplier that does not compute the
    // low 6 bits is used. The omitted 6 bits come from a negative partial product, so this is an
    // approximation rather than plain bit truncation, and synthesis cannot drop that term by
    // itself. In a preliminary Yosys evaluation this approximation made the circuit smaller.
    //
    // 2. Trim the top of the multiplier as well. By the choice of n_abs the high-order bits always
    // cancel, so the Q29 residual S before the drop fits in 23 signed bits. It would therefore
    // suffice to compute modulo 2^23; this design goes further, computes modulo 2^22 and then
    // recovers the sign bit of S from the rounding direction of n_abs (the guard bit). Because the
    // low-order bits of x * 64/ln2 were omitted, that sign can disagree with the guard bit itself
    // and cannot be recovered trivially, but the following properties make it decidable from the
    // top 2 bits modulo 2^22:
    // * S is at least about -ln2/128 * 2^29 > -3*2^20,
    //   so for S < 0 the top 2 bits modulo 2^22 are never 00;
    // * conversely, for S >= 0 with the guard bit 1, S < 2^20,
    //   so the top 2 bits modulo 2^22 are always 00.
    localparam logic[20:0] ln2_by_64_q27 = 21'h162e43; // ln2/64 = 0x1.62e42fefa...p-7
    wire[35:0] x_q29           = { x_sig, 12'b0 } >> reduction_shift;
    wire[19:0] ln2_product_q27 = n_abs * ln2_by_64_q27[19:0];
    wire[21:0] s_low           = x_q29[21:0] + { 14'b0, n_abs[13:6] } - { ln2_product_q27, 2'b0 };
    wire       s_sign          = index_window[0] & (s_low[21:20] != 2'b00);
    wire signed[21:0] s        = { s_sign, s_low[21:1] };
    // Without the approximate multiplication by ln2_by_64_q35, the code would be:
    // localparam logic[28:0] ln2_by_64_q35 = 29'h162e42ff; // ln2/64 = 0x1.62e42fefa...p-7
    // wire[35:0] x_q29            = { x_sig, 12'b0 } >> reduction_shift;
    // wire[28:0] ln2_product_q35  = n_abs * ln2_by_64_q35;
    // wire signed[22:0] s_q29     = x_q29[22:0] - ln2_product_q35[28:6];
    // wire signed[21:0] s         = s_q29[22:1];

    // Approximate exp(r)-1 by r+r^2/2 in signed Q27 (computed to one extra low-order bit, which is
    // then dropped). r is s when x is positive and -s when x is negative.
    // Two's-complement negation is expensive, so the cheaper one's complement is used instead (in
    // two places).
    // With a 14-bit squarer input, polynomial is monotonically non-decreasing in x over each whole
    // (q, j) interval. Widening this multiplier, however, has a non-negligible area cost. If
    // monotonicity may be given up, faithfulness still holds with the current table and
    // coefficients when the squarer input is reduced to 11 bits.
    wire       [13:0] square_operand = s[21] ? ~s[20:7] : s[20:7];
    wire       [27:0] square_product = square_operand * square_operand;
    wire signed[21:0] linear_r_q28   = x_sign ? ~s[21:0] : s[21:0];
    wire signed[21:0] polynomial_q28 = linear_r_q28 + $signed({ 9'b0, square_product[27:15] });
    wire signed[20:0] polynomial     = polynomial_q28[21:1];

    // Generation of Table[j]. Faithfulness is kept by a correction that depends on the sign of x,
    // applied only for j = 63.
    wire       table_lsb_down  = x_sign & (j == 6'd63);
    wire[26:0] table_q26       = { exp2_table_q26[j][26:1], exp2_table_q26[j][0] & ~table_lsb_down };

    // Generation of Coeff[j]. The coefficient adjustment is meant to compensate the truncation
    // error of r^3/6 through the first-order term. It needs to be about Table[j]/2^9 * 0x1.00005p+0
    // (note that the aggressive approximation of x * 64/ln2 allows |r| > ln2/128).
    // In practice an overall choice that keeps faithfulness was made: floor(Table[j]/2^9) + eps[j].
    // Faithfulness is reached by choosing eps[j] as 1 or 2 for each row; plain
    // RNE(Table[j]/2^9 + 1) is not faithful at j = 46 and j = 52. eps[j] is 0 for j = 4 to keep
    // monotonicity; with 1 the result would still be faithful.
    // The high-order bits of Coeff[j] equal the high-order bits of Table[j]; the low-order bits of
    // Coeff[j] come from the semi-regular computation above. In a preliminary Yosys evaluation,
    // this scheme, which stores only the seeds of the computation and uses a 5-bit adder, was
    // smaller than storing all low-order bits in a table or using a full-width adder.
    wire       coefficient_nonzero = j != 6'd4;
    wire       coefficient_up      = coefficient_up_mask[j];
    wire [1:0] coefficient_epsilon = { coefficient_up, coefficient_nonzero & ~coefficient_up };
    wire [4:0] coefficient_low     = table_q26[13:9] + { 3'b0, coefficient_epsilon };
    wire[17:0] coefficient         = { table_q26[26:15], coefficient_bit5_mask[j], coefficient_low };

    // Compute Table[j] + Coeff[j] * (r + r^2/2) in Q24 (computed to two extra low-order bits, which
    // are then dropped).
    wire signed[18:0] table_coefficient  = $signed({ 1'b0, coefficient });
    wire signed[38:0] correction_product = table_coefficient * polynomial; // u18 * s21 -> s39
    wire signed[20:0] correction         = correction_product[38:18];
    wire       [26:0] correction_wide    = { { 6{correction[20]} }, correction };
    wire       [26:0] exp_mant_q26       = table_q26 + correction_wide;
    wire       [24:0] exp_mant           = exp_mant_q26[26:2];

    // Normalization and final rounding. Normalization adjusts by at most 1 bit.
    // The computation so far is arranged so that rounding by truncation is sufficient.
    // The exponent of the final result is one smaller only when j = 0 and r < 0. Even then,
    // rounding can make the significand 1.0 and keep the exponent, so normalization looks at the
    // computed result.
    wire signed [8:0] result_expo = exp_mant[24] ? q : q - 9'sd1;
    wire[22:0] normal_mant        = exp_mant[24] ? exp_mant[23:1] : exp_mant[22:0];
    // result_expo is at least -185, so 6 bits suffice for the shift amount.
    wire[22:0] subnormal_mant     = { 1'b1, normal_mant[22:1] } >> 6'(-9'sd127 - result_expo);
    wire       result_is_normal   = result_expo >= -9'sd126;
    wire [7:0] biased_expo        = result_expo[7:0] + 8'd127;
    // For normal results the +0.5 of round-to-nearest is already in the table, so dropping the
    // low-order bits is enough. For subnormal results, truncating the bits shifted out on the right
    // is enough for faithfulness; this truncation, however, biases the final result toward
    // rounding down.
    wire[30:0] finite_payload = result_is_normal ? { biased_expo, normal_mant }
                                                 : { 8'b0, subnormal_mant };

    // Special values, out-of-range inputs, overflow and underflow
    wire       x_is_nan            = x_expo == 8'hff & x_mant != 0;
    wire       result_is_inf       = result_expo > 9'sd127;
    wire[31:0] in_range_result     = result_is_inf ? inf : { 1'b0, finite_payload };
    wire[31:0] limit_result        = x_sign ? zero : inf;
    wire[31:0] out_of_range_result = x_is_nan        ? qnan :
                                     x_expo < 8'd102 ? one : limit_result;

    assign result = in_range ? in_range_result : out_of_range_result;
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
