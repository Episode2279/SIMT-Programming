/* verilator lint_off DECLFILENAME */
// Architecture-neutral FP32 <-> signed/unsigned INT32 conversion. The same
// stage functions implement both the combinational compatibility adapter and
// the real four-stage pipeline; no ISA decode or architectural CSR lives here.
package Common_fp_convert_types;
    import Common_fp_types::*;
    typedef struct packed {
        logic to_fp, signed_int, sign;
        logic [2:0] rm;
        logic [31:0] magnitude;
        logic [23:0] significand;
        logic signed [10:0] exponent;
        logic [4:0] leading;
        logic nan, infinity, zero, overflow;
        logic [31:0] whole;
        logic guard_bit, round_bit, sticky_bit;
    } convert_stage_t;
    typedef struct packed {
        logic [4:0] flags;
        logic [31:0] value;
    } convert_result_t;

    function automatic convert_stage_t decode(
        input logic [31:0] value, input logic to_fp, signed_int,
        input logic [2:0] rm
    );
        convert_stage_t s;
        s = '0;
        s.to_fp = to_fp;
        s.signed_int = signed_int;
        s.rm = rm;
        s.sign = value[31] && (!to_fp || signed_int);
        if (to_fp) begin
            s.magnitude = s.sign ? (~value + 32'd1) : value;
            s.zero = value == 0;
        end else begin
            s.significand = {(|value[30:23]), value[22:0]};
            s.exponent = (value[30:23] == 0) ? -11'sd126
                : (11'({3'b0, value[30:23]}) - 11'sd127);
            s.nan = (&value[30:23]) && (|value[22:0]);
            s.infinity = (&value[30:23]) && !(|value[22:0]);
            s.zero = !(|value[30:0]);
        end
        return s;
    endfunction

    function automatic convert_stage_t normalize(input convert_stage_t a);
        convert_stage_t s;
        logic [31:0] v;
        logic [4:0] lead;
        s = a;
        v = a.magnitude;
        lead = 0;
        // Balanced priority selection, not a 32-entry serial priority chain.
        if (|v[31:16]) begin lead += 5'd16; v >>= 16; end
        if (|v[15:8]) begin lead += 5'd8; v >>= 8; end
        if (|v[7:4]) begin lead += 5'd4; v >>= 4; end
        if (|v[3:2]) begin lead += 5'd2; v >>= 2; end
        if (v[1]) lead += 5'd1;
        s.leading = lead;
        if (a.to_fp) s.exponent = 11'd127 + 11'(lead);
        else s.overflow = a.exponent > 11'sd31;
        return s;
    endfunction

    function automatic convert_stage_t align(input convert_stage_t a);
        convert_stage_t s;
        int unsigned shift;
        logic [31:0] source;
        s = a;
        shift = 0;
        source = a.to_fp ? a.magnitude : {8'b0, a.significand};
        s.whole = 0;
        s.guard_bit = 0;
        s.round_bit = 0;
        s.sticky_bit = 0;
        if (a.to_fp) begin
            if (a.leading <= 23) s.whole = source << (5'd23 - a.leading);
            else shift = int'(a.leading) - 23;
        end else if (!a.zero && !a.nan && !a.infinity && !a.overflow) begin
            if (a.exponent < -11'sd1) s.sticky_bit = 1;
            else if (a.exponent == -11'sd1) begin
                s.guard_bit = 1;
                s.round_bit = a.significand[22];
                s.sticky_bit = |a.significand[21:0];
            end else if (a.exponent >= 11'sd23) begin
                s.whole = source << (a.exponent - 11'sd23);
            end else shift = 23 - int'(a.exponent);
        end
        if (shift != 0) begin
            s.whole = source >> shift;
            s.guard_bit = source[shift - 1];
            if (shift > 1) s.round_bit = source[shift - 2];
            for (int bit_index = 0; bit_index < 32; bit_index++) begin
                if (bit_index + 2 < shift) s.sticky_bit |= source[bit_index];
            end
        end
        return s;
    endfunction

    function automatic convert_result_t finish(input convert_stage_t a);
        convert_result_t r;
        logic increment, inexact, invalid;
        logic [32:0] rounded;
        logic [24:0] fp_rounded;
        logic [7:0] exponent;
        logic [32:0] limit;
        r = '0;
        inexact = a.guard_bit || a.round_bit || a.sticky_bit;
        increment = fp_round_increment(a.rm, a.sign, a.whole[0],
            a.guard_bit, a.round_bit, a.sticky_bit);
        rounded = {1'b0, a.whole} + 33'(increment);
        fp_rounded = {1'b0, a.whole[23:0]} + 25'(increment);
        exponent = a.exponent[7:0];
        invalid = 0;
        limit = a.signed_int ? (a.sign ? 33'h080000000 : 33'h07fffffff)
                            : 33'h0ffffffff;
        if (a.to_fp) begin
            if (!a.zero) begin
                if (fp_rounded[24]) begin
                    fp_rounded >>= 1;
                    exponent += 8'd1;
                end
                r.value = {a.sign, exponent, fp_rounded[22:0]};
                r.flags[FP_FFLAG_NX] = inexact;
            end
        end else begin
            invalid = a.nan || a.infinity || a.overflow || (rounded > limit) ||
                (!a.signed_int && a.sign && (rounded != 0));
            if (invalid) begin
                if (a.signed_int) r.value = (!a.nan && a.sign)
                    ? 32'h80000000 : 32'h7fffffff;
                else r.value = (!a.nan && a.sign) ? 32'b0 : 32'hffffffff;
            end else r.value = a.sign ? (~rounded[31:0] + 32'd1) : rounded[31:0];
            r.flags[FP_FFLAG_NV] = invalid;
            r.flags[FP_FFLAG_NX] = inexact && !invalid;
        end
        return r;
    endfunction
endpackage

module Common_fpConvert (
    input logic [31:0] i_value,
    input logic i_to_fp, i_signed,
    input logic [2:0] i_rm,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);
    import Common_fp_convert_types::*;
    convert_result_t result;
    assign result = finish(align(normalize(decode(i_value, i_to_fp, i_signed, i_rm))));
    assign o_result = result.value;
    assign o_fflags = result.flags;
endmodule

// Optional response alignment belongs outside the four arithmetic stages.
// It never duplicates the converter or disguises result delays as computation.
module Common_fpConvertAligned #(
    parameter int unsigned RESULT_STAGES = 4
) (
    input logic i_clk, i_rst, i_valid,
    input logic [31:0] i_value,
    input logic i_to_fp, i_signed,
    input logic [2:0] i_rm,
    output logic o_valid,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);
    logic raw_valid;
    logic [31:0] raw_result;
    logic [4:0] raw_flags;
    initial if (RESULT_STAGES < 4) $fatal(1, "FCVT cannot have fewer than four stages");
    Common_fpConvertPipe u_arithmetic (.i_clk(i_clk), .i_rst(i_rst),
        .i_valid(i_valid), .i_value(i_value), .i_to_fp(i_to_fp),
        .i_signed(i_signed), .i_rm(i_rm), .i_tag(1'b0), .o_tag(), .i_rsp_ready(1'b1),
        .o_valid(raw_valid), .o_result(raw_result), .o_fflags(raw_flags));
    generate if (RESULT_STAGES == 4) begin : g_direct
        assign o_valid = raw_valid;
        assign o_result = raw_result;
        assign o_fflags = raw_flags;
    end else begin : g_align
        localparam int N = RESULT_STAGES - 4;
        logic [N-1:0] valid_q;
        logic [36:0] payload_q [0:N-1];
        always_ff @(posedge i_clk or negedge i_rst) begin
            if (!i_rst) begin
                valid_q <= '0;
                for (int s = 0; s < N; s++) payload_q[s] <= '0;
            end else begin
                valid_q[0] <= raw_valid;
                payload_q[0] <= {raw_flags, raw_result};
                for (int s = 1; s < N; s++) begin
                    valid_q[s] <= valid_q[s-1];
                    payload_q[s] <= payload_q[s-1];
                end
            end
        end
        assign o_valid = valid_q[N-1];
        assign {o_fflags, o_result} = payload_q[N-1];
    end endgenerate
endmodule

module Common_fpConvertPipe #(
    parameter int unsigned TAG_W = 1
) (
    input logic i_clk, i_rst, i_valid,
    input logic [31:0] i_value,
    input logic i_to_fp, i_signed,
    input logic [2:0] i_rm,
    input logic [TAG_W-1:0] i_tag,
    input logic i_rsp_ready,
    output logic o_req_ready,
    output logic o_valid,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags,
    output logic [TAG_W-1:0] o_tag
);
    import Common_fp_convert_types::*;
    convert_stage_t decode_q, normalize_q, align_q;
    convert_result_t result_q;
    logic [3:0] valid_q;
    logic [3:0] advance;
    logic [TAG_W-1:0] tag_q [0:3];
    assign advance[3] = !valid_q[3] || i_rsp_ready;
    assign advance[2] = !valid_q[2] || advance[3];
    assign advance[1] = !valid_q[1] || advance[2];
    assign advance[0] = !valid_q[0] || advance[1];
    assign o_req_ready = advance[0];
    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            valid_q <= '0;
            decode_q <= '0;
            normalize_q <= '0;
            align_q <= '0;
            result_q <= '0;
            for (int stage = 0; stage < 4; stage++) tag_q[stage] <= '0;
        end else begin
            if (advance[0]) begin
                valid_q[0] <= i_valid;
                decode_q <= decode(i_value, i_to_fp, i_signed, i_rm);
                tag_q[0] <= i_tag;
            end
            if (advance[1]) begin
                valid_q[1] <= valid_q[0];
                normalize_q <= normalize(decode_q);
                tag_q[1] <= tag_q[0];
            end
            if (advance[2]) begin
                valid_q[2] <= valid_q[1];
                align_q <= align(normalize_q);
                tag_q[2] <= tag_q[1];
            end
            if (advance[3]) begin
                valid_q[3] <= valid_q[2];
                result_q <= finish(align_q);
                tag_q[3] <= tag_q[2];
            end
        end
    end
    assign o_valid = valid_q[3];
    assign o_result = result_q.value;
    assign o_fflags = result_q.flags;
    assign o_tag = tag_q[3];
endmodule
