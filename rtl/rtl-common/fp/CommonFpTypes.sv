/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDPARAM */
/* verilator lint_off UNUSEDSIGNAL */
package Common_fp_types;
    localparam int unsigned FP_OP_W = 3;
    localparam logic [2:0] FP_OP_FADD = 0, FP_OP_FSUB = 1, FP_OP_FMUL = 2,
        FP_OP_FMADD = 3, FP_OP_FMSUB = 4, FP_OP_FNMSUB = 5,
        FP_OP_FNMADD = 6, FP_OP_INVALID = 7;
    localparam logic [2:0] FP_RM_RNE = 0, FP_RM_RTZ = 1, FP_RM_RDN = 2,
        FP_RM_RUP = 3, FP_RM_RMM = 4;
    localparam int unsigned FP_FFLAG_NX = 0, FP_FFLAG_UF = 1,
        FP_FFLAG_OF = 2, FP_FFLAG_DZ = 3, FP_FFLAG_NV = 4;

    function automatic logic fp_is_snan(input logic [31:0] value);
        return (&value[30:23]) && (|value[22:0]) && !value[22];
    endfunction

    function automatic logic fp_round_increment(
        input logic [2:0] rm, input logic sign, lsb, guard_bit, round_bit, sticky_bit
    );
        logic inexact;
        inexact = guard_bit || round_bit || sticky_bit;
        case (rm)
            FP_RM_RNE: return guard_bit && (round_bit || sticky_bit || lsb);
            FP_RM_RTZ: return 1'b0;
            FP_RM_RDN: return sign && inexact;
            FP_RM_RUP: return !sign && inexact;
            FP_RM_RMM: return guard_bit;
            default: return 1'b0;
        endcase
    endfunction

    function automatic logic fp_overflow_to_inf(input logic [2:0] rm, input logic sign);
        case (rm)
            FP_RM_RTZ: return 1'b0;
            FP_RM_RDN: return sign;
            FP_RM_RUP: return !sign;
            default: return 1'b1;
        endcase
    endfunction
function automatic logic fp_is_nan(input logic [31:0] value);
    begin
        fp_is_nan = (value[30:23] == 8'hff) && (value[22:0] != 23'b0);
    end
endfunction

function automatic logic fp_is_zero(input logic [31:0] value);
    begin
        fp_is_zero = (value[30:23] == 8'h00) && (value[22:0] == 23'b0);
    end
endfunction

function automatic logic fp_equal(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    begin
        fp_equal = !(fp_is_nan(lhs) || fp_is_nan(rhs)) &&
            ((fp_is_zero(lhs) && fp_is_zero(rhs)) || (lhs == rhs));
    end
endfunction

function automatic logic fp_less_than(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    logic equal;
    begin
        equal = fp_equal(lhs, rhs);
        fp_less_than = 1'b0;
        if (!(fp_is_nan(lhs) || fp_is_nan(rhs)) && !equal) begin
            if (lhs[31] != rhs[31]) begin
                fp_less_than = lhs[31];
            end else if (!lhs[31]) begin
                fp_less_than = lhs[30:0] < rhs[30:0];
            end else begin
                fp_less_than = rhs[30:0] < lhs[30:0];
            end
        end
    end
endfunction

function automatic logic fp_less_equal(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    begin
        fp_less_equal = fp_equal(lhs, rhs) || fp_less_than(lhs, rhs);
    end
endfunction

function automatic logic [31:0] fp_minimum_number(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    begin
        if (fp_is_nan(lhs) && fp_is_nan(rhs)) begin
            fp_minimum_number = 32'h7fc0_0000;
        end else if (fp_is_nan(lhs)) begin
            fp_minimum_number = rhs;
        end else if (fp_is_nan(rhs)) begin
            fp_minimum_number = lhs;
        end else if (fp_is_zero(lhs) && fp_is_zero(rhs)) begin
            fp_minimum_number = {lhs[31] | rhs[31], 31'b0};
        end else begin
            fp_minimum_number = fp_less_than(lhs, rhs) ? lhs : rhs;
        end
    end
endfunction

function automatic logic [31:0] fp_maximum_number(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    begin
        if (fp_is_nan(lhs) && fp_is_nan(rhs)) begin
            fp_maximum_number = 32'h7fc0_0000;
        end else if (fp_is_nan(lhs)) begin
            fp_maximum_number = rhs;
        end else if (fp_is_nan(rhs)) begin
            fp_maximum_number = lhs;
        end else if (fp_is_zero(lhs) && fp_is_zero(rhs)) begin
            fp_maximum_number = {lhs[31] & rhs[31], 31'b0};
        end else begin
            fp_maximum_number = fp_less_than(lhs, rhs) ? rhs : lhs;
        end
    end
endfunction

function automatic logic [31:0] fp_classify(input logic [31:0] v);
    logic [31:0] r;
    r = '0;
    if (fp_is_nan(v)) r[v[22] ? 9 : 8] = 1'b1;
    else if (&v[30:23]) r[v[31] ? 0 : 7] = 1'b1;
    else if (fp_is_zero(v)) r[v[31] ? 3 : 4] = 1'b1;
    else if (!(|v[30:23])) r[v[31] ? 2 : 5] = 1'b1;
    else r[v[31] ? 1 : 6] = 1'b1;
    return r;
endfunction
endpackage
