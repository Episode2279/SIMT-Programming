/* verilator lint_off DECLFILENAME */
package Common_fp_helper_types;
    localparam logic [3:0] H_NONE=0, H_SGNJ=1, H_SGNJN=2, H_SGNJX=3,
        H_CLASS=4, H_EQ=5, H_LT=6, H_LE=7, H_MIN=8, H_MAX=9, H_MOVE=10;
endpackage

// Same numerical datapath for scalar, SIMD and vector helper instructions.
// ISA decode, destination selection, masks and retirement belong to adapters.
module Common_fpHelper (
    input logic [31:0] i_a, i_b,
    input logic [3:0] i_op,
    output logic [31:0] o_result,
    output logic [4:0] o_fflags
);
    import Common_fp_types::*;
    import Common_fp_helper_types::*;
    always_comb begin
        o_result='0; o_fflags='0;
        case(i_op)
            H_SGNJ: o_result={i_b[31],i_a[30:0]};
            H_SGNJN: o_result={~i_b[31],i_a[30:0]};
            H_SGNJX: o_result={i_a[31]^i_b[31],i_a[30:0]};
            H_CLASS: o_result=fp_classify(i_a);
            H_EQ: o_result=32'(fp_equal(i_a,i_b));
            H_LT: o_result=32'(fp_less_than(i_a,i_b));
            H_LE: o_result=32'(fp_less_equal(i_a,i_b));
            H_MIN: o_result=fp_minimum_number(i_a,i_b);
            H_MAX: o_result=fp_maximum_number(i_a,i_b);
            H_MOVE: o_result=i_a;
            default: ;
        endcase
        if(i_op==H_EQ || i_op==H_MIN || i_op==H_MAX)
            o_fflags[FP_FFLAG_NV]=fp_is_snan(i_a)||fp_is_snan(i_b);
        if(i_op==H_LT || i_op==H_LE)
            o_fflags[FP_FFLAG_NV]=fp_is_nan(i_a)||fp_is_nan(i_b);
    end
endmodule
