/* verilator lint_off DECLFILENAME */
// Shared RV32 ALU encoding follows {funct7[5], funct3}; 1111 passes B.
module Common_intAlu #(
    parameter int unsigned XLEN = 32,
    parameter int unsigned SHIFT_W = $clog2(XLEN)
) (
    input logic [XLEN-1:0] i_a, i_b,
    input logic [3:0] i_op,
    output logic [XLEN-1:0] o_result
);
    always_comb begin
        case (i_op)
            4'h0: o_result = i_a + i_b;
            4'h8: o_result = i_a - i_b;
            4'h1: o_result = i_a << i_b[SHIFT_W-1:0];
            4'h2: o_result = XLEN'($signed(i_a) < $signed(i_b));
            4'h3: o_result = XLEN'(i_a < i_b);
            4'h4: o_result = i_a ^ i_b;
            4'h5: o_result = i_a >> i_b[SHIFT_W-1:0];
            4'hd: o_result = $unsigned($signed(i_a) >>> i_b[SHIFT_W-1:0]);
            4'h6: o_result = i_a | i_b;
            4'h7: o_result = i_a & i_b;
            4'hf: o_result = i_b;
            default: o_result = '0;
        endcase
    end
endmodule
