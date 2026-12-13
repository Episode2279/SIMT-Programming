/* verilator lint_off DECLFILENAME */
module Gpu_intAlu (
    input logic [31:0] operand_a, operand_b,
    input logic [3:0] alu_op,
    output logic [31:0] result
);
    logic [3:0] common_op;
    always_comb begin
        case (alu_op)
            0: common_op = 4'h0;
            1: common_op = 4'h8;
            2: common_op = 4'h1;
            3: common_op = 4'h2;
            4: common_op = 4'h3;
            5: common_op = 4'h4;
            6: common_op = 4'h5;
            7: common_op = 4'hd;
            8: common_op = 4'h6;
            9: common_op = 4'h7;
            10: common_op = 4'hf;
            default: common_op = 4'he;
        endcase
    end
    Common_intAlu u_common (.i_a(operand_a), .i_b(operand_b),
        .i_op(common_op), .o_result(result));
endmodule
