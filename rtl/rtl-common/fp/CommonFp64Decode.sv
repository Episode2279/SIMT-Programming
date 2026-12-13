// Shared RV32D decode contract. Recognizes double loads/stores, .D arithmetic
// and both S<->D conversions. It never legalizes RV64-only moves/conversions.
// Operands are ONE architectural f-register each; physical pairing is separate.
module CommonFp64Decode (
    input logic [31:0] i_insn,
    input logic [2:0] i_frm,
    output logic o_recognized, o_illegal,
    output Common_fp64_types::fp64_op_t o_op,
    output logic [2:0] o_read_sources,
    output logic o_write_fp, o_write_int, o_load, o_store,
    output logic [2:0] o_rm,
    output logic o_signed, o_from_int, o_source_f32, o_dest_f32,
    output logic [31:0] o_imm
);
    import Common_fp64_types::*;
    logic uses_rm;
    logic [6:0] opcode, funct7;
    logic [2:0] funct3;
    logic [4:0] rs2;
    assign opcode = i_insn[6:0];
    assign funct7 = i_insn[31:25];
    assign funct3 = i_insn[14:12];
    assign rs2 = i_insn[24:20];
    always_comb begin
        o_recognized = 0; o_illegal = 0; o_op = FP64_ADD;
        o_read_sources = 0; o_write_fp = 0; o_write_int = 0;
        o_load = 0; o_store = 0; o_signed = 1; o_from_int = 0;
        o_source_f32 = 0; o_dest_f32 = 0; o_imm = 0; uses_rm = 0;
        o_rm = funct3 == 7 ? i_frm : funct3;
        case (opcode)
            7'h07: if (funct3 == 3) begin
                o_recognized = 1; o_load = 1; o_write_fp = 1;
                o_imm = {{20{i_insn[31]}}, i_insn[31:20]};
            end
            7'h27: if (funct3 == 3) begin
                o_recognized = 1; o_store = 1; o_read_sources = 3'b010;
                o_imm = {{20{i_insn[31]}}, i_insn[31:25], i_insn[11:7]};
            end
            7'h43,7'h47,7'h4b,7'h4f: if (i_insn[26:25] == 1) begin
                o_recognized = 1; o_write_fp = 1; o_read_sources = 3'b111; uses_rm = 1;
                case (opcode)
                    7'h43: o_op = FP64_MADD;
                    7'h47: o_op = FP64_MSUB;
                    7'h4b: o_op = FP64_NMSUB;
                    default: o_op = FP64_NMADD;
                endcase
            end
            7'h53: if (funct7[1:0] == 1 || (funct7 == 7'h20 && rs2 == 1)) begin
                o_recognized = 1; o_write_fp = 1; o_read_sources = 3'b011;
                case (funct7)
                    7'h01: begin o_op = FP64_ADD; uses_rm = 1; end
                    7'h05: begin o_op = FP64_SUB; uses_rm = 1; end
                    7'h09: begin o_op = FP64_MUL; uses_rm = 1; end
                    7'h0d: begin o_op = FP64_DIV; uses_rm = 1; end
                    7'h2d: begin
                        o_op = FP64_SQRT; uses_rm = 1; o_read_sources = 3'b001;
                        o_illegal = rs2 != 0;
                    end
                    7'h11: begin
                        case (funct3)
                            0: o_op = FP64_SGNJ;
                            1: o_op = FP64_SGNJN;
                            2: o_op = FP64_SGNJX;
                            default: o_illegal = 1;
                        endcase
                    end
                    7'h15: begin
                        o_op = funct3[0] ? FP64_MAX : FP64_MIN;
                        o_illegal = funct3 > 1;
                    end
                    7'h51: begin
                        o_write_fp = 0; o_write_int = 1;
                        case (funct3)
                            0: o_op = FP64_LE;
                            1: o_op = FP64_LT;
                            2: o_op = FP64_EQ;
                            default: o_illegal = 1;
                        endcase
                    end
                    7'h61: begin
                        o_op = FP64_TO_INT; uses_rm = 1; o_read_sources = 3'b001;
                        o_write_fp = 0; o_write_int = 1; o_signed = !rs2[0];
                        o_illegal = rs2 > 1;
                    end
                    7'h69: begin
                        o_op = FP64_FROM_INT; uses_rm = 1; o_read_sources = 0;
                        o_from_int = 1; o_signed = !rs2[0]; o_illegal = rs2 > 1;
                    end
                    7'h71: begin
                        o_op = FP64_CLASS; o_read_sources = 3'b001;
                        o_write_fp = 0; o_write_int = 1;
                        o_illegal = rs2 != 0 || funct3 != 1;
                    end
                    7'h21: begin
                        o_op = FP64_FROM_F32; uses_rm = 1; o_read_sources = 3'b001;
                        o_source_f32 = 1; o_illegal = rs2 != 0;
                    end
                    7'h20: begin
                        o_op = FP64_TO_F32; uses_rm = 1; o_read_sources = 3'b001;
                        o_dest_f32 = 1; o_illegal = rs2 != 1;
                    end
                    default: o_illegal = 1;
                endcase
            end
            default: begin end
        endcase
        if (uses_rm && o_rm > 4) o_illegal = 1;
        if (!uses_rm) o_rm = 0;
        if (o_illegal) begin
            o_read_sources = 0; o_write_fp = 0; o_write_int = 0; o_load = 0; o_store = 0;
        end
    end
endmodule
