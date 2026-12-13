/* verilator lint_off DECLFILENAME */
/* verilator lint_off IMPORTSTAR */
import Gpu_types::*;

// Decoder for the deliberately small GPU research ISA profile.  Integer code
// implements RV32I, FENCE/FENCE.I as local no-ops, and read-only mhartid CSR
// access.  A compact subset of RV32F is forwarded to the shared FP backend.
// SSR=1 adds the stream CSRs of docs/ssr_frep.md: ssr (0x7C0) and the configuration CSRs 0x7D0 + 16*s + f
// (s 0..2, f 0..10); they read the old value into rd like the other CSRs. 0: they are illegal.
// FREP: frep.o/frep.i (custom-1 0x2b, funct3 000/001, rd 0, body length - 1 in instr[24:20] up to 15)
// are legal and read x[rs1]; 0: custom-1 is illegal (unchanged).
module Gpu_decoder #(
    parameter bit SSR = 1'b0,
    parameter bit FREP = 1'b0
) (
    input  logic [31:0] instr,
    output gpu_decode_t dec
);
    gpu_decode_t dec_r;
    logic [6:0] opcode;
    logic [2:0] funct3;
    logic [6:0] funct7;
    logic       valid_rm;

    always_comb begin
        opcode = instr[6:0];
        funct3 = instr[14:12];
        funct7 = instr[31:25];
        valid_rm = (funct3 <= 3'b100) || (funct3 == 3'b111);

        dec_r            = '0;
        dec_r.rd         = instr[11:7];
        dec_r.rs1        = instr[19:15];
        dec_r.rs2        = instr[24:20];
        dec_r.rs3        = instr[31:27];
        dec_r.alu_op     = GPU_ALU_ADD;
        dec_r.mem_size   = GPU_MEM_WORD;
        dec_r.fp_op      = GPU_FP_OP_NONE;
        dec_r.fp_rm      = funct3;

        case (opcode)
            7'b0110011: begin // OP
                dec_r.legal   = 1'b1;
                dec_r.write_x = 1'b1;
                dec_r.read_x_rs1 = 1'b1;
                dec_r.read_x_rs2 = 1'b1;
                case (funct3)
                    3'b000: begin
                        dec_r.alu_op = instr[30] ? GPU_ALU_SUB : GPU_ALU_ADD;
                        dec_r.legal  = (funct7 == 7'b0000000) ||
                                       (funct7 == 7'b0100000);
                    end
                    3'b001: begin dec_r.alu_op = GPU_ALU_SLL;  dec_r.legal = (funct7 == 7'b0000000); end
                    3'b010: begin dec_r.alu_op = GPU_ALU_SLT;  dec_r.legal = (funct7 == 7'b0000000); end
                    3'b011: begin dec_r.alu_op = GPU_ALU_SLTU; dec_r.legal = (funct7 == 7'b0000000); end
                    3'b100: begin dec_r.alu_op = GPU_ALU_XOR;  dec_r.legal = (funct7 == 7'b0000000); end
                    3'b101: begin
                        dec_r.alu_op = instr[30] ? GPU_ALU_SRA : GPU_ALU_SRL;
                        dec_r.legal  = (funct7 == 7'b0000000) ||
                                       (funct7 == 7'b0100000);
                    end
                    3'b110: begin dec_r.alu_op = GPU_ALU_OR;   dec_r.legal = (funct7 == 7'b0000000); end
                    3'b111: begin dec_r.alu_op = GPU_ALU_AND;  dec_r.legal = (funct7 == 7'b0000000); end
                    default: dec_r.legal = 1'b0;
                endcase
                // Zmmul only: DIV/DIVU/REM/REMU (funct3[2]=1) remain illegal.
                if (funct7 == 7'b0000001) begin
                    dec_r.legal = !funct3[2];
                    dec_r.int_mul = !funct3[2];
                    dec_r.int_mul_op = funct3[1:0];
                end
            end

            7'b0010011: begin // OP-IMM
                dec_r.legal   = 1'b1;
                dec_r.write_x = 1'b1;
                dec_r.read_x_rs1 = 1'b1;
                dec_r.use_imm = 1'b1;
                dec_r.imm     = {{20{instr[31]}}, instr[31:20]};
                case (funct3)
                    3'b000: dec_r.alu_op = GPU_ALU_ADD;
                    3'b010: dec_r.alu_op = GPU_ALU_SLT;
                    3'b011: dec_r.alu_op = GPU_ALU_SLTU;
                    3'b100: dec_r.alu_op = GPU_ALU_XOR;
                    3'b110: dec_r.alu_op = GPU_ALU_OR;
                    3'b111: dec_r.alu_op = GPU_ALU_AND;
                    3'b001: begin
                        dec_r.alu_op = GPU_ALU_SLL;
                        dec_r.legal  = (instr[31:25] == 7'b0000000);
                    end
                    3'b101: begin
                        dec_r.alu_op = instr[30] ? GPU_ALU_SRA : GPU_ALU_SRL;
                        dec_r.legal  = (instr[31:25] == 7'b0000000) ||
                                       (instr[31:25] == 7'b0100000);
                    end
                    default: dec_r.legal = 1'b0;
                endcase
            end

            7'b0000011: begin // LOAD
                dec_r.legal         = 1'b1;
                dec_r.write_x       = 1'b1;
                dec_r.load          = 1'b1;
                dec_r.use_imm       = 1'b1;
                dec_r.read_x_rs1    = 1'b1;
                dec_r.imm           = {{20{instr[31]}}, instr[31:20]};
                case (funct3)
                    3'b000: begin dec_r.mem_size = GPU_MEM_BYTE; dec_r.load_unsigned = 1'b0; end
                    3'b001: begin dec_r.mem_size = GPU_MEM_HALF; dec_r.load_unsigned = 1'b0; end
                    3'b010: begin dec_r.mem_size = GPU_MEM_WORD; dec_r.load_unsigned = 1'b0; end
                    3'b100: begin dec_r.mem_size = GPU_MEM_BYTE; dec_r.load_unsigned = 1'b1; end
                    3'b101: begin dec_r.mem_size = GPU_MEM_HALF; dec_r.load_unsigned = 1'b1; end
                    default: dec_r.legal = 1'b0;
                endcase
            end

            7'b0100011: begin // STORE
                dec_r.legal   = 1'b1;
                dec_r.store   = 1'b1;
                dec_r.use_imm = 1'b1;
                dec_r.read_x_rs1 = 1'b1;
                dec_r.read_x_rs2 = 1'b1;
                dec_r.imm     = {{20{instr[31]}}, instr[31:25], instr[11:7]};
                case (funct3)
                    3'b000: dec_r.mem_size = GPU_MEM_BYTE;
                    3'b001: dec_r.mem_size = GPU_MEM_HALF;
                    3'b010: dec_r.mem_size = GPU_MEM_WORD;
                    default: dec_r.legal = 1'b0;
                endcase
            end

            7'b1100011: begin // BRANCH
                dec_r.legal  = 1'b1;
                dec_r.branch = 1'b1;
                dec_r.read_x_rs1 = 1'b1;
                dec_r.read_x_rs2 = 1'b1;
                dec_r.imm    = {{19{instr[31]}}, instr[31], instr[7],
                                instr[30:25], instr[11:8], 1'b0};
                case (funct3)
                    3'b000, 3'b001, 3'b100, 3'b101, 3'b110, 3'b111: ;
                    default: dec_r.legal = 1'b0;
                endcase
            end

            7'b1101111: begin // JAL
                dec_r.legal   = 1'b1;
                dec_r.jal     = 1'b1;
                dec_r.write_x = 1'b1;
                dec_r.imm     = {{11{instr[31]}}, instr[31], instr[19:12],
                                 instr[20], instr[30:21], 1'b0};
            end

            7'b1100111: begin // JALR
                dec_r.legal   = (funct3 == 3'b000);
                dec_r.jalr    = 1'b1;
                dec_r.write_x = 1'b1;
                dec_r.use_imm = 1'b1;
                dec_r.read_x_rs1 = 1'b1;
                dec_r.imm     = {{20{instr[31]}}, instr[31:20]};
            end

            7'b0110111: begin // LUI
                dec_r.legal   = 1'b1;
                dec_r.write_x = 1'b1;
                dec_r.use_imm = 1'b1;
                dec_r.alu_op  = GPU_ALU_PASS;
                dec_r.imm     = {instr[31:12], 12'b0};
            end

            7'b0010111: begin // AUIPC
                dec_r.legal   = 1'b1;
                dec_r.write_x = 1'b1;
                dec_r.use_imm = 1'b1;
                dec_r.use_pc  = 1'b1;
                dec_r.alu_op  = GPU_ALU_ADD;
                dec_r.imm     = {instr[31:12], 12'b0};
            end

            7'b0001111: begin // FENCE / FENCE.I
                dec_r.legal = (funct3 == 3'b000) || (funct3 == 3'b001);
                dec_r.fence = dec_r.legal;
            end

            7'b0001011: begin // CUSTOM-0 GPU barrier
                dec_r.legal = (funct7 == 7'b0000000) &&
                              (funct3 == 3'b000) &&
                              (instr[24:20] == 5'd0) &&
                              (instr[19:15] == 5'd0) &&
                              (instr[11:7] == 5'd0);
                dec_r.collective = dec_r.legal;
            end

            7'b0101011: begin // CUSTOM-1 FREP
                dec_r.legal = FREP && (funct3 == 3'b000 || funct3 == 3'b001) &&
                              (instr[11:7] == 5'd0) && !instr[24];
                dec_r.frep = dec_r.legal;
                dec_r.read_x_rs1 = dec_r.legal;
            end

            // SIMT-LAB: custom-2, R4 format: rd = op<slot>(rs1, rs2, rs3) on FP registers, with the
            // operator slot in instr[26:25] (rtl/ops/SimtUserOpLane.sv).  It is an ordinary FP request
            // for the rest of the core (operand collection, scoreboards, write-back) with its own
            // operation code; the slot rides in the rounding-mode field, which these operators
            // do not use.
            7'b1011011: begin
                dec_r.legal      = (funct3 == 3'b000);
                dec_r.fp_req     = dec_r.legal;
                dec_r.write_f    = dec_r.legal;
                dec_r.fp_op      = GPU_FP_OP_USER;
                dec_r.fp_rm      = {1'b0, instr[26:25]};
                dec_r.read_f_rs1 = dec_r.legal;
                dec_r.read_f_rs2 = dec_r.legal;
                dec_r.read_f_rs3 = dec_r.legal;
            end

            7'b1110011: begin // SYSTEM / Zicsr mhartid
                if (funct3 == 3'b000) begin
                    dec_r.legal = (instr == 32'h0000_0073) ||
                                  (instr == 32'h0010_0073);
                    dec_r.system_halt = dec_r.legal;
                end else begin
                    // mhartid is read-only.  For the MVP, all six CSR access
                    // encodings return it and discard an attempted write.
                    dec_r.legal       = (instr[31:20] == 12'hf14) && funct3!=3'b100;
                    dec_r.csr_mhartid = dec_r.legal;
                    if (Common_fp_config::COMMON_FP_SEMANTICS==2 &&
                        instr[31:20]>=12'h001 && instr[31:20]<=12'h003 && funct3!=3'b100) begin
                        dec_r.legal=1'b1;
                        dec_r.csr_fp=1'b1;
                        dec_r.read_x_rs1=!funct3[2];
                    end
                    if (SSR && funct3 != 3'b100 && instr[31:26] == 6'b011111 &&
                        (instr[25:24] == 2'b00 ? instr[23:20] == 4'd0 : instr[23:20] <= 4'd10)) begin
                        dec_r.legal=1'b1;
                        dec_r.csr_ssr=1'b1;
                        dec_r.read_x_rs1=!funct3[2];
                    end
                    dec_r.write_x     = dec_r.legal;
                end
            end

            7'b0000111: begin // FLW
                dec_r.legal    = (funct3 == 3'b010);
                dec_r.load     = dec_r.legal;
                dec_r.mem_fp   = dec_r.legal;
                dec_r.write_f  = dec_r.legal;
                dec_r.use_imm  = dec_r.legal;
                dec_r.read_x_rs1 = dec_r.legal;
                dec_r.mem_size = GPU_MEM_WORD;
                dec_r.imm      = {{20{instr[31]}}, instr[31:20]};
            end

            7'b0100111: begin // FSW
                dec_r.legal    = (funct3 == 3'b010);
                dec_r.store    = dec_r.legal;
                dec_r.mem_fp   = dec_r.legal;
                dec_r.use_imm  = dec_r.legal;
                dec_r.read_x_rs1 = dec_r.legal;
                dec_r.read_f_rs2 = dec_r.legal;
                dec_r.mem_size = GPU_MEM_WORD;
                dec_r.imm      = {{20{instr[31]}}, instr[31:25], instr[11:7]};
            end

            7'b1010011: begin // OP-FP subset
                dec_r.fp_rm = funct3;
                case (funct7)
                    7'b0000000: begin
                        dec_r.legal = valid_rm; dec_r.fp_op = GPU_FP_OP_FADD;
                        dec_r.read_f_rs1 = 1'b1; dec_r.read_f_rs2 = 1'b1;
                    end
                    7'b0000100: begin
                        dec_r.legal = valid_rm; dec_r.fp_op = GPU_FP_OP_FSUB;
                        dec_r.read_f_rs1 = 1'b1; dec_r.read_f_rs2 = 1'b1;
                    end
                    7'b0001000: begin
                        dec_r.legal = valid_rm; dec_r.fp_op = GPU_FP_OP_FMUL;
                        dec_r.read_f_rs1 = 1'b1; dec_r.read_f_rs2 = 1'b1;
                    end
                    7'b0001100: begin
                        dec_r.legal = valid_rm; dec_r.fp_op = GPU_FP_OP_FDIV;
                        dec_r.read_f_rs1 = 1'b1; dec_r.read_f_rs2 = 1'b1;
                    end
                    7'b0101100: begin
                        dec_r.legal = (instr[24:20] == 5'd0) && valid_rm;
                        dec_r.fp_op = GPU_FP_OP_FSQRT;
                        dec_r.read_f_rs1 = 1'b1;
                    end
                    7'b1111010: begin
                        dec_r.legal = (funct3 == 3'b000);
                        dec_r.fp_op = GPU_FP_OP_EXP;
                        dec_r.read_f_rs1 = 1'b1;
                    end
                    7'b1111100: begin // block FP32 maximumNumber + broadcast
                        dec_r.legal = (funct3 == 3'b000) && (instr[24:20] == 5'd0);
                        dec_r.collective = dec_r.legal;
                        dec_r.collective_reduce = dec_r.legal;
                        dec_r.collective_max = dec_r.legal;
                        dec_r.write_f = dec_r.legal;
                        dec_r.read_f_rs1 = dec_r.legal;
                    end
                    7'b1111011: begin
                        dec_r.legal = (funct3 == 3'b000) &&
                                      (instr[24:20] == 5'd0);
                        dec_r.collective = dec_r.legal;
                        dec_r.collective_reduce = dec_r.legal;
                        dec_r.write_f = dec_r.legal;
                        dec_r.read_f_rs1 = dec_r.legal;
                    end
                    7'b0010100: begin // FMIN.S/FMAX.S
                        dec_r.legal = funct3 <= 3'b001;
                        dec_r.fp_helper = dec_r.legal;
                        dec_r.write_f = dec_r.legal;
                        dec_r.read_f_rs1 = dec_r.legal;
                        dec_r.read_f_rs2 = dec_r.legal;
                    end
                    7'b0010000: begin // FSGNJ.S/FSGNJN.S/FSGNJX.S
                        dec_r.legal     = (funct3 == 3'b000) ||
                                          (funct3 == 3'b001) ||
                                          (funct3 == 3'b010);
                        dec_r.fp_helper = dec_r.legal;
                        dec_r.write_f   = dec_r.legal;
                        dec_r.read_f_rs1 = dec_r.legal;
                        dec_r.read_f_rs2 = dec_r.legal;
                    end
                    7'b1010000: begin // FLE.S/FLT.S/FEQ.S
                        dec_r.legal     = (funct3 == 3'b000) ||
                                          (funct3 == 3'b001) ||
                                          (funct3 == 3'b010);
                        dec_r.fp_helper = dec_r.legal;
                        dec_r.write_x   = dec_r.legal;
                        dec_r.read_f_rs1 = dec_r.legal;
                        dec_r.read_f_rs2 = dec_r.legal;
                    end
                    7'b1110000: begin // FMV.X.W / FCLASS.S
                        dec_r.legal     = (instr[24:20] == 5'd0) &&
                                          ((funct3 == 3'b000) || (funct3 == 3'b001));
                        dec_r.fp_helper = dec_r.legal;
                        dec_r.write_x   = dec_r.legal;
                        dec_r.read_f_rs1 = dec_r.legal;
                    end
                    7'b1111000: begin // FMV.W.X
                        dec_r.legal     = (instr[24:20] == 5'd0) && (funct3 == 3'b000);
                        dec_r.fp_helper = dec_r.legal;
                        dec_r.write_f   = dec_r.legal;
                        dec_r.read_x_rs1 = dec_r.legal;
                    end
                    7'b1100000: begin // FCVT.W[U].S
                        dec_r.legal     = (instr[24:20] == 5'd0) ||
                                          (instr[24:20] == 5'd1);
                        dec_r.legal     = dec_r.legal && valid_rm;
                        dec_r.fp_helper = dec_r.legal;
                        dec_r.write_x   = dec_r.legal;
                        dec_r.read_f_rs1 = dec_r.legal;
                    end
                    7'b1101000: begin // FCVT.S.W[U]
                        dec_r.legal     = (instr[24:20] == 5'd0) ||
                                          (instr[24:20] == 5'd1);
                        dec_r.legal     = dec_r.legal && valid_rm;
                        dec_r.fp_helper = dec_r.legal;
                        dec_r.write_f   = dec_r.legal;
                        dec_r.read_x_rs1 = dec_r.legal;
                    end
                    default: dec_r.legal = 1'b0;
                endcase
                dec_r.fp_req = dec_r.legal && !dec_r.fp_helper &&
                    !dec_r.collective;
                if (dec_r.fp_req) begin
                    dec_r.write_f = 1'b1;
                end
            end

            7'b1000011, 7'b1000111, 7'b1001011, 7'b1001111: begin // FMA family
                dec_r.legal   = (instr[26:25] == 2'b00) && valid_rm;
                dec_r.fp_req  = dec_r.legal;
                dec_r.write_f = dec_r.legal;
                case (opcode)
                    7'b1000111: dec_r.fp_op = GPU_FP_OP_FMSUB;
                    7'b1001011: dec_r.fp_op = GPU_FP_OP_FNMSUB;
                    7'b1001111: dec_r.fp_op = GPU_FP_OP_FNMADD;
                    default: dec_r.fp_op = GPU_FP_OP_FMADD;
                endcase
                dec_r.fp_rm   = funct3;
                dec_r.read_f_rs1 = dec_r.legal;
                dec_r.read_f_rs2 = dec_r.legal;
                dec_r.read_f_rs3 = dec_r.legal;
            end

            default: dec_r.legal = 1'b0;
        endcase
    end

    assign dec = dec_r;
endmodule

/* verilator lint_on IMPORTSTAR */
/* verilator lint_on DECLFILENAME */
