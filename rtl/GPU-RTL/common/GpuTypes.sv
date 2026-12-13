/* verilator lint_off DECLFILENAME */
package Gpu_types;

localparam int unsigned GPU_FP_OP_W = 4;

localparam logic [3:0] GPU_ALU_ADD  = 4'd0;
localparam logic [3:0] GPU_ALU_SUB  = 4'd1;
localparam logic [3:0] GPU_ALU_SLL  = 4'd2;
localparam logic [3:0] GPU_ALU_SLT  = 4'd3;
localparam logic [3:0] GPU_ALU_SLTU = 4'd4;
localparam logic [3:0] GPU_ALU_XOR  = 4'd5;
localparam logic [3:0] GPU_ALU_SRL  = 4'd6;
localparam logic [3:0] GPU_ALU_SRA  = 4'd7;
localparam logic [3:0] GPU_ALU_OR   = 4'd8;
localparam logic [3:0] GPU_ALU_AND  = 4'd9;
localparam logic [3:0] GPU_ALU_PASS = 4'd10;

// Keep these encodings identical to Gpu_fpBackend. Each transaction is one
// whole PC group; fixed-latency requests from different warps may overlap.
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_NONE  = 4'd0;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_FADD  = 4'd1;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_FSUB  = 4'd2;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_FMUL  = 4'd3;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_FMADD = 4'd4;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_EXP   = 4'd5;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_FDIV  = 4'd6;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_FSQRT = 4'd7;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_FMSUB = 4'd8;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_FNMSUB = 4'd9;
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_FNMADD = 4'd10;
// SIMT-LAB: a user hardware operator (custom-2, rtl/ops/SimtUserOpLane.sv); the slot is in fp_rm.
localparam logic [GPU_FP_OP_W-1:0] GPU_FP_OP_USER = 4'd11;

localparam logic [1:0] GPU_MEM_BYTE = 2'd0;
localparam logic [1:0] GPU_MEM_HALF = 2'd1;
localparam logic [1:0] GPU_MEM_WORD = 2'd2;

typedef struct packed {
    logic                         legal;
    logic                         fp64;
    logic                         fp64_load;
    logic                         fp64_store;
    logic [4:0]                   fp64_op;
    logic                         fp64_unsigned;
    logic                         fp64_result_f32;
    logic [4:0]                   rd;
    logic [4:0]                   rs1;
    logic [4:0]                   rs2;
    logic [4:0]                   rs3;
    logic                         read_x_rs1;
    logic                         read_x_rs2;
    logic                         read_f_rs1;
    logic                         read_f_rs2;
    logic                         read_f_rs3;
    logic [31:0]                  imm;
    logic [3:0]                   alu_op;
    logic                         use_imm;
    logic                         use_pc;
    logic                         write_x;
    logic                         write_f;
    logic                         branch;
    logic                         jal;
    logic                         jalr;
    logic                         load;
    logic                         store;
    logic                         mem_fp;
    logic [1:0]                   mem_size;
    logic                         load_unsigned;
    logic                         csr_mhartid;
    logic                         csr_fp;
    // SSR stream CSRs (ssr 0x7C0, stream configuration 0x7D0 + 16*s + f); Gpu_decoder SSR=1 only.
    logic                         csr_ssr;
    logic                         system_halt;
    logic                         fence;
    // FREP (frep.o/frep.i, custom-1, Gpu_decoder FREP=1): reads x[rs1], no register result.
    logic                         frep;
    logic                         fp_req;
    logic                         int_mul;
    logic [1:0]                   int_mul_op;
    logic                         fp_helper;
    logic                         collective;
    logic                         collective_reduce;
    logic                         collective_max;
    logic [GPU_FP_OP_W-1:0]       fp_op;
    logic [2:0]                   fp_rm;
} gpu_decode_t;

// Legal RV32I/F/D loads and stores (as Gpu_decoder and Gpu_fp64Decoder accept them). These
// instructions go only to the memory admission unit; every other encoding, including an illegal
// one with a memory opcode, takes the primary path. FLD and FSD name an even register pair (rd and rs2
// even; an odd one is illegal, Gpu_fp64Decoder).
function automatic logic gpu_memory_insn(input logic [31:0] insn, input logic fp64);
    case (insn[6:0])
        7'h03: return insn[14:12] inside {3'b000, 3'b001, 3'b010, 3'b100, 3'b101};
        7'h23: return insn[14:12] inside {3'b000, 3'b001, 3'b010};
        7'h07: return insn[14:12] == 3'b010 || (fp64 && insn[14:12] == 3'b011 && !insn[7]);
        7'h27: return insn[14:12] == 3'b010 || (fp64 && insn[14:12] == 3'b011 && !insn[20]);
        default: return 1'b0;
    endcase
endfunction

// FREP (common SSR/FREP ISA, docs/ssr_frep.md): an instruction that may appear in a loop body,
// FP arithmetic with an FP destination and FP sources only: the FMA family, add, subtract, multiply,
// divide, square root, sign injection, minimum/maximum, FP32/FP64 conversion and fexp.approx.s, in FP32
// or FP64. Illegal encodings among these stay illegal in the decoder. Only the opcode and funct7 select
// a body instruction.
/* verilator lint_off UNUSEDSIGNAL */
function automatic logic gpu_frep_body_insn(input logic [31:0] insn);
    case (insn[6:0])
        7'h43, 7'h47, 7'h4b, 7'h4f: return 1'b1;
        7'h53: return insn[31:25] inside {7'h00, 7'h01, 7'h04, 7'h05, 7'h08, 7'h09, 7'h0c, 7'h0d,
                                          7'h2c, 7'h2d, 7'h10, 7'h11, 7'h14, 7'h15, 7'h20, 7'h21, 7'h7a};
        default: return 1'b0;
    endcase
endfunction
/* verilator lint_on UNUSEDSIGNAL */

// FREP stagger: add off (iteration mod (smax + 1)) to the register fields selected by mask (bit 0 rd,
// 1 rs1, 2 rs2, 3 rs3), modulo 32. Only fields that name a register change: rs2 not in the unary forms
// (square root, conversion, fexp, where it selects the operation), rs3 only in the R4 FMA formats.
function automatic logic [31:0] gpu_frep_stagger(input logic [31:0] insn, input logic [3:0] mask,
                                                 input logic [2:0] off);
    logic [31:0] out;
    logic unary;
    unary = insn[6:0] == 7'h53 && insn[31:25] inside {7'h2c, 7'h2d, 7'h20, 7'h21, 7'h7a};
    out = insn;
    if (mask[0]) out[11:7] = insn[11:7] + 5'(off);
    if (mask[1]) out[19:15] = insn[19:15] + 5'(off);
    if (mask[2] && !unary) out[24:20] = insn[24:20] + 5'(off);
    if (mask[3] && insn[6:4] == 3'b100) out[31:27] = insn[31:27] + 5'(off);
    return out;
endfunction

endpackage : Gpu_types
/* verilator lint_on DECLFILENAME */
