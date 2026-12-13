/* verilator lint_off DECLFILENAME */
package Rvv_types;

localparam logic [3:0] RVV_ALU_ADD  = 4'd0;
localparam logic [3:0] RVV_ALU_SUB  = 4'd1;
localparam logic [3:0] RVV_ALU_SLL  = 4'd2;
localparam logic [3:0] RVV_ALU_SLT  = 4'd3;
localparam logic [3:0] RVV_ALU_SLTU = 4'd4;
localparam logic [3:0] RVV_ALU_XOR  = 4'd5;
localparam logic [3:0] RVV_ALU_SRL  = 4'd6;
localparam logic [3:0] RVV_ALU_SRA  = 4'd7;
localparam logic [3:0] RVV_ALU_OR   = 4'd8;
localparam logic [3:0] RVV_ALU_AND  = 4'd9;
localparam logic [3:0] RVV_ALU_COPY_B = 4'd10;

localparam int unsigned RVV_FP_OP_W = 5;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_NONE      = 5'd0;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FADD      = 5'd1;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FSUB      = 5'd2;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FMUL      = 5'd3;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FDIV      = 5'd4;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FSGNJ     = 5'd5;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FSGNJN    = 5'd6;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FSGNJX    = 5'd7;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FEQ       = 5'd8;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FLT       = 5'd9;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FLE       = 5'd10;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FCLASS    = 5'd11;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FMV_X_W   = 5'd12;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FMV_W_X   = 5'd13;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FCVT_W_S  = 5'd14;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FCVT_WU_S = 5'd15;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FCVT_S_W  = 5'd16;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FCVT_S_WU = 5'd17;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FMADD     = 5'd18;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FMSUB     = 5'd19;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FNMSUB    = 5'd20;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FNMADD    = 5'd21;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FSQRT     = 5'd22;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FMIN      = 5'd23;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FMAX      = 5'd24;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FCVT_D_S  = 5'd25;
localparam logic [RVV_FP_OP_W-1:0] RVV_FP_OP_FCVT_S_D  = 5'd26;

// RISC-V floating-point rounding modes and accrued exception flag positions.
localparam logic [2:0] RVV_RM_RNE = 3'b000;
localparam logic [2:0] RVV_RM_RTZ = 3'b001;
localparam logic [2:0] RVV_RM_RDN = 3'b010;
localparam logic [2:0] RVV_RM_RUP = 3'b011;
localparam logic [2:0] RVV_RM_RMM = 3'b100;
localparam logic [2:0] RVV_RM_DYN = 3'b111;
localparam int unsigned RVV_FFLAG_NX = 0;
// The complete fflags map; UF has no named use since the private scalar divider was removed (11-08).
/* verilator lint_off UNUSEDPARAM */
localparam int unsigned RVV_FFLAG_UF = 1;
/* verilator lint_on UNUSEDPARAM */
localparam int unsigned RVV_FFLAG_OF = 2;
localparam int unsigned RVV_FFLAG_DZ = 3;
localparam int unsigned RVV_FFLAG_NV = 4;

function automatic logic rvv_fp_rm_valid(input logic [2:0] rm);
    begin
        rvv_fp_rm_valid = (rm <= RVV_RM_RMM);
    end
endfunction

function automatic logic rvv_fp_round_increment(
    input logic [2:0] rm,
    input logic       sign,
    input logic       lsb,
    input logic       guard_bit,
    input logic       round_bit,
    input logic       sticky_bit
);
    logic inexact;
    begin
        inexact = guard_bit || round_bit || sticky_bit;
        unique case (rm)
            RVV_RM_RNE: rvv_fp_round_increment =
                guard_bit && (round_bit || sticky_bit || lsb);
            RVV_RM_RTZ: rvv_fp_round_increment = 1'b0;
            RVV_RM_RDN: rvv_fp_round_increment = sign && inexact;
            RVV_RM_RUP: rvv_fp_round_increment = !sign && inexact;
            RVV_RM_RMM: rvv_fp_round_increment = guard_bit;
            default:    rvv_fp_round_increment = 1'b0;
        endcase
    end
endfunction

function automatic logic rvv_fp_overflow_to_inf(
    input logic [2:0] rm,
    input logic       sign
);
    begin
        unique case (rm)
            RVV_RM_RTZ: rvv_fp_overflow_to_inf = 1'b0;
            RVV_RM_RDN: rvv_fp_overflow_to_inf = sign;
            RVV_RM_RUP: rvv_fp_overflow_to_inf = !sign;
            default:    rvv_fp_overflow_to_inf = 1'b1;
        endcase
    end
endfunction

// Keep the decoded operation explicit.  The wider field covers the complete
// Zve32f functional families plus independently gated AI/mixed-precision ops.
localparam int unsigned RVV_VEC_OP_W     = 8;
localparam int unsigned RVV_DEFAULT_LANES = 4;
localparam int unsigned RVV_MAX_HW_LANES  = 8;
localparam int unsigned RVV_MAX_LMUL      = 8;
localparam int unsigned RVV_MAX_LANES     = RVV_MAX_HW_LANES * RVV_MAX_LMUL;
localparam int unsigned RVV_MAX_VLEN      = 32 * RVV_MAX_LANES;
// One tile: the P 32-bit words that the lanes, the VRF ports and the memory port handle per
// cycle (DLEN = 32*P). Every operand, result and VRF read/write bus carries one tile; a vector
// register holds VLEN/DLEN = N/P tiles (the chime). RVV_MAX_VLEN above, MAX_LMUL tiles, is no
// longer a bus width: it sizes group element indices (RVV_PACKED_INDEX_W) and bounds the two fixed
// MAX_LMUL-tile buffers, the whole-register-move copy buffer and the indexed-load index snapshot.
localparam int unsigned RVV_TILE_BITS     = 32 * RVV_MAX_HW_LANES;
// Tiles per vector register (VLEN/DLEN = N/P) the VRF interfaces can name: a physical tile is
// register * chime + tile (RVV_PTILE_W bits), a tile count at most RVV_MAX_LMUL * RVV_MAX_CHIME.
localparam int unsigned RVV_MAX_CHIME     = 16;
localparam int unsigned RVV_PTILE_W       = 5 + $clog2(RVV_MAX_CHIME);
localparam int unsigned RVV_TCOUNT_W      = $clog2(RVV_MAX_LMUL * RVV_MAX_CHIME + 1);
// Retain the original narrow-profile fields, but represent a full physical
// beat and SEW8 register count when the implementation is widened to 16 lanes.
// Full-group combinational element selection also covers LMUL=8 without
// truncating indices above 63; this does not enlarge the architectural VRF.
localparam int unsigned RVV_ELEM_OFFSET_W =
    ($clog2(4 * RVV_MAX_HW_LANES) > 6) ? $clog2(4 * RVV_MAX_HW_LANES) : 6;
localparam int unsigned RVV_ELEM_COUNT_W =
    $clog2(4 * RVV_MAX_HW_LANES * RVV_MAX_CHIME + 1);
localparam int unsigned RVV_VL_W =
    $clog2(4 * RVV_MAX_HW_LANES * RVV_MAX_CHIME * RVV_MAX_LMUL + 1);
localparam int unsigned RVV_PACKED_INDEX_W =
    $clog2(4 * RVV_MAX_HW_LANES * RVV_MAX_CHIME * RVV_MAX_LMUL);
localparam int unsigned RVV_BEAT_COUNT_W =
    ($clog2(RVV_MAX_HW_LANES + 1) > 4) ? $clog2(RVV_MAX_HW_LANES + 1) : 4;
localparam logic [1:0] RVV_VEC_SRC_VV = 2'd0;
localparam logic [1:0] RVV_VEC_SRC_VX = 2'd1;
localparam logic [1:0] RVV_VEC_SRC_VI = 2'd2;
localparam logic [1:0] RVV_VEC_SRC_VF = 2'd3;

// Vector-memory addressing mode, matching the instruction mop field.
localparam logic [1:0] RVV_MEM_UNIT      = 2'b00;
localparam logic [1:0] RVV_MEM_INDEX_U   = 2'b01;
localparam logic [1:0] RVV_MEM_STRIDED   = 2'b10;
localparam logic [1:0] RVV_MEM_INDEX_O   = 2'b11;

localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_NONE   = 8'd0;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_SET_VL = 8'd1;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VLE8   = 8'd2;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VLE16  = 8'd3;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VLE32  = 8'd4;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSE8   = 8'd5;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSE16  = 8'd6;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSE32  = 8'd7;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFADD  = 8'd8;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFSUB  = 8'd9;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMUL  = 8'd10;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMADD = 8'd11;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMACC = 8'd12;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFREDUSUM = 8'd13;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFREDOSUM = 8'd14;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMV_F_S = 8'd15;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMV_S_F = 8'd16;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFEXP_APPROX = 8'd17;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFDOT4 = 8'd18;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VADD  = 8'd19;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSUB  = 8'd20;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VAND  = 8'd21;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VOR   = 8'd22;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VXOR  = 8'd23;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSLL  = 8'd24;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSRL  = 8'd25;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSRA  = 8'd26;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSEQ = 8'd27;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSNE = 8'd28;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSLT = 8'd29;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSLTU = 8'd30;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSLE = 8'd31;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSLEU = 8'd32;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMV   = 8'd33;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMIN = 8'd34;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMAX = 8'd35;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMFEQ = 8'd36;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMFNE = 8'd37;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMFLT = 8'd38;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMFLE = 8'd39;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMFGT = 8'd40;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMFGE = 8'd41;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFREDMIN = 8'd42;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFREDMAX = 8'd43;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREDSUM  = 8'd44;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREDMINU = 8'd45;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREDMIN  = 8'd46;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREDMAXU = 8'd47;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREDMAX  = 8'd48;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VRSUB     = 8'd49;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMINU     = 8'd50;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMIN      = 8'd51;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMAXU     = 8'd52;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMAX      = 8'd53;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMUL      = 8'd54;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMULH     = 8'd55;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMULHU    = 8'd56;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMULHSU   = 8'd57;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VDIVU     = 8'd58;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VDIV      = 8'd59;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREMU     = 8'd60;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREM      = 8'd61;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMACC     = 8'd62;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VNMSAC    = 8'd63;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMADD     = 8'd64;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VNMSUB    = 8'd65;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWADDU    = 8'd66;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWADD     = 8'd67;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWSUBU    = 8'd68;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWSUB     = 8'd69;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWADDU_W  = 8'd70;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWADD_W   = 8'd71;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWSUBU_W  = 8'd72;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWSUB_W   = 8'd73;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VZEXT2    = 8'd74;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSEXT2    = 8'd75;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VZEXT4    = 8'd76;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSEXT4    = 8'd77;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VZEXT8    = 8'd78;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSEXT8    = 8'd79;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWMULU    = 8'd80;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWMUL     = 8'd81;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWMULSU   = 8'd82;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWMACCU   = 8'd83;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWMACC    = 8'd84;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWMACCSU  = 8'd85;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWMACCUS  = 8'd86;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VADC      = 8'd87;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMADC     = 8'd88;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSBC      = 8'd89;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSBC     = 8'd90;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSADDU    = 8'd91;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSADD     = 8'd92;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSSUBU    = 8'd93;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSSUB     = 8'd94;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VAADDU    = 8'd95;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VAADD     = 8'd96;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VASUBU    = 8'd97;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VASUB     = 8'd98;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSMUL     = 8'd99;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSSRL     = 8'd100;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSSRA     = 8'd101;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VNCLIPU   = 8'd102;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VNCLIP    = 8'd103;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREDAND   = 8'd104;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREDOR    = 8'd105;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VREDXOR   = 8'd106;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWREDSUMU = 8'd107;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VWREDSUM  = 8'd108;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMAND     = 8'd109;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMNAND    = 8'd110;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMANDN    = 8'd111;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMXOR     = 8'd112;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMOR      = 8'd113;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMNOR     = 8'd114;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMORN     = 8'd115;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMXNOR    = 8'd116;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VCPOP     = 8'd117;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFIRST    = 8'd118;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSBF     = 8'd119;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSIF     = 8'd120;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSOF     = 8'd121;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VIOTA     = 8'd122;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VID       = 8'd123;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMERGE    = 8'd124;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMV_X_S   = 8'd125;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMV_S_X   = 8'd126;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSLIDEUP  = 8'd127;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSLIDEDOWN = 8'd128;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSLIDE1UP = 8'd129;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VSLIDE1DOWN = 8'd130;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VRGATHER  = 8'd131;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VRGATHEREI16 = 8'd132;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VCOMPRESS = 8'd133;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMV_NR    = 8'd134;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFDIV     = 8'd135;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFRDIV    = 8'd136;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNMACC   = 8'd137;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMSAC    = 8'd138;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNMSAC   = 8'd139;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNMADD   = 8'd140;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMSUB    = 8'd141;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNMSUB   = 8'd142;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFSQRT    = 8'd143;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFRSQRT7  = 8'd144;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFREC7    = 8'd145;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFSGNJ    = 8'd146;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFSGNJN   = 8'd147;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFSGNJX   = 8'd148;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFCLASS   = 8'd149;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMERGE   = 8'd150;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFCVT_XU_F = 8'd151;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFCVT_X_F = 8'd152;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFCVT_RTZ_XU_F = 8'd153;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFCVT_RTZ_X_F = 8'd154;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFCVT_F_XU = 8'd155;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFCVT_F_X = 8'd156;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFSLIDE1UP = 8'd157;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFSLIDE1DOWN = 8'd158;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWCVT_F_F = 8'd159;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNCVT_F_F = 8'd160;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWCVT_BF16 = 8'd161;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNCVT_BF16 = 8'd162;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWMACC_BF16 = 8'd163;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VNSRL      = 8'd164;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VNSRA      = 8'd165;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSGTU     = 8'd166;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VMSGT      = 8'd167;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFRSUB     = 8'd168;
// Full vector broadcast, distinct from the element-zero VFMV_S_F transfer.
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFMV_V_F   = 8'd169;
// Base-V mixed-width integer/FP conversions; these do not require FP16.
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWCVT_F_XU = 8'd170;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWCVT_F_X = 8'd171;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNCVT_XU_F = 8'd172;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNCVT_X_F = 8'd173;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNCVT_RTZ_XU_F = 8'd174;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNCVT_RTZ_X_F = 8'd175;
// Standard FP32-to-FP64 widening arithmetic and the remaining base-V
// conversions. Keep existing operation numbers stable for comparison profiles.
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWADD = 8'd176;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWSUB = 8'd177;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWADD_W = 8'd178;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWSUB_W = 8'd179;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWMUL = 8'd180;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWMACC = 8'd181;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWNMACC = 8'd182;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWMSAC = 8'd183;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWNMSAC = 8'd184;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWREDUSUM = 8'd185;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWREDOSUM = 8'd186;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWCVT_XU_F = 8'd187;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWCVT_X_F = 8'd188;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWCVT_RTZ_XU_F = 8'd189;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFWCVT_RTZ_X_F = 8'd190;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNCVT_F_XU = 8'd191;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNCVT_F_X = 8'd192;
localparam logic [RVV_VEC_OP_W-1:0] RVV_VEC_OP_VFNCVT_ROD_F_F = 8'd193;

// Shared quiet FP32 predicates keep scalar helpers and vector operations aligned
// on NaN, signed-zero, and ordering behavior. FP CSR storage is architectural;
// arithmetic exception-flag generation remains a separate datapath feature.
/* verilator lint_off UNUSEDSIGNAL */
function automatic logic rvv_fp_is_nan(input logic [31:0] value);
    return Common_fp_types::fp_is_nan(value);
endfunction

function automatic logic rvv_fp_is_snan(input logic [31:0] value);
    begin
        rvv_fp_is_snan = rvv_fp_is_nan(value) && !value[22];
    end
endfunction

function automatic logic rvv_fp_is_zero(input logic [31:0] value);
    return Common_fp_types::fp_is_zero(value);
endfunction

function automatic logic rvv_fp_equal(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    return Common_fp_types::fp_equal(lhs, rhs);
endfunction

function automatic logic rvv_fp_less_than(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    return Common_fp_types::fp_less_than(lhs, rhs);
endfunction

function automatic logic rvv_fp_less_equal(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    return Common_fp_types::fp_less_equal(lhs, rhs);
endfunction

function automatic logic [31:0] rvv_fp_minimum_number(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    return Common_fp_types::fp_minimum_number(lhs, rhs);
endfunction

function automatic logic [31:0] rvv_fp_maximum_number(
    input logic [31:0] lhs,
    input logic [31:0] rhs
);
    return Common_fp_types::fp_maximum_number(lhs, rhs);
endfunction
/* verilator lint_on UNUSEDSIGNAL */

// Bundles shared across the vector execution and register-file interfaces.
// Keeping these records in the package makes module boundaries compact while
// preserving explicit field names at each producer and consumer.
typedef struct packed {
    logic                         valid;
    logic [RVV_VEC_OP_W-1:0]      op;
    logic [2:0]                   vsew;
    logic [2:0]                   vs1_vsew;
    logic [2:0]                   vs2_vsew;
    logic [2:0]                   vd_vsew;
    logic [RVV_ELEM_OFFSET_W-1:0]  elem_offset;
    logic [RVV_ELEM_OFFSET_W-1:0]  vs1_elem_offset;
    logic [RVV_ELEM_OFFSET_W-1:0]  vs2_elem_offset;
    logic [31:0]                  elem_base;
    logic [31:0]                  total_vl;
    logic [2:0]                   rm;
    logic [RVV_MAX_HW_LANES-1:0]  active;
    // One tile per operand. vs1/vs2/vs3 hold the beat's tile; for the cross-element FP slides
    // (vfslide1up/down) vs2 holds instead the source element each lane selects (gathered tile by
    // tile while the source group is read). mask holds the v0 tile of the beat's mask bits.
    logic [RVV_TILE_BITS-1:0]     vs1;
    logic [RVV_TILE_BITS-1:0]     vs2;
    logic [RVV_TILE_BITS-1:0]     vs3;
    logic [RVV_TILE_BITS-1:0]     mask;
} rvv_vec_exec_req_t;

typedef struct packed {
    // DIV/SQRT and optional shared-FMA reductions use ready/completion.
    // The fixed-latency lane channel below remains unchanged for ordinary FMA,
    // conversion, estimate, and EXP operations.
    logic                         long_ready;
    logic                         long_busy;
    logic                         long_valid;
    logic [RVV_TILE_BITS-1:0]     long_data;
    logic [4:0]                   long_fflags;
    logic                         lane_valid;
    logic [RVV_TILE_BITS-1:0]     lane_data;
    logic [4:0]                   lane_fflags;
    logic                         dot_valid;
    logic [RVV_TILE_BITS-1:0]     dot_data;
    logic [4:0]                   dot_fflags;
    logic                         fast_reduce_valid;
    logic [RVV_TILE_BITS-1:0]     fast_reduce_data;
    logic [4:0]                   fast_reduce_fflags;
    logic                         reduce_valid;
    logic [RVV_TILE_BITS-1:0]     reduce_data;
    logic [4:0]                   reduce_fflags;
} rvv_vec_exec_rsp_t;

// VRF read command: per source role the first physical tile (register * chime + tile) and the
// tile count (LMUL * chime for a whole group); at chime 1 these are the register and LMUL.
typedef struct packed {
    // Compress pairs every data tile with the mask tile covering its elements.
    logic                        vs1_mask_stream;
    logic [2:0]                  vs1_mask_eew;
    logic [RVV_PTILE_W-1:0]       vs1;
    logic [RVV_PTILE_W-1:0]       vs2;
    logic [RVV_PTILE_W-1:0]       vs3;
    logic [RVV_PTILE_W-1:0]       vmask;
    logic [RVV_TCOUNT_W-1:0]      vs1_lmul;
    logic [RVV_TCOUNT_W-1:0]      vs2_lmul;
    logic [RVV_TCOUNT_W-1:0]      vs3_lmul;
    logic [RVV_TCOUNT_W-1:0]      vmask_lmul;
} rvv_vrf_read_req_t;

// One tile per source role. A stream read returns the current beat's tiles; a generic read
// returns the first tile of vs1, vs2 and vs3 and the v0 tile, while every tile of a longer
// source group is also presented once as it arrives (RvvCommonVrf gen_tile_*).
typedef struct packed {
    logic [RVV_TILE_BITS-1:0]     vs1_data;
    logic [RVV_TILE_BITS-1:0]     vs2_data;
    logic [RVV_TILE_BITS-1:0]     vs3_data;
    logic [RVV_TILE_BITS-1:0]     vmask_data;
} rvv_vrf_read_rsp_t;

// One write record. It writes lmul consecutive physical tiles from tile vd on (register * chime +
// tile; at chime 1 the register): the first tile takes data/byte_en and the others write nothing
// (a record may name a group whose other tiles this beat does not touch). copy: a whole-register
// move (vmv<nr>r.v) instead writes every tile from the source group the VRF holds from its
// preceding read, bytes from copy_start on.
typedef struct packed {
    logic                         valid;
    logic [RVV_PTILE_W-1:0]       vd;
    logic [RVV_TCOUNT_W-1:0]      lmul;
    logic                         copy;
    logic [15:0]                  copy_start;
    logic [RVV_TILE_BITS-1:0]     data;
    logic [(RVV_TILE_BITS/8)-1:0] byte_en;
} rvv_vrf_write_t;

typedef struct packed {
    rvv_vrf_write_t               write;
    // The physical write target may advance from one register to the next
    // across vector beats.  Keep the original architectural destination
    // group separately so the final beat can release the full reservation.
    logic [4:0]                   scoreboard_vd;
    logic [3:0]                   scoreboard_lmul;
    logic [31:0]                  trace_id;
    logic [31:0]                  pc;
    logic [31:0]                  insn;
    logic                         trace_valid;
    logic                         is_reduce;
    // A vector instruction reserves its destination once, even when LMUL/VL
    // makes it execute as several physical beats.  Release the scoreboard only
    // after the final beat has reached registered writeback.
    logic                         last_beat;
} rvv_vec_wb_t;

typedef struct packed {
    logic [4:0]  rd;
    logic [4:0]  rs1;
    logic [4:0]  rs2;
    logic [4:0]  rs3;
    logic [2:0]  funct3;
    logic [31:0] imm;
    logic        legal;
    logic        uses_rs1;
    logic        uses_rs2;
    logic        uses_frs1;
    logic        uses_frs2;
    logic        uses_frs3;
    logic        write_rd;
    logic        write_frd;
    logic        alu_src_imm;
    logic        pc_src;
    logic [3:0]  alu_op;
    // Zmmul multiply (funct3[1:0]: 0 MUL, 1 MULH, 2 MULHSU, 3 MULHU).
    logic        int_mul;
    logic        mem_read;
    logic        mem_write;
    logic        mem_data_fp;
    logic [2:0]  load_ext;
    logic [1:0]  store_mask;
    logic        branch;
    logic        jump;
    logic        jalr;
    logic        mret;
    // FENCE (RV32I MISC-MEM, funct3 000): every predecessor and successor set and FENCE.TSO is a
    // full fence; it waits in decode until the core's memory is idle (Rvv_core memory_idle).
    logic        fence;
    logic        csr_en;
    logic [11:0] csr_addr;
    logic [RVV_FP_OP_W-1:0] fp_op;
    // Routes D operations and S<->D conversions through the serial backend;
    // memory uses this bit to identify FLD/FSD. Disabled profiles drive zero.
    logic        fp64;
    logic        fp_hint;
    logic [RVV_VEC_OP_W-1:0] vec_op;
    logic [1:0]  vec_src_mode;
    logic        vec_vm;
    // Memory EEW is encoded independently from SEW. For indexed operations it
    // describes the index elements; data elements continue to use SEW.
    logic [1:0]  vec_mem_mode;
    logic [2:0]  vec_mem_eew;
    logic [3:0]  vec_mem_nf;
    logic        vec_mem_fof;
    logic        vec_mem_mask;
    logic        vec_mem_whole;
    logic        vec_vset_imm_avl;
    logic        vec_vset_rs2_vtype;
    logic        vec_hint;
} rvv_decode_t;

typedef struct packed {
    logic        valid;
    logic [31:0] trace_id;
    logic [31:0] pc;
    logic [31:0] insn;
    logic        pred_taken;
    logic [31:0] pred_pc;
} rvv_if_id_t;

typedef struct packed {
    logic        valid;
    logic [31:0] trace_id;
    logic [31:0] pc;
    logic [31:0] insn;
    logic        pred_taken;
    logic [31:0] pred_pc;
    rvv_decode_t dec;
    // Preserve the architectural signed vlmul encoding. vec_lmul remains the
    // integer register-group span (fractional LMUL therefore occupies one reg).
    logic [3:0]  vec_lmul;
    logic [2:0]  vec_vlmul;
    logic [31:0] vec_vstart;
    logic [31:0] rs1_val;
    logic [31:0] rs2_val;
    // Upper halves are constant zero and pruned when scalar D is disabled.
    logic [63:0] frs1_val;
    logic [63:0] frs2_val;
    logic [63:0] frs3_val;
} rvv_id_ex_t;

typedef struct packed {
    logic        valid;
    logic [31:0] trace_id;
    logic [31:0] pc;
    logic [31:0] insn;
    logic [4:0]  rd;
    logic        write_rd;
    logic [4:0]  frd;
    logic        write_frd;
    logic        mem_read;
    logic        mem_write;
    logic        mem_data_fp;
    logic [2:0]  load_ext;
    logic [1:0]  store_mask;
    logic [31:0] alu_result;
    logic [63:0] fp_result;
    logic        fp_full_width;
    logic [31:0] store_data;
    // Zmmul: carry-save product rows and correction operands (RvvScalarCore MEM stage).
    logic        int_mul;
    logic        int_mul_high;
    logic [1:0]  int_mul_signed;
    logic [127:0] int_mul_rows;
    logic [31:0] int_mul_a;
    logic [31:0] int_mul_b;
} rvv_ex_mem_t;

typedef struct packed {
    logic        valid;
    logic [31:0] trace_id;
    logic [31:0] pc;
    logic [31:0] insn;
    logic [4:0]  rd;
    logic        write_rd;
    logic [31:0] wb_data;
    logic [4:0]  frd;
    logic        write_frd;
    logic [63:0] fp_wb_data;
    logic        fp_full_width;
} rvv_mem_wb_t;

// Helpers shared by Rvv_core and Rvv_vectorMemUnit. Configuration constants of the instantiating
// module are arguments; each module binds them in a local function of the original name, so the
// two modules evaluate one definition.

// Elements of one vector register of vreg_bits bits at element width vsew.
function automatic logic [RVV_ELEM_COUNT_W-1:0] rvv_elems_per_vreg(
    input logic [2:0] vsew,
    input int unsigned vreg_bits
);
    begin
        unique case (vsew)
            3'b000: rvv_elems_per_vreg = RVV_ELEM_COUNT_W'(vreg_bits >> 3);
            3'b001: rvv_elems_per_vreg = RVV_ELEM_COUNT_W'(vreg_bits >> 4);
            3'b011: rvv_elems_per_vreg = RVV_ELEM_COUNT_W'(vreg_bits >> 6);
            default: rvv_elems_per_vreg = RVV_ELEM_COUNT_W'(vreg_bits >> 5);
        endcase
    end
endfunction

// Elements of a beat that starts at elem_base: at most lanes, none past total_elems.
function automatic logic [31:0] vec_beat_vl(
    input logic [31:0] total_elems,
    input logic [31:0] elem_base,
    input int unsigned lanes
);
    int unsigned remaining;
    begin
        if (int'(total_elems) <= int'(elem_base)) begin
            vec_beat_vl = 32'b0;
        end else begin
            remaining = int'(total_elems) - int'(elem_base);
            vec_beat_vl = (remaining > lanes) ? 32'(lanes) : 32'(remaining);
        end
    end
endfunction

// Beat geometry: a beat holds fp64_elements parallel 64-bit elements, one wide element, or one
// element per lane (lanes).
function automatic logic [31:0] rvv_beat_align(
    input logic [31:0] value,
    input logic        parallel64,
    input logic        wide,
    input int unsigned lanes,
    input int unsigned fp64_elements
);
    begin
        if (parallel64) begin
            rvv_beat_align = value & ~32'(fp64_elements-1);
        end else if (wide) begin
            rvv_beat_align = value;
        end else begin
            rvv_beat_align = value & ~32'(lanes-1);
        end
    end
endfunction

function automatic logic [31:0] rvv_beat_elems(
    input logic [31:0] beats,
    input logic        parallel64,
    input logic        wide,
    input int unsigned lanes,
    input int unsigned fp64_elements
);
    begin
        if (parallel64) begin
            rvv_beat_elems = beats * 32'(fp64_elements);
        end else if (wide) begin
            rvv_beat_elems = beats;
        end else begin
            rvv_beat_elems = beats * 32'(lanes);
        end
    end
endfunction

function automatic logic [31:0] rvv_beat_vl_sel(
    input logic [31:0] total_elems,
    input logic [31:0] elem_base,
    input logic        parallel64,
    input logic        wide,
    input int unsigned lanes,
    input int unsigned fp64_elements
);
    begin
        if (parallel64) begin
            rvv_beat_vl_sel = vec_beat_vl(total_elems, elem_base, fp64_elements);
        end else if (wide) begin
            rvv_beat_vl_sel = vec_beat_vl(total_elems, elem_base, 1);
        end else begin
            rvv_beat_vl_sel = vec_beat_vl(total_elems, elem_base, lanes);
        end
    end
endfunction

// A data address in the scratchpad aperture (enabled with the scratchpad organization): the
// aperture of 2^off_w bytes at base.
function automatic logic rvv_tcdm_aperture(
    input logic [31:0] byte_addr,
    input logic        enable,
    input logic [31:0] base,
    input int unsigned off_w
);
    rvv_tcdm_aperture = enable && ((byte_addr >> off_w) == (base >> off_w));
endfunction

// Tile register r in [first, last) (tile register numbers of the common VRF).
function automatic logic rvv_tile_in_range(
    input int unsigned r,
    input int unsigned first,
    input int unsigned last
);
    return r >= first && r < last;
endfunction

endpackage : Rvv_types
/* verilator lint_on DECLFILENAME */
