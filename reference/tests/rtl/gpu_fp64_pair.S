# GPU FP64 directed program "pair" (tests/rtl/gpu_fp64_core_tb.sv +PROGRAM=pair).
# FLEN 64 register pairs: f registers are 32-bit words; a double lives in the pair {f[r+1], f[r]} named by
# its even register r (f[r] bits 31:0). The program checks, per thread:
#  - FLD/FSD move both words; FSW, FMV.X.W and FP32 arithmetic access either word of a pair as a single
#    (every word counts as a NaN-boxed single, no check);
#  - every conversion: FCVT.D.S reads one word (no unboxing; also the odd word of a double), FCVT.S.D
#    writes one word (the other word of its pair keeps its value), FCVT.D.W/WU write a pair, FCVT.W/WU.D,
#    FEQ/FLT/FLE.D and FCLASS.D read pairs (FLT/FLE on doubles that differ only in the low word);
#  - D arithmetic on doubles with nonzero low words;
#  - the hazards of the odd word: an FP32 read of f[r+1] right after a D or FLD write of pair r, an FP32
#    or FLW write of f[r+1] before a D read or an FSD of pair r (also from a slow FDIV.S), and an FP32
#    write of f[r+1] after a D write of pair r (WAW on the odd word);
#  - FP32 arithmetic results beside simple FP writes (the FP_MOVE_PRIORITY path).
# The illegal odd specifiers are the ODD_* variants of the built-in program (same testbench).
# Inputs (written by the TB): A[t] = (double)(t+1) at 0x1800+8t, B[t] = (float)(2t+1) at 0x1a00+4t,
# X[t] = (double)(t+1) + 2^-40 at 0x1b00+8t (nonzero low word). Outputs: 256 bytes per thread at
# 0x2000+256t (layout checked by the TB, check_pair).
.option norvc
.text
    csrr    x6, mhartid
    slli    x7, x6, 3
    li      x1, 0x1800
    add     x1, x1, x7          # &A[t]
    li      x3, 0x1b00
    add     x3, x3, x7          # &X[t]
    slli    x8, x6, 2
    li      x9, 0x1a00
    add     x9, x9, x8          # &B[t]
    slli    x10, x6, 8
    li      x2, 0x2000
    add     x2, x2, x10         # outputs
    li      x11, 2
    li      x22, 0x40000000
    fcvt.d.w f2, x11            # 2.0 (pair 2)
    fld     f4, 0(x3)           # X (pair 4)
    fld     f6, 0(x1)           # A (pair 6)
    # FLD/FSD and FP32 access to the words of a pair.
    fsd     f4, 0(x2)           # 0: X
    fsw     f4, 8(x2)           # 8: X.lo
    fsw     f5, 12(x2)          # 12: X.hi
    fmv.x.w x12, f5
    sw      x12, 16(x2)         # 16: X.hi
    fmv.x.w x13, f4
    sw      x13, 20(x2)         # 20: X.lo
    fsgnjn.s f1, f7, f7         # FP32 operation on the odd word of A
    fsw     f1, 24(x2)          # 24: A.hi ^ sign
    # Conversions.
    flw     f9, 0(x9)           # B into the odd word of pair 8
    fcvt.d.s f8, f9             # FCVT.D.S from an odd single
    fsd     f8, 32(x2)          # 32: (double)(2t+1)
    fcvt.d.s f10, f5            # FCVT.D.S of X.hi as a single (no unboxing)
    fsd     f10, 40(x2)         # 40: (double)float(X.hi)
    fcvt.d.w f12, x11           # pair 12 = 2.0
    fcvt.s.d f13, f6            # FCVT.S.D writes only f13
    fsd     f12, 48(x2)         # 48: {f32(t+1), 0}
    fcvt.w.d x14, f6
    sw      x14, 56(x2)         # 56: t+1
    fcvt.wu.d x15, f6
    sw      x15, 60(x2)         # 60: t+1
    li      x16, -3
    fcvt.d.wu f14, x16
    fsd     f14, 64(x2)         # 64: 4294967293.0
    fcvt.d.w f16, x16
    fsd     f16, 72(x2)         # 72: -3.0
    feq.d   x17, f4, f4
    sw      x17, 80(x2)         # 80: 1
    flt.d   x18, f6, f4
    sw      x18, 84(x2)         # 84: 1 (A < X: only the low words differ)
    fle.d   x19, f4, f6
    sw      x19, 88(x2)         # 88: 0
    fclass.d x20, f16
    sw      x20, 92(x2)         # 92: 0x002 (negative normal)
    # D arithmetic with nonzero low words.
    fmadd.d f18, f4, f2, f4
    fsd     f18, 96(x2)         # 96: 3X
    fsub.d  f20, f4, f6
    fsd     f20, 104(x2)        # 104: 2^-40
    # (a) FP32 reads of the odd word right after a D write of the pair.
    fadd.d  f22, f4, f4
    fsw     f23, 112(x2)        # 112: (2X).hi
    fmv.x.w x21, f23
    sw      x21, 116(x2)        # 116: (2X).hi
    fsgnjn.s f1, f23, f23
    fsw     f1, 120(x2)         # 120: (2X).hi ^ sign
    # (b) An FP32 write of the odd word before a D read of the pair.
    fld     f24, 0(x3)
    fmv.w.x f25, x22
    fadd.d  f26, f24, f2
    fsd     f26, 128(x2)        # 128: double({0x40000000, X.lo}) + 2.0
    # (c) An FP32 write of the odd word after a D write of the pair (WAW on the odd word).
    fadd.d  f28, f4, f6
    fmv.w.x f29, x22
    fsd     f28, 136(x2)        # 136: {0x40000000, (X+A).lo}
    # (d) A slow FP32 write of the odd word before a D write of the pair (WAW: the D result is last).
    fdiv.s  f31, f9, f9
    fsgnj.d f30, f6, f6
    fsd     f30, 144(x2)        # 144: A
    # (f) An FLW of the odd word before an FSD of the pair.
    fld     f10, 0(x1)
    flw     f11, 0(x9)
    fsd     f10, 152(x2)        # 152: {B, A.lo}
    # (g) A slow FP32 write of the odd word before an FSD of the pair.
    fcvt.d.w f12, x11
    fdiv.s  f13, f9, f9
    fsd     f12, 160(x2)        # 160: {0x3f800000, 0}
    # (h) A slow FP32 write of the odd word before a D read of the pair.
    fld     f14, 0(x3)
    fdiv.s  f15, f9, f9
    fadd.d  f16, f14, f14
    fsd     f16, 168(x2)        # 168: 2 * double({0x3f800000, X.lo})
    # D results read by D instructions; MIN/MAX/SGNJ on pairs.
    fadd.d  f18, f4, f4
    fmul.d  f20, f18, f2
    fsd     f20, 176(x2)        # 176: 4X
    fmin.d  f22, f4, f6
    fsd     f22, 184(x2)        # 184: A
    fmax.d  f24, f6, f4
    fsd     f24, 192(x2)        # 192: X
    fcvt.d.w f26, x16
    fsgnjx.d f28, f6, f26
    fsd     f28, 200(x2)        # 200: -A
    # FP32 arithmetic results beside simple FP writes (FMV.W.X, sign injection, MIN) on odd words, where
    # FP_MOVE_PRIORITY lets the simple write go before the waiting result (f9 = B again: FCVT.D.S above wrote
    # the pair f8/f9).
    flw     f9, 0(x9)
    fmadd.s f1, f9, f9, f9
    fmv.w.x f3, x22
    fmul.s  f19, f9, f9
    fsgnjn.s f21, f9, f9
    fadd.s  f23, f9, f9
    fmv.w.x f25, x22
    fmin.s  f27, f9, f1
    fsw     f1, 216(x2)         # 216: (2t+1)(2t+2)
    fsw     f3, 220(x2)         # 220: 0x40000000
    fsw     f19, 224(x2)        # 224: (2t+1)^2
    fsw     f21, 228(x2)        # 228: -(2t+1)
    fsw     f23, 232(x2)        # 232: 2(2t+1)
    fsw     f25, 236(x2)        # 236: 0x40000000
    fsw     f27, 240(x2)        # 240: 2t+1
    # (e) An FP32 read of the odd word right after an FLD of the pair.
    fld     f8, 0(x1)
    fsw     f9, 208(x2)         # 208: A.hi
    ebreak
