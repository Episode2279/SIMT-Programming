// Shared operation ABI. Encodings intentionally match Rvv_fp64_serial_types.
// Classification/conversion operate on raw IEEE encodings; architectural NaN
// boxing and scalar/vector destination routing belong to the core adapters.
package Common_fp64_types;
    typedef enum logic [4:0] {
        FP64_ADD, FP64_SUB, FP64_MUL, FP64_MADD, FP64_MSUB,
        FP64_NMSUB, FP64_NMADD, FP64_DIV, FP64_SQRT,
        FP64_SGNJ, FP64_SGNJN, FP64_SGNJX, FP64_MIN, FP64_MAX,
        FP64_EQ, FP64_LT, FP64_LE, FP64_CLASS,
        FP64_FROM_INT, FP64_TO_INT, FP64_FROM_F32, FP64_TO_F32,
        FP64_TO_F32_ROD, FP64_NE, FP64_GT, FP64_GE,
        FP64_FROM_INT_F32
    } fp64_op_t;
endpackage
