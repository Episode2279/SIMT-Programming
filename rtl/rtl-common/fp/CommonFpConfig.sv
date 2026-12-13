// Compile-time arithmetic configuration. Staging records any overrides and hashes.
// COMMON_FP_SEMANTICS:
// 0: preserve each ISA adapter's historical arithmetic behaviour (reproduction only).
// 1: shared RNE/no-flags FMA experiment (NOT a full-ISA configuration).
// 2: common rm/flags datapaths plus per-thread FP CSRs in the threaded cores.
// 2 is the default for every build since 2026-10-27 (unified semantics).
// COMMON_FP_STRICT_IEEE (since 2026-11-09):
// 1: every FP32 FMA (vector/scalar/GPU/MIMD lanes, reduction-tree adders and the DIV/SQRT
//    micro-operations) uses the pipelined IEEE binary32 datapath, with tininess after
//    rounding as RISC-V requires; the default for every build.
// 0: the portable datapath with tininess before rounding, IEEE only where a core forces it
//    (RVV with ENABLE_V10_SEMANTICS, MIMD with VERIFY_IEEE_FP32): the selection before
//    2026-11-09 (reproduction only).
// The IEEE datapath applies under COMMON_FP_SEMANTICS 2; the historical semantics 0 and 1 keep
// their portable arithmetic (COMMON_FP_IEEE_FMA, the derived default, is then 0).
/* verilator lint_off DECLFILENAME */
package Common_fp_config;
    localparam int unsigned COMMON_FP_BACKEND = 0; // PORTABLE_RTL
    localparam int unsigned COMMON_FP_SEMANTICS = 2; // COMMON_RM_FLAGS
    localparam int unsigned COMMON_FP_STRICT_IEEE = 1; // IEEE binary32 FMA
    // Default of STRICT_IEEE and TININESS_AFTER_ROUNDING in the FMA modules (derived).
    localparam bit COMMON_FP_IEEE_FMA = (COMMON_FP_STRICT_IEEE != 0) && (COMMON_FP_SEMANTICS == 2);
    // Pipeline stages of the FP32 FMA in every core (the three-core standard): each core sizes its
    // FMA pipeline, completion tracking and FMA-derived latencies from this one value.
    localparam int unsigned COMMON_FMA_STAGES = 5;
endpackage
