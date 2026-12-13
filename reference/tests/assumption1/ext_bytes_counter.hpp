// External bytes of the core's main memory, counted where the models move them: the data side at the
// bandwidth limiters of the external-memory models (rtl-common/lsu/CommonBwLimiter.sv, CommonBwShared.sv)
// and the instruction cache's refill beats at its refill model (rtl-common/icache/CommonIcacheBacking.sv).
// A model built with +define+COMMON_EXT_BYTES_DPI (and the harness compiled with -DCOMMON_EXT_BYTES_DPI)
// reports every transferred beat through the DPI import common_ext_bytes(bytes, kind), kind 0 data read,
// 1 data write, 2 instruction refill read, so every organization is counted by the same rule. The harness
// takes a snapshot when the window opens and when it closes, as for o_measure, and writes the [measure]
// fields ext_read_bytes, ext_write_bytes and ext_bytes_per_cycle (data read plus data write over
// kernel_span_cycles), ext_iread_bytes (instruction refill bytes of the window), and the whole-program
// totals at the end of the run, ext_read_bytes_program, ext_write_bytes_program and
// ext_iread_bytes_program. Without the define this header adds nothing.
#pragma once
#ifdef COMMON_EXT_BYTES_DPI
#include <cstdint>
#include <iomanip>
#include <ostream>

namespace ext_bytes {
struct Snapshot {
    uint64_t read = 0, write = 0, iread = 0;
};
inline Snapshot totals;
inline Snapshot now() { return totals; }
inline void write_fields(std::ostream& out, const Snapshot& start, const Snapshot& end, uint64_t span) {
    const uint64_t read = end.read - start.read, write = end.write - start.write, iread = end.iread - start.iread;
    const auto flags = out.flags();
    const auto precision = out.precision();
    out << std::dec << ",\"ext_read_bytes\":" << read << ",\"ext_write_bytes\":" << write
        << ",\"ext_bytes_per_cycle\":" << std::fixed << std::setprecision(6)
        << (span ? double(read + write) / double(span) : 0.0);
    out.flags(flags);
    out.precision(precision);
    out << std::dec << ",\"ext_iread_bytes\":" << iread << ",\"ext_read_bytes_program\":" << totals.read
        << ",\"ext_write_bytes_program\":" << totals.write << ",\"ext_iread_bytes_program\":" << totals.iread;
    out.flags(flags);
}
}  // namespace ext_bytes

extern "C" void common_ext_bytes(unsigned int bytes, unsigned char kind) {
    (kind == 2 ? ext_bytes::totals.iread : kind == 1 ? ext_bytes::totals.write : ext_bytes::totals.read) += bytes;
}
#endif
