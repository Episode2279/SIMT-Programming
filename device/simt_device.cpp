// The SIMT device model: the Verilated core (rtl/GPU-RTL/GpuPartitionedCore.sv) and its main
// memory behind the small C interface of simt_device.h.
//
// Adapted from the upstream harness workloads/runtime/external_sim.cpp (kept verbatim in
// reference/): the memory timing in tick() is the same -- addresses are sampled before the
// clock edge, read data is delivered after it, like a synchronous RAM.
//
// What is added for teaching:
//   * a library interface instead of a command line (the host runtime owns the device);
//   * MMIO words served by the harness: UART, region-of-interest marker, cycle counter;
//   * diagnosis of a run that does not end (all threads halted, deadlock, RTL assertion),
//     with the PC of every thread;
//   * issue statistics (how many lanes each issued instruction really used), optional
//     per-instruction issue log and optional VCD waveform.
#include "VGpu_partitionedCore.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif
#include "counter_sets.hpp"
#include "simt_device.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifndef SIMT_MAIN_BYTES
#error "build this file through `make device` (simtlab/build.py passes the configuration)"
#endif

using Core = VGpu_partitionedCore;

// ---------------------------------------------------------------------------------------------
// Wide Verilator ports are arrays of 32-bit words; narrow ones are integers.
template <class T> static uint64_t field(const T &packed, unsigned bit, unsigned width) {
    if constexpr (std::is_integral_v<T>) {
        return (uint64_t(packed) >> bit) & (width >= 64 ? ~0ull : ((1ull << width) - 1));
    } else {
        uint64_t out = 0;
        for (unsigned i = 0; i < width; ++i) {
            const unsigned b = bit + i;
            out |= uint64_t((packed[b / 32] >> (b % 32)) & 1u) << i;
        }
        return out;
    }
}
template <class T> static void set_word(T &packed, unsigned word, uint32_t value) {
    if constexpr (std::is_integral_v<T>) {
        const uint64_t mask = uint64_t{0xffffffff} << (32 * word);
        packed = T((uint64_t(packed) & ~mask) | (uint64_t(value) << (32 * word)));
    } else {
        packed[word] = value;
    }
}

// An RTL assertion ($fatal, $stop, a failed assert) must not kill the host program (which may
// be a Python interpreter): Verilator calls these hooks, and we unwind to simt_dev_run().
struct RtlAbort : std::runtime_error {
    using std::runtime_error::runtime_error;
};
void vl_fatal(const char *filename, int linenum, const char *hier, const char *msg) {
    std::ostringstream text;
    text << "RTL assertion: " << msg << " (" << filename << ":" << linenum << ", " << hier << ")";
    throw RtlAbort(text.str());
}
void vl_stop(const char *filename, int linenum, const char *hier) {
    vl_fatal(filename, linenum, hier, "$stop");
}

// ---------------------------------------------------------------------------------------------
static const simt_info INFO = {
    SIMT_CONFIG_NAME, SIMT_LANES, SIMT_PARTITIONS, SIMT_THREADS, SIMT_THREADS_PER_WARP, SIMT_MEM_LATENCY,
    SIMT_MAIN_BYTES, SIMT_DATA_BASE, SIMT_HEAP_START, SIMT_HEAP_END, SIMT_STACK_TOP, SIMT_STACK_BYTES,
    SIMT_TOHOST, SIMT_UART, SIMT_MARK, SIMT_CYCLE, VM_TRACE, SIMT_CONFIG_PATH,
};

// Issue statistics from the debug ports of the top (o_dbg_issue_*): one event per warp-level
// instruction that leaves an instruction buffer, with the mask of lanes that execute it.
// (Simplified from the upstream observer, reference/tests/assumption1/gpu_issue_observer.hpp.)
struct IssueStats {
    unsigned partitions = 0, slices = 0, lanes = 0, beats = 0, insn_addr = 0, sl = 0, warp_w = 1;
    uint64_t instructions = 0, threads = 0, partial = 0, yields = 0;
    std::vector<uint64_t> hist;         // hist[n]: issues that executed n threads
    FILE *log = nullptr;

    void configure(const Core &top) {
        const uint64_t cfg = field(top.o_dbg_issue_cfg, 0, 48);
        partitions = cfg & 0xff; slices = (cfg >> 8) & 0xff; lanes = (cfg >> 16) & 0xff;
        beats = (cfg >> 24) & 0xff; insn_addr = (cfg >> 32) & 0xff;
        sl = lanes * beats;
        warp_w = 1; while ((1u << warp_w) < slices) ++warp_w;
        hist.assign(sl + 1, 0);
        instructions = threads = partial = yields = 0;
    }
    void issue(uint64_t cycle, bool roi, unsigned p, unsigned warp, unsigned pc, uint64_t mask, int kind) {
        if (log) std::fprintf(log, "%llu %u %u %x %llx %d\n", (unsigned long long)cycle, p, warp, pc,
                              (unsigned long long)mask, kind);
        if (!roi) return;
        const unsigned n = __builtin_popcountll(mask);
        ++instructions; threads += n; ++hist[n > sl ? sl : n];
        partial += n < sl;
        yields += kind == 2;
    }
    // Returns true when anything was issued in this cycle (progress, for the deadlock watchdog).
    bool sample(const Core &top, uint64_t cycle, bool roi) {
        bool any = false;
        for (unsigned p = 0; p < partitions; ++p) {
            if (field(top.o_dbg_issue_pop_valid, p, 1)) {
                any = true;
                issue(cycle, roi, p, field(top.o_dbg_issue_pop_stream, p * warp_w, warp_w),
                      field(top.o_dbg_issue_pop_pc, p * insn_addr, insn_addr),
                      field(top.o_dbg_issue_pop_mask, p * sl, sl), 0);
            }
            if (field(top.o_dbg_issue_pop2_valid, p, 1)) {
                any = true;
                issue(cycle, roi, p, field(top.o_dbg_issue_pop2_stream, p * warp_w, warp_w),
                      field(top.o_dbg_issue_pop2_pc, p * insn_addr, insn_addr),
                      field(top.o_dbg_issue_pop2_mask, p * sl, sl), 1);
            }
            if (field(top.o_dbg_issue_yield_valid, p, 1)) {
                any = true;
                issue(cycle, roi, p, field(top.o_dbg_issue_yield_stream, p * warp_w, warp_w),
                      field(top.o_dbg_issue_yield_pc, p * insn_addr, insn_addr),
                      field(top.o_dbg_issue_yield_mask, p * sl, sl), 2);
            }
        }
        return any;
    }
};

struct simt_device {
    std::vector<uint32_t> mem = std::vector<uint32_t>(SIMT_MAIN_BYTES / 4, 0);
    std::string console, stats = "{}", error, trace_path, issue_path;
};

static bool in_range(uint32_t addr, uint32_t bytes) {
    return uint64_t(addr) + bytes <= SIMT_MAIN_BYTES;
}

// One clock cycle.  `events` collects what the program wrote to the MMIO words in this cycle.
struct Events {
    bool mark_open = false, mark_close = false;
};
static void tick(Core &top, simt_device &dev, uint64_t cycle, Events &events
#if VM_TRACE
                 , VerilatedVcdC *vcd, uint64_t &wave_time
#endif
) {
    auto &mem = dev.mem;
    constexpr unsigned LINE_WORDS = SIMT_LINE_BYTES / 4;
    top.i_clk = 0;
    top.eval();
#if VM_TRACE
    if (vcd) vcd->dump(wave_time++);       // waveform time: two steps per clock cycle, reset included
#endif
    // The cycle counter word: a load of it returns the cycle in which the memory served it.
    mem[SIMT_CYCLE / 4] = uint32_t(cycle);
    // Sample the addresses and the old memory contents before the edge.
    std::array<uint32_t, SIMT_FETCH_WORDS> next_i{};
    std::array<uint32_t, LINE_WORDS> next_d{};
    for (unsigned w = 0; w < SIMT_FETCH_WORDS; ++w)
        next_i[w] = mem[field(top.o_ext_imem_raddr, w * (SIMT_INSN_ADDR_BITS - 2), SIMT_INSN_ADDR_BITS - 2)];
    for (unsigned w = 0; w < LINE_WORDS; ++w)
        next_d[w] = mem[(uint64_t(top.o_ext_dmem_raddr) * LINE_WORDS + w) % mem.size()];
    if (top.i_rst && top.o_ext_dmem_we) {
        const uint64_t strobe = field(top.o_ext_dmem_wstrb, 0, SIMT_LINE_BYTES);
        for (unsigned byte = 0; byte < SIMT_LINE_BYTES; ++byte) {
            if (!((strobe >> byte) & 1)) continue;
            const uint32_t address = uint32_t(top.o_ext_dmem_waddr) * SIMT_LINE_BYTES + byte;
            const uint32_t value = uint32_t(field(top.o_ext_dmem_wdata, 8 * byte, 8));
            auto &word = mem[(address / 4) % mem.size()];
            const unsigned shift = (address % 4) * 8;
            word = (word & ~(0xffu << shift)) | (value << shift);
            if (address == SIMT_UART) dev.console.push_back(char(value));
            if (address == SIMT_MARK) (value == 1 ? events.mark_open : events.mark_close) |= (value == 1 || value == 2);
        }
    }
    top.i_clk = 1;
    top.eval();
    // Deliver the read data after the edge (synchronous RAM).
    for (unsigned w = 0; w < SIMT_FETCH_WORDS; ++w) set_word(top.i_ext_imem_rdata, w, next_i[w]);
    for (unsigned w = 0; w < LINE_WORDS; ++w) set_word(top.i_ext_dmem_rdata, w, next_d[w]);
    top.eval();
#if VM_TRACE
    if (vcd) vcd->dump(wave_time++);
#endif
}

static std::string thread_report(const Core &top) {
    std::ostringstream out;
    // The debug ports are partition-major; mhartid is partition*4 + slice*LANES + lane (GpuCore.sv).
    const unsigned slices = SIMT_THREADS / SIMT_LANES;
    std::vector<std::string> lines(SIMT_THREADS);
    for (unsigned t = 0; t < SIMT_THREADS; ++t) {
        const unsigned pc = field(top.o_dbg_lane_pc, t * SIMT_INSN_ADDR_BITS, SIMT_INSN_ADDR_BITS);
        const bool halted = field(top.o_dbg_halted, t, 1);
        const unsigned partition = t / (slices * 4), slice = (t / 4) % slices, lane = t % 4;
        const unsigned hart = partition * 4 + slice * SIMT_LANES + lane;
        std::ostringstream line;
        line << "  thread " << hart << ": pc=0x" << std::hex << pc << (halted ? " halted" : " running") << "\n";
        lines[hart] = line.str();
    }
    for (const auto &line : lines) out << line;
    return out.str();
}

extern "C" {

simt_device *simt_dev_open(void) { return new simt_device; }
void simt_dev_close(simt_device *dev) { delete dev; }
const simt_info *simt_dev_info(void) { return &INFO; }

int simt_dev_write(simt_device *dev, uint32_t addr, const void *src, uint32_t bytes) {
    if (!in_range(addr, bytes)) return -1;
    std::memcpy(reinterpret_cast<uint8_t *>(dev->mem.data()) + addr, src, bytes);
    return 0;
}
int simt_dev_read(simt_device *dev, uint32_t addr, void *dst, uint32_t bytes) {
    if (!in_range(addr, bytes)) return -1;
    std::memcpy(dst, reinterpret_cast<const uint8_t *>(dev->mem.data()) + addr, bytes);
    return 0;
}
int simt_dev_fill(simt_device *dev, uint32_t addr, uint8_t value, uint32_t bytes) {
    if (!in_range(addr, bytes)) return -1;
    std::memset(reinterpret_cast<uint8_t *>(dev->mem.data()) + addr, value, bytes);
    return 0;
}

const char *simt_dev_console(simt_device *dev) { return dev->console.c_str(); }
const char *simt_dev_stats_json(simt_device *dev) { return dev->stats.c_str(); }
const char *simt_dev_error(simt_device *dev) { return dev->error.c_str(); }

int simt_dev_trace(simt_device *dev, const char *vcd_path) {
    dev->trace_path = vcd_path ? vcd_path : "";
    return (VM_TRACE || !vcd_path) ? 0 : -1;
}
int simt_dev_issue_log(simt_device *dev, const char *path) {
    dev->issue_path = path ? path : "";
    return 0;
}

int simt_dev_run(simt_device *dev, uint64_t max_cycles, simt_result *result) {
    simt_result r{};
    dev->console.clear();
    dev->error.clear();
    dev->stats = "{}";
    if (!max_cycles) max_cycles = SIMT_DEFAULT_MAX_CYCLES;
    // A fresh model for every run: the same program always takes the same number of cycles.
    auto context = std::make_unique<VerilatedContext>();
    const char *arguments[] = {"simt"};   // the RTL reads +plusargs (none: its debug traces stay off)
    context->commandArgs(1, arguments);
    auto top = std::make_unique<Core>(context.get());
    IssueStats issues;
#if VM_TRACE
    std::unique_ptr<VerilatedVcdC> vcd;
    if (!dev->trace_path.empty()) {
        context->traceEverOn(true);
        vcd = std::make_unique<VerilatedVcdC>();
        top->trace(vcd.get(), 99);
        vcd->open(dev->trace_path.c_str());
    }
    uint64_t wave_time = 0;
#define SIMT_VCD , vcd.get(), wave_time
#else
#define SIMT_VCD
#endif
    if (!dev->issue_path.empty()) issues.log = std::fopen(dev->issue_path.c_str(), "w");
    uint64_t cycle = 0, roi_start = 0, roi_end = 0, last_progress = 0;
    bool roi_open = false, roi_seen = false;
    std::vector<uint32_t> measure_start, measure_end;
    std::string measure_fields;
    try {
        Events ignored;
        top->i_rst = 0;                       // active-low reset
        top->i_imem_we = top->i_dmem_we = 0;
        top->i_imem_waddr = top->i_imem_wdata = 0;
        top->i_dmem_waddr = top->i_dmem_wdata = 0;
        for (int i = 0; i < 4; ++i) tick(*top, *dev, 0, ignored SIMT_VCD);
        top->i_rst = 1;
        issues.configure(*top);
        const counter_sets::Layout layout(top->o_measure_layout,
                                          counter_sets::port_words<decltype(top->o_measure)>());
        measure_start = layout.sample(top->o_measure);
        r.status = SIMT_RUN_TIMEOUT;
        for (cycle = 1; cycle <= max_cycles; ++cycle) {
            Events events;
            tick(*top, *dev, cycle, events SIMT_VCD);
            if (events.mark_open && !roi_seen) {
                // The program asks for a region of interest: forget what was counted before it.
                roi_seen = roi_open = true;
                roi_start = cycle;
                issues.configure(*top);
                measure_start = layout.sample(top->o_measure);
            }
            if (issues.sample(*top, cycle, roi_open || !roi_seen)) last_progress = cycle;
            if (events.mark_close && roi_open) {
                roi_open = false;
                roi_end = cycle;
                measure_end = layout.sample(top->o_measure);
            }
            if (top->o_tohost_valid) {
                r.status = SIMT_RUN_OK;
                r.tohost = top->o_tohost_data;
                break;
            }
            const uint64_t all = SIMT_THREADS >= 64 ? ~0ull : ((1ull << SIMT_THREADS) - 1);
            if (field(top->o_dbg_halted, 0, SIMT_THREADS > 64 ? 64 : SIMT_THREADS) == all && cycle > last_progress + 64) {
                r.status = SIMT_RUN_HALTED;
                dev->error = "every thread halted (illegal instruction, misaligned or out-of-range memory access, "
                             "ebreak) before the program wrote tohost\n" + thread_report(*top);
                break;
            }
            if (cycle > last_progress + SIMT_STALL_CYCLES) {
                r.status = SIMT_RUN_STALLED;
                dev->error = "no instruction issued for " + std::to_string(SIMT_STALL_CYCLES) +
                             " cycles (deadlock: a barrier or a collective some thread never reaches?)\n" +
                             thread_report(*top);
                break;
            }
        }
        if (r.status == SIMT_RUN_TIMEOUT) {
            cycle = max_cycles;
            dev->error = "cycle limit reached (" + std::to_string(max_cycles) + "; raise it with --max-cycles, "
                     "SIMT_MAX_CYCLES or the max_cycles launch option)\n" + thread_report(*top);
        }
        if (roi_open || !roi_seen) measure_end = layout.sample(top->o_measure);
        std::ostringstream fields;
        layout.write_fields(fields, measure_start, measure_end);
        measure_fields = fields.str();
        // top->final() is not called: the RTL's final blocks only print upstream research counters.
    } catch (const RtlAbort &abort) {
        r.status = SIMT_RUN_FATAL;
        dev->error = std::string(abort.what()) + "\n";
    } catch (const std::exception &error) {
        r.status = SIMT_RUN_FATAL;
        dev->error = std::string(error.what()) + "\n";
    }
#if VM_TRACE
    if (vcd) vcd->close();
#endif
    if (issues.log) std::fclose(issues.log);
    r.cycles = cycle;
    r.roi_cycles = roi_seen ? (roi_open ? cycle - roi_start : roi_end - roi_start) : cycle;
    r.instructions = issues.instructions;
    r.thread_instructions = issues.threads;

    static const char *const STATUS[] = {"ok", "timeout", "halted", "stalled", "fatal"};
    std::ostringstream s;
    s << "{\"status\":\"" << STATUS[r.status] << "\",\"tohost\":" << r.tohost << ",\"cycles\":" << r.cycles
      << ",\"roi_cycles\":" << r.roi_cycles << ",\"roi_marked\":" << (roi_seen ? "true" : "false")
      << ",\"threads\":" << SIMT_THREADS << ",\"lanes\":" << SIMT_LANES
      << ",\"threads_per_warp\":" << SIMT_THREADS_PER_WARP
      << ",\"instructions\":" << issues.instructions << ",\"thread_instructions\":" << issues.threads
      << ",\"partial_issues\":" << issues.partial << ",\"yields\":" << issues.yields << ",\"issue_hist\":[";
    for (size_t i = 0; i < issues.hist.size(); ++i) s << (i ? "," : "") << issues.hist[i];
    s << "]" << measure_fields << "}";
    dev->stats = s.str();
    if (result) *result = r;
    return r.status;
}

}  // extern "C"
