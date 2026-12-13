// Ideal-memory variant of workloads/runtime/external_sim.cpp (11-07 unlimited-bandwidth special case):
// cores built with IDEAL_MEM=1 (rtl-common/lsu/CommonGlobalLsu.sv, g_ideal) read and write the data memory
// below directly through DPI, any number of lanes and LSUs per cycle; marker stores are observed there.
// Everything else is identical to the external-memory harness.
// Common synchronous external-memory testbench for the exact ASIC core tops.
// No RTL debug/trace taps are needed: correctness is reported through tohost.
#if defined(CORE_RVV)
#include "VRvv_core.h"
using Core = VRvv_core;
#elif defined(CORE_CARILLON)
#include "VCarillon_core.h"
using Core = VCarillon_core;
#elif defined(CORE_GPU_PARTITIONED)
#include "VGpu_partitionedCore.h"
using Core = VGpu_partitionedCore;
#elif defined(CORE_GPU)
#include "VGpu_core.h"
using Core = VGpu_core;
#else
#error Select CORE_RVV, CORE_CARILLON or CORE_GPU
#endif
#include "verilated.h"
#include "../../rtl-common/measure/counter_sets.hpp"
#ifdef RVV_RF_COUNTERS
#ifndef CORE_RVV
#error RVV_RF_COUNTERS requires CORE_RVV
#endif
#include "VRvv_core___024root.h"
static uint64_t rvv_rf_counter(const Core& top, unsigned index) {
    const auto& values = top.rootp->Rvv_core__DOT__g_common_vrf__DOT__u_common_vrf__DOT__measure;
    return uint64_t(values[2 * index]) | (uint64_t(values[2 * index + 1]) << 32);
}
#endif
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <type_traits>
#ifdef RF_STAGE1_OBSERVE
#include "rf_stage1_observer.hpp"
#endif
#ifndef MEM_LINE_BYTES
#define MEM_LINE_BYTES 16
#endif
// One main memory per core (one address space, one image): the instruction port and the data port of
// the core top are two ports of the array below. MAIN_BYTES is the main memory; INSN_ADDR_BITS the
// instruction side's byte-address width (the whole main memory or its code region from address 0).
// The instruction side does not observe stores (no self-modifying code).
#ifndef MAIN_BYTES
#define MAIN_BYTES 131072
#endif
#ifndef INSN_ADDR_BITS
#define INSN_ADDR_BITS 17
#endif
static_assert(MAIN_BYTES >= 131072 && MAIN_BYTES <= 2097152 && (MAIN_BYTES & (MAIN_BYTES - 1)) == 0);
static_assert((uint64_t{1} << INSN_ADDR_BITS) <= MAIN_BYTES);
#ifndef FETCH_WORDS
#ifdef CORE_CARILLON
#define FETCH_WORDS 4
#else
#define FETCH_WORDS 1
#endif
#endif
static_assert(MEM_LINE_BYTES == 16 || MEM_LINE_BYTES == 32 || MEM_LINE_BYTES == 64);
template<class T> static uint32_t packed_field(const T& packed, unsigned bit, unsigned width) {
    const uint32_t mask=(uint32_t{1}<<width)-1;
    if constexpr (std::is_integral_v<T>) return uint32_t(uint64_t(packed)>>bit)&mask;
    else {
        const unsigned word=bit/32, offset=bit%32;
        uint32_t value=packed[word]>>offset;
        if(offset+width>32) value|=packed[word+1]<<(32-offset);
        return value&mask;
    }
}
template<class T> static void set_word(T& packed,unsigned word,uint32_t value) {
    if constexpr (std::is_integral_v<T>) {
        const uint64_t mask=uint64_t{0xffffffff}<<(32*word);
        packed=T((uint64_t(packed)&~mask)|(uint64_t(value)<<(32*word)));
    } else packed[word]=value;
}
#ifdef PASSIVE_AUDIT
#if MEM_LINE_BYTES != 16 || defined(CORE_GPU_PARTITIONED)
#error The legacy passive LSU observer supports only P4/16-byte memory; use width-aware measurements
#endif
#include "passive_lsu_audit.h"
static PassiveLsuAudit* passive_audit = nullptr;
#endif

static std::string arg(int argc, char** argv, const std::string& name, bool required = true) {
    const auto prefix = "+" + name + "=";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]).rfind(prefix, 0) == 0)
            return std::string(argv[i]).substr(prefix.size());
    if (required) throw std::runtime_error("Missing " + prefix);
    return "";
}

static std::vector<uint32_t> load(const std::string& path, size_t capacity_bytes) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot read " + path);
    std::vector<uint32_t> words;
    std::string line;
    while (std::getline(in, line)) {
        line = line.substr(0, line.find_first_of("#;"));
        std::istringstream tokens(line);
        std::string token;
        while (tokens >> token) {
            size_t used;
            const auto value = std::stoul(token, &used, 16);
            if (used != token.size() || value > 0xffffffffUL)
                throw std::runtime_error("Invalid word in " + path);
            words.push_back(static_cast<uint32_t>(value));
        }
    }
    if (words.size() > capacity_bytes / 4) throw std::runtime_error("Image exceeds configured memory capacity");
    words.resize(capacity_bytes / 4, 0);
    return words;
}

struct Markers {
    uint32_t start_addr=0, end_addr=0;
    unsigned threads=0;
    uint64_t starts=0, ends=0;
};
// All per-thread marker bits; 64 threads (GPU N64, 11-06) would overflow a 64-bit shift.
static uint64_t marker_mask(unsigned threads) {
    return threads >= 64 ? ~uint64_t{0} : (uint64_t{1} << threads) - 1;
}

// Fault injection of the main-memory checks (+MAIN_MEMORY_MUTANT; tools/lib/kernel_images.py, case
// mainmem): 1 gives the data port its own array without the code region (the lower half of the memory),
// 2 drops the top bit of the data port's word address. Either must make the main-memory probe fail.
static unsigned main_memory_mutant = 0;
static std::vector<uint32_t> mutant_data;
static std::vector<uint32_t>& data_port(std::vector<uint32_t>& mem) {
    return main_memory_mutant == 1 ? mutant_data : mem;
}
static size_t data_word(size_t word) { return main_memory_mutant == 2 ? word % (MAIN_BYTES / 8) : word; }

static std::vector<uint32_t>* ideal_dmem = nullptr;   // the main memory (DPI data port)
static Markers* ideal_markers = nullptr;
extern "C" int ideal_dmem_read(int byte_addr) {
    return static_cast<int>(ideal_dmem->at(data_word(static_cast<uint32_t>(byte_addr) / 4)));
}
extern "C" void ideal_dmem_write(int byte_addr, int data, int byte_mask) {
    const uint32_t address = static_cast<uint32_t>(byte_addr), value = static_cast<uint32_t>(data);
    const uint32_t bytes = static_cast<uint32_t>(byte_mask) & 15;
    if (ideal_markers && bytes == 15 && value == 1) {
        if (address >= ideal_markers->start_addr && address < ideal_markers->start_addr+4*ideal_markers->threads)
            ideal_markers->starts |= uint64_t{1} << ((address-ideal_markers->start_addr)/4);
        if (address >= ideal_markers->end_addr && address < ideal_markers->end_addr+4*ideal_markers->threads)
            ideal_markers->ends |= uint64_t{1} << ((address-ideal_markers->end_addr)/4);
    }
    uint32_t mask = 0;
    for (int byte = 0; byte < 4; ++byte)
        if ((bytes >> byte) & 1) mask |= 0xffU << (8 * byte);
    auto& dst = ideal_dmem->at(data_word(address / 4));
    dst = (dst & ~mask) | (value & mask);
}

static void tick(Core& top, std::vector<uint32_t>& mem, Markers* markers=nullptr) {
    ideal_markers = markers;
    top.i_clk = 0;
    top.eval();
#ifdef PASSIVE_AUDIT
    if (top.i_rst && passive_audit) passive_audit->observe(top);
#endif
    // Capture addresses and old memory contents before the edge. Deliver new
    // read data AFTER the core's edge evaluation, matching SV nonblocking RAM.
    std::array<uint32_t, FETCH_WORDS> next_i{};
    std::array<uint32_t, MEM_LINE_BYTES/4> next_d{};
    for (unsigned lane=0;lane<FETCH_WORDS;++lane)
        next_i[lane]=mem.at(packed_field(top.o_ext_imem_raddr,
                                       lane*(INSN_ADDR_BITS-2),INSN_ADDR_BITS-2));
    for (int word = 0; word < MEM_LINE_BYTES/4; ++word)
        next_d[word] = data_port(mem).at(data_word(top.o_ext_dmem_raddr * (MEM_LINE_BYTES/4) + word));
    if (top.i_rst && top.o_ext_dmem_we) {
        if (markers) for (int word=0;word<MEM_LINE_BYTES/4;word++) {
            const uint32_t address=top.o_ext_dmem_waddr*MEM_LINE_BYTES+word*4;
            if (((uint64_t(top.o_ext_dmem_wstrb) >> (word*4)) & 15) != 15 || top.o_ext_dmem_wdata[word] != 1) continue;
            if (address >= markers->start_addr && address < markers->start_addr+4*markers->threads)
                markers->starts |= uint64_t{1} << ((address-markers->start_addr)/4);
            if (address >= markers->end_addr && address < markers->end_addr+4*markers->threads)
                markers->ends |= uint64_t{1} << ((address-markers->end_addr)/4);
        }
        for (int byte = 0; byte < MEM_LINE_BYTES; ++byte) {
            if ((uint64_t(top.o_ext_dmem_wstrb) >> byte) & 1) {
                auto& dst = data_port(mem).at(data_word(top.o_ext_dmem_waddr * (MEM_LINE_BYTES/4) + byte / 4));
                const auto shift = (byte % 4) * 8;
                const uint32_t mask = 0xffU << shift;
                dst = (dst & ~mask) | (top.o_ext_dmem_wdata[byte / 4] & mask);
            }
        }
    }
    top.i_clk = 1;
    top.eval();
    for (unsigned lane=0;lane<FETCH_WORDS;++lane) set_word(top.i_ext_imem_rdata,lane,next_i[lane]);
    for (int word = 0; word < MEM_LINE_BYTES/4; ++word) top.i_ext_dmem_rdata[word] = next_d[word];
    top.eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    try {
#ifdef RF_STAGE1_OBSERVE
        const auto rf_wait=arg(argc,argv,"RF_MAX_WAIT",false);
        rf_stage1.configure(arg(argc,argv,"RF_STAGE1_OUT"),
                            rf_wait.empty()?200000:std::stoull(rf_wait));
#endif
        auto mem = load(arg(argc, argv, "MEM"), MAIN_BYTES);
        if (const auto mutant = arg(argc, argv, "MAIN_MEMORY_MUTANT", false); !mutant.empty()) {
            main_memory_mutant = std::stoul(mutant);
            mutant_data = mem;
            std::fill(mutant_data.begin(), mutant_data.begin() + mutant_data.size() / 2, 0);
        }
        ideal_dmem = &data_port(mem);
        Core top;
        top.i_rst = 0;
        top.i_imem_we = top.i_dmem_we = 0;
        top.i_imem_waddr = top.i_imem_wdata = 0;
        top.i_dmem_waddr = top.i_dmem_wdata = 0;
        for (int i = 0; i < 4; ++i) tick(top, mem);
        top.i_rst = 1;
        Markers markers;
        const auto mark_start=arg(argc,argv,"MARK_START",false);
        const auto mark_end=arg(argc,argv,"MARK_END",false);
        const auto mark_threads=arg(argc,argv,"MARK_THREADS",false);
        if (!mark_start.empty() || !mark_end.empty() || !mark_threads.empty()) {
            if (mark_start.empty() || mark_end.empty() || mark_threads.empty()) throw std::runtime_error("Incomplete markers");
            markers.start_addr=std::stoul(mark_start,nullptr,16);
            markers.end_addr=std::stoul(mark_end,nullptr,16);
            markers.threads=std::stoul(mark_threads);
            if (markers.threads<1 || markers.threads>64) throw std::runtime_error("Invalid marker threads");
            for (auto address : {markers.start_addr, markers.end_addr})
                if (address % 4 || uint64_t(address) + 4*markers.threads > MAIN_BYTES)
                    throw std::runtime_error("Markers exceed the main memory or are unaligned");
        }
        unsigned first_start=0,last_end=0;
#ifdef PASSIVE_AUDIT
        PassiveLsuAudit audit(arg(argc,argv,"AUDIT_REGIONS"), arg(argc,argv,"AUDIT_TRACE",false));
        passive_audit = &audit;
#endif
        // The counter sets the RTL drives (o_measure_layout) and their names (counter_sets.hpp).
        const counter_sets::Layout layout(top.o_measure_layout, counter_sets::port_words<decltype(top.o_measure)>());
        std::vector<uint32_t> at_start(layout.words()), at_end(layout.words());
        const auto max_arg=arg(argc,argv,"MAX_CYCLES",false);
        const unsigned max_cycles=max_arg.empty()?2000000:std::stoul(max_arg);
        for (unsigned cycle = 1; cycle <= max_cycles; ++cycle) {
#ifdef RF_STAGE1_OBSERVE
            rf_stage1.set_cycle(cycle);
#endif
            tick(top, mem, markers.threads ? &markers : nullptr);
#ifdef PASSIVE_AUDIT
            audit.mark(cycle, markers.starts, markers.ends, markers.threads);
#endif
            if (markers.starts && !first_start) {
                first_start=cycle;
                at_start=layout.sample(top.o_measure);
#ifdef RF_STAGE1_OBSERVE
                rf_stage1.begin_roi(cycle);
#endif
            }
            if (markers.threads && markers.ends==marker_mask(markers.threads) && !last_end) {
                last_end=cycle;
                at_end=layout.sample(top.o_measure);
#ifdef RF_STAGE1_OBSERVE
                rf_stage1.end_roi(cycle);
#endif
            }
            if (top.o_tohost_valid) {
                const auto result = top.o_tohost_data;
                if (markers.threads && (!first_start || !last_end ||
                    markers.starts!=marker_mask(markers.threads)))
                    throw std::runtime_error("Incomplete per-thread kernel markers");
                const auto dump = arg(argc, argv, "DUMP_MEM", false);
                if (!dump.empty()) {
                    std::ofstream stream(dump);
                    if (!stream) throw std::runtime_error("Cannot write " + dump);
                    for (auto word : mem)
                        stream << std::hex << std::setw(8) << std::setfill('0') << word << '\n';
                }
                std::cout << "[asic-sim] total_cycles=" << cycle
                          << " tohost=0x" << std::hex << std::setw(8)
                          << std::setfill('0') << result
                          << (result == 1 ? " PASS\n" : " FAIL\n");
                if (markers.threads) {
                    std::cout << std::dec << "[measure] {\"kernel_span_cycles\":" << last_end-first_start
                              << ",\"first_start_cycle\":" << first_start << ",\"last_end_cycle\":" << last_end;
                    layout.write_fields(std::cout, at_start, at_end);
                    std::cout << "}\n";
                }
#ifdef RVV_RF_COUNTERS
                // Whole-program passive counters; not kernel-only or synthesized overhead.
                std::cout << std::dec << "[rvv-rf-counters] {\"scope\":\"whole_program\",\"values\":[";
                for (unsigned i = 0; i < 40; ++i)
                    std::cout << (i ? "," : "") << rvv_rf_counter(top, i);
                std::cout << "]}\n";
#endif
#ifdef PASSIVE_AUDIT
                audit.finish(arg(argc,argv,"AUDIT_OUT"), first_start, last_end, cycle);
#endif
#ifdef RF_STAGE1_OBSERVE
                rf_stage1.finish();
#endif
                top.final();
                return result == 1 ? 0 : 1;
            }
        }
        top.final();
#ifdef RF_STAGE1_OBSERVE
        rf_stage1.failure("Whole-program cycle timeout");
#endif
        std::cerr << "[asic-sim] TIMEOUT\n";
        return 3;
    } catch (const std::exception& error) {
#ifdef RF_STAGE1_OBSERVE
        rf_stage1.failure(error.what());
#endif
        std::cerr << error.what() << '\n';
        return 2;
    }
}
