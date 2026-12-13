// The measurement counter sets of the shared RTL: the one list of every o_measure counter's name, unit
// and meaning, and the decoder that every simulation harness uses to print them (README.md here).
//
// A counter set belongs to the RTL unit that produces its events. The unit counts them in its own
// counter block (MEASURE_ENABLE = 1), indexes the block by localparams M_<NAME> (the counter names
// below in upper case) and drives its set id (MEASURE_SET) on its measure-set output, 0 when
// MEASURE_ENABLE = 0. A core top's o_measure concatenates the blocks of its units, word 0 first, and
// its constant output o_measure_layout names their sets: byte i is the set of block i, 0 ends the list.
// The harness reads o_measure_layout at run time and takes the names from this table, so it can only
// print the names of the sets the simulated RTL drives; an unknown set, a word count that differs from
// the o_measure port or a name used twice in one record stops the simulation.
//
// Every counter is 32 bits, cleared by reset, and wraps; a [measure] field is the difference of two
// samples (kernel window: the first start marker to the last end marker), modulo 2^32. A counter that
// counts "per cycle while" a condition holds adds one for every cycle (and every port, lane or source
// named in its unit) in which the condition holds, so one refused request that waits n cycles counts n.
//
// tests/assumption1/test_counter_sets.py checks this table against the RTL units (set ids, counter
// names, order and count) and that no harness keeps a name table of its own.
#pragma once
#include <cstdint>
#include <iterator>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace counter_sets {

struct Counter {
    const char* name;      // field of the [measure] record
    const char* unit;      // what one count is
    const char* meaning;   // the event, exactly as the unit counts it
};

struct Set {
    unsigned id;           // the unit's MEASURE_SET (a byte of o_measure_layout)
    const char* name;
    const char* source;    // the RTL file of the unit that counts it
    const Counter* counters;
    unsigned size;
};

// Common_globalLsu, every engine except the scratchpad organization (DSIDE 0 and 2): the shared LSU of
// RVV, the GPU with DSIDE = 0, the MIMD cluster with DSIDE = 1 and Carillon.
inline constexpr Counter LSU[] = {
    {"request_groups", "requests",
     "request groups the LSU accepted (i_req_valid && o_req_ready)"},
    {"lane_accesses", "lanes",
     "active lanes (i_req_mask bits) of the accepted request groups, faulting lanes included"},
    {"read_transactions", "transactions",
     "load transactions issued to the LSU's backend: with the data cache or the port layer (DCACHE_ENABLE) "
     "the cache-port accesses accepted, up to DCACHE_PORTS per cycle; otherwise the cycles with a load "
     "transaction (a LINE_BYTES line access of the serial or pipelined engine, an accepted group of the "
     "ideal engine)"},
    {"write_transactions", "transactions",
     "store transactions issued to the LSU's backend, counted as read_transactions"},
    {"fixed_wait_cycles", "cycles",
     "cycles the serial engine spends in its fixed backend-latency wait (o_fixed_wait); 0 in every other engine"},
    {"queue_entry_cycles", "request-cycles",
     "request groups waiting in the LSU's request queue (o_queue_count, the group in service excluded), "
     "summed over cycles"},
    {"backend_busy_cycles", "cycles",
     "cycles in which the LSU is not idle (!o_idle: a queued group, a group in service or a response pending)"},
    {"response_blocked_cycles", "cycles",
     "cycles with a response offered and not taken (o_rsp_valid && !i_rsp_ready)"},
};

// Common_dsideL1: the port layer of word sources (Common_dsidePorts) on the data cache, K ports; the
// MIMD cluster with DSIDE = 2 (one source per core).
inline constexpr Counter DSIDE_PORTS[] = {
    {"dside_port_accesses", "accesses",
     "port accesses the cache accepted, summed over the ports"},
    {"dside_joined_requests", "requests",
     "source requests served by the accepted port accesses (the sources joined into each), summed over the ports"},
    {"dside_port_reads", "accesses",
     "port accesses the backend accepted (the data cache; with Common_dsideWideL1 BACKEND = 1 the scratchpad "
     "fabric, a word requester's access) that are loads, summed over the ports"},
    {"dside_port_writes", "accesses",
     "port accesses the backend accepted that are stores, summed over the ports"},
    {"dside_source_wait_cycles", "source-cycles",
     "requesting sources left out of their port's access (another chunk or direction leads), per source and "
     "cycle while left out"},
    {"dside_port_offer_cycles", "cycles",
     "cycles in which at least one port offers an access to the cache (accepted or refused)"},
    {"dside_port_refusals", "port-cycles",
     "port offers the backend did not accept (data cache: bank busy or taken by another port; scratchpad fabric: "
     "the requester not ready), per port and cycle while refused"},
};

// Common_dsideWideL1: wide sources (stitching, splitting, ordered completion) on its backend, the data cache
// (BACKEND = 0) or the scratchpad fabric (BACKEND = 1, one 32-bit word requester per port); the GPU with
// DSIDE = 2 or 3 (one source per partition) and the RVV core with DSIDE = 2 or 3 (one source, the layer inside
// its Common_globalLsu: after the LSU's set on the data cache, after tcdm and dma_overlap on the scratchpad).
inline constexpr Counter DSIDE_WIDE[] = {
    {"dside_source_requests", "requests",
     "source requests accepted (req_valid && req_ready), summed over the sources"},
    {"dside_source_lanes", "lanes",
     "active lanes (req_mask bits) of the accepted source requests"},
    {"dside_port_reads", "accesses",
     "port accesses the backend accepted (the data cache; with Common_dsideWideL1 BACKEND = 1 the scratchpad "
     "fabric, a word requester's access) that are loads, summed over the ports"},
    {"dside_port_writes", "accesses",
     "port accesses the backend accepted that are stores, summed over the ports"},
    {"dside_port_refusals", "port-cycles",
     "port offers the backend did not accept (data cache: bank busy or taken by another port; scratchpad fabric: "
     "the requester not ready), per port and cycle while refused"},
    {"dside_completion_slot_cycles", "slot-cycles",
     "completion slots in use (queue_count: accepted requests whose response was not taken), summed over "
     "the sources and cycles"},
    {"dside_busy_cycles", "cycles",
     "cycles in which the layer is not idle (a current request, a completion slot in use or the backend not "
     "drained; the scratchpad fabric is drained with no DMA work and no external access in flight)"},
    {"dside_source_response_blocked_cycles", "source-cycles",
     "responses offered and not taken (rsp_valid && !rsp_ready), per source and cycle while not taken"},
};

// Common_tcdmFabric: the scratchpad organization (TCDM, DMA engine, external-memory model) of every core
// with DSIDE = 3; a requester is a 32-bit word port (a MIMD core, a lane of an RVV or GPU source).
inline constexpr Counter TCDM[] = {
    {"tcdm_accesses", "accesses",
     "requester TCDM accesses granted, summed over the requesters"},
    {"tcdm_conflicts", "requester-cycles",
     "requester TCDM requests not granted (bank conflicts), per requester and cycle while refused"},
    {"loads", "accesses",
     "requester loads accepted at any aperture (TCDM, DMA registers, external memory); the lanes of a wide "
     "source that address one word are one access"},
    {"stores", "accesses",
     "requester stores accepted at any aperture, counted as loads"},
    {"dma_beats", "beats",
     "DMA external beats: read beats received plus write beats granted"},
    {"dma_busy_cycles", "cycles",
     "cycles in which the DMA engine is busy (a command queued or in progress)"},
    {"l2_core_accesses", "accesses",
     "requester accesses accepted to external memory (outside the TCDM and the DMA registers)"},
    {"dma_lane_conflicts", "lane-cycles",
     "DMA wide-port lanes refused at the TCDM banks, per lane and cycle while refused"},
};

// Common_dmaOverlapCounters: the core's work while its scratchpad organization's DMA engine is busy;
// every core with DSIDE = 3 instantiates it with its own events (RVV: the vector lanes' FMA launches,
// vector and scalar, and the instructions admitted from decode; GPU: the partitions' FMA-family lanes
// and admitted instructions; MIMD: every core's FP32 FMA launches and the instructions of both issue
// slots).
inline constexpr Counter DMA_OVERLAP[] = {
    {"fp32_fma_issues", "lane-operations",
     "FP32 FMA-family lane operations launched (FMADD, FMSUB, FNMSUB, FNMADD and their vector forms)"},
    {"fp32_fma_cycles", "cycles",
     "cycles with at least one FP32 FMA-family lane operation launched"},
    {"dma_fma_issues", "lane-operations",
     "fp32_fma_issues of the cycles in which the DMA engine is busy (sampled in the same cycle)"},
    {"dma_fma_cycles", "cycles",
     "fp32_fma_cycles in which the DMA engine is busy"},
    {"issued_instructions", "instructions",
     "instructions admitted for execution (from decode or the instruction buffers)"},
};

inline constexpr Set SETS[] = {
    {1, "lsu", "rtl-common/lsu/CommonGlobalLsu.sv", LSU, unsigned(std::size(LSU))},
    {2, "dside_ports", "rtl-common/dside/CommonDsideL1.sv", DSIDE_PORTS, unsigned(std::size(DSIDE_PORTS))},
    {3, "dside_wide", "rtl-common/dside/CommonDsideWideL1.sv", DSIDE_WIDE, unsigned(std::size(DSIDE_WIDE))},
    {4, "tcdm", "rtl-common/tcdm/CommonTcdmFabric.sv", TCDM, unsigned(std::size(TCDM))},
    {5, "dma_overlap", "rtl-common/tcdm/CommonTcdmDma.sv", DMA_OVERLAP, unsigned(std::size(DMA_OVERLAP))},
};

inline const Set& find(unsigned id) {
    for (const auto& set : SETS)
        if (set.id == id) return set;
    throw std::runtime_error("o_measure_layout names counter set " + std::to_string(id) +
                             ", which rtl-common/measure/counter_sets.hpp does not define");
}

// 32-bit words of a Verilator port: VlWide<N> or an integral type.
template <class V> constexpr unsigned port_words() {
    using T = std::remove_cv_t<std::remove_reference_t<V>>;
    if constexpr (std::is_integral_v<T>) return unsigned((sizeof(T) + 3) / 4);
    else return unsigned(T::Words);
}

// The counter sets of one top's o_measure, from its o_measure_layout and the port's width in words.
class Layout {
  public:
    Layout(uint32_t layout, unsigned port_words) {
        bool ended = false;
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned id = (layout >> (8 * i)) & 0xff;
            if (!id) { ended = true; continue; }
            if (ended) throw std::runtime_error("o_measure_layout has a counter set after its end");
            sets_.push_back(&find(id));
            words_ += sets_.back()->size;
        }
        if (!sets_.empty() && words_ != port_words)
            throw std::runtime_error("o_measure has " + std::to_string(port_words) + " words, its counter sets " +
                                     std::to_string(words_));
        for (unsigned a = 0; a < words_; ++a)
            for (unsigned b = 0; b < a; ++b)
                if (std::string(counter(a).name) == counter(b).name)
                    throw std::runtime_error(std::string("counter ") + counter(a).name + " twice in one o_measure");
    }
    unsigned words() const { return words_; }
    const std::vector<const Set*>& sets() const { return sets_; }
    const Counter& counter(unsigned word) const {
        for (const Set* set : sets_) {
            if (word < set->size) return set->counters[word];
            word -= set->size;
        }
        throw std::out_of_range("counter word outside the layout");
    }
    // The counter words of o_measure.
    template <class V> std::vector<uint32_t> sample(const V& measure) const {
        std::vector<uint32_t> out(words_);
        for (unsigned k = 0; k < words_; ++k) {
            if constexpr (std::is_integral_v<std::remove_cv_t<std::remove_reference_t<V>>>)
                out[k] = uint32_t(uint64_t(measure) >> (32 * k));
            else out[k] = measure[k];
        }
        return out;
    }
    // The fields ,"<name>":<end - start> of every counter, in o_measure order.
    void write_fields(std::ostream& out, const std::vector<uint32_t>& start, const std::vector<uint32_t>& end) const {
        if (start.size() != words_ || end.size() != words_)
            throw std::runtime_error("counter samples do not match the o_measure layout");
        const auto flags = out.flags();
        for (unsigned k = 0; k < words_; ++k)
            out << std::dec << ",\"" << counter(k).name << "\":" << uint32_t(end[k] - start[k]);
        out.flags(flags);
    }

  private:
    std::vector<const Set*> sets_;
    unsigned words_ = 0;
};

// Level counters: a counter that adds a level every cycle (an occupancy: the requests waiting in a queue, the
// completion slots in use). Its increment over one cycle is that cycle's level, so a harness that samples
// o_measure in every cycle of the kernel window reports, besides the window's difference, the window's largest
// level as the field "peak_<name>" (Peaks). Every name here is a counter of the table above.
inline constexpr const char* LEVEL_COUNTERS[] = {"queue_entry_cycles", "dside_completion_slot_cycles"};

// The largest one-cycle increment of every level counter of a layout over a window. Call sample() in every
// cycle from the window's first sample to its last, both included; the first call only sets the reference.
class Peaks {
  public:
    explicit Peaks(const Layout& layout) {
        for (unsigned k = 0; k < layout.words(); ++k)
            for (const char* name : LEVEL_COUNTERS)
                if (std::string(layout.counter(k).name) == name) {
                    words_.push_back(k);
                    names_.push_back(name);
                }
        last_.assign(words_.size(), 0);
        peak_.assign(words_.size(), 0);
    }
    template <class V> void sample(const V& measure) {
        for (size_t i = 0; i < words_.size(); ++i) {
            uint32_t now;
            if constexpr (std::is_integral_v<std::remove_cv_t<std::remove_reference_t<V>>>)
                now = uint32_t(uint64_t(measure) >> (32 * words_[i]));
            else now = measure[words_[i]];
            if (started_ && uint32_t(now - last_[i]) > peak_[i]) peak_[i] = uint32_t(now - last_[i]);
            last_[i] = now;
        }
        started_ = true;
    }
    // The fields ,"peak_<name>":<largest increment> of every level counter, in o_measure order.
    void write_fields(std::ostream& out) const {
        const auto flags = out.flags();
        for (size_t i = 0; i < words_.size(); ++i) out << std::dec << ",\"peak_" << names_[i] << "\":" << peak_[i];
        out.flags(flags);
    }

  private:
    std::vector<unsigned> words_;
    std::vector<const char*> names_;
    std::vector<uint32_t> last_, peak_;
    bool started_ = false;
};

}  // namespace counter_sets
