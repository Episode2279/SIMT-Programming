// Passive issue observer of the GPU top (Gpu_partitionedCore o_dbg_issue_*, o_dbg_lane_pc,
// o_dbg_halted), for divergence measurements in the kernel window. Measurement only: it reads
// debug ports after each clock and never drives the design.
//
// Per issued stream instruction (a pop from an instruction buffer, or a yield after some beats of a
// WARP_SLICES > 1 stream executed: stream, PC, executed lanes; issue_yields counts the yields):
//   - histogram of executed threads (1..SL, SL = LANES*WARP_SLICES) and, per beat of LANES lanes,
//     of active lanes (0..LANES);
//   - partial issues: fewer threads than the stream (issue_partial) or than its live lanes
//     (issue_partial_live); issues that left a live lane of the stream at the same PC outside the
//     mask in that cycle (issue_same_pc_excluded);
// Issue trace (merge analysis offline): with the environment variable GPU_ISSUE_TRACE set and a
// trace path given (the harness passes its DMEM dump path + ".issues"), every issue of the program is
// written as one line: cycle, in-window flag, partition, stream, PC, executed lanes (hex), kind (0 pop,
// 1 memory pop, 2 yield).
// issue_guard_fires: scheduler starts that the min-PC forward-progress guard gave to the round-robin
// leader (GROUP_POLICY 1).
// PC groups alive: at every scheduler stream start (the warp has no stream running, so its lane PCs
// are settled) the distinct PCs among the warp's live (not halted) lanes; the value holds until that
// warp's next start. Reported per start (live_start_*) and time-weighted over window cycles for every
// warp with live lanes (live_group_*). Lanes between two beats of a running instruction are not
// sampled, so the beat skew of WARP_SLICES > 1 does not count as divergence.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <ostream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace gpu_issue {

template <typename T>
inline uint64_t bits(const T& value, unsigned lsb, unsigned width) {
    if constexpr (std::is_integral_v<T>) {
        return (uint64_t(value) >> lsb) & ((width >= 64) ? ~0ull : ((1ull << width) - 1));
    } else {
        uint64_t out = 0;
        for (unsigned i = 0; i < width; ++i) {
            const unsigned b = lsb + i;
            out |= uint64_t((value[b / 32] >> (b % 32)) & 1u) << i;
        }
        return out;
    }
}

class Observer {
public:
    void trace_to(const std::string& path) {
        if (!path.empty() && std::getenv("GPU_ISSUE_TRACE")) trace_.open(path);
    }

    template <typename Top>
    void sample(const Top& top, bool in_window) {
        if (!configured_) configure(top);
        ++cycle_;
        for (unsigned p = 0; p < partitions_; ++p) {
            if (in_window && bits(top.o_dbg_issue_guard, p, 1)) ++guard_fires_;
            if (bits(top.o_dbg_issue_start, p, 1)) {
                const unsigned s = bits(top.o_dbg_issue_start_stream, p * warp_w_, warp_w_);
                const unsigned g = live_groups(top, p, s);
                held_[p * streams_ + s] = g;
                if (in_window && g) { ++starts_; ++start_hist_[std::min(g, sl_)]; start_sum_ += g; start_max_ = std::max(start_max_, g); }
            }
            if (bits(top.o_dbg_issue_pop_valid, p, 1))
                issue(top, p, bits(top.o_dbg_issue_pop_stream, p * warp_w_, warp_w_),
                      bits(top.o_dbg_issue_pop_pc, p * insn_addr_, insn_addr_),
                      bits(top.o_dbg_issue_pop_mask, p * sl_, sl_), in_window, 0);
            if (bits(top.o_dbg_issue_pop2_valid, p, 1))
                issue(top, p, bits(top.o_dbg_issue_pop2_stream, p * warp_w_, warp_w_),
                      bits(top.o_dbg_issue_pop2_pc, p * insn_addr_, insn_addr_),
                      bits(top.o_dbg_issue_pop2_mask, p * sl_, sl_), in_window, 1);
            if (bits(top.o_dbg_issue_yield_valid, p, 1)) {
                if (in_window) ++yields_;
                issue(top, p, bits(top.o_dbg_issue_yield_stream, p * warp_w_, warp_w_),
                      bits(top.o_dbg_issue_yield_pc, p * insn_addr_, insn_addr_),
                      bits(top.o_dbg_issue_yield_mask, p * sl_, sl_), in_window, 2);
            }
            if (in_window) {
                for (unsigned s = 0; s < streams_; ++s) {
                    bool any = false;
                    for (unsigned j = 0; j < sl_ && !any; ++j) any = live(top, p, s, j);
                    if (!any) continue;
                    const unsigned g = std::max(1u, held_[p * streams_ + s]);
                    ++group_samples_; group_sum_ += g; group_max_ = std::max(group_max_, g);
                    ++group_hist_[std::min(g, sl_)];
                }
            }
        }
    }

    void write(std::ostream& out) const {
        out << ",\"issue_instructions\":" << issued_ << ",\"issue_threads\":" << threads_
            << ",\"issue_partial\":" << partial_ << ",\"issue_partial_live\":" << partial_live_
            << ",\"issue_same_pc_excluded\":" << excluded_ << ",\"issue_stream_starts\":" << starts_
            << ",\"issue_stream_lanes\":" << sl_ << ",\"issue_yields\":" << yields_
            << ",\"issue_guard_fires\":" << guard_fires_;
        list(out, "issue_hist", hist_);
        list(out, "issue_beat_hist", beat_hist_);
        out << ",\"live_start_sum\":" << start_sum_ << ",\"live_start_max\":" << start_max_;
        list(out, "live_start_hist", start_hist_);
        out << ",\"live_group_samples\":" << group_samples_ << ",\"live_group_sum\":" << group_sum_
            << ",\"live_group_max\":" << group_max_;
        list(out, "live_group_hist", group_hist_);
    }

private:

    template <typename Top>
    void configure(const Top& top) {
        const uint64_t cfg = bits(top.o_dbg_issue_cfg, 0, 48);
        partitions_ = cfg & 0xff; warp_count_ = (cfg >> 8) & 0xff; lanes_ = (cfg >> 16) & 0xff;
        beats_ = (cfg >> 24) & 0xff; insn_addr_ = (cfg >> 32) & 0xff;
        sl_ = lanes_ * beats_; streams_ = warp_count_ / beats_;
        warp_w_ = warp_count_ > 1 ? ceil_log2(warp_count_) : 1;
        hist_.assign(sl_ + 1, 0); beat_hist_.assign(lanes_ + 1, 0);
        group_hist_.assign(sl_ + 1, 0); start_hist_.assign(sl_ + 1, 0);
        held_.assign(partitions_ * streams_, 1);
        configured_ = true;
    }
    static unsigned ceil_log2(unsigned x) { unsigned w = 0; while ((1u << w) < x) ++w; return w; }

    template <typename Top>
    unsigned lane_pc(const Top& top, unsigned p, unsigned s, unsigned j) const {
        return bits(top.o_dbg_lane_pc, ((p * warp_count_ * lanes_) + s * sl_ + j) * insn_addr_, insn_addr_);
    }
    template <typename Top>
    bool live(const Top& top, unsigned p, unsigned s, unsigned j) const {
        return !bits(top.o_dbg_halted, (p * warp_count_ * lanes_) + s * sl_ + j, 1);
    }
    template <typename Top>
    unsigned live_groups(const Top& top, unsigned p, unsigned s) const {
        std::array<unsigned, 64> pcs{};
        unsigned n = 0;
        for (unsigned j = 0; j < sl_; ++j) if (live(top, p, s, j)) pcs[n++] = lane_pc(top, p, s, j);
        std::sort(pcs.begin(), pcs.begin() + n);
        return unsigned(std::unique(pcs.begin(), pcs.begin() + n) - pcs.begin());
    }

    template <typename Top>
    void issue(const Top& top, unsigned p, unsigned s, unsigned pc, uint64_t mask, bool in_window, int kind) {
        if (trace_.is_open())
            trace_ << cycle_ << ' ' << int(in_window) << ' ' << p << ' ' << s << ' ' << pc << ' ' << std::hex
                   << mask << std::dec << ' ' << kind << '\n';
        if (!in_window) return;
        const unsigned n = __builtin_popcountll(mask);
        uint64_t live_mask = 0, excluded = 0;
        for (unsigned j = 0; j < sl_; ++j) {
            if (!live(top, p, s, j)) continue;
            live_mask |= 1ull << j;
            if (!((mask >> j) & 1) && lane_pc(top, p, s, j) == pc) excluded = 1;
        }
        ++issued_; threads_ += n; ++hist_[std::min(n, sl_)];
        for (unsigned b = 0; b < beats_; ++b) ++beat_hist_[__builtin_popcountll((mask >> (b * lanes_)) & ((1ull << lanes_) - 1))];
        const bool partial = n < sl_;
        partial_ += partial; partial_live_ += (mask & live_mask) != live_mask; excluded_ += excluded;
    }

    static void list(std::ostream& out, const char* name, const std::vector<uint64_t>& v) {
        out << ",\"" << name << "\":[";
        for (size_t i = 0; i < v.size(); ++i) out << (i ? "," : "") << v[i];
        out << "]";
    }

    bool configured_ = false;
    unsigned partitions_ = 0, warp_count_ = 0, lanes_ = 0, beats_ = 0, insn_addr_ = 0, sl_ = 0,
             streams_ = 0, warp_w_ = 1;
    uint64_t issued_ = 0, threads_ = 0, partial_ = 0, partial_live_ = 0, excluded_ = 0, starts_ = 0,
             start_sum_ = 0, group_samples_ = 0, group_sum_ = 0, cycle_ = 0, yields_ = 0, guard_fires_ = 0;
    unsigned group_max_ = 0, start_max_ = 0;
    std::vector<uint64_t> hist_, beat_hist_, group_hist_, start_hist_;
    std::vector<unsigned> held_;
    std::ofstream trace_;
};

}  // namespace gpu_issue
