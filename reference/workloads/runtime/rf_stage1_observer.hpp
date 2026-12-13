// Simulation-only bridge shared by all three exact-core external-memory models.
#pragma once
#include "rf_stage1_common.hpp"
#include "rf_stage1_adapters.hpp"
#include "rf_stage1_rvv.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <cstdint>

class RfStage1Observer {
    CommonRfStage1 common_;
    AdapterRfStage1 adapters_;
    RvvRfStage1 rvv_;
    std::string path_;
    uint64_t cycle_=0, start_=0, end_=0, callbacks_=0, max_wait_=200000;
    bool written_=false;
    static std::string quote(const std::string& s) {
        std::ostringstream o; o << '"';
        for (unsigned char c : s) {
            if (c=='"' || c=='\\') o << '\\' << c;
            else if (c=='\n') o << "\\n";
            else if (c < 32) o << '?';
            else o << c;
        }
        o << '"'; return o.str();
    }
public:
    void configure(const std::string& path, uint64_t max_wait) {
        path_=path; max_wait_=max_wait;
        common_.set_max_wait(max_wait); adapters_.set_max_wait(max_wait); rvv_.set_max_wait(max_wait);
    }
    void set_cycle(uint64_t cycle) {
        cycle_=cycle;
        common_.set_cycle(cycle); adapters_.set_cycle(cycle); rvv_.set_cycle(cycle);
    }
    void event(const char* scope, const char* name, int slot, long long token, int address, int detail) {
        ++callbacks_;
        const std::string n(name);
        if (n.rfind("rvv.",0)==0) rvv_.event(scope,n,slot,token,address,detail);
        else if (n.rfind("gpu.",0)==0 || n.rfind("carillon.",0)==0)
            adapters_.event(scope,n,slot,token,address,detail);
        else common_.event(scope,n,slot,token,address,detail);
    }
    void begin_roi(uint64_t cycle) {
        if (start_) throw std::runtime_error("RF stage1 duplicate ROI start");
        start_=cycle; common_.begin_roi(); adapters_.begin_roi(); rvv_.begin_roi();
    }
    void end_roi(uint64_t cycle) {
        if (!start_ || end_) throw std::runtime_error("RF stage1 invalid ROI end");
        end_=cycle; common_.end_roi(); adapters_.end_roi(); rvv_.end_roi();
    }
    void finish() {
        common_.finalize(); adapters_.finalize(); rvv_.finalize();
        if (path_.empty()) return;
        std::ofstream out(path_);
        if (!out) throw std::runtime_error("Cannot write RF stage1 report: "+path_);
        out << "{\"schema_version\":1,\"status\":\"PASS\",\"callbacks\":" << callbacks_
            << ",\"total_cycles\":" << cycle_ << ",\"first_start_cycle\":" << start_
            << ",\"last_end_cycle\":" << end_ << ",\"max_wait_limit_cycles\":" << max_wait_
            << ",\"common\":" << common_.report_json()
            << ",\"adapters\":" << adapters_.report_json()
            << ",\"rvv\":" << rvv_.report_json() << "}\n";
        written_=true;
    }
    void failure(const std::string& error) {
        if (path_.empty() || written_) return;
        std::ofstream out(path_);
        out << "{\"schema_version\":1,\"status\":\"FAIL\",\"cycle\":" << cycle_
            << ",\"error\":" << quote(error) << "}\n";
    }
};
static RfStage1Observer rf_stage1;
extern "C" void rf_stage1_event(const char* scope, const char* name, int slot,
                                long long token, int address, int detail) {
    rf_stage1.event(scope,name,slot,token,address,detail);
}
