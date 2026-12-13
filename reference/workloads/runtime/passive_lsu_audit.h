// Read-only observer of the existing Verilator model. No RTL callbacks or writes.
// audit_taps.h is generated from the frozen model's root header by the runner.
#pragma once
#include "audit_taps.h"
#include <algorithm>
#include <map>
#include <set>

struct PassiveLsuAudit {
    struct Region { uint32_t begin, size; std::string name; };
    struct Event { unsigned cycle, group, kind, lanes; std::string category; };
    std::vector<Region> regions;
    std::vector<Event> events;
    std::ofstream trace;
    unsigned cycle=0, group=0, previous_state=0;
    std::array<unsigned,32> starts{}, ends{};
    unsigned threads=0;
    explicit PassiveLsuAudit(const std::string& path, const std::string& trace_path) {
        std::ifstream input(path);
        if (!input) throw std::runtime_error("Cannot read audit regions");
        Region r;
        while (input >> r.name >> std::hex >> r.begin >> r.size) regions.push_back(r);
        if (!trace_path.empty()) {
            trace.open(trace_path);
            if (!trace) throw std::runtime_error("Cannot open audit trace");
            trace << "cycle,group,event,write,mask,meta,line,addr0,addr1,addr2,addr3,classes\n";
        }
    }
    std::string classify(uint32_t address, bool write) const {
        for (const auto& r: regions) if (address>=r.begin && address-r.begin<r.size) {
            if (r.name=="output") return write ? "output_write" : "output_read";
            if (r.name=="done") return write ? "done_write" : "done_poll";
            return r.name;
        }
        // tests/link.ld: the data region at 0x10000, its stacks below 0x1ffc0, the host word at 0x1fff8.
        if (address>=0x1bfc0 && address<0x1ffc0) return "stack";
        if (address==0x1fff8) return "tohost";
        return "other";
    }
    static bool useful(const std::string& c) {
        return c=="a" || c=="b" || c=="c" || c=="output_write";
    }
    void observe(const Core& top) {
        ++cycle;
        const auto s = audit_taps(top);
        const bool new_group = s.state==1 && previous_state==0;
        previous_state=s.state;
        const bool transaction = s.state==3 || s.state==4;
        const bool fixed_wait = AUDIT_LATENCY>1 && s.state==2 && s.wait>1;
        if (!new_group && !transaction && !fixed_wait) return;
        if (new_group) ++group;
        unsigned mask = new_group ? s.remaining : s.access_mask;
        std::set<std::string> classes;
        for (unsigned k=0;k<4;k++) if (mask&(1u<<k)) classes.insert(classify(s.addr[k], s.write));
        std::string category;
        for (const auto& c:classes) { if (!category.empty()) category+="+"; category+=c; }
        if (category.empty()) throw std::runtime_error("Audit event has no active address");
        events.push_back({cycle,group,new_group?0u:(transaction?1u:2u),
                          unsigned(__builtin_popcount(mask)),category});
        if (trace && !fixed_wait) {
            trace << cycle << ',' << group << ',' << (new_group?"group":"transaction") << ','
                  << s.write << ',' << mask << ',' << s.meta << ',' << (new_group?0:s.line*16);
            for (auto a:s.addr) trace << ',' << a;
            trace << ',' << category << '\n';
        }
    }
    void mark(unsigned c, uint64_t sm, uint64_t em, unsigned n) {
        threads=n;
        for(unsigned t=0;t<n;t++) {
            if((sm&(uint64_t{1}<<t)) && !starts[t]) starts[t]=c;
            if((em&(uint64_t{1}<<t)) && !ends[t]) ends[t]=c;
        }
    }
    void finish(const std::string& path,unsigned first_start,unsigned last_end,unsigned total) {
        if (total!=cycle) throw std::runtime_error("Audit cycle convention mismatch");
        unsigned first_data=0,last_data=0;
        for(const auto& e:events) if(e.kind==1 && useful(e.category)) {
            if(!first_data) first_data=e.cycle;
            last_data=e.cycle;
        }
        if(!first_data || !last_data) throw std::runtime_error("No useful data transactions");
        std::ofstream out(path);
        if(!out) throw std::runtime_error("Cannot write audit summary");
        out << "{\"total_cycles\":" << total << ",\"first_data_cycle\":" << first_data
            << ",\"last_data_cycle\":" << last_data << ",\"data_span_cycles\":" << last_data-first_data
            << ",\"first_start_cycle\":" << first_start << ",\"last_end_cycle\":" << last_end
            << ",\"start_cycles\":[";
        for(unsigned t=0;t<threads;t++) out << (t?",":"") << starts[t];
        out << "],\"end_cycles\":[";
        for(unsigned t=0;t<threads;t++) out << (t?",":"") << ends[t];
        out << "],\"windows\":{";
        // Disjoint marker phases sum to the whole job. Data envelope overlaps
        // them and is NOT a counterfactual overhead-free compute latency.
        const char* names[]={"whole","startup","kernel","tail","data"};
        for(unsigned w=0;w<5;w++) {
            unsigned lo=0,hi=total;
            if(w==1) hi=first_start;
            if(w==2) {lo=first_start;hi=last_end;}
            if(w==3) lo=last_end;
            if(w==4) {lo=first_data-1;hi=last_data;}
            std::map<std::string,std::array<uint64_t,4>> counts;
            for(const auto& e:events) if(e.cycle>lo && e.cycle<=hi) {
                auto& c=counts[e.category]; c[e.kind]++;
                if(e.kind==1) c[3]+=e.lanes;
            }
            out << (w?",":"") << '"' << names[w] << "\":{";
            bool comma=false;
            for(const auto& kv:counts) {
                out << (comma?",":"") << '"' << kv.first << "\":{\"service_groups\":" << kv.second[0]
                    << ",\"transactions\":" << kv.second[1] << ",\"fixed_wait_cycles\":" << kv.second[2]
                    << ",\"transaction_lanes\":" << kv.second[3] << '}';
                comma=true;
            }
            out << '}';
        }
        out << "}}\n";
    }
};
