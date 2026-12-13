#pragma once
// Simulation-only DPI consumer. All times identify the pre-edge handshake whose
// rising edge is currently being evaluated. ROI=(start edge,end edge], matching
// the external-store marker counter convention. RTL tags are NOT unique IDs.
#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

class CommonRfStage1 {
    using U = uint64_t;
    using Counts = std::map<std::string,U>;
    using Hist = std::map<U,U>;
    struct Pending {
        U id=0, offered=0, accepted=0, ready_at=0;
        int64_t tag=0;
        int address=0, detail=0;
        bool ready=false;
    };
    struct Scope {
        Counts counts, config;
        std::map<std::string,Hist> hist;
        std::map<int,Pending> read_offer, reads, write_offer, collectors;
        std::map<int,Pending> command_offer, wb_offer;
        std::deque<Pending> writes, acks;
        std::vector<std::string> samples;
        U sample_count=0;
    };
public:
    struct ScopeSnapshot {
        Counts counts, config, live;
        std::map<std::string,Hist> hist;
    };
    using Snapshot = std::map<std::string,ScopeSnapshot>;
private:
    std::map<std::string,Scope> scopes_;
    Snapshot start_, end_;
    U cycle_=0, next_id_=1, max_wait_=1000000, start_cycle_=0, end_cycle_=0;
    bool roi_=false, begun_=false, ended_=false;
    // ROI-only maxima, unlike a difference of lifetime high-water marks.
    std::map<std::string,Counts> roi_max_;

    static std::string quote(const std::string& s) {
        std::ostringstream o; o << '"';
        for (unsigned char c:s) {
            if(c=='"'||c=='\\') o << '\\' << c;
            else if(c=='\n') o << "\\n";
            else if(c<32) o << '?';
            else o << c;
        }
        return o.str()+'"';
    }
    [[noreturn]] void fail(const std::string& scope,const std::string& why) const {
        throw std::runtime_error("RF stage1 common cycle="+std::to_string(cycle_)+" "+scope+": "+why);
    }
    static U get(const Counts& c,const std::string& k) {
        auto i=c.find(k); return i==c.end()?0:i->second;
    }
    static U bytes(int mask) {
        U n=0;for(unsigned b=0;b<4;++b)n+=(unsigned(mask)>>b)&1;return n;
    }
    static void counts_json(std::ostream& o,const Counts& c) {
        o << '{'; bool first=true;
        for(const auto& p:c) {o<<(first?"":",")<<quote(p.first)<<':'<<p.second; first=false;}
        o << '}';
    }
    static void hists_json(std::ostream& o,const std::map<std::string,Hist>& h) {
        o << '{'; bool first=true;
        for(const auto& p:h) {
            o<<(first?"":",")<<quote(p.first)<<":{"; first=false; bool f=true;
            for(const auto& b:p.second) {o<<(f?"":",")<<quote(std::to_string(b.first))<<':'<<b.second; f=false;}
            o << '}';
        }
        o << '}';
    }
    void sample(const std::string& name,Scope& s,const std::string& event,int slot,const Pending& p) {
        ++s.sample_count;
        if(!roi_ || s.samples.size()>=32) return;
        std::ostringstream o;
        o << "{\"cycle\":"<<cycle_<<",\"event\":"<<quote(event)<<",\"id\":"<<p.id
          <<",\"slot\":"<<slot<<",\"rtl_tag\":"<<p.tag<<",\"address\":"<<p.address
          <<",\"detail\":"<<p.detail<<",\"offered_cycle\":"<<p.offered<<",\"accepted_cycle\":"<<p.accepted<<'}';
        s.samples.push_back(o.str());
        (void)name;
    }
    void offer(const std::string& scope,Scope& s,std::map<int,Pending>& offers,
               const std::string& prefix,int slot,int64_t tag,int address,int detail) {
        auto it=offers.find(slot);
        if(it==offers.end()) {
            Pending p; p.id=next_id_++; p.offered=cycle_; p.tag=tag; p.address=address; p.detail=detail;
            offers.emplace(slot,p); ++s.counts[prefix+"_offered"];
            sample(scope,s,prefix+"_offer",slot,p);
        } else if(it->second.tag!=tag || it->second.address!=address || it->second.detail!=detail)
            fail(scope,prefix+" held offer changed identity/address/details");
    }
    Pending take(const std::string& scope,std::map<int,Pending>& m,int slot,int64_t tag,int address,const std::string& what) {
        auto it=m.find(slot);
        if(it==m.end() || it->second.tag!=tag || (address>=0 && it->second.address!=address))
            fail(scope,"orphan/mismatched "+what);
        Pending p=it->second; m.erase(it); return p;
    }
    void withdraw(Scope& s,std::map<int,Pending>& m,int slot,const std::string& prefix) {
        if(m.erase(slot)) ++s.counts[prefix+"_withdrawn"];
    }
    void latency(const std::string& scope,Scope& s,const std::string& name,U origin,const Pending& p) {
        if(cycle_<origin) fail(scope,"negative latency");
        const U age=cycle_-origin;
        ++s.hist[name][age];
        ++s.counts[name+"_samples"];
        s.counts[name+"_sum"]+=age;
        if(roi_) {
            roi_max_[scope][name]=std::max(roi_max_[scope][name],age);
            if(origin<=start_cycle_) ++s.counts[name+"_roi_carry_in_samples"];
        }
        (void)p;
    }
    static Counts live(const Scope& s) {
        U returned=0,queued_bytes=0,ack_bytes=0;
        for(const auto& p:s.reads) returned+=p.second.ready;
        for(const auto& p:s.writes)queued_bytes+=bytes(p.detail);
        for(const auto& p:s.acks)ack_bytes+=bytes(p.detail);
        return {{"read_offered_pending",s.read_offer.size()},
            {"read_accepted_not_returned",s.reads.size()-returned},
            {"read_returned_not_consumed",returned},
            {"write_offered_pending",s.write_offer.size()},
            {"collector_offered_pending",s.command_offer.size()},
            {"collector_live",s.collectors.size()},
            {"wb_offered_pending",s.wb_offer.size()},
            {"wb_enqueued_not_committed",s.writes.size()},
            {"wb_committed_not_acked",s.acks.size()},
            {"wb_enqueued_bytes_not_committed",queued_bytes},
            {"wb_committed_bytes_not_acked",ack_bytes}};
    }
    void reset(Scope& s) {
        const auto l=live(s);
        for(const auto& p:l) s.counts[p.first+"_reset_cancelled"]+=p.second;
        s.read_offer.clear();s.reads.clear();s.write_offer.clear();s.command_offer.clear();
        s.collectors.clear();s.wb_offer.clear();s.writes.clear();s.acks.clear();
    }
    static Snapshot difference(const Snapshot& a,const Snapshot& b) {
        Snapshot d=b;
        for(auto& p:d) {
            const auto ai=a.find(p.first);
            if(ai==a.end()) continue;
            for(auto& v:p.second.counts) v.second-=get(ai->second.counts,v.first);
            for(auto& h:p.second.hist) {
                const auto old=ai->second.hist.find(h.first);
                if(old==ai->second.hist.end()) continue;
                for(auto& bin:h.second) {
                    const auto bi=old->second.find(bin.first);
                    if(bi!=old->second.end()) bin.second-=bi->second;
                }
            }
        }
        return d;
    }
    void conservation(const Snapshot& a,const Snapshot& b) const {
        auto delta=difference(a,b);
        for(const auto& entry:delta) {
            const auto& name=entry.first; const auto& c=entry.second.counts;
            const auto ai=a.find(name); const Counts empty;
            const Counts& l0=ai==a.end()?empty:ai->second.live;
            const auto& l1=entry.second.live;
            auto eq=[&](const std::string& in,const std::string& out,const std::string& resident,const std::string& discard="") {
                U left=get(c,in)+get(l0,resident);
                U right=get(c,out)+get(l1,resident)+get(c,resident+"_reset_cancelled");
                if(!discard.empty()) right+=get(c,discard);
                if(left!=right) fail(name,"conservation "+resident+" "+std::to_string(left)+" != "+std::to_string(right));
            };
            eq("read_offered","read_accepted","read_offered_pending","read_withdrawn");
            eq("read_accepted","read_returned","read_accepted_not_returned");
            eq("read_returned","read_consumed","read_returned_not_consumed");
            eq("write_offered","write_accepted","write_offered_pending","write_withdrawn");
            eq("collector_offered","collector_accepted","collector_offered_pending","collector_withdrawn");
            eq("collector_accepted","collector_consumed","collector_live");
            eq("wb_offered","wb_enqueued","wb_offered_pending","wb_withdrawn");
            eq("wb_enqueued","wb_committed","wb_enqueued_not_committed");
            eq("wb_committed","wb_acked","wb_committed_not_acked");
            eq("wb_enqueued_bytes","wb_committed_bytes","wb_enqueued_bytes_not_committed");
            eq("wb_committed_bytes","wb_acked_bytes","wb_committed_bytes_not_acked");
            if(get(c,"read_wait_events")!=get(c,"read_wait_outstanding")+get(c,"read_wait_bank_slot_busy")+get(c,"read_wait_arbitration"))
                fail(name,"read wait partition mismatch");
            for(const auto& h:entry.second.hist) if(h.first.find("latency_")==0) {
                U n=0,sum=0;for(const auto& v:h.second){n+=v.second;sum+=v.first*v.second;}
                if(n!=get(c,h.first+"_samples") || sum!=get(c,h.first+"_sum")) fail(name,"histogram conservation "+h.first);
            }
            for(const auto& expected:std::vector<std::pair<std::string,std::string>>{
                    {"latency_read_offer_accept","read_accepted"},{"latency_read_accept_return","read_returned"},
                    {"latency_read_offer_consume","read_consumed"},{"latency_read_return_consume","read_consumed"},
                    {"latency_write_offer_accept","write_accepted"},{"latency_collector_accept_ready","collector_ready"},
                    {"latency_collector_offer_consume","collector_consumed"},{"latency_wb_offer_enqueue","wb_enqueued"},
                    {"latency_wb_enqueue_commit","wb_committed"},{"latency_wb_enqueue_ack","wb_acked"}})
                if(get(c,expected.first+"_samples")!=get(c,expected.second))fail(name,"latency endpoint count "+expected.first);
            U bank_cycles=0,read_grants=0,write_grants=0,held_slots=0;
            for(U bank=0;bank<get(entry.second.config,"banks");++bank) {
                const auto prefix="bank_"+std::to_string(bank)+"_";
                bank_cycles+=get(c,prefix+"cycles");read_grants+=get(c,prefix+"read_grants");
                write_grants+=get(c,prefix+"write_grants");held_slots+=get(c,prefix+"held_response_slot_cycles");
            }
            if(bank_cycles && (read_grants!=get(c,"read_accepted")||write_grants!=get(c,"write_accepted")||held_slots!=get(c,"response_wait_events")))
                fail(name,"bank/ingress grants or response-hold accounting mismatch");
        }
    }
public:
    void set_max_wait(U cycles) {max_wait_=cycles;}
    void set_cycle(U cycle) {
        if(cycle<cycle_) throw std::runtime_error("RF observer clock went backwards");
        cycle_=cycle;
        if(!max_wait_) return;
        for(const auto& s:scopes_) {
            auto check=[&](const Pending& p) {
                if(cycle_>p.offered && cycle_-p.offered>max_wait_)
                    fail(s.first,"empirical maximum wait exceeded id="+std::to_string(p.id)+" age="+std::to_string(cycle_-p.offered));
            };
            for(const auto& p:s.second.read_offer)check(p.second);
            for(const auto& p:s.second.reads)check(p.second);
            for(const auto& p:s.second.write_offer)check(p.second);
            for(const auto& p:s.second.command_offer)check(p.second);
            for(const auto& p:s.second.collectors)check(p.second);
            for(const auto& p:s.second.wb_offer)check(p.second);
            for(const auto& p:s.second.writes)check(p);
            for(const auto& p:s.second.acks)check(p);
        }
    }
    Snapshot snapshot() const {
        Snapshot result;
        for(const auto& p:scopes_) result[p.first]={p.second.counts,p.second.config,live(p.second),p.second.hist};
        return result;
    }
    void begin_roi() {
        if(begun_) throw std::runtime_error("RF common repeated ROI begin");
        begun_=roi_=true;start_cycle_=cycle_;start_=snapshot();roi_max_.clear();
        for(auto& p:scopes_)p.second.samples.clear();
    }
    void end_roi() {
        if(!begun_||ended_)throw std::runtime_error("RF common invalid ROI end");
        end_cycle_=cycle_;end_=snapshot();roi_=false;ended_=true;conservation(start_,end_);
    }
    void event(const std::string& scope,const std::string& name,int slot,int64_t token,int address,int detail) {
        // Architecture observers share the callback but use dotted names.
        if(name.find('.')!=std::string::npos) return;
        if(name!="common_reset" && name.find("read_")!=0 && name.find("write_")!=0 &&
           name.find("fabric_")!=0 && name.find("bank_")!=0 && name.find("collector_")!=0 && name.find("wb_")!=0) return;
        Scope& s=scopes_[scope];
        if(name=="common_reset") {reset(s);return;}
        if(name=="fabric_config") {s.config={{"banks",U(slot)},{"read_ingresses",U(token)},{"total_words",U(address)},{"read_ports_per_bank",U(detail)},{"write_ports_per_bank",1}};return;}
        if(name=="fabric_write_config") {s.config["write_ingresses"]=slot;s.config["topology"]=address;s.config["groups"]=detail;return;}
        if(name=="fabric_physical_write_config") {
            if(slot<1||U(address)!=get(s.config,"banks")||U(detail)!=get(s.config,"write_ingresses"))
                fail(scope,"invalid physical write-port configuration");
            s.config["write_ports_per_bank"]=U(slot);return;
        }
        if(name=="collector_config") {s.config={{"slots",U(slot)},{"items",U(token)},{"read_ingresses",U(address)}};return;}
        if(name=="wb_config") {s.config={{"depth",U(slot)}};return;}
        if(name=="read_offer") {offer(scope,s,s.read_offer,"read",slot,token,address,detail);return;}
        if(name=="read_idle") {withdraw(s,s.read_offer,slot,"read");return;}
        if(name=="read_accept") {
            Pending p=take(scope,s.read_offer,slot,token,address,name);p.accepted=cycle_;p.detail=detail;
            if(s.reads.count(slot))fail(scope,"two outstanding reads on one ingress");
            const U b=get(s.config,"banks"),r=get(s.config,"read_ports_per_bank");
            if(!b||!r||address<0||U(address)>=get(s.config,"total_words")||detail<0||U(detail)/r!=U(address)%b)
                fail(scope,"invalid accepted bank/row/service-slot identity");
            s.reads.emplace(slot,p);++s.counts["read_accepted"];
            ++s.hist["ingress_"+std::to_string(slot)+"_bank"][U(address)%b];
            ++s.hist["bank_"+std::to_string(U(address)%b)+"_read_row"][U(address)/b];
            latency(scope,s,"latency_read_offer_accept",p.offered,p);sample(scope,s,name,slot,p);return;
        }
        if(name=="read_return"||name=="read_consume") {
            auto i=s.reads.find(slot);
            if(i==s.reads.end()||i->second.tag!=token)fail(scope,"orphan/mismatched "+name);
            Pending& p=i->second;
            if(name=="read_return") {
                if(!p.ready) {p.ready=true;p.ready_at=cycle_;++s.counts["read_returned"];latency(scope,s,"latency_read_accept_return",p.accepted,p);sample(scope,s,name,slot,p);}
                if(!detail)++s.counts["response_wait_events"];
            } else {
                if(!p.ready)fail(scope,"consumed read before return");
                ++s.counts["read_consumed"];latency(scope,s,"latency_read_offer_consume",p.offered,p);
                latency(scope,s,"latency_read_return_consume",p.ready_at,p);sample(scope,s,name,slot,p);s.reads.erase(i);
            }
            return;
        }
        if(name=="read_wait") {
            ++s.counts["read_wait_events"];
            if(detail<1||detail>3)fail(scope,"illegal RF route/address denial");
            ++s.counts[detail==1?"read_wait_outstanding":detail==2?"read_wait_bank_slot_busy":"read_wait_arbitration"];return;
        }
        if(name=="write_offer") {offer(scope,s,s.write_offer,"write",slot,token,address,detail);return;}
        if(name=="write_idle") {withdraw(s,s.write_offer,slot,"write");return;}
        if(name=="write_wait") {++s.counts["write_wait_events"];return;}
        if(name=="write_accept") {
            Pending p=take(scope,s.write_offer,slot,token,address,name);p.accepted=cycle_;++s.counts["write_accepted"];
            s.counts["write_committed_bytes"]+=bytes(detail);
            const U b=get(s.config,"banks");if(!b||address<0||U(address)>=get(s.config,"total_words"))fail(scope,"invalid write bank/address");
            ++s.hist["bank_"+std::to_string(U(address)%b)+"_write_row"][U(address)/b];
            latency(scope,s,"latency_write_offer_accept",p.offered,p);sample(scope,s,name,slot,p);return;
        }
        if(name=="bank_service") {
            if(token<0||address<0||detail<0||U(detail)>get(s.config,"read_ports_per_bank")||address>detail||address>token)
                fail(scope,"bank service overcommit");
            const std::string b="bank_"+std::to_string(slot)+"_";
            ++s.counts[b+"cycles"];s.counts[b+"eligible_demand_events"]+=token;s.counts[b+"read_grants"]+=address;
            s.counts[b+"free_response_slot_cycles"]+=detail;++s.hist[b+"eligible_demand"][token];
            ++s.hist[b+"read_grants_per_cycle"][address];return;
        }
        if(name=="bank_response") {
            const std::string b="bank_"+std::to_string(slot)+"_";
            s.counts[b+"occupied_response_slot_cycles"]+=token;s.counts[b+"held_response_slot_cycles"]+=address;
            s.counts[b+"offered_port_cycles"]+=detail;++s.hist[b+"held_response_slots"][address];return;
        }
        if(name=="bank_write") {
            const U ports=s.config.count("write_ports_per_bank")?get(s.config,"write_ports_per_bank"):1;
            if(address<0||U(address)>ports||address>token)fail(scope,"bank write overcommit");
            const std::string b="bank_"+std::to_string(slot)+"_";
            s.counts[b+"write_demand_events"]+=token;s.counts[b+"write_grants"]+=address;
            ++s.hist[b+"write_grants_per_cycle"][address];return;
        }
        if(name=="bank_write_slot") {
            const U b=get(s.config,"banks"),w=get(s.config,"write_ports_per_bank");
            if(!b||!w||slot<0||U(slot)>=b*w||token<0||U(token)>=get(s.config,"write_ingresses")||
               address<0||U(address)>=get(s.config,"total_words")||U(slot)/w!=U(address)%b)
                fail(scope,"invalid physical write service-slot identity");
            ++s.hist["write_service_slot"][U(slot)];
            ++s.hist["write_ingress_"+std::to_string(token)+"_bank"][U(address)%b];return;
        }
        if(name=="collector_offer") {offer(scope,s,s.command_offer,"collector",0,token,address,detail);return;}
        if(name=="collector_idle") {withdraw(s,s.command_offer,0,"collector");return;}
        if(name=="collector_accept") {
            Pending p=take(scope,s.command_offer,0,token,address,name);p.accepted=cycle_;
            if(s.collectors.count(slot))fail(scope,"collector slot reused while live");
            s.collectors.emplace(slot,p);++s.counts["collector_accepted"];s.counts["collector_requested_words"]+=address;
            latency(scope,s,"latency_collector_offer_accept",p.offered,p);sample(scope,s,name,slot,p);return;
        }
        if(name=="collector_item") {++s.hist["item_"+std::to_string(detail)+"_address"][address];return;}
        if(name=="collector_ready"||name=="collector_present"||name=="collector_consume") {
            auto i=s.collectors.find(slot);
            if(i==s.collectors.end()||i->second.tag!=token)fail(scope,"orphan/mismatched "+name);
            Pending& p=i->second;
            if(name=="collector_ready") {
                if(!p.ready){p.ready=true;p.ready_at=cycle_;++s.counts["collector_ready"];latency(scope,s,"latency_collector_accept_ready",p.accepted,p);sample(scope,s,name,slot,p);}
            } else if(name=="collector_present") {
                if(!p.ready)fail(scope,"collector presented incomplete slot");
                if(!detail)++s.counts["collector_ready_blocked_cycles"];
            } else {
                if(!p.ready)fail(scope,"collector consumed before ready");
                ++s.counts["collector_consumed"];latency(scope,s,"latency_collector_offer_consume",p.offered,p);
                latency(scope,s,"latency_collector_ready_consume",p.ready_at,p);sample(scope,s,name,slot,p);s.collectors.erase(i);
            }return;
        }
        if(name=="collector_state") {
            ++s.counts["collector_observed_cycles"];s.counts["collector_active_slot_cycles"]+=token;
            s.counts["collector_incomplete_slot_cycles"]+=address;s.counts["collector_command_wait_cycles"]+=detail;
            if(token==slot)++s.counts["collector_full_cycles"];
            ++s.hist["collector_occupancy"][token];
            if(roi_)roi_max_[scope]["collector_occupancy"]=std::max(roi_max_[scope]["collector_occupancy"],U(token));
            return;
        }
        if(name=="wb_offer") {offer(scope,s,s.wb_offer,"wb",0,token,address,detail);return;}
        if(name=="wb_idle") {withdraw(s,s.wb_offer,0,"wb");return;}
        if(name=="wb_enqueue") {
            Pending p=take(scope,s.wb_offer,0,token,address,name);p.accepted=cycle_;
            s.writes.push_back(p);++s.counts["wb_enqueued"];s.counts["wb_enqueued_bytes"]+=bytes(p.detail);
            latency(scope,s,"latency_wb_offer_enqueue",p.offered,p);sample(scope,s,name,slot,p);return;
        }
        if(name=="wb_commit") {
            if(s.writes.empty()||s.writes.front().tag!=token||s.writes.front().address!=address||s.writes.front().detail!=detail)
                fail(scope,"orphan/out-of-order WB bank commit");
            if(!s.acks.empty())fail(scope,"overwrote held WB ACK");
            Pending p=s.writes.front();s.writes.pop_front();p.ready_at=cycle_;p.ready=false;
            s.acks.push_back(p);++s.counts["wb_committed"];s.counts["wb_committed_bytes"]+=bytes(p.detail);
            latency(scope,s,"latency_wb_enqueue_commit",p.accepted,p);sample(scope,s,name,slot,p);return;
        }
        if(name=="wb_ack_present"||name=="wb_ack") {
            if(s.acks.empty()||s.acks.front().tag!=token)fail(scope,"orphan/mismatched WB ACK");
            Pending& p=s.acks.front();
            if(name=="wb_ack_present") {
                if(!p.ready){p.ready=true;++s.counts["wb_ack_presented"];latency(scope,s,"latency_wb_commit_ack_present",p.ready_at,p);}
            } else {
                if(!p.ready)fail(scope,"WB ACK consumed before present");
                ++s.counts["wb_acked"];s.counts["wb_acked_bytes"]+=bytes(p.detail);latency(scope,s,"latency_wb_offer_ack",p.offered,p);
                latency(scope,s,"latency_wb_enqueue_ack",p.accepted,p);sample(scope,s,name,slot,p);s.acks.pop_front();
            }return;
        }
        if(name=="wb_state") {
            ++s.counts["wb_observed_cycles"];s.counts["wb_fifo_entry_cycles"]+=token;
            s.counts["wb_ack_slot_cycles"]+=address;if(detail&1)++s.counts["wb_ingress_wait_cycles"];
            if(detail&2)++s.counts["wb_ack_wait_cycles"];
            if(token==slot)++s.counts["wb_full_cycles"];
            ++s.hist["wb_occupancy"][token];if(roi_)roi_max_[scope]["wb_occupancy"]=std::max(roi_max_[scope]["wb_occupancy"],U(token));return;
        }
        fail(scope,"unhandled common event "+name);
    }
    void finalize() const {conservation(Snapshot{},snapshot());if(ended_)conservation(start_,end_);}
    std::string report_json() const {
        if(!begun_||!ended_)throw std::runtime_error("RF common report requires complete marker ROI");
        finalize();const auto delta=difference(start_,end_);const auto final=snapshot();
        std::ostringstream o;o<<"{\"schema_version\":1,\"status\":\"PASS\",\"boundary\":\"(start_edge,end_edge]\",\"start_cycle\":"
            <<start_cycle_<<",\"end_cycle\":"<<end_cycle_<<",\"max_wait_limit\":"<<max_wait_
            <<",\"max_wait_meaning\":\"empirical timeout, not a fairness proof\",\"scopes\":{";
        bool first=true;const ScopeSnapshot empty;
        for(const auto& p:delta) {
            const auto a=start_.find(p.first);const auto& start=a==start_.end()?empty:a->second;
            o<<(first?"":",")<<quote(p.first)<<":{";first=false;
            o<<"\"config\":";counts_json(o,p.second.config);o<<",\"counters\":";counts_json(o,p.second.counts);
            o<<",\"whole_program_counters\":";counts_json(o,final.at(p.first).counts);
            o<<",\"histograms\":";hists_json(o,p.second.hist);o<<",\"resident_start\":";counts_json(o,start.live);
            o<<",\"resident_end\":";counts_json(o,p.second.live);o<<",\"resident_final_censored\":";counts_json(o,final.at(p.first).live);
            o<<",\"roi_maxima\":";const auto m=roi_max_.find(p.first);counts_json(o,m==roi_max_.end()?Counts{}:m->second);
            o<<",\"identity_samples\":[";bool f=true;
            for(const auto& v:scopes_.at(p.first).samples){o<<(f?"":",")<<v;f=false;}
            o<<"],\"final_pending_identity_samples\":[";
            bool pending_first=true;size_t pending_shown=0;U oldest_age=0;
            auto pending=[&](const std::string& reason,int slot,const Pending& token) {
                const U age=cycle_-token.offered;oldest_age=std::max(oldest_age,age);
                if(pending_shown++>=32)return;
                o<<(pending_first?"":",")<<"{\"id\":"<<token.id<<",\"reason\":"<<quote(reason)
                    <<",\"slot\":"<<slot<<",\"rtl_tag\":"<<token.tag<<",\"address\":"<<token.address
                    <<",\"offered_cycle\":"<<token.offered<<",\"accepted_cycle\":"<<token.accepted
                    <<",\"age_cycles\":"<<age<<'}';pending_first=false;
            };
            const auto& state=scopes_.at(p.first);
            for(const auto& v:state.read_offer)pending("read_offer_wait",v.first,v.second);
            for(const auto& v:state.reads)pending(v.second.ready?"read_response_held":"read_awaiting_return",v.first,v.second);
            for(const auto& v:state.write_offer)pending("write_offer_wait",v.first,v.second);
            for(const auto& v:state.command_offer)pending("collector_admission_wait",v.first,v.second);
            for(const auto& v:state.collectors)pending(v.second.ready?"collector_ready_not_consumed":"collector_gather",v.first,v.second);
            for(const auto& v:state.wb_offer)pending("wb_ingress_wait",v.first,v.second);
            for(const auto& v:state.writes)pending("wb_bank_commit_wait",-1,v);
            for(const auto& v:state.acks)pending("wb_ack_wait",-1,v);
            o<<"],\"final_oldest_pending_age_cycles\":"<<oldest_age<<'}';
        }
        o<<"}}";return o.str();
    }
};
