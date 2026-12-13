#pragma once
// Simulation-only consumer of GPU/Carillon Stage-1 DPI events. This observer
// never supplies RTL inputs. Results use stable shadow IDs through native ACK;
// physical addresses are checked, never used as globally unique identities.
#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class AdapterRfStage1 {
    struct Event {
        std::string scope, name;
        int slot, address, detail;
        uint64_t token, cycle;
        bool roi;
    };
    struct Count { uint64_t run=0, roi=0; };
    struct Histogram {
        uint64_t count=0,sum=0,min=UINT64_MAX,max=0;
        std::map<unsigned,uint64_t> bins;
        void add(uint64_t n) {
            ++count;sum+=n;min=std::min(min,n);max=std::max(max,n);
            unsigned b=0;for(uint64_t v=n;v>1;v>>=1)++b;
            ++bins[n==0?0:b+1];
        }
        std::string json() const {
            std::ostringstream o;o<<"{\"count\":"<<count<<",\"sum_cycles\":"<<sum
                <<",\"min_cycles\":"<<(count?min:0)<<",\"max_cycles\":"<<max
                <<",\"log2_bins_zero_then_floor_plus_one\":{";
            bool first=true;for(auto &b:bins){if(!first)o<<',';first=false;o<<'"'<<b.first<<"\":"<<b.second;}
            return o.str()+"}}";
        }
    };
    struct Config { int partition=0,lanes=4,total_lanes=8,threads=0; };
    struct Result {
        bool gpu=false,reserved=false,ready=false,dispatched=false,roi_birth=false;
        uint64_t birth=0,ready_at=0,dispatch_at=0,id=0;
        int address=0,source=-1,write_port=-1,mask=1,pending=1;
        std::string scope;
    };
    struct Command {
        uint64_t admitted=0,ready_at=0,id=0;
        int thread=0,ingress=0;
        bool ready=false,released=false,terminal=false,roi_birth=false;
        std::string scope;
    };
    struct Write { uint64_t id,tag,at;int address;bool roi; };
    struct Activity {
        uint64_t observed=0,any_issue=0,no_issue=0,packets=0;
        uint64_t roi_observed=0,roi_any_issue=0,roi_no_issue=0,roi_packets=0;
    };
    struct Snapshot {
        uint64_t results=0,ready_live=0,dispatched_live=0,created=0,ready=0,dispatched=0,completed=0;
        uint64_t commands=0,admitted=0,finished=0,wb_live=0,enqueued=0,acked=0;
    };
    uint64_t cycle_=0,max_wait_=1000000,next_write_=0;
    uint64_t roi_begin_=0,roi_end_=0;
    bool roi_active_=false,roi_seen_=false,roi_ended_=false,finalized_=false;
    std::vector<Event> pending_;
    std::map<std::string,Count> counts_;
    std::map<std::string,Histogram> histograms_,roi_histograms_;
    std::map<std::string,Config> configs_;
    std::map<std::string,Result> results_;
    std::map<std::string,Command> commands_;
    std::map<std::string,std::deque<Write>> writes_;
    std::map<std::string,uint64_t> command_sequences_;
    std::map<std::string,Activity> activity_;
    std::map<std::string,uint64_t> roi_carry_in_;
    Snapshot roi_start_snapshot_,roi_end_snapshot_;
    std::vector<std::string> samples_,errors_;
    unsigned sampled_run_=0,sampled_roi_=0;
    uint64_t result_ready_=0,result_dispatched_=0,result_completed_=0;
    uint64_t result_ack_words_=0,wb_enqueued_=0,wb_acked_=0;
    uint64_t completed_left_censored_=0,completed_right_censored_=0;
    uint64_t result_created_=0,command_admitted_=0,command_finished_=0;
    static std::string quote(const std::string &s) {
        std::ostringstream o;o<<'"';
        for(unsigned char c:s) {
            if(c=='"'||c=='\\')o<<'\\'<<char(c);
            else if(c=='\n')o<<"\\n";
            else if(c=='\r')o<<"\\r";
            else if(c=='\t')o<<"\\t";
            else if(c<32)o<<'?';else o<<char(c);
        }
        return o.str()+'"';
    }
    static std::string key(const std::string &scope,uint64_t token) {
        return scope+"#"+std::to_string(token);
    }
    void error(const std::string &s) { if(errors_.size()<32)errors_.push_back(s); }
    void count(const Event &e) { auto &c=counts_[e.name];++c.run;if(e.roi)++c.roi; }
    bool in_roi(uint64_t begin,uint64_t end) const {
        (void)begin;
        return roi_seen_ && end>=roi_begin_ && end<=(roi_ended_?roi_end_:cycle_);
    }
    void latency(const std::string &name,uint64_t begin,uint64_t end) {
        if(end<begin){error("negative latency: "+name);return;}
        if(max_wait_&&end-begin>max_wait_)error("completed adapter interval exceeded max_wait: "+name);
        histograms_[name].add(end-begin);
        if(in_roi(begin,end)) {
            roi_histograms_[name].add(end-begin);
            if(begin<roi_begin_)++roi_carry_in_[name];
        }
    }
    void sample(const Event &e,const std::string &extra="") {
        auto &n=e.roi?sampled_roi_:sampled_run_;
        if(n>=48)return;
        ++n;
        std::ostringstream o;o<<"{\"cycle\":"<<e.cycle<<",\"roi\":"<<(e.roi?"true":"false")
            <<",\"scope\":"<<quote(e.scope)<<",\"event\":"<<quote(e.name)
            <<",\"slot\":"<<e.slot<<",\"token\":"<<e.token<<",\"address\":"<<e.address
            <<",\"detail\":"<<e.detail<<extra<<'}';samples_.push_back(o.str());
    }
    static int order(const Event &e) {
        if(e.name=="gpu.config"||e.name=="carillon.config")return 0;
        if(e.name=="carillon.command"||e.name=="carillon.result_reserve")return 1;
        if(e.name=="gpu.result_ready"||e.name=="carillon.result_ready"||e.name=="carillon.operand_ready")return 2;
        if(e.name=="gpu.result_dispatch"||e.name=="carillon.result_dispatch")return 3;
        if(e.name=="gpu.wb_ack")return 4;
        if(e.name=="gpu.wb_enqueue")return 5;
        if(e.name=="gpu.result_ack"||e.name=="carillon.result_ack")return 6;
        if(e.name=="carillon.collector_release")return 7;
        if(e.name=="carillon.issue"||e.name=="carillon.flush")return 8;
        return 9;
    }
    void process(const Event &e) {
        count(e);
        if(e.name=="gpu.config") {
            configs_[e.scope]={e.slot,e.address,int(e.token),0};return;
        }
        if(e.name=="carillon.config") {
            Config c;c.threads=e.address;configs_[e.scope]=c;return;
        }
        const auto k=key(e.scope,e.token);
        if(e.name=="carillon.result_reserve") {
            if(results_.count(k)){error("duplicate Carillon reservation "+k);return;}
            Result r;r.reserved=true;r.birth=e.cycle;r.id=e.token;r.address=e.address;
            r.scope=e.scope;r.roi_birth=e.roi;results_[k]=r;++result_created_;return;
        }
        if(e.name=="gpu.result_ready"||e.name=="carillon.result_ready") {
            bool gpu=e.name=="gpu.result_ready";
            if(gpu&&results_.count(k)){error("duplicate GPU result "+k);return;}
            if(!gpu&&!results_.count(k)){error("Carillon arrival without reservation "+k);return;}
            auto &r=results_[k];
            if(r.ready){error("duplicate result ready "+k);return;}
            if(!gpu&&r.address!=e.address)error("Carillon result address changed "+k);
            if(gpu){r.birth=e.cycle;r.roi_birth=e.roi;r.id=e.token;r.scope=e.scope;r.gpu=true;++result_created_;}
            r.ready=true;r.ready_at=e.cycle;r.address=e.address;
            r.source=gpu?e.slot:(e.detail&65535);r.mask=gpu?e.detail:1;r.pending=r.mask;
            ++result_ready_;
            if(r.mask<=0)error("empty result mask "+k);
            sample(e);return;
        }
        if(e.name=="gpu.result_dispatch"||e.name=="carillon.result_dispatch") {
            auto it=results_.find(k);
            if(it==results_.end()||!it->second.ready){error("dispatch without ready result "+k);return;}
            auto &r=it->second;
            if(r.dispatched){error("duplicate result dispatch "+k);return;}
            if(r.address!=e.address)error("result dispatch address changed "+k);
            if(r.gpu&&r.mask!=e.detail)error("GPU dispatch lane mask changed "+k);
            r.dispatched=true;r.dispatch_at=e.cycle;r.write_port=e.slot;++result_dispatched_;
            latency(r.gpu?"gpu.result_ready_to_wb_enqueue":"carillon.result_ready_to_wb_enqueue",r.ready_at,e.cycle);
            latency((r.gpu?"gpu.":"carillon.")+std::string("result_ready_to_wb_enqueue.source_")+
                std::to_string(r.source),r.ready_at,e.cycle);
            return;
        }
        if(e.name=="gpu.result_ack"||e.name=="carillon.result_ack") {
            auto it=results_.find(k);
            if(it==results_.end()||!it->second.dispatched){error("ACK without dispatched result "+k);return;}
            auto &r=it->second;
            int bit=1;
            if(r.gpu) {
                const auto c=configs_[e.scope];
                if(e.detail<0||e.detail>=c.lanes){error("GPU ACK lane out of range "+k);return;}
                bit=1<<e.detail;
                if(e.address!=r.address*c.lanes+e.detail)error("GPU ACK physical word mismatch "+k);
                int warp=r.address/32,reg=r.address%32;
                int physical=(warp*32+reg)*c.total_lanes+c.partition*c.lanes+e.detail;
                sample(e,",\"partition\":"+std::to_string(c.partition)+",\"warp\":"+std::to_string(warp)+
                    ",\"register\":"+std::to_string(reg)+",\"lane\":"+std::to_string(e.detail)+
                    ",\"physical_word\":"+std::to_string(physical));
            } else {
                if(e.address!=r.address)error("Carillon ACK physical word mismatch "+k);
                int threads=configs_[e.scope].threads;
                if(threads>0)sample(e,",\"thread\":"+std::to_string(e.address%threads)+
                    ",\"register\":"+std::to_string(e.address/threads)+",\"physical_word\":"+std::to_string(e.address));
            }
            if(!(r.pending&bit)){error("duplicate result word ACK "+k);return;}
            r.pending&=~bit;++result_ack_words_;
            latency(r.gpu?"gpu.wb_enqueue_to_bank_ack_word":"carillon.wb_enqueue_to_bank_ack_word",r.dispatch_at,e.cycle);
            latency(r.gpu?"gpu.result_ready_to_bank_ack_word":"carillon.result_ready_to_bank_ack_word",r.ready_at,e.cycle);
            latency((r.gpu?"gpu.":"carillon.")+std::string("result_ready_to_bank_ack_word.source_")+
                std::to_string(r.source),r.ready_at,e.cycle);
            if(!r.pending) {
                latency(r.gpu?"gpu.result_ready_to_last_bank_ack":"carillon.result_ready_to_last_bank_ack",r.ready_at,e.cycle);
                if(roi_seen_&&r.ready_at<roi_begin_&&e.cycle>=roi_begin_)++completed_left_censored_;
                if(roi_ended_&&r.ready_at<=roi_end_&&e.cycle>roi_end_)++completed_right_censored_;
                ++result_completed_;results_.erase(it);
            }
            return;
        }
        if(e.name=="gpu.wb_enqueue"||e.name=="gpu.wb_ack") {
            auto &q=writes_[key(e.scope,uint64_t(e.slot))];
            if(e.name=="gpu.wb_enqueue") {
                q.push_back({++next_write_,e.token,e.cycle,e.address,e.roi});++wb_enqueued_;
            } else {
                if(q.empty()){error("GPU FIFO orphan ACK "+e.scope);return;}
                auto w=q.front();q.pop_front();
                if(w.address!=e.address||w.tag!=e.token)error("GPU FIFO ACK order/tag/address mismatch "+e.scope);
                ++wb_acked_;latency("gpu.adapter_fifo_enqueue_to_native_ack",w.at,e.cycle);
            }
            return;
        }
        if(e.name=="gpu.command") {
            auto &last=command_sequences_[key(e.scope,uint64_t(e.slot))];
            if(e.token!=last+1)error("GPU command sequence discontinuity "+e.scope);
            last=e.token;sample(e);return;
        }
        if(e.name=="carillon.command") {
            if(commands_.count(k)){error("duplicate Carillon command "+k);return;}
            Command c;c.admitted=e.cycle;c.id=e.token;c.thread=e.address;c.ingress=e.slot;
            c.scope=e.scope;c.roi_birth=e.roi;commands_[k]=c;++command_admitted_;sample(e);return;
        }
        if(e.name=="carillon.operand_ready"||e.name=="carillon.collector_release"||
           e.name=="carillon.issue"||e.name=="carillon.flush") {
            auto it=commands_.find(k);
            if(it==commands_.end()){error("Carillon command endpoint without admission "+k+" "+e.name);return;}
            auto &c=it->second;
            if(e.name=="carillon.operand_ready") {
                if(c.ready)error("duplicate Carillon operand ready "+k);
                c.ready=true;c.ready_at=e.cycle;latency("carillon.command_to_operand_ready",c.admitted,e.cycle);
            } else if(e.name=="carillon.collector_release") {
                if(c.released)error("duplicate Carillon collector release "+k);
                c.released=true;
                if(c.ready)latency("carillon.operand_ready_to_collector_release",c.ready_at,e.cycle);
                Event endpoint=e;endpoint.name=e.detail==0?"carillon.release_native_issue":
                    e.detail==1?"carillon.release_collective_landing":"carillon.release_killed";count(endpoint);
            } else {
                if(c.terminal)error("duplicate Carillon native terminal "+k);
                c.terminal=true;
                if(e.name=="carillon.issue"&&c.ready)latency("carillon.operand_ready_to_native_issue",c.ready_at,e.cycle);
            }
            if(c.released&&c.terminal){commands_.erase(it);++command_finished_;}
            return;
        }
        if(e.name=="gpu.source"||e.name=="carillon.source"||e.name=="gpu.local_full_global_free")sample(e);
        // Wait samples are bounded and explicitly event counts, not core stalls.
        if(e.name.find("wait")!=std::string::npos) {
            Event reason=e;reason.name=e.name+".reason_"+std::to_string(e.detail);count(reason);
            sample(e);
        }
    }
    void flush() {
        std::map<std::string,std::pair<uint64_t,bool>> per_edge_activity;
        for(auto&e:pending_)if(e.name=="gpu.core_activity"||e.name=="carillon.core_activity") {
            auto &a=per_edge_activity[e.name];
            a.first+=uint64_t(e.detail);a.second=e.roi;
        }
        for(auto &edge:per_edge_activity) {
            auto &a=activity_[edge.first];uint64_t n=edge.second.first;
            ++a.observed;a.any_issue+=n!=0;a.no_issue+=n==0;a.packets+=n;
            if(edge.second.second) {
                ++a.roi_observed;a.roi_any_issue+=n!=0;a.roi_no_issue+=n==0;a.roi_packets+=n;
            }
        }
        std::stable_sort(pending_.begin(),pending_.end(),[](const Event&a,const Event&b){return order(a)<order(b);});
        for(auto&e:pending_)process(e);
        pending_.clear();
    }
    Snapshot snapshot() const {
        Snapshot s;s.results=results_.size();s.created=result_created_;s.ready=result_ready_;
        s.dispatched=result_dispatched_;s.completed=result_completed_;s.commands=commands_.size();
        s.admitted=command_admitted_;s.finished=command_finished_;s.enqueued=wb_enqueued_;s.acked=wb_acked_;
        for(auto&r:results_){s.ready_live+=r.second.ready;s.dispatched_live+=r.second.dispatched;}
        for(auto&q:writes_)s.wb_live+=q.second.size();
        return s;
    }
    static std::string snapshot_json(const Snapshot &s) {
        std::ostringstream o;o<<"{\"result_live\":"<<s.results<<",\"ready_live\":"<<s.ready_live
            <<",\"dispatched_live\":"<<s.dispatched_live<<",\"result_created\":"<<s.created
            <<",\"result_ready\":"<<s.ready<<",\"result_dispatched\":"<<s.dispatched
            <<",\"result_completed\":"<<s.completed<<",\"carillon_commands_live\":"<<s.commands
            <<",\"carillon_commands_admitted\":"<<s.admitted<<",\"carillon_commands_finished\":"<<s.finished
            <<",\"gpu_wb_live\":"<<s.wb_live<<",\"gpu_wb_enqueued\":"<<s.enqueued<<",\"gpu_wb_acked\":"<<s.acked<<'}';
        return o.str();
    }
    static bool boundary_valid(const Snapshot &a,const Snapshot &b) {
        return a.results+b.created-a.created-(b.completed-a.completed)==b.results &&
            a.ready_live+b.ready-a.ready-(b.completed-a.completed)==b.ready_live &&
            a.dispatched_live+b.dispatched-a.dispatched-(b.completed-a.completed)==b.dispatched_live &&
            a.commands+b.admitted-a.admitted-(b.finished-a.finished)==b.commands &&
            a.wb_live+b.enqueued-a.enqueued-(b.acked-a.acked)==b.wb_live;
    }
    void check_ages() {
        if(!max_wait_)return;
        for(auto &r:results_)if(cycle_-r.second.birth>max_wait_)
            error("result exceeded max_wait: "+r.first);
        for(auto &c:commands_)if(cycle_-c.second.admitted>max_wait_)
            error("command exceeded max_wait: "+c.first);
        for(auto &q:writes_)for(auto &w:q.second)if(cycle_-w.at>max_wait_)
            error("write FIFO entry exceeded max_wait: "+q.first+" id="+std::to_string(w.id));
    }
public:
    void set_cycle(uint64_t cycle) {
        flush();
        if(cycle<cycle_)error("observer cycle moved backwards");
        cycle_=cycle;
        if((cycle_&255)==0)check_ages();
    }
    void set_max_wait(uint64_t cycles) {max_wait_=cycles;}
    void event(const std::string &scope,const std::string &name,int slot,int64_t token,int address,int detail) {
        if(name.rfind("gpu.",0)!=0&&name.rfind("carillon.",0)!=0)return;
        if(finalized_){error("event after finalize");return;}
        pending_.push_back({scope,name,slot,address,detail,uint64_t(token),cycle_,roi_active_});
    }
    void begin_roi() {
        flush();roi_start_snapshot_=snapshot();roi_active_=true;roi_seen_=true;roi_ended_=false;roi_begin_=cycle_+1;
    }
    void end_roi() {
        flush();roi_end_snapshot_=snapshot();roi_active_=false;roi_ended_=true;roi_end_=cycle_;
    }
    void finalize() {
        flush();if(finalized_)return;
        check_ages();
        uint64_t ready=0,dispatched=0,queued=0;
        for(auto &v:results_){ready+=v.second.ready;dispatched+=v.second.dispatched;}
        for(auto &q:writes_)queued+=q.second.size();
        if(result_ready_!=result_completed_+ready)error("result-ready conservation failed");
        if(result_dispatched_!=result_completed_+dispatched)error("result-dispatch conservation failed");
        if(wb_enqueued_!=wb_acked_+queued)error("GPU FIFO write conservation failed");
        if(result_created_!=result_completed_+results_.size())error("result creation conservation failed");
        if(command_admitted_!=command_finished_+commands_.size())error("Carillon command conservation failed");
        if(roi_ended_&&!boundary_valid(roi_start_snapshot_,roi_end_snapshot_))error("adapter ROI boundary conservation failed");
        finalized_=true;
        if(!errors_.empty())throw std::runtime_error("Stage1 adapter validation: "+errors_.front());
    }
    std::string report_json() {
        flush();
        std::ostringstream o;o<<"{\"schema_version\":1,\"observer\":\"adapter-rf-stage1\",\"valid\":"
            <<(errors_.empty()?"true":"false")<<",\"finalized\":"<<(finalized_?"true":"false")
            <<",\"cycle\":"<<cycle_<<",\"roi_seen\":"<<(roi_seen_?"true":"false")
            <<",\"roi_begin_inclusive\":"<<roi_begin_<<",\"roi_end_inclusive\":"<<(roi_ended_?roi_end_:cycle_)
            <<",\"semantics\":{\"waits\":\"overlapping candidate/result events, not a disjoint core-stall breakdown\","
              "\"gpu_result_sources\":[\"fp_load\",\"convert_to_fp\",\"fp_backend\",\"collective_reduce\",\"simple_unbuffered_at_issue\"],"
              "\"carillon_local_full_global_free\":\"not applicable: admission searches the shared collector pool; reason 2 is admission contention\","
              "\"latency_roi_policy\":\"latency endpoint in ROI; carry-in intervals included and separately counted\","
              "\"native_activity\":\"GPU any-partition execute_fire; Carillon countones(unit_accept). No-native-issue cycles can contain in-flight work; not causal recoverable stalls.\"},\"events\":{";
        bool first=true;for(auto &c:counts_){if(!first)o<<',';first=false;o<<quote(c.first)<<":{\"run\":"<<c.second.run<<",\"roi\":"<<c.second.roi<<'}';}
        o<<"},\"native_activity\":{";first=true;
        for(auto &v:activity_) {
            if(!first)o<<',';
            first=false;auto &a=v.second;
            o<<quote(v.first)<<":{\"run\":{\"cycles\":"<<a.observed<<",\"cycles_with_any_native_issue\":"<<a.any_issue
                <<",\"cycles_without_native_issue\":"<<a.no_issue<<",\"native_issue_packets\":"<<a.packets
                <<"},\"roi\":{\"cycles\":"<<a.roi_observed<<",\"cycles_with_any_native_issue\":"<<a.roi_any_issue
                <<",\"cycles_without_native_issue\":"<<a.roi_no_issue<<",\"native_issue_packets\":"<<a.roi_packets<<"}}";
        }
        o<<"},\"latencies_run\":{";first=true;
        for(auto &h:histograms_){if(!first)o<<',';first=false;o<<quote(h.first)<<':'<<h.second.json();}
        o<<"},\"latencies_roi_endpoint\":{";first=true;
        for(auto &h:roi_histograms_){if(!first)o<<',';first=false;o<<quote(h.first)<<':'<<h.second.json();}
        o<<"},\"roi_latency_carry_in\":{";first=true;
        for(auto &v:roi_carry_in_){if(!first)o<<',';first=false;o<<quote(v.first)<<':'<<v.second;}
        o<<"},\"roi_boundary\":{\"start\":"<<snapshot_json(roi_start_snapshot_)
            <<",\"end\":"<<snapshot_json(roi_end_snapshot_)
            <<",\"end_captured\":"<<(roi_ended_?"true":"false")
            <<",\"conservation_valid\":"<<((!roi_ended_||boundary_valid(roi_start_snapshot_,roi_end_snapshot_))?"true":"false");
        uint64_t queued=0,overdue=0,left_live=0,right_live=0;
        for(auto&q:writes_)queued+=q.second.size();
        for(auto&r:results_) {
            overdue+=max_wait_&&cycle_-r.second.birth>max_wait_;
            left_live+=roi_seen_&&r.second.birth<roi_begin_;
            right_live+=roi_seen_&&r.second.birth<=(roi_ended_?roi_end_:cycle_);
        }
        o<<"},\"conservation\":{\"ready\":"<<result_ready_<<",\"dispatched\":"<<result_dispatched_
            <<",\"completed\":"<<result_completed_<<",\"acked_words\":"<<result_ack_words_
            <<",\"gpu_fifo_enqueued\":"<<wb_enqueued_<<",\"gpu_fifo_acked\":"<<wb_acked_
            <<",\"gpu_fifo_live\":"<<queued<<"},\"censored\":{\"live_results\":"<<results_.size()
            <<",\"live_commands\":"<<commands_.size()<<",\"live_results_left_of_roi\":"<<left_live
            <<",\"live_results_at_roi_right_boundary\":"<<(roi_ended_?roi_end_snapshot_.results:right_live)<<",\"completed_left_crossing\":"<<completed_left_censored_
            <<",\"completed_right_crossing\":"<<completed_right_censored_<<",\"overdue_live_results\":"<<overdue
            <<",\"max_wait_cycles\":"<<max_wait_<<"},\"samples\":[";
        for(size_t i=0;i<samples_.size();++i){if(i)o<<',';o<<samples_[i];}
        o<<"],\"pending_examples\":[";
        unsigned shown=0;
        for(auto &v:results_)if(shown<16) {
            if(shown++)o<<',';
            auto &r=v.second;
            o<<"{\"kind\":\"result\",\"scope\":"<<quote(r.scope)<<",\"id\":"<<r.id
                <<",\"age_cycles\":"<<cycle_-r.birth<<",\"address\":"<<r.address
                <<",\"pending_mask\":"<<r.pending<<",\"stage\":"
                <<quote(r.dispatched?"await_native_bank_ack":r.ready?"await_wb_enqueue":"await_result_arrival")<<'}';
        }
        for(auto &v:commands_)if(shown<16) {
            if(shown++)o<<',';
            auto &c=v.second;
            o<<"{\"kind\":\"carillon_command\",\"scope\":"<<quote(c.scope)<<",\"id\":"<<c.id
                <<",\"thread\":"<<c.thread<<",\"age_cycles\":"<<cycle_-c.admitted<<",\"stage\":"
                <<quote(c.released?"collective_wait_native_issue":c.terminal?"killed_wait_collector_release":
                    c.ready?"ready_wait_native_issue":"await_operands")<<'}';
        }
        for(auto &q:writes_)for(auto &w:q.second)if(shown<16) {
            if(shown++)o<<',';
            o<<"{\"kind\":\"gpu_wb\",\"scope_port\":"<<quote(q.first)<<",\"id\":"<<w.id
                <<",\"address\":"<<w.address<<",\"age_cycles\":"<<cycle_-w.at
                <<",\"stage\":\"await_native_bank_ack\"}";
        }
        o<<"],\"errors\":[";for(size_t i=0;i<errors_.size();++i){if(i)o<<',';o<<quote(errors_[i]);}
        return o.str()+"]}";
    }
};
