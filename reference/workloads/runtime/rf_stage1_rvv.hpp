// Simulation-only RVV command/beat and adapter-result-to-bank-ACK ledger.
// All timestamps are stable pre-edge observations supplied by the harness.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class RvvRfStage1 {
    using Key = std::pair<std::string, long long>;
    struct Event { std::string scope, name; int slot; long long token; int address, detail; };
    struct Histogram {
        std::map<uint64_t,uint64_t> bins;
        uint64_t count=0, sum=0, carry_in=0;
        void add(uint64_t value, uint64_t weight=1, bool carried=false) {
            bins[value]+=weight;count+=weight;sum+=value*weight;if(carried)carry_in+=weight;
        }
        uint64_t percentile(unsigned percent) const {
            uint64_t target=(count*percent+99)/100, n=0;
            for (auto row:bins) { n+=row.second; if(n>=target) return row.first; }
            return 0;
        }
        std::string json() const {
            std::ostringstream o;
            o << "{\"count\":"<<count<<",\"sum_cycles\":"<<sum<<",\"roi_carry_in_count\":"<<carry_in
              <<",\"p50\":"<<percentile(50)<<",\"p95\":"<<percentile(95)
              <<",\"p99\":"<<percentile(99)<<",\"max\":"<<(bins.empty()?0:bins.rbegin()->first)
              <<",\"bins\":[";
            bool comma=false;
            for(auto row:bins) { if(comma)o<<','; comma=true; o<<'['<<row.first<<','<<row.second<<']'; }
            o<<"]}"; return o.str();
        }
    };
    struct Metrics { std::map<std::string,uint64_t> counts; std::map<std::string,Histogram> latency; };
    struct Tile { bool issued=false,ready=false,consumed=false; uint64_t issue=0,ready_cycle=0; int address=-1; };
    struct Command {
        uint64_t accepted=0; bool roi_input=false,first_source=false,response_ready=false,consumed=false;
        uint64_t response_cycle=0; int detail=0,owner=-1;
        std::map<int,std::pair<int,int>> sources; // source -> {word base, LMUL}
        std::map<std::pair<int,int>,Tile> source_tiles;
        std::map<int,Tile> beats;
    };
    struct Word {
        int lane=0,be=0; bool enqueued=false,acked=false;
        uint64_t enqueue_cycle=0;
    };
    struct Write {
        uint64_t input=0; int writer=0,base=0; bool stream=false,roi_input=false,done=false;
        std::map<int,Word> words;
    };
    struct Residents {
        uint64_t offers=0,commands=0,write_groups=0,input_words=0,input_bytes=0,enqueued_words=0,enqueued_bytes=0;
        std::string json() const {
            std::ostringstream o;
            o<<"{\"command_offers\":"<<offers<<",\"commands\":"<<commands
             <<",\"write_groups\":"<<write_groups<<",\"input_words\":"<<input_words
             <<",\"input_bytes\":"<<input_bytes<<",\"enqueued_words\":"<<enqueued_words
             <<",\"enqueued_bytes\":"<<enqueued_bytes<<'}'; return o.str();
        }
    };
    uint64_t cycle_=0,max_wait_=200000,roi_start_cycle_=0;
    bool roi_=false,roi_started_=false,roi_ended_=false,finalized_=false;
    Metrics all_,roi_metrics_;
    Residents roi_begin_,roi_end_;
    std::string roi_end_censored_="[]";
    std::vector<Event> pending_;
    std::vector<std::string> samples_;
    std::map<std::pair<std::string,bool>,unsigned> sample_counts_;
    std::map<Key,uint64_t> offers_;
    std::map<Key,Command> commands_;
    std::map<Key,Write> writes_;
    std::set<Key> completed_commands_,completed_writes_;

    static std::string quote(const std::string &s) {
        std::ostringstream o; o<<'"';
        for(unsigned char c:s) { if(c=='"'||c=='\\')o<<'\\'<<c; else if(c=='\n')o<<"\\n"; else if(c<32)o<<'?'; else o<<c; }
        o<<'"'; return o.str();
    }
    static unsigned bytes(int be) { unsigned n=0; for(int i=0;i<4;i++)n+=(be>>i)&1; return n; }
    static std::string root_scope(std::string s) {
        // Core and adapter have separate read-only processes, one command stream.
        auto at=s.find(".g_common_vrf");
        if(at==std::string::npos)at=s.find(".g_stage1_rvv");
        if(at==std::string::npos)at=s.find(".g_stage1_observe");
        if(at!=std::string::npos)s.resize(at);
        return s;
    }
    [[noreturn]] void fail(const std::string &message) const {
        throw std::runtime_error("RVV RF Stage1 cycle "+std::to_string(cycle_)+": "+message);
    }
    void require(bool okay,const std::string&message) const { if(!okay)fail(message); }
    void count(const std::string&name,uint64_t n=1) { all_.counts[name]+=n; if(roi_)roi_metrics_.counts[name]+=n; }
    void latency(const std::string&name,uint64_t start,uint64_t weight=1) {
        require(cycle_>=start,"negative "+name+" latency");
        uint64_t age=cycle_-start;
        require(age<=max_wait_,"maximum-wait guard exceeded for "+name);
        all_.latency[name].add(age,weight);
        if(roi_)roi_metrics_.latency[name].add(age,weight,start<=roi_start_cycle_);
    }
    Command &command(const Key&key) {
        auto it=commands_.find(key); require(it!=commands_.end(),"orphan command event token="+std::to_string(key.second));
        return it->second;
    }
    Write &write(const Key&key) {
        auto it=writes_.find(key); require(it!=writes_.end(),"orphan write event token="+std::to_string(key.second));
        return it->second;
    }
    static int phase(const Event&e) {
        if(e.name=="rvv.cmd_offer")return 0;
        if(e.name=="rvv.cmd_accept"||e.name=="rvv.write_input")return 1;
        if(e.name=="rvv.core_command"||e.name=="rvv.source"||e.name=="rvv.write_input_word")return 2;
        if(e.name=="rvv.tile_issue"||e.name=="rvv.write_enqueue")return 3;
        if(e.name=="rvv.source_tile_ready"||e.name=="rvv.beat_ready"||e.name=="rvv.response_ready")return 4;
        if(e.name=="rvv.beat_consume"||e.name=="rvv.write_ack")return 5;
        if(e.name=="rvv.response_consume"||e.name=="rvv.write_done")return 6;
        return 7;
    }
    void process(const Event&e) {
        Key key{root_scope(e.scope),e.token};
        if(samples_.size()<128 && sample_counts_[{e.name,roi_}]<2 &&
            e.name!="rvv.cmd_offer" && e.name!="rvv.cmd_wait" && e.name!="rvv.vector_issue_cycle") {
            ++sample_counts_[{e.name,roi_}];
            std::ostringstream o; o<<"{\"cycle\":"<<cycle_<<",\"roi\":"<<(roi_?"true":"false")
              <<",\"scope\":"<<quote(e.scope)<<",\"event\":"<<quote(e.name)<<",\"slot\":"<<e.slot
              <<",\"token\":"<<e.token<<",\"address\":"<<e.address<<",\"detail\":"<<e.detail<<'}';
            samples_.push_back(o.str());
        }
        if(e.name=="rvv.observer_error")fail("SV shadow write FIFO underflow");
        else if(e.name=="rvv.cmd_offer") {
            count("command_offer_port_cycles");
            if(offers_.emplace(key,cycle_).second)count("command_offered");
        } else if(e.name=="rvv.cmd_cancel") {
            require(offers_.erase(key)==1,"orphan command offer cancellation"); count("command_offer_cancelled");
        } else if(e.name=="rvv.cmd_accept") {
            require(!commands_.count(key)&&!completed_commands_.count(key),"duplicate command admission");
            auto offer=offers_.find(key); require(offer!=offers_.end(),"command admission without offer");
            latency("command_offer_to_accept",offer->second); offers_.erase(offer);
            Command c; c.accepted=cycle_; c.roi_input=roi_; c.detail=e.detail; commands_.emplace(key,c);
            count("commands_accepted");
        } else if(e.name=="rvv.core_command") {
            command(key).owner=e.slot;
        } else if(e.name=="rvv.source") {
            auto &c=command(key);
            require(c.sources.emplace(e.slot,std::make_pair(e.address,e.detail)).second,"duplicate command source");
        } else if(e.name=="rvv.tile_issue") {
            auto &t=command(key).source_tiles[{e.slot,e.detail}];
            require(!t.issued,"duplicate source/tile issue");
            t.issued=true;t.issue=cycle_;t.address=e.address;count("source_tiles_issued");
        } else if(e.name=="rvv.source_tile_ready") {
            auto &c=command(key); auto &t=c.source_tiles[{e.slot,e.detail}];
            require(t.issued&&!t.ready&&t.address==e.address,"orphan/duplicate/mismatched source tile ready");
            t.ready=true;t.ready_cycle=cycle_;count("source_tiles_ready");
            latency("command_to_source_tile_ready",c.accepted);latency("source_issue_to_ready",t.issue);
            latency("command_to_source_"+std::to_string(e.slot)+"_tile_ready",c.accepted);
            if(!c.first_source) { c.first_source=true;latency("command_to_first_source_tile_ready",c.accepted); }
        } else if(e.name=="rvv.beat_ready") {
            auto &c=command(key);auto &b=c.beats[e.slot];
            require(!b.ready,"duplicate operand beat readiness");b.ready=true;b.ready_cycle=cycle_;b.address=e.address;
            count("beats_ready");latency("command_to_beat_ready",c.accepted);
        } else if(e.name=="rvv.beat_consume") {
            auto &c=command(key);auto &b=c.beats[e.slot];
            // Commands with no vector sources can still launch a scalar-only
            // FP operation once the whole empty snapshot is ready.
            if(!b.ready && c.sources.empty() && c.response_ready) { b.ready=true;b.ready_cycle=c.response_cycle; }
            require(b.ready&&!b.consumed,"beat consumed before ready or twice"); b.consumed=true;
            count("beats_consumed");latency("command_to_beat_consume",c.accepted);latency("beat_ready_to_consume",b.ready_cycle);
        } else if(e.name=="rvv.response_ready") {
            auto &c=command(key);require(!c.response_ready,"duplicate whole-response readiness");
            c.response_ready=true;c.response_cycle=cycle_;count("responses_ready");latency("command_to_response_ready",c.accepted);
        } else if(e.name=="rvv.response_consume") {
            auto &c=command(key);require(c.response_ready&&!c.consumed,"whole-response consumed before ready or twice");
            c.consumed=true;count("responses_consumed");latency("command_to_response_consume",c.accepted);
            latency("response_ready_to_consume",c.response_cycle);
            if(roi_&&!c.roi_input)count("response_consumed_roi_carry_in");
        } else if(e.name=="rvv.write_input") {
            require(!writes_.count(key)&&!completed_writes_.count(key),"duplicate result input token");
            Write w;w.input=cycle_;w.writer=e.slot;w.base=e.address;w.stream=(e.detail&256)!=0;w.roi_input=roi_;
            writes_.emplace(key,w);count("write_inputs");count(e.slot?"pipe_result_inputs":"direct_result_inputs");
            if(w.stream)count("stream_result_inputs");
        } else if(e.name=="rvv.write_input_word") {
            auto &w=write(key);int be=e.detail&15;
            require(be!=0&&((e.detail>>8)&1)==w.writer,"bad input byte mask/writer identity");
            Word word;word.lane=e.slot;word.be=be;
            require(w.words.emplace(e.address,word).second,"duplicate word within result input");
            count("write_input_words");count("write_input_bytes",bytes(be));
        } else if(e.name=="rvv.write_enqueue") {
            auto &w=write(key);auto it=w.words.find(e.address);
            require(it!=w.words.end(),"enqueued word absent from result input");auto &word=it->second;
            require(!word.enqueued&&word.lane==e.slot&&word.be==(e.detail&15),"duplicate/mismatched word enqueue");
            word.enqueued=true;word.enqueue_cycle=cycle_;count("write_enqueued_words");count("write_enqueued_bytes",bytes(word.be));
            latency("result_input_to_fifo_enqueue",w.input);
        } else if(e.name=="rvv.write_ack") {
            auto &w=write(key);auto it=w.words.find(e.address);
            require(it!=w.words.end(),"ACK word absent from result input");auto &word=it->second;
            require(word.enqueued&&!word.acked&&word.lane==e.slot&&word.be==(e.detail&15),"orphan/duplicate/mismatched actual ACK");
            word.acked=true;count("write_acked_words");count("write_acked_bytes",bytes(word.be));
            latency("result_input_to_bank_ack",w.input);latency("fifo_enqueue_to_bank_ack",word.enqueue_cycle);
            latency(w.writer?"pipe_result_input_to_bank_ack":"direct_result_input_to_bank_ack",w.input);
            latency("result_input_byte_to_bank_ack",w.input,bytes(word.be));
            if(roi_&&!w.roi_input) { count("write_ack_roi_carry_in_words");count("write_ack_roi_carry_in_bytes",bytes(word.be)); }
        } else if(e.name=="rvv.write_done") {
            auto &w=write(key);require(!w.done,"duplicate result completion");
            for(const auto &row:w.words)require(row.second.acked,"result completed before all actual bank ACKs");
            w.done=true;count("write_results_completed");latency("result_input_to_group_done",w.input);
        } else if(e.name=="rvv.cmd_wait") {
            count("command_wait_cycles");
            for(int i=0;i<5;i++)if(e.detail&(1<<i))count("command_wait_reason_bit_"+std::to_string(i));
        } else if(e.name=="rvv.core_admission_wait") {
            count("core_admission_wait_cycles");
            for(int i=0;i<3;i++)if(e.detail&(1<<i))count("core_admission_wait_reason_bit_"+std::to_string(i));
        } else if(e.name=="rvv.wb_drain")count("write_drain_cycles");
        else if(e.name=="rvv.wb_read_block")count("write_blocked_by_read_cycles");
        else if(e.name=="rvv.fast_first")count("fast_first_tile_admissions");
        else if(e.name=="rvv.cmd_noop")count("empty_adapter_commands");
        else if(e.name=="rvv.bypass")count("no_rf_bypass_kind_"+std::to_string(e.slot));
        else if(e.name=="rvv.vector_issue_cycle")count(e.detail?"native_vector_issue_cycles":"native_no_vector_issue_cycles");
        else fail("unknown event "+e.name);
    }
    void flush() {
        std::stable_sort(pending_.begin(),pending_.end(),[](const Event&a,const Event&b){return phase(a)<phase(b);});
        for(const auto&e:pending_)process(e);
        pending_.clear();
        for(auto it=commands_.begin();it!=commands_.end();) {
            if(it->second.consumed) {
                for(const auto &t:it->second.source_tiles)require(t.second.ready,"whole response consumed with an incomplete source tile");
                completed_commands_.insert(it->first);it=commands_.erase(it);
            } else ++it;
        }
        for(auto it=writes_.begin();it!=writes_.end();) {
            if(it->second.done) {completed_writes_.insert(it->first);it=writes_.erase(it);} else ++it;
        }
    }
    Residents residents() const {
        Residents r;r.offers=offers_.size();r.commands=commands_.size();r.write_groups=writes_.size();
        for(const auto &entry:writes_)for(const auto &row:entry.second.words)if(!row.second.acked) {
            ++r.input_words;r.input_bytes+=bytes(row.second.be);
            if(row.second.enqueued) {++r.enqueued_words;r.enqueued_bytes+=bytes(row.second.be);}
        }
        return r;
    }
    static uint64_t value(const Metrics&m,const std::string&name) {auto it=m.counts.find(name);return it==m.counts.end()?0:it->second;}
    static std::string metrics_json(const Metrics&m) {
        std::ostringstream o;o<<"{\"counts\":{";bool comma=false;
        for(const auto &row:m.counts) {if(comma)o<<',';comma=true;o<<quote(row.first)<<':'<<row.second;}
        o<<"},\"latency_cycles\":{";comma=false;
        for(const auto &row:m.latency) {if(comma)o<<',';comma=true;o<<quote(row.first)<<':'<<row.second.json();}
        o<<"}}";return o.str();
    }
    std::string censored_json() const {
        std::ostringstream o;o<<'[';bool comma=false;unsigned examples=0;
        for(const auto &entry:offers_)if(examples++<24) {
            if(comma)o<<',';
            comma=true;o<<"{\"kind\":\"command_offer\",\"scope\":"<<quote(entry.first.first)
              <<",\"token\":"<<entry.first.second<<",\"age_cycles\":"<<cycle_-entry.second<<'}';
        }
        for(const auto &entry:commands_)if(examples++<24) {
            if(comma)o<<',';
            comma=true;o<<"{\"kind\":\"command\",\"scope\":"<<quote(entry.first.first)
              <<",\"token\":"<<entry.first.second<<",\"age_cycles\":"<<cycle_-entry.second.accepted
              <<",\"whole_response_ready\":"<<(entry.second.response_ready?"true":"false")<<'}';
        }
        for(const auto &entry:writes_)for(const auto &word:entry.second.words)
            if(!word.second.acked && examples++<24) {
                if(comma)o<<',';
                comma=true;o<<"{\"kind\":\"write_word\",\"scope\":"<<quote(entry.first.first)
                  <<",\"token\":"<<entry.first.second<<",\"age_cycles\":"<<cycle_-entry.second.input
                  <<",\"writer\":"<<entry.second.writer<<",\"address\":"<<word.first
                  <<",\"lane\":"<<word.second.lane<<",\"byte_mask\":"<<word.second.be
                  <<",\"enqueued\":"<<(word.second.enqueued?"true":"false")<<'}';
            }
        o<<']';return o.str();
    }
    void watchdog() const {
        for(const auto &row:offers_)require(cycle_-row.second<=max_wait_,"live command offer exceeds wait guard");
        for(const auto &row:commands_)require(cycle_-row.second.accepted<=max_wait_,"live command exceeds wait guard");
        for(const auto &row:writes_)require(cycle_-row.second.input<=max_wait_,"live result exceeds wait guard");
    }
public:
    void set_max_wait(uint64_t cycles) {require(cycles>0,"zero maximum wait");max_wait_=cycles;}
    void set_cycle(uint64_t cycle) {
        require(cycle>=cycle_,"cycle moved backwards");
        if(cycle!=cycle_) {flush();cycle_=cycle;if((cycle_&255)==0)watchdog();}
    }
    void event(const std::string&scope,const std::string&name,int slot,long long token,int address,int detail) {
        if(name.rfind("rvv.",0)!=0)return;
        require(!finalized_,"event after finalize");pending_.push_back({scope,name,slot,token,address,detail});
    }
    void begin_roi() {flush();require(!roi_started_,"duplicate ROI start");roi_started_=true;roi_start_cycle_=cycle_;roi_begin_=residents();roi_=true;}
    void end_roi() {flush();require(roi_&&!roi_ended_,"invalid ROI end");roi_end_=residents();roi_end_censored_=censored_json();roi_=false;roi_ended_=true;}
    void finalize() {
        if(finalized_)return;
        flush();watchdog();auto live=residents();
        require(value(all_,"commands_accepted")==value(all_,"responses_consumed")+live.commands,"command conservation failure");
        require(value(all_,"command_offered")==value(all_,"commands_accepted")+value(all_,"command_offer_cancelled")+live.offers,"command offer conservation failure");
        require(value(all_,"write_input_words")==value(all_,"write_acked_words")+live.input_words,"result word conservation failure");
        require(value(all_,"write_input_bytes")==value(all_,"write_acked_bytes")+live.input_bytes,"result byte conservation failure");
        require(value(all_,"write_enqueued_words")==value(all_,"write_acked_words")+live.enqueued_words,"enqueued word conservation failure");
        require(value(all_,"write_enqueued_bytes")==value(all_,"write_acked_bytes")+live.enqueued_bytes,"enqueued byte conservation failure");
        require(value(all_,"write_inputs")==value(all_,"write_results_completed")+live.write_groups,"result group conservation failure");
        if(roi_ended_) {
            require(roi_begin_.commands+value(roi_metrics_,"commands_accepted")==value(roi_metrics_,"responses_consumed")+roi_end_.commands,"ROI command conservation failure");
            require(roi_begin_.input_words+value(roi_metrics_,"write_input_words")==value(roi_metrics_,"write_acked_words")+roi_end_.input_words,"ROI word conservation failure");
            require(roi_begin_.input_bytes+value(roi_metrics_,"write_input_bytes")==value(roi_metrics_,"write_acked_bytes")+roi_end_.input_bytes,"ROI byte conservation failure");
            require(roi_begin_.enqueued_words+value(roi_metrics_,"write_enqueued_words")==value(roi_metrics_,"write_acked_words")+roi_end_.enqueued_words,"ROI FIFO word conservation failure");
        }
        finalized_=true;
    }
    std::string report_json() const {
        std::ostringstream o;o<<"{\"status\":\""<<(finalized_?"PASS":"UNFINALIZED")
          <<"\",\"result_origin\":\"RVV adapter valid-only direct/pipe input; ACK is actual per-lane bank acknowledgement\""
          <<",\"latency_window\":\"ROI distributions include samples whose ending event is in ROI; carry-in counts are explicit\""
          <<",\"ready_units\":\"source tile, executable snapshot/stream beat, whole command are distinct; only actual FP launches count beat consume\""
          <<",\"progress_scope\":\"vec_issue_fire sampled each active core clock; no-vector-issue is not whole-core stall and does not exclude scalar/memory progress\""
          <<",\"reset_scope\":\"Initial reset only; a mid-run reset requires a fresh observer instance\""
          <<",\"word_address_mapping\":\"bank=address%B; row=address/B; P and B are frozen in run parameters\""
          <<",\"all\":"<<metrics_json(all_)<<",\"roi\":"<<metrics_json(roi_metrics_)
          <<",\"roi_start_resident\":"<<roi_begin_.json()<<",\"roi_end_resident\":"<<roi_end_.json()
          <<",\"roi_end_censored_examples\":"<<roi_end_censored_
          <<",\"final_censored_resident\":"<<residents().json()<<",\"censored_examples\":"<<censored_json()
          <<",\"bounded_event_samples\":[";
        for(size_t i=0;i<samples_.size();i++){if(i)o<<',';o<<samples_[i];}
        o<<"]}";return o.str();
    }
};
