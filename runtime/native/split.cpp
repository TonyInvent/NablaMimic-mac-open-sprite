// Wall-clock replay only. No device, transport, or enable API.
#include "inner.hpp"
#include <atomic>
#include <ctime>
#include <cerrno>
#include <sched.h>

extern "C" int pd_check(void*,const double*,const double*,double*);
extern "C" const char* pd_error();

namespace {
using namespace motion;
using Ns = std::int64_t;
constexpr Ns period=2'000'000, deadline=10*period;
Ns now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1'000'000'000LL+t.tv_nsec;
}
void until(Ns when) {
    timespec t{when/1'000'000'000,when%1'000'000'000};
    int rc;
    do { rc=clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&t,nullptr); } while(rc==EINTR);
    check(!rc,"Absolute sleep failed");
}
struct Frame {
    Joints target{};
    Ns submitted=0;
};
struct Replay {
    std::vector<Frame> frames;
    std::atomic<int> published{-1};
    std::atomic<bool> blocked{false};
    explicit Replay(int count):frames(count){}
};
thread_local std::string message;
}

extern "C" {
void* split_new(int count) {
    if(count<1 || count>400) return nullptr;
    try { return new Replay(count); } catch(...) { return nullptr; }
}
void split_free(Replay* r) { delete r; }
const char* split_error() { return message.c_str(); }

// Single producer. A slot is written once, published, and never reused.
int split_submit(Replay* r,int seq,const double* target) {
    if(r->blocked.load()) return 1;
    if(seq<0 || seq>=int(r->frames.size()) || seq!=r->published.load()+1) {
        r->blocked=true;
        return -1;
    }
    auto& f=r->frames[seq];
    std::copy_n(target,31,f.target.begin());
    f.submitted=now();
    r->published.store(seq,std::memory_order_release);
    return r->blocked.load() ? 1 : 0;
}

// Logs contain timing, phase and scalar diagnostics only. The policy cannot
// renew its own deadline. The input ages originate in the recorded capture.
int split_consume(Replay* r,const Profile* profile,std::size_t bytes,void* pd,
                  Ns start,const double* sensors,const Ns* ages,const Ns* motor_ages,
                  double* rows) {
    try {
        check(bytes==sizeof(Profile),"Profile size mismatch");
        cpu_set_t cores,actual;
        CPU_ZERO(&cores); CPU_SET(2,&cores); CPU_ZERO(&actual);
        check(!sched_setaffinity(0,sizeof cores,&cores) &&
              !sched_getaffinity(0,sizeof actual,&actual) && CPU_EQUAL(&cores,&actual),
              "Inner CPU mismatch");
        const Profile& p=*profile;
        Joints anchor{};
        int last=-1;
        std::array<double,186> metrics{};
        for(int i=0;i<int(r->frames.size())*10;++i) {
            const int seq=i/10;
            const Ns due=start+i*period;
            const Ns source=start+seq*deadline-ages[seq];
            until(due);
            const Ns begin=now();
            double* log=rows+8*i;
            log[0]=double(begin-due)/1e6;
            log[1]=double(begin-source)/1e6;
            log[2]=-1;
            if(r->blocked) continue;
            if(begin>=due+period) log[2]=-2;
            else if(motor_ages[i]<0 || begin-due+motor_ages[i]>=deadline) log[2]=-3;
            if(log[2]<-1) { r->blocked=true; continue; }
            const int available=r->published.load(std::memory_order_acquire);
            if(seq>0 && last<seq-1) r->blocked=true;
            if(!r->blocked && available>=seq) {
                const auto& f=r->frames[seq];
                if(f.submitted>=source+deadline || f.submitted<start+seq*deadline) r->blocked=true;
                else if(last<seq && begin<source+deadline) last=seq;
            }
            if(last<seq && begin>=source+deadline) r->blocked=true;
            if(r->blocked) { log[2]=-4; continue; }
            Motors sensor{};
            std::copy_n(sensors+69*i,69,sensor.begin());
            const auto q=p.map.convert(sensor);
            if(!i) std::copy_n(q.begin(),31,anchor.begin());
            // Never extrapolate an expired target. While waiting, evaluate
            // the previous bounded position as a separate hold candidate.
            const bool fresh=last==seq && begin<source+deadline;
            Joints candidate=anchor;
            if(fresh) {
                Body body{};
                std::copy(q.begin(),q.end(),body.begin());
                Preview out{};
                out.target=r->frames[last].target;
                require_finite(out.target);
                project(p,RISE,body,out);
                candidate=out.bounded;
            }
            if(pd_check(pd,sensor.data(),candidate.data(),metrics.data()))
                throw std::runtime_error(pd_error());
            const Ns end=now();
            log[3]=double(end-begin)/1e6;
            log[4]=double(end-due)/1e6;
            log[5]=*std::min_element(metrics.begin(),metrics.begin()+31);
            log[6]=*std::max_element(metrics.begin()+31,metrics.begin()+62);
            log[7]=last;
            if(end>=due+period || end-due+motor_ages[i]>=deadline) {
                log[2]=end>=due+period ? -2 : -3;
                r->blocked=true;
                continue;
            }
            if(fresh && end>=source+deadline) {
                // Discard an in-flight computation which crossed expiry.
                // It must not become the next position anchor.
                log[2]=2;
                continue;
            }
            anchor=candidate;
            log[2]=fresh ? 1 : 0;
        }
        return 0;
    } catch(const std::exception& e) {
        r->blocked=true;
        message=e.what();
        return -1;
    }
}
}
