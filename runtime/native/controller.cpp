#include "inner.hpp"
#include <type_traits>

namespace motion {
using Clock=std::chrono::steady_clock;

class Pad {
    GamepadConfig limits=GamepadConfig::macmimic_xbox();
    bool released=false, a_up=false;
    double since=-1;
public:
    bool armed=false;
    std::array<double,3> cmd{};
    bool update(const Sample& s, bool still) {
        const double axes[]={s.forward,s.left,s.yaw};
        bool centered=true;
        for(double x:axes) {
            check(std::abs(x)<=1,"Xbox axis outside range");
            centered &= std::abs(x)<=limits.deadzone;
        }
        if(!s.connected) {
            released=armed=a_up=false;
            since=-1;
        } else if(!s.lt) {
            armed=false;
            released=centered;
        } else if(!armed) {
            armed=released && centered;
            released=false;
        }
        double scale[]={s.forward>=0?limits.forward:limits.reverse,limits.lateral_limit,limits.turn};
        for(int i=0;i<3;++i) {
            double x=axes[i];
            double goal=armed?std::copysign(std::max(0.,std::abs(x)-limits.deadzone)/
                                            (1-limits.deadzone)*scale[i],x):0;
            // Brake translation to zero before accelerating in the opposite
            // direction. A larger opposite stick request must not slow braking.
            if(i!=2 && cmd[i]*goal<0) goal=0;
            double step=(i==2?limits.yaw_acceleration:
                std::abs(goal)>std::abs(cmd[i])?limits.acceleration:limits.deceleration)/50;
            cmd[i]+=std::clamp(goal-cmd[i],-step,step);
        }
        if(!s.a) { a_up=s.connected; since=-1; }
        else if(!s.connected || !centered || !still || cmd!=std::array<double,3>{}) {
            a_up=false;
            since=-1;
        } else if(a_up) {
            if(since<0) since=s.stamp;
            if(s.stamp-since>=2-1e-9) return true;
        }
        return false;
    }
};

class Controller {
    Profile p;
    Actors actors;
    // The V2 bundle contains rows 0..349 and 401 adjustment samples.
    // The observation history advances at 50 Hz even after reference playback.
    static constexpr std::int64_t last_rise_frame=349;
    Mode mode=RISE;
    Pad pad;
    std::int64_t tick=0, start=0, up=0;
    int still=0, streak=0, frame=0, duration=0;
    bool returning_from_dance=false;
    double last=-1, heading=0, gap=.1, correction=0, elbow=0;
    Joints anchor{};
    Joints held_target{};
    unsigned substep=0;

    void transfer(const Sample& s,int length) {
        returning_from_dance=(mode==DANCE);
        mode=TRANSFER;
        start=tick;
        duration=length;
        anchor=s.applied;
        pad=Pad{};
        actors.reset_walk();
        still=0;
    }
    void rise_target(const Sample& s, Joints& target) {
        if(!up) {
            double w=smooth((tick+1)/50.);
            const auto& delta=p.delta.at(std::min<std::size_t>(tick,p.delta.size()-1));
            for(int j=0;j<31;++j) target[j]=(1-w)*anchor[j]+w*target[j]+delta[j];
            if(tick>=200 && tick<270) {
                elbow=std::max(.92*elbow,.2*smooth(1-s.elbow/.022));
                target[21]+=elbow*smooth((270-tick)/8.);
            }
            if(tick>=70 && tick<140) {
                double speed=gap<.1?std::clamp(gap-s.heel,0.,.022):0;
                gap=s.heel;
                correction=std::max(smooth((.008-gap+2.5*speed)/.020),.76*correction);
                double c=correction*smooth((140-tick)/12.);
                target[3]-=.115*c;
                target[0]-=.042*c;
            }
        }
        const double margin=p.gains[5]*std::acos(-1.)/180;
        for(int j:wrists) target[j]=std::clamp(target[j]*p.gains[4],p.low[j]+margin,p.high[j]-margin);
        if(p.v2)
            for(int j:{18,25}) target[j]=std::clamp(target[j],p.low[j],p.high[j]);
    }
    void policy(const Sample& s, Body& body, Preview& out) {
        auto root=orientation(s.sensor);
        if(mode==STANDING_CHECK) {
            check(!s.supine && s.upright && s.stationary && root[8]>.9,
                  "Standing shadow entry requires stationary upright feedback");
            check(s.connected && !s.lt && !s.a &&
                  std::max({std::abs(s.forward),std::abs(s.left),std::abs(s.yaw)})<=.12,
                  "Standing shadow entry requires neutral pad");
            for(int j=0;j<31;++j)
                check(body[j]>=p.joint_low[j] && body[j]<=p.joint_high[j],"Standing joint limit");
            if(tick<20) { out.mode=STANDING_CHECK; return; }
            transfer(s,50);
        }
        still=s.upright && s.stationary?std::min(20,still+1):0;
        // After confirmed rise, keep evaluating Recovery 09 with the pad
        // disarmed until stationary. The upright check below stays active.
        if(mode==RISE && up && tick>=up+150 && still>=20) transfer(s,50);
        if(mode==DANCE && frame==kPocketFrames) transfer(s,10);
        check(mode==RISE || root[8]>=.8,"Lost balance");
        if(mode==TRANSFER && tick-start>=duration+100) {
            if(still>=20) mode=VELOCITY;
            else if(tick-start>=duration+200) {
                // Both live handoffs can settle under zero-command XSoma.
                // Keep the original deadline for the standing shadow test.
                check(returning_from_dance || up!=0,"Unstable transition");
                check(s.upright,returning_from_dance ?
                      "Lost standing support after dance" : "Lost standing support after rise");
            }
        }
        if(mode==VELOCITY && pad.update(s,still>=20)) {
            anchor=s.applied;
            mode=DANCE;
            frame=0;
            actors.reset_dance();
            pad=Pad{};
        }
        int row=-1;
        Matrix waist=s.waist;
        if(mode==RISE) {
            if(!tick) {
                const double face_up=std::cos(std::acos(-1.)/12);
                check(s.supine && !s.upright && root[6]>=face_up && s.waist[6]>=face_up,
                      "Supine placement required");
                std::copy_n(body.begin(),31,anchor.begin());
                heading=align_yaw(root,p.ref);
            }
            if(up) check(s.upright,"Lost standing support");
            else {
                streak=tick>50 && s.upright?streak+1:0;
                if(streak>=50) up=tick;
                else check(tick<(p.v2 ? 600 : 400),"Rise timeout");
            }
            row=static_cast<int>(std::clamp<std::int64_t>((up?up-1:tick)-50,0,last_rise_frame));
            waist=rotate_z(waist,heading);
        } else if(mode==DANCE) row=frame;
        std::copy(pad.cmd.begin(),pad.cmd.end(),body.begin()+68);
        actors.infer(mode,body,s.sensor,waist,tick,row,out);
        if(mode==RISE) rise_target(s,out.target);
        if(mode==TRANSFER || mode==DANCE) {
            double w=mode==DANCE?smooth((++frame)/10.):smooth((tick-start+1.)/duration);
            for(int j=0;j<31;++j) out.target[j]=(1-w)*anchor[j]+w*out.target[j];
        }
        require_finite(out.target);
        out.command=pad.cmd;
        out.mode=mode;
        out.frame=frame;
        out.armed=pad.armed;
    }
public:
    bool fault=false;
    Controller(const Profile& profile,const char* dir,bool standing)
        :p(profile),actors(dir,p.q0),mode(standing?STANDING_CHECK:RISE) {}
    void step(const Sample& s,Preview& out) {
        check(!fault,"Fault latched");
        auto begin=Clock::now();
        check(s.stop==0,"Xbox operator stop");
        check(s.healthy==1,"Unhealthy feedback");
        check(s.sequence==tick && s.stamp>=0 && (!tick || (s.stamp>last && s.stamp-last<=.020000001)),
              "Feedback sequence or 20 ms clock violation");
        last=s.stamp;
        Body body{};
        auto feedback=p.map.convert(s.sensor);
        std::copy(feedback.begin(),feedback.end(),body.begin());
        policy(s,body,out);
        out.policy_ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        if(mode!=STANDING_CHECK) project(p,mode,body,out);
        held_target=out.target;
        substep=0;
        ++tick;
    }
    void inner_step(const Motors& sensor,double stamp,Preview& out) {
        check(!fault && tick && mode!=STANDING_CHECK && substep<9,"Invalid inner sample sequence");
        check(std::abs(stamp-last-.002*(substep+1))<1e-7,"Inner clock violation");
        Body body{};
        const auto feedback=p.map.convert(sensor);
        std::copy(feedback.begin(),feedback.end(),body.begin());
        out.target=held_target;
        out.mode=mode;
        out.frame=frame;
        project(p,mode,body,out);
        ++substep;
    }
};

thread_local std::string error;
extern "C" int motion_geometry_enabled() {
#ifdef NABLA_ANKLE_GEOMETRY
    return 1;
#else
    return 0;
#endif
}
extern "C" const char* motion_error() { return error.c_str(); }
extern "C" Controller* motion_create(const Profile* p,const char* dir,size_t profile,size_t sample,
                                     size_t preview,int standing) {
    try {
        check(profile==sizeof(Profile) && sample==sizeof(Sample) && preview==sizeof(Preview),"Motion ABI mismatch");
        return new Controller(*p,dir,standing!=0);
    } catch(const std::exception& e) { error=e.what(); return nullptr; }
}
extern "C" void motion_destroy(Controller* c) { delete c; }
extern "C" int motion_inner(Controller* c,const Motors* sensor,double stamp,Preview* out) {
    try {
        *out=Preview{};
        c->inner_step(*sensor,stamp,*out);
        return 0;
    } catch(const std::exception& e) { c->fault=true; error=e.what(); return -1; }
}
extern "C" int motion_step(Controller* c,const Sample* s,Preview* out) {
    try {
        *out=Preview{};
        c->step(*s,*out);
        return 0;
    } catch(const std::exception& e) { c->fault=true; error=e.what(); return -1; }
}
} // namespace motion
