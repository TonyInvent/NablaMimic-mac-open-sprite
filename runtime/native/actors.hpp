#pragma once
#include "reference/pocket_funk.hpp"
#include "reference/policy_gamepad.hpp"
#include "reference/policy_protection.hpp"
#include "ankle.hpp"
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string>

namespace motion {
using namespace sprite_policy;
using Matrix = std::array<double,9>;
using Motors = std::array<double,69>;
using Body = std::array<double,71>;
using Action = std::array<float,31>;
static_assert(SuperMimicCore::input_size == 993);

inline void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

// All fields crossing the Python boundary are contiguous binary64 arrays.
struct CalibratedFeedback : FeedbackMap {
    auto convert(const Motors& m) const {
        auto result=FeedbackMap::convert(m);
        for(int side=0;side<2;++side) {
            const int i=ankle::motor(side),j=ankle::joint(side);
            const auto state=ankle::inverse(side,{m[i],m[i+1]});
            const auto dq=state.derivative.apply({m[31+i],m[32+i]});
            result[j]=state.value.x; result[j+1]=state.value.y;
            result[31+j]=dq.x; result[32+j]=dq.y;
        }
        return result;
    }
};
struct Profile {
    Joints q0, kp, kd, effort, low, high;
    std::array<double,7> gains;
    Matrix ref;
    std::array<Joints,401> delta;
    CalibratedFeedback map;
    Joints joint_low, joint_high, kp_max, kd_max, motor_caps;
    double v2;  // Final ABI field supplied by the release checksum check in Config.
};
struct Sample {
    Motors sensor; // motor q, motor dq, P0 angular velocity, world-from-P0 wxyz
    Matrix waist;
    Joints applied;
    double supine, upright, stationary, heel, elbow;
    double forward, left, yaw, lt, a, connected, stop;
    double sequence, stamp, healthy;
};
enum Mode { RISE, TRANSFER, VELOCITY, DANCE, STANDING_CHECK };
struct Preview {
    Joints target, raw, inner, bounded, torque, limited;
    std::array<double,3> command;
    double mode, frame, armed, policy_ms, model_frame;
    std::array<double,1050> observation;
};

inline double smooth(double value) {
    double x = std::clamp(value,0.,1.);
    return x*x*(3-2*x);
}
inline Matrix rotate_z(Matrix m, double angle) {
    const double c=std::cos(angle), s=std::sin(angle);
    for(int i=0;i<3;++i) {
        double x=m[i], y=m[i+3];
        m[i]=c*x-s*y;
        m[i+3]=s*x+c*y;
    }
    return m;
}
inline Matrix orientation(const Motors& m) {
    double w=m[65], x=m[66], y=m[67], z=m[68];
    double n=w*w+x*x+y*y+z*z;
    check(std::abs(n-1)<1e-6,"IMU quaternion norm");
    const double s=2/n;
    return {-s*(x*z+w*y), -s*(x*y-w*z), s*(y*y+z*z)-1,
            -s*(y*z-w*x), s*(x*x+z*z)-1, -s*(x*y+w*z),
            s*(x*x+y*y)-1, -s*(y*z+w*x), -s*(x*z-w*y)};
}
inline double align_yaw(const Matrix& r, const Matrix& ref) {
    double best=-1, angle=0;
    for(int j=0;j<3;++j) {
        double score=std::min(std::hypot(r[j],r[j+3]),std::hypot(ref[j],ref[j+3]));
        if(score>best) {
            best=score;
            angle=std::atan2(ref[j+3],ref[j])-std::atan2(r[j+3],r[j]);
        }
    }
    return angle;
}
inline Ort::SessionOptions options(bool rise=false) {
    Ort::SessionOptions o;
    const char* threads=rise ? std::getenv("NABLA_RISE_THREADS") : nullptr;
    check(!threads || std::string(threads)=="1" || std::string(threads)=="2",
          "Expected one or two rise threads");
    const bool dual=threads && threads[0]=='2';
    o.SetIntraOpNumThreads(dual ? 2 : 1);
    // ORT uses one-based processor IDs. CPU 4 runs the caller.
    if(dual) o.AddConfigEntry("session.intra_op_thread_affinities","6");
    o.SetInterOpNumThreads(1);
    o.AddConfigEntry("session.intra_op.allow_spinning","0");
    return o;
}
inline void signature(Ort::Session& s, bool input, size_t i, const char* name,
                      std::vector<int64_t> dims, bool integer=false) {
    Ort::AllocatorWithDefaultOptions alloc;
    auto actual=input?s.GetInputNameAllocated(i,alloc):s.GetOutputNameAllocated(i,alloc);
    auto info=input?s.GetInputTypeInfo(i):s.GetOutputTypeInfo(i);
    auto t=info.GetTensorTypeAndShapeInfo();
    check(std::string(actual.get())==name && t.GetShape()==dims &&
          t.GetElementType()==(integer?ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT),
          "Actor tensor signature mismatch");
}
class Actors {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"nabla-shadow"};
    Ort::MemoryInfo memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    Ort::Session rise, walk;
    PocketFunk dance;
    const char* walk_output = "action";
    SuperMimicCore walking{}, dancing{};
    std::array<float,990> history{};
    Action previous{};
    template<class T, size_t N>
    Ort::Value tensor(std::array<T,N>& v, std::initializer_list<int64_t> shape) {
        return Ort::Value::CreateTensor<T>(memory,v.data(),N,shape.begin(),shape.size());
    }
    Action run_walk(std::array<float,993>& obs) {
        Action raw{};
        auto x=tensor(obs,{1,993}), y=tensor(raw,{1,31});
        const char *in="obs";
        walk.Run(Ort::RunOptions{nullptr},&in,&x,1,&walk_output,&y,1);
        return raw;
    }
    Action run_rise(std::array<float,9>& waist, int64_t frame) {
        check(frame>=0 && frame<350,"Compact rise row outside export");
        std::array<int64_t,1> idx{frame};
        Action target{};
        Ort::Value x[]={tensor(history,{1,10,99}),tensor(waist,{1,3,3}),tensor(idx,{1})};
        Ort::Value y[]={tensor(previous,{1,31}),tensor(target,{1,31})};
        const char* in[]={"history","waist","frame"};
        const char* out[]={"action","ctrl"};
        rise.Run(Ort::RunOptions{nullptr},in,x,3,out,y,2);
        return target;
    }
public:
    Actors(const std::string& dir, const Joints& defaults)
        :rise(env,(dir+"/rise.onnx").c_str(),options(true)),
         walk(env,(dir+"/velocity.onnx").c_str(),options()),
         dance(env,(dir+"/dance.onnx").c_str()) {
        check(rise.GetInputCount()==3 && rise.GetOutputCount()==2 &&
              walk.GetInputCount()==1 && walk.GetOutputCount()==1,"Actor arity");
        signature(rise,true,0,"history",{1,10,99});
        signature(rise,true,1,"waist",{1,3,3});
        signature(rise,true,2,"frame",{1},true);
        signature(rise,false,0,"action",{1,31});
        signature(rise,false,1,"ctrl",{1,31});
        signature(walk,true,0,"obs",{-1,993});
        // MacMimic uses the plural output name. Keep both exports byte-identical.
        Ort::AllocatorWithDefaultOptions alloc;
        if (std::string(walk.GetOutputNameAllocated(0,alloc).get())=="actions")
            walk_output="actions";
        signature(walk,false,0,walk_output,{-1,31});
        walking.defaults=dancing.defaults=defaults;
        std::array<float,9> identity{1,0,0,0,1,0,0,0,1};
        std::array<float,993> obs{};
        run_rise(identity,0);
        run_walk(obs);
        dance.run(0,previous);
        previous.fill(0);
    }
    void reset_walk() { walking.reset_episode(); }
    void reset_dance() { dancing.reset_episode(); dance.reset_episode(); }
    void infer(Mode mode, const Body& body, const Motors& sensor, const Matrix& waist,
               std::int64_t tick, int frame, Preview& result) {
        Action raw{};
        result.model_frame=frame;
        if(mode==RISE) {
            if(tick) std::move(history.begin()+99,history.end(),history.begin());
            auto row=history.end()-99;
            for(int j=0;j<31;++j) {
                row[j]=body[j]-walking.defaults[j];
                row[31+j]=.2*body[31+j];
                row[68+j]=previous[j];
            }
            for(int k=0;k<3;++k) {
                row[62+k]=.5*body[62+k];
                row[65+k]=body[65+k];
            }
            if(!tick) for(int i=0;i<9;++i) std::copy_n(row,99,history.begin()+99*i);
            std::array<float,9> w{};
            std::copy(waist.begin(),waist.end(),w.begin());
            auto target=run_rise(w,frame);
            raw=previous;
            std::copy(target.begin(),target.end(),result.target.begin());
            std::copy(history.begin(),history.end(),result.observation.begin());
        } else if(mode==DANCE) {
            dance.infer(dancing,body,sensor,frame,raw);
            std::copy(raw.begin(),raw.end(),dancing.previous.begin());
            std::copy(dance.history().begin(),dance.history().end(),result.observation.begin());
        } else {
            auto obs=walking.observe(body);
            raw=run_walk(obs);
            std::copy(raw.begin(),raw.end(),walking.previous.begin());
            walking.ready=true;
            std::copy(obs.begin(),obs.end(),result.observation.begin());
        }
        for(int j=0;j<31;++j) {
            check(std::isfinite(raw[j]) && std::abs(raw[j])<=20,"Invalid actor output");
            result.raw[j]=raw[j];
            if(mode!=RISE) result.target[j]=float(walking.defaults[j])+.25f*raw[j];
        }
    }
};
} // namespace motion
