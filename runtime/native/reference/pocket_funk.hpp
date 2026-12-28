#pragma once
#include "policy_core.hpp"
#include "policy_feedback.hpp"
#include "sling_window.hpp"
#include <onnxruntime_cxx_api.h>
#include <fstream>
#include <vector>

namespace sprite_policy {
class PocketFunk {
    static Ort::SessionOptions options() {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
        return opts;
    }
    Ort::Session session_;
    Ort::MemoryInfo memory_=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    std::array<float,1050> history_{};
    double heading_cos_=1, heading_sin_=0;
    int next_=0;
public:
    PocketFunk(Ort::Env& env,const char* path): session_(env,path,options()) {
        Ort::AllocatorWithDefaultOptions allocator;
        auto matches=[](const Ort::TypeInfo& info, ONNXTensorElementDataType type, std::vector<int64_t> shape) {
            auto tensor=info.GetTensorTypeAndShapeInfo();
            return tensor.GetElementType()==type && tensor.GetShape()==shape;
        };
        if(session_.GetInputCount()!=2 || session_.GetOutputCount()!=1 ||
           std::string(session_.GetInputNameAllocated(0,allocator).get())!="history" ||
           std::string(session_.GetInputNameAllocated(1,allocator).get())!="frame" ||
           std::string(session_.GetOutputNameAllocated(0,allocator).get())!="action" ||
           !matches(session_.GetInputTypeInfo(0),ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,{1,10,105}) ||
           !matches(session_.GetInputTypeInfo(1),ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,{1}) ||
           !matches(session_.GetOutputTypeInfo(0),ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,{1,31}))
            throw std::runtime_error("Pocket Funk signature mismatch");
    }
    // Local change: reuse the session across dances, without retaining episode state.
    void reset_episode() {
        history_.fill(0);
        heading_cos_=1;
        heading_sin_=0;
        next_=0;
    }
    const auto& history() const { return history_; }
    void run(int64_t frame,std::array<float,31>& raw) {
        if(frame<0 || frame>=kPocketFrames)throw std::runtime_error("Invalid Pocket Funk frame");
        const int64_t hs[]={1,10,105}, fs[]={1}, os[]={1,31};
        Ort::Value inputs[]={Ort::Value::CreateTensor<float>(memory_,history_.data(),history_.size(),hs,3),
                             Ort::Value::CreateTensor<int64_t>(memory_,&frame,1,fs,1)};
        auto result=Ort::Value::CreateTensor<float>(memory_,raw.data(),raw.size(),os,2);
        const char* in[]={"history","frame"}, *out[]={"action"};
        session_.Run(Ort::RunOptions{nullptr},in,inputs,2,out,&result,1);
        for(float v:raw)if(!std::isfinite(v))throw std::runtime_error("Nonfinite Pocket Funk action");
    }
    // Use the exact sensor snapshot used for the other 99 inputs.
    void infer(const SuperMimicCore& core,const std::array<double,71>& state,
               const std::array<double,69>& sensor,int frame,std::array<float,31>& raw) {
        if(frame!=next_ || frame>=kPocketFrames)throw std::runtime_error("Pocket Funk sequence error");
        // R_world_body = R_world_sensor * [0 0 -1; 0 -1 0; -1 0 0].
        double w=sensor[65],x=sensor[66],y=sensor[67],z=sensor[68];
        const double n=w*w+x*x+y*y+z*z;
        if(!std::isfinite(n) || std::abs(n-1)>1e-6)throw std::runtime_error("Invalid IMU rotation");
        const double s=2/n;
        const double a[]={-s*(x*z+w*y),-s*(x*y-w*z),s*(y*y+z*z)-1};
        const double b[]={-s*(y*z-w*x),s*(x*x+z*z)-1,-s*(x*y+w*z)};
        if(frame==0) {
            // Align only heading at handoff. Retain measured roll and pitch.
            const double h=std::hypot(a[0],b[0]);
            if(h<1e-6)throw std::runtime_error("Undefined initial heading");
            heading_cos_=a[0]/h;
            heading_sin_=b[0]/h;
        }
        if(frame)std::move(history_.begin()+105,history_.end(),history_.begin());
        auto row=history_.end()-105;
        for(int j=0;j<31;++j) {
            row[j]=state[j]-core.defaults[j];
            row[68+j]=frame?core.previous[j]:0;
        }
        std::copy_n(state.begin()+31,37,row+31);
        for(int j=0;j<3;++j) {
            row[99+2*j]=heading_cos_*a[j]+heading_sin_*b[j];
            row[100+2*j]=heading_cos_*b[j]-heading_sin_*a[j];
        }
        for(auto p=row;p!=history_.end();++p)
            if(!std::isfinite(*p))throw std::runtime_error("Nonfinite Pocket Funk input");
        if(!frame)for(int i=0;i<9;++i)std::copy_n(row,105,history_.begin()+105*i);
        run(frame,raw);
        ++next_;
    }
    auto latest() const {return history_.end()-105;}
};

inline void replay_pocket(const char* model,const char* fixture,const char* result,bool feedback) {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"pocket-replay");
    PocketFunk actor(env,model);
    SuperMimicCore core;
    FeedbackMap map;
    for(int i=0;i<31;++i)map.motor_to_joint[i*31+i]=1;
    std::ifstream input(fixture,std::ios::binary);
    std::ofstream output(result,std::ios::binary);
    auto read=[&](auto& a) {
        if(!input.read(reinterpret_cast<char*>(a.data()),sizeof(a)))throw std::runtime_error("Short Pocket Funk fixture");
    };
    read(core.defaults);
    for(int i=0;i<kPocketFrames;++i) {
        std::array<double,69> sensor{};
        std::array<double,71> state{};
        std::array<float,31> raw{},recorded{};
        read(sensor);
        read(recorded);
        const auto body=map.convert(sensor);
        std::copy(body.begin(),body.end(),state.begin());
        actor.infer(core,state,sensor,i,raw);
        std::copy_n(feedback?raw.begin():recorded.begin(),31,core.previous.begin());
        output.write(reinterpret_cast<const char*>(&*actor.latest()),105*sizeof(float));
        output.write(reinterpret_cast<const char*>(raw.data()),sizeof(raw));
    }
    if(input.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Trailing Pocket Funk fixture data");
    output.close();
    if(!output)throw std::runtime_error("Pocket Funk replay write failed");
}
}
