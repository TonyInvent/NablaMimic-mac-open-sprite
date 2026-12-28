#include "reference/imu_six_axis.hpp"
#include <string>

namespace {
using namespace sprite_imu;

struct Fusion {
    StaticBias calibration;
    SixAxis filter;
    bool supine;
    bool failed=false;
    explicit Fusion(bool face_up):supine(face_up) {}

    bool ingest(std::uint64_t ns, const std::int16_t* counts, double* output) {
        Vec3 a{},w{};
        for(int i=0;i<3;++i) {
            // P0 sensor axes to pelvis axes. Negate after promotion.
            a[i]=-int(counts[2-i])*(4*gravity/32768.);
            w[i]=-int(counts[5-i])*(2000*std::acos(-1.)/180/32768.);
        }
        if(!calibration.ready()) {
            calibration.add(a,w,ns);
            if(!calibration.ready()) return false;
            const auto mean=calibration.acceleration();
            const double agreement=mean[supine?0:2]/length(mean);
            if(agreement<(supine?std::cos(std::acos(-1.)/12):.9))
                throw std::runtime_error("IMU orientation disagrees with selected startup pose");
            filter.initialize(mean,calibration.bias(),ns);
        } else {
            filter.update(a,w,ns);
        }
        const auto rates=filter.corrected_gyro(w);
        const auto up=filter.up();
        const auto bias=filter.bias();
        for(int i=0;i<3;++i) {
            output[i]=-rates[2-i];
            output[7+i]=up[i];
            output[10+i]=bias[i];
        }
        // Same body-to-P0 convention as the XMimic SPIMU003 adapter.
        const auto& q=filter.quaternion();
        const double h=std::sqrt(.5);
        output[3]=h*(q[3]-q[1]);
        output[4]=h*(q[0]-q[2]);
        output[5]=h*(q[3]+q[1]);
        output[6]=-h*(q[0]+q[2]);
        return true;
    }
};
thread_local std::string error;
}

extern "C" void* fusion_new(int supine) { return new Fusion(supine!=0); }
extern "C" void fusion_free(Fusion* f) { delete f; }
extern "C" const char* fusion_error() { return error.c_str(); }
extern "C" int fusion_update(Fusion* f,std::uint64_t ns,const std::int16_t* counts,double* output) {
    try {
        if(f->failed) throw std::runtime_error("IMU fault latched");
        return f->ingest(ns,counts,output);
    } catch(const std::exception& e) {
        f->failed=true;
        error=e.what();
        return -1;
    }
}
