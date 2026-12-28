// Device-free validation of the XSoma full-body calculation. No payload leaves this library.
#include "reference/xsoma_pd.hpp"
#include <memory>

namespace {
using namespace xsoma;
thread_local std::string error;

void ensure(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct ShadowPD {
    std::vector<Motor> motors;
    NativeKinematics kin;
    MotorPreview preview{};
    std::array<double,31> decoded_torque{};
    bool failed=false;
    explicit ShadowPD(const std::string& path,const double* kp,const double* kd)
      : motors(load_motors(path+"/motors.tsv")),kin(load_kinematics(path+"/kinematics.tsv",motors)) {
        use_peak_pd_command_caps(motors);
        sprite_faults::apply_wrist_effort_ceiling(motors);
        for (unsigned j=0;j<31;++j) {
            ensure(kp[j]>0 && kp[j]<=500 && kd[j]>0 && kd[j]<=5,"Invalid profile gains");
            preview.latest_target.kp[j]=kp[j];
            preview.latest_target.kd[j]=kd[j];
            if (sprite_faults::wrist_gains(kp[j], kd[j])) {
                const auto& joint=kin.joint_names[j];
                for (auto& m: motors) {
                    if (sprite_faults::wrist(m.name) &&
                        m.name.substr(0,m.name.size()-5)+"joint"==joint) {
                        ensure(m.rated_torque==.8 && m.mechanical_peak_torque==3., "V2 wrist profile");
                        m.faults.local=true;
                    }
                }
            }
        }
    }

    void evaluate(const double* feedback,const double* target,double* result) {
        ensure(!failed,"PD check latched");
        failed=true;
        for (unsigned j=0;j<31;++j) {
            auto& m=motors[j];
            ensure(std::isfinite(target[j]) && std::isfinite(feedback[j]) &&
                   std::isfinite(feedback[31+j]),"Non-finite PD input");
            m.last_position=feedback[j];
            m.last_velocity=feedback[31+j];
            if (const char* reason=m.faults.motion(m))
                throw std::runtime_error(std::string(reason)=="position" ?
                    "Measured position beyond hard limit" : "Feedback overspeed");
            preview.latest_target.position_rad[j]=target[j];
        }
        preview_final_motor_commands(motors,preview,kin,true,true,true);
        for (unsigned i=0;i<31;++i) {
            auto& m=motors[i];
            const auto bytes=protected_policy_payload(m,true,true);
            const auto p=decode_uint(bytes[0]*256+bytes[1],m.position_min,m.position_max,16);
            const auto v=decode_uint(bytes[2]*16+(bytes[3]>>4),m.velocity_min,m.velocity_max,12);
            const auto k=decode_uint((bytes[3]&15)*256+bytes[4],0.,500.,12);
            const auto d=decode_uint(bytes[5]*16+(bytes[6]>>4),0.,5.,12);
            const auto ff=decode_uint((bytes[6]&15)*256+bytes[7],m.torque_min,m.torque_max,12);
            const double tau=k*(p-m.last_position)+d*(v-m.last_velocity)+ff;
            ensure(p>=m.soft_position_min && p<=m.soft_position_max &&
                   p>m.hard_position_min && p<m.hard_position_max,"Quantized motor position");
            ensure(std::isfinite(tau) && std::abs(tau)<=m.commissioning_torque_cap+1e-9,"PD torque");
            if(m.name.find("ankle_motor")!=std::string::npos)
                ensure(k==0 && d==0,"Embedded ankle gains");
            result[i]=std::min(p-m.hard_position_min,m.hard_position_max-p);
            result[31+i]=std::abs(tau);
            result[62+i]=m.commissioning_torque_cap;
            result[93+i]=m.policy_torque_saturation_count;
            result[124+i]=k;
            result[155+i]=d;
            decoded_torque[i]=tau;
        }
        failed=false;
    }
};
}
extern "C" {
int ankle_geometry_enabled() {
#ifdef NABLA_ANKLE_GEOMETRY
    return 1;
#else
    return 0;
#endif
}
// Six doubles per side: coordinates and the row-major local derivative.
int ankle_map(int backward, size_t count, const double* x, double* out) {
    try {
        for(size_t k=0;k<count;++k,x+=31) {
            for(int side=0;side<2;++side,out+=6) {
                const int i=backward ? ankle::motor(side) : ankle::joint(side);
                const ankle::Vec input{x[i],x[i+1]};
                const auto s=backward ? ankle::inverse(side,input) : ankle::forward(side,input);
                const auto j=s.derivative;
                out[0]=s.value.x; out[1]=s.value.y;
                out[2]=j.a; out[3]=j.b; out[4]=j.c; out[5]=j.d;
            }
        }
        return 0;
    } catch(const std::exception& ex) { error=ex.what();return 1; }
}
const char* pd_error() { return error.c_str(); }
ShadowPD* pd_open(const char* dir,const double* kp,const double* kd) {
    try { return new ShadowPD(dir,kp,kd); }
    catch (const std::exception& ex) { error=ex.what();return nullptr; }
}
int pd_check(ShadowPD* checker,const double* sensor,const double* q,double* result) {
    try { checker->evaluate(sensor,q,result);return 0; }
    catch(const std::exception& ex) { error=ex.what();return 1; }
}
void pd_close(ShadowPD* checker) { delete checker; }
int pd_simulated_torque(const ShadowPD* checker,double* torque) {
    if(!checker || !torque || checker->failed) return 1;
    std::copy(checker->decoded_torque.begin(),checker->decoded_torque.end(),torque);
    return 0;
}
}
