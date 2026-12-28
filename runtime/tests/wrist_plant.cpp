// Device-free force model for a simulated plant. No live PD or transport ABI.
#include "../native/reference/xsoma_pd.hpp"
#include <memory>

namespace {
using namespace xsoma;
thread_local std::string message;
struct Plant {
    std::vector<Motor> motors;
    NativeKinematics mapping;
    MotorPreview preview{};
    Plant(const std::string& path, const double* kp, const double* kd)
        : motors(load_motors(path+"/motors.tsv")),
          mapping(load_kinematics(path+"/kinematics.tsv",motors)) {
        use_peak_pd_command_caps(motors);
        std::copy_n(kp,31,preview.latest_target.kp);
        std::copy_n(kd,31,preview.latest_target.kd);
    }
    void forces(const double* state, const double* target, double* out) {
        for(unsigned i=0;i<31;++i) {
            motors[i].last_position=state[i];
            motors[i].last_velocity=state[31+i];
            preview.latest_target.position_rad[i]=target[i];
        }
        preview_final_motor_commands(motors,preview,mapping,true,true,true);
        for(unsigned i=0;i<31;++i) {
            auto& m=motors[i];
            const auto b=protected_policy_payload(m,true,true);
            const double p=decode_uint(256*b[0]+b[1],m.position_min,m.position_max,16);
            const double v=decode_uint(16*b[2]+(b[3]>>4),m.velocity_min,m.velocity_max,12);
            const double k=decode_uint((b[3]&15)*256+b[4],0.,500.,12);
            const double d=decode_uint(16*b[5]+(b[6]>>4),0.,5.,12);
            const double f=decode_uint((b[6]&15)*256+b[7],m.torque_min,m.torque_max,12);
            const double effort=k*(p-state[i])+d*(v-state[31+i])+f;
            if(!(p>=m.soft_position_min && p<=m.soft_position_max &&
                 std::abs(effort)<=m.commissioning_torque_cap+1e-9))
                throw std::runtime_error("Encoded output violation on "+m.name);
            out[i]=effort;
            out[31+i]=k;
            out[62+i]=d;
            out[93+i]=std::min(p-m.hard_position_min,m.hard_position_max-p);
            out[124+i]=m.commissioning_torque_cap;
        }
    }
};
}

extern "C" {
const char* plant_error() {return message.c_str();}
Plant* plant_new(const char* path,const double* kp,const double* kd) {
    try {return new Plant(path,kp,kd);}
    catch(const std::exception& e) {message=e.what();return nullptr;}
}
void plant_delete(Plant* plant) {delete plant;}
int plant_forces(Plant* plant,const double* state,const double* target,double* out) {
    try {plant->forces(state,target,out);return 0;}
    catch(const std::exception& e) {message=e.what();return 1;}
}
}
