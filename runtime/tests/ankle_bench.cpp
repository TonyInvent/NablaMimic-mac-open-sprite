// Device-free benchmark of the compiled XSoma preview. No transport or policy inference.
#include "../native/reference/xsoma_pd.hpp"
#include <chrono>
#include <iostream>

int main() {
    using namespace xsoma;
    using clock_type = std::chrono::steady_clock;
    auto motors=load_motors("hardware/motors.tsv");
    const auto kin=load_kinematics("hardware/kinematics.tsv",motors);
    use_peak_pd_command_caps(motors);
    MotorPreview preview{};
    preview.has_target=true;
    for(int i=0;i<31;++i) motors[i].last_position=kin.motor_offset[i];
    for(int j:{4,5,10,11}) {
        preview.latest_target.kp[j]=14.212230682373047;
        preview.latest_target.kd[j]=.9047786593437195;
    }
    std::vector<double> samples;
    samples.reserve(100000);
    double check=0.;
    for(int i=0;i<102000;++i) {
        for(int side=0;side<2;++side) {
            const int k=ankle::motor(side);
            const auto s=ankle::forward(side,{.34*std::sin(.013*i+side),.30*std::cos(.007*i)});
            motors[k].last_position=s.value.x;
            motors[k+1].last_position=s.value.y;
            motors[k].last_velocity=3.*std::cos(.013*i+side);
            motors[k+1].last_velocity=-2.*std::sin(.007*i);
        }
        const auto start=clock_type::now();
        preview_final_motor_commands(motors,preview,kin,true,true,i%10==0);
        const auto end=clock_type::now();
        if(i>=2000) samples.push_back(std::chrono::duration<double,std::micro>(end-start).count());
        check+=std::abs(motors[13].preview_feedforward_torque);
    }
    if(!std::isfinite(check) || check<=0.) return 1;
    std::sort(samples.begin(),samples.end());
    std::cout<<"{\"scope\":\"offline_preview_us\",\"samples\":"<<samples.size()
             <<",\"median\":"<<samples[49999]<<",\"p99\":"<<samples[98999]
             <<",\"max\":"<<samples.back()<<"}\n";
}
