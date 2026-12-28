#pragma once
#include "actors.hpp"

namespace motion {
inline constexpr int wrists[]={19,20,26,27};

// One inner-loop sample. Never serialize an actuation packet or open a device.
inline void project(const Profile& p,Mode mode,const Body& body,Preview& out) {
    Joints joint_torque{};
    for(int j=0;j<31;++j) {
        const double q=body[j], dq=body[31+j], ratio=p.kd[j]/p.kp[j];
        const double center=q+ratio*dq, width=std::min(26.,p.effort[j])/p.kp[j];
        double x=out.target[j];
        if(mode==RISE) {
            bool wrist=std::find(std::begin(wrists),std::end(wrists),j)!=std::end(wrists);
            if(j==13 || wrist) {
                int k=wrist?2:0;
                x=q+p.gains[k]*(x-q)+(1-p.gains[k+1])*ratio*dq;
            }
            if(j==8 || j==9) {
                const double limit=j==8?8.1:6.2;
                if(std::abs(dq)>limit) x=std::clamp(x,center-width,center+width)-
                    std::clamp((dq-std::copysign(limit,dq))*p.gains[6],-.29,.29);
            }
        }
        out.inner[j]=std::clamp(x,center-width,center+width);
        out.bounded[j]=std::clamp(out.inner[j],p.joint_low[j],p.joint_high[j]);
        double tau=std::min(p.kp[j],p.kp_max[j])*(out.bounded[j]-q)-std::min(p.kd[j],p.kd_max[j])*dq;
        joint_torque[j]=std::clamp(tau,-p.effort[j],p.effort[j]);
    }
    // Virtual work: dq_joint = B dq_motor, so tau_motor = B^T tau_joint.
    for(int i=0;i<31;++i) {
        double torque=0;
        for(int j=0;j<31;++j) torque+=p.map.motor_to_joint[31*j+i]*joint_torque[j];
        out.torque[i]=torque;
        out.limited[i]=std::clamp(torque,-p.motor_caps[i],p.motor_caps[i]);
    }
    for(int side=0;side<2;++side) {
        const int j=ankle::joint(side),i=ankle::motor(side);
        const auto inv=ankle::forward(side,{body[j],body[j+1]}).derivative.inverse();
        const auto t=inv.transpose({joint_torque[j],joint_torque[j+1]});
        out.torque[i]=t.x; out.torque[i+1]=t.y;
        for(int k=i;k<=i+1;++k)
            out.limited[k]=std::clamp(out.torque[k],-p.motor_caps[k],p.motor_caps[k]);
    }
    require_finite(out.inner);
    require_finite(out.torque);
}
} // namespace motion
