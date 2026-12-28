#pragma once
#ifdef NABLA_ANKLE_GEOMETRY
#include "ankle_geometry.hpp"
#else
#include "ankle_coefficients.hpp"
#endif
#include <array>
#include <cmath>
#include <stdexcept>

namespace ankle {
constexpr int joint(int side) { return side ? 10 : 4; }
constexpr int motor(int side) { return side ? 12 : 4; }
struct Vec { double x, y; };
struct Matrix {
    double a,b,c,d;
    Vec apply(Vec v) const { return {a*v.x+b*v.y,c*v.x+d*v.y}; }
    Vec transpose(Vec v) const { return {a*v.x+c*v.y,b*v.x+d*v.y}; }
    Matrix inverse() const {
        const double det=a*d-b*c;
        if (!std::isfinite(det) || std::abs(det)<1e-8)
            throw std::runtime_error("Invalid ankle Jacobian");
        return {d/det,-b/det,-c/det,a/det};
    }
};
struct State { Vec value; Matrix derivative; };

#ifdef NABLA_ANKLE_GEOMETRY
#include "ankle_linkage.inc"
#else
// Fit only inside the measured square. Transition continuously to the
// deployed affine map by the existing +/-0.386 rad joint boundaries.
inline Vec weight(double x) {
    constexpr double width=.386-.262;
    if (std::abs(x)<=.262) return {1.,0.};
    if (std::abs(x)>=.386) return {0.,0.};
    const double u=(std::abs(x)-.262)/width;
    return {1.-u*u*(3.-2.*u), -std::copysign(6.*u*(1.-u)/width,x)};
}

inline State forward(int side, Vec q) {
    const double p=q.x,r=q.y;
    if (!std::isfinite(p) || !std::isfinite(r) || (side!=0 && side!=1))
        throw std::runtime_error("Invalid ankle coordinates");
    const auto wp=weight(p), wr=weight(r);
    const double w=wp.x*wr.x;
    auto row = [&](const double* c,double& m,double& dp,double& dr) {
        m=c[0]+c[1]*p+c[2]*r;
        dp=c[1]; dr=c[2];
        if (w==0.) return;
        const double delta=p*(c[3]+p*(c[5]+c[8]*p)+r*(c[6]+c[9]*p+c[10]*r))
                          +r*(c[4]+r*(c[7]+r*c[11]))-m;
        const double fp=c[3]+2*c[5]*p+c[6]*r+3*c[8]*p*p+2*c[9]*p*r+c[10]*r*r;
        const double fr=c[4]+c[6]*p+2*c[7]*r+c[9]*p*p+2*c[10]*p*r+3*c[11]*r*r;
        m+=w*delta;
        dp+=w*(fp-dp)+wp.y*wr.x*delta;
        dr+=w*(fr-dr)+wp.x*wr.y*delta;
    };
    State s{};
    row(coefficients[2*side],s.value.x,s.derivative.a,s.derivative.b);
    row(coefficients[2*side+1],s.value.y,s.derivative.c,s.derivative.d);
    return s;
}

inline State inverse(int side,Vec m) {
    if (side!=0 && side!=1) throw std::runtime_error("Invalid ankle side");
    const auto& a=coefficients[2*side];
    const auto& b=coefficients[2*side+1];
    Vec q=Matrix{a[1],a[2],b[1],b[2]}.inverse().apply({m.x-a[0],m.y-b[0]});
    for (int i=0;i<8;++i) {
        const auto s=forward(side,q);
        const auto inv=s.derivative.inverse();
        const Vec e{m.x-s.value.x,m.y-s.value.y};
        if (std::abs(e.x)<1e-12 && std::abs(e.y)<1e-12) return {q,inv};
        const auto step=inv.apply(e);
        q.x+=step.x; q.y+=step.y;
    }
    throw std::runtime_error("Ankle inverse did not converge");
}

#endif

using Blocks=std::array<Matrix,2>;
template<class Motors,class Joints>
inline Blocks feedback(const Motors& drives,Joints& pos,Joints& vel) {
    Blocks blocks{};
    for (int side=0;side<2;++side) {
        const int i=motor(side),j=joint(side);
        const auto s=inverse(side,{drives[i].last_position,drives[i+1].last_position});
        const auto v=s.derivative.apply({drives[i].last_velocity,drives[i+1].last_velocity});
        pos[j]=s.value.x; pos[j+1]=s.value.y; vel[j]=v.x; vel[j+1]=v.y;
        blocks[side]=s.derivative;
    }
    return blocks;
}

template<class Joints>
inline double effort(const Blocks& blocks,const Joints& torque,int i) {
    const int side=i>=12;
    const int j=joint(side);
    const auto t=blocks[side].transpose({torque[j],torque[j+1]});
    if (i==motor(side)) return t.x;
    if (i==motor(side)+1) return t.y;
    throw std::runtime_error("Unexpected ankle motor index");
}
} // namespace ankle
