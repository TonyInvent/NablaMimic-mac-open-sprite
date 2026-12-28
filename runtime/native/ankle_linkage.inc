// Local frame at the pitch/roll intersection. CAD lengths are in mm.
// The foot moves by Ry(pitch) Rx(roll). Positive encoder angle rotates
// the corresponding neutral crank about -X on both sides.
struct Point {
    double x,y,z;
    Point operator-(Point b) const { return {x-b.x,y-b.y,z-b.z}; }
    double dot(Point b) const { return x*b.x+y*b.y+z*b.z; }
};
struct Anchor { Point a,dp,dr; };
struct Foot {
    double cp,sp,cr,sr;
    explicit Foot(Vec q):cp(std::cos(q.x)),sp(std::sin(q.x)),
                         cr(std::cos(q.y)),sr(std::sin(q.y)) {}
    Anchor operator()(const Link& l) const {
        const double y=cr*l.fy-sr*l.fz, z=sr*l.fy+cr*l.fz;
        const Point a{cp*l.fx+sp*z,y,-sp*l.fx+cp*z};
        return {a,{a.z,0.,-a.x},{sp*y,-z,cp*y}};
    }
};
struct Crank { Point p,du; };
inline Crank crank(const Link& l,double u) {
    const double c=std::cos(u),s=std::sin(u);
    const double y=l.ry*c+l.rz*s,z=l.rz*c-l.ry*s;
    return {{l.cx,l.cy+y,l.cz+z},{0.,z,-y}};
}

// F=(|p-a|^2-L^2)/(2L). The two rows of H=-dF/dq and the diagonal
// D=dF/du give G=du/dq=D^-1 H on the neutral assembly branch.
struct Row { double residual,dp,dr,du; };
inline Row closure(const Link& l,const Anchor& a,const Crank& c) {
    const auto d=c.p-a.a;
    return {(d.dot(d)-l.length*l.length)/(2*l.length),
            d.dot(a.dp)/l.length,d.dot(a.dr)/l.length,d.dot(c.du)/l.length};
}
inline Matrix jacobian(const Link* l,const Row& a,const Row& b) {
    if (!(a.du*l[0].ry < -1.e-7 && b.du*l[1].ry < -1.e-7))
        throw std::runtime_error("Singular or opposite ankle assembly");
    const Matrix g{a.dp/a.du,a.dr/a.du,b.dp/b.du,b.dr/b.du};
    const double norm2=g.a*g.a+g.b*g.b+g.c*g.c+g.d*g.d;
    if (!(std::abs(g.a*g.d-g.b*g.c)>1e-8*norm2))
        throw std::runtime_error("Singular ankle transmission");
    return g;
}
inline const Link* pair(int side,Vec x) {
    if ((side!=0 && side!=1) || !std::isfinite(x.x) || !std::isfinite(x.y))
        throw std::runtime_error("Invalid ankle input");
    return links+2*side;
}

// Solve A cos(u) + B sin(u) = C analytically. Select the solution
// continuously connected to zero, including the measured crank offset.
inline double angle(const Link& l,const Anchor& foot) {
    const Point v=foot.a-Point{l.cx,l.cy,l.cz};
    const double a=v.y*l.ry+v.z*l.rz, b=v.y*l.rz-v.z*l.ry;
    const double c=(v.dot(v)+l.ry*l.ry+l.rz*l.rz-l.length*l.length)*.5;
    const double disc=a*a+b*b-c*c;
    if (!(disc>0.)) throw std::runtime_error("Ankle pose outside rod reach");
    const double d=std::copysign(std::sqrt(disc),l.ry);
    return std::atan2(b*c-a*d,a*c+b*d);
}
inline State forward(int side,Vec q) {
    const Link* l=pair(side,q);
    const Foot foot(q);
    const auto a=foot(l[0]),b=foot(l[1]);
    const Vec u{angle(l[0],a),angle(l[1],b)};
    const auto ra=closure(l[0],a,crank(l[0],u.x));
    const auto rb=closure(l[1],b,crank(l[1],u.y));
    return {u,jacobian(l,ra,rb)};
}

// Solve both length constraints directly for measured A/B angles. No
// polynomial or affine fallback. The neutral tangent only initializes Newton.
inline State inverse(int side,Vec u) {
    const Link* l=pair(side,u);
    if (std::abs(u.x)>=3.141592653589793 || std::abs(u.y)>=3.141592653589793)
        throw std::runtime_error("Ankle angle outside encoder branch");
    const auto ca=crank(l[0],u.x),cb=crank(l[1],u.y);
    static const Matrix initial[2]={forward(0,{0.,0.}).derivative.inverse(),
                                    forward(1,{0.,0.}).derivative.inverse()};
    Vec q=initial[side].apply(u);
    for (int k=0;k<12;++k) {
        const Foot foot(q);
        const auto a=closure(l[0],foot(l[0]),ca),b=closure(l[1],foot(l[1]),cb);
        if (std::abs(a.residual)<1.e-11 && std::abs(b.residual)<1.e-11) {
            const auto g=jacobian(l,a,b);
            const double det=g.a*g.d-g.b*g.c;
            const double ref=initial[side].a*initial[side].d-initial[side].b*initial[side].c;
            if (!(det*ref>0.) || std::abs(q.x)>=1.5707963267948966 ||
                std::abs(q.y)>=1.5707963267948966)
                throw std::runtime_error("Ankle pose outside neutral branch");
            return {q,g.inverse()};
        }
        const auto step=Matrix{a.dp,a.dr,b.dp,b.dr}.inverse().apply({a.residual,b.residual});
        q.x+=step.x; q.y+=step.y;
    }
    throw std::runtime_error("Ankle rod closure did not converge");
}

