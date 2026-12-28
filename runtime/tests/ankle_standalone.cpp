// Standalone geometry regression. Only the two calibration CSV files are read.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#define NABLA_ANKLE_GEOMETRY 1
#include "../native/ankle.hpp"

namespace {
using ankle::Vec;

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

double error(Vec a, Vec b) {
    return std::max(std::abs(a.x-b.x), std::abs(a.y-b.y));
}

struct Measurement {
    double sum2 = 0., peak = 0.;
    void add(Vec a, Vec b) {
        const double dx = a.x-b.x, dy = a.y-b.y;
        check(std::isfinite(dx) && std::isfinite(dy), "Nonfinite measurement error");
        sum2 += dx*dx + dy*dy;
        peak = std::max(peak, error(a,b));
    }
    void report(const char* label) const {
        const double deg = 180./std::acos(-1.);
        std::cout << ' ' << label << " RMS " << deg*std::sqrt(sum2/50.)
                  << " deg, peak " << deg*peak << " deg\n";
        check(peak < .003, "Calibration residual exceeds 0.003 rad");
    }
};

void run(int side, const std::string& path) {
    std::ifstream csv(path);
    std::string line;
    check(bool(std::getline(csv,line)), "Missing calibration CSV");
    if (!line.empty() && line.back()=='\r') line.pop_back();
    check(line=="pitch_rad,roll_rad,motor_a_rad,motor_b_rad", "Unexpected column order");
    std::set<std::pair<double,double>> missing;
    for (double p : {-.262,-.087,0.,.087,.262})
        for (double r : {-.262,-.087,0.,.087,.262}) missing.emplace(p,r);
    Measurement motor, joint;
    double worst_derivative = 0., worst_power = 0.;
    while (std::getline(csv,line)) {
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);
        Vec q{}, measured{};
        check(bool(row >> q.x >> q.y >> measured.x >> measured.y), "Malformed sweep row");
        row >> std::ws;
        check(row.eof() && missing.erase({q.x,q.y})==1, "Bad or duplicate grid point");
        const auto f = ankle::forward(side,q);
        const auto inv = ankle::inverse(side,f.value);
        motor.add(f.value,measured);
        joint.add(ankle::inverse(side,measured).value,q);
        check(error(inv.value,q)<1e-9,"Newton round trip failed");

        // Compare both Jacobian columns with independent central differences.
        for (Vec v : {Vec{1.,0.},Vec{0.,1.}}) {
            constexpr double h = 1e-6;
            const Vec plus = ankle::forward(side,{q.x+h*v.x,q.y+h*v.y}).value;
            const Vec minus = ankle::forward(side,{q.x-h*v.x,q.y-h*v.y}).value;
            const Vec du{(plus.x-minus.x)/(2*h),(plus.y-minus.y)/(2*h)};
            const auto e = error(f.derivative.apply(v),du);
            check(e<1e-7,"Jacobian mismatch");
            worst_derivative = std::max(worst_derivative,e);
            check(error(inv.derivative.apply(du),v)<1e-7,"Velocity inverse mismatch");

            // Exercise the runtime's actual A/B indexing and torque map.
            ankle::Blocks blocks{};
            blocks[side] = inv.derivative;
            std::array<double,31> tau{};
            const int j = ankle::joint(side), m = ankle::motor(side);
            tau[j] = 2.3;
            tau[j+1] = -1.7;
            const double a = ankle::effort(blocks,tau,m);
            const double b = ankle::effort(blocks,tau,m+1);
            const double residual = std::abs(a*du.x+b*du.y-tau[j]*v.x-tau[j+1]*v.y);
            check(residual<1e-6,"Virtual work mismatch");
            worst_power = std::max(worst_power,residual);
        }
    }
    check(missing.empty(),"Incomplete 5 by 5 sweep");
    std::cout << path << " (25 poses)\n";
    motor.report("motor");
    joint.report("joint");
    std::cout << " peak Jacobian error " << worst_derivative
              << ", peak power residual " << worst_power << " W\n";
}
}  // namespace

int main() {
    try {
        run(0,"calibration/left_ankle.csv");
        run(1,"calibration/right_ankle.csv");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
