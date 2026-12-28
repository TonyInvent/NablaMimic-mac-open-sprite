// Measurement-only process. Input is a pipe and the sole output is scalar diagnostics.
#include "actors.hpp"
#include <iostream>
#include <thread>

using namespace motion;

template<class T> void read_exact(T& value) {
    std::cin.read(reinterpret_cast<char*>(&value),sizeof(value));
    check(bool(std::cin),"Incomplete actor input");
}

int main(int argc,char** argv) {
    try {
        check(argc==2,"Expected bundle directory");
        Profile p{};
        read_exact(p);
        Actors actors(argv[1],p.q0);
        std::cout << "READY" << std::endl;
        int next=0, dance_frame=0;
        Mode previous=TRANSFER;
        while(std::cin.peek()!=std::char_traits<char>::eof()) {
            std::array<double,75> input{};
            read_exact(input);
            check(input[0]==next++, "Input sequence mismatch");
            check(input[1]==VELOCITY || input[1]==DANCE,"Unexpected diagnostic actor");
            const auto mode=static_cast<Mode>(int(input[1]));
            const auto start=std::chrono::steady_clock::now();
            if(input[2]==1) {
                std::cout<<"DELAY "<<next-1<<std::endl;
                std::this_thread::sleep_for(std::chrono::milliseconds(60));
            }
            Motors sensor{};
            std::copy_n(input.begin()+3,69,sensor.begin());
            const auto feedback=p.map.convert(sensor);
            Body body{};
            std::copy(feedback.begin(),feedback.end(),body.begin());
            std::copy_n(input.begin()+72,3,body.begin()+68);
            check(orientation(sensor)[8]>.9,"Suspended body not upright");
            if(mode!=previous) {
                if(mode==VELOCITY) actors.reset_walk();
                else { actors.reset_dance(); dance_frame=0; }
            }
            Preview result{};
            const int frame=mode==DANCE?dance_frame++:-1;
            actors.infer(mode,body,sensor,Matrix{},next-1,frame,result);
            require_finite(result.target);
            double peak=0;
            for(double v:result.raw) peak=std::max(peak,std::abs(v));
            const double ms=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-start).count();
            std::cout<<"OK "<<next-1<<" "<<frame<<" "<<ms<<" "<<peak<<std::endl;
            previous=mode;
        }
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<std::endl;
        return 1;
    }
}
