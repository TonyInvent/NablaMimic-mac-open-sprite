// Device-free conformance check against the original XSoma IPC encoder.
#include "policy_state_ipc.hpp"
#include <iostream>

int main() {
    using namespace sprite_policy;
    std::array<unsigned char,1280> packet{};
    std::size_t count=0;
    while (std::cin.read(reinterpret_cast<char*>(packet.data()),packet.size())) {
        ImpedanceTarget t;
        std::size_t offset=40;
        for (auto field : {&t.position,&t.velocity,&t.kp,&t.kd,&t.feedforward}) {
            std::memcpy(field->data(),packet.data()+offset,31*sizeof(double));
            offset+=31*sizeof(double);
        }
        auto seq=ipc_u64(packet.data()+8);
        if (seq!=++count || ipc_u64(packet.data()+32)!=seq) return 1;
        if (encode_target(t,seq,ipc_u64(packet.data()+16),ipc_u64(packet.data()+24),seq)!=packet)
            return 2;
        for (std::size_t i=0;i<31;++i) {
            if (t.feedforward[i]!=0 || t.velocity[i]!=0) return 3;
            if (seq==1 ? (t.kp[i]!=0 || t.kd[i]!=0) : (t.kp[i]<=0 || t.kd[i]<=0)) return 4;
        }
    }
    if (!std::cin.eof() || std::cin.gcount() || (count!=401 && count!=101)) return 5;
    std::cout << "Matched XSoma encoder for " << count << " packets\n";
}
