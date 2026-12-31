// Replay the upstream joint-space fixture through the integrated walking actor.
#include "../native/actors.hpp"
#include <iostream>

int main(int argc, char** argv) {
    using namespace motion;
    if (argc != 2) return 2;
    Joints q0{};
    if (!std::cin.read(reinterpret_cast<char*>(q0.data()), sizeof(q0))) return 3;
    Actors actors(argv[1], q0);
    Body body{};
    Joints previous{};
    for (int i=0; i<1700; ++i) {
        if (!std::cin.read(reinterpret_cast<char*>(body.data()), sizeof(body))) return 4;
        Preview preview{};
        actors.infer(VELOCITY, body, Motors{}, Matrix{}, i, -1, preview);
        for (int j=0; j<31; ++j) {
            check(preview.observation[620+9*31+j]==previous[j], "Previous raw action mismatch");
        }
        previous=preview.raw;
        if (!std::cout.write(reinterpret_cast<const char*>(previous.data()), sizeof(previous))) return 5;
    }
    return std::cin.peek()==EOF ? 0 : 6;
}
