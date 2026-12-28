// Device-free integration fixture. Link with -Wl,--wrap=recvmsg,--wrap=clock_gettime.
#define main unused_transport_entry
#include "sprite_can_shadow.cpp"
#undef main
#include <cassert>

static canfd_frame frame{};
static bool ready = false;
// Deterministic timestamp pairs. Exercise repeated timestamps separately.
static long long tick_ns=10000000000LL;
extern "C" int __wrap_clock_gettime(clockid_t id, timespec* t) {
    const auto value=tick_ns+(id==CLOCK_REALTIME?1000000000000LL:0);
    t->tv_sec=value/1000000000;
    t->tv_nsec=value%1000000000;
    return 0;
}

extern "C" ssize_t __wrap_recvmsg(int fd, msghdr* msg, int flags) {
    assert(fd == -1 && flags == MSG_DONTWAIT);
    if (!ready) { errno = EAGAIN; return -1; }
    ready = false;
    std::array<timespec,3> stamps{};
    assert(clock_gettime(CLOCK_REALTIME,&stamps[0]) == 0);
    stamps[2] = stamps[0];
    auto* hdr = CMSG_FIRSTHDR(msg);
    assert(hdr && msg->msg_iov[0].iov_len == sizeof(frame));
    hdr->cmsg_level = SOL_SOCKET;
    hdr->cmsg_type = SO_TIMESTAMPING;
    hdr->cmsg_len = CMSG_LEN(sizeof(stamps));
    std::memcpy(CMSG_DATA(hdr), stamps.data(), sizeof(stamps));
    std::memcpy(msg->msg_iov[0].iov_base, &frame, sizeof(frame));
    return sizeof(frame);
}

static void hip_feedback(std::vector<Motor> profile, const std::vector<JointSafety>& joints) {
    for (auto& m:profile) configure_rise_feedback(m,joints);
    auto invalid=profile;
    for (auto& m:invalid) if (m.name=="right_hip_yaw_motor") m.torque_max=40.;
    try { configure_hip_feedback(invalid,joints); assert(false); }
    catch(const std::runtime_error&) {}
    for (const auto& m:invalid) assert(!m.faults.hip_status_only);
    configure_hip_feedback(profile,joints);
    use_peak_pd_command_caps(profile);
    int hips=0, cases=0;
    for (const auto& base:profile) {
        const bool hip=base.name.find("_hip_")!=std::string::npos;
        assert(base.faults.hip_status_only==hip);
        assert(base.feedback_torque_observe_only==(hip || base.faults.local));
        if (!hip) continue;
        assert(!base.faults.local && base.commissioning_torque_cap==36.);
        ++hips;
        std::vector<Motor> motors{base};
        auto& m=motors[0];
        std::vector<Socket> sockets(1);
        auto inject=[&](unsigned code,int status=1,int expected=1,int temp=30) {
            sockets[0].interface=m.interface;
            assert(sockets[0].fd==-1);
            frame={};
            frame.can_id=m.master_id;
            frame.len=8;
            frame.flags=CANFD_BRS;
            frame.data[0]=(status<<4)|m.can_id;
            // Reconstructed from GnCPaham q=0.314145, dq=-0.0537241.
            const unsigned q=33591, v=2042;
            frame.data[1]=q>>8;
            frame.data[2]=q&255;
            frame.data[3]=v>>4;
            frame.data[4]=((v&15)<<4)|(code>>8);
            frame.data[5]=code&255;
            frame.data[6]=temp;
            frame.data[7]=30;
            tick_ns+=10000000;
            ready=true;
            drain_policy_feedback(sockets,motors,{{{m.interface,m.master_id},0}},expected,true,true);
        };
        auto reject=[&](auto action,const char* reason) {
            try { action(); assert(false); }
            catch(const std::runtime_error&) {
                assert(m.faults.first_stop && std::string(m.faults.first_stop)==reason);
            }
        };
        auto command=[&](double target) {
            m.preview_initialized=true;
            m.preview_kp=m.can_id==2 ? 150. : 130.;
            m.preview_kd=5.;
            m.preview_position=target;
            m.preview_velocity=m.preview_feedforward_torque=0.;
            const auto bytes=protected_policy_payload(m,false,true);
            assert(m.preview_position==target);
            return bytes;
        };
        auto commands=[&]() {
            // The last recorded target and a synthetic high-demand target.
            return std::array<std::array<uint8_t,8>,2>{command(.12980206961896207),command(.06)};
        };

        for (int expected:{0,1}) for (unsigned end:{0u,4095u}) {
            m=base;
            inject(135,expected,expected);
            const auto before=commands();
            for (unsigned i=0;i<64;++i) {
                inject(end,expected,expected);
                assert(m.faults.warning && !m.faults.first_stop && commands()==before);
            }
            assert(m.faults.warnings==1 && m.feedback_torque_full_scale_samples==64);
            assert(m.first_torque_raw==end && m.feedback_torque_excursions==64);
            inject(end ? 4094 : 1,expected,expected);
            assert(!m.faults.warning && commands()==before);
            inject(4095-end,expected,expected);
            assert(m.faults.warning && m.faults.warnings==2 && commands()==before);
            reject([&]{inject(end,expected,expected,120);},"temperature");
            for (int fault:{3,4,5,8,9,10,11,12,13,14,15}) {
                m=base;
                inject(end,expected,expected);
                assert(m.faults.warning && !m.drive_fault.count);
                try { inject(2048,fault,expected); assert(false); }
                catch (const std::runtime_error&) {
                    assert(m.rx_count==1 && m.drive_fault.count==1 && m.faults.first_stop);
                    assert(std::string(m.faults.first_stop)==drive_fault_name(m));
                    if (fault==10) assert(std::string(m.faults.first_stop)=="over_current");
                    if (fault==14) assert(std::string(m.faults.first_stop)=="overload");
                }
                ++cases;
            }
            m=base;
            inject(end,expected,expected);
            tick_ns-=10000000;
            reject([&]{inject(end,expected,expected);},"timestamp_regression");
        }
        m=base;
        inject(0);
        m.last_velocity=m.deployment_velocity_max+1.;
        reject([&]{check_dynamic_feedback(m,-28.,0);},"velocity");
        m=base;
        inject(4095);
        m.last_position=m.hard_position_max+.01;
        reject([&]{check_dynamic_feedback(m,28.,4095);},"position");
        m=base;
        reject([&]{check_dynamic_feedback(m,-28.,4095);},"invalid_feedback_torque");
        std::cout<<"PASS "<<m.name<<" both signs, repeated saturation, recovery, identical command bytes, "
                   "drive faults, temperature, timestamps, position, speed and invalid torque data\n";
    }
    assert(hips==6 && cases==264);
    std::cout<<"PASS 264 injected hip drive faults on six axes, enabled and disabled feedback\n";
}

int main(int argc, char** argv) {
    assert(argc == 3);
    const auto joints = load_joint_safety(argv[2]);
    hip_feedback(load_motors(argv[1]),joints);
    unsigned cases = 0;
    for (auto base: load_motors(argv[1])) {
        if (!rise_wrist_axis(base.name)) continue;
        assert(base.feedback_torque_cap == 3.);
        configure_rise_feedback(base,joints);
        assert(base.feedback_torque_observe_only);
        base.cadence_monitors = true;
        std::vector<Socket> sockets(1);
        sockets[0].interface = base.interface;
        assert(sockets[0].fd == -1);
        for (int status: {0,1}) for (unsigned initial: {808u,3287u})
        for (unsigned fault: {8u,9u,10u,11u,12u,13u,14u,15u}) {
            std::vector<Motor> motors{base};
            auto& m = motors[0];
            auto inject = [&](unsigned reported, unsigned code) {
                frame.can_id = m.master_id;
                frame.len = 8;
                frame.flags = CANFD_BRS;
                frame.data[0] = (reported << 4) | m.can_id;
                frame.data[1] = frame.data[3] = 128;
                frame.data[4] = code >> 8;
                frame.data[5] = code & 255;
                frame.data[6] = frame.data[7] = 30;
                tick_ns+=2000000;
                ready = true;
                drain_policy_feedback(sockets,motors,{{{m.interface,m.master_id},0}},status,true,true);
            };
            inject(status, initial);
            assert(m.first_torque_raw == initial && m.feedback_torque_excursions == 1);
            assert(std::abs(std::abs(m.last_feedback_nm)-3.026862) < 1.e-6);
            for (unsigned n=0; n<32; ++n) inject(status, n%2 ? 803u : 3292u);
            assert(m.feedback_torque_excursions == 33 && !m.drive_fault.count);
            const unsigned accepted = m.rx_count;
            try {
                inject(fault,2048);
                assert(false);
            } catch (const std::runtime_error&) {
                assert(m.drive_fault.count == 1 && m.rx_count == accepted);
                assert((m.drive_fault.data[0] >> 4) == fault);
                if (fault == 10) assert(std::string(drive_fault_name(m)) == "over_current");
                if (fault == 14) assert(std::string(drive_fault_name(m)) == "overload");
            }
            assert(std::string(m.faults.first_stop)==drive_fault_name(m));
            m=base;
            inject(status,2048);
            tick_ns-=2000000;
            try { inject(status,2048); assert(false); }
            catch (const std::runtime_error&) {
                assert(m.rx_count==1 && m.faults.first_stop &&
                       std::string(m.faults.first_stop)=="timestamp_regression");
            }
            ++cases;
        }
    }
    assert(cases==128);
    std::cout<<"PASS 128 simulated status sequences. Each accepted 33 high torque frames and rejected the next fault frame with near-zero torque. Repeated timestamps rejected. No hardware access.\n";
}
