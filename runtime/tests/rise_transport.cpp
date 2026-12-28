// Device-free tests for the parser, numerical guards, packets and tracing.
#define main xsoma_device_entry_not_called
#include "sprite_can_shadow.cpp"
#undef main
#include <cassert>

static void torque_ipc(std::vector<Motor> motors) {
    int pair[2];
    assert(socketpair(AF_UNIX,SOCK_SEQPACKET|SOCK_NONBLOCK,0,pair)==0);
    std::vector<Socket> sockets(1);
    sockets[0].fd=pair[0];
    IpcSocket ipc;
    ipc.client_fd=pair[0];
    unsigned checked=0;
    for (std::size_t i=0; i<motors.size(); ++i) {
        auto& m=motors[i];
        if (!rise_wrist_axis(m.name)) continue;
        ++checked;
        assert(m.rated_torque==.8 && m.mechanical_peak_torque==3.);
        const bool rise_profile=m.feedback_torque_cap==3.;
        assert(rise_profile || m.feedback_torque_cap==2.7);
        sockets[0].interface=m.interface;
        m.rise_wrist=true;
        m.monitor_wrist_load=true;
        // 870 is the E2SgxHTw trip. Codes 819 and 3276 are the two 3 Nm edges.
        unsigned first_rejected=0, rejected=0, excursions=0;
        for (unsigned raw : {2498u,1597u,3225u,870u,3276u,819u,3277u,818u,808u,803u}) {
            const auto torque=decode_uint(raw,m.torque_min,m.torque_max,12);
            const bool outside=rise_profile ? (raw<819 || raw>3276) : (raw<942 || raw>3153);
            if (outside) ++excursions;
            canfd_frame f{};
            f.can_id=m.master_id;
            f.len=8;
            f.flags=CANFD_BRS;
            f.data[0]=m.can_id;
            f.data[1]=f.data[3]=128;
            f.data[4]=raw>>8;
            f.data[5]=raw&255;
            f.data[6]=f.data[7]=25;
            m.feedback_ns=torque>0 ? 123456 : 234567;
            assert(write(pair[1],&f,sizeof(f))==sizeof(f));
            try {
                drain_policy_feedback(sockets,motors,{{{m.interface,m.master_id},i}},0,true);
                assert(!outside || m.feedback_torque_observe_only);
            } catch (const std::exception& e) {
                assert(outside && std::string(e.what()).find("reason=feedback_torque")!=std::string::npos);
                if (rejected==0) first_rejected=raw;
                ++rejected;
                assert(m.first_torque_rx_ns==123456 && m.first_torque_observed_ns>0);
                assert(m.first_torque_raw==first_rejected);
                continue;
            }
            ipc.rise_feedback=true;
            send_state_packet(ipc,motors,123,100);
            RiseStatePacket record{};
            assert(read(pair[1],&record,sizeof(record))==sizeof(record));
            assert(record.state.version==2 && record.state.motor_order_hash==123);
            assert(std::abs(record.feedback_nm[i]-torque)<.003);
        }
        assert(m.wrist_warning_samples==10 && m.wrist_warning_episodes==1);
        assert(excursions==(rise_profile ? 4u : 8u));
        assert(rejected==(rise_profile ? 0u : excursions));
        assert(m.feedback_torque_excursions==excursions && m.short_torque_squared_samples.empty());
        assert(std::abs(m.wrist_peak_signed_nm+3.039072)<.000001);
    }
    assert(checked==4);
    ipc.rise_feedback=false;
    send_state_packet(ipc,motors,123,100);
    RiseStatePacket legacy{};
    assert(read(pair[1],&legacy,sizeof(legacy))==sizeof(StatePacket));
    assert(legacy.state.version==1);
    close(pair[0]);
    close(pair[1]);
    std::cout<<"CAN feedback decoding, signed wrist torque, native torque faults and both IPC versions passed\n";
}

static void wrist_status_profile(std::vector<Motor>& motors, const std::string& path) {
    const auto joints=load_joint_safety(path.substr(0,path.find_last_of('/')+1)+"joints.tsv");
    unsigned axes=0;
    for(auto& m: motors) {
        configure_rise_feedback(m,joints);
        const bool status_only=rise_wrist_axis(m.name) && m.feedback_torque_cap==3.;
        assert(m.feedback_torque_observe_only==status_only);
        auto test=m;
        test.last_position=(m.hard_position_min+m.hard_position_max)/2;
        if(!status_only) {
            try { check_dynamic_feedback(test,m.feedback_torque_cap+.01,3300); assert(false); }
            catch(const std::runtime_error& e) {
                assert(std::string(e.what()).find("reason=feedback_torque")!=std::string::npos);
            }
            continue;
        }
        ++axes;
        // The recorded trip code was 808. Exercise every representable reading.
        for(unsigned code=0;code<=4095;++code)
            check_dynamic_feedback(test,decode_uint(code,m.torque_min,m.torque_max,12),code);
        assert(test.feedback_torque_excursions==1638 && test.feedback_torque_full_scale_samples==2);
        test.last_velocity=m.deployment_velocity_max+.01;
        try { check_dynamic_feedback(test,5.,4095); assert(false); }
        catch(const std::runtime_error& e) {
            assert(std::string(e.what()).find("reason=velocity")!=std::string::npos);
        }
        test.last_position=m.hard_position_max+.01;
        try { check_dynamic_feedback(test,5.,4095); assert(false); }
        catch(const std::runtime_error& e) {
            assert(std::string(e.what()).find("reason=position")!=std::string::npos);
        }
        test.rated_torque=1.2;
        try { configure_rise_feedback(test,joints); assert(false); }
        catch(const std::runtime_error& e) {
            assert(std::string(e.what()).find("Unexpected V2 wrist profile")!=std::string::npos);
        }
    }
    assert(axes==0 || axes==4);
    std::cout<<"Drive status and torque telemetry tests passed, status-only axes="<<axes<<"\n";
}

// Reconstruct Dqz9xLf9 and vMAZORxi trip samples on a socket pair.
static void wrist_axis_feedback(std::vector<Motor> motors) {
    int pair[2];
    assert(socketpair(AF_UNIX,SOCK_SEQPACKET|SOCK_NONBLOCK,0,pair)==0);
    std::vector<Socket> sockets(1);
    sockets[0].fd=pair[0];
    unsigned checked=0;
    for (std::size_t i=0;i<motors.size();++i) {
        auto& m=motors[i];
        if (!rise_wrist_axis(m.name)) continue;
        ++checked;
        sockets[0].interface=m.interface;
        m.rise_wrist=m.monitor_wrist_load=true;
        const double command=m.name.find("_pitch_")!=std::string::npos ? .735 : .7;
        assert(m.soft_position_min==-command && m.soft_position_max==command);
        const unsigned edge=35043u;
        assert(std::abs(m.hard_position_max-50.*std::acos(-1.)/180.)<1e-12);
        assert(m.hard_position_min==-m.hard_position_max);
        for (bool positive : {true,false}) {
            // Check the same trip samples on both sides, then mirror both limits.
            for (unsigned code : {34815u,34920u,edge,edge+1u}) {
                const auto pos=positive ? code : 65535u-code;
                const unsigned v=code==34920u ? 2095u : 2062u;
                const unsigned t=code==34920u ? 1565u : 1447u;
                const unsigned vel=positive ? v : 4095u-v;
                const unsigned tau=positive ? t : 4095u-t;
                canfd_frame f{};
                f.can_id=m.master_id;
                f.len=8;
                f.flags=CANFD_BRS;
                f.data[0]=0x10|m.can_id;
                f.data[1]=pos>>8;
                f.data[2]=pos&255;
                f.data[3]=vel>>4;
                f.data[4]=((vel&15)<<4)|(tau>>8);
                f.data[5]=tau&255;
                f.data[6]=36;
                f.data[7]=30;
                assert(write(pair[1],&f,sizeof(f))==sizeof(f));
                bool rejected=false;
                try { drain_policy_feedback(sockets,motors,{{{m.interface,m.master_id},i}},1,true); }
                catch (const std::runtime_error& e) {
                    assert(std::string(e.what()).find("reason=position")!=std::string::npos);
                    rejected=true;
                }
                assert(rejected==(code>edge));
                assert(m.last_position==decode_uint(pos,m.position_min,m.position_max,16));
                assert(m.wrist_warning);
            }
        }
    }
    assert(checked==4);
    close(pair[0]);
    close(pair[1]);
    std::cout<<"Both wrist pitch and roll axes passed recorded and boundary CAN feedback tests\n";
}

static void drive_status(const std::vector<Motor>& profile) {
    int pair[2];
    assert(socketpair(AF_UNIX,SOCK_SEQPACKET|SOCK_NONBLOCK,0,pair)==0);
    std::vector<Socket> sockets(1);
    sockets[0].fd=pair[0];
    const char* names[]={"unexpected_disabled","unexpected_enabled","unknown_status",
        "output_shaft_calibration","sensor_output","motor_encoder_calibration",
        "unknown_status","unknown_status","over_voltage","under_voltage","over_current",
        "mos_over_temperature","motor_coil_over_temperature","communication_lost",
        "overload","unknown_status","identity_mismatch"};
    unsigned checks=0;
    for (auto& original : profile) {
        if (!rise_wrist_axis(original.name) && original.name!="left_hip_pitch_motor") continue;
        for (int code=0; code<=16; ++code) {
            std::vector<Motor> motors{original};
            auto& m=motors[0];
            sockets[0].interface=m.interface;
            auto inject=[&](int status,int expected,bool active) {
                canfd_frame f{};
                f.can_id=m.master_id;
                f.len=8;
                f.flags=CANFD_BRS;
                f.data[0]=status==16 ? (0xa0|(m.can_id^1)) : ((status<<4)|m.can_id);
                f.data[1]=f.data[3]=128;
                f.data[4]=8;
                f.data[6]=31;
                f.data[7]=29;
                assert(write(pair[1],&f,sizeof(f))==sizeof(f));
                drain_policy_feedback(sockets,motors,{{{m.interface,m.master_id},0}},expected,active);
            };
            inject(0,-1,true);
            inject(1,-1,true);
            assert(drive_fault_json(m)=="null");
            const auto rx=m.rx_count;
            try {
                inject(code,code<2 ? 1-code : -1,true);
                assert(false);
            } catch (const std::runtime_error& e) {
                assert(std::string(e.what()).find(names[code])!=std::string::npos);
            }
            assert(!m.final_disabled && m.rx_count==rx && m.drive_fault.count==1);
            assert(m.faults.first_stop && std::string(m.faults.first_stop)==names[code]);
            const auto json=drive_fault_json(m);
            assert((json.find("\"feedback_nm\":")!=std::string::npos)==(code!=16));
            assert((json.find("\"mos_c\":31,\"coil_c\":29")!=std::string::npos)==(code!=16));
            assert(json.find("80008008001f1d\"")!=std::string::npos);
            const auto first=m.drive_fault.data;
            inject(0,-1,false);
            assert(m.final_disabled);
            inject(14,-1,false);
            assert(!m.final_disabled && m.drive_fault.data==first && m.drive_fault.count==2);
            inject(0,-1,false);
            assert(m.final_disabled && std::string(drive_fault_name(m))==names[code]);
            if (code==10) std::cout<<"Injected "<<m.name<<" "<<json<<"\n";
            ++checks;
        }
    }
    close(pair[0]);
    close(pair[1]);
    assert(checks==85);
    std::cout<<checks<<" drive status, identity and shutdown retention cases passed\n";
}

static void fault_manager_checks(std::vector<Motor> motors) {
    use_peak_pd_command_caps(motors);
    const auto before = motors;
    sprite_faults::apply_wrist_effort_ceiling(motors);
    unsigned yaw = 0;
    for (size_t i = 0; i < motors.size(); ++i) {
        const auto& m = motors[i];
        if (m.name == "left_wrist_yaw_motor" || m.name == "right_wrist_yaw_motor") {
            ++yaw;
            assert(m.commissioning_torque_cap == 3. && !m.faults.local);
        } else {
            assert(m.commissioning_torque_cap == before[i].commissioning_torque_cap);
        }
        assert(m.feedback_torque_cap == before[i].feedback_torque_cap);
    }
    assert(yaw == 2);
    unsigned local=0, cases=0;
    for (const auto& original:motors) {
        assert(original.faults.local==original.feedback_torque_observe_only);
        if (!original.faults.local) continue;
        ++local;
        assert(sprite_faults::wrist(original.name));
        for (double sign:{-1.,1.}) {
            Motor m=original;
            m.preview_initialized=true;
            m.preview_kp=8.;
            m.preview_kd=.35;
            m.preview_velocity=m.preview_feedforward_torque=0.;
            m.last_position=m.last_velocity=m.preview_position=0.;
            const auto normal=protected_policy_payload(m,false,true);
            assert(!m.faults.warning && !m.faults.limited);
            m.last_position=sign*.82;
            m.last_velocity=sign*9.;
            check_dynamic_feedback(m,-sign*3.47619,2048);
            assert(m.faults.warning && !m.faults.first_stop);
            for (double pos:{m.soft_position_min,0.,m.soft_position_max}) {
                m.preview_position=pos;
                const auto bytes=protected_policy_payload(m,false,true);
                assert(m.faults.limited && !m.faults.first_stop);
                assert(m.preview_position==pos && m.preview_kp==8. && m.preview_kd==.35);
                const double p=decode_uint(bytes[0]*256+bytes[1],m.position_min,m.position_max,16);
                const double v=decode_uint(bytes[2]*16+(bytes[3]>>4),m.velocity_min,m.velocity_max,12);
                const double k=decode_uint((bytes[3]&15)*256+bytes[4],0.,500.,12);
                const double d=decode_uint(bytes[5]*16+(bytes[6]>>4),0.,5.,12);
                const double ff=decode_uint((bytes[6]&15)*256+bytes[7],m.torque_min,m.torque_max,12);
                const double tau=k*(p-m.last_position)+d*(v-m.last_velocity)+ff;
                assert(p>=m.soft_position_min && p<=m.soft_position_max && std::abs(p-pos)<.0004);
                assert(k>0. && d>0. && k<8. && d<.35 && std::abs(tau)<=2.7 && tau*sign<0.);
                ++cases;
            }
            assert(m.faults.interventions==3 && m.faults.episodes==1 && m.faults.first_dq==sign*9.);
            m.last_position=m.last_velocity=m.preview_position=0.;
            check_dynamic_feedback(m,0.,2048);
            assert(normal==protected_policy_payload(m,false,true));
            assert(!m.faults.limited && !m.faults.warning && m.faults.recoveries==1);
            m.last_position=sign*.82;
            m.last_velocity=sign*9.;
            auto invalid=m;
            invalid.preview_kd=.5;
            try { protected_policy_payload(invalid,false,true); assert(false); }
            catch(const std::runtime_error&) { assert(invalid.faults.first_stop); }
            invalid=m;
            invalid.faults.local=false;
            try { protected_policy_payload(invalid,false,true); assert(false); }
            catch(const std::runtime_error&) { assert(invalid.faults.first_stop); }
            assert(m.faults.temperature(m,120,30,true));
            try { protected_policy_payload(m,false,true); assert(false); }
            catch(const std::runtime_error&) { assert(std::string(m.faults.first_stop)=="temperature"); }
        }
    }
    assert((local==0 || local==4) && cases==6*local);
    std::cout<<"V2 local command cases="<<cases<<", recovery, gain and thermal checks passed\n";
}

static void ankle_position_fields(std::vector<Motor> motors) {
    const auto kin=load_kinematics("hardware/kinematics.tsv",motors);
    use_peak_pd_command_caps(motors);
    IpcSocket ipc{};
    ipc.has_target=true;
    for (std::size_t j=0;j<motors.size();++j) {
        motors[j].last_position=kin.motor_offset[j];
        ipc.latest_target.kp[j]=1.;
    }
    unsigned count=0;
    for (std::size_t i=0;i<motors.size();++i) {
        auto& m=motors[i];
        if (m.name.find("ankle_motor")==std::string::npos) continue;
        ++count;
        const double q0=kin.motor_offset[i];
        for (double q : {m.hard_position_min, m.soft_position_min-.001,
                         m.soft_position_min, q0, m.soft_position_max,
                         m.soft_position_max+.001, m.hard_position_max,
                         m.name=="right_ankle_motor_a" ? -.9393499930149166 : q0}) {
            m.last_position=q;
            preview_final_motor_commands(motors,ipc,kin,true,true,true);
            assert(m.last_position==q && m.preview_kp==0 && m.preview_kd==0);
            assert(m.preview_position==std::clamp(q,m.soft_position_min,m.soft_position_max));
            // Numerical derivative of the unit-gain joint potential.
            const int side=i>=12, first=ankle::motor(side);
            auto energy=[&](double dx) {
                const auto v=ankle::inverse(side,{
                    motors[first].last_position+(int(i)==first ? dx : 0.),
                    motors[first+1].last_position+(int(i)==first+1 ? dx : 0.)}).value;
                return .5*(v.x*v.x+v.y*v.y);
            };
            const double expected=(energy(-1e-6)-energy(1e-6))/2e-6;
            assert(std::abs(m.preview_feedforward_torque-expected)<1e-7);
            const auto bytes=protected_policy_payload(m,true,true);
            const auto p=decode_uint(bytes[0]*256+bytes[1],m.position_min,m.position_max,16);
            assert(p>=m.soft_position_min && p<=m.soft_position_max);
            assert((bytes[3]&15)==0 && bytes[4]==0 && bytes[5]==0 && !(bytes[6]>>4));
            for (auto field : {&Motor::preview_kp, &Motor::preview_kd, &Motor::preview_velocity}) {
                auto invalid=m;
                invalid.*field=0.1;
                bool rejected=false;
                try { protected_policy_payload(invalid,true,true); }
                catch (const std::runtime_error&) { rejected=true; }
                assert(rejected);
            }
            auto reference=m;
            reference.preview_position=q0;
            const auto other=protected_policy_payload(reference,true,true);
            assert(std::equal(bytes.begin()+2,bytes.end(),other.begin()+2));
            if (q==-.9393499930149166)
                std::cout<<"Right ankle A wire position "<<p<<" rad, feedback "<<q<<" rad\n";
        }
        for (double q : {m.hard_position_min-.001,m.hard_position_max+.001,
                         std::numeric_limits<double>::quiet_NaN()}) {
            m.last_position=q;
            bool rejected=false;
            try { preview_final_motor_commands(motors,ipc,kin,true,true,true); }
            catch (const std::runtime_error&) { rejected=true; }
            assert(rejected);
        }
        m.last_position=q0;
    }
    assert(count==4);
    std::cout<<"Four ankle position fields, decoded bounds, torque parity and invalid feedback passed\n";
}

int main(int argc, char** argv) {
    if (argc==2) {
        auto motors=load_motors(argv[1]);
        wrist_status_profile(motors,argv[1]);
        fault_manager_checks(motors);
        torque_ipc(motors);
        drive_status(motors);
    }
    std::vector<std::string> args={"test","--rise-session","--tracked-startup",
        "--direct-policy-start","--coherent-action-send","--supermimic-commissioning",
        "--all-motors-disabled-confirmed","--cpu","2","--realtime-priority","50",
        "--config","test","--output","test","--ipc-socket","test",
        "--joint-safety-config","test","--kinematics-config","test","--policy-joint-hash","1",
        "--acknowledge-hardware-tx","NABLA_RISE_ZERO_GAIN"};
    auto parse=[&] {
        std::vector<char*> argv;
        for (auto& s:args) argv.push_back(s.data());
        return parse_options(static_cast<int>(args.size()),argv.data());
    };
    auto rejected=[&] {
        try { parse(); return false; } catch(const std::exception&) { return true; }
    };
    assert(parse().rise_session && !parse().policy_actuation);
    args.push_back("--policy-actuation");
    assert(rejected());
    args[args.size()-2]="NABLA_RISE_LOCAL_OPERATOR";
    assert(parse().rise_session && parse().policy_actuation);
    args.insert(args.end(),{"--duration","300"});
    assert(rejected());
    sprite_policy::ActionTxTrace trace;
    trace.prepare();
    trace.rolling=true;
    for (unsigned id=0;id<1000000;++id) {
        trace.sent(1,2,3);
        trace.stamp(id,4,5,6);
    }
    assert(trace.events.size()==65536);
    try { trace.stamp(7,4,5,6); return 1; } catch(const std::exception&) {}
    auto motors=load_motors("hardware/motors.tsv");
    unsigned speed_axes=0;
    for (auto m:motors) {
        const bool waist=m.name=="waist_roll_motor";
        if (!waist && m.name!="left_hip_yaw_motor" && m.name!="right_hip_yaw_motor") continue;
        ++speed_axes;
        const double limit=waist ? 70*2*std::acos(-1.)/60 : 9.765;
        assert(std::abs(m.deployment_velocity_max-limit)<1e-12);
        for (double sign : {-1.,1.}) {
            m.last_velocity=sign*(waist ? 6.350427078692101 : 9.342690406713876);
            check_dynamic_feedback(m,0,2048);
            m.last_velocity=sign*m.deployment_velocity_max;
            check_dynamic_feedback(m,0,2048);
            m.last_velocity+=sign*.0001;
            bool rejected=false;
            try { check_dynamic_feedback(m,0,2048); }
            catch(const std::runtime_error& e) {
                rejected=std::string(e.what()).find("reason=velocity")!=std::string::npos;
            }
            assert(rejected);
        }
    }
    assert(speed_axes==3);
    std::cout<<"Waist roll and both hip yaw feedback speed boundaries passed\n";
    if (argc==2) {
        auto session=load_motors(argv[1]);
        assert(session.size()==motors.size());
        for (std::size_t i=0;i<motors.size();++i) {
            assert(session[i].name==motors[i].name);
            session[i].hard_position_min=motors[i].hard_position_min;
            session[i].hard_position_max=motors[i].hard_position_max;
        }
        wrist_axis_feedback(session);
    }
    ankle_position_fields(motors);
    unsigned checked=0, wrists=0, loads=0;
    for (auto& m:motors) {
        m.rise_wrist=rise_wrist_axis(m.name);
        m.last_position=m.soft_position_min;
        check_dynamic_feedback(m,0,2048);
        if (wrist_load_axis(m.name)) {
            ++loads;
            if (m.rise_wrist) ++wrists;
            for (double q : {m.hard_position_min, m.hard_position_max}) {
                m.last_position=q;
                observe_wrist_load(m,0);
                check_dynamic_feedback(m,0,2048);
                assert(!m.wrist_warning && m.last_position==q);
                const double sign=q<0 ? -1. : 1.;
                observe_wrist_load(m,sign*m.rated_torque);
                assert(!m.wrist_warning);
                observe_wrist_load(m,sign*(m.rated_torque+.1));
                observe_wrist_load(m,sign*(m.rated_torque+.2));
                assert(m.wrist_warning);
                m.last_velocity=m.deployment_velocity_max+0.001;
                try { check_dynamic_feedback(m,0,2048); return 1; } catch(const std::exception&) {}
                m.last_velocity=0;
                m.last_position=0;
                observe_wrist_load(m,0);
                check_dynamic_feedback(m,0,2048);
                assert(!m.wrist_warning);
            }
            assert(m.wrist_warning_samples==4 && m.wrist_warning_episodes==2);
            const double excess=m.rise_wrist ? 50.*std::acos(-1.)/180.-m.soft_position_max : .05;
            assert(std::abs(m.wrist_max_excess-excess)<1e-9);
        }
        m.last_position=m.hard_position_max+0.0001;
        try { check_dynamic_feedback(m,0,2048); return 1; } catch(const std::exception&) {}
        m.last_position=m.hard_position_min-0.0001;
        try { check_dynamic_feedback(m,0,2048); return 1; } catch(const std::exception&) { ++checked; }
    }
    assert(checked==31 && wrists==4 && loads==6);
    assert(sprite_policy::is_operator_disable("SPRT\1\0\3\0",8));
    std::cout<<"Session options, 1M TX stamps, 6 wrist load alarms, 31 feedback guards and stop ABI passed\n";
}
