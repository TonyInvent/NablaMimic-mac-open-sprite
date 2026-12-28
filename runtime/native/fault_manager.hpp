// Motor decisions shared by the native rise loop and the numerical rehearsal.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ostream>
#include <string>

namespace sprite_faults {
// Match only the qualified drive profile. Axis identity and torque limits
// are checked independently before local wrist recovery can be selected.
inline constexpr double wrist_kp = 8., wrist_kd = .35;
inline bool wrist_gains(double kp, double kd) {
  return kp == wrist_kp && kd == wrist_kd;
}
inline bool wrist(const std::string& n) {
  return n == "left_wrist_pitch_motor" || n == "left_wrist_roll_motor" ||
         n == "right_wrist_pitch_motor" || n == "right_wrist_roll_motor";
}

// The release limits all six wrist axes. Only pitch and roll use local recovery.
// Preserve any stricter drive limit and the measured-load thresholds.
template<class Motors>
void apply_wrist_effort_ceiling(Motors& motors) {
  for (auto& m : motors) {
    if (wrist(m.name) || m.name == "left_wrist_yaw_motor" || m.name == "right_wrist_yaw_motor")
      m.commissioning_torque_cap = std::min(m.commissioning_torque_cap, 3.);
  }
}

// One independent state per motor. A critical fault ends the trial. Its
// first cause survives subsequent shutdown polls. Warning and command
// recovery use separate channels because they run at different cadences.
struct Axis {
  bool hip_status_only = false;
  bool local = false, warning = false, limited = false;
  std::uint64_t warnings = 0, recoveries = 0, interventions = 0, episodes = 0;
  const char* first_stop = nullptr;
  double first_q = 0., first_dq = 0., first_request = 0., first_result = 0.;

  const char* stop(const char* reason) {
    if (!first_stop) first_stop = reason;
    return reason;
  }

  // During the enable transition and final verification both 0 and 1 can
  // occur. Only verified replies are passed to the estimator.
  static bool valid_reply(int expected_id, int id, int expected_status, int status) {
    return id==expected_id && (expected_status>=0 ? status==expected_status :
                                                    (status==0 || status==1));
  }

  template<class M>
  const char* motion(const M& m) {
    if (!std::isfinite(m.last_position) || m.last_position < m.hard_position_min ||
        m.last_position > m.hard_position_max) return stop("position");
    if (!std::isfinite(m.last_velocity) || std::abs(m.last_velocity) > m.deployment_velocity_max)
      return stop("velocity");
    return nullptr;
  }

  template<class M>
  const char* feedback(const M& m, double tau, unsigned code) {
    if (const auto* reason = motion(m)) return reason;
    if (!std::isfinite(tau)) return stop("invalid_feedback_torque");
    if (hip_status_only) {
      // A full-scale 12-bit reading cannot resolve the load beyond TMAX.
      // The CAN reader has already validated drive status and identity.
      if (code>4095 || std::abs(tau-(code*56./4095.-28.))>1e-9)
        return stop("invalid_feedback_torque");
      const bool clipped = code==0 || code==4095;
      if (clipped && !warning) ++warnings;
      warning = clipped;
      return nullptr;
    }
    if (!local && std::abs(tau)>m.feedback_torque_cap) return stop("feedback_torque");
    const bool next = local && (std::abs(tau)>m.rated_torque ||
        m.last_position<m.soft_position_min || m.last_position>m.soft_position_max);
    if (next && !warning) ++warnings;
    warning = next;
    return nullptr;
  }

  template<class M>
  const char* temperature(const M& m, int mos, int coil, bool dynamic) {
    if (mos >= m.mos_temperature_limit || coil >= m.rotor_temperature_limit)
      return stop("temperature");
    if (dynamic && (m.filtered_mos_temperature >= m.filtered_mos_temperature_limit ||
                    m.filtered_rotor_temperature >= m.filtered_rotor_temperature_limit))
      return stop("filtered_temperature");
    return nullptr;
  }

  void normal_command() {
    if (limited) ++recoveries;
    limited = false;
  }

  // Only an empty position/effort intersection with valid V2 wrist feedback
  // is recoverable. Keep the requested position inside the wire envelope.
  // Scale both *encoded* gains together, then check actual decoded effort.
  // No partial result may be emitted. The next command starts at full gains.
  template<class M, class Estimate>
  bool resolve(const M& m, std::uint32_t& kp, std::uint32_t& kd, Estimate estimate) {
    if (!local || first_stop || motion(m) || !wrist_gains(m.preview_kp, m.preview_kd) ||
        m.preview_velocity!=0. || m.preview_feedforward_torque!=0. ||
        !kp || !kd || !(m.commissioning_torque_cap>0.) ||
        m.commissioning_torque_cap>m.mechanical_peak_torque) return false;
    const auto k = kp, d = kd;
    const double requested = estimate();
    if (!std::isfinite(requested) || std::abs(requested)<=m.commissioning_torque_cap) return false;
    double scale = 1.;
    for (int i=0; i<8; ++i) {
      const double value = estimate();
      if (!std::isfinite(value)) return false;
      scale *= std::min(.99, .99*m.commissioning_torque_cap/std::abs(value));
      kp = static_cast<std::uint32_t>(k*scale);
      kd = static_cast<std::uint32_t>(d*scale);
      if (!kp || !kd) return false;
      const double actual = estimate();
      if (std::isfinite(actual) && std::abs(actual)<=m.commissioning_torque_cap &&
          actual*requested>0.) {
        if (!interventions++) {
          first_q=m.last_position;
          first_dq=m.last_velocity;
          first_request=requested;
          first_result=actual;
        }
        if (!limited) ++episodes;
        limited=true;
        return true;
      }
    }
    return false;
  }

  void report(std::ostream& out) const {
    out << R"({"local_wrist":)" << (local?"true":"false")
        << R"(,"hip_status_only":)" << (hip_status_only?"true":"false")
        << R"(,"level":")" << (first_stop?"critical":limited?"limited":warning?"warning":"normal")
        << R"(","warning_episodes":)" << warnings
        << R"(,"limited_commands":)" << interventions << R"(,"limited_episodes":)" << episodes
        << R"(,"command_recoveries":)" << recoveries
        << R"(,"first_q":)" << first_q << R"(,"first_dq":)" << first_dq
        << R"(,"first_requested_nm":)" << first_request << R"(,"first_encoded_nm":)" << first_result
        << R"(,"first_stop":)";
    if (first_stop) out << '"' << first_stop << '"';
    else out << "null";
    out << '}';
  }
};
}
