// Numerical routines from TonyInvent/xsoma-opensprite 82aa769, AGPL-3.0.
// Source: jetson/runtime/native/src/sprite_can_shadow.cpp. See LICENSE.
// Isolated arithmetic and table parsing only. No CAN, sockets or device access.
#pragma once
#include "../fault_manager.hpp"
#include "../ankle.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace xsoma {
constexpr std::size_t kJointCount = 31;
struct Target {
    double position_rad[31]{}, velocity_rad_s[31]{}, kp[31]{}, kd[31]{}, feedforward_torque_nm[31]{};
};
struct MotorPreview {
    Target latest_target{};
    bool has_target=true;
    std::size_t motor_preview_count=0;
};
struct Motor {
  sprite_faults::Axis faults{};
  std::string name;
  std::string interface;
  int can_id = 0;
  int master_id = 0;
  double position_min = 0.0;
  double position_max = 0.0;
  double velocity_min = 0.0;
  double velocity_max = 0.0;
  double torque_min = 0.0;
  double torque_max = 0.0;
  double soft_position_min = 0.0;
  double soft_position_max = 0.0;
  double hard_position_min = 0.0;
  double hard_position_max = 0.0;
  double deployment_velocity_max = 0.0;
  double rated_torque = 0.0;
  double mechanical_peak_torque = 0.0;
  double commissioning_torque_cap = 0.0;
  double feedback_torque_cap = 0.0;
  bool feedback_torque_observe_only = false;
  std::size_t feedback_torque_excursions = 0, feedback_torque_full_scale_samples = 0;
  double first_torque_excursion_position = 0., first_torque_excursion_velocity = 0.;
  double first_torque_excursion_nm = 0.;
  double mos_temperature_limit = 0.0;
  double rotor_temperature_limit = 0.0;
  double filtered_mos_temperature_limit = 0.0;
  double filtered_rotor_temperature_limit = 0.0;
  double temperature_filter_time_constant_s = 0.0;
  int poll_rate_hz = 0;
  int poll_phase = 0;
  double last_position = 0.0;
  double last_velocity = 0.0;
  std::int64_t feedback_ns = 0;
  std::int64_t cycle_poll_ns = 0;
  // Additional coherent-group replies must not speed up the existing filters.
  bool cadence_monitors = false;
  std::int64_t monitor_poll_ns = 0;
  std::size_t monitor_samples = 0;
  std::size_t nominal_sends = 0;
  int maximum_mos_temperature = 0;
  int maximum_rotor_temperature = 0;
  double filtered_mos_temperature = 0.0;
  double filtered_rotor_temperature = 0.0;
  double maximum_filtered_mos_temperature = 0.0;
  double maximum_filtered_rotor_temperature = 0.0;
  bool temperature_filter_initialized = false;
  std::size_t tx_count = 0;
  std::size_t rx_count = 0;
  bool seen = false;
  double preview_maximum_abs_position = 0.0;
  double preview_maximum_abs_velocity = 0.0;
  double preview_maximum_kp = 0.0;
  double preview_maximum_kd = 0.0;
  double preview_maximum_abs_feedforward_torque = 0.0;
  double preview_maximum_abs_estimated_torque = 0.0;
  double preview_maximum_abs_unsaturated_torque = 0.0;
  std::size_t policy_torque_saturation_count = 0;
  double preview_position = 0.0;
  double preview_velocity = 0.0;
  double preview_kp = 0.0;
  double preview_kd = 0.0;
  double preview_feedforward_torque = 0.0;
  bool preview_initialized = false;
  double captured_position = 0.0;
  double maximum_abs_position_drift = 0.0;
  double maximum_abs_speed = 0.0;
  double maximum_abs_commanded_torque = 0.0;
  double maximum_abs_feedback_torque = 0.0;
  std::deque<double> short_torque_squared_samples;
  std::deque<double> long_torque_squared_samples;
  double short_torque_squared_sum = 0.0;
  double long_torque_squared_sum = 0.0;
  double maximum_short_torque_rms = 0.0;
  double maximum_long_torque_rms = 0.0;
  bool final_disabled = false;
  int last_status_code = -1;
};

struct NativeKinematics {
  std::array<std::string, kJointCount> joint_names{};
  std::array<double, kJointCount> motor_offset{};
  std::array<double, kJointCount> joint_effort_limit{};
  std::array<std::array<double, kJointCount>, kJointCount> joint_to_motor{};
  std::array<std::array<double, kJointCount>, kJointCount> motor_to_joint{};
};
std::vector<std::string> split(const std::string& value, char separator) {
  std::vector<std::string> result;
  std::stringstream stream(value);
  std::string item;
  while (std::getline(stream, item, separator)) {
    result.push_back(item);
  }
  return result;
}

double number(const std::string& value) {
  std::size_t consumed = 0;
  const double result = std::stod(value, &consumed);
  if (consumed != value.size() || !std::isfinite(result)) {
    throw std::runtime_error("invalid numeric TSV field");
  }
  return result;
}
std::vector<Motor> load_motors(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("cannot open native motor config: " + path);
  }
  std::string line;
  if (!std::getline(file, line)) {
    throw std::runtime_error("native motor config is empty");
  }
  if (!line.empty() && line.back() == '\r') line.pop_back();
  const std::vector<std::string> expected_header = {
      "motor_name", "interface", "can_id", "master_id", "position_min_rad",
      "position_max_rad", "velocity_min_rad_s", "velocity_max_rad_s",
      "torque_min_nm", "torque_max_nm", "soft_position_min_rad",
      "soft_position_max_rad", "hard_position_min_rad", "hard_position_max_rad",
      "deployment_velocity_max_rad_s", "rated_torque_nm", "mechanical_peak_torque_nm",
      "commissioning_torque_cap_nm", "feedback_torque_cap_nm",
      "mos_temperature_limit_c", "rotor_temperature_limit_c",
      "filtered_mos_temperature_limit_c", "filtered_rotor_temperature_limit_c",
      "temperature_filter_time_constant_s", "poll_rate_hz"};
  if (split(line, '\t') != expected_header) {
    throw std::runtime_error("native motor config header mismatch");
  }
  std::vector<Motor> motors;
  while (std::getline(file, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) {
      continue;
    }
    const auto fields = split(line, '\t');
    if (fields.size() != expected_header.size()) {
      throw std::runtime_error("native motor config row has wrong field count");
    }
    Motor motor;
    motor.name = fields[0];
    motor.interface = fields[1];
    motor.can_id = static_cast<int>(number(fields[2]));
    motor.master_id = static_cast<int>(number(fields[3]));
    motor.position_min = number(fields[4]);
    motor.position_max = number(fields[5]);
    motor.velocity_min = number(fields[6]);
    motor.velocity_max = number(fields[7]);
    motor.torque_min = number(fields[8]);
    motor.torque_max = number(fields[9]);
    motor.soft_position_min = number(fields[10]);
    motor.soft_position_max = number(fields[11]);
    motor.hard_position_min = number(fields[12]);
    motor.hard_position_max = number(fields[13]);
    motor.deployment_velocity_max = number(fields[14]);
    motor.rated_torque = number(fields[15]);
    motor.mechanical_peak_torque = number(fields[16]);
    motor.commissioning_torque_cap = number(fields[17]);
    motor.feedback_torque_cap = number(fields[18]);
    motor.mos_temperature_limit = number(fields[19]);
    motor.rotor_temperature_limit = number(fields[20]);
    motor.filtered_mos_temperature_limit = number(fields[21]);
    motor.filtered_rotor_temperature_limit = number(fields[22]);
    motor.temperature_filter_time_constant_s = number(fields[23]);
    motor.poll_rate_hz = static_cast<int>(number(fields[24]));
    if (motor.can_id < 1 || motor.can_id > 8 || motor.master_id != motor.can_id + 0x10 ||
        motor.position_min >= motor.soft_position_min ||
        motor.soft_position_min >= motor.soft_position_max ||
        motor.soft_position_max >= motor.position_max ||
        motor.hard_position_min >= motor.soft_position_min ||
        motor.hard_position_max <= motor.soft_position_max ||
        motor.deployment_velocity_max <= 0.0 ||
        motor.deployment_velocity_max > motor.velocity_max ||
        motor.rated_torque <= 0.0 ||
        motor.rated_torque > motor.mechanical_peak_torque ||
        motor.mechanical_peak_torque <= 0.0 ||
        motor.commissioning_torque_cap <= 0.0 ||
        motor.commissioning_torque_cap > motor.mechanical_peak_torque ||
        motor.feedback_torque_cap <= 0.0 ||
        motor.feedback_torque_cap > motor.mechanical_peak_torque ||
        motor.mos_temperature_limit <= 0.0 || motor.rotor_temperature_limit <= 0.0 ||
        motor.filtered_mos_temperature_limit <= 0.0 ||
        motor.filtered_mos_temperature_limit >= motor.mos_temperature_limit ||
        motor.filtered_rotor_temperature_limit <= 0.0 ||
        motor.filtered_rotor_temperature_limit >= motor.rotor_temperature_limit ||
        motor.temperature_filter_time_constant_s <= 0.0 ||
        (motor.poll_rate_hz != 50 && motor.poll_rate_hz != 500)) {
      throw std::runtime_error("native motor config endpoint/rate invariant failed");
    }
    motors.push_back(motor);
  }
  if (motors.size() != 31) {
    throw std::runtime_error("native motor config must contain 31 motors");
  }
  std::map<std::string, int> next_ankle_phase;
  std::map<std::string, int> next_other_phase;
  for (auto& motor : motors) {
    if (motor.poll_rate_hz == 500) {
      motor.poll_phase = 2 * next_ankle_phase[motor.interface]++;
      if (motor.poll_phase >= 4) {
        throw std::runtime_error("more than two 500 Hz motors configured on one CAN bus");
      }
    } else {
      motor.poll_phase = 1 + 2 * next_other_phase[motor.interface]++;
      if (motor.poll_phase >= 40) {
        throw std::runtime_error("too many 50 Hz motors for one 40-slot CAN schedule");
      }
    }
  }
  return motors;
}

NativeKinematics load_kinematics(const std::string& path,
                                 const std::vector<Motor>& motors) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open native kinematics config: " + path);
  std::string line;
  if (!std::getline(file, line)) throw std::runtime_error("native kinematics config is empty");
  if (!line.empty() && line.back() == '\r') line.pop_back();
  std::vector<std::string> expected{"kind", "name", "offset_or_effort"};
  for (std::size_t index = 0; index < kJointCount; ++index) {
    expected.push_back("c" + std::to_string(index));
  }
  if (split(line, '\t') != expected) {
    throw std::runtime_error("native kinematics config header mismatch");
  }
  NativeKinematics result;
  std::size_t row = 0;
  while (std::getline(file, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    const auto fields = split(line, '\t');
    if (fields.size() != expected.size() || row >= 2 * kJointCount) {
      throw std::runtime_error("native kinematics config row mismatch");
    }
    const bool motor_row = row < kJointCount;
    const std::size_t index = motor_row ? row : row - kJointCount;
    if (fields[0] != (motor_row ? "motor" : "joint")) {
      throw std::runtime_error("native kinematics row kind/order mismatch");
    }
    if (motor_row) {
      if (fields[1] != motors[index].name) {
        throw std::runtime_error("native kinematics motor order mismatch");
      }
      result.motor_offset[index] = number(fields[2]);
    } else {
      result.joint_names[index] = fields[1];
      result.joint_effort_limit[index] = number(fields[2]);
      if (result.joint_effort_limit[index] <= 0.0) {
        throw std::runtime_error("native kinematics joint effort must be positive");
      }
    }
    for (std::size_t column = 0; column < kJointCount; ++column) {
      (motor_row ? result.joint_to_motor[index][column]
                 : result.motor_to_joint[index][column]) = number(fields[3 + column]);
    }
    ++row;
  }
  if (row != 2 * kJointCount) {
    throw std::runtime_error("native kinematics config must contain 62 rows");
  }
  for (std::size_t i = 0; i < kJointCount; ++i) {
    for (std::size_t j = 0; j < kJointCount; ++j) {
      double product = 0.0;
      for (std::size_t k = 0; k < kJointCount; ++k) {
        product += result.motor_to_joint[i][k] * result.joint_to_motor[k][j];
      }
      const double expected_value = i == j ? 1.0 : 0.0;
      if (std::abs(product - expected_value) > 1.0e-9) {
        throw std::runtime_error("native kinematics inverse invariant failed");
      }
    }
  }
  return result;
}
std::uint32_t encode_uint(double value, double low, double high, int bits) {
  if (!(low <= value && value <= high)) {
    throw std::runtime_error("MIT value outside configured range");
  }
  return static_cast<std::uint32_t>((value - low) / (high - low) * ((1U << bits) - 1U));
}

double decode_uint(std::uint32_t value, double low, double high, int bits) {
  return static_cast<double>(value) * (high - low) / ((1U << bits) - 1U) + low;
}
void use_peak_pd_command_caps(std::vector<Motor>& motors) {
  for (auto& motor : motors) {
    motor.commissioning_torque_cap = 0.90 * motor.mechanical_peak_torque;
    if (motor.name.find("ankle_motor") != std::string::npos) {
      motor.commissioning_torque_cap = std::min({motor.commissioning_torque_cap,
                                               -motor.torque_min, motor.torque_max});
    }
  }
}

void limit_pd_ankle_pair(Motor& a, Motor& b) {
  double scale = 1.0;
  for (auto* motor : {&a, &b}) {
    const double request = motor->preview_feedforward_torque;
    if (!std::isfinite(request)) throw std::runtime_error("nonfinite ankle PD torque");
    motor->preview_maximum_abs_unsaturated_torque = std::max(
        motor->preview_maximum_abs_unsaturated_torque, std::abs(request));
    const double code_step = (motor->torque_max - motor->torque_min) / 4095.0;
    const double usable = motor->commissioning_torque_cap - code_step;
    if (usable <= 0.) throw std::runtime_error("ankle cap has no quantization margin");
    if (std::abs(request) > usable) scale = std::min(scale, usable / std::abs(request));
  }
  if (scale < 1.) {
    a.preview_feedforward_torque *= scale;
    b.preview_feedforward_torque *= scale;
    ++a.policy_torque_saturation_count;
    ++b.policy_torque_saturation_count;
  }
}

void preview_final_motor_commands(std::vector<Motor>& motors, MotorPreview& ipc,
                                  const NativeKinematics& kinematics,
                                  bool saturate_to_commissioning_cap = false,
                                  bool pd_position_saturation = false, bool refresh_all = false) {
  if (!ipc.has_target) return;
  std::array<double, kJointCount> joint_position{};
  std::array<double, kJointCount> joint_velocity{};
  for (std::size_t joint = 0; joint < kJointCount; ++joint) {
    for (std::size_t motor = 0; motor < kJointCount; ++motor) {
      joint_position[joint] += kinematics.motor_to_joint[joint][motor] *
          (motors[motor].last_position - kinematics.motor_offset[motor]);
      joint_velocity[joint] +=
          kinematics.motor_to_joint[joint][motor] * motors[motor].last_velocity;
    }
  }
  const auto blocks = ankle::feedback(motors, joint_position, joint_velocity);
  std::array<double, kJointCount> desired_motor_position{};
  std::array<double, kJointCount> desired_motor_velocity{};
  std::array<double, kJointCount> joint_torque{};
  for (std::size_t motor = 0; motor < kJointCount; ++motor) {
    desired_motor_position[motor] = kinematics.motor_offset[motor];
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      desired_motor_position[motor] += kinematics.joint_to_motor[motor][joint] *
          ipc.latest_target.position_rad[joint];
      desired_motor_velocity[motor] += kinematics.joint_to_motor[motor][joint] *
          ipc.latest_target.velocity_rad_s[joint];
    }
  }
  for (std::size_t joint = 0; joint < kJointCount; ++joint) {
    const double raw = ipc.latest_target.kp[joint] *
            (ipc.latest_target.position_rad[joint] - joint_position[joint]) +
        ipc.latest_target.kd[joint] *
            (ipc.latest_target.velocity_rad_s[joint] - joint_velocity[joint]) +
        ipc.latest_target.feedforward_torque_nm[joint];
    joint_torque[joint] = std::clamp(
        raw, -kinematics.joint_effort_limit[joint], kinematics.joint_effort_limit[joint]);
  }
  const bool update_other_motors = refresh_all || ipc.motor_preview_count % 10 == 0;
  std::array<Motor*, 4> ankle_motors{};
  for (std::size_t motor_index = 0; motor_index < kJointCount; ++motor_index) {
    auto& motor = motors[motor_index];
    const bool ankle = motor.name.find("ankle_motor") != std::string::npos;
    if (ankle) {
      if (pd_position_saturation) {
        if (motor.name == "left_ankle_motor_a") ankle_motors[0] = &motor;
        if (motor.name == "left_ankle_motor_b") ankle_motors[1] = &motor;
        if (motor.name == "right_ankle_motor_a") ankle_motors[2] = &motor;
        if (motor.name == "right_ankle_motor_b") ankle_motors[3] = &motor;
      }
      // The host computes ankle torque from unmodified feedback. Only bound
      // the zero-gain position field carried by the motor protocol.
      if (!std::isfinite(motor.last_position) || motor.last_position < motor.hard_position_min ||
          motor.last_position > motor.hard_position_max)
        throw std::runtime_error("invalid ankle feedback for " + motor.name);
      motor.preview_position = std::clamp(motor.last_position, motor.soft_position_min,
                                          motor.soft_position_max);
      motor.preview_velocity = 0.0;
      motor.preview_kp = 0.0;
      motor.preview_kd = 0.0;
      motor.preview_feedforward_torque = ankle::effort(blocks, joint_torque, motor_index);
      motor.preview_initialized = true;
    } else if (update_other_motors) {
      motor.preview_position = desired_motor_position[motor_index];
      motor.preview_velocity = desired_motor_velocity[motor_index];
      motor.preview_kp = 0.0;
      motor.preview_kd = 0.0;
      motor.preview_feedforward_torque = 0.0;
      for (std::size_t joint = 0; joint < kJointCount; ++joint) {
        const double coefficient = kinematics.motor_to_joint[joint][motor_index];
        motor.preview_kp += ipc.latest_target.kp[joint] * coefficient * coefficient;
        motor.preview_kd += ipc.latest_target.kd[joint] * coefficient * coefficient;
        motor.preview_feedforward_torque +=
            coefficient * ipc.latest_target.feedforward_torque_nm[joint];
      }
      for (std::size_t other = 0; other < kJointCount; ++other) {
        if (other == motor_index) continue;
        double coupled_kp = 0.0;
        double coupled_kd = 0.0;
        for (std::size_t joint = 0; joint < kJointCount; ++joint) {
          const double left = kinematics.motor_to_joint[joint][motor_index];
          const double right = kinematics.motor_to_joint[joint][other];
          coupled_kp += ipc.latest_target.kp[joint] * left * right;
          coupled_kd += ipc.latest_target.kd[joint] * left * right;
        }
        motor.preview_feedforward_torque +=
            coupled_kp * (desired_motor_position[other] - motors[other].last_position) +
            coupled_kd * (desired_motor_velocity[other] - motors[other].last_velocity);
      }
      motor.preview_initialized = true;
    }
  }
  if (pd_position_saturation) {
    if (std::any_of(ankle_motors.begin(), ankle_motors.end(), [](const Motor* m) { return !m; }))
      throw std::runtime_error("missing parallel ankle motor for PD torque saturation");
    limit_pd_ankle_pair(*ankle_motors[0], *ankle_motors[1]);
    limit_pd_ankle_pair(*ankle_motors[2], *ankle_motors[3]);
  }
  for (auto& motor : motors) {
    if (!motor.preview_initialized) continue;
    const double estimated_torque = motor.preview_kp *
            (motor.preview_position - motor.last_position) +
        motor.preview_kd * (motor.preview_velocity - motor.last_velocity) +
        motor.preview_feedforward_torque;
    motor.preview_maximum_abs_unsaturated_torque = std::max(
        motor.preview_maximum_abs_unsaturated_torque, std::abs(estimated_torque));
    if (!motor.faults.local && saturate_to_commissioning_cap &&
        std::abs(estimated_torque) > 0.98 * motor.commissioning_torque_cap) {
      const double limited_torque =
          std::copysign(0.98 * motor.commissioning_torque_cap, estimated_torque);
      if (motor.preview_kp > 1.0e-9) {
        const double limited_position = motor.preview_position +
            (limited_torque - estimated_torque) / motor.preview_kp;
        const double lower = std::max({motor.soft_position_min, motor.hard_position_min,
                                       motor.position_min});
        const double upper = std::min({motor.soft_position_max, motor.hard_position_max,
                                       motor.position_max});
        if (limited_position >= lower && limited_position <= upper) {
          motor.preview_position = limited_position;
        } else {
          // Damping can make a torque-limiting position shift leave the envelope.
          // Scale the impedance instead; keep the original, validated target.
          const double scale = limited_torque / estimated_torque;
          motor.preview_kp *= scale;
          motor.preview_kd *= scale;
          motor.preview_feedforward_torque *= scale;
        }
      } else {
        motor.preview_feedforward_torque += limited_torque - estimated_torque;
      }
      ++motor.policy_torque_saturation_count;
    }
    const double protected_estimated_torque = motor.preview_kp *
            (motor.preview_position - motor.last_position) +
        motor.preview_kd * (motor.preview_velocity - motor.last_velocity) +
        motor.preview_feedforward_torque;
    constexpr double tolerance = 1.0e-9;
    if (motor.preview_position < motor.soft_position_min - tolerance ||
        motor.preview_position > motor.soft_position_max + tolerance ||
        motor.preview_position < motor.hard_position_min - tolerance ||
        motor.preview_position > motor.hard_position_max + tolerance ||
        motor.preview_position < motor.position_min - tolerance ||
        motor.preview_position > motor.position_max + tolerance ||
        std::abs(motor.preview_velocity) > motor.deployment_velocity_max + tolerance ||
        motor.preview_kp < 0.0 || motor.preview_kp > 500.0 + tolerance ||
        motor.preview_kd < 0.0 || motor.preview_kd > 5.0 + tolerance ||
        std::abs(motor.preview_feedforward_torque) >
            std::min(std::abs(motor.torque_min), motor.torque_max) + tolerance ||
        !std::isfinite(protected_estimated_torque) ||
        (!pd_position_saturation &&
         (std::abs(protected_estimated_torque) >
              std::min(std::abs(motor.torque_min), motor.torque_max) + tolerance ||
          std::abs(protected_estimated_torque) > motor.mechanical_peak_torque + tolerance))) {
      throw std::runtime_error("final motor command preview invariant failed for " + motor.name);
    }
    motor.preview_maximum_abs_position =
        std::max(motor.preview_maximum_abs_position, std::abs(motor.preview_position));
    motor.preview_maximum_abs_velocity =
        std::max(motor.preview_maximum_abs_velocity, std::abs(motor.preview_velocity));
    motor.preview_maximum_kp = std::max(motor.preview_maximum_kp, motor.preview_kp);
    motor.preview_maximum_kd = std::max(motor.preview_maximum_kd, motor.preview_kd);
    motor.preview_maximum_abs_feedforward_torque = std::max(
        motor.preview_maximum_abs_feedforward_torque,
        std::abs(motor.preview_feedforward_torque));
    motor.preview_maximum_abs_estimated_torque = std::max(
        motor.preview_maximum_abs_estimated_torque,
        std::abs(protected_estimated_torque));
  }
  ++ipc.motor_preview_count;
}
#include "../pd_payload.inc"

} // namespace xsoma
