// XSoma 82aa769, AGPL-3.0. Shared by the native transport and the numerical model.
std::array<std::uint8_t, 8> protected_policy_payload(Motor& motor, bool bounded = false,
                                                      bool pd_position_saturation = false) {
  constexpr double tolerance = 1.0e-9;
  const double position = motor.preview_position;
  const double velocity = motor.preview_velocity;
  const double kp = motor.preview_kp;
  const double kd = motor.preview_kd;
  const double feedforward = motor.preview_feedforward_torque;
  if (motor.name.find("_ankle_motor_") != std::string::npos &&
      (kp != 0.0 || kd != 0.0 || velocity != 0.0))
    throw std::runtime_error("Unexpected embedded ankle control for " + motor.name);
  if (!motor.preview_initialized || !std::isfinite(position) ||
      !std::isfinite(velocity) || !std::isfinite(kp) || !std::isfinite(kd) ||
      !std::isfinite(feedforward) ||
      position < motor.soft_position_min - tolerance ||
      position > motor.soft_position_max + tolerance ||
      position < motor.hard_position_min - tolerance ||
      position > motor.hard_position_max + tolerance ||
      position < motor.position_min - tolerance ||
      position > motor.position_max + tolerance ||
      std::abs(velocity) > motor.deployment_velocity_max + tolerance ||
      kp < 0.0 || kp > 500.0 || kd < 0.0 || kd > 5.0) {
    throw std::runtime_error("protected policy command envelope failed for " + motor.name);
  }
  auto p = encode_uint(position, motor.position_min, motor.position_max, 16);
  const auto v = encode_uint(velocity, motor.velocity_min, motor.velocity_max, 12);
  auto kp_raw = encode_uint(kp, 0.0, 500.0, 12);
  auto kd_raw = encode_uint(kd, 0.0, 5.0, 12);
  auto torque = encode_uint(feedforward, motor.torque_min, motor.torque_max, 12);
  const double encoded_velocity = decode_uint(v, motor.velocity_min, motor.velocity_max, 12);
  const auto estimate = [&]() {
    return decode_uint(kp_raw, 0.0, 500.0, 12) *
        (decode_uint(p, motor.position_min, motor.position_max, 16) - motor.last_position) +
        decode_uint(kd_raw, 0.0, 5.0, 12) * (encoded_velocity - motor.last_velocity) +
        decode_uint(torque, motor.torque_min, motor.torque_max, 12);
  };
  double estimated = estimate();
  if (!std::isfinite(estimated)) throw std::runtime_error("Invalid PD estimate for " + motor.name);
  if (pd_position_saturation) {
    double lower = std::max({motor.soft_position_min, motor.hard_position_min, motor.position_min});
    double upper = std::min({motor.soft_position_max, motor.hard_position_max, motor.position_max});
    const double encoded_kp = decode_uint(kp_raw, 0.0, 500.0, 12);
    const double position_low = lower, position_high = upper;
    if (encoded_kp > 0.0) {
      const double offset_torque =
          decode_uint(kd_raw, 0.0, 5.0, 12) * (encoded_velocity - motor.last_velocity) +
          decode_uint(torque, motor.torque_min, motor.torque_max, 12);
      const double cap = motor.commissioning_torque_cap;
      lower = std::max(lower, motor.last_position + (-cap - offset_torque) / encoded_kp);
      upper = std::min(upper, motor.last_position + (cap - offset_torque) / encoded_kp);
    }
    const double codes_per_rad = 65535.0 / (motor.position_max - motor.position_min);
    const double first = std::ceil((lower - motor.position_min) * codes_per_rad);
    const double last = std::floor((upper - motor.position_min) * codes_per_rad);
    if (!(0.0 <= first && first <= last && last <= 65535.0)) {
      const double low_code = std::ceil((position_low - motor.position_min) * codes_per_rad);
      const double high_code = std::floor((position_high - motor.position_min) * codes_per_rad);
      if (!(0.0 <= low_code && low_code <= high_code && high_code <= 65535.0))
        throw std::runtime_error("Empty motor position envelope for " + motor.name);
      p = std::clamp(p, static_cast<std::uint32_t>(low_code), static_cast<std::uint32_t>(high_code));
      if (!motor.faults.resolve(motor, kp_raw, kd_raw, estimate)) {
        motor.faults.stop("pd_infeasible");
        throw std::runtime_error("no safe quantized PD position for " + motor.name +
            " q=" + std::to_string(motor.last_position) + " dq=" + std::to_string(motor.last_velocity));
      }
      ++motor.policy_torque_saturation_count;
    } else {
      motor.faults.normal_command();
      if (std::abs(estimated) > motor.commissioning_torque_cap) ++motor.policy_torque_saturation_count;
      p = std::clamp(p, static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(last));
    }
    estimated = estimate();
  }
  // Re-evaluate the actual wire values against the latest feedback. Reducing
  // impedance and feedforward together preserves cancellation; never shift the
  // target out of its validated envelope or relax the final torque guard.
  if (!pd_position_saturation && bounded && std::isfinite(estimated) &&
      std::abs(estimated) > motor.commissioning_torque_cap + tolerance) {
    double scale = 1.0;
    for (int attempt = 0; attempt < 32 &&
         std::abs(estimated) > motor.commissioning_torque_cap + tolerance; ++attempt) {
      scale *= std::min(0.9, 0.95 * motor.commissioning_torque_cap / std::abs(estimated));
      kp_raw = encode_uint(kp * scale, 0.0, 500.0, 12);
      kd_raw = encode_uint(kd * scale, 0.0, 5.0, 12);
      torque = encode_uint(feedforward * scale, motor.torque_min, motor.torque_max, 12);
      estimated = estimate();
    }
    ++motor.policy_torque_saturation_count;
  }
  // The commissioning cap applies to total motor torque, not each impedance
  // component. The preview invariant already bounds feedforward by protocol
  // TMAX; coupled feedforward may be partially cancelled by the PD terms.
  if (!std::isfinite(estimated) ||
      std::abs(estimated) > motor.commissioning_torque_cap + tolerance) {
    motor.faults.stop("pd_cap");
    throw std::runtime_error("protected policy torque cap failed for " + motor.name +
        " encoded_nm=" + std::to_string(estimated) +
        " cap_nm=" + std::to_string(motor.commissioning_torque_cap) +
        " q=" + std::to_string(motor.last_position) +
        " qd=" + std::to_string(motor.last_velocity));
  }
  motor.maximum_abs_commanded_torque =
      std::max(motor.maximum_abs_commanded_torque, std::abs(estimated));
  return {
      static_cast<std::uint8_t>(p >> 8), static_cast<std::uint8_t>(p),
      static_cast<std::uint8_t>(v >> 4),
      static_cast<std::uint8_t>((v & 0xF) << 4 | kp_raw >> 8),
      static_cast<std::uint8_t>(kp_raw), static_cast<std::uint8_t>(kd_raw >> 4),
      static_cast<std::uint8_t>((kd_raw & 0xF) << 4 | torque >> 8),
      static_cast<std::uint8_t>(torque)};
}
