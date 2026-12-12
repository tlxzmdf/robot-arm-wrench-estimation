#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace a_l1_real_robot
{

enum class FeedbackType
{
  position,
  velocity,
  torque,
  voltage,
  temperature
};

struct ProtocolFeedback
{
  std::array<double, 7> position{};
  std::array<double, 7> velocity{};
  std::array<double, 7> torque{};
  std::array<double, 7> voltage{};
  std::array<double, 7> temperature{};
};

class ProtocolV1
{
public:
  std::optional<FeedbackType> feed(uint8_t byte);

  std::vector<uint8_t> encode_command(
    const std::array<double, 7> & position,
    const std::array<double, 7> & velocity,
    const std::array<double, 7> & torque,
    const std::array<double, 7> & kp,
    const std::array<double, 7> & kd) const;

  const ProtocolFeedback & feedback() const noexcept;

private:
  enum class ReceiveState
  {
    header,
    address,
    command,
    length,
    payload,
    sum_check,
    add_check
  };

  void reset_receiver();
  bool checksum_is_valid() const;
  std::optional<FeedbackType> decode_frame();
  std::vector<uint8_t> make_float_frame(
    uint8_t command, const std::array<double, 7> & values) const;

  ReceiveState receive_state_{ReceiveState::header};
  uint8_t command_{0};
  uint8_t data_length_{0};
  std::array<uint8_t, 255> payload_{};
  std::size_t payload_index_{0};
  uint8_t received_sum_{0};
  uint8_t received_add_{0};
  ProtocolFeedback feedback_;
};

}  // namespace a_l1_real_robot
