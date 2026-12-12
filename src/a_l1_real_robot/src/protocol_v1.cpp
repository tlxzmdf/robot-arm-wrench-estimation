#include "a_l1_real_robot/protocol_v1.hpp"

#include <cstring>

namespace a_l1_real_robot
{
namespace
{

constexpr uint8_t kFrameHeader = 0xFE;
constexpr uint8_t kFeedbackAddress = 0x55;
constexpr uint8_t kCommandAddress = 0xAA;
constexpr std::size_t kFloatPayloadSize = 7U * sizeof(float);
constexpr std::size_t kTemperaturePayloadSize = 7U * sizeof(uint16_t);

template<typename T>
void decode_array(
  const std::array<uint8_t, 255> & payload,
  std::array<double, 7> & output)
{
  for (std::size_t index = 0; index < output.size(); ++index) {
    T value{};
    std::memcpy(&value, payload.data() + index * sizeof(T), sizeof(T));
    output[index] = static_cast<double>(value);
  }
}

}  // namespace

std::optional<FeedbackType> ProtocolV1::feed(uint8_t byte)
{
  switch (receive_state_) {
    case ReceiveState::header:
      if (byte == kFrameHeader) {
        receive_state_ = ReceiveState::address;
      }
      break;

    case ReceiveState::address:
      if (byte == kFeedbackAddress) {
        receive_state_ = ReceiveState::command;
      } else {
        receive_state_ = byte == kFrameHeader ? ReceiveState::address : ReceiveState::header;
      }
      break;

    case ReceiveState::command:
      command_ = byte;
      receive_state_ = ReceiveState::length;
      break;

    case ReceiveState::length:
      data_length_ = byte;
      payload_index_ = 0;
      receive_state_ = data_length_ == 0 ? ReceiveState::sum_check : ReceiveState::payload;
      break;

    case ReceiveState::payload:
      payload_[payload_index_++] = byte;
      if (payload_index_ >= data_length_) {
        receive_state_ = ReceiveState::sum_check;
      }
      break;

    case ReceiveState::sum_check:
      received_sum_ = byte;
      receive_state_ = ReceiveState::add_check;
      break;

    case ReceiveState::add_check: {
      received_add_ = byte;
      const auto decoded = checksum_is_valid() ? decode_frame() : std::nullopt;
      reset_receiver();
      return decoded;
    }
  }

  return std::nullopt;
}

std::vector<uint8_t> ProtocolV1::encode_command(
  const std::array<double, 7> & position,
  const std::array<double, 7> & velocity,
  const std::array<double, 7> & torque,
  const std::array<double, 7> & kp,
  const std::array<double, 7> & kd) const
{
  std::vector<uint8_t> result;
  result.reserve(5U * (4U + kFloatPayloadSize + 2U));

  for (const auto & frame : {
      make_float_frame(0x10, position),
      make_float_frame(0x11, velocity),
      make_float_frame(0x12, torque),
      make_float_frame(0x13, kp),
      make_float_frame(0x14, kd)})
  {
    result.insert(result.end(), frame.begin(), frame.end());
  }
  return result;
}

const ProtocolFeedback & ProtocolV1::feedback() const noexcept
{
  return feedback_;
}

void ProtocolV1::reset_receiver()
{
  receive_state_ = ReceiveState::header;
  command_ = 0;
  data_length_ = 0;
  payload_index_ = 0;
  received_sum_ = 0;
  received_add_ = 0;
}

bool ProtocolV1::checksum_is_valid() const
{
  uint8_t sum = 0;
  uint8_t add = 0;
  const auto accumulate = [&sum, &add](uint8_t value) {
      sum = static_cast<uint8_t>(sum + value);
      add = static_cast<uint8_t>(add + sum);
    };

  accumulate(kFrameHeader);
  accumulate(kFeedbackAddress);
  accumulate(command_);
  accumulate(data_length_);
  for (std::size_t index = 0; index < data_length_; ++index) {
    accumulate(payload_[index]);
  }
  return sum == received_sum_ && add == received_add_;
}

std::optional<FeedbackType> ProtocolV1::decode_frame()
{
  switch (command_) {
    case 0x20:
      if (data_length_ != kFloatPayloadSize) {
        return std::nullopt;
      }
      decode_array<float>(payload_, feedback_.position);
      return FeedbackType::position;

    case 0x21:
      if (data_length_ != kFloatPayloadSize) {
        return std::nullopt;
      }
      decode_array<float>(payload_, feedback_.velocity);
      return FeedbackType::velocity;

    case 0x22:
      if (data_length_ != kFloatPayloadSize) {
        return std::nullopt;
      }
      decode_array<float>(payload_, feedback_.torque);
      return FeedbackType::torque;

    case 0x23:
      if (data_length_ != kFloatPayloadSize) {
        return std::nullopt;
      }
      decode_array<float>(payload_, feedback_.voltage);
      return FeedbackType::voltage;

    case 0x24:
      if (data_length_ != kTemperaturePayloadSize) {
        return std::nullopt;
      }
      decode_array<uint16_t>(payload_, feedback_.temperature);
      return FeedbackType::temperature;

    default:
      return std::nullopt;
  }
}

std::vector<uint8_t> ProtocolV1::make_float_frame(
  uint8_t command, const std::array<double, 7> & values) const
{
  std::array<float, 7> payload{};
  for (std::size_t index = 0; index < values.size(); ++index) {
    payload[index] = static_cast<float>(values[index]);
  }

  std::vector<uint8_t> frame(4U + kFloatPayloadSize + 2U);
  frame[0] = kFrameHeader;
  frame[1] = kCommandAddress;
  frame[2] = command;
  frame[3] = static_cast<uint8_t>(kFloatPayloadSize);
  std::memcpy(frame.data() + 4, payload.data(), kFloatPayloadSize);

  uint8_t sum = 0;
  uint8_t add = 0;
  for (std::size_t index = 0; index < 4U + kFloatPayloadSize; ++index) {
    sum = static_cast<uint8_t>(sum + frame[index]);
    add = static_cast<uint8_t>(add + sum);
  }
  frame[4U + kFloatPayloadSize] = sum;
  frame[5U + kFloatPayloadSize] = add;
  return frame;
}

}  // namespace a_l1_real_robot
