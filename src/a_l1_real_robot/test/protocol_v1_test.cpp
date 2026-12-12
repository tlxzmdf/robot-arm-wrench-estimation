#include "a_l1_real_robot/protocol_v1.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace a_l1_real_robot
{
namespace
{

std::vector<uint8_t> make_feedback_frame(
  uint8_t command, const std::array<float, 7> & values)
{
  constexpr std::size_t payload_size = 7U * sizeof(float);
  std::vector<uint8_t> frame(4U + payload_size + 2U);
  frame[0] = 0xFE;
  frame[1] = 0x55;
  frame[2] = command;
  frame[3] = static_cast<uint8_t>(payload_size);
  std::memcpy(frame.data() + 4, values.data(), payload_size);

  uint8_t sum = 0;
  uint8_t add = 0;
  for (std::size_t index = 0; index < 4U + payload_size; ++index) {
    sum = static_cast<uint8_t>(sum + frame[index]);
    add = static_cast<uint8_t>(add + sum);
  }
  frame[4U + payload_size] = sum;
  frame[5U + payload_size] = add;
  return frame;
}

TEST(ProtocolV1, DecodesFeedback)
{
  ProtocolV1 protocol;
  const std::array<float, 7> expected = {
    1.0F, -2.0F, 3.5F, -4.5F, 5.0F, -6.0F, 0.0F};
  const auto frame = make_feedback_frame(0x20, expected);

  std::optional<FeedbackType> decoded;
  for (const uint8_t byte : frame) {
    const auto result = protocol.feed(byte);
    if (result) {
      decoded = result;
    }
  }

  ASSERT_TRUE(decoded.has_value());
  EXPECT_EQ(*decoded, FeedbackType::position);
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_DOUBLE_EQ(protocol.feedback().position[index], expected[index]);
  }
}

TEST(ProtocolV1, RejectsInvalidChecksum)
{
  ProtocolV1 protocol;
  auto frame = make_feedback_frame(0x22, {1, 2, 3, 4, 5, 6, 0});
  frame.back() ^= 0x01;

  std::optional<FeedbackType> decoded;
  for (const uint8_t byte : frame) {
    const auto result = protocol.feed(byte);
    if (result) {
      decoded = result;
    }
  }
  EXPECT_FALSE(decoded.has_value());
}

TEST(ProtocolV1, EncodesFiveSevenFloatCommandFrames)
{
  ProtocolV1 protocol;
  const std::array<double, 7> position = {1, 2, 3, 4, 5, 6, 0};
  const std::array<double, 7> velocity = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0};
  const std::array<double, 7> torque = {-1, -2, -3, -4, -5, -6, 0};
  const std::array<double, 7> kp = {10, 20, 30, 40, 50, 60, 0};
  const std::array<double, 7> kd = {1, 2, 3, 4, 5, 6, 0};

  const auto bytes = protocol.encode_command(position, velocity, torque, kp, kd);
  constexpr std::size_t frame_size = 34;
  ASSERT_EQ(bytes.size(), 5U * frame_size);

  for (std::size_t frame = 0; frame < 5; ++frame) {
    const std::size_t offset = frame * frame_size;
    EXPECT_EQ(bytes[offset], 0xFE);
    EXPECT_EQ(bytes[offset + 1], 0xAA);
    EXPECT_EQ(bytes[offset + 2], 0x10 + frame);
    EXPECT_EQ(bytes[offset + 3], 28);

    float seventh_value = 1.0F;
    std::memcpy(
      &seventh_value,
      bytes.data() + offset + 4 + 6 * sizeof(float),
      sizeof(float));
    EXPECT_FLOAT_EQ(seventh_value, 0.0F);
  }
}

}  // namespace
}  // namespace a_l1_real_robot
