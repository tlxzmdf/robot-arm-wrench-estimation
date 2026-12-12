#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace a_l1_real_robot
{

class SerialTransport
{
public:
  SerialTransport(
    const std::string & port_name,
    uint32_t baud_rate,
    uint32_t write_timeout_ms);
  ~SerialTransport();

  SerialTransport(const SerialTransport &) = delete;
  SerialTransport & operator=(const SerialTransport &) = delete;

  std::vector<uint8_t> read_available();
  void write(const std::vector<uint8_t> & bytes);
  bool is_open() const noexcept;

private:
  int file_descriptor_{-1};
  uint32_t write_timeout_ms_{10};
};

}  // namespace a_l1_real_robot
