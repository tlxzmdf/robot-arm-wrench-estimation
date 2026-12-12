#include "a_l1_real_robot/serial_transport.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <termios.h>
#include <unistd.h>

#include <array>

namespace a_l1_real_robot
{
namespace
{

speed_t baud_rate_to_termios(uint32_t baud_rate)
{
  switch (baud_rate) {
    case 9600:
      return B9600;
    case 19200:
      return B19200;
    case 38400:
      return B38400;
    case 57600:
      return B57600;
    case 115200:
      return B115200;
#ifdef B230400
    case 230400:
      return B230400;
#endif
#ifdef B460800
    case 460800:
      return B460800;
#endif
#ifdef B921600
    case 921600:
      return B921600;
#endif
    default:
      throw std::runtime_error("Unsupported serial baud rate: " + std::to_string(baud_rate));
  }
}

std::runtime_error system_error(const std::string & operation)
{
  return std::runtime_error(operation + ": " + std::strerror(errno));
}

}  // namespace

SerialTransport::SerialTransport(
  const std::string & port_name,
  uint32_t baud_rate,
  uint32_t write_timeout_ms)
: write_timeout_ms_(write_timeout_ms)
{
  file_descriptor_ = ::open(port_name.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (file_descriptor_ < 0) {
    throw system_error("Failed to open serial port " + port_name);
  }

  try {
    termios configuration{};
    if (::tcgetattr(file_descriptor_, &configuration) != 0) {
      throw system_error("Failed to read serial-port settings");
    }

    ::cfmakeraw(&configuration);
    configuration.c_cflag &= ~CSIZE;
    configuration.c_cflag |= CS8 | CLOCAL | CREAD;
    configuration.c_cflag &= ~(PARENB | CSTOPB);
#ifdef CRTSCTS
    configuration.c_cflag &= ~CRTSCTS;
#endif
    configuration.c_cc[VMIN] = 0;
    configuration.c_cc[VTIME] = 0;

    const speed_t speed = baud_rate_to_termios(baud_rate);
    if (::cfsetispeed(&configuration, speed) != 0 ||
      ::cfsetospeed(&configuration, speed) != 0)
    {
      throw system_error("Failed to set serial-port baud rate");
    }

    if (::tcsetattr(file_descriptor_, TCSANOW, &configuration) != 0) {
      throw system_error("Failed to configure serial port");
    }
    if (::tcflush(file_descriptor_, TCIOFLUSH) != 0) {
      throw system_error("Failed to flush serial port");
    }
  } catch (...) {
    ::close(file_descriptor_);
    file_descriptor_ = -1;
    throw;
  }
}

SerialTransport::~SerialTransport()
{
  if (file_descriptor_ >= 0) {
    ::close(file_descriptor_);
  }
}

std::vector<uint8_t> SerialTransport::read_available()
{
  std::vector<uint8_t> result;
  std::array<uint8_t, 4096> buffer{};

  while (true) {
    const ssize_t bytes_read = ::read(file_descriptor_, buffer.data(), buffer.size());
    if (bytes_read > 0) {
      result.insert(result.end(), buffer.begin(), buffer.begin() + bytes_read);
      continue;
    }
    if (bytes_read == 0 || errno == EAGAIN || errno == EWOULDBLOCK) {
      break;
    }
    if (errno == EINTR) {
      continue;
    }
    throw system_error("Serial read failed");
  }

  return result;
}

void SerialTransport::write(const std::vector<uint8_t> & bytes)
{
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const ssize_t bytes_written =
      ::write(file_descriptor_, bytes.data() + offset, bytes.size() - offset);
    if (bytes_written > 0) {
      offset += static_cast<std::size_t>(bytes_written);
      continue;
    }
    if (bytes_written < 0 && errno == EINTR) {
      continue;
    }
    if (bytes_written < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
      throw system_error("Serial write failed");
    }

    pollfd descriptor{};
    descriptor.fd = file_descriptor_;
    descriptor.events = POLLOUT;
    const int poll_result =
      ::poll(&descriptor, 1, static_cast<int>(write_timeout_ms_));
    if (poll_result == 0) {
      throw std::runtime_error("Serial write timed out");
    }
    if (poll_result < 0 && errno != EINTR) {
      throw system_error("Serial write poll failed");
    }
  }
}

bool SerialTransport::is_open() const noexcept
{
  return file_descriptor_ >= 0;
}

}  // namespace a_l1_real_robot
