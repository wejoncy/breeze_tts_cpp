#pragma once
#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tts {
class Device {
    int ordinal_ = -1;

  public:
    Device() = default;
    explicit Device(int ordinal) : ordinal_(ordinal) {
        if (ordinal < -1) throw std::invalid_argument("invalid device ordinal");
    }
    explicit Device(std::string_view name) {
        if (name == "cpu") return;
        if (name == "cuda" || name == "opencl") { ordinal_ = 0; return; }
        size_t prefix = 0;
        if (name.substr(0, 5) == "cuda:") prefix = 5;
        else if (name.substr(0, 7) == "opencl:") prefix = 7;
        else throw std::invalid_argument("invalid device");
        auto result = std::from_chars(name.data() + prefix, name.data() + name.size(), ordinal_);
        if (result.ec != std::errc{} || result.ptr != name.data() + name.size() || ordinal_ < 0)
            throw std::invalid_argument("invalid device ordinal");
    }
    static Device cpu() { return Device(); }
    static Device accelerator(int ordinal = 0) {
        if (ordinal < 0) throw std::invalid_argument("invalid device ordinal");
        return Device(ordinal);
    }
    static Device cuda(int ordinal = 0) { return accelerator(ordinal); }
    int index() const { return ordinal_; }
    bool is_cpu() const { return ordinal_ < 0; }
    bool is_cuda() const { return ordinal_ >= 0; }
    std::string str() const {
        if (is_cpu()) return "cpu";
#if defined(TTS_BACKEND_OPENCL) && TTS_BACKEND_OPENCL
        return "opencl:" + std::to_string(ordinal_);
#else
        return "cuda:" + std::to_string(ordinal_);
#endif
    }
    bool operator==(Device other) const { return ordinal_ == other.ordinal_; }
    bool operator!=(Device other) const { return !(*this == other); }
};
} // namespace tts
