#pragma once
#include <functional>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

namespace tts {
struct ForwardCall;

// Direct-dispatch GraphRunner for OpenCL in-order command queues (warms up first shape once).
class OpenClGraphRunner {
    int device_ = 0;
    bool sealed_ = false;
    std::unordered_map<std::string, std::vector<int>> warmup_shape_;

  public:
    using Shape = std::vector<int>;
    explicit OpenClGraphRunner(int device = 0) : device_(device) {}
    bool sealed() const { return sealed_; }
    void clear();
    void register_shape(const char *name, std::initializer_list<int> shape);
    void capture(const char *name, const std::function<void(const Shape &)> &forward);
    void seal();
    bool capture(const ForwardCall &call);
    bool run(const ForwardCall &call) const;
    template <class Forward>
    bool run(const char *, std::initializer_list<int>, bool, Forward &&forward) const {
        forward();
        return false;
    }
};

} // namespace tts
