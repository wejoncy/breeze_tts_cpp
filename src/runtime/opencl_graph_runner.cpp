#include "runtime/opencl_graph_runner.h"
#include "runtime/opencl_context.h"
#include "runtime/graph.h"
#include "support/log.h"
#include <stdexcept>

namespace tts {

GraphCaptureProgress::GraphCaptureProgress(const char *name, size_t total)
    : name_(name), total_(total) {
    if (total_) report();
}
void GraphCaptureProgress::advance() {
    ++done_;
    const auto now = std::chrono::steady_clock::now();
    if (done_ != total_ && now < next_report_) return;
    report();
    next_report_ = now + std::chrono::milliseconds(200);
}
void GraphCaptureProgress::report() const {
    const size_t filled = total_ ? 20 * done_ / total_ : 20;
    TTS_LOG(TTS_LOG_INFO, "engine.init", "OpenCL graphs {} [{}{}] {}/{} ({:.0f}%) elapsed_ms={:.0f}",
            name_, std::string(filled, '='), std::string(20 - filled, ' '), done_, total_,
            total_ ? 100.0 * done_ / total_ : 100.0,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count());
}

void OpenClGraphRunner::register_shape(const char *name, std::initializer_list<int> shape) {
    if (sealed_) throw std::logic_error("OpenClGraphRunner is sealed");
    warmup_shape_.try_emplace(name, shape);
}

void OpenClGraphRunner::capture(const char *name, const std::function<void(const Shape &)> &forward) {
    if (sealed_) throw std::logic_error("OpenClGraphRunner is sealed");
    auto it = warmup_shape_.find(name);
    if (it == warmup_shape_.end()) return;
    forward(it->second);
    execution_context(device_).memory.sync();
}

bool OpenClGraphRunner::capture(const ForwardCall &) { return false; }
bool OpenClGraphRunner::run(const ForwardCall &) const { return false; }

void OpenClGraphRunner::clear() {
    if (sealed_) throw std::logic_error("cannot clear sealed OpenClGraphRunner");
    warmup_shape_.clear();
}

void OpenClGraphRunner::seal() {
    sealed_ = true;
}

} // namespace tts
