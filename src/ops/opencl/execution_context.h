#pragma once
#include "core/tensor.h"
#include <initializer_list>
#include <stdexcept>

namespace tts {
struct OpenClContext;

class ExecutionScope {
    OpenClContext *previous_;
  public:
    explicit ExecutionScope(OpenClContext &);
    ~ExecutionScope();
    ExecutionScope(const ExecutionScope &) = delete;
    ExecutionScope &operator=(const ExecutionScope &) = delete;
};

OpenClContext &execution_context(int device);
OpenClContext &execution_context();
void initialize_execution(OpenClContext &);
void release_execution(OpenClContext &) noexcept;

inline OpenClContext &execution_context(TensorView tensor) { return execution_context(tensor.device); }
inline OpenClContext &execution_context(TensorView tensor, std::initializer_list<TensorView> operands) {
    auto &ctx = execution_context(tensor);
    for (auto op : operands)
        if (op.data && op.device != tensor.device)
            throw std::invalid_argument("OpenCL operator operands must reside on the same device");
    return ctx;
}

} // namespace tts
