#include "ops/opencl/execution_context.h"
#include "runtime/opencl_context.h"
#include <stdexcept>

namespace tts {
namespace {
thread_local OpenClContext *active_context = nullptr;
} // namespace

ExecutionScope::ExecutionScope(OpenClContext &ctx) : previous_(active_context) {
    active_context = &ctx;
}
ExecutionScope::~ExecutionScope() { active_context = previous_; }

void initialize_execution(OpenClContext &ctx) {
    active_context = &ctx;
}

void release_execution(OpenClContext &ctx) noexcept {
    if (active_context == &ctx) active_context = nullptr;
}

OpenClContext &execution_context() {
    if (!active_context)
        throw std::invalid_argument("OpenCL execution context is not bound on this thread");
    return *active_context;
}

OpenClContext &execution_context(int device) {
    if (!active_context || device < 0 || active_context->device != device)
        throw std::invalid_argument("tensor device has no active OpenCL execution context");
    return *active_context;
}

} // namespace tts
