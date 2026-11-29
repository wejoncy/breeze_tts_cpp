#pragma once
#include "runtime/device.h"
#if TTS_BACKEND_CUDA
#include "runtime/cuda_graph_runner.h"
#elif TTS_BACKEND_OPENCL
#include "runtime/opencl_graph_runner.h"
#endif
namespace tts {
#if TTS_BACKEND_CUDA
using GraphRunner = CUDAGraphRunner;
#elif TTS_BACKEND_OPENCL
using GraphRunner = OpenClGraphRunner;
#endif
// Owns addresses borrowed by graphs. All growth and invalidation goes through reserve().
// Workspace and graph lifetime share one initialization boundary for every model.
class ExecutionResources {
    DeviceContext &memory_;
    DeviceArena arena_;
    GraphRunner graphs_;

  public:
    explicit ExecutionResources(DeviceContext &memory)
        : memory_(memory), arena_(memory),
#if TTS_BACKEND_CUDA
          graphs_(memory.stream)
#else
          graphs_(memory.device)
#endif
    {}
    void prepare(size_t bytes) {
        if (bytes <= arena_.capacity())
            return;
        if (graphs_.sealed())
            throw std::logic_error("execution workspace growth after initialization");
        memory_.sync();
        graphs_.clear();
        arena_.reserve(bytes);
    }
    Tensor::Scope lease_workspace() {
        return Tensor::Scope(arena_);
    }
    void seal() {
        graphs_.seal();
    }
    GraphRunner &graphs() { return graphs_; }
    const GraphRunner &graphs() const { return graphs_; }
};
} // namespace tts
