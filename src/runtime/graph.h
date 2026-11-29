#pragma once
#if TTS_BACKEND_CUDA
#include <cuda_runtime_api.h>
#include "ops/cuda/cuda_check.h"
#endif
#include <chrono>
#include <cstddef>
#include <stdexcept>

namespace tts {
// Init diagnostics shared by graph families; no state or logging in replay.
class GraphCaptureProgress {
    const char *name_;
    size_t total_, done_ = 0;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point next_report_ = start_ + std::chrono::milliseconds(200);
    void report() const;

  public:
    GraphCaptureProgress(const char *name, size_t total);
    void advance();
};
#if TTS_BACKEND_CUDA
struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    Graph() = default;
    Graph(const Graph &) = delete;
    Graph &operator=(const Graph &) = delete;
    ~Graph();
    template <class Forward> void capture(cudaStream_t stream, Forward &&forward) {
        if (executable) throw std::logic_error("graph already captured");
        if (graph) { CUDA(cudaGraphDestroy(graph)); graph = nullptr; }
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try { forward(); }
        catch (...) { cudaStreamEndCapture(stream, &graph); throw; }
        CUDA(cudaStreamEndCapture(stream, &graph));
        CUDA(cudaGraphInstantiate(&executable, graph, 0));
        CUDA(cudaGraphUpload(executable, stream));
        CUDA(cudaStreamSynchronize(stream));
    }
    void run(cudaStream_t stream) const;
};
#endif
} // namespace tts
