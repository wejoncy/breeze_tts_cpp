#pragma once
#include "runtime/device.h"
#include "ops/opencl/execution_context.h"
#include "tts/quantization.h"
#include "core/tensor.h"
#include "core/quantization.h"
#include <array>
#include <cstdint>

namespace tts {

enum class OpenClKernelId : int {
    QuantMatmulI8Gemv = 0,
    QuantMatmulI8Gemm,
    MatmulDenseGemv,
    MatmulDenseGemm,
    QuantizeRowsI8,
    QuantizedNorm,
    QuantizedGated,
    Norm,
    ResidualNorm,
    Add,
    Bias,
    Activation,
    GatedActivation,
    Lookup,
    RotaryTable,
    AudioEmbed,
    Rvq,
    Snake,
    AdvancePositions,
    ConvAccumulate,
    Depthwise,
    Pcm,
    EncoderFirstConv,
    EncoderConvFinish,
    VectorQuantize,
    WriteQkv,
    Attention,
    Sample,
    Count
};

// Cross-vendor OpenCL GPU execution context: owns DeviceContext, compiled kernel program
// (with disk binary cache), and pre-instantiated cl_kernel table.
struct OpenClContext {
    std::shared_ptr<DeviceContext> storage;
    DeviceContext &memory;
    const int device;
    const Quantization quantization;
    opencl::cl_program program = nullptr;
    std::array<opencl::cl_kernel, size_t(OpenClKernelId::Count)> kernel_table{};
    std::array<size_t, size_t(OpenClKernelId::Count)> kernel_sg_size{};
    std::array<size_t, size_t(OpenClKernelId::Count)> kernel_max_wg{};
    std::array<size_t, size_t(OpenClKernelId::Count)> kernel_static_slm{};
    std::array<uint64_t, size_t(OpenClKernelId::Count)> svm_exec_ver{};

    explicit OpenClContext(int device = 0, Quantization q = Quantization::None, size_t memory_limit = 0);
    ~OpenClContext();
    OpenClContext(const OpenClContext &) = delete;
    OpenClContext &operator=(const OpenClContext &) = delete;

    opencl::cl_kernel kernel(OpenClKernelId id) const noexcept { return kernel_table[size_t(id)]; }
    size_t sg_size(OpenClKernelId id) const noexcept { return kernel_sg_size[size_t(id)]; }
    size_t max_wg(OpenClKernelId id) const noexcept { return kernel_max_wg[size_t(id)]; }
    size_t dynamic_slm_budget(OpenClKernelId id) const noexcept {
        const size_t total = memory.caps().local_mem_bytes;
        const size_t used = kernel_static_slm[size_t(id)];
        return total > used ? (total - used) : 0;
    }
    // Picks the largest legal work-group size <= desired that is a multiple of sg_size(id) and has <= max_sg subgroups.
    size_t wg_size(OpenClKernelId id, size_t desired, size_t max_sg = 64) const noexcept {
        const size_t sg = kernel_sg_size[size_t(id)];
        size_t cap = kernel_max_wg[size_t(id)];
        if (desired < cap) cap = desired;
        if (max_sg * sg < cap) cap = max_sg * sg;
        size_t wg = (cap / sg) * sg;
        return wg ? wg : sg;
    }
    void sync_svm_exec_info(OpenClKernelId id);
    void enqueue(OpenClKernelId id, size_t global_x, size_t local_x = 0);
    void enqueue_2d(OpenClKernelId id, size_t gx, size_t gy, size_t lx, size_t ly);
};

} // namespace tts

