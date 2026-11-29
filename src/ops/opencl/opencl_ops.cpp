#include "ops/basic.h"
#include "ops/audio.h"
#include "ops/audio_encoder.h"
#include "ops/convolution.h"
#include "ops/attention.h"
#include "ops/linear.h"
#include "ops/sampling.h"
#include "ops/sequence.h"
#include "ops/vector_quantization.h"
#include "runtime/opencl_context.h"
#include "core/tensor.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <variant>
#include <vector>

namespace tts {
namespace {

// Compile-time ABI guards guaranteeing exact struct match between C++ and OpenCL C kernels.
static_assert(sizeof(CacheSequence) == 40 && offsetof(CacheSequence, position) == 32, "CacheSequence ABI mismatch");
static_assert(sizeof(ConvHistory) == 16 && offsetof(ConvHistory, frame) == 8, "ConvHistory ABI mismatch");
static_assert(sizeof(SamplingRng) == 16 && offsetof(SamplingRng, offset) == 8, "SamplingRng ABI mismatch");
static_assert(sizeof(SamplingParams) == 16 && offsetof(SamplingParams, top_k) == 8, "SamplingParams ABI mismatch");
static_assert(sizeof(SamplingRow) == 112 && offsetof(SamplingRow, eos_on_argmax) == 108, "SamplingRow ABI mismatch");

inline int dtype_code(Type t) {
    if (t == Type::F32) return 0;
    if (t == Type::F16) return 1;
    if (t == Type::BF16) return 2;
    throw std::invalid_argument("OpenCL float kernel requires F32/F16/BF16");
}

inline size_t round_up(size_t n, size_t m) noexcept { return ((n + m - 1) / m) * m; }

struct ArgBinder {
    const opencl::Api &cl;
    opencl::cl_kernel k;
    opencl::cl_uint idx = 0;

    ArgBinder &ptr(const void *p) {
        opencl::check_cl(cl.set_kernel_arg_ptr(k, idx++, p), "set_kernel_arg_ptr");
        return *this;
    }
    template <class T>
    ArgBinder &val(T v) {
        opencl::check_cl(cl.clSetKernelArg(k, idx++, sizeof(T), &v), "clSetKernelArg");
        return *this;
    }
    ArgBinder &local(size_t bytes) {
        opencl::check_cl(cl.clSetKernelArg(k, idx++, bytes, nullptr), "clSetKernelArg(local)");
        return *this;
    }
};

struct QuantLaunchPlan {
    size_t wg;
    size_t slm_bytes;
    int use_full_slm;
};

inline QuantLaunchPlan plan_quant_launch(const OpenClContext &ctx, OpenClKernelId id,
                                         int cols, int group_size, int rotation_size) {
    const size_t sg = ctx.sg_size(id);
    const size_t budget = ctx.dynamic_slm_budget(id);
    size_t wg = ctx.wg_size(id, 256, 64);
    if (rotation_size == 128 && (cols % 128 == 0)) {
        const size_t tile_bytes = 128 * sizeof(float);
        const size_t max_nsg = std::max<size_t>(1, budget / tile_bytes);
        if (wg / sg > max_nsg) wg = max_nsg * sg;
        if (group_size == 128 || size_t(cols) * sizeof(float) > budget)
            return {wg, (wg / sg) * tile_bytes, 0};
        return {wg, size_t(cols) * sizeof(float), 1};
    }
    if (size_t(cols) * sizeof(float) <= budget)
        return {wg, size_t(cols) * sizeof(float), 1};
    return {wg, sizeof(float), 0};
}

} // namespace

namespace ops {

void upload_bytes(TensorView dst, const void *src, size_t n) {
    if (!dst.dense() || n > dst.size() || (n && (!src || !dst.data)))
        throw std::invalid_argument("upload exceeds dense tensor storage");
    if (n) execution_context(dst).memory.upload(dst.data, src, n);
}

void synchronize(int device) {
    if (device >= 0) execution_context(device).memory.sync();
}
void seal_weights(int device) {
    if (device >= 0) execution_context(device).memory.seal_weights();
}
void download_bytes(TensorView src, void *dst, size_t n) {
    if (n) execution_context(src).memory.download(dst, src.data, n);
}
void seal(int) {}

void reserve_attention(int, size_t) {}
int decode_capacity(int, int, Type) { return 0; }
void reserve_decode(int, int, Type) {}
int normalized_linear_capacity(TensorView, bool) { return 0; }
void prepare_matmul(TensorView, TensorView, TensorView, bool, float, float, int, int) {}
bool prepare_matmul_gelu(TensorView, TensorView, TensorView, TensorView, int) { return false; }
bool matmul_gelu(TensorView, TensorView, TensorView, TensorView) { return false; }
bool matmul_qkv(TensorView, TensorView, const QkvProjectionOutput &) { return false; }
void prepare_quantized(TensorView, int, int, int, Type, const Epilogue &, QuantizationGroups) {}

void zero(TensorView tensor) {
    auto &ctx = execution_context(tensor);
    if (!tensor.dense()) throw std::invalid_argument("zero requires dense storage");
    if (!tensor.size()) return;
    const uint8_t z = 0;
    opencl::check_cl(ctx.memory.cl().enqueue_memfill(
        ctx.memory.cl_queue(), tensor.data, &z, 1, tensor.size()), "zero");
}

void quantize_rows(TensorView input, RowScaledView output) {
    auto &ctx = execution_context(input, {output.values, output.scales});
    output.validate();
    if (output.values.type != Type::I8)
        throw std::invalid_argument("OpenCL backend supports INT8 row quantization only");
    const auto plan = plan_quant_launch(ctx, OpenClKernelId::QuantizeRowsI8,
                                        input.cols, output.group_size, output.rotation_size);
    auto k = ctx.kernel(OpenClKernelId::QuantizeRowsI8);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(input.data).val(input.ld()).val(dtype_code(input.type))
        .ptr(output.values.data).val(output.values.ld()).ptr(output.scales.data)
        .val(input.rows).val(input.cols).val(output.group_size).val(output.rotation_size)
        .val(plan.use_full_slm).local(plan.slm_bytes);
    ctx.enqueue(OpenClKernelId::QuantizeRowsI8, size_t(input.rows) * plan.wg, plan.wg);
}

void matmul(TensorView x, TensorView w, TensorView y, bool /*full_precision*/, float accumulation,
            float product_scale) {
    auto &ctx = execution_context(x, {w, y});
    if (x.cols != w.cols || y.rows != x.rows || y.cols != w.rows || x.type != w.type ||
        (x.type != y.type && !((x.type == Type::BF16 || x.type == Type::F16) && y.type == Type::F32)) ||
        !w.dense())
        throw std::runtime_error("linear dimensions/dtype mismatch");
    const int M = x.rows, N = w.rows, K = x.cols;
    if (!M || !N || !K) return;
    const int xd = dtype_code(x.type), yd = dtype_code(y.type);
    if (M <= 4) {
        auto k = ctx.kernel(OpenClKernelId::MatmulDenseGemv);
        ArgBinder{ctx.memory.cl(), k}
            .ptr(x.data).val(x.ld()).val(xd)
            .ptr(w.data).val(w.ld())
            .ptr(y.data).val(y.ld()).val(yd)
            .val(M).val(N).val(K).val(accumulation).val(product_scale);
        const size_t wg = ctx.wg_size(OpenClKernelId::MatmulDenseGemv, 4 * ctx.sg_size(OpenClKernelId::MatmulDenseGemv), 4);
        ctx.enqueue(OpenClKernelId::MatmulDenseGemv, size_t(N) * wg, wg);
    } else {
        auto k = ctx.kernel(OpenClKernelId::MatmulDenseGemm);
        ArgBinder{ctx.memory.cl(), k}
            .ptr(x.data).val(x.ld()).val(xd)
            .ptr(w.data).val(w.ld())
            .ptr(y.data).val(y.ld()).val(yd)
            .val(M).val(N).val(K).val(accumulation).val(product_scale);
        const size_t gx = ((size_t(N) + 63) / 64) * 16;
        const size_t gy = ((size_t(M) + 63) / 64) * 16;
        ctx.enqueue_2d(OpenClKernelId::MatmulDenseGemm, gx, gy, 16, 16);
    }
}

void matmul(RowScaledView x, RowScaledView w, TensorView y) {
    auto &ctx = execution_context(y, {x.values, x.scales, w.values, w.scales});
    x.validate(); w.validate();
    if (x.values.type != Type::I8 || w.values.type != Type::I8)
        throw std::invalid_argument("OpenCL backend supports INT8 quantized matmul only");
    const int M = x.values.rows, N = w.values.rows, K = x.values.cols;
    if (!M || !N || !K) return;
    if ((K & 3) || (x.values.ld() & 3) || (w.values.ld() & 3))
        throw std::invalid_argument("INT8 DP4A matmul requires K and stride divisible by 4");
    const int yd = dtype_code(y.type), ng = x.group_size > 0 ? x.groups() : 1;
    const int K4 = K >> 2, x_ld4 = x.values.ld() >> 2, w_ld4 = w.values.ld() >> 2;
    if (M <= 4) {
        const size_t sgsz = ctx.sg_size(OpenClKernelId::QuantMatmulI8Gemv);
        int split_k = (N <= int(ctx.memory.caps().compute_units) * 32 && (x.group_size == 0 || (ng & 1) == 0)) ? 2 : 1;
        size_t wg = ctx.wg_size(OpenClKernelId::QuantMatmulI8Gemv, std::max<size_t>(128, sgsz * size_t(split_k)), 64);
        if (wg < sgsz * size_t(split_k)) split_k = 1;
        const size_t rows_per_wg = std::max<size_t>(1, (wg / sgsz) / size_t(split_k));
        auto k = ctx.kernel(OpenClKernelId::QuantMatmulI8Gemv);
        ArgBinder{ctx.memory.cl(), k}
            .ptr(x.values.data).ptr(x.scales.data).val(x_ld4)
            .ptr(w.values.data).ptr(w.scales.data).val(w_ld4)
            .ptr(y.data).val(y.ld()).val(yd)
            .val(M).val(N).val(K4).val(x.group_size).val(ng).val(split_k);
        const size_t nwg = (size_t(N) + rows_per_wg - 1) / rows_per_wg;
        ctx.enqueue(OpenClKernelId::QuantMatmulI8Gemv, nwg * wg, wg);
    } else {
        auto k = ctx.kernel(OpenClKernelId::QuantMatmulI8Gemm);
        ArgBinder{ctx.memory.cl(), k}
            .ptr(x.values.data).ptr(x.scales.data).val(x_ld4)
            .ptr(w.values.data).ptr(w.scales.data).val(w_ld4)
            .ptr(y.data).val(y.ld()).val(yd)
            .val(M).val(N).val(K4).val(x.group_size).val(ng);
        const size_t gx = ((size_t(N) + 31) / 32) * 16;
        const size_t gy = ((size_t(M) + 15) / 16) * 8;
        ctx.enqueue_2d(OpenClKernelId::QuantMatmulI8Gemm, gx, gy, 16, 8);
    }
}

void grouped_matmul(TensorView x, TensorView w, TensorView y, int groups) {
    if (groups == 1) { matmul(x, w, y); return; }
    const int in_per = x.cols / groups, out_per = w.rows / groups;
    for (int g = 0; g < groups; ++g)
        matmul(x.columns(g * in_per, in_per), w.slice(g * out_per, out_per), y.columns(g * out_per, out_per));
}

void norm(TensorView x, TensorView w, TensorView y, float eps, bool gemma, TensorView bias, bool round_inverse) {
    if (round_inverse) throw std::invalid_argument("rounded RMS inverse is only available on CUDA");
    auto &ctx = execution_context(x, {w, y, bias});
    const size_t wg = ctx.wg_size(OpenClKernelId::Norm, 256, 64);
    auto k = ctx.kernel(OpenClKernelId::Norm);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).val(x.ld()).ptr(w.data).ptr(bias.data).val(bias.data ? 1 : 0)
        .ptr(y.data).val(y.ld()).val(dtype_code(x.type))
        .val(x.rows).val(x.cols).val(eps).val(gemma ? 1 : 0);
    ctx.enqueue(OpenClKernelId::Norm, size_t(x.rows) * wg, wg);
}

void residual_norm(TensorView x, TensorView update, TensorView w, TensorView out,
                   float eps, TensorView scale, bool gemma, bool round_inverse) {
    if (round_inverse) throw std::invalid_argument("rounded RMS inverse is only available on CUDA");
    auto &ctx = execution_context(x, {update, w, out, scale});
    const size_t wg = ctx.wg_size(OpenClKernelId::ResidualNorm, 256, 64);
    auto k = ctx.kernel(OpenClKernelId::ResidualNorm);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).val(x.ld()).ptr(update.data).val(update.ld()).ptr(w.data)
        .ptr(scale.data).val(scale.data ? 1 : 0)
        .ptr(out.data).val(out.ld()).val(dtype_code(x.type))
        .val(out.rows).val(out.cols).val(eps).val(gemma ? 1 : 0)
        .ptr(nullptr).val(0);
    ctx.enqueue(OpenClKernelId::ResidualNorm, size_t(out.rows) * wg, wg);
}

void residual_norm_last(TensorView x, TensorView update, TensorView w, TensorView out,
                        const int *ends, float eps, bool round_inverse) {
    if (round_inverse) throw std::invalid_argument("rounded RMS inverse is only available on CUDA");
    auto &ctx = execution_context(x, {update, w, out});
    const size_t wg = ctx.wg_size(OpenClKernelId::ResidualNorm, 256, 64);
    auto k = ctx.kernel(OpenClKernelId::ResidualNorm);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).val(x.ld()).ptr(update.data).val(update.ld()).ptr(w.data)
        .ptr(nullptr).val(0)
        .ptr(out.data).val(out.ld()).val(dtype_code(x.type))
        .val(out.rows).val(out.cols).val(eps).val(0)
        .ptr(ends).val(1);
    ctx.enqueue(OpenClKernelId::ResidualNorm, size_t(out.rows) * wg, wg);
}

void quantized_norm(TensorView x, TensorView update, TensorView w, RowScaledView out,
                    float eps, bool gemma, TensorView scale, bool round_inverse) {
    if (round_inverse) throw std::invalid_argument("rounded RMS inverse is only available on CUDA");
    auto &ctx = execution_context(x, {update, w, out.values, out.scales, scale});
    if (out.values.type != Type::I8)
        throw std::invalid_argument("OpenCL backend supports INT8 quantization only");
    const auto plan = plan_quant_launch(ctx, OpenClKernelId::QuantizedNorm,
                                        x.cols, out.group_size, out.rotation_size);
    auto k = ctx.kernel(OpenClKernelId::QuantizedNorm);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).val(x.ld()).val(dtype_code(x.type))
        .ptr(update.data).val(update.data ? update.ld() : 0).val(update.data ? 1 : 0)
        .ptr(w.data).val(dtype_code(w.type))
        .ptr(scale.data).val(scale.data ? 1 : 0)
        .ptr(out.values.data).val(out.values.ld()).ptr(out.scales.data)
        .val(x.rows).val(x.cols).val(eps).val(gemma ? 1 : 0)
        .val(out.group_size).val(out.rotation_size)
        .val(plan.use_full_slm).local(plan.slm_bytes);
    ctx.enqueue(OpenClKernelId::QuantizedNorm, size_t(x.rows) * plan.wg, plan.wg);
}

void quantized_gated(TensorView gu, RowScaledView out, int kind) {
    auto &ctx = execution_context(gu, {out.values, out.scales});
    if (out.values.type != Type::I8)
        throw std::invalid_argument("OpenCL backend supports INT8 quantization only");
    const auto plan = plan_quant_launch(ctx, OpenClKernelId::QuantizedGated,
                                        out.values.cols, out.group_size, out.rotation_size);
    auto k = ctx.kernel(OpenClKernelId::QuantizedGated);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(gu.data).val(gu.ld()).val(dtype_code(gu.type))
        .ptr(out.values.data).val(out.values.ld()).ptr(out.scales.data)
        .val(out.values.rows).val(out.values.cols).val(kind)
        .val(out.group_size).val(out.rotation_size)
        .val(plan.use_full_slm).local(plan.slm_bytes);
    ctx.enqueue(OpenClKernelId::QuantizedGated, size_t(out.values.rows) * plan.wg, plan.wg);
}

void add(TensorView a, TensorView b, TensorView out, TensorView scale) {
    auto &ctx = execution_context(a, {b, out, scale});
    auto k = ctx.kernel(OpenClKernelId::Add);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(a.data).val(a.ld()).ptr(b.data).val(b.ld())
        .ptr(out.data).val(out.ld()).ptr(scale.data).val(scale.data ? 1 : 0)
        .val(dtype_code(a.type)).val(a.rows).val(a.cols);
    ctx.enqueue(OpenClKernelId::Add, round_up(size_t(a.rows) * a.cols, 256), 256);
}

void bias(TensorView x, TensorView b) {
    if (!b.data) return;
    auto &ctx = execution_context(x, {b});
    auto k = ctx.kernel(OpenClKernelId::Bias);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).val(x.ld()).ptr(b.data).val(dtype_code(x.type)).val(x.rows).val(x.cols);
    ctx.enqueue(OpenClKernelId::Bias, round_up(size_t(x.rows) * x.cols, 256), 256);
}

void activation(TensorView x, TensorView y, int kind) {
    auto &ctx = execution_context(x, {y});
    auto k = ctx.kernel(OpenClKernelId::Activation);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).val(x.ld()).ptr(y.data).val(y.ld())
        .val(dtype_code(x.type)).val(x.rows).val(x.cols).val(kind);
    ctx.enqueue(OpenClKernelId::Activation, round_up(size_t(x.rows) * x.cols, 256), 256);
}

void gated_activation(TensorView gu, TensorView y, int kind) {
    auto &ctx = execution_context(gu, {y});
    auto k = ctx.kernel(OpenClKernelId::GatedActivation);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(gu.data).val(gu.ld()).ptr(y.data).val(y.ld())
        .val(dtype_code(gu.type)).val(y.rows).val(y.cols).val(kind);
    ctx.enqueue(OpenClKernelId::GatedActivation, round_up(size_t(y.rows) * y.cols, 256), 256);
}

static void bind_cache_tail(ArgBinder &b, const SequenceLayout *packed, const CacheLayout &cache,
                            int total_rows, bool with_cu) {
    if (with_cu) b.ptr(packed ? packed->cu_seqlens : nullptr).val((packed && packed->cu_seqlens) ? 1 : 0);
    b.ptr(packed ? packed->row_batch : nullptr).val((packed && packed->row_batch) ? 1 : 0)
     .ptr(packed ? packed->row_position : nullptr).val((packed && packed->row_position) ? 1 : 0)
     .ptr(cache.sequences).val(cache.sequences ? 1 : 0).val(cache.layer)
     .ptr(cache.key_pages).ptr(cache.value_pages).val(cache.key_pages ? 1 : 0)
     .val(uint64_t(cache.page_layer_bytes))
     .ptr(cache.block_table).val(cache.block_table ? 1 : 0)
     .val(cache.block_stride).val(cache.page_size).val(cache.page_shift).val(cache.ring ? 1 : 0)
     .val(total_rows);
}

void write_qkv(TensorView in, TensorView q, TensorView k_t, TensorView v_t, const int *pos,
               int batch, int time, int slot, int cap, int nh, int nk, int dim,
               TensorView qn, TensorView kn, float eps, bool gemma, TensorView rope,
               int fixed_position, const SequenceLayout *packed, CacheLayout cache,
               TensorView bias, bool round_inverse) {
    if (round_inverse) throw std::invalid_argument("rounded RMS inverse is only available on CUDA");
    auto &ctx = execution_context(in);
    const int total_rows = packed ? packed->rows : (batch * time);
    if (total_rows <= 0) return;
    const size_t sg = ctx.sg_size(OpenClKernelId::WriteQkv);
    const size_t row_bytes = size_t(dim) * sizeof(float);
    const size_t slm_nsg = row_bytes ? (ctx.dynamic_slm_budget(OpenClKernelId::WriteQkv) / row_bytes) : 0;
    const size_t max_nsg = std::min<size_t>({4, ctx.max_wg(OpenClKernelId::WriteQkv) / sg, slm_nsg});
    if (!max_nsg) throw std::invalid_argument("write_qkv head_dim exceeds OpenCL device local memory");
    const size_t wg = max_nsg * sg;
    ArgBinder b{ctx.memory.cl(), ctx.kernel(OpenClKernelId::WriteQkv)};
    b.ptr(in.data).val(in.ld()).val(dtype_code(in.type))
     .ptr(q.data).val(q.ld()).ptr(k_t.data).ptr(v_t.data).ptr(pos).val(pos ? 1 : 0)
     .val(batch).val(time).val(slot).val(cap).val(nh).val(nk).val(dim)
     .ptr(qn.data).val(qn.data ? 1 : 0).ptr(kn.data).val(kn.data ? 1 : 0)
     .val(eps).val(gemma ? 1 : 0)
     .ptr(rope.data).val(rope.data ? rope.ld() : 0).val(rope.data ? 1 : 0)
     .ptr(bias.data).val(bias.data ? 1 : 0).val(fixed_position);
    bind_cache_tail(b, packed, cache, total_rows, false);
    b.local(max_nsg * row_bytes);
    const size_t nwg = (size_t(total_rows) * size_t(nh + 2 * nk) + max_nsg - 1) / max_nsg;
    ctx.enqueue(OpenClKernelId::WriteQkv, nwg * wg, wg);
}

void attention(TensorView q, TensorView k_t, TensorView v_t, TensorView out, const int *pos,
               int batch, int time, int slot, int cap, int nh, int nk, int dim,
               bool causal, int window, int fixed_position, const SequenceLayout *packed,
               CacheLayout cache) {
    auto &ctx = execution_context(q);
    const int total_rows = packed ? packed->rows : (batch * time);
    if (total_rows <= 0) return;
    const size_t sg = ctx.sg_size(OpenClKernelId::Attention);
    const size_t row_bytes = size_t(dim) * sizeof(float);
    const size_t slm_rows = row_bytes ? (ctx.dynamic_slm_budget(OpenClKernelId::Attention) / row_bytes) : 0;
    const size_t slm_nsg = slm_rows > 1 ? (slm_rows - 1) : 0;
    const size_t max_nsg = std::min<size_t>({4, ctx.max_wg(OpenClKernelId::Attention) / sg, slm_nsg});
    if (!max_nsg) throw std::invalid_argument("attention head_dim exceeds OpenCL device local memory");
    const size_t wg = max_nsg * sg;
    ArgBinder b{ctx.memory.cl(), ctx.kernel(OpenClKernelId::Attention)};
    b.ptr(q.data).val(q.ld()).val(dtype_code(q.type))
     .ptr(k_t.data).ptr(v_t.data).ptr(out.data).val(out.ld()).ptr(pos).val(pos ? 1 : 0)
     .val(batch).val(time).val(slot).val(cap).val(nh).val(nk).val(dim)
     .val(causal ? 1 : 0).val(window).val(fixed_position);
    bind_cache_tail(b, packed, cache, total_rows, true);
    b.local((1 + max_nsg) * row_bytes);
    ctx.enqueue(OpenClKernelId::Attention, size_t(total_rows) * size_t(nh) * wg, wg);
}

void advance_positions(TensorView anchor, int *positions, int count, int value,
                       const CacheSequence *sequences) {
    if (count <= 0) return;
    auto &ctx = execution_context(anchor);
    auto k = ctx.kernel(OpenClKernelId::AdvancePositions);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(positions).ptr(sequences).val(sequences ? 1 : 0).val(count).val(value);
    ctx.enqueue(OpenClKernelId::AdvancePositions, round_up(size_t(count), 64), 64);
}

void lookup(TensorView table, const int *ids, TensorView out, float scale,
            TensorView replacement, int replacement_id) {
    auto &ctx = execution_context(table);
    auto k = ctx.kernel(OpenClKernelId::Lookup);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(table.data).val(table.ld()).ptr(ids)
        .ptr(out.data).val(out.ld()).val(dtype_code(out.type))
        .val(out.rows).val(out.cols).val(scale)
        .ptr(replacement.data).val(replacement.data ? 1 : 0).val(replacement_id);
    ctx.enqueue(OpenClKernelId::Lookup, round_up(size_t(out.rows) * out.cols, 256), 256);
}

void rotary_table(TensorView table, int dim, float theta, float factor, int rope_type,
                  float low_wave, float high_wave) {
    auto &ctx = execution_context(table);
    auto k = ctx.kernel(OpenClKernelId::RotaryTable);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(table.data).val(table.ld()).val(dtype_code(table.type))
        .val(table.rows).val(dim).val(theta).val(factor).val(rope_type)
        .val(low_wave).val(high_wave);
    ctx.enqueue(OpenClKernelId::RotaryTable, round_up(size_t(table.rows) * size_t(dim / 2), 256), 256);
}

void linear(const LinearOperand &input, const LinearOperand &weight, TensorView bias,
            TensorView output, Epilogue e, RowScaledView scratch, RowScaledView quantized_output) {
    execution_context(output, {bias, e.residual, e.gate, e.condition, e.raw,
                               scratch.values, scratch.scales,
                               quantized_output.values, quantized_output.scales});
    if (e.bias.data) throw std::invalid_argument("linear already owns its bias");
    e.bias = bias;
    std::visit([&](auto matrix) {
        if constexpr (std::is_same_v<decltype(matrix), TensorView>) {
            const auto *dense = std::get_if<TensorView>(&input);
            if (!dense) throw std::invalid_argument("dense linear requires dense activation");
            ops::matmul(*dense, matrix, output);
        } else {
            matrix.validate();
            RowScaledView act;
            if (const auto *dense = std::get_if<TensorView>(&input)) { quantize_rows(*dense, scratch); act = scratch; }
            else act = std::get<RowScaledView>(input);
            ops::matmul(act, matrix, output);
        }
    }, weight);

    if (quantized_output.values.data || e.residual.data || e.gate.data || e.condition.data || e.raw.data ||
        e.activation != Activation::Identity || e.value_scale != 1.f || e.output_scale != 1.f ||
        e.valid_rows_per_sequence || e.packed || e.condition_sources || e.output_rows)
        throw std::runtime_error("linear epilogue fusion not implemented on OpenCL");
    if (bias.data) ops::bias(output, bias);
}

bool normalized_linear(TensorView, const LinearOperand &, TensorView, TensorView, TensorView,
                       TensorView, TensorView, float, const NormFusion &, Epilogue,
                       const QkvProjectionOutput *, RowScaledView) { return false; }

int ConvGeometry::output_length(int input) const {
    if (input < 1 || input_channels < 1 || output_channels < 1 || kernel < 1 || stride < 1 ||
        padding < 0 || padding_right < -1 || dilation < 1 || groups < 1 ||
        input_channels % groups || output_channels % groups)
        throw std::invalid_argument("invalid convolution geometry");
    int64_t extent = int64_t(dilation) * (kernel - 1);
    int64_t pad = int64_t(padding) + (padding_right < 0 ? padding : padding_right);
    int64_t out = transpose ? int64_t(input - 1) * stride - pad + extent + 1
                            : (int64_t(input) + pad - extent - 1);
    if (!transpose) out = out < 0 ? 0 : out / stride + 1;
    if (out < 1 || out > INT32_MAX) throw std::invalid_argument("convolution output length out of range");
    return int(out);
}

size_t convolution_workspace_bytes(const ConvGeometry &g, int batch, int time) {
    return (g.input_channels / g.groups <= 4) ? 0 : size_t(batch) * time * g.kernel * g.output_channels * sizeof(float);
}

void pointwise(TensorView, TensorView, const Epilogue &) {
    throw std::runtime_error("pointwise epilogue not implemented on OpenCL");
}
TensorShape validate_pointwise_quantize(TensorView x, RowScaledView q, const Epilogue &e, TensorView) {
    q.validate(); return {x.rows * std::max(1, e.input_repeat), x.cols};
}
void pointwise_quantize(TensorView, RowScaledView, const Epilogue &, TensorView, int) {
    throw std::runtime_error("pointwise_quantize not implemented on OpenCL");
}
void convolution_finish(TensorView, TensorView, int, int, const ConvGeometry &, const Epilogue &,
                        const SequenceLayout *, const SequenceLayout *) {
    throw std::runtime_error("general conv1d not implemented on OpenCL");
}
void direct_convolution(TensorView, TensorView, TensorView, int, int, const ConvGeometry &, const Epilogue &,
                        const SequenceLayout *, const SequenceLayout *) {
    throw std::runtime_error("general conv1d not implemented on OpenCL");
}
void convolution(TensorView, TensorView, TensorView, TensorView, int, int, const ConvGeometry &,
                 TensorView, Epilogue, const SequenceLayout *, const SequenceLayout *) {
    throw std::runtime_error("general conv1d not implemented on OpenCL");
}
void layer_norm(TensorView x, TensorView y, TensorView w, TensorView b, float eps, const NormFusion &f) {
    if (f.residual.data || f.gate.data || f.scale.data || f.shift.data || f.projection_bias.data)
        throw std::runtime_error("fused layer_norm with AdaLN not implemented on OpenCL");
    norm(x, w, y, eps, false, b);
}
void layer_norm_quantize(TensorView x, RowScaledView q, TensorView w, TensorView b, float eps,
                         const NormFusion &f, TensorView retained) {
    if (retained.data) { layer_norm(x, retained, w, b, eps, f); quantize_rows(retained, q); return; }
    auto tmp = Tensor({q.values.rows, q.values.cols}, x.type, Device(x.device));
    layer_norm(x, tmp.view(), w, b, eps, f);
    quantize_rows(tmp.view(), q);
}
void multinomial(TensorView, TensorView, TensorView) {
    throw std::runtime_error("multinomial not implemented on OpenCL");
}

} // namespace ops

void audio_embedding(TensorView table, const int *codes, TensorView out, int batch, int branches,
                     int codebooks, int cb, const int *const *code_rows, const int *row_request) {
    auto &ctx = execution_context(table);
    auto k = ctx.kernel(OpenClKernelId::AudioEmbed);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(table.data).val(table.ld()).ptr(codes)
        .ptr(out.data).val(out.ld()).val(dtype_code(out.type))
        .val(batch).val(branches).val(out.cols).val(cb).val(codebooks).val(table.rows / codebooks)
        .ptr(code_rows).val(code_rows ? 1 : 0).ptr(row_request).val(row_request ? 1 : 0);
    ctx.enqueue(OpenClKernelId::AudioEmbed, round_up(size_t(out.rows) * out.cols, 256), 256);
}

void rvq(TensorView e, const int *codes, TensorView out, int batch, int first, int count,
         int codebooks, const int *const *code_rows) {
    auto &ctx = execution_context(e);
    auto k = ctx.kernel(OpenClKernelId::Rvq);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(e.data).ptr(codes).ptr(out.data)
        .val(batch).val(first).val(count).val(out.cols).val(codebooks).val(e.rows / count)
        .ptr(code_rows).val(code_rows ? 1 : 0);
    ctx.enqueue(OpenClKernelId::Rvq, round_up(size_t(batch) * out.cols, 256), 256);
}

void snake(TensorView x, TensorView a, TensorView b, TensorView out) {
    auto &ctx = execution_context(x, {a, b, out});
    auto k = ctx.kernel(OpenClKernelId::Snake);
    const int n = x.rows * x.cols;
    ArgBinder{ctx.memory.cl(), k}.ptr(x.data).ptr(a.data).ptr(b.data).ptr(out.data).val(n).val(x.cols);
    ctx.enqueue(OpenClKernelId::Snake, round_up(size_t(n), 256), 256);
}

void conv_accumulate(TensorView projected, TensorView pending, TensorView bias, TensorView out,
                     int batch, int time, int kernel, int dilation, int stride, bool trans,
                     const int *frames, const ConvHistory *states) {
    auto &ctx = execution_context(projected);
    const int horizon = trans ? (kernel - stride) : (kernel - 1) * dilation;
    const int outtime = time * (trans ? stride : 1);
    const int capacity = outtime + horizon;
    const int n = batch * out.cols * (outtime >= horizon ? capacity : 1);
    auto k = ctx.kernel(OpenClKernelId::ConvAccumulate);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(projected.data).ptr(pending.data).ptr(bias.data).val(bias.data ? 1 : 0).ptr(out.data)
        .val(batch).val(time).val(out.cols).val(kernel).val(dilation).val(stride)
        .val(trans ? 1 : 0).val(horizon).val(capacity)
        .ptr(frames).ptr(states).val(states ? 1 : 0);
    ctx.enqueue(OpenClKernelId::ConvAccumulate, round_up(size_t(n), 256), 256);
}

void depthwise(TensorView x, TensorView hist, TensorView w, TensorView bias, TensorView out,
               int batch, int time, int kernel, const int *frame, const ConvHistory *states) {
    auto &ctx = execution_context(x);
    auto k = ctx.kernel(OpenClKernelId::Depthwise);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).ptr(hist.data).ptr(w.data).ptr(bias.data).val(bias.data ? 1 : 0).ptr(out.data)
        .val(batch).val(time).val(x.cols).val(kernel).ptr(frame).ptr(states).val(states ? 1 : 0);
    ctx.enqueue(OpenClKernelId::Depthwise, round_up(size_t(batch) * x.cols, 256), 256);
}

void pcm(TensorView x, int16_t *out) {
    auto &ctx = execution_context(x);
    auto k = ctx.kernel(OpenClKernelId::Pcm);
    const int n = x.rows * x.cols;
    ArgBinder{ctx.memory.cl(), k}.ptr(x.data).val(x.ld()).val(dtype_code(x.type)).ptr(out).val(n).val(x.cols);
    ctx.enqueue(OpenClKernelId::Pcm, round_up(size_t(n), 256), 256);
}

void encoder_first_conv(TensorView x, TensorView w, TensorView b, TensorView out, int kernel) {
    auto &ctx = execution_context(x);
    auto k = ctx.kernel(OpenClKernelId::EncoderFirstConv);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).ptr(w.data).ptr(b.data).val(b.data ? 1 : 0).ptr(out.data)
        .val(x.rows).val(out.cols).val(kernel);
    ctx.enqueue(OpenClKernelId::EncoderFirstConv, round_up(size_t(x.rows) * out.cols, 256), 256);
}

void encoder_conv_finish(TensorView x, TensorView p, TensorView w, TensorView b, TensorView out,
                         int kernel, int stride, bool replicate, bool elu, TensorView residual, int dilation) {
    auto &ctx = execution_context(x);
    auto k = ctx.kernel(OpenClKernelId::EncoderConvFinish);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).ptr(p.data).ptr(w.data).ptr(b.data).val(b.data ? 1 : 0).ptr(out.data)
        .ptr(residual.data).val(residual.data ? 1 : 0)
        .val(x.rows).val(x.cols).val(out.rows).val(out.cols)
        .val(kernel).val(stride).val(replicate ? 1 : 0).val(elu ? 1 : 0).val(dilation);
    ctx.enqueue(OpenClKernelId::EncoderConvFinish, round_up(size_t(out.rows) * out.cols, 256), 256);
}

void vector_quantize(TensorView x, TensorView scores, TensorView table, TensorView norms,
                     int *codes, int cb, int codebooks, bool subtract, bool expanded) {
    auto &ctx = execution_context(x);
    size_t wg = 256;
    while (wg > ctx.max_wg(OpenClKernelId::VectorQuantize) && wg > 1) wg >>= 1;
    auto k = ctx.kernel(OpenClKernelId::VectorQuantize);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(x.data).val(x.ld()).val(dtype_code(x.type))
        .ptr(scores.data).val(scores.ld())
        .ptr(table.data).val(table.ld())
        .ptr(norms.data).ptr(codes)
        .val(x.rows).val(table.rows).val(table.cols)
        .val(cb).val(codebooks).val(subtract ? 1 : 0).val(expanded ? 1 : 0);
    ctx.enqueue(OpenClKernelId::VectorQuantize, size_t(x.rows) * wg, wg);
}

void sample(TensorView logits, SamplingLayout layout, int *codes, SamplingRng *rng, int batch,
            int branches, int cb, float cfg, float temp, int topk, int *done, float topp,
            float cfg_ref, float cfg_ins, float penalty, int *seen, const SamplingRow *rows) {
    auto &ctx = execution_context(logits);
    if (layout.codebooks < 1 || cb < 0 || cb >= layout.codebooks || layout.entries < 1 ||
        layout.entries > logits.cols || (cb == 0 && (layout.eos < layout.entries || layout.eos >= logits.cols)))
        throw std::invalid_argument("sampling layout exceeds logits capacity");
    const size_t wg = ctx.wg_size(OpenClKernelId::Sample, 256, 64);
    const size_t budget = ctx.dynamic_slm_budget(OpenClKernelId::Sample);
    const int sm_cap = (size_t(logits.cols) * sizeof(float) <= budget) ? logits.cols : 0;
    const size_t slm_bytes = sm_cap ? (size_t(sm_cap) * sizeof(float)) : sizeof(float);
    auto k = ctx.kernel(OpenClKernelId::Sample);
    ArgBinder{ctx.memory.cl(), k}
        .ptr(logits.data).val(dtype_code(logits.type)).val(logits.cols)
        .ptr(codes).ptr(rng)
        .val(batch).val(branches).val(cb).val(cfg).val(temp).val(topk)
        .ptr(done).val(topp).val(cfg_ref).val(cfg_ins).val(penalty)
        .ptr(seen).val(layout.codebooks).val(layout.entries).val(layout.eos)
        .ptr(rows).val(rows ? 1 : 0)
        .val(sm_cap).local(slm_bytes);
    ctx.enqueue(OpenClKernelId::Sample, size_t(batch) * wg, wg);
}

namespace ops {
void initialize_flash_attention() {}
int flash_decode_resident_blocks(int, Type) { return 1; }
void prefill_attention(TensorView, TensorView, TensorView, TensorView, float *, int, int, int, int,
                       int, int, int, int, bool, const SequenceLayout *, int) {
    throw std::runtime_error("flash prefill_attention not used on OpenCL");
}
void dense_attention(TensorView, TensorView, TensorView, TensorView, float *, int, int, int, int,
                     int, bool) {
    throw std::runtime_error("flash dense_attention not used on OpenCL");
}
void decode_attention(TensorView, TensorView, TensorView, TensorView, float *, const int *, int,
                      int, int, int, int, int, int, int, const CacheLayout *, const int *, int,
                      int, float *, float *, int) {
    throw std::runtime_error("flash decode_attention not used on OpenCL");
}
} // namespace ops

} // namespace tts
