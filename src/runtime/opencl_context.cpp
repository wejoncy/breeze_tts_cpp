#include "runtime/opencl_context.h"
#include "ops/opencl/execution_context.h"
#include "support/log.h"
#include "runtime/memory_log.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace tts {
namespace {

const char *kBasicKernels =
#include "ops/opencl/kernels_basic.cl.inc"
;
const char *kAttnSampleKernels =
#include "ops/opencl/kernels_attn_sample.cl.inc"
;

uint64_t fnv1a_str(const std::string &s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 10995981039346656037ULL; }
    return h;
}

std::string opencl_cache_dir() {
    if (const char *env = std::getenv("TTS_OPENCL_CACHE_DIR"))
        if (*env) return env;
    std::error_code ec;
    auto tmp = std::filesystem::temp_directory_path(ec);
    if (!ec && !tmp.empty()) return (tmp / "tts_cpp_opencl_cache").string();
    return {};
}

opencl::cl_program build_or_load_program(DeviceContext &mem, const std::string &source, const std::string &opts) {
    const auto &cl = mem.cl();
    auto dev = mem.cl_device();
    auto ctx = mem.cl_ctx();

    char dev_ver[256]{};
    cl.clGetDeviceInfo(dev, opencl::CL_DEVICE_VERSION, sizeof(dev_ver), dev_ver, nullptr);
    const uint64_t key = fnv1a_str(mem.device_name + "|" + dev_ver + "|" + opts + "|" + source);
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << key << ".clbin";
    const std::string dir = opencl_cache_dir();
    const auto bin_path = dir.empty() ? std::filesystem::path{} : (std::filesystem::path(dir) / oss.str());

    opencl::cl_int err = opencl::CL_SUCCESS;
    std::error_code ec;
    if (!bin_path.empty() && std::filesystem::exists(bin_path, ec)) {
        std::ifstream in(bin_path, std::ios::binary | std::ios::ate);
        if (in) {
            const size_t sz = size_t(in.tellg());
            in.seekg(0);
            std::vector<unsigned char> bin(sz);
            if (in.read(reinterpret_cast<char *>(bin.data()), std::streamsize(sz))) {
                const unsigned char *bptr = bin.data();
                opencl::cl_int bstat = 0;
                opencl::cl_program prog = cl.clCreateProgramWithBinary(ctx, 1, &dev, &sz, &bptr, &bstat, &err);
                if (err == opencl::CL_SUCCESS && bstat == opencl::CL_SUCCESS && prog) {
                    if (cl.clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr) == opencl::CL_SUCCESS) {
                        TTS_LOG(TTS_LOG_INFO, "opencl.init", "loaded cached OpenCL kernel binary ({:.1f} KiB)", sz / 1024.0);
                        return prog;
                    }
                    cl.clReleaseProgram(prog);
                }
            }
        }
    }

    const char *src_ptr = source.c_str();
    const size_t src_len = source.size();
    opencl::cl_program prog = cl.clCreateProgramWithSource(ctx, 1, &src_ptr, &src_len, &err);
    opencl::check_cl(err, "clCreateProgramWithSource");
    err = cl.clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr);
    if (err != opencl::CL_SUCCESS) {
        size_t log_sz = 0;
        cl.clGetProgramBuildInfo(prog, dev, opencl::CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz, '\0');
        cl.clGetProgramBuildInfo(prog, dev, opencl::CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        cl.clReleaseProgram(prog);
        throw std::runtime_error("OpenCL program build failed (" + std::to_string(err) + "):\n" + log);
    }

    if (!bin_path.empty()) {
        size_t bsz = 0;
        if (cl.clGetProgramInfo(prog, opencl::CL_PROGRAM_BINARY_SIZES, sizeof(bsz), &bsz, nullptr) == opencl::CL_SUCCESS && bsz > 0) {
            std::vector<unsigned char> bin(bsz);
            unsigned char *bptr = bin.data();
            if (cl.clGetProgramInfo(prog, opencl::CL_PROGRAM_BINARIES, sizeof(bptr), &bptr, nullptr) == opencl::CL_SUCCESS) {
                std::filesystem::create_directories(dir, ec);
                auto tmp_path = bin_path;
                tmp_path += ".tmp";
                {
                    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
                    if (out) out.write(reinterpret_cast<const char *>(bin.data()), std::streamsize(bsz));
                }
                std::filesystem::rename(tmp_path, bin_path, ec);
                if (ec) std::filesystem::remove(tmp_path, ec);
            }
        }
    }
    TTS_LOG(TTS_LOG_INFO, "opencl.init", "compiled OpenCL kernel library for \"{}\"", mem.device_name);
    return prog;
}

const char *const kKernelNames[size_t(OpenClKernelId::Count)] = {
    "quant_matmul_i8_gemv",
    "quant_matmul_i8_gemm",
    "matmul_dense_gemv",
    "matmul_dense_gemm",
    "quantize_rows_i8_kernel",
    "quantized_norm_kernel",
    "quantized_gated_kernel",
    "norm_kernel",
    "residual_norm_kernel",
    "add_kernel",
    "bias_kernel",
    "activation_kernel",
    "gated_activation_kernel",
    "lookup_kernel",
    "rotary_table_kernel",
    "audio_embed_kernel",
    "rvq_kernel",
    "snake_kernel",
    "advance_positions_kernel",
    "conv_accumulate_kernel",
    "depthwise_kernel",
    "pcm_kernel",
    "encoder_first_conv_kernel",
    "encoder_conv_finish_kernel",
    "vector_quantize_kernel",
    "write_qkv_kernel",
    "attention_kernel",
    "sample_kernel",
};

} // namespace

size_t log_device_memory(const DeviceContext &memory, const char *phase) {
    const auto s = memory.stats();
    const size_t avail = memory.available_bytes();
    TTS_LOG(TTS_LOG_INFO, "engine.memory",
            "phase={} device={} opencl_avail={:.0f} MiB pool_used={:.0f} MiB pool_reserved={:.0f} MiB pool_peak_reserved={:.0f} MiB",
            phase, memory.device, avail / (1024.0 * 1024.0), s.used_bytes / (1024.0 * 1024.0),
            s.reserved_bytes / (1024.0 * 1024.0), s.peak_reserved_bytes / (1024.0 * 1024.0));
    return avail;
}

OpenClContext::OpenClContext(int device_ordinal, Quantization q, size_t memory_limit)
    : storage(std::make_shared<DeviceContext>(device_ordinal, memory_limit)),
      memory(*storage),
      device(device_ordinal),
      quantization(q) {
    log_device_memory(memory, "OpenCL GPU context ready");
    const auto &caps = memory.caps();
    const std::string full_src = std::string(kBasicKernels) + "\n" + kAttnSampleKernels;
    std::string opts = caps.opencl_30 ? "-cl-std=CL3.0 -cl-mad-enable" : "-cl-std=CL2.0 -cl-mad-enable";
    if (caps.has_fp16) opts += " -DTTS_CL_HAS_FP16=1";
    if (caps.has_intel_subgroups) opts += " -DTTS_CL_HAS_INTEL_SG=1";
    if (caps.has_intel_subgroups_short) opts += " -DTTS_CL_HAS_INTEL_SG_SHORT=1";
    if (caps.has_khr_subgroups) opts += " -DTTS_CL_HAS_KHR_SG=1";
    if (caps.has_dp4a) opts += " -DTTS_CL_HAS_DP4A=1";
    program = build_or_load_program(memory, full_src, opts);

    // Pre-instantiate every kernel once with indirect USM/SVM pointer access enabled.
    const auto &cl = memory.cl();
    const opencl::cl_bool enable = opencl::CL_TRUE;
    for (size_t i = 0; i < size_t(OpenClKernelId::Count); ++i) {
        opencl::cl_int err = opencl::CL_SUCCESS;
        opencl::cl_kernel k = cl.clCreateKernel(program, kKernelNames[i], &err);
        opencl::check_cl(err, kKernelNames[i]);
        if (cl.clSetKernelExecInfo) {
            if (caps.has_usm) {
                cl.clSetKernelExecInfo(k, opencl::CL_KERNEL_EXEC_INFO_INDIRECT_HOST_ACCESS_INTEL, sizeof(enable), &enable);
                cl.clSetKernelExecInfo(k, opencl::CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL, sizeof(enable), &enable);
                cl.clSetKernelExecInfo(k, opencl::CL_KERNEL_EXEC_INFO_INDIRECT_SHARED_ACCESS_INTEL, sizeof(enable), &enable);
            } else if (caps.has_system_svm) {
                cl.clSetKernelExecInfo(k, opencl::CL_KERNEL_EXEC_INFO_SVM_FINE_GRAIN_SYSTEM, sizeof(enable), &enable);
            }
        }
        kernel_table[i] = k;
    }

    // Query exact per-kernel max work-group size, static local memory, and hardware subgroup width across all vendors.
    for (size_t i = 0; i < size_t(OpenClKernelId::Count); ++i) {
        size_t kwg = caps.max_work_group_size;
        if (cl.clGetKernelWorkGroupInfo(kernel_table[i], memory.cl_device(),
                                        opencl::CL_KERNEL_WORK_GROUP_SIZE,
                                        sizeof(kwg), &kwg, nullptr) != opencl::CL_SUCCESS || kwg == 0)
            kwg = caps.max_work_group_size;
        kernel_max_wg[i] = kwg;

        opencl::cl_ulong kslm = 0;
        if (cl.clGetKernelWorkGroupInfo(kernel_table[i], memory.cl_device(),
                                        opencl::CL_KERNEL_LOCAL_MEM_SIZE,
                                        sizeof(kslm), &kslm, nullptr) == opencl::CL_SUCCESS)
            kernel_static_slm[i] = size_t(kslm);

        size_t sgsz = 16;
        if (cl.clGetKernelSubGroupInfo) {
            const size_t probe_lws = std::min<size_t>(128, kwg);
            size_t nsg_cnt = 0;
            if (cl.clGetKernelSubGroupInfo(kernel_table[i], memory.cl_device(),
                                           opencl::CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE,
                                           sizeof(probe_lws), &probe_lws, sizeof(nsg_cnt), &nsg_cnt, nullptr) == opencl::CL_SUCCESS &&
                nsg_cnt >= 1 && nsg_cnt <= probe_lws && (probe_lws % nsg_cnt) == 0) {
                sgsz = probe_lws / nsg_cnt;
            }
        }
        kernel_sg_size[i] = sgsz;
    }

    TTS_LOG(TTS_LOG_INFO, "engine.init",
            "backend=opencl device={} name=\"{}\" mem={} sg={} max_wg={} lmem_kb={} cache_kb={} dp4a={} compute_units={} quantization={}",
            device, memory.device_name, caps.has_usm ? "usm" : "svm",
            kernel_sg_size[size_t(OpenClKernelId::QuantMatmulI8Gemv)], caps.max_work_group_size,
            caps.local_mem_bytes / 1024, caps.cache_bytes / 1024,
            caps.has_dp4a ? "on" : "emulated", caps.compute_units, quantization_name(q));
}

void OpenClContext::sync_svm_exec_info(OpenClKernelId id) {
    const auto &caps = memory.caps();
    if (caps.has_usm || caps.has_system_svm) return;
    const uint64_t ver = memory.svm_bases_version();
    if (svm_exec_ver[size_t(id)] == ver) return;
    const auto &bases = memory.svm_bases();
    if (!bases.empty() && memory.cl().clSetKernelExecInfo) {
        opencl::check_cl(memory.cl().clSetKernelExecInfo(
            kernel_table[size_t(id)], opencl::CL_KERNEL_EXEC_INFO_SVM_PTRS,
            bases.size() * sizeof(void *), bases.data()), "clSetKernelExecInfo(SVM_PTRS)");
    }
    svm_exec_ver[size_t(id)] = ver;
}

OpenClContext::~OpenClContext() {
    release_execution(*this);
    try { memory.sync(); } catch (...) {}
    const auto &cl = memory.cl();
    for (auto &k : kernel_table) if (k) { cl.clReleaseKernel(k); k = nullptr; }
    if (program) { cl.clReleaseProgram(program); program = nullptr; }
}

void OpenClContext::enqueue(OpenClKernelId id, size_t global_x, size_t local_x) {
    if (!global_x) return;
    sync_svm_exec_info(id);
    opencl::check_cl(memory.cl().clEnqueueNDRangeKernel(
        memory.cl_queue(), kernel_table[size_t(id)], 1, nullptr, &global_x, local_x ? &local_x : nullptr, 0, nullptr, nullptr),
        "clEnqueueNDRangeKernel(1D)");
}

void OpenClContext::enqueue_2d(OpenClKernelId id, size_t gx, size_t gy, size_t lx, size_t ly) {
    if (!gx || !gy) return;
    sync_svm_exec_info(id);
    const size_t g[2] = {gx, gy}, l[2] = {lx, ly};
    opencl::check_cl(memory.cl().clEnqueueNDRangeKernel(
        memory.cl_queue(), kernel_table[size_t(id)], 2, nullptr, g, (lx && ly) ? l : nullptr, 0, nullptr, nullptr),
        "clEnqueueNDRangeKernel(2D)");
}

} // namespace tts
