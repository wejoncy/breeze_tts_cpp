#pragma once
#include "core/tensor.h"
#include "core/allocator.h"
#include "core/buffer.h"
#include "tts/memory_stats.h"
#include "runtime/block_pool.h"
#include "runtime/error.h"
#include "runtime/opencl_api.h"
#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tts {

// Cross-vendor OpenCL 2.0/3.0 GPU DeviceContext (Intel USM or standard OpenCL SVM):
// - Weights packed into 32 MiB contiguous slabs via BlockPool (eliminating driver bucket waste).
// - Runtime memory reserved once in a single pool managed by BlockPool.
// - Host staging/readback backed by pinned USM/SVM with a 256B-aligned async H2D transfer ring.
class DeviceContext final : public BufferAllocator, public std::enable_shared_from_this<DeviceContext> {
  public:
    struct DeviceCaps {
        uint32_t compute_units = 0;
        uint32_t cacheline_bytes = 64;
        size_t cache_bytes = 0;
        size_t max_work_group_size = 256;
        size_t local_mem_bytes = 32768;
        bool has_usm = false;
        bool has_fine_grain_svm = false;
        bool has_system_svm = false;
        bool has_intel_subgroups = false;
        bool has_intel_subgroups_short = false;
        bool has_khr_subgroups = false;
        bool has_dp4a = false;
        bool has_fp16 = false;
        bool opencl_30 = false;
    };

  private:
    opencl::Api cl_{};
    opencl::cl_platform_id platform_ = nullptr;
    opencl::cl_device_id cl_device_ = nullptr;
    opencl::cl_context context_ = nullptr;
    opencl::cl_command_queue queue_ = nullptr;
    size_t device_total_bytes_ = 0;
    DeviceCaps caps_{};

    std::vector<void *> svm_bases_;
    uint64_t svm_bases_version_ = 0;

    void track_svm_base(void *p) {
        if (!cl_.has_usm && p) {
            svm_bases_.push_back(p);
            ++svm_bases_version_;
        }
    }
    void untrack_svm_base(void *p) noexcept {
        if (!cl_.has_usm && p) {
            auto it = std::find(svm_bases_.begin(), svm_bases_.end(), p);
            if (it != svm_bases_.end()) {
                *it = svm_bases_.back();
                svm_bases_.pop_back();
                ++svm_bases_version_;
            }
        }
    }

    void *usm_device_alloc(size_t bytes) {
        const size_t n = Tensor::aligned(std::max<size_t>(bytes, 256));
        if (cl_.has_usm) {
            opencl::cl_int err = opencl::CL_SUCCESS;
            void *p = cl_.clDeviceMemAllocINTEL(context_, cl_device_, nullptr, n, 256, &err);
            if (err != opencl::CL_SUCCESS || !p)
                throw DeviceOutOfMemory("OpenCL device USM allocation failed for " + std::to_string(n) +
                                        " bytes (err=" + std::to_string(err) + ")");
            return p;
        }
        // OpenCL spec requires SVM alignment <= CL_DEVICE_MEM_BASE_ADDR_ALIGN/8; 0 selects max natural alignment.
        void *p = cl_.clSVMAlloc(context_, opencl::CL_MEM_READ_WRITE, n, 0);
        if (!p)
            throw DeviceOutOfMemory("OpenCL device SVM allocation failed for " + std::to_string(n) + " bytes");
        track_svm_base(p);
        return p;
    }
    void *usm_host_alloc(size_t bytes) {
        const size_t n = Tensor::aligned(std::max<size_t>(bytes, 256));
        if (cl_.has_usm) {
            opencl::cl_int err = opencl::CL_SUCCESS;
            void *p = cl_.clHostMemAllocINTEL(context_, nullptr, n, 256, &err);
            if (err != opencl::CL_SUCCESS || !p)
                throw DeviceOutOfMemory("OpenCL host USM allocation failed for " + std::to_string(n) +
                                        " bytes (err=" + std::to_string(err) + ")");
            std::memset(p, 0, n);
            return p;
        }
        opencl::cl_bitfield flags = opencl::CL_MEM_READ_WRITE;
        if (caps_.has_fine_grain_svm) flags |= opencl::CL_MEM_SVM_FINE_GRAIN_BUFFER;
        void *p = cl_.clSVMAlloc(context_, flags, n, 0);
        if (!p)
            throw DeviceOutOfMemory("OpenCL host SVM allocation failed for " + std::to_string(n) + " bytes");
        std::memset(p, 0, n);
        track_svm_base(p);
        return p;
    }
    void usm_free(void *ptr) noexcept {
        if (!ptr || !context_) return;
        if (cl_.has_usm) {
            if (cl_.clMemFreeINTEL) cl_.clMemFreeINTEL(context_, ptr);
        } else {
            untrack_svm_base(ptr);
            if (cl_.clSVMFree) cl_.clSVMFree(context_, ptr);
        }
    }

    class HostPool final : public BufferAllocator {
        DeviceContext &context_;
        void *base_ = nullptr;
        size_t bytes_ = 0;
        std::unique_ptr<BlockPool> blocks_;
        std::unordered_map<void *, size_t> initial_;
      public:
        explicit HostPool(DeviceContext &context) : context_(context) {}
        void reserve(size_t bytes) {
            auto blocks = std::make_unique<BlockPool>(bytes);
            base_ = context_.usm_host_alloc(bytes);
            bytes_ = bytes;
            blocks_ = std::move(blocks);
        }
        void release() {
            if (base_) { context_.usm_free(base_); base_ = nullptr; }
            for (const auto &e : initial_) context_.usm_free(e.first);
            initial_.clear();
            blocks_.reset();
            bytes_ = 0;
        }
        bool ready() const { return bool(blocks_); }
        bool owns(const void *data) const {
            if (base_ && uintptr_t(data) - uintptr_t(base_) < bytes_) return true;
            for (const auto &e : initial_)
                if (uintptr_t(data) - uintptr_t(e.first) < e.second) return true;
            return false;
        }
        std::shared_ptr<BufferAllocator> lifetime() override { return context_.lifetime(); }
        void *allocate(size_t bytes) override {
            const size_t n = Tensor::aligned(std::max<size_t>(bytes, 256));
            if (!blocks_) {
                void *data = context_.usm_host_alloc(n);
                try { initial_.emplace(data, n); } catch (...) { context_.usm_free(data); throw; }
                return data;
            }
            return static_cast<char *>(base_) + blocks_->allocate(n);
        }
        void deallocate(void *data) noexcept override {
            if (!data) return;
            if (initial_.erase(data)) { context_.usm_free(data); return; }
            if (blocks_) blocks_->deallocate(uintptr_t(data) - uintptr_t(base_));
        }
    } host_{*this};

    // Slab-backed weight allocator: packs tensors into large contiguous power-of-2 clDeviceMemAllocINTEL
    // slabs via BlockPool, eliminating Intel WDDM per-allocation bucket rounding (~650 MiB saved!) and
    // letting freed temporary BF16 weights during INT8 quantization be reused immediately.
    struct WeightSlab {
        void *base = nullptr;
        size_t bytes = 0;
        std::unique_ptr<BlockPool> pool;
        bool owns(const void *p) const noexcept { return base && uintptr_t(p) - uintptr_t(base) < bytes; }
    };
    std::vector<WeightSlab> weight_slabs_;

    void *runtime_base_ = nullptr;
    size_t runtime_bytes_ = 0;
    std::unique_ptr<BlockPool> runtime_;
    size_t memory_limit_ = 0, live_bytes_ = 0, peak_bytes_ = 0;
    std::unordered_map<void *, size_t> allocations_;
    bool transfer_ready_ = false;
    void *transfer_base_ = nullptr;
    size_t transfer_bytes_ = 0;
    size_t transfer_used_ = 0;
    size_t transfer_completed_ = 0;

    void *alloc_transfer_slice(size_t bytes) {
        const size_t n = Tensor::aligned(bytes);
        if (!transfer_base_ || n > transfer_bytes_)
            throw std::logic_error("initialized OpenCL host transfer arena exhausted");
        size_t offset = transfer_used_ % transfer_bytes_;
        size_t pad = (n > transfer_bytes_ - offset) ? (transfer_bytes_ - offset) : 0;
        if (n + pad > transfer_bytes_ - (transfer_used_ - transfer_completed_)) {
            sync();
            offset = transfer_used_ % transfer_bytes_;
            pad = (n > transfer_bytes_ - offset) ? (transfer_bytes_ - offset) : 0;
        }
        const size_t pos = (transfer_used_ + pad) % transfer_bytes_;
        transfer_used_ += n + pad;
        return static_cast<char *>(transfer_base_) + pos;
    }

  public:
    const int device;
    std::string device_name;

    explicit DeviceContext(int ordinal, size_t memory_limit = 0)
        : cl_(opencl::Api::load()), memory_limit_(memory_limit), device(ordinal) {
        const char *portable_env = std::getenv("TTS_OPENCL_FORCE_PORTABLE");
        const bool force_portable = portable_env && portable_env[0] == '1';

        opencl::cl_uint nplat = 0;
        opencl::check_cl(cl_.clGetPlatformIDs(0, nullptr, &nplat), "clGetPlatformIDs(count)");
        if (!nplat) throw std::runtime_error("no OpenCL platforms found");
        std::vector<opencl::cl_platform_id> plats(nplat);
        opencl::check_cl(cl_.clGetPlatformIDs(nplat, plats.data(), nullptr), "clGetPlatformIDs");

        struct Candidate { opencl::cl_platform_id plat; opencl::cl_device_id dev; bool usm; opencl::cl_bitfield svm; std::string exts; };
        std::vector<Candidate> gpus;
        for (auto pl : plats) {
            opencl::cl_uint ndev = 0;
            if (cl_.clGetDeviceIDs(pl, opencl::CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != opencl::CL_SUCCESS || !ndev)
                continue;
            std::vector<opencl::cl_device_id> devs(ndev);
            if (cl_.clGetDeviceIDs(pl, opencl::CL_DEVICE_TYPE_GPU, ndev, devs.data(), nullptr) == opencl::CL_SUCCESS) {
                for (auto dv : devs) {
                    size_t esz = 0;
                    cl_.clGetDeviceInfo(dv, opencl::CL_DEVICE_EXTENSIONS, 0, nullptr, &esz);
                    std::string exts(esz, '\0');
                    cl_.clGetDeviceInfo(dv, opencl::CL_DEVICE_EXTENSIONS, esz, exts.data(), nullptr);
                    const bool dev_usm = !force_portable && exts.find("cl_intel_unified_shared_memory") != std::string::npos;
                    opencl::cl_bitfield svm_caps = 0;
                    cl_.clGetDeviceInfo(dv, opencl::CL_DEVICE_SVM_CAPABILITIES, sizeof(svm_caps), &svm_caps, nullptr);
                    const bool dev_svm = (svm_caps != 0) && (cl_.clSVMAlloc != nullptr);
                    if (dev_usm || dev_svm)
                        gpus.push_back({pl, dv, dev_usm, svm_caps, std::move(exts)});
                }
            }
        }
        if (ordinal < 0 || size_t(ordinal) >= gpus.size())
            throw std::runtime_error("OpenCL GPU device ordinal " + std::to_string(ordinal) +
                                     " not found (USM/SVM GPUs available: " + std::to_string(gpus.size()) + ")");
        const auto &sel = gpus[ordinal];
        platform_ = sel.plat;
        cl_device_ = sel.dev;
        cl_.load_platform_extensions(platform_, sel.usm);
        caps_.has_usm = cl_.has_usm;
        caps_.has_fine_grain_svm = (sel.svm & opencl::CL_DEVICE_SVM_FINE_GRAIN_BUFFER) != 0;
        caps_.has_system_svm = (sel.svm & opencl::CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) != 0;

        char name_buf[256]{}, ver_buf[256]{};
        cl_.clGetDeviceInfo(cl_device_, opencl::CL_DEVICE_NAME, sizeof(name_buf), name_buf, nullptr);
        cl_.clGetDeviceInfo(cl_device_, opencl::CL_DEVICE_VERSION, sizeof(ver_buf), ver_buf, nullptr);
        device_name = name_buf;
        caps_.opencl_30 = std::string(ver_buf).find("OpenCL 3.") != std::string::npos;
        caps_.has_fp16 = sel.exts.find("cl_khr_fp16") != std::string::npos;
        caps_.has_intel_subgroups = !force_portable && (sel.exts.find("cl_intel_subgroups") != std::string::npos);
        caps_.has_intel_subgroups_short = !force_portable && (sel.exts.find("cl_intel_subgroups_short") != std::string::npos);
        caps_.has_khr_subgroups = (sel.exts.find("cl_khr_subgroups") != std::string::npos) || caps_.opencl_30;
        caps_.has_dp4a = (sel.exts.find("cl_khr_integer_dot_product") != std::string::npos);

        opencl::cl_ulong gmem = 0, lmem = 0, csz = 0;
        opencl::cl_uint clsz = 0;
        cl_.clGetDeviceInfo(cl_device_, opencl::CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, nullptr);
        device_total_bytes_ = size_t(gmem);
        if (cl_.clGetDeviceInfo(cl_device_, opencl::CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, nullptr) == opencl::CL_SUCCESS && lmem > 0)
            caps_.local_mem_bytes = size_t(lmem);
        if (cl_.clGetDeviceInfo(cl_device_, opencl::CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, sizeof(csz), &csz, nullptr) == opencl::CL_SUCCESS)
            caps_.cache_bytes = size_t(csz);
        if (cl_.clGetDeviceInfo(cl_device_, opencl::CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE, sizeof(clsz), &clsz, nullptr) == opencl::CL_SUCCESS && clsz > 0)
            caps_.cacheline_bytes = clsz;
        size_t max_wg = 0;
        if (cl_.clGetDeviceInfo(cl_device_, opencl::CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr) == opencl::CL_SUCCESS && max_wg > 0)
            caps_.max_work_group_size = max_wg;
        cl_.clGetDeviceInfo(cl_device_, opencl::CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(caps_.compute_units), &caps_.compute_units, nullptr);

        opencl::cl_int err = opencl::CL_SUCCESS;
        context_ = cl_.clCreateContext(nullptr, 1, &cl_device_, nullptr, nullptr, &err);
        opencl::check_cl(err, "clCreateContext");
        queue_ = cl_.clCreateCommandQueueWithProperties(context_, cl_device_, nullptr, &err);
        opencl::check_cl(err, "clCreateCommandQueueWithProperties");
    }

    const DeviceCaps &caps() const noexcept { return caps_; }

    const std::vector<void *> &svm_bases() const noexcept { return svm_bases_; }
    uint64_t svm_bases_version() const noexcept { return svm_bases_version_; }

    ~DeviceContext() {
        if (queue_) cl_.clFinish(queue_);
        host_.release();
        if (transfer_base_) { usm_free(transfer_base_); transfer_base_ = nullptr; }
        transfer_bytes_ = 0;
        runtime_.reset();
        if (runtime_base_) { usm_free(runtime_base_); runtime_base_ = nullptr; }
        runtime_bytes_ = 0;
        for (auto &s : weight_slabs_) { s.pool.reset(); usm_free(s.base); }
        weight_slabs_.clear();
        for (auto &e : allocations_) usm_free(e.first);
        allocations_.clear();
        if (queue_) cl_.clReleaseCommandQueue(queue_);
        if (context_) cl_.clReleaseContext(context_);
    }
    DeviceContext(const DeviceContext &) = delete;
    DeviceContext &operator=(const DeviceContext &) = delete;

    const opencl::Api &cl() const noexcept { return cl_; }
    opencl::cl_platform_id cl_platform() const noexcept { return platform_; }
    opencl::cl_device_id cl_device() const noexcept { return cl_device_; }
    opencl::cl_context cl_ctx() const noexcept { return context_; }
    opencl::cl_command_queue cl_queue() const noexcept { return queue_; }

    int device_ordinal() const override { return device; }
    std::shared_ptr<BufferAllocator> lifetime() override { return weak_from_this().lock(); }
    BufferAllocator &host_allocator() { return host_; }
    bool has_host_tensor_backing() const { return host_.ready(); }
    void seal_weights() {
        for (auto it = weight_slabs_.begin(); it != weight_slabs_.end();) {
            if (it->pool && it->pool->available() == it->bytes) {
                live_bytes_ -= it->bytes;
                usm_free(it->base);
                it = weight_slabs_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void reserve_transfers(size_t bytes, size_t readback_bytes = 0) {
        if (!bytes || transfer_ready_)
            throw std::logic_error("invalid host transfer reservation");
        const size_t staging = Tensor::aligned(bytes);
        transfer_base_ = usm_host_alloc(staging);
        transfer_bytes_ = staging;
        transfer_used_ = 0;
        transfer_completed_ = 0;
        host_.reserve(staging + Tensor::aligned(readback_bytes));
        transfer_ready_ = true;
    }
    bool has_transfer_backing() const { return transfer_ready_; }

    opencl::cl_event record_event() const {
        opencl::cl_event ev = nullptr;
        opencl::check_cl(cl_.clEnqueueMarkerWithWaitList(queue_, 0, nullptr, &ev), "clEnqueueMarkerWithWaitList");
        opencl::check_cl(cl_.clFlush(queue_), "clFlush");
        return ev;
    }
    bool query_event(opencl::cl_event ev) const {
        if (!ev) return true;
        opencl::cl_int status = -1;
        opencl::check_cl(cl_.clGetEventInfo(ev, opencl::CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr), "clGetEventInfo");
        if (status < 0) throw DeviceError("OpenCL asynchronous execution failed with status " + std::to_string(status));
        return status == opencl::CL_COMPLETE;
    }
    void wait_event(opencl::cl_event ev) const {
        if (ev) opencl::check_cl(cl_.clWaitForEvents(1, &ev), "clWaitForEvents");
    }
    void release_event(opencl::cl_event &ev) const noexcept {
        if (ev) { cl_.clReleaseEvent(ev); ev = nullptr; }
    }

    void copy(TensorView source, TensorView destination, bool non_blocking, bool = false) {
        if (source.type != destination.type ||
            source.rows != destination.rows || source.cols != destination.cols ||
            (source.device >= 0 && source.device != device) ||
            (destination.device >= 0 && destination.device != device))
            throw std::invalid_argument("tensor transfer requires matching storage on the initialized device");
        if (!source.size()) return;
        if (!source.data || !destination.data) throw std::invalid_argument("tensor transfer has no storage");

        const size_t elem = bytes(source.type);
        const size_t row_bytes = size_t(source.cols) * elem;
        const size_t src_pitch = size_t(source.ld()) * elem;
        const size_t dst_pitch = size_t(destination.ld()) * elem;
        const bool dense_both = source.dense() && destination.dense();
        const size_t total_bytes = source.size();

        auto enqueue_2d = [&](const void *s, size_t sp, void *d, size_t dp, bool dense, opencl::cl_bool blocking) {
            if (dense) {
                opencl::check_cl(cl_.enqueue_memcpy(queue_, blocking, d, s, total_bytes), "enqueue_memcpy");
            } else {
                for (int r = 0; r < source.rows; ++r) {
                    const opencl::cl_bool blk = (blocking && r + 1 == source.rows) ? opencl::CL_TRUE : opencl::CL_FALSE;
                    opencl::check_cl(cl_.enqueue_memcpy(queue_, blk,
                        static_cast<char *>(d) + size_t(r) * dp,
                        static_cast<const char *>(s) + size_t(r) * sp, row_bytes), "enqueue_memcpy(2D)");
                }
            }
        };

        if (!non_blocking) {
            enqueue_2d(source.data, src_pitch, destination.data, dst_pitch, dense_both, opencl::CL_TRUE);
            return;
        }
        // Snapshot every async H2D into a 256B-aligned transfer-ring slot so back-to-back host writes
        // to adjacent offsets (e.g. PagedKVCache host_tables_) never share cache lines with in-flight DMA.
        if (source.device < 0 && destination.device >= 0) {
            if (transfer_base_ && Tensor::aligned(total_bytes) <= transfer_bytes_) {
                void *ring_ptr = alloc_transfer_slice(total_bytes);
                if (source.dense()) std::memcpy(ring_ptr, source.data, total_bytes);
                else for (int r = 0; r < source.rows; ++r)
                    std::memcpy(static_cast<char *>(ring_ptr) + size_t(r) * row_bytes,
                                static_cast<const char *>(source.data) + size_t(r) * src_pitch, row_bytes);
                enqueue_2d(ring_ptr, row_bytes, destination.data, dst_pitch, destination.dense(), opencl::CL_FALSE);
                return;
            }
            enqueue_2d(source.data, src_pitch, destination.data, dst_pitch, dense_both, opencl::CL_TRUE);
            return;
        }
        enqueue_2d(source.data, src_pitch, destination.data, dst_pitch, dense_both, opencl::CL_FALSE);
    }

    void copy_after_compute() const {}
    void zero(const Buffer &buffer) {
        if (buffer.data() && buffer.size()) {
            const uint8_t z = 0;
            opencl::check_cl(cl_.enqueue_memfill(queue_, buffer.data(), &z, 1, buffer.size()), "enqueue_memfill");
        }
    }
    void upload(void *dst, const void *src, size_t n) {
        if (n) opencl::check_cl(cl_.enqueue_memcpy(queue_, opencl::CL_TRUE, dst, src, n), "upload");
    }
    void download(void *dst, const void *src, size_t n) {
        if (n) opencl::check_cl(cl_.enqueue_memcpy(queue_, opencl::CL_TRUE, dst, src, n), "download");
    }

    void reserve_runtime(size_t size) {
        if (runtime_) return;
        size = Tensor::aligned(size);
        auto blocks = std::make_unique<BlockPool>(size);
        if (memory_limit_ && size > memory_limit_ - live_bytes_)
            throw DeviceOutOfMemory("engine memory budget exceeded");
        void *base = usm_device_alloc(size);
        const uint8_t z = 0;
        opencl::check_cl(cl_.enqueue_memfill(queue_, base, &z, 1, size), "zero runtime pool");
        opencl::check_cl(cl_.clFinish(queue_), "finish runtime pool zero");
        runtime_base_ = base;
        runtime_bytes_ = size;
        live_bytes_ += size;
        peak_bytes_ = std::max(peak_bytes_, live_bytes_);
        runtime_ = std::move(blocks);
    }

    void *allocate(size_t size) override {
        if (!size) return nullptr;
        const size_t aligned_size = Tensor::aligned(size);
        if (runtime_) {
            try {
                return static_cast<char *>(runtime_base_) + runtime_->allocate(aligned_size);
            } catch (const std::bad_alloc &) {
                throw DeviceOutOfMemory("initialized OpenCL runtime pool exhausted: needs " +
                                        std::to_string(size) + " bytes, largest free region " +
                                        std::to_string(runtime_->largest()) + " bytes");
            }
        }
        // Pack weight/startup tensors tightly into 32 MiB contiguous USM slabs (zero WDDM bucket waste, minimal tail slack).
        constexpr size_t kSlabBytes = size_t(32) << 20;
        if (aligned_size <= kSlabBytes) {
            for (auto &s : weight_slabs_) {
                if (s.pool && s.pool->largest() >= aligned_size)
                    return static_cast<char *>(s.base) + s.pool->allocate(aligned_size);
            }
            if (memory_limit_ && kSlabBytes > memory_limit_ - live_bytes_)
                throw DeviceOutOfMemory("engine memory budget exceeded");
            WeightSlab slab;
            slab.pool = std::make_unique<BlockPool>(kSlabBytes);
            slab.base = usm_device_alloc(kSlabBytes);
            slab.bytes = kSlabBytes;
            live_bytes_ += kSlabBytes;
            peak_bytes_ = std::max(peak_bytes_, live_bytes_);
            void *ptr = static_cast<char *>(slab.base) + slab.pool->allocate(aligned_size);
            weight_slabs_.push_back(std::move(slab));
            return ptr;
        }
        if (memory_limit_ && aligned_size > memory_limit_ - live_bytes_)
            throw DeviceOutOfMemory("engine memory budget exceeded");
        void *data = usm_device_alloc(aligned_size);
        try { allocations_.emplace(data, aligned_size); } catch (...) { usm_free(data); throw; }
        live_bytes_ += aligned_size;
        peak_bytes_ = std::max(peak_bytes_, live_bytes_);
        return data;
    }

    void deallocate(void *data) noexcept override {
        if (!data) return;
        const auto offset = uintptr_t(data) - uintptr_t(runtime_base_);
        if (runtime_ && offset < runtime_bytes_) {
            runtime_->deallocate(size_t(offset));
            return;
        }
        for (auto &s : weight_slabs_) {
            if (s.owns(data)) {
                s.pool->deallocate(size_t(uintptr_t(data) - uintptr_t(s.base)));
                return;
            }
        }
        auto it = allocations_.find(data);
        if (it == allocations_.end()) std::terminate();
        live_bytes_ -= it->second;
        allocations_.erase(it);
        usm_free(data);
    }

    void sync() {
        if (queue_) opencl::check_cl(cl_.clFinish(queue_), "clFinish");
        transfer_completed_ = transfer_used_;
    }
    size_t transfer_checkpoint() const noexcept { return transfer_used_; }
    void complete_transfers(size_t checkpoint) {
        if (checkpoint > transfer_completed_) transfer_completed_ = checkpoint;
    }
    void complete_transfers() noexcept { transfer_completed_ = transfer_used_; }
    bool runtime_reserved() const noexcept { return bool(runtime_); }
    void trim() {}
    MemoryStats stats() const {
        MemoryStats s{};
        size_t slab_free = 0;
        for (const auto &sl : weight_slabs_) if (sl.pool) slab_free += sl.pool->available();
        const size_t runtime_free = runtime_ ? runtime_->available() : 0;
        s.used_bytes = live_bytes_ - slab_free - runtime_free;
        s.reserved_bytes = live_bytes_;
        s.peak_used_bytes = std::max(peak_bytes_ - runtime_bytes_, s.used_bytes);
        s.peak_reserved_bytes = peak_bytes_;
        return s;
    }
    size_t available_bytes() const {
        if (runtime_) return runtime_->available();
        const size_t avail = device_total_bytes_ > live_bytes_ ? (device_total_bytes_ - live_bytes_) : 0;
        return memory_limit_ ? std::min(avail, memory_limit_ - live_bytes_) : avail;
    }
    size_t largest_available_bytes() const { return runtime_ ? runtime_->largest() : available_bytes(); }
    size_t runtime_capacity_bytes() const { return runtime_bytes_; }
    bool owns_runtime(const void *data) const {
        return runtime_ && uintptr_t(data) - uintptr_t(runtime_base_) < runtime_bytes_;
    }
    bool can_allocate(std::initializer_list<size_t> sizes) const {
        if (!runtime_) throw std::logic_error("runtime pool has not been initialized");
        auto planned = *runtime_;
        try {
            for (auto sz : sizes) if (sz) planned.allocate(Tensor::aligned(sz));
            return true;
        } catch (const std::bad_alloc &) {
            return false;
        }
    }
};

class DeviceArena : public ScratchAllocator {
    DeviceContext &memory_;
    Buffer storage_;
    size_t used_ = 0;
  public:
    explicit DeviceArena(DeviceContext &memory, size_t capacity = 0) : memory_(memory) { reserve(capacity); }
    DeviceArena(const DeviceArena &) = delete;
    int device_ordinal() const override { return memory_.device; }
    void reserve(size_t n) {
        if (n <= capacity()) return;
        if (used_) throw std::logic_error("cannot grow an active device arena");
        storage_ = Buffer();
        Tensor::Scope allocation(memory_);
        storage_ = Buffer(Tensor::aligned(n));
    }
    void *allocate(size_t size) override {
        size_t n = Tensor::aligned(size);
        if (n > capacity() - used_) throw std::runtime_error("reserved OpenCL device workspace exhausted");
        auto *base = static_cast<char *>(storage_.data());
        void *p = base ? base + used_ : nullptr;
        used_ += n;
        return p;
    }
    void reset() { used_ = 0; }
    size_t position() const noexcept override { return used_; }
    void rewind(size_t position) noexcept override {
        if (position > used_) std::terminate();
        used_ = position;
    }
    size_t capacity() const { return storage_.size(); }
};

} // namespace tts
