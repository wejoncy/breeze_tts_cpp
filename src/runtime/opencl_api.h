#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#define TTS_CL_CALL __stdcall
#else
#include <dlfcn.h>
#define TTS_CL_CALL
#endif

namespace tts::opencl {

using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_bool = cl_uint;
using cl_bitfield = cl_ulong;
using cl_device_type = cl_bitfield;
using cl_platform_info = cl_uint;
using cl_device_info = cl_uint;
using cl_program_info = cl_uint;
using cl_program_build_info = cl_uint;
using cl_event_info = cl_uint;
using cl_kernel_exec_info = cl_uint;
using cl_properties = cl_ulong;
using cl_mem_properties_intel = cl_properties;

using cl_platform_id = struct _cl_platform_id *;
using cl_device_id = struct _cl_device_id *;
using cl_context = struct _cl_context *;
using cl_command_queue = struct _cl_command_queue *;
using cl_program = struct _cl_program *;
using cl_kernel = struct _cl_kernel *;
using cl_event = struct _cl_event *;

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_bool CL_FALSE = 0;
constexpr cl_bool CL_TRUE = 1;
constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1ULL << 2);
constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_device_info CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE = 0x101D;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_CACHE_SIZE = 0x101E;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
constexpr cl_device_info CL_DEVICE_LOCAL_MEM_SIZE = 0x1023;
constexpr cl_device_info CL_DEVICE_NAME = 0x102B;
constexpr cl_device_info CL_DEVICE_VERSION = 0x102F;
constexpr cl_device_info CL_DEVICE_EXTENSIONS = 0x1030;
constexpr cl_device_info CL_DEVICE_SVM_CAPABILITIES = 0x1053;
constexpr cl_bitfield CL_DEVICE_SVM_FINE_GRAIN_BUFFER = (1ULL << 1);
constexpr cl_bitfield CL_DEVICE_SVM_FINE_GRAIN_SYSTEM = (1ULL << 2);
constexpr cl_bitfield CL_MEM_READ_WRITE = (1ULL << 0);
constexpr cl_bitfield CL_MEM_SVM_FINE_GRAIN_BUFFER = (1ULL << 10);
constexpr cl_program_info CL_PROGRAM_BINARY_SIZES = 0x1165;
constexpr cl_program_info CL_PROGRAM_BINARIES = 0x1166;
constexpr cl_program_build_info CL_PROGRAM_BUILD_LOG = 0x1183;
constexpr cl_uint CL_KERNEL_WORK_GROUP_SIZE = 0x11B0;
constexpr cl_uint CL_KERNEL_LOCAL_MEM_SIZE = 0x11B2;
constexpr cl_uint CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE = 0x2034;
constexpr cl_kernel_exec_info CL_KERNEL_EXEC_INFO_SVM_PTRS = 0x11B6;
constexpr cl_kernel_exec_info CL_KERNEL_EXEC_INFO_SVM_FINE_GRAIN_SYSTEM = 0x11B7;
constexpr cl_event_info CL_EVENT_COMMAND_EXECUTION_STATUS = 0x11D3;
constexpr cl_int CL_COMPLETE = 0x0;
constexpr cl_kernel_exec_info CL_KERNEL_EXEC_INFO_INDIRECT_HOST_ACCESS_INTEL = 0x4200;
constexpr cl_kernel_exec_info CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL = 0x4201;
constexpr cl_kernel_exec_info CL_KERNEL_EXEC_INFO_INDIRECT_SHARED_ACCESS_INTEL = 0x4202;

struct Api {
#ifdef _WIN32
    HMODULE library_ = nullptr;
#else
    void *library_ = nullptr;
#endif
    cl_int (TTS_CL_CALL *clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *) = nullptr;
    cl_int (TTS_CL_CALL *clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *) = nullptr;
    cl_int (TTS_CL_CALL *clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void *, size_t *) = nullptr;
    cl_context (TTS_CL_CALL *clCreateContext)(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *) = nullptr;
    cl_int (TTS_CL_CALL *clReleaseContext)(cl_context) = nullptr;
    cl_command_queue (TTS_CL_CALL *clCreateCommandQueueWithProperties)(cl_context, cl_device_id, const cl_properties *, cl_int *) = nullptr;
    cl_int (TTS_CL_CALL *clReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (TTS_CL_CALL *clFlush)(cl_command_queue) = nullptr;
    cl_int (TTS_CL_CALL *clFinish)(cl_command_queue) = nullptr;
    cl_program (TTS_CL_CALL *clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *) = nullptr;
    cl_program (TTS_CL_CALL *clCreateProgramWithBinary)(cl_context, cl_uint, const cl_device_id *, const size_t *, const unsigned char **, cl_int *, cl_int *) = nullptr;
    cl_int (TTS_CL_CALL *clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *) = nullptr;
    cl_int (TTS_CL_CALL *clGetProgramInfo)(cl_program, cl_program_info, size_t, void *, size_t *) = nullptr;
    cl_int (TTS_CL_CALL *clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *) = nullptr;
    cl_int (TTS_CL_CALL *clReleaseProgram)(cl_program) = nullptr;
    cl_kernel (TTS_CL_CALL *clCreateKernel)(cl_program, const char *, cl_int *) = nullptr;
    cl_int (TTS_CL_CALL *clReleaseKernel)(cl_kernel) = nullptr;
    cl_int (TTS_CL_CALL *clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *) = nullptr;
    cl_int (TTS_CL_CALL *clSetKernelExecInfo)(cl_kernel, cl_kernel_exec_info, size_t, const void *) = nullptr;
    cl_int (TTS_CL_CALL *clGetKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_uint, size_t, void *, size_t *) = nullptr;
    cl_int (TTS_CL_CALL *clGetKernelSubGroupInfo)(cl_kernel, cl_device_id, cl_uint, size_t, const void *, size_t, void *, size_t *) = nullptr;
    cl_int (TTS_CL_CALL *clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (TTS_CL_CALL *clEnqueueMarkerWithWaitList)(cl_command_queue, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (TTS_CL_CALL *clWaitForEvents)(cl_uint, const cl_event *) = nullptr;
    cl_int (TTS_CL_CALL *clGetEventInfo)(cl_event, cl_event_info, size_t, void *, size_t *) = nullptr;
    cl_int (TTS_CL_CALL *clReleaseEvent)(cl_event) = nullptr;
    void *(TTS_CL_CALL *clGetExtensionFunctionAddressForPlatform)(cl_platform_id, const char *) = nullptr;

    // Standard OpenCL 2.0/3.0 SVM entry points (AMD / Qualcomm Adreno / Intel)
    void *(TTS_CL_CALL *clSVMAlloc)(cl_context, cl_bitfield, size_t, cl_uint) = nullptr;
    void (TTS_CL_CALL *clSVMFree)(cl_context, void *) = nullptr;
    cl_int (TTS_CL_CALL *clSetKernelArgSVMPointer)(cl_kernel, cl_uint, const void *) = nullptr;
    cl_int (TTS_CL_CALL *clEnqueueSVMMemcpy)(cl_command_queue, cl_bool, void *, const void *, size_t, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (TTS_CL_CALL *clEnqueueSVMMemFill)(cl_command_queue, void *, const void *, size_t, size_t, cl_uint, const cl_event *, cl_event *) = nullptr;

    // Optional Intel USM extension entry points (loaded per platform when supported)
    void *(TTS_CL_CALL *clHostMemAllocINTEL)(cl_context, const cl_mem_properties_intel *, size_t, cl_uint, cl_int *) = nullptr;
    void *(TTS_CL_CALL *clDeviceMemAllocINTEL)(cl_context, cl_device_id, const cl_mem_properties_intel *, size_t, cl_uint, cl_int *) = nullptr;
    cl_int (TTS_CL_CALL *clMemFreeINTEL)(cl_context, void *) = nullptr;
    cl_int (TTS_CL_CALL *clSetKernelArgMemPointerINTEL)(cl_kernel, cl_uint, const void *) = nullptr;
    cl_int (TTS_CL_CALL *clEnqueueMemcpyINTEL)(cl_command_queue, cl_bool, void *, const void *, size_t, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (TTS_CL_CALL *clEnqueueMemFillINTEL)(cl_command_queue, void *, const void *, size_t, size_t, cl_uint, const cl_event *, cl_event *) = nullptr;

    bool has_usm = false;
    bool has_svm = false;

    Api() = default;
    ~Api() { unload(); }
    Api(const Api &) = delete;
    Api &operator=(const Api &) = delete;
    Api(Api &&other) noexcept { *this = std::move(other); }
    Api &operator=(Api &&other) noexcept {
        if (this != &other) {
            unload();
            std::memcpy(this, &other, sizeof(Api));
            other.library_ = nullptr;
        }
        return *this;
    }

    cl_int set_kernel_arg_ptr(cl_kernel k, cl_uint idx, const void *ptr) const {
        if (!ptr) {
            const void *null_p = nullptr;
            return clSetKernelArg(k, idx, sizeof(void *), &null_p);
        }
        return has_usm ? clSetKernelArgMemPointerINTEL(k, idx, ptr)
                       : clSetKernelArgSVMPointer(k, idx, ptr);
    }
    cl_int enqueue_memcpy(cl_command_queue q, cl_bool blocking, void *dst, const void *src, size_t size) const {
        return has_usm ? clEnqueueMemcpyINTEL(q, blocking, dst, src, size, 0, nullptr, nullptr)
                       : clEnqueueSVMMemcpy(q, blocking, dst, src, size, 0, nullptr, nullptr);
    }
    cl_int enqueue_memfill(cl_command_queue q, void *dst, const void *pattern, size_t pat_sz, size_t size) const {
        return has_usm ? clEnqueueMemFillINTEL(q, dst, pattern, pat_sz, size, 0, nullptr, nullptr)
                       : clEnqueueSVMMemFill(q, dst, pattern, pat_sz, size, 0, nullptr, nullptr);
    }

    void load_platform_extensions(cl_platform_id platform, bool prefer_usm) {
        has_svm = (clSVMAlloc && clSVMFree && clSetKernelArgSVMPointer &&
                   clEnqueueSVMMemcpy && clEnqueueSVMMemFill);
        has_usm = false;
        if (prefer_usm && clGetExtensionFunctionAddressForPlatform) {
            auto opt_ext = [&](auto &fn, const char *name) {
                void *p = clGetExtensionFunctionAddressForPlatform(platform, name);
                if (p) fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
            };
            opt_ext(clHostMemAllocINTEL, "clHostMemAllocINTEL");
            opt_ext(clDeviceMemAllocINTEL, "clDeviceMemAllocINTEL");
            opt_ext(clMemFreeINTEL, "clMemFreeINTEL");
            opt_ext(clSetKernelArgMemPointerINTEL, "clSetKernelArgMemPointerINTEL");
            opt_ext(clEnqueueMemcpyINTEL, "clEnqueueMemcpyINTEL");
            opt_ext(clEnqueueMemFillINTEL, "clEnqueueMemFillINTEL");
            has_usm = (clHostMemAllocINTEL && clDeviceMemAllocINTEL &&
                       clMemFreeINTEL && clSetKernelArgMemPointerINTEL &&
                       clEnqueueMemcpyINTEL && clEnqueueMemFillINTEL);
        }
        if (!has_usm && !has_svm)
            throw std::runtime_error("OpenCL device supports neither Intel USM nor OpenCL 2.0+ SVM");
    }

    static Api load() {
        Api a;
#ifdef _WIN32
        a.library_ = LoadLibraryA("OpenCL.dll");
        if (!a.library_) throw std::runtime_error("OpenCL.dll not found");
        auto sym = [&](auto &fn, const char *name) {
            FARPROC p = GetProcAddress(a.library_, name);
            if (!p) throw std::runtime_error(std::string("OpenCL.dll missing symbol: ") + name);
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
        };
        auto opt_sym = [&](auto &fn, const char *name) {
            FARPROC p = GetProcAddress(a.library_, name);
            if (p) fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
        };
#else
        a.library_ = dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!a.library_) a.library_ = dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL);
        if (!a.library_) throw std::runtime_error("libOpenCL.so not found");
        auto sym = [&](auto &fn, const char *name) {
            void *p = dlsym(a.library_, name);
            if (!p) throw std::runtime_error(std::string("libOpenCL missing symbol: ") + name);
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
        };
        auto opt_sym = [&](auto &fn, const char *name) {
            void *p = dlsym(a.library_, name);
            if (p) fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
        };
#endif
        sym(a.clGetPlatformIDs, "clGetPlatformIDs");
        sym(a.clGetDeviceIDs, "clGetDeviceIDs");
        sym(a.clGetDeviceInfo, "clGetDeviceInfo");
        sym(a.clCreateContext, "clCreateContext");
        sym(a.clReleaseContext, "clReleaseContext");
        sym(a.clCreateCommandQueueWithProperties, "clCreateCommandQueueWithProperties");
        sym(a.clReleaseCommandQueue, "clReleaseCommandQueue");
        sym(a.clFlush, "clFlush");
        sym(a.clFinish, "clFinish");
        sym(a.clCreateProgramWithSource, "clCreateProgramWithSource");
        sym(a.clCreateProgramWithBinary, "clCreateProgramWithBinary");
        sym(a.clBuildProgram, "clBuildProgram");
        sym(a.clGetProgramInfo, "clGetProgramInfo");
        sym(a.clGetProgramBuildInfo, "clGetProgramBuildInfo");
        sym(a.clReleaseProgram, "clReleaseProgram");
        sym(a.clCreateKernel, "clCreateKernel");
        sym(a.clReleaseKernel, "clReleaseKernel");
        sym(a.clSetKernelArg, "clSetKernelArg");
        opt_sym(a.clSetKernelExecInfo, "clSetKernelExecInfo");
        sym(a.clGetKernelWorkGroupInfo, "clGetKernelWorkGroupInfo");
        opt_sym(a.clGetKernelSubGroupInfo, "clGetKernelSubGroupInfo");
        sym(a.clEnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
        sym(a.clEnqueueMarkerWithWaitList, "clEnqueueMarkerWithWaitList");
        sym(a.clWaitForEvents, "clWaitForEvents");
        sym(a.clGetEventInfo, "clGetEventInfo");
        sym(a.clReleaseEvent, "clReleaseEvent");
        opt_sym(a.clGetExtensionFunctionAddressForPlatform, "clGetExtensionFunctionAddressForPlatform");
        opt_sym(a.clSVMAlloc, "clSVMAlloc");
        opt_sym(a.clSVMFree, "clSVMFree");
        opt_sym(a.clSetKernelArgSVMPointer, "clSetKernelArgSVMPointer");
        opt_sym(a.clEnqueueSVMMemcpy, "clEnqueueSVMMemcpy");
        opt_sym(a.clEnqueueSVMMemFill, "clEnqueueSVMMemFill");
        return a;
    }

  private:
    void unload() noexcept {
        if (!library_) return;
#ifdef _WIN32
        FreeLibrary(library_);
#else
        dlclose(library_);
#endif
        library_ = nullptr;
    }
};

inline void check_cl(cl_int err, const char *what) {
    if (err != CL_SUCCESS)
        throw std::runtime_error(std::string("OpenCL error ") + std::to_string(err) + " in " + what);
}

} // namespace tts::opencl
