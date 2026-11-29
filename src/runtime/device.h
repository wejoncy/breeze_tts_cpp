#pragma once
// Runtime code consumes the active device storage backend.
#if TTS_BACKEND_CUDA
#include "ops/cuda/tensor_allocator.h"
#elif TTS_BACKEND_OPENCL
#include "ops/opencl/tensor_allocator.h"
#endif
