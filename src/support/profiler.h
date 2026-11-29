#pragma once
#if TTS_BACKEND_CUDA
#include <nvtx3/nvToolsExt.h>
#endif

namespace tts {
struct Range {
    explicit Range(const char *name) {
#if TTS_BACKEND_CUDA
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }
    ~Range() {
#if TTS_BACKEND_CUDA
        nvtxRangePop();
#endif
    }
    Range(const Range &) = delete;
    Range &operator=(const Range &) = delete;
};
} // namespace tts
