cmake_minimum_required(VERSION 3.28)
set(TTS_BACKEND "CUDA" CACHE STRING "Execution backend (CUDA or OPENCL)")
set_property(CACHE TTS_BACKEND PROPERTY STRINGS CUDA OPENCL)
string(TOUPPER "${TTS_BACKEND}" TTS_BACKEND_UPPER)
if(TTS_BACKEND_UPPER STREQUAL "CUDA")
  set(TTS_USE_CUDA ON)
  set(TTS_USE_OPENCL OFF)
elseif(TTS_BACKEND_UPPER STREQUAL "OPENCL")
  set(TTS_USE_CUDA OFF)
  set(TTS_USE_OPENCL ON)
else()
  message(FATAL_ERROR "Unsupported TTS_BACKEND='${TTS_BACKEND}'. Expected CUDA or OPENCL.")
endif()
if(TTS_USE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures (native detects the local GPU)")
  endif()
  project(tts_cpp VERSION 0.1.0 LANGUAGES C CXX CUDA)
  set(CMAKE_CUDA_STANDARD 17)
else()
  project(tts_cpp VERSION 0.1.0 LANGUAGES C CXX)
endif()
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
include(cmake/Platform.cmake)
if(TTS_USE_CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()
find_package(Threads REQUIRED)
option(TTS_ENABLE_GPT_SOVITS "Build GPT-SoVITS models and linguistic dependencies" ${TTS_USE_CUDA})
if(TTS_USE_OPENCL AND TTS_ENABLE_GPT_SOVITS)
  message(FATAL_ERROR "TTS_ENABLE_GPT_SOVITS=ON is not supported with TTS_BACKEND=OPENCL.")
endif()
include(cmake/Dependencies.cmake)
corrosion_import_crate(MANIFEST_PATH tokenizer/Cargo.toml LOCKED)
if(TTS_USE_CUDA)
  corrosion_set_features(tts_hf_tokenizer FEATURES yue2)
endif()
add_library(tts SHARED
  bindings/c_api.cpp
  src/ops/tensor.cpp
  src/runtime/inference_metrics.cpp
  src/layers/convolution.cpp
  src/layers/linear.cpp
  src/execution/model_registry.cpp
  src/execution/model_factories/breeze.cpp
  src/execution/model_runtime.cpp
  src/execution/input_staging.cpp
  src/execution/input_packing.cpp
  src/execution/model_runner.cpp
  src/inputs/token_inputs.cpp
  src/engine/engine.cpp
  src/engine/request_scheduler.cpp
  src/io/audio_io.cpp
  src/io/audio_speed.cpp
  src/io/mapped_file.cpp
  src/io/model_loader.cpp
  src/io/weights.cpp
  src/io/safetensors.cpp
  src/models/mimi/encoder.cpp
  src/models/mimi/decoder.cpp
  src/models/breeze/model.cpp
  src/models/breeze/model_config.cpp
  src/support/log.cpp
)
set(TTS_HAVE_CUFFT OFF)
set(TTS_HAVE_RELATIVE_ATTENTION OFF)
set(TTS_HAVE_PRONUNCIATION OFF)
if(TTS_ENABLE_GPT_SOVITS)
  include(cmake/GptSovits.cmake)
endif()
target_compile_definitions(tts PRIVATE
  TTS_BACKEND_CUDA=$<BOOL:${TTS_USE_CUDA}>
  TTS_BACKEND_OPENCL=$<BOOL:${TTS_USE_OPENCL}>
  TTS_ENABLE_GPT_SOVITS=$<BOOL:${TTS_ENABLE_GPT_SOVITS}>
  TTS_HAVE_CUFFT=$<BOOL:${TTS_HAVE_CUFFT}>
  TTS_HAVE_RELATIVE_ATTENTION=$<BOOL:${TTS_HAVE_RELATIVE_ATTENTION}>
  TTS_HAVE_PRONUNCIATION=$<BOOL:${TTS_HAVE_PRONUNCIATION}>)
set(TTS_BACKEND_LIBS "")
if(TTS_USE_CUDA)
  target_sources(tts PRIVATE
    src/ops/kernels/tensor_kernels.cu
    src/models/yue2/inputs.cpp
    src/models/yue2/model.cpp
    src/models/yue2/acoustic.cpp
    src/models/yue2/vae.cpp
    src/ops/cuda/lt_linear.cpp
    src/ops/cuda/grouped_linear.cpp
    src/ops/cuda/execution_context.cpp
    src/ops/cuda/quantization.cpp
    src/ops/cuda/quantization_policy.cpp
    src/ops/linear.cpp
    src/ops/basic.cpp
    src/ops/convolution.cpp
    src/runtime/cuda_context.cpp
    src/runtime/cuda_graph_runner.cpp
    src/ops/kernels/sequence/sequence_conditioning.cu
    src/ops/kernels/sequence/sequence_pointwise.cu
    src/ops/kernels/sequence/sequence_norm.cu
    src/ops/kernels/attention/flash_attention.cu
    src/ops/kernels/attention/flash_decoding.cu
    src/ops/kernels/audio/audio_kernels.cu
    src/ops/kernels/audio/encoder_kernels.cu
    src/ops/kernels/quant/row_quantize.cu
    src/ops/kernels/quant/quant_dispatch.cu
    src/ops/kernels/quant/quant_grouped.cu
    src/ops/kernels/quant/quant_gated.cu
    src/ops/kernels/quant/quant_gemm_sm80.cu
    src/ops/kernels/quant/quant_norm.cu
    src/ops/kernels/quant/vector_quantize.cu
    src/ops/kernels/sampling/sampling.cu
  )
  option(TTS_BUILD_HOPPER_KERNELS "Build native SM90a quantized GEMM kernels" ON)
  target_compile_definitions(tts PRIVATE TTS_HAVE_HOPPER_KERNELS=$<BOOL:${TTS_BUILD_HOPPER_KERNELS}>)
  if(TTS_BUILD_HOPPER_KERNELS)
    add_library(tts_quant_hopper OBJECT src/ops/kernels/quant/quant_gemm_sm90.cu)
    set_target_properties(tts_quant_hopper PROPERTIES CUDA_ARCHITECTURES 90a POSITION_INDEPENDENT_CODE ON)
    target_include_directories(tts_quant_hopper PRIVATE include src "${PROJECT_SOURCE_DIR}")
    target_link_libraries(tts_quant_hopper PRIVATE tts_cutlass)
    target_compile_options(tts_quant_hopper PRIVATE --expt-relaxed-constexpr -lineinfo)
    target_sources(tts PRIVATE $<TARGET_OBJECTS:tts_quant_hopper>)
  endif()
  set(TTS_BACKEND_LIBS CUDA::cublas CUDA::cublasLt CUDA::cudart)
  target_link_libraries(tts PRIVATE tts_flash_attention)
  target_compile_options(tts PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  set_source_files_properties(
    src/ops/kernels/tensor_kernels.cu
    src/ops/kernels/quant/row_quantize.cu
    src/ops/kernels/quant/quant_norm.cu
    src/ops/kernels/quant/quant_gated.cu
    src/ops/kernels/quant/quant_dispatch.cu
    src/ops/kernels/audio/encoder_kernels.cu
    src/ops/kernels/audio/audio_kernels.cu
    src/ops/kernels/audio/spectral_kernels.cu
    src/ops/kernels/sampling/sampling.cu
    src/ops/kernels/quant/vector_quantize.cu
    PROPERTIES COMPILE_OPTIONS "--fmad=false")
  set_source_files_properties(
    src/ops/kernels/attention/flash_attention.cu
    src/ops/kernels/attention/relative_attention.cu
    src/ops/kernels/quant/quant_gemm_sm80.cu
    src/ops/kernels/quant/quant_grouped.cu
    PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr")
else()
  include(cmake/OpenCl.cmake)
endif()
target_include_directories(tts PUBLIC include PRIVATE src "${PROJECT_SOURCE_DIR}")
target_link_libraries(tts PRIVATE nlohmann_json::nlohmann_json spdlog::spdlog_header_only tts_hf_tokenizer SndFile::sndfile soxr::soxr ${TTS_BACKEND_LIBS} Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(tts PROPERTIES POSITION_INDEPENDENT_CODE ON WINDOWS_EXPORT_ALL_SYMBOLS ON)
tts_deploy_runtime(tts)
add_executable(tts_cli src/cli/main.cpp src/support/main.cpp)
set_target_properties(tts_cli PROPERTIES OUTPUT_NAME tts ARCHIVE_OUTPUT_NAME tts_cli)
target_include_directories(tts_cli PRIVATE src "${PROJECT_SOURCE_DIR}")
target_link_libraries(tts_cli PRIVATE nlohmann_json::nlohmann_json spdlog::spdlog_header_only tts tts_hf_tokenizer ${TTS_BACKEND_LIBS} Threads::Threads ${CMAKE_DL_LIBS})
option(TTS_BUILD_SERVER "Build the standalone C++ HTTP server" ON)
if(TTS_BUILD_SERVER)
  include(cmake/Server.cmake)
endif()
option(TTS_BUILD_PYTHON "Build the TVM FFI Python bridge" OFF)
if(TTS_BUILD_PYTHON)
  include(cmake/Python.cmake)
endif()
install(TARGETS tts tts_cli)
install(DIRECTORY include/tts DESTINATION include FILES_MATCHING PATTERN "*.h")
