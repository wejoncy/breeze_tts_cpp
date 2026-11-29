# TTS.cpp

Native C++17/CUDA inference for [Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2),
with reference voice cloning, instruction/CFG controls, offline WAV, GPU batches
and streaming PCM. Python is optional; native inference needs no PyTorch or model conversion.

## Build

Requires CMake 3.28+, a C++17 compiler, CUDA 13+, Rust/Cargo, Git, libsndfile and
libsoxr. Rust is a build dependency only. CUDA/cuBLAS and audio libraries are
found locally; [FetchContent](cmake/Dependencies.cmake) fetches pinned JSON,
spdlog, concurrentqueue, Corrosion, CUTLASS, FlashAttention, cppjieba, fastText,
Open JTalk/MeCab-Ko and missing audio headers. The native HTTP server also fetches
cpp-httplib.

```sh
cmake -S . -B build -DTTS_BUILD_PYTHON=OFF
cmake --build build --config Release --parallel
```

To build the cross-vendor OpenCL GPU backend (Intel Arc/UHD, AMD Radeon,
Qualcomm Adreno; dynamically loads `OpenCL.dll`/`libOpenCL.so` with Intel USM
or standard OpenCL 2.0/3.0 SVM), configure with `-DTTS_BACKEND=OPENCL`:

```sh
cmake -S . -B build-opencl -DTTS_BACKEND=OPENCL -DTTS_ENABLE_GPT_SOVITS=OFF -DTTS_BUILD_PYTHON=OFF
cmake --build build-opencl --config Release --parallel
```

For a Breeze-only build, add `-DTTS_ENABLE_GPT_SOVITS=OFF`. This excludes
GPT-SoVITS and its auxiliary models, phoneme frontend, cppjieba, fastText,
Open JTalk/MeCab-Ko and cuFFT. Breeze voice cloning and streaming remain available.
The option defaults to `ON`.
Compiled factory units register themselves by `model_type`; disabled models are
absent from the registry without model-specific branches in the loader.

GPU targets default to CMake's `native` detection. For cross-compilation or a
machine without a visible GPU, select the deployment architectures explicitly
with `CMAKE_CUDA_ARCHITECTURES` or `CUDAARCHS`. BF16 is the default.
`--quantization int8` supports SM80+;
`--quantization fp8` supports SM90+. Both use per-channel weights and dynamic
per-token activations; FlashAttention and its Q/K/V/KV storage keep the checkpoint's 16-bit dtype.
`group_int8` (SM80+) and `group_fp8` (SM90+) add matched H128 rotation followed by
K128 group scales for both weights and dynamic activations, using the same shared layers and ops.
Quantization speed and accuracy depend on the workload; FP8 is not always faster.

On Windows, use an x64 MSVC developer shell, CUDA and the MSVC Rust toolchain.
Set `-DCMAKE_PREFIX_PATH=...` to the x64 audio library installation prefixes and
`-DTTS_RUNTIME_DIRECTORIES=...` for extra DLL search directories. Multi-configuration
builds produce `build/Release/tts.exe`; required DLLs are deployed beside the binaries.
Native NVCC/MSVC builds and INT8 GPU inference have been verified with CUDA 13.3,
Visual Studio 2026 and an RTX 3060 Laptop GPU (6 GiB).
CUTLASS SM90a kernel parameters currently trigger MSVC alignment errors. For
affected toolchains, set `TTS_BUILD_HOPPER_KERNELS=OFF` in the local configuration;
the SM80+ INT8 path remains available. The option defaults to `ON`, including on
Linux/Hopper. The Hopper object retains the SM90a ISA required by its instructions.

Keep Python packages in a uv virtual environment; native audio development
files and Rust can be installed in a separate project-local directory. Supply
their locations through `PATH`, `CMAKE_PREFIX_PATH`, `CARGO_HOME` and
`RUSTUP_HOME`. No system installation or permanent environment change is needed.
The Windows entry point uses an active MSVC developer environment, `TTS_VCVARS`,
or `vswhere` on `PATH`. It changes only its own process environment.

In a prepared developer shell, CMake can also be used directly:

```sh
cmake --preset my-release
cmake --build --preset my-release
```

```powershell
# Configure when setting up the toolchain or changing preset cache variables.
cmd.exe /d /c "scripts\build-windows.cmd --preset my-release --configure-only"

# Daily incremental build; CMake regenerates when build scripts change.
cmd.exe /d /c "scripts\build-windows.cmd --preset my-release"

# One complete rebuild after repairing an old dependency database.
cmd.exe /d /c "scripts\build-windows.cmd --preset my-release --rebuild"
```

Define `my-release` (or any name) in the ignored `CMakeUserPresets.json`, inheriting
the hidden `release` preset, and add a build preset with the same name. Set its
generator, `binaryDir`, dependency prefixes and optional offline source overrides
there. The public preset contains only reusable release settings. The script
requires `--preset` or `TTS_PRESET`; it assumes no preset name or build directory.
Tools come from `PATH`, with `TTS_CMAKE_EXE`, `TTS_NVCC_EXE` and `TTS_VSWHERE_EXE`
available as overrides. Ninja chooses parallelism automatically;
`CMAKE_BUILD_PARALLEL_LEVEL` can limit it when needed. No CPU/job count is fixed.
CMake prints its actual version during configuration. Dependency/model downloads
are separate from daily compilation.

MSVC dependency detection probes `/showIncludes` with `/utf-8` and preserves
the output bytes so localized diagnostics match Ninja's prefix. The pinned fmt
compatibility patch is applied to a build-local CUDA header overlay; upstream
sources and C++ logging interfaces are preserved. Reconfiguration uses
`configure_file(COPYONLY)` to keep unchanged patched headers from recompiling CUDA.

For offline builds, populate dependencies first, then use
`-DFETCHCONTENT_FULLY_DISCONNECTED=ON`. Fresh offline builds need local source
overrides (`-DFETCHCONTENT_SOURCE_DIR_<NAME>=...`) and a populated Cargo cache.
Run `cargo fetch --locked --manifest-path tokenizer/Cargo.toml` before going offline;
use `CARGO_NET_OFFLINE=true` during the build.

## Run

Download the checkpoint separately into `models/Breeze-TTS-2`, including
`audio_tokenizer/`, or pass another location with `--model`. Weights and media
are not distributed here. The model has its own
[license](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/main/LICENSE).

```sh
build/tts --model models/Breeze-TTS-2 --text '你好，欢迎使用语音合成。' --output speech.wav

# Supply your own reference file and its exact transcript.
build/tts --model models/Breeze-TTS-2 --text '今天很高兴见到你。' \
  --ref-audio reference.wav --ref-text '参考音频对应的文字。' --output clone.wav

# JSONL: one object per line, with text and optional instruction/ref_audio_path/ref_text.
build/tts --model models/Breeze-TTS-2 --batch requests.jsonl --output batch

# Streaming: signed PCM16, 24 kHz, mono. ffplay is an optional external player.
build/tts --model models/Breeze-TTS-2 --text 'Hello.' --stream - --output speech.wav \
  | ffplay -f s16le -ar 24000 -ch_layout mono -i pipe:0
```

Batch output is `batch.0.wav`, `batch.1.wav`, etc.; lanes have independent EOS.
Add `--instruction TEXT --cfg-scale 3` for instruction guidance, or
`--cfg-scale-ref 2 --cfg-scale-ins 3` for independent reference/instruction guidance.
`--temperature 0` enables greedy sampling. `--help` lists sampling, logging,
context and quantization options. `--repeat 3` separates cold and warm requests.
Metrics go to stderr. A request's RTF is the elapsed time since submission divided
by the duration of PCM emitted so far across its inputs. Each `Avg RTF` report
averages that ratio across requests with audio that are still in progress or
finished successfully during the interval. `Avg TTFA` is the mean time from submission
to the first nonempty PCM entering the engine output queue, across requests that
produced their first audio during the reporting interval.
Keep an engine process alive to reuse weights, memory and graphs.

## YuE2-3B music generation

The CUDA build supports YuE2-3B music generation. Download `config.json`,
`model.safetensors`, `qwen.tiktoken` and `yue2_generation_config.json` into
`models/YuE2-3B`. Download the VAE's `config.json` and `model.safetensors`
into `models/YuE2-Vae`. Both checkpoints use CC BY-NC 4.0.
[YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) · [YuE2-Vae](https://huggingface.co/m-a-p/YuE2-Vae) · [YuE2-Vae-legacy](https://huggingface.co/m-a-p/YuE2-Vae-legacy)

`group_int8` quantizes the QKV and MLP projections in both Transformer experts
using the repository's Hadamard-128 and K128 scaling path. The VAE runs in FP32.
The model uses the checkpoint's 32-step midpoint solver by default.

For streaming in the built-in web UI, put the VAE checkpoint under
`models/YuE2-3B/vae` and load YuE2 through the same Engine as other models.

```sh
ln -s ../YuE2-Vae models/YuE2-3B/vae
build/tts-server --model models/YuE2-3B --context 12288 --max-batch 1 \
  --quantization group_int8 --port 8000
```

Open http://127.0.0.1:8000/. Put the lyrics and optional style in the
existing form. Open the score panel to import ABC, or stream a generated score
into the editor before generating audio. With an empty score, YuE2 generates directly from the
lyrics and style. Both paths yield 48 kHz mono PCM through the speech endpoint. The standard `tts` command also
accepts the model directory and streams with `--stream song.pcm`.
YuE2 uses lyrics as conditioning and can repeat, skip or add syllables.

## HTTP

The standalone C++ server builds by default and needs no Python. Its speech
protocol follows [SGLang-Omni](https://sgl-project.github.io/sglang-omni/basic_usage/tts.html):

```sh
build/tts-server --model models/Breeze-TTS-2 --served-model-name breeze --port 8000

curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"Hello, welcome to speech synthesis.","voice":"default"}' -o speech.wav

curl -N http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello.","stream":true,"response_format":"pcm"}' \
  | ffplay -nodisp -autoexit -f s16le -ar 24000 -ch_layout mono -i pipe:0

curl http://127.0.0.1:8000/v1/audio/speech \
  -F 'input=Hello.' -F 'ref_audio=@reference.wav' -F 'ref_text=Exact transcript of the reference audio.' \
  -o clone.wav
```

PowerShell (including 5.1): send UTF-8 JSON through stdin and keep the binary
audio pipe inside `cmd.exe`. Neither the request nor the audio is written to disk.
`curl.exe` and `ffplay.exe` must be on `PATH`; 24000 Hz is Breeze's sample rate.

```powershell
$previousEncoding = $OutputEncoding
try {
    $OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    '{"model":"breeze","input":"Hello, this is streaming speech.","stream":true,"response_format":"pcm"}' |
        cmd.exe /d /c 'curl.exe -sS -N http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" --data-binary @- | ffplay.exe -nodisp -autoexit -f s16le -ar 24000 -ch_layout mono -i pipe:0'
} finally {
    $OutputEncoding = $previousEncoding
}
```

| HTTP endpoint | Result |
|---|---|
| `POST /v1/audio/speech` | WAV by default; `response_format: "pcm"` for raw PCM |
| `POST /v1/audio/speech/batch` | `{"items": [{"input":"..."}, ...]}` to ordered JSON results with base64 `audio_data` or per-item errors |
| `GET /v1/audio/speech/{speech_id}` | Recent completed stream's `finish_reason` and nullable `usage` |
| `GET /health`, `GET /v1/models`, `GET /v1/model` | Readiness, served model list and native metadata |

Use `speed` (0.25–4), `instructions`, `language`, `max_new_tokens` and sampling
controls in speech requests. Playback speed uses stateful audio resampling;
it does not require model-specific acoustic controls. Batch defaults merge with each item's overrides;
batch streaming is rejected. For SSE, set `stream_format: "sse"` and
`response_format: "pcm"`; events carry `speech.audio.delta` with base64 PCM,
then `speech.audio.done` or `error`. Raw PCM streams have no in-band events.
`X-Sample-Rate`, `X-Channels` and `X-Bit-Depth` describe the audio; the raw stream's
`X-SGLang-Omni-Speech-Id` identifies its completed outcome. Token usage is `null`
because the native Engine does not report model-specific token counts.

Reference input accepts base64 `ref_audio` plus `ref_text`, a multipart upload,
or one `references: [{"audio_path":"data:audio/wav;base64,...","text":"..."}]`.
Server-side paths and remote reference URLs are unsupported. Output formats
are WAV and PCM; other formats and unsupported model-specific controls return
OpenAI-style errors. This server does not implement SGLang-Omni's uploaded-voice
registry or text-input WebSocket sessions.

Concurrent HTTP requests share one native Engine and its continuous batching.
Disconnects, generation deadlines and shutdown cancel outstanding requests.
`--queue-limit` bounds admitted requests, `--stream-buffer-mb` bounds each native
output queue, and `--http-threads` sets the HTTP worker limit. Bodies are limited
to 64 MiB. `--tts-batch-max-items` defaults to 32. `--served-model-name` defaults
to the loaded model's type; discover it with `/v1/models`. `--help` lists memory,
quantization and timeout controls. Disable the executable with
`-DTTS_BUILD_SERVER=OFF`. Windows builds produce `Release/tts-server.exe`.

## Python

Install dependencies into your Python environment and enable the bridge:

```sh
python -m pip install -r python/requirements.txt
cmake -S . -B build -DTTS_BUILD_PYTHON=ON
cmake --build build --config Release --parallel
python examples/server.py --model models/Breeze-TTS-2 --host 127.0.0.1 --port 8000 --max-batch 8
```

Use `-DPython_EXECUTABLE=...` to select an interpreter. For another build directory,
set `TTS_LIBRARY` or pass `library=` to the Python engine.

```python
import sys
sys.path.insert(0, "python")
from tts_cpp import Engine

with Engine(model="models/Breeze-TTS-2", max_batch=8) as engine:
    engine.run_async()
    with engine.prepare_reference("reference.wav", "参考音频的准确文字。") as ref:
        pcm, stats = engine.generate(
            [{"text": "你好。", "reference": ref}, {"text": "Welcome."}],
            {"max_frames": 100},
        )
```

`pcm` contains one PCM byte buffer per request. A third `generate` argument can
receive `(batch_index, pcm_bytes)` incrementally; returning `False` cancels generation.
Prepared references can be reused; `codes()` / `reference_from_codes()` support persistence.

The optional Python HTTP example retains its own `text` and ZIP-batch protocol.
Use the native server for the SGLang-Omni speech API.

The C++ engine continuously batches active requests, admitting new work at audio-frame
boundaries and reusing slots as individual requests finish. It shares model weights and GPU
compute while each request retains its page table, codec history and sampling state at stable addresses.
One engine-wide KV pool reserves generation capacity at admission, assigns pages as tokens arrive,
and reuses them across requests. Initialization reserves fixed backing for KV and eager activations;
`--memory-limit-mb 6144` / Python `memory_limit_mb=6144` caps engine GPU allocations, including
weights, load/tuning scratch, persistent workspaces and runtime backing. CUDA context, library
and graph overhead are additional; leave device headroom.
`--runtime-memory-mb` / Python `runtime_memory_mb` sets the runtime backing size (0 derives it from context/batch,
capped at 90% of then-available memory). Admission checks both free space and fragmentation.
Eager activations borrow and return pool regions; serving does not grow physical backing or tune kernels.
Graphs are captured from largest to smallest at initialization and retained. Nearby shapes may pad
rows by at most 12.5%; inactive rows own no KV/history/RNG state. Other shapes execute eagerly.
`--max-batch` bounds active requests; `--queue-limit` and `--stream-buffer-mb` configure native
admission and output-buffer limits. Slow consumers are cancelled without blocking other requests.
`Request` carries `request_id`, `inputs` and `options`. Native `Engine::add_request(request)`
returns `void`; Python submits the same fields as a dictionary and returns `None`.
Read with `engine.read_result(request_id)` (zero timeout polls), or discard/cancel with
`engine.cancel_request(request_id)`, which posts a cancellation event and returns `None`
(`void` in C++); unknown IDs are ignored. Results carry the same ID. Duplicate live IDs reject;
reading terminal output/errors consumes the ID, after which it can be reused. Completed unread
results count toward the admission limit. Construction loads resources only; call `run_async()`
before execution or GPU control calls. C++ `shutdown()` and Python `close()` cancel outstanding requests and join
both threads. Repeated starts while running and repeated shutdowns are harmless; restarting
a closed engine is rejected. The owner stops API ingress before calling shutdown; lifecycle
calls belong to that owner. The C API exposes `tts_run_async()` and `tts_shutdown()`.
A C++ scheduling thread performs tokenization and batch formation, independently of the GPU
execution thread. They communicate through queues and block when idle; offline `generate()`
wraps the same scheduler.

See [architecture and ownership](docs/DESIGN.md) and the
[C interface](include/tts/tts.h). CPU inference, multi-GPU and arbitrary model architectures
are not supported.
