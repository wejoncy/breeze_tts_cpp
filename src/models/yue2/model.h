#pragma once
#include "inputs/preparation.h"
#include "layers/linear.h"
#include "layers/transformer/decoder.h"
#include "tts/model_info.h"

namespace tts::yue2 {
// Token layout of the upstream yue2-native-v1 protocol.
inline constexpr int text_end = 151643;
inline constexpr int abc_start = 151847, abc_end = 151848;
inline constexpr int music_start = 151851, music_end = 151852;
inline constexpr int codec_offset = 151853, codec_size = 32768;
inline constexpr int vocab_size = 184704;
inline constexpr auto score_program = "score";

inline constexpr int window_core = 50;
inline constexpr int window_future = 16;
inline constexpr int window_left = 24;
inline constexpr int window_fade = 5;
inline constexpr int max_window_core = 125;
inline constexpr int max_window_audio = window_left + max_window_core;
inline constexpr int max_window = max_window_audio + window_future;
inline constexpr int acoustic_history = 2 * max_window_core;
inline constexpr int max_acoustic_window = acoustic_history + max_window_core + window_future;
inline constexpr int max_ode_steps = 64;

class AcousticDecoder {
    const Transformer &autoregressive_;
    TensorView embedding_;
    Transformer transformer_;
    Linear latent_in_, latent_out_, time_in_, time_out_;
    TensorView positions_;
    int latent_dim_, context_;
    float time_shift_;

    TensorView solve_chunk(TensorView tokens, TensorView noise, int steps, bool execute) const;

  public:
    AcousticDecoder(Weights &weights, TransformerConfig config, const Json &model_config,
                    const Transformer &autoregressive, TensorView embedding);
    void prepare(int max_frames) const;
    void plan(int prefix_tokens, int frames, int steps) const;
    TensorView forward(TensorView prefix, TensorView codec, uint64_t seed, int steps,
                       int first_frame, bool execute = true) const;
};

class Vocoder {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    Vocoder(const std::string &directory, int device);
    ~Vocoder();
    int rate() const;
    int ratio() const;
    size_t weight_bytes() const;
    const std::vector<std::string> &checkpoint_files() const;
    TensorView forward(TensorView latents, ForwardContext::Mode, int workspace_frames) const;
};

class Inputs {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    Inputs(const std::string &tokenizer, int batch, int context, int prompt_limit, int cache_stride,
           int audio_frames, int rate, int samples_per_frame, int min_tokens,
           GenerationOptions score, int score_min_tokens);
    ~Inputs();
    const InputDefinition &definition() const;
    decltype(ModelInfo::decode_tokens) token_decoder() const;
    std::unique_ptr<RequestPreparation> begin(const std::vector<Input> &,
                                              const GenerationOptions &) const;
    std::unique_ptr<ReferencePreparation> begin_reference(const std::vector<float> &, std::string,
                                                          const std::string &) const;
    std::shared_ptr<const Reference> finish_reference(ReferencePlan &, HostResults) const;
};
} // namespace tts::yue2
