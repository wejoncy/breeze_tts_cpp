#include "models/yue2/model.h"
#include "core/model.h"
#include "execution/model_registry.h"
#include "io/model_loader.h"
#include "layers/embedding.h"
#include "ops/sampling.h"
#include "runtime/cuda_context.h"
#include <algorithm>
#include <cmath>

namespace tts::yue2 {
namespace {
class AutoregressiveDecoder {
    TensorView embedding_weights_;
    Embedding prompt_embedding_, codec_embedding_, score_embedding_;
    Linear codec_head_, score_head_, score_end_;
    Transformer transformer_;
    int prompt_limit_;

  public:
    AutoregressiveDecoder(Weights &weights, TransformerConfig config, int prompt_limit)
        : embedding_weights_(weights.matrix_rows("token_embedding", "model.embed_tokens.weight", 0,
                                                 codec_offset + codec_size)),
          prompt_embedding_(embedding_weights_),
          codec_embedding_(embedding_weights_.slice(codec_offset, codec_size)),
          score_embedding_(embedding_weights_.slice(0, text_end)),
          codec_head_(weights.matrix_rows("semantic_head", "lm_head.weight", music_end, codec_size + 1)),
          score_head_(weights.matrix_rows("score_head", "lm_head.weight", 0, text_end)),
          score_end_(weights.matrix_rows("score_end", "lm_head.weight", abc_end, 1)),
          transformer_(weights, "model", config), prompt_limit_(prompt_limit) {}

    const Transformer &transformer() const { return transformer_; }
    TensorView embedding_weights() const { return embedding_weights_; }

    TensorView forward(TensorView tokens, TensorView owner_rows, ForwardContext &context,
                       bool score) const {
        const auto &config = transformer_.config;
        const auto &decode_embedding = score ? score_embedding_ : codec_embedding_;
        const bool decode = context.batch.is_decode();
        const auto embedded = decode ? decode_embedding.forward_codebooks(tokens, owner_rows, 1, context)
                                      : prompt_embedding_.forward(tokens, context);
        auto hidden = context.tensor({context.max_batch, config.hidden}, config.type)
                          .slice(0, context.batch.batch());
        auto call = context;
        call.batch.output = hidden;
        if (context.mode == ForwardContext::Prepare) {
            const int prefill = prompt_limit_ + max_acoustic_window + 1;
            call.max_rows = decode ? call.max_rows : std::max(call.max_rows, prefill);
            call.max_time = decode ? context.batch.time() : std::max(call.max_time, prefill);
        }
        return transformer_.forward(embedded, call);
    }

    std::pair<TensorView, TensorView> compute_logits(TensorView hidden, ForwardContext &context,
                                                    bool score) const {
        auto projection = context;
        projection.max_rows = context.max_batch;
        const auto &head = score ? score_head_ : codec_head_;
        const auto logits = head.forward(hidden, projection);
        const auto end = score ? score_end_.forward(hidden, projection) : TensorView{};
        return {logits, end};
    }
};

class Model final : public tts::Model {
    AutoregressiveDecoder autoregressive_;
    AcousticDecoder acoustic_;
    Vocoder vocoder_;
    int prompt_limit_, batch_, penalty_window_, score_penalty_window_;

    TensorView tokens(TensorInputs, ForwardContext &, bool score) const;
    TensorView waveform(TensorInputs, TensorView layout, ForwardContext &) const;

  public:
    Model(Weights &, TransformerConfig, const ModelLoader &, int prompt_limit, int batch,
          int penalty_window, int score_penalty_window);
    const Vocoder &vocoder() const {
        return vocoder_;
    }
    void forward(std::string_view, TensorInputs, TensorOutputs, ForwardContext &) const override;
};

Model::Model(Weights &weights, TransformerConfig cfg, const ModelLoader &loader, int prompt_limit,
             int batch, int penalty_window, int score_penalty_window)
    : autoregressive_(weights, cfg, prompt_limit),
      acoustic_(weights, cfg, loader.config(), autoregressive_.transformer(),
                autoregressive_.embedding_weights()),
      vocoder_(loader.path("vae"), weights.device().index()), prompt_limit_(prompt_limit),
      batch_(batch), penalty_window_(penalty_window), score_penalty_window_(score_penalty_window) {}

TensorView Model::tokens(TensorInputs inputs, ForwardContext &context, bool score) const {
    const bool decode = context.batch.is_decode();
    const auto hidden = autoregressive_.forward(inputs[decode ? "previous_codes" : "tokens"],
        decode ? inputs["owner_rows"] : TensorView{}, context, score);
    const auto [logits, end] = autoregressive_.compute_logits(hidden, context, score);
    const auto done = inputs["done"];
    Tensor::Scope sampling;
    const ops::NucleusSampling sampler = score
        ? ops::NucleusSampling{vocab_size, 0, abc_end, score_penalty_window_, 1, false}
        : ops::NucleusSampling{vocab_size, codec_offset, music_end, penalty_window_, 3, true};
    ops::sample_nucleus(logits, end, inputs["sampling"], done, sampler,
                        context.mode == ForwardContext::Execute);
    return done;
}

TensorView Model::waveform(TensorInputs inputs, TensorView layout, ForwardContext &context) const {
    using Mode = ForwardContext;
    // Keep the first playback window in one VAE tile.
    constexpr int vae_workspace_frames = window_core + window_future;
    auto pcm = context.tensor({batch_ * max_window_audio * vocoder_.ratio(), 1}, Type::I16);
    if (context.mode != Mode::Execute) {
        {
            Tensor::Scope scratch;
            if (context.mode == Mode::Prepare)
                acoustic_.prepare(max_acoustic_window);
            else
                acoustic_.plan(prompt_limit_, max_acoustic_window, max_ode_steps);
        }
        Tensor::Scope scratch;
        const auto latents = context.tensor({max_acoustic_window, 64}, Type::F32);
        vocoder_.forward(latents.slice(0, max_window), context.mode, vae_workspace_frames);
        context.tensor({max_window_audio * vocoder_.ratio(), 1}, Type::F32);
        return pcm;
    }
    const int rows = inputs["frames"].rows, ratio = vocoder_.ratio();
    const auto history = context.state["codes"];
    const auto prompts = inputs["prompt"];
    int prompt_offset = 0, offset = 0;
    for (int row = 0; row < rows; ++row) {
        const int prefix_rows = inputs["prompt_length"].ptr<int>()[row];
        const auto prefix = prompts.slice(prompt_offset, prefix_rows);
        prompt_offset += prefix_rows;
        const int frames = inputs["frames"].ptr<int>()[row];
        const int left = inputs["history_frames"].ptr<int>()[row];
        const int future = inputs["future_frames"].ptr<int>()[row];
        const int rendered = inputs["rendered"].ptr<int>()[row];
        const int acoustic_left = std::min(rendered, acoustic_history);
        const int first = rendered - acoustic_left;
        const auto codec = history[row].slice(first, acoustic_left + frames + future);
        const auto seed = inputs["seed"].ptr<uint64_t>()[row];
        const auto steps = inputs["steps"].ptr<int>()[row];
        Tensor::Scope scratch;
        const auto latents = acoustic_.forward(prefix, codec, seed, steps, first);
        // The flow model uses the longer context. The VAE only needs the playback halo.
        const auto audio =
            vocoder_.forward(latents.slice(acoustic_left - left, left + frames + future),
                             Mode::Execute, vae_workspace_frames);
        const int count = (left + frames) * ratio;
        const int valid = std::min(count, audio.rows);
        const auto mono = context.tensor({valid, 1}, Type::F32);
        ops::Epilogue mix;
        mix.residual = audio.slice(0, valid).columns(1, 1);
        mix.output_scale = .5f;
        ops::pointwise(audio.slice(0, valid).columns(0, 1), mono, mix);
        tts::pcm(mono, pcm.ptr<int16_t>() + offset);
        if (valid < count)
            ops::zero(pcm.slice(offset + valid, count - valid));
        layout.ptr<int>()[2 * row] = offset;
        layout.ptr<int>()[2 * row + 1] = count;
        offset += count;
    }
    return pcm.slice(0, offset);
}

void Model::forward(std::string_view program, TensorInputs inputs, TensorOutputs outputs,
                    ForwardContext &context) const {
    if (program == "tokens" || program == score_program)
        outputs["done"] = tokens(inputs, context, program == score_program);
    else if (program == "waveform")
        outputs["pcm"] = waveform(inputs, outputs["audio_layout"], context);
    else
        throw std::invalid_argument("unknown YuE2 forward program");
}

int count(const Json &config, const char *key, int minimum = 1) {
    const auto &value = config.at(key);
    if (!value.is_number_integer() || value < minimum || value > INT32_MAX)
        throw std::invalid_argument(std::string("invalid YuE2 configuration field ") + key);
    return value.get<int>();
}

TransformerConfig decoder_config(const Json &config) {
    if (config.at("model_type") != "yue2" || config.at("dtype") != "bfloat16" ||
        config.at("vocab_size") != vocab_size)
        throw std::invalid_argument("expected the BF16 YuE2 checkpoint with its native vocabulary");
    TransformerConfig result{};
    result.hidden = count(config, "hidden_size");
    result.layers = count(config, "num_hidden_layers");
    result.heads = count(config, "num_attention_heads");
    result.kvheads = count(config, "num_key_value_heads");
    result.dim = count(config, "head_dim");
    result.intermediate = count(config, "intermediate_size");
    result.max_positions = count(config, "max_position_embeddings");
    result.eps = config.at("rms_norm_eps").get<float>();
    result.theta = config.at("rope_theta").get<float>();
    result.qknorm = true;
    // YuE2 rounds the inverse RMS to the activation type before multiplying.
    result.round_rms_inverse = true;
    if (result.heads % result.kvheads || result.dim != 128 ||
        int64_t(result.heads) + 2 * int64_t(result.kvheads) > INT32_MAX / result.dim ||
        result.intermediate > INT32_MAX / 2 || !std::isfinite(result.eps) || result.eps <= 0 ||
        !std::isfinite(result.theta) || result.theta <= 0)
        throw std::invalid_argument("invalid YuE2 decoder dimensions or normalization");
    return result;
}

struct SamplingConfig {
    double temperature, top_p, penalty;
    int top_k, window, min_tokens;
};

SamplingConfig sampling_config(const Json &config, int vocabulary) {
    SamplingConfig spec{config.at("temperature").get<double>(),
                        config.at("top_p").get<double>(),
                        config.at("repetition_penalty").get<double>(),
                        count(config, "top_k"),
                        count(config, "penalty_window"),
                        count(config, "min_tokens", 0)};
    if (!std::isfinite(spec.temperature) || spec.temperature < 0 ||
        !(spec.top_p > 0 && spec.top_p <= 1) || !std::isfinite(spec.penalty) || spec.penalty <= 0 ||
        spec.top_k > vocabulary)
        throw std::invalid_argument("invalid YuE2 sampling configuration");
    return spec;
}

ModelComponents build_model(DeviceContext &memory, const ModelLoader &loader,
                            const ModelOptions &options) {
    auto cfg = decoder_config(loader.config());
    cfg.quantization = options.quantization;
    if (options.context > cfg.max_positions || options.context < 2)
        throw std::invalid_argument("YuE2 context exceeds the checkpoint");
    const auto generation = read_json(loader.path("yue2_generation_config.json"));
    const auto semantic = sampling_config(generation.at("semantic"), codec_size + 1);
    const auto &score_config = generation.at("abc");
    const auto symbolic = sampling_config(score_config, text_end + 1);
    GenerationOptions score;
    score.max_frames = count(score_config, "max_tokens");
    score.temperature = float(symbolic.temperature);
    score.top_k = symbolic.top_k;
    score.top_p = float(symbolic.top_p);
    score.repetition_penalty = float(symbolic.penalty);
    const int prompt_limit =
        std::min({2048, options.context - 1, cfg.max_positions - 2 * max_acoustic_window - 3});
    if (prompt_limit < 1)
        throw std::invalid_argument("YuE2 context is too small");
    cfg.max_positions = std::max(options.context, prompt_limit + 2 * max_acoustic_window + 3);
    const int steps = count(generation, "ode_steps");
    if (generation.at("version") != "yue2-native-v1" || generation.at("ode_method") != "midpoint" ||
        steps > max_ode_steps)
        throw std::invalid_argument("unsupported YuE2 generation protocol or solver");

    ModelComponents parts;
    parts.parameters = std::make_unique<Weights>(
        Device::cuda(memory.device), options.quantization,
        loader.open({{"", ""}}, {"qwen.tiktoken", "yue2_generation_config.json"}));
    parts.parameters->validate("model.embed_tokens.weight", {vocab_size, cfg.hidden}, cfg.type);
    parts.parameters->validate("lm_head.weight", {vocab_size, cfg.hidden}, cfg.type);
    auto network = std::make_unique<Model>(*parts.parameters, cfg, loader, prompt_limit,
                                           options.max_batch, semantic.window, symbolic.window);
    parts.parameters->load();
    parts.parameters->seal();
    const auto &vocoder = network->vocoder();
    if (options.max_batch > INT32_MAX / vocoder.ratio() / max_window_audio)
        throw std::invalid_argument("YuE2 PCM capacity exceeds tensor limits");
    auto files = parts.parameters->checkpoint_files();
    for (const auto &file : vocoder.checkpoint_files())
        files.push_back("vae/" + file);
    const int limit = options.context - 1;
    parts.info = {"yue2", {vocoder.rate(), vocoder.ratio(), 0, 0},
                  limit,  parts.parameters->size() + vocoder.weight_bytes(),
                  0,      std::move(files)};
    auto &defaults = parts.defaults;
    defaults.seed = 831001;
    defaults.cfg_scale = 1.01f;
    defaults.max_frames = limit;
    defaults.temperature = float(semantic.temperature);
    defaults.top_k = semantic.top_k;
    defaults.top_p = float(semantic.top_p);
    defaults.repetition_penalty = float(semantic.penalty);
    defaults.sample_steps = steps;
    parts.resources = std::make_unique<RunnerResources>(
        memory, RunnerResources::Cache{cfg.layers, cfg.kvheads * cfg.dim, 2, cfg.type},
        options.max_batch, options.context, options.kv_page_tokens);
    auto frontend = std::make_unique<Inputs>(loader.path("qwen.tiktoken"), options.max_batch,
                                            options.context, prompt_limit,
                                            parts.resources->kv.block_stride(), max_window_audio,
                                            vocoder.rate(), vocoder.ratio(), semantic.min_tokens,
                                            score, symbolic.min_tokens);
    parts.info.decode_tokens = frontend->token_decoder();
    parts.inputs = std::move(frontend);
    StatePool::Layout state;
    state.tensors = {{"table", {2, parts.resources->kv.block_stride()}, Type::I32},
                     {"codes", {options.context, 1}, Type::I32},
                     {"positions", {2, 1}, Type::I32},
                     {"rng", {1, 2}, Type::I64},
                     {"seen", {1, 1}, Type::I32},
                     {"done", {1, 1}, Type::I32}};
    parts.resources->states.prepare(state, options.max_batch);
    parts.network = std::move(network);
    return parts;
}
const ModelRegistration registration("yue2", build_model);
} // namespace
} // namespace tts::yue2
