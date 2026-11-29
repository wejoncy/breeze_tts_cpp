#include "models/yue2/model.h"
#include "ops/storage.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace tts::yue2 {
namespace {
TransformerConfig acoustic_config(TransformerConfig config) {
    config.causal = false;
    return config;
}

TensorView acoustic_positions(Weights &weights, const Json &config, const TransformerConfig &cfg) {
    const int frames = config.at("max_latent_frames").get<int>();
    weights.validate("latent_pos_embed.pe", {frames, cfg.hidden}, cfg.type);
    return weights.matrix_rows("acoustic_positions", "latent_pos_embed.pe", 0,
                               std::min(frames, max_acoustic_window + 2));
}

void time_embedding(TensorView destination, double time, float shift) {
    const int half = destination.cols / 2;
    const double raw = time >= 1 ? 20 : std::clamp(std::log(time / (1 - time)), -20., 20.);
    const auto round = [](float x) { return ops::rounded(x, Type::BF16); };
    const float sigmoid = round(1 / (1 + std::exp(-round(float(raw)))));
    const float shifted = round(round(shift * sigmoid) / round(1 + round((shift - 1) * sigmoid)));
    auto *values = destination.ptr<float>();
    for (int i = 0; i < half; ++i) {
        const float arg = shifted * std::exp(-std::log(10000.f) * i / half);
        values[i] = std::cos(arg);
        values[i + half] = std::sin(arg);
    }
}
} // namespace

AcousticDecoder::AcousticDecoder(Weights &weights, TransformerConfig config,
                                 const Json &model_config, const Transformer &autoregressive,
                                 TensorView embedding)
    : autoregressive_(autoregressive), embedding_(embedding),
      transformer_(weights, "model", acoustic_config(config), Transformer::Expert::Acoustic,
                   autoregressive.rope[0]),
      latent_in_(weights, "vae2llm", false), latent_out_(weights, "llm2vae", false),
      time_in_(weights, "time_embedder.mlp.0", false),
      time_out_(weights, "time_embedder.mlp.2", false),
      positions_(acoustic_positions(weights, model_config, config)),
      latent_dim_(model_config.at("latent_dim").get<int>()), context_(config.max_positions),
      time_shift_(model_config.at("timestep_shift").get<float>()) {
    if (model_config.at("latent_type") != "vae" || latent_dim_ != 64 ||
        !std::isfinite(time_shift_) || time_shift_ <= 0 ||
        positions_.rows < 3 ||
        latent_in_.input_channels() != latent_dim_ ||
        latent_in_.output_channels() != config.hidden ||
        latent_out_.input_channels() != config.hidden ||
        latent_out_.output_channels() != latent_dim_ || time_in_.input_channels() != 256 ||
        time_in_.output_channels() != config.hidden ||
        time_out_.input_channels() != config.hidden || time_out_.output_channels() != config.hidden)
        throw std::invalid_argument("invalid YuE2 acoustic checkpoint dimensions");
}

TensorView AcousticDecoder::solve_chunk(TensorView tokens, TensorView noise, int steps,
                                        bool execute) const {
    const auto &cfg = transformer_.config;
    const int ar_rows = tokens.rows, frames = noise.rows, nar_rows = frames + 2;
    const int capacity = ar_rows + nar_rows;
    if (capacity > context_ || capacity > INT32_MAX / cfg.layers || nar_rows > positions_.rows)
        throw std::invalid_argument("YuE2 acoustic chunk exceeds checkpoint context");
    const TensorShape kv{capacity * cfg.layers, cfg.kvheads * cfg.dim};
    const auto keys = Tensor::scratch(kv, Type::BF16), values = Tensor::scratch(kv, Type::BF16);
    const KVCacheView cache{keys, values, capacity, {}};
    {
        Tensor::Scope scratch;
        int ends[] = {0, ar_rows};
        const auto boundaries = Tensor::scratch({1, 2}, Type::I32);
        const auto hidden = Tensor::scratch({ar_rows, cfg.hidden}, Type::BF16);
        auto call = ForwardContext(1, capacity, ar_rows);
        call.mode = execute ? ForwardContext::Execute : ForwardContext::Plan;
        call.batch = ForwardBatch(1, ar_rows);
        call.batch.sequence.cu_seqlens = boundaries.ptr<int>();
        call.batch.fixed_position = 0;
        call.batch.cache = cache;
        if (execute) {
            boundaries.copy_({ends, 1, 2, Type::I32}, true);
            ops::lookup(embedding_, tokens.ptr<int>(), hidden, 1);
        }
        autoregressive_.forward(hidden, call);
    }
    const auto state = Tensor::scratch({frames, latent_dim_}, Type::BF16);
    const auto padded = Tensor::scratch({nar_rows, latent_dim_}, Type::BF16);
    const auto mid = Tensor::scratch({frames, latent_dim_}, Type::BF16);
    const auto velocity = Tensor::scratch({frames, latent_dim_}, Type::BF16);
    const auto nar_hidden = Tensor::scratch({nar_rows, cfg.hidden}, Type::BF16);
    const auto features = Tensor::scratch({2 * steps, 256}, Type::BF16);
    const auto time_hidden = Tensor::scratch({features.rows, cfg.hidden}, Type::BF16);
    const auto time_bias = Tensor::scratch({features.rows, cfg.hidden}, Type::BF16);
    auto call = ForwardContext(1, capacity, nar_rows);
    call.mode = execute ? ForwardContext::Execute : ForwardContext::Plan;
    call.batch = ForwardBatch(1, nar_rows);
    call.batch.fixed_position = ar_rows;
    call.batch.cache = cache;
    if (!execute) {
        transformer_.forward(nar_hidden, call);
        return state;
    }

    state.copy_(noise, true);
    ops::zero(padded);
    const double dt = 1. / steps;
    Tensor host_features({2 * steps, 256}, Type::F32);
    for (int step = 0; step < steps; ++step) {
        const double t = 1 - step * dt;
        time_embedding(host_features.view().slice(2 * step), t, time_shift_);
        time_embedding(host_features.view().slice(2 * step + 1), t - dt / 2, time_shift_);
    }
    Tensor host_bf16(host_features.shape(), Type::BF16);
    ops::convert_host(host_features.view(), host_bf16.view());
    features.copy_(host_bf16.view(), true);
    ops::Epilogue timestep_activation;
    timestep_activation.activation = ops::Activation::Silu;
    time_in_.forward(features, time_hidden, timestep_activation);
    time_out_.forward(time_hidden, time_bias);
    auto evaluate = [&](TensorView input, int time_index) {
        padded.slice(1, frames).copy_(input, true);
        latent_in_.forward(padded, nar_hidden);
        ops::bias(nar_hidden, time_bias.slice(time_index));
        ops::add(nar_hidden, positions_.slice(0, nar_rows), nar_hidden);
        {
            Tensor::Scope scratch;
            transformer_.forward(nar_hidden, call);
        }
        latent_out_.forward(nar_hidden.slice(1, frames), velocity);
    };
    auto update = [&](TensorView input, TensorView output, float scale) {
        ops::Epilogue scaled;
        scaled.value_scale = -scale;
        ops::pointwise(velocity, velocity, scaled);
        ops::add(input, velocity, output);
    };
    for (int step = 0; step < steps; ++step) {
        evaluate(state, 2 * step);
        update(state, mid, float(dt / 2));
        evaluate(mid, 2 * step + 1);
        update(state, state, float(dt));
    }
    return state;
}

void AcousticDecoder::plan(int prefix_tokens, int frames, int steps) const {
    forward(TensorView::metadata(prefix_tokens, 1, Type::I32),
            TensorView::metadata(frames, 1, Type::I32), 0, steps, 0, false);
}

void AcousticDecoder::prepare(int max_frames) const {
    const auto &cfg = transformer_.config;
    const int rows = max_frames + 2;
    ForwardContext call(1, rows, rows);
    call.mode = ForwardContext::Prepare;
    transformer_.forward(TensorView::metadata(rows, cfg.hidden, cfg.type, 0, positions_.device),
                         call);
    auto prepare_linear = [&](const Linear &linear, int max_rows, ops::Activation activation) {
        Tensor::Scope scope;
        auto input = Tensor::scratch({1, linear.input_channels()}, cfg.type);
        auto output = Tensor::scratch({1, linear.output_channels()}, cfg.type);
        if (input.data && output.data)
            linear.prepare_range(input, output, max_rows, activation);
    };
    prepare_linear(latent_in_, rows, ops::Activation::Identity);
    prepare_linear(latent_out_, max_frames, ops::Activation::Identity);
    prepare_linear(time_in_, 2 * max_ode_steps, ops::Activation::Silu);
    prepare_linear(time_out_, 2 * max_ode_steps, ops::Activation::Identity);
}

TensorView AcousticDecoder::forward(TensorView prefix, TensorView codec, uint64_t seed, int steps,
                                    int first_frame, bool execute) const {
    const int frames = codec.rows;
    const auto output = Tensor::scratch({frames, latent_dim_}, Type::F32);
    Tensor::Scope scratch;
    const auto tokens = Tensor::scratch({prefix.rows + frames + 1, 1}, Type::I32);
    const auto noise = Tensor::scratch({frames, latent_dim_}, Type::BF16);
    const auto zeros = Tensor::scratch({frames, 1}, Type::I32);
    const auto seeds = Tensor::scratch({frames, 1}, Type::I64);
    const auto subsequences = Tensor::scratch({frames, 1}, Type::I64);
    if (execute) {
        tokens.slice(0, prefix.rows).copy_(prefix, true);
        ops::append_offset_i32(codec, tokens.slice(prefix.rows, frames + 1), codec_offset, music_end);
        ops::zero(zeros);
        std::vector<uint64_t> host_seeds(frames, seed), offsets(frames);
        std::iota(offsets.begin(), offsets.end(), uint64_t(first_frame));
        seeds.copy_({host_seeds.data(), frames, 1, Type::I64}, true);
        subsequences.copy_({offsets.data(), frames, 1, Type::I64}, true);
        // Use the absolute frame as Philox subsequence so overlapping windows share noise.
        ops::gaussian_noise(noise, 1, zeros.ptr<int>(), seeds.ptr<uint64_t>(),
                            subsequences.ptr<uint64_t>(), 1.f);
    }
    const auto state = solve_chunk(tokens, noise, steps, execute);
    if (execute)
        ops::widen_bf16(state, output);
    return output;
}
} // namespace tts::yue2
