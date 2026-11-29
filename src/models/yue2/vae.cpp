#include "models/yue2/model.h"
#include "layers/convolution.h"
#include "ops/basic.h"
#include "support/log.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numeric>

namespace tts::yue2 {
namespace {
int positive(const Json &config, const char *name) {
    const auto &value = config.at(name);
    if (!value.is_number_integer() || value < 1 || value > INT32_MAX)
        throw std::invalid_argument(std::string("invalid YuE2 VAE field ") + name);
    return value.get<int>();
}

TensorView normalized_weight(Weights &weights, const std::string &name,
                             const ops::ConvGeometry &g) {
    const auto &direction = weights.entry(name + ".weight_v");
    const auto &gain = weights.entry(name + ".weight_g");
    const int first = g.transpose ? g.input_channels : g.output_channels;
    const int second = g.transpose ? g.output_channels : g.input_channels;
    if (direction.type != Type::F32 || gain.type != Type::F32 ||
        direction.shape != std::vector<int>{first, second, g.kernel} ||
        gain.shape != std::vector<int>{first, 1, 1})
        throw std::invalid_argument("invalid YuE2 normalized convolution: " + name);
    auto values = weights.host_values(name + ".weight_v");
    const auto gains = weights.host_values(name + ".weight_g");
    const size_t width = size_t(second) * g.kernel;
    for (int i = 0; i < first; ++i) {
        float *row = values.data() + size_t(i) * width;
        const double square = std::inner_product(row, row + width, row, 0., std::plus<>(),
                                                 [](float a, float b) { return double(a) * b; });
        if (!(square > 0) || !std::isfinite(square) || !std::isfinite(gains[i]))
            throw std::invalid_argument("invalid YuE2 weight normalization: " + name);
        const float scale = gains[i] / std::sqrt(square);
        for (size_t j = 0; j < width; ++j)
            row[j] *= scale;
    }
    return pack_convolution_weight(
        weights, name, {values.data(), direction.size, Type::F32, direction.shape}, g.transpose);
}

struct Snake {
    TensorView alpha, beta;
    Snake(Weights &weights, const std::string &name, int channels)
        : alpha(weights.get(name + ".alpha")), beta(weights.get(name + ".beta")) {
        if (alpha.type != Type::F32 || beta.type != Type::F32 ||
            alpha.numel() != size_t(channels) || beta.numel() != size_t(channels))
            throw std::invalid_argument("invalid YuE2 SnakeBeta parameters: " + name);
    }
    void forward(TensorView input, TensorView output, bool execute) const {
        if (execute)
            tts::snake(input, alpha, beta, output);
    }
};

struct Conv {
    ops::ConvGeometry geometry;
    TensorView weight, bias;
    Conv(Weights &weights, const std::string &name, ops::ConvGeometry g)
        : geometry(g), weight(normalized_weight(weights, name, g)),
          bias(weights.optional(name + ".bias")) {
        if (bias.data && (bias.numel() != size_t(g.output_channels) || bias.type != Type::F32))
            throw std::invalid_argument("invalid YuE2 convolution bias: " + name);
    }
    void forward(TensorView input, TensorView output, ForwardContext::Mode mode,
                 TensorView residual = {}) const {
        Tensor::Scope scratch;
        auto projection = Tensor::scratch({input.rows, weight.rows}, Type::F32);
        if (mode == ForwardContext::Prepare && input.data && projection.data)
            ops::prepare_matmul(input.slice(0), weight, projection.slice(0), true, 0, 1, 1,
                                input.rows);
        if (mode != ForwardContext::Execute)
            return;
        ops::matmul(input, weight, projection, true);
        ops::Epilogue finish;
        finish.bias = bias;
        finish.residual = residual;
        ops::convolution_finish(projection, output, 1, input.rows, geometry, finish);
    }
    TensorView forward(TensorView input, ForwardContext::Mode mode) const {
        const auto output = Tensor::scratch(
            {geometry.output_length(input.rows), geometry.output_channels}, Type::F32);
        forward(input, output, mode);
        return output;
    }
};

struct Residual {
    Snake first, second;
    Conv dilated, mix;
    Residual(Weights &weights, const std::string &name, int channels, int dilation)
        : first(weights, name + ".layers.0", channels),
          second(weights, name + ".layers.2", channels),
          dilated(weights, name + ".layers.1", {channels, channels, 7, 1, 3 * dilation, dilation}),
          mix(weights, name + ".layers.3", {channels, channels, 1}) {}
    void forward(TensorView x, ForwardContext::Mode mode) const {
        Tensor::Scope scratch;
        const auto a = Tensor::scratch({x.rows, x.cols}, Type::F32);
        first.forward(x, a, mode == ForwardContext::Execute);
        const auto b = dilated.forward(a, mode);
        second.forward(b, a, mode == ForwardContext::Execute);
        mix.forward(a, x, mode, x);
    }
};

struct Upsample {
    Snake activate;
    Conv upsample;
    std::array<Residual, 3> residual;
    Upsample(Weights &weights, const std::string &name, int input, int output, int stride)
        : activate(weights, name + ".layers.0", input),
          upsample(weights, name + ".layers.1",
                   {input, output, 2 * stride, stride, (stride + 1) / 2, 1, 1, true}),
          residual{{{weights, name + ".layers.2", output, 1},
                    {weights, name + ".layers.3", output, 3},
                    {weights, name + ".layers.4", output, 9}}} {}
    TensorView forward(TensorView x, ForwardContext::Mode mode) const {
        activate.forward(x, x, mode == ForwardContext::Execute);
        const auto output = upsample.forward(x, mode);
        for (const auto &unit : residual)
            unit.forward(output, mode);
        return output;
    }
};

struct VaeConfig {
    int rate, channels, ratio, halo, latent_dim;
    std::vector<int> widths, strides;
    explicit VaeConfig(const Json &config)
        : rate(positive(config, "sample_rate")), channels(positive(config, "audio_channels")),
          ratio(positive(config, "downsampling_ratio")),
          halo(positive(config, "decode_halo_frames")), latent_dim(positive(config, "latent_dim")) {
        const auto &decoder = config.at("decoder_config");
        widths = decoder.at("c_mults").get<std::vector<int>>();
        strides = decoder.at("strides").get<std::vector<int>>();
        if (config.at("model_type") != "yue2_vae" || config.at("dtype") != "float32" ||
            rate != 48000 || channels != 2 || latent_dim != 64 || ratio != 1920 ||
            positive(decoder, "latent_dim") != latent_dim ||
            positive(decoder, "out_channels") != channels || decoder.at("use_snake") != true ||
            decoder.at("snake_type") != "vanilla" || decoder.value("use_filter", false) ||
            decoder.value("final_tanh", false) || decoder.value("antialias_activation", false) ||
            decoder.value("use_nearest_upsample", false) || widths.empty() ||
            widths.size() != strides.size())
            throw std::invalid_argument("unsupported YuE2 VAE configuration");
        const int base = positive(decoder, "channels");
        int product = 1;
        for (size_t i = 0; i < strides.size(); ++i) {
            if (strides[i] < 2 || strides[i] > ratio / product || widths[i] < 1 ||
                widths[i] > INT32_MAX / base)
                throw std::invalid_argument("invalid YuE2 VAE stride or channel multiplier");
            product *= strides[i];
            widths[i] *= base;
        }
        widths.insert(widths.begin(), base);
        if (product != ratio)
            throw std::invalid_argument("invalid YuE2 VAE ratio or tile size");
    }
};

class Decoder {
    Conv first_, last_;
    Snake final_activation_;
    std::vector<Upsample> blocks_;

  public:
    Decoder(Weights &weights, const VaeConfig &cfg)
        : first_(weights, "decoder.layers.0", {cfg.latent_dim, cfg.widths.back(), 7, 1, 3}),
          last_(weights, "decoder.layers." + std::to_string(cfg.strides.size() + 2),
                {cfg.widths.front(), cfg.channels, 7, 1, 3}),
          final_activation_(weights, "decoder.layers." + std::to_string(cfg.strides.size() + 1),
                            cfg.widths.front()) {
        for (size_t i = cfg.strides.size(); i > 0; --i) {
            const auto name = "decoder.layers." + std::to_string(cfg.strides.size() - i + 1);
            blocks_.emplace_back(weights, name, cfg.widths[i], cfg.widths[i - 1],
                                 cfg.strides[i - 1]);
        }
        auto span = ops::convolution_input_span(last_.geometry, {0, cfg.ratio});
        for (auto block = blocks_.rbegin(); block != blocks_.rend(); ++block) {
            for (auto unit = block->residual.rbegin(); unit != block->residual.rend(); ++unit)
                span = ops::convolution_input_span(unit->dilated.geometry, span);
            span = ops::convolution_input_span(block->upsample.geometry, span);
        }
        span = ops::convolution_input_span(first_.geometry, span);
        if (std::max(-span.first, span.second - 1) > cfg.halo)
            throw std::invalid_argument(
                "YuE2 VAE halo is shorter than the decoder receptive field");
    }
    TensorView forward(TensorView latents, ForwardContext::Mode mode) const {
        auto x = first_.forward(latents, mode);
        for (const auto &block : blocks_)
            x = block.forward(x, mode);
        final_activation_.forward(x, x, mode == ForwardContext::Execute);
        return last_.forward(x, mode);
    }
    int output_length(int frames) const {
        int samples = first_.geometry.output_length(frames);
        for (const auto &block : blocks_)
            samples = block.upsample.geometry.output_length(samples);
        return last_.geometry.output_length(samples);
    }
};
} // namespace

struct Vocoder::Impl {
    ModelLoader loader;
    VaeConfig config;
    Weights weights;
    Decoder decoder;

    Impl(const std::string &directory, int device)
        : loader(directory), config(loader.config()),
          weights(Device::cuda(device), Quantization::None, loader.open({{"", ""}}, {})),
          decoder(weights, config) {
        weights.load();
        weights.seal();
    }
};

Vocoder::Vocoder(const std::string &directory, int device)
    : impl_(std::make_unique<Impl>(directory, device)) {}
Vocoder::~Vocoder() = default;
int Vocoder::rate() const {
    return impl_->config.rate;
}
int Vocoder::ratio() const {
    return impl_->config.ratio;
}
size_t Vocoder::weight_bytes() const {
    return impl_->weights.size();
}
const std::vector<std::string> &Vocoder::checkpoint_files() const {
    return impl_->weights.checkpoint_files();
}
TensorView Vocoder::forward(TensorView latents, ForwardContext::Mode mode,
                            int workspace_frames) const {
    const auto &cfg = impl_->config;
    const auto &decoder = impl_->decoder;
    if (latents.rows <= workspace_frames || cfg.halo > (workspace_frames - 1) / 2)
        return decoder.forward(latents, mode);

    const int samples = decoder.output_length(latents.rows);
    const auto output = Tensor::scratch({samples, cfg.channels}, Type::F32);
    for (int start = 0; start < latents.rows;) {
        Tensor::Scope scratch;
        const int left = std::max(0, start - cfg.halo);
        const int right = left + std::min(workspace_frames, latents.rows - left);
        const int end = right == latents.rows ? right : right - cfg.halo;
        const auto tile = decoder.forward(latents.slice(left, right - left), mode);
        const int offset = start * cfg.ratio;
        const int count = std::min(end * cfg.ratio, samples) - offset;
        if (mode == ForwardContext::Execute)
            output.slice(offset, count).copy_(tile.slice((start - left) * cfg.ratio, count), true);
        start = end;
    }
    return output;
}

} // namespace tts::yue2
