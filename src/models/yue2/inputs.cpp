#include "models/yue2/model.h"
#include "core/input_fields.h"
#include <algorithm>
#include <cmath>

namespace {
struct Yue2Tokenizer;
extern "C" Yue2Tokenizer *yue2_tokenizer_new(const char *, char *, size_t);
extern "C" void yue2_tokenizer_free(Yue2Tokenizer *);
extern "C" uint32_t *yue2_tokenizer_encode(const Yue2Tokenizer *, const char *, size_t, size_t *,
                                           char *, size_t);
extern "C" void yue2_token_ids_free(uint32_t *, size_t);
extern "C" char *yue2_tokenizer_decode(const Yue2Tokenizer *, const int *, size_t, size_t *, char *, size_t);
extern "C" void yue2_text_free(char *, size_t);
} // namespace

namespace tts::yue2 {
namespace {
class Tokenizer {
    std::unique_ptr<Yue2Tokenizer, decltype(&yue2_tokenizer_free)> tokenizer_{nullptr,
                                                                              yue2_tokenizer_free};

  public:
    explicit Tokenizer(const std::string &path) {
        char error[1024]{};
        tokenizer_.reset(yue2_tokenizer_new(path.c_str(), error, sizeof(error)));
        if (!tokenizer_)
            throw std::runtime_error(error);
    }

    std::vector<uint32_t> encode(std::string_view text) const {
        if (text.empty())
            return {};
        char error[1024]{};
        size_t count = 0;
        auto *ids = yue2_tokenizer_encode(tokenizer_.get(), text.data(), text.size(), &count, error,
                                          sizeof(error));
        if (!ids)
            throw std::runtime_error(error);
        auto release = [count](uint32_t *p) { yue2_token_ids_free(p, count); };
        std::unique_ptr<uint32_t, decltype(release)> owned(ids, release);
        return {ids, ids + count};
    }

    std::string decode(const std::vector<int> &ids) const {
        if (ids.empty()) return {};
        char error[1024]{};
        size_t size = 0;
        auto *text = yue2_tokenizer_decode(tokenizer_.get(), ids.data(), ids.size(), &size,
                                          error, sizeof(error));
        if (!text) throw std::runtime_error(error);
        auto release = [size](char *value) { yue2_text_free(value, size); };
        std::unique_ptr<char, decltype(release)> owned(text, release);
        return {text, size};
    }
};

constexpr std::string_view direct_instruction =
    "Generate music with codec tokens from the given conditions.";

std::string_view instruction(std::string_view mode) {
    if (mode == "off") return direct_instruction;
    if (mode == "melody")
        return "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
    if (mode == "full")
        return "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";
    throw std::invalid_argument("cot must be off, melody or full");
}

std::vector<int> music_prompt(const Tokenizer &tokenizer, const Input &input, std::string_view mode,
                              bool conditioned, const std::vector<uint32_t> &score,
                              bool generate_score = false) {
    auto directive = instruction(mode);
    auto tokens = tokenizer.encode(conditioned
        ? std::string(directive) + "\n[Tags]\n" + input.instruction + "\n[Lyrics]\n" + input.text + "\n"
        : std::string(directive));
    std::vector<int> result;
    result.reserve(tokens.size() + score.size() + 4);
    result.push_back(text_end);
    result.insert(result.end(), tokens.begin(), tokens.end());
    if (conditioned || mode != "off") {
        result.push_back(abc_start);
        if (generate_score) return result;
        result.insert(result.end(), score.begin(), score.end());
        result.push_back(abc_end);
    }
    result.push_back(music_start);
    return result;
}

const MusicScore *music_score(const Input &input) {
    return input.reference ? dynamic_cast<const MusicScore *>(input.reference->features.get()) : nullptr;
}

} // namespace

struct Inputs::Impl {
    std::shared_ptr<const Tokenizer> tokenizer;
    std::vector<int> negative_prompt;
    int context, prompt_limit, rate, ratio;
    GenerationOptions score;
    int score_min_tokens;
    InputDefinition definition;

    Impl(const std::string &path, int batch, int capacity, int prompt, int cache_stride,
         int audio_frames, int sample_rate, int samples_per_frame, int min_tokens,
         GenerationOptions score_options, int score_min_tokens)
        : tokenizer(std::make_shared<Tokenizer>(path)),
          negative_prompt(music_prompt(*tokenizer, {}, "off", false, {})),
          context(capacity), prompt_limit(prompt), rate(sample_rate), ratio(samples_per_frame),
          score(score_options), score_min_tokens(score_min_tokens) {
        definition.vocabulary = codec_size;
        definition.eos = codec_size;
        definition.min_tokens = min_tokens;
        definition.max_branches = 2;
        definition.max_audio_frames = audio_frames;
        auto add_tokens = [&](const char *program, int lanes) {
            const int rows = lanes * prompt;
            InputBatch prefill;
            prefill.sequence = own_sequence(prefill, std::vector<int>(lanes, prompt));
            prefill.limits = {lanes, prompt, rows};
            prefill.uploads.push_back({"tokens", TensorView::metadata(rows, 1, Type::I32)});
            // Measure the page table uploaded by the runner for each packed prefill.
            prefill.uploads.push_back({"cache_blocks", TensorView::metadata(lanes, cache_stride, Type::I32)});
            definition.programs.push_back({program, std::move(prefill), {"done"}});
            InputBatch decode;
            decode.limits = {lanes, capacity, lanes};
            decode.sequence.shape = {lanes, 1, lanes};
            definition.programs.push_back({program, std::move(decode), {"done"}, ForwardMode::Decode});
            definition.programs.back().replay = ProgramSpec::Replay::Cache;
        };
        add_tokens("tokens", batch * definition.max_branches);
        add_tokens(score_program, batch);
        InputBatch audio;
        audio.limits = {batch, 1, batch};
        audio.sequence.shape = {batch, 1, batch};
        definition.programs.push_back({"waveform", std::move(audio), {"pcm", "audio_layout"}});
    }
};

Inputs::Inputs(const std::string &tokenizer, int batch, int context, int prompt_limit,
               int cache_stride, int audio_frames, int rate, int samples_per_frame, int min_tokens,
               GenerationOptions score, int score_min_tokens)
    : impl_(std::make_unique<Impl>(tokenizer, batch, context, prompt_limit, cache_stride,
                                  audio_frames, rate, samples_per_frame, min_tokens, score,
                                  score_min_tokens)) {}
Inputs::~Inputs() = default;
const InputDefinition &Inputs::definition() const {
    return impl_->definition;
}
decltype(ModelInfo::decode_tokens) Inputs::token_decoder() const {
    return [tokenizer = impl_->tokenizer](const std::vector<int> &ids) { return tokenizer->decode(ids); };
}

std::unique_ptr<RequestPreparation> Inputs::begin(const std::vector<Input> &requests,
                                                  const GenerationOptions &options) const {
    const auto &config = *impl_;
    if (requests.empty() || options.max_frames < 1 || options.max_frames > config.context ||
        options.sample_steps < 1 || options.sample_steps > max_ode_steps ||
        options.synthesis_mode == SynthesisMode::Offline || options.speed_factor != 1 ||
        options.dual_cfg || !std::isfinite(options.cfg_scale) || options.cfg_scale < 0 ||
        options.cfg_scale > 20 || options.top_k < 0 || options.top_k > codec_size + 1 ||
        !std::isfinite(options.temperature) || options.temperature < 0 ||
        !(options.top_p > 0 && options.top_p <= 1) || !std::isfinite(options.repetition_penalty) ||
        options.repetition_penalty <= 0)
        throw std::invalid_argument("invalid YuE2 streaming options");
    auto plan = std::make_unique<RequestPlan>();
    const auto *first_score = music_score(requests.front());
    const bool generate_score = first_score && first_score->result;
    if (generate_score && requests.size() != 1)
        throw std::invalid_argument("score generation accepts one input per request");
    plan->options = generate_score ? config.score : options;
    plan->options.seed = options.seed;
    plan->options.use_cuda_graph = options.use_cuda_graph;
    for (size_t index = 0; index < requests.size(); ++index) {
        const auto &request = requests[index];
        const auto *score = music_score(request);
        if (request.text.empty() || (request.reference && !score) || !request.text_split_method.empty() ||
            request.fragment_interval != 0)
            throw std::invalid_argument("YuE2 requires lyrics with optional style and ABC score");
        if ((score && score->result) != generate_score)
            throw std::invalid_argument("a request must generate either scores or songs");
        const std::string_view abc = score ? std::string_view(score->abc) : std::string_view{};
        const bool has_score = abc.find_first_not_of(" \t\r\n") != std::string_view::npos;
        const std::string_view mode = score && !score->mode.empty() ? std::string_view(score->mode)
            : generate_score || has_score ? "full" : "off";
        if (generate_score && (mode == "off" || !abc.empty()))
            throw std::invalid_argument("score generation accepts lyrics and style");
        if (!generate_score && (mode == "off") == has_score)
            throw std::invalid_argument("melody and full mode require ABC when synthesizing a song");
        const auto score_tokens = has_score ? config.tokenizer->encode(abc) : std::vector<uint32_t>{};
        auto positive = music_prompt(*config.tokenizer, request, mode, true, score_tokens, generate_score);
        auto packed = positive;
        GenerationInput planned;
        GenerationSegment segment;
        segment.lengths.push_back(int(positive.size()));
        if (plan->options.cfg_scale != 1) {
            const auto negative = mode == "off" ? config.negative_prompt
                : music_prompt(*config.tokenizer, request, mode, false, score_tokens);
            segment.lengths.push_back(int(negative.size()));
            packed.insert(packed.end(), negative.begin(), negative.end());
        }
        const int longest = *std::max_element(segment.lengths.begin(), segment.lengths.end());
        if (longest > config.prompt_limit || longest >= config.context)
            throw std::invalid_argument("YuE2 prompt exceeds the initialized context");
        segment.max_tokens = std::min(plan->options.max_frames, config.context - longest);
        if (generate_score) {
            // Leave room for the closing ABC delimiter and the first music token.
            segment.max_tokens = std::min(segment.max_tokens, config.prompt_limit - longest - 2);
            if (segment.max_tokens < 1)
                throw std::invalid_argument("lyrics and style leave no room for a score");
            score->result->prepare(size_t(segment.max_tokens));
            planned.token_output = GenerationInput::TokenOutput{score_program, config.score_min_tokens,
                                                                 score->result};
        }
        for (int length : segment.lengths)
            segment.capacities.push_back(length + segment.max_tokens);
        segment.seed = request_seed(options.seed, index);
        auto &input = segment.input;
        input.sequence = own_sequence(input, segment.lengths);
        input.limits = {int(segment.lengths.size()), longest, int(packed.size())};
        input.uploads.push_back({"tokens", own_integers(input, packed)});
        if (generate_score) {
            planned.segments.push_back(std::move(segment));
            plan->inputs.push_back(std::move(planned));
            continue;
        }
        auto &audio = segment.audio;
        audio.limits = {1, 1, 1};
        audio.sequence.shape = {1, 1, 1};
        audio.bindings = {{"prompt", own_integers(audio, positive)},
                          {"prompt_length", own_integers(audio, {int(positive.size())})},
                          {"steps", own_integers(audio, {options.sample_steps})}};
        planned.windows = SynthesisWindows::resolve(
            options,
            {max_window_core + window_future + 1, max_window_core + window_future, window_core,
             window_future, 0, window_left, window_fade, double(config.rate) / config.ratio},
            1);
        // Lookahead is part of the window capacity, not its playback advance.
        planned.windows.maximum = max_window_core;
        planned.segments.push_back(std::move(segment));
        plan->inputs.push_back(std::move(planned));
    }
    return std::make_unique<ImmediatePreparation>(std::move(plan));
}

std::unique_ptr<ReferencePreparation>
Inputs::begin_reference(const std::vector<float> &, std::string, const std::string &) const {
    throw std::invalid_argument("YuE2 does not consume reference audio");
}
std::shared_ptr<const Reference> Inputs::finish_reference(ReferencePlan &, HostResults) const {
    throw std::logic_error("YuE2 has no reference program");
}

} // namespace tts::yue2
