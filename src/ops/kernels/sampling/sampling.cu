#include "runtime/cuda_context.h"
#include "ops/sampling.h"
#include "ops/kernels/common/cuda_math.cuh"
#include "core/tensor_storage.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <curand_kernel.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
namespace tts {
namespace {
// PyTorch CUDA exponential_ maps full-vocabulary ids to Philox float4 draws.
__device__ inline float exponential_noise(SamplingRng random, int token, int random_threads) {
    curandStatePhilox4_32_10_t state;
    curand_init(random.seed, token % random_threads,
                random.offset + uint64_t(token / (random_threads * 4)) * 4, &state);
    const float4 values = curand_uniform4(&state);
    const int component = token / random_threads % 4;
    const float uniform =
        component < 2 ? (component ? values.y : values.x) : (component == 2 ? values.z : values.w);
    return uniform >= 1.f - FLT_EPSILON / 2 ? FLT_EPSILON / 2 : -logf(uniform);
}

template <class T>
__device__ float multinomial_score(float probability, SamplingRng random, int token, int threads) {
    return rounded<T>(probability / rounded<T>(exponential_noise(random, token, threads)));
}

__device__ inline void advance_random(SamplingRng &random, int vocabulary, int threads) {
    random.offset += uint64_t((vocabulary - 1) / (threads * 4) + 1) * 4;
}

inline int random_threads(int resident_threads, int vocabulary) {
    return int(std::min((int64_t(vocabulary) + 255) / 256, int64_t(resident_threads / 256))) * 256;
}
} // namespace

struct LogitMaximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};
template <class T>
__global__ void multinomial_kernel(const T *probabilities, int rows_stride, int vocabulary,
                                    int64_t *indices, SamplingRng *random_states, int threads) {
    using Candidate = cub::KeyValuePair<int, float>;
    using Select = cub::BlockReduce<Candidate, 256>;
    __shared__ typename Select::TempStorage storage;
    int row = blockIdx.x;
    SamplingRng random = random_states[row];
    Candidate best{INT_MAX, -INFINITY};
    for (int token = threadIdx.x; token < vocabulary; token += blockDim.x)
        best = cub::ArgMax{}(best, Candidate{token,
            multinomial_score<T>(f(probabilities[size_t(row) * rows_stride + token]), random, token, threads)});
    best = Select(storage).Reduce(best, cub::ArgMax{});
    if (!threadIdx.x) {
        indices[row] = best.key;
        advance_random(random_states[row], vocabulary, threads);
    }
}
void ops::multinomial(TensorView probabilities, TensorView indices, TensorView random_states) {
    auto &cuda = execution_context(probabilities, {indices, random_states});
    if (probabilities.rows < 1 || probabilities.cols < 1 ||
        indices.type != Type::I64 || indices.rows != probabilities.rows || indices.cols != 1 || !indices.dense() ||
        random_states.type != Type::I64 || random_states.rows != probabilities.rows || random_states.cols != 2 || !random_states.dense() ||
        probabilities.overlaps(indices) || probabilities.overlaps(random_states) || indices.overlaps(random_states))
        throw std::invalid_argument("multinomial probability/output/RNG shape or storage mismatch");
    auto launch = [&](auto value) {
        using T = decltype(value);
        multinomial_kernel<<<probabilities.rows, 256, 0, cuda.stream>>>(probabilities.ptr<T>(),
            probabilities.ld(), probabilities.cols, indices.ptr<int64_t>(), random_states.ptr<SamplingRng>(),
            random_threads(cuda.resident_threads, probabilities.cols));
    };
    if (probabilities.type == Type::BF16) launch(bf16{});
    else if (probabilities.type == Type::F16) launch(__half{});
    else if (probabilities.type == Type::F32) launch(float{});
    else throw std::invalid_argument("multinomial requires F32, F16 or BF16 probabilities");
}
template <class T>
__device__ float guided_logit(const T *logits, int vocab, int b, int batch, int branches, int cb,
                              int id, float cfg, float cfg_ref, float cfg_ins, float penalty,
                              const int *seen, SamplingLayout layout,
                              const int *logit_rows = nullptr, bool suppress_eos = false,
                              float *raw = nullptr) {
    if (raw) *raw = -INFINITY;
    if (id >= vocab || !(id < layout.entries || (cb == 0 && id == layout.eos && !suppress_eos)))
        return -INFINITY;
    float v = f(logits[(logit_rows ? logit_rows[0] : b) * vocab + id]);
    if (branches == 2) {
        float u = f(logits[(logit_rows ? logit_rows[1] : batch + b) * vocab + id]);
        v = u + cfg * (v - u);
    }
    if (branches == 3) {
        float r = f(logits[(logit_rows ? logit_rows[1] : batch + b) * vocab + id]),
              ins = f(logits[(logit_rows ? logit_rows[2] : 2 * batch + b) * vocab + id]);
        v = v + cfg_ref * (r - v) + cfg_ins * (ins - v);
    }
    if (raw) *raw = v;
    if (cb == 0 && id < layout.entries && seen && seen[b * layout.entries + id])
        v = v < 0 ? v * penalty : v / penalty;
    return v;
}
template <class T>
__device__ void greedy(const T *logits, int vocab, int *codes, int batch, int branches, int cb,
                       float cfg, int *done, float cfg_ref, float cfg_ins, float penalty, int *seen,
                       SamplingLayout layout, int b, const int *logit_rows, bool suppress_eos = false) {
    __shared__ float vals[8];
    __shared__ int ids[8];
    int id = 0;
    float val = -INFINITY;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = guided_logit(logits, vocab, b, batch, branches, cb, i, cfg, cfg_ref, cfg_ins,
                               penalty, seen, layout, logit_rows, suppress_eos);
        if (v > val || (v == val && i < id)) {
            val = v;
            id = i;
        }
    }
    for (int d = 16; d; d /= 2) {
        float v = __shfl_down_sync(0xffffffff, val, d);
        int i = __shfl_down_sync(0xffffffff, id, d);
        if (v > val || (v == val && i < id)) {
            val = v;
            id = i;
        }
    }
    if (threadIdx.x % 32 == 0) {
        vals[threadIdx.x / 32] = val;
        ids[threadIdx.x / 32] = id;
    }
    __syncthreads();
    if (!threadIdx.x) {
        for (int j = 0; j < 8; j++)
            if (vals[j] > val || (vals[j] == val && ids[j] < id)) {
                val = vals[j];
                id = ids[j];
            }
        if (cb == 0 && id == layout.eos) {
            done[b] = 1;
            id = 0;
        }
        if (cb == 0 && !done[b] && seen)
            seen[b * layout.entries + id] = 1;
        codes[b * layout.codebooks + cb] = id;
    }
}
template <class T>
__global__ void greedy_kernel(const T *logits, int vocab, int *codes, int batch, int branches,
                              int cb, float cfg, int *done, float cfg_ref, float cfg_ins,
                              float penalty, int *seen, SamplingLayout layout) {
    greedy(logits, vocab, codes, batch, branches, cb, cfg, done, cfg_ref, cfg_ins, penalty, seen,
           layout, int(blockIdx.x), nullptr);
}
template <class T>
__global__ void sample_kernel(const T *logits, int vocab, int *codes, SamplingRng *rng, int batch,
                              int branches, int cb, float cfg, float temp, int topk, int *done,
                              float topp, float cfg_ref, float cfg_ins, float penalty, int *seen,
                              SamplingLayout layout, const SamplingRow *rows, int random_threads) {
    using Sort = cub::BlockRadixSort<float, 256, 16, int>;
    using Reduce = cub::BlockReduce<float, 256>;
    using Candidate = cub::KeyValuePair<int, float>;
    using Select = cub::BlockReduce<Candidate, 256>;
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Reduce::TempStorage reduce;
        typename Select::TempStorage select;
        struct {
            float values[4096];
            int ids[4096];
        } ordered;
    } storage;
    __shared__ int candidates;
    int b = blockIdx.x;
    int *batch_done = rows ? done : nullptr;
    const int *logit_rows = nullptr;
    bool suppress_eos = false, eos_on_argmax = false, nucleus_before_temperature = false,
         include_threshold_token = true;
    if (rows) {
        const auto &row = rows[b];
        if (!row.codes) {
            if (!threadIdx.x && cb == 0 && batch_done)
                batch_done[b] = 1;
            return;
        }
        const auto &params = cb == 0 ? row.backbone : row.depth;
        codes = row.codes;
        done = row.done;
        seen = cb == 0 ? row.seen : nullptr;
        rng = row.rng;
        branches = row.branches;
        cfg = row.cfg;
        cfg_ref = row.cfg_ref;
        cfg_ins = row.cfg_ins;
        penalty = row.penalty;
        temp = params.temperature;
        topp = params.top_p;
        topk = params.top_k;
        nucleus_before_temperature = params.nucleus_before_temperature;
        include_threshold_token = params.include_threshold_token;
        logit_rows = row.logits;
        suppress_eos = cb == 0 && row.generated && *row.generated < row.eos_min_tokens;
        eos_on_argmax = cb == 0 && row.eos_on_argmax && !suppress_eos;
        b = 0;
    }
    if (temp == 0 && !eos_on_argmax) {
        greedy(logits, vocab, codes, batch, branches, cb, cfg, done, cfg_ref, cfg_ins, penalty,
               seen, layout, b, logit_rows, suppress_eos);
        if (!threadIdx.x && cb == 0 && batch_done)
            batch_done[blockIdx.x] = *done;
        return;
    }
    float values[16];
    int ids[16];
    float raw_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int id = threadIdx.x * 16 + j;
        ids[j] = id;
        float raw;
        values[j] = guided_logit(logits, vocab, b, batch, branches, cb, id, cfg, cfg_ref, cfg_ins,
                                 penalty, seen, layout, logit_rows, suppress_eos, &raw);
        if (nucleus_before_temperature) values[j] = rounded<T>(values[j]);
        else if (temp > 0) values[j] /= temp;
        if (id != layout.eos) raw_max = fmaxf(raw_max, raw);
    }
    if (eos_on_argmax) {
        raw_max = Reduce(storage.reduce).Reduce(raw_max, LogitMaximum{});
        __shared__ bool stop;
        if (!threadIdx.x) {
            // EOS follows all normal entries, so ties select the normal token,
            // matching the first-index rule of argmax.
            stop = guided_logit(logits, vocab, b, batch, branches, cb, layout.eos, cfg,
                cfg_ref, cfg_ins, 1, nullptr, layout, logit_rows) > raw_max;
            if (stop) {
                done[b] = 1;
                codes[b * layout.codebooks + cb] = 0;
                if (batch_done) batch_done[blockIdx.x] = 1;
            }
        }
        __syncthreads();
        if (stop) return;
    }
    if (temp == 0) {
        greedy(logits, vocab, codes, batch, branches, cb, cfg, done, cfg_ref, cfg_ins, penalty,
               seen, layout, b, logit_rows, suppress_eos);
        if (!threadIdx.x && cb == 0 && batch_done) batch_done[blockIdx.x] = *done;
        return;
    }
    Sort(storage.sort).SortDescending(values, ids);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; j++) {
        storage.ordered.values[threadIdx.x * 16 + j] = values[j];
        storage.ordered.ids[threadIdx.x * 16 + j] = ids[j];
    }
    __syncthreads();
    if (!threadIdx.x) {
        auto *v = storage.ordered.values;
        int valid = layout.entries + (cb == 0 && !suppress_eos ? 1 : 0),
            limit = valid, k = topk > 0 ? min(topk, valid) : valid;
        if (!nucleus_before_temperature && cb == 0)
            while (k < valid && v[k] == v[k - 1]) ++k;
        float sum = 0, maximum = v[0];
        if (nucleus_before_temperature && topp < 1.f) {
            // Some models apply nucleus filtering to the original distribution,
            // before temperature/top-k, and exclude the threshold-crossing token.
            for (int i = 0; i < valid; ++i) sum += expf(v[i] - maximum);
            float cumulative = 0;
            int keep = 0;
            for (int i = 0; i < valid; ++i) {
                cumulative += rounded<T>(expf(v[i] - maximum) / sum);
                if (rounded<T>(cumulative) > topp) {
                    if (include_threshold_token) ++keep;
                    break;
                }
                ++keep;
            }
            limit = max(1, keep);
        }
        if (nucleus_before_temperature) {
            temp = fmaxf(temp, 1.e-5f);
            k = topk > 0 ? min(topk, limit) : limit;
            float pivot = rounded<T>(v[k - 1] / temp);
            while (k < limit && rounded<T>(v[k] / temp) == pivot) ++k;
        }
        sum = 0;
        float scaled_maximum = rounded<T>(maximum / temp);
        for (int i = 0; i < k; i++) {
            v[i] = expf(nucleus_before_temperature
                ? rounded<T>(v[i] / temp) - scaled_maximum : v[i] - maximum);
            sum += v[i];
        }
        if (!nucleus_before_temperature && topp < 1.f) {
            float cumulative = 0;
            int keep = 0;
            do {
                cumulative += v[keep++];
            } while (keep < k && cumulative < topp * sum);
            k = keep;
            sum = cumulative;
        }
        if (nucleus_before_temperature) {
            float total = 0;
            for (int i = 0; i < k; ++i) {
                v[i] = rounded<T>(v[i] / sum);
                total += v[i];
            }
            sum = total;
        }
        candidates = k;
    }
    __syncthreads();
    const SamplingRng random = rng[b];
    Candidate best{INT_MAX, -INFINITY};
    for (int index = threadIdx.x; index < candidates; index += blockDim.x) {
        int token = storage.ordered.ids[index];
        float probability = storage.ordered.values[index];
        float score = nucleus_before_temperature
            ? multinomial_score<T>(probability, random, token, random_threads)
            : multinomial_score<float>(probability, random, token, random_threads);
        best = cub::ArgMax{}(best, Candidate{token, score});
    }
    // Every thread has consumed the ordered values before reduction reuses them.
    __syncthreads();
    best = Select(storage.select).Reduce(best, cub::ArgMax{});
    if (!threadIdx.x) {
        advance_random(rng[b], vocab, random_threads);
        int chosen = best.key;
        if (cb == 0 && chosen == layout.eos) {
            done[b] = 1;
            chosen = 0;
        }
        if (cb == 0 && !done[b] && seen)
            seen[b * layout.entries + chosen] = 1;
        codes[b * layout.codebooks + cb] = chosen;
        if (cb == 0 && batch_done)
            batch_done[blockIdx.x] = *done;
    }
}
void sample( TensorView logits, SamplingLayout layout, int *codes,
            SamplingRng *rng, int batch, int branches, int cb, float cfg, float temp, int topk,
            int *done, float topp, float cfg_ref, float cfg_ins, float penalty, int *seen,
            const SamplingRow *rows) {
    const auto &cuda = execution_context(logits);
    const auto stream = cuda.stream;
    if (layout.codebooks < 1 || cb < 0 || cb >= layout.codebooks || layout.entries < 1 ||
        layout.entries > logits.cols ||
        (cb == 0 && (layout.eos < layout.entries || layout.eos >= logits.cols)) ||
        ((temp != 0 || rows) && logits.cols > 4096))
        throw std::invalid_argument("sampling layout exceeds logits or the block-sort capacity");
    if (logits.type != Type::BF16 && logits.type != Type::F16 && logits.type != Type::F32)
        throw std::invalid_argument("invalid sampling dtype");
    auto launch = [&](auto value) {
        using T = decltype(value);
        if (temp == 0 && !rows)
            greedy_kernel<<<batch, 256, 0, stream>>>(logits.ptr<T>(), logits.cols, codes, batch,
                branches, cb, cfg, done, cfg_ref, cfg_ins, penalty, seen, layout);
        else
            sample_kernel<<<batch, 256, 0, stream>>>(logits.ptr<T>(), logits.cols, codes, rng, batch,
                branches, cb, cfg, temp, topk, done, topp, cfg_ref, cfg_ins, penalty, seen, layout, rows,
                random_threads(cuda.resident_threads, logits.cols));
    };
    if (logits.type == Type::BF16) launch(bf16{});
    else if (logits.type == Type::F16) launch(__half{});
    else launch(float{});
}

namespace {
constexpr int threads = 256;

__device__ int token_id(int candidate, ops::NucleusSampling config) {
    return candidate ? config.first_token + candidate - 1 : config.eos_token;
}

struct TokenLogits {
    const bf16 *values, *end;
    int stride, end_stride;
    bool round_probabilities;
    __device__ float at(int row, int token) const {
        if (end && !token) return f(end[size_t(row) * end_stride]);
        return f(values[size_t(row) * stride + token - int(end != nullptr)]);
    }
};

__device__ float guided_score(TokenLogits logits, const SamplingRow &request, int token) {
    float score = logits.at(request.logits[0], token);
    if (request.branches == 2) {
        const float other = logits.at(request.logits[1], token);
        score = rounded<bf16>(other + rounded<bf16>(request.cfg * rounded<bf16>(score - other)));
    }
    return score;
}

__device__ float scale_score(float score, float temperature, bool round_probabilities) {
    if (temperature <= 0 || temperature == 1) return score;
    return round_probabilities ? rounded<bf16>(score / temperature) : score / temperature;
}

__global__ void score_tokens(TokenLogits logits, int vocabulary,
                             const SamplingRow *rows, float *scores, int *ids, int *offsets) {
    const int row = blockIdx.y;
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= vocabulary)
        return;
    if (token == 0) {
        offsets[row] = row * vocabulary;
        if (row + 1 == gridDim.y)
            offsets[row + 1] = (row + 1) * vocabulary;
    }
    const auto &request = rows[row];
    float score = -INFINITY;
    if (request.codes && (token || *request.generated >= request.eos_min_tokens)) {
        score =
            scale_score(guided_score(logits, request, token), request.backbone.temperature, logits.round_probabilities);
        if (!isfinite(score))
            score = -INFINITY;
    }
    const int index = row * vocabulary + token;
    scores[index] = score;
    ids[index] = token;
}

__global__ void penalize_history(TokenLogits logits, float *scores, int vocabulary,
                                 const SamplingRow *rows, int window) {
    const int row = blockIdx.x;
    const auto &request = rows[row];
    if (!request.codes || request.penalty == 1)
        return;
    const int recent = min(*request.generated, window);
    for (int i = int(threadIdx.x) - recent; i < 0; i += int(blockDim.x)) {
        const int code = request.codes[i];
        int first = -recent;
        while (request.codes[first] != code)
            ++first;
        if (first != i)
            continue;
        int frequency = 1;
        for (int j = i + 1; j < 0; ++j)
            frequency += request.codes[j] == code;
        const int token = code + 1;
        const float alpha = logits.round_probabilities
            ? rounded<bf16>(powf(rounded<bf16>(request.penalty), frequency))
            : powf(request.penalty, frequency);
        float score = guided_score(logits, request, token);
        score = score < 0 ? score * alpha : score / alpha;
        if (logits.round_probabilities) score = rounded<bf16>(score);
        score = scale_score(score, request.backbone.temperature, logits.round_probabilities);
        scores[row * vocabulary + token] = isfinite(score) ? score : -INFINITY;
    }
}

struct AddProbability {
    __device__ bf16 operator()(bf16 a, bf16 b) const {
        return r<bf16>(f(a) + f(b));
    }
};

__global__ void probabilities(const float *scores, const SamplingRow *rows, bf16 *probability,
                              int *limits, int vocabulary) {
    __shared__ int limit;
    __shared__ float maximum, normalizer;
    const int row = blockIdx.x;
    const auto &request = rows[row];
    scores += size_t(row) * vocabulary;
    probability += size_t(row) * vocabulary;
    if (!threadIdx.x) {
        limit = 0;
        if (request.codes && request.backbone.temperature > 0 && isfinite(scores[0])) {
            const int valid = vocabulary - int(*request.generated < request.eos_min_tokens);
            const int top_k = request.backbone.top_k;
            limit = top_k ? min(top_k, valid) : valid;
            while (limit < valid && scores[limit] == scores[limit - 1])
                ++limit;
            maximum = scores[0];
            normalizer = 0;
            for (int i = 0; i < limit; ++i)
                normalizer += expf(scores[i] - maximum);
        }
        limits[row] = limit;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < vocabulary; i += blockDim.x)
        probability[i] = r<bf16>(i < limit ? expf(scores[i] - maximum) / normalizer : 0);
}

__device__ bool in_nucleus(int rank, const bf16 *probability, const bf16 *cumulative,
                           float cutoff, int min_candidates) {
    return rank < min_candidates || rounded<bf16>(f(cumulative[rank]) - f(probability[rank])) <= cutoff;
}

__global__ void choose_tokens(const float *scores, const int *ids, const SamplingRow *rows,
                              int *done, const bf16 *probability, const bf16 *cumulative,
                              const int *limits, int vocabulary, int rng_threads,
                              ops::NucleusSampling config) {
    using Candidate = cub::KeyValuePair<int, float>;
    using Select = cub::BlockReduce<Candidate, threads>;
    __shared__ typename Select::TempStorage reduction;
    __shared__ float normalizer;
    const int row = blockIdx.x;
    const auto &request = rows[row];
    if (!request.codes) {
        if (!threadIdx.x)
            done[row] = 1;
        return;
    }
    const size_t offset = size_t(row) * vocabulary;
    scores += offset;
    ids += offset;
    probability += offset;
    cumulative += offset;
    int selected = isfinite(scores[0]) ? ids[0] : 0;
    const int limit = limits[row];
    if (limit) {
        const float maximum = scores[0];
        const float top_p = request.backbone.top_p;
        const float cutoff = top_p < 1 ? rounded<bf16>(top_p) : INFINITY;
        if (!threadIdx.x) {
            normalizer = 0;
            for (int i = 0; i < limit; ++i)
                if (in_nucleus(i, probability, cumulative, cutoff, config.min_candidates))
                    normalizer += expf(scores[i] - maximum);
        }
        __syncthreads();
        const SamplingRng random = *request.rng;
        Candidate best{INT_MAX, -INFINITY};
        for (int i = threadIdx.x; i < limit; i += blockDim.x) {
            if (!in_nucleus(i, probability, cumulative, cutoff, config.min_candidates))
                continue;
            const int token = ids[i];
            const float mass = rounded<bf16>(expf(scores[i] - maximum) / normalizer);
            const float key = multinomial_score<bf16>(mass, random, token_id(token, config), rng_threads);
            best = cub::ArgMax{}(best, Candidate{token, key});
        }
        best = Select(reduction).Reduce(best, cub::ArgMax{});
        if (!threadIdx.x) {
            selected = best.key;
            advance_random(*request.rng, config.vocabulary_size, rng_threads);
        }
    }
    if (!threadIdx.x) {
        *request.done = done[row] = selected == 0;
        if (selected)
            *request.codes = selected - 1;
    }
}

__global__ void choose_float_nucleus(const float *scores, const int *ids, const SamplingRow *rows,
                             int *done, int vocabulary, int rng_threads, ops::NucleusSampling config) {
    using Candidate = cub::KeyValuePair<int, float>;
    using Select = cub::BlockReduce<Candidate, threads>;
    __shared__ typename Select::TempStorage reduction;
    __shared__ int retained;
    const int row = blockIdx.x;
    const auto &request = rows[row];
    if (!request.codes) {
        if (!threadIdx.x) done[row] = 1;
        return;
    }
    scores += size_t(row) * vocabulary;
    ids += size_t(row) * vocabulary;
    int selected = isfinite(scores[0]) ? ids[0] : 0;
    if (request.backbone.temperature > 0 && isfinite(scores[0])) {
        const float maximum = scores[0];
        if (!threadIdx.x) {
            const int top_k = request.backbone.top_k;
            int limit = top_k ? min(top_k, vocabulary) : vocabulary;
            while (limit < vocabulary && scores[limit] == scores[limit - 1]) ++limit;
            float total = 0;
            for (int i = 0; i < limit; ++i) total += expf(scores[i] - maximum);
            const float cutoff = request.backbone.top_p * total;
            float cumulative = 0;
            retained = 0;
            do { cumulative += expf(scores[retained++] - maximum); }
            while (retained < limit && (retained < config.min_candidates || cumulative <= cutoff) &&
                   isfinite(scores[retained]));
        }
        __syncthreads();
        const SamplingRng random = *request.rng;
        Candidate best{INT_MAX, -INFINITY};
        for (int i = threadIdx.x; i < retained; i += blockDim.x) {
            const int token = ids[i];
            const float key = multinomial_score<float>(expf(scores[i] - maximum), random,
                                                       token_id(token, config), rng_threads);
            best = cub::ArgMax{}(best, Candidate{token, key});
        }
        best = Select(reduction).Reduce(best, cub::ArgMax{});
        if (!threadIdx.x) {
            selected = best.key;
            advance_random(*request.rng, config.vocabulary_size, rng_threads);
        }
    }
    if (!threadIdx.x) {
        *request.done = done[row] = selected == 0;
        if (selected) *request.codes = selected - 1;
    }
}
} // namespace

void ops::sample_nucleus(TensorView logits, TensorView eos_logits, TensorView rows, TensorView done,
                         NucleusSampling config, bool execute) {
    const auto &cuda = execution_context();
    const auto stream = cuda.stream;
    const bool separate_eos = eos_logits.numel() != 0;
    const int batch = rows.rows;
    const int64_t candidates = int64_t(logits.cols) + int(separate_eos);
    if (batch < 1 || candidates < 2 || candidates > INT32_MAX / batch ||
        config.first_token < 0 || config.eos_token < 0 || config.eos_token >= config.vocabulary_size ||
        config.first_token + candidates - 2 >= config.vocabulary_size ||
        config.repetition_window < 0 || config.min_candidates < 1 ||
        logits.type != Type::BF16 || (separate_eos &&
            (eos_logits.type != Type::BF16 || eos_logits.cols != 1 || eos_logits.rows != logits.rows)))
        throw std::invalid_argument("invalid nucleus sampling layout");
    const int vocabulary = int(candidates);
    const auto scores = Tensor::scratch({batch, vocabulary}, Type::F32);
    const auto sorted = Tensor::scratch({batch, vocabulary}, Type::F32);
    const auto ids = Tensor::scratch({batch, vocabulary}, Type::I32);
    const auto selected = Tensor::scratch({batch, vocabulary}, Type::I32);
    const auto offsets = Tensor::scratch({batch + 1, 1}, Type::I32);
    const auto probability = config.round_probabilities ? Tensor::scratch({batch, vocabulary}, Type::BF16) : TensorView{};
    const auto cumulative = config.round_probabilities ? Tensor::scratch({batch, vocabulary}, Type::BF16) : TensorView{};
    const auto limits = config.round_probabilities ? Tensor::scratch({batch, 1}, Type::I32) : TensorView{};
    size_t sort_bytes = 0, scan_bytes = 0;
    auto sort = [&](void *temporary) {
        return cub::DeviceSegmentedRadixSort::SortPairsDescending(
            temporary, sort_bytes, scores.ptr<float>(), sorted.ptr<float>(), ids.ptr<int>(),
            selected.ptr<int>(), batch * vocabulary, batch, offsets.ptr<int>(),
            offsets.ptr<int>() ? offsets.ptr<int>() + 1 : nullptr, 0, 32, stream);
    };
    auto scan = [&](void *temporary, int row) {
        return cub::DeviceScan::InclusiveScan(
            temporary, scan_bytes, probability.slice(row).ptr<bf16>(),
            cumulative.slice(row).ptr<bf16>(), AddProbability{}, vocabulary, stream);
    };
    CUDA(sort(nullptr));
    if (config.round_probabilities) CUDA(scan(nullptr, 0));
    const size_t scratch_bytes = std::max(sort_bytes, scan_bytes);
    if (scratch_bytes > INT32_MAX)
        throw std::overflow_error("nucleus sampling workspace exceeds tensor limits");
    const auto temporary = Tensor::scratch({int(scratch_bytes), 1}, Type::I8);
    if (!execute)
        return;

    const auto *requests = rows.ptr<SamplingRow>();
    const TokenLogits input{logits.ptr<bf16>(), eos_logits.ptr<bf16>(), logits.ld(), eos_logits.ld(), config.round_probabilities};
    score_tokens<<<dim3((vocabulary + threads - 1) / threads, batch), threads, 0, stream>>>(
        input, vocabulary, requests, scores.ptr<float>(), ids.ptr<int>(),
        offsets.ptr<int>());
    penalize_history<<<batch, threads, 0, stream>>>(input, scores.ptr<float>(), vocabulary,
                                                    requests, config.repetition_window);
    CUDA(sort(temporary.data));
    if (!config.round_probabilities) {
        choose_float_nucleus<<<batch, threads, 0, stream>>>(sorted.ptr<float>(), selected.ptr<int>(), requests,
            done.ptr<int>(), vocabulary, random_threads(cuda.resident_threads, config.vocabulary_size), config);
        CUDA(cudaGetLastError());
        return;
    }
    probabilities<<<batch, threads, 0, stream>>>(
        sorted.ptr<float>(), requests, probability.ptr<bf16>(), limits.ptr<int>(), vocabulary);
    // The BF16 probability path uses the same scan precision as torch.cumsum.
    for (int row = 0; row < batch; ++row)
        CUDA(scan(temporary.data, row));
    choose_tokens<<<batch, threads, 0, stream>>>(
        sorted.ptr<float>(), selected.ptr<int>(), requests, done.ptr<int>(),
        probability.ptr<bf16>(), cumulative.ptr<bf16>(), limits.ptr<int>(), vocabulary,
        random_threads(cuda.resident_threads, config.vocabulary_size), config);
    CUDA(cudaGetLastError());
}
} // namespace tts
