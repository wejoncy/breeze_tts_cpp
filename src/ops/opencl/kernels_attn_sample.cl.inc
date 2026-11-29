R"OCL(
// ---------- KV Cache Resolver + WriteQKV + FlashAttention + Exact Parallel Sampling ----------
typedef struct {
    __global void *ck;
    __global void *cv;
    __global const int *bt;
    int p, seq_base_p, bstride, lane, mode, valid;
} KvCtx;

static inline KvCtx resolve_kv_ctx(
    int row, int b, int t, int slot, int fixed_position,
    __global void *k_base, __global void *v_base,
    __global const int *pos_arr, int has_pos,
    __global const int *cu_seqlens, int has_cu, int has_rp,
    __global const ClCacheSeq *seqs, int has_seqs, int layer, int has_pages,
    __global const int *block_table, int has_bt, int block_stride, int ring)
{
    KvCtx c;
    c.ck = k_base; c.cv = v_base;
    c.bt = has_bt ? block_table : 0;
    c.bstride = block_stride; c.lane = b + slot;
    c.mode = (has_bt || has_pages) ? 1 : (ring ? 2 : 0);
    c.p = has_rp ? t : ((has_pos ? pos_arr[b] : fixed_position) + t);
    c.seq_base_p = has_rp ? (c.p - (has_cu ? (row - cu_seqlens[b]) : 0)) : (has_pos ? pos_arr[b] : fixed_position);
    c.valid = 1;
    if (has_seqs) {
        ClCacheSeq seq = seqs[b];
        if (!seq.position) { c.valid = 0; return c; }
        if (!has_pages) {
            c.ck = (__global char *)seq.keys + (size_t)layer * (size_t)seq.layer_bytes;
            c.cv = (__global char *)seq.values + (size_t)layer * (size_t)seq.layer_bytes;
        }
        c.seq_base_p = ((__global const int *)seq.position)[0];
        c.p = c.seq_base_p + t;
        c.bt = (__global const int *)seq.blocks;
        c.bstride = 0; c.lane = 0;
        c.mode = (c.bt || has_pages) ? 1 : (ring ? 2 : 0);
    }
    return c;
}

static inline __global void *resolve_kv_row(
    __global void *base, int dtype, int mode, int lane, int pos, int cap, int width,
    __global const int *block_table, int block_stride, int page_size, int page_shift,
    __global const ulong *pages, int layer, ulong page_layer_bytes)
{
    size_t elem = (dtype == 0) ? 4 : 2;
    if (mode == 1) {
        int page = block_table[lane * block_stride + (pos >> page_shift)];
        int off = pos & (page_size - 1);
        if (pages)
            return (__global char *)pages[page] + (size_t)layer * (size_t)page_layer_bytes + (size_t)off * (size_t)width * elem;
        return (__global char *)base + ((size_t)page * (size_t)page_size + (size_t)off) * (size_t)width * elem;
    }
    size_t row = (size_t)lane * (size_t)cap + (size_t)(mode == 2 ? (pos % cap) : pos);
    return (__global char *)base + row * (size_t)width * elem;
}

// 1 subgroup per (row, head) for Q, K, V (dynamic nsg/WG & dynamic SLM for any head_dim and any GPU).
TTS_REQD_SG
__kernel void write_qkv_kernel(
    __global const void *in, int in_ld, int dtype,
    __global void *q_out, int q_ld,
    __global void *k_base, __global void *v_base,
    __global const int *pos_arr, int has_pos,
    int batch, int time, int slot, int cap, int nh, int nk, int dim,
    __global const void *qn, int has_qn, __global const void *kn, int has_kn,
    float eps, int gemma,
    __global const void *rope, int rope_ld, int has_rope,
    __global const void *bias, int has_bias,
    int fixed_position,
    __global const int *row_batch, int has_rb,
    __global const int *row_pos, int has_rp,
    __global const ClCacheSeq *seqs, int has_seqs,
    int layer, __global const ulong *key_pages, __global const ulong *val_pages, int has_pages,
    ulong page_layer_bytes,
    __global const int *block_table, int has_bt, int block_stride, int page_size, int page_shift, int ring,
    int total_rows,
    __local float *sm_h_all)
{
    int total_heads = nh + 2 * nk;
    int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    int nsg = get_num_sub_groups(), sg_sz = get_sub_group_size();
    int sg_global = get_group_id(0) * nsg + sg;
    int row = sg_global / total_heads;
    int h = sg_global % total_heads;
    if (row >= total_rows) return;

    int b = has_rb ? row_batch[row] : (row / time);
    int t = has_rp ? row_pos[row] : (row % time);
    if (b < 0 || t < 0) return;

    KvCtx kv = resolve_kv_ctx(row, b, t, slot, fixed_position, k_base, v_base, pos_arr, has_pos,
                              0, 0, has_rp, seqs, has_seqs, layer, has_pages, block_table, has_bt, block_stride, ring);
    if (!kv.valid) return;

    size_t in_off = (size_t)row * (size_t)in_ld + (size_t)h * (size_t)dim;
    size_t bias_off = (size_t)h * (size_t)dim;
    int is_q = (h < nh);

    if (h >= nh + nk) {
        int vh = h - nh - nk;
        __global void *vdst = resolve_kv_row(kv.cv, dtype, kv.mode, kv.lane, kv.p, cap, nk * dim,
                                             kv.bt, kv.bstride, page_size, page_shift,
                                             has_pages ? val_pages : 0, layer, page_layer_bytes);
        for (int d = lane; d < dim; d += sg_sz) {
            float v = load_f(in, dtype, in_off + d);
            if (has_bias) v += load_f(bias, dtype, bias_off + d);
            store_f(vdst, dtype, (size_t)vh * dim + d, v);
        }
        return;
    }

    __local float *sm_h = sm_h_all + (size_t)sg * (size_t)dim;
    float sq = 0.f;
    for (int d = lane; d < dim; d += sg_sz) {
        float v = load_f(in, dtype, in_off + d);
        if (has_bias) v += load_f(bias, dtype, bias_off + d);
        sm_h[d] = v;
        sq = fma(v, v, sq);
    }
    if (is_q ? has_qn : has_kn) {
        float inv = rsqrt(sub_group_reduce_add(sq) / (float)dim + eps);
        __global const void *nw = is_q ? qn : kn;
        float g_add = gemma ? 1.0f : 0.0f;
        for (int d = lane; d < dim; d += sg_sz)
            sm_h[d] = round_dtype(sm_h[d] * inv * (load_f(nw, dtype, d) + g_add), dtype);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    __global void *dst = is_q ? q_out
        : resolve_kv_row(kv.ck, dtype, kv.mode, kv.lane, kv.p, cap, nk * dim,
                         kv.bt, kv.bstride, page_size, page_shift,
                         has_pages ? key_pages : 0, layer, page_layer_bytes);
    size_t dst_off = is_q ? ((size_t)row * (size_t)q_ld + (size_t)h * (size_t)dim)
                          : ((size_t)(h - nh) * (size_t)dim);

    if (has_rope) {
        int half_d = dim >> 1;
        for (int d = lane; d < half_d; d += sg_sz) {
            float lo = sm_h[d], hi = sm_h[d + half_d];
            float co = load_f(rope, dtype, (size_t)kv.p * rope_ld + d);
            float si = load_f(rope, dtype, (size_t)kv.p * rope_ld + d + half_d);
            store_f(dst, dtype, dst_off + d, lo * co - hi * si);
            store_f(dst, dtype, dst_off + d + half_d, hi * co + lo * si);
        }
    } else {
        for (int d = lane; d < dim; d += sg_sz) store_f(dst, dtype, dst_off + d, sm_h[d]);
    }
}

// ---------- Generic Zero-Spill Subgroup Online-Softmax Paged FlashAttention (dynamic dim & nsg, any dtype, any GPU) ----------
TTS_REQD_SG
__kernel void attention_kernel(
    __global const void *q_in, int q_ld, int dtype,
    __global const void *k_base, __global const void *v_base,
    __global void *out, int o_ld,
    __global const int *pos_arr, int has_pos,
    int batch, int time, int slot, int cap, int nh, int nk, int dim,
    int causal, int window, int fixed_position,
    __global const int *cu_seqlens, int has_cu,
    __global const int *row_batch, int has_rb,
    __global const int *row_pos, int has_rp,
    __global const ClCacheSeq *seqs, int has_seqs,
    int layer, __global const ulong *key_pages, __global const ulong *val_pages, int has_pages,
    ulong page_layer_bytes,
    __global const int *block_table, int has_bt, int block_stride, int page_size, int page_shift, int ring,
    int total_rows,
    __local float *sm_buf)
{
    __local float sm_m[64], sm_l[64];
    int wg = get_group_id(0), row = wg / nh, qh = wg % nh;
    if (row >= total_rows) return;
    int sg = get_sub_group_id(), lane = get_sub_group_local_id(), tid = get_local_id(0);
    int nsg = get_num_sub_groups(), sg_sz = get_sub_group_size(), wg_sz = get_local_size(0);
    int b = has_rb ? row_batch[row] : (row / time), t = has_rp ? row_pos[row] : (row % time);
    int kh = qh / (nh / nk), seq_len = has_cu ? (cu_seqlens[b + 1] - cu_seqlens[b]) : time;

    KvCtx kv = resolve_kv_ctx(row, b, t, slot, fixed_position, (__global void *)k_base, (__global void *)v_base,
                              pos_arr, has_pos, cu_seqlens, has_cu, has_rp, seqs, has_seqs, layer, has_pages,
                              block_table, has_bt, block_stride, ring);
    int kv_begin = window > 0 ? max(0, kv.p - window + (causal ? 1 : 0)) : 0;
    int kv_end = causal ? (kv.p + 1) : (window > 0 ? min(kv.seq_base_p + seq_len, kv.p + window + 1) : (kv.seq_base_p + seq_len));
    size_t ooff = (size_t)row * (size_t)o_ld + (size_t)qh * (size_t)dim;
    if (!kv.valid || kv_end <= kv_begin) {
        if (sg == 0)
            for (int d = lane; d < dim; d += sg_sz) store_f(out, dtype, ooff + d, 0.f);
        return;
    }

    __local float *sm_q = sm_buf;
    __local float *sm_acc_sg = sm_buf + (size_t)(1 + sg) * (size_t)dim;
    float scale = rsqrt((float)dim);
    size_t qoff = (size_t)row * (size_t)q_ld + (size_t)qh * (size_t)dim;
    for (int d = tid; d < dim; d += wg_sz) sm_q[d] = load_f(q_in, dtype, qoff + d) * scale;
    for (int d = lane; d < dim; d += sg_sz) sm_acc_sg[d] = 0.f;
    barrier(CLK_LOCAL_MEM_FENCE);

    float m_i = -INFINITY, l_i = 0.f;
    if ((dim & 3) == 0) {
        int dim4 = dim >> 2;
        __local float4 *sm_q4 = (__local float4 *)sm_q;
        __local float4 *sm_a4 = (__local float4 *)sm_acc_sg;
        size_t koff4 = ((size_t)kh * (size_t)dim) >> 2;
        for (int s = kv_begin + sg; s < kv_end; s += nsg) {
            __global const void *kr = resolve_kv_row(kv.ck, dtype, kv.mode, kv.lane, s, cap, nk * dim,
                                                     kv.bt, kv.bstride, page_size, page_shift,
                                                     has_pages ? key_pages : 0, layer, page_layer_bytes);
            __global const void *vr = resolve_kv_row(kv.cv, dtype, kv.mode, kv.lane, s, cap, nk * dim,
                                                     kv.bt, kv.bstride, page_size, page_shift,
                                                     has_pages ? val_pages : 0, layer, page_layer_bytes);
            float d_acc = 0.f;
            if (dtype == 2) {
                __global const ushort4 *k4 = (__global const ushort4 *)kr + koff4;
                for (int d = lane; d < dim4; d += sg_sz) d_acc += dot(sm_q4[d], bf16x4_to_f32x4(k4[d]));
            } else if (dtype == 0) {
                __global const float4 *k4 = (__global const float4 *)kr + koff4;
                for (int d = lane; d < dim4; d += sg_sz) d_acc += dot(sm_q4[d], k4[d]);
            } else {
                for (int d = lane; d < dim; d += sg_sz) d_acc = fma(sm_q[d], load_f(kr, dtype, (size_t)kh * dim + d), d_acc);
            }
            float score = sub_group_reduce_add(d_acc), m_new = fmax(m_i, score);
            float alpha = (m_i == -INFINITY) ? 0.f : exp(m_i - m_new), w = exp(score - m_new);
            l_i = l_i * alpha + w;
            if (dtype == 2) {
                __global const ushort4 *v4 = (__global const ushort4 *)vr + koff4;
                for (int d = lane; d < dim4; d += sg_sz) sm_a4[d] = fma((float4)(w), bf16x4_to_f32x4(v4[d]), sm_a4[d] * alpha);
            } else if (dtype == 0) {
                __global const float4 *v4 = (__global const float4 *)vr + koff4;
                for (int d = lane; d < dim4; d += sg_sz) sm_a4[d] = fma((float4)(w), v4[d], sm_a4[d] * alpha);
            } else {
                for (int d = lane; d < dim; d += sg_sz) sm_acc_sg[d] = fma(w, load_f(vr, dtype, (size_t)kh * dim + d), sm_acc_sg[d] * alpha);
            }
            m_i = m_new;
        }
    } else {
        size_t koff = (size_t)kh * (size_t)dim;
        for (int s = kv_begin + sg; s < kv_end; s += nsg) {
            __global const void *kr = resolve_kv_row(kv.ck, dtype, kv.mode, kv.lane, s, cap, nk * dim,
                                                     kv.bt, kv.bstride, page_size, page_shift,
                                                     has_pages ? key_pages : 0, layer, page_layer_bytes);
            __global const void *vr = resolve_kv_row(kv.cv, dtype, kv.mode, kv.lane, s, cap, nk * dim,
                                                     kv.bt, kv.bstride, page_size, page_shift,
                                                     has_pages ? val_pages : 0, layer, page_layer_bytes);
            float d_acc = 0.f;
            for (int d = lane; d < dim; d += sg_sz) d_acc = fma(sm_q[d], load_f(kr, dtype, koff + d), d_acc);
            float score = sub_group_reduce_add(d_acc), m_new = fmax(m_i, score);
            float alpha = (m_i == -INFINITY) ? 0.f : exp(m_i - m_new), w = exp(score - m_new);
            l_i = l_i * alpha + w;
            for (int d = lane; d < dim; d += sg_sz) sm_acc_sg[d] = fma(w, load_f(vr, dtype, koff + d), sm_acc_sg[d] * alpha);
            m_i = m_new;
        }
    }

    if (lane == 0) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        float mg = sm_m[0];
        for (int s = 1; s < nsg; ++s) mg = fmax(mg, sm_m[s]);
        float lg = 0.f;
        for (int s = 0; s < nsg; ++s) {
            float ws = sm_l[s] > 0.f ? exp(sm_m[s] - mg) : 0.f;
            sm_m[s] = ws;
            lg += sm_l[s] * ws;
        }
        float inv_l = lg > 0.f ? (1.0f / lg) : 0.f;
        for (int d = lane; d < dim; d += sg_sz) {
            float sum = 0.f;
            for (int s = 0; s < nsg; ++s)
                sum = fma(sm_buf[(size_t)(1 + s) * (size_t)dim + d], sm_m[s], sum);
            store_f(out, dtype, ooff + d, sum * inv_l);
        }
    }
}

// ---------- Exact GPU Parallel Sampling (matching sampling.cu bit-for-bit!) ----------
typedef struct {
    ulong seed;
    ulong offset;
} ClRng;

typedef struct {
    float temperature, top_p;
    int top_k;
    uchar nucleus_before_temperature, include_threshold_token, _p0, _p1;
} ClSampParams;

typedef struct {
    ulong codes, done, seen, rng;
    int logits[3];
    int branches;
    float cfg, cfg_ref, cfg_ins, penalty;
    ClSampParams backbone, depth;
    ulong generated;
    int eos_min_tokens;
    uchar eos_on_argmax, _p0, _p1, _p2;
} ClSampRow;

static inline float philox_exp_dev(ClRng r, int token, int rthreads) {
    const uint kM0 = 0xD2511F53u, kM1 = 0xCD9E8D57u, kW0 = 0x9E3779B9u, kW1 = 0xBB67AE85u;
    ulong off = r.offset + (ulong)(token / (rthreads * 4)) * 4UL;
    uint c0 = (uint)off, c1 = (uint)(off >> 32), c2 = (uint)(token % rthreads), c3 = 0u;
    uint k0 = (uint)r.seed, k1 = (uint)(r.seed >> 32);
    for (int i = 0; i < 10; ++i) {
        ulong p0 = (ulong)kM0 * (ulong)c0, p1 = (ulong)kM1 * (ulong)c2;
        c0 = (uint)(p1 >> 32) ^ c1 ^ k0; c1 = (uint)p1;
        c2 = (uint)(p0 >> 32) ^ c3 ^ k1; c3 = (uint)p0;
        k0 += kW0; k1 += kW1;
    }
    uint lane = (uint)((token / rthreads) % 4);
    uint raw = (lane == 0) ? c0 : (lane == 1) ? c1 : (lane == 2) ? c2 : c3;
    const float inv = 1.0f / 4294967296.0f;
    float u = (float)raw * inv + inv * 0.5f;
    return u >= 1.0f - 5.96046448e-8f ? 5.96046448e-8f : -log(u);
}

static inline float guided_logit_dev(
    __global const void *logits, int dtype, int vocab, int b, int batch, int branches, int cb,
    int id, float cfg, float cfg_ref, float cfg_ins, float penalty,
    __global const int *seen, int entries, int eos,
    const int *lrows, int has_lrows, int suppress_eos, float *raw_out)
{
    if (raw_out) *raw_out = -INFINITY;
    if (id >= vocab || !(id < entries || (cb == 0 && id == eos && !suppress_eos))) return -INFINITY;
    int r0 = has_lrows ? lrows[0] : b;
    float v = load_f(logits, dtype, (size_t)r0 * vocab + id);
    if (branches == 2) {
        int r1 = has_lrows ? lrows[1] : (batch + b);
        float u = load_f(logits, dtype, (size_t)r1 * vocab + id);
        v = u + cfg * (v - u);
    } else if (branches == 3) {
        int r1 = has_lrows ? lrows[1] : (batch + b);
        int r2 = has_lrows ? lrows[2] : (2 * batch + b);
        float r = load_f(logits, dtype, (size_t)r1 * vocab + id);
        float ins = load_f(logits, dtype, (size_t)r2 * vocab + id);
        v = v + cfg_ref * (r - v) + cfg_ins * (ins - v);
    }
    if (raw_out) *raw_out = v;
    if (cb == 0 && id < entries && seen && seen[b * entries + id])
        v = v < 0.f ? (v * penalty) : (v / penalty);
    return v;
}

// Model-agnostic & GPU-agnostic parallel sampling (dynamic SLM for any vocab, exact top-k/top-p/nuc_before/Philox).
__kernel void sample_kernel(
    __global const void *logits, int dtype, int vocab,
    __global int *codes_in, __global ClRng *rng_in,
    int batch, int branches_in, int cb, float cfg_in, float temp_in, int topk_in,
    __global int *done_in, float topp_in, float cfg_ref_in, float cfg_ins_in, float penalty_in,
    __global int *seen_in, int codebooks, int entries, int eos,
    __global const ClSampRow *rows_in, int has_rows,
    int sm_cap, __local float *sm_v)
{
    int b = get_group_id(0);
    if (b >= batch) return;
    int tid = get_local_id(0), wg_sz = get_local_size(0);

    __global int *codes = codes_in;
    __global int *done = done_in;
    __global int *batch_done = 0;
    __global int *seen = seen_in;
    __global ClRng *rng = rng_in ? (rng_in + b) : 0;
    int branches = branches_in, topk = topk_in;
    float cfg = cfg_in, cfg_ref = cfg_ref_in, cfg_ins = cfg_ins_in, penalty = penalty_in, temp = temp_in, topp = topp_in;
    int nuc_before = 0, inc_thresh = 1, suppress_eos = 0, eos_argmax = 0, has_lrows = 0;
    int lrows[3] = {0, 0, 0};
    int row_b = b;

    if (has_rows) {
        ClSampRow row = rows_in[b];
        if (!row.codes) {
            if (tid == 0 && cb == 0 && done_in) done_in[b] = 1;
            return;
        }
        codes = (__global int *)row.codes;
        done = (__global int *)row.done;
        batch_done = done_in;
        seen = (cb == 0) ? (__global int *)row.seen : 0;
        rng = (__global ClRng *)row.rng;
        branches = row.branches;
        cfg = row.cfg; cfg_ref = row.cfg_ref; cfg_ins = row.cfg_ins; penalty = row.penalty;
        ClSampParams sp = (cb == 0) ? row.backbone : row.depth;
        temp = sp.temperature; topp = sp.top_p; topk = sp.top_k;
        nuc_before = sp.nucleus_before_temperature; inc_thresh = sp.include_threshold_token;
        lrows[0] = row.logits[0]; lrows[1] = row.logits[1]; lrows[2] = row.logits[2];
        has_lrows = 1;
        suppress_eos = (cb == 0 && row.generated && ((__global const int *)row.generated)[0] < row.eos_min_tokens) ? 1 : 0;
        eos_argmax = (cb == 0 && row.eos_on_argmax && !suppress_eos) ? 1 : 0;
        row_b = 0;
    }

    __local float sg_v[64];
    __local int sg_i[64];
    __local int stop_flag;
    __local int win_shared;
    __local float thresh_shared;
    int sg = get_sub_group_id(), lane = get_sub_group_local_id(), nsg = get_num_sub_groups();
    int use_slm = (sm_cap >= vocab) ? 1 : 0;

    int is_greedy = (temp == 0.f || topk == 1) ? 1 : 0;
    float best_v = -INFINITY; int best_id = vocab;
    float rmax = -INFINITY;
    for (int id = tid; id < vocab; id += wg_sz) {
        float raw = -INFINITY;
        float v = guided_logit_dev(logits, dtype, vocab, row_b, batch, branches, cb, id,
                                   cfg, cfg_ref, cfg_ins, penalty, seen, entries, eos,
                                   lrows, has_lrows, suppress_eos, &raw);
        if (v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; }
        if (id != eos) rmax = fmax(rmax, raw);
        if (!is_greedy && use_slm)
            sm_v[id] = nuc_before ? round_dtype(v, dtype) : ((temp > 0.f) ? (v / temp) : v);
    }
    if (eos_argmax) {
        float smx = sub_group_reduce_max(rmax);
        if (lane == 0) sg_v[sg] = smx;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            float gmx = sg_v[0];
            for (int s = 1; s < nsg; ++s) gmx = fmax(gmx, sg_v[s]);
            float eos_v = guided_logit_dev(logits, dtype, vocab, row_b, batch, branches, cb, eos,
                                           cfg, cfg_ref, cfg_ins, 1.f, 0, entries, eos, lrows, has_lrows, 0, 0);
            stop_flag = (eos_v > gmx) ? 1 : 0;
            if (stop_flag) {
                if (done) done[row_b] = 1;
                codes[row_b * codebooks + cb] = 0;
                if (batch_done) batch_done[b] = 1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (stop_flag) return;
    }

    if (is_greedy) {
        float smx = sub_group_reduce_max(best_v);
        int sid = sub_group_reduce_min((best_v == smx) ? best_id : vocab);
        if (lane == 0) { sg_v[sg] = smx; sg_i[sg] = sid; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            float gmx = sg_v[0]; int chosen = sg_i[0];
            for (int s = 1; s < nsg; ++s) {
                if (sg_v[s] > gmx || (sg_v[s] == gmx && sg_i[s] < chosen)) { gmx = sg_v[s]; chosen = sg_i[s]; }
            }
            if (cb == 0 && chosen == eos) { if (done) done[row_b] = 1; chosen = 0; }
            if (cb == 0 && (!done || !done[row_b]) && seen && chosen >= 0 && chosen < entries) seen[row_b * entries + chosen] = 1;
            codes[row_b * codebooks + cb] = chosen;
            if (cb == 0 && batch_done && done) batch_done[b] = done[row_b];
        }
        return;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    int limit = (topk > 0 && topk < vocab) ? topk : vocab;
    __local float tk_v[128];
    __local int tk_id[128];
    if (limit <= 128 && (!nuc_before || topp >= 1.f)) {
        // Subgroup-reduced Top-K for any vocab (SLM-cached when vocab fits, direct global scan otherwise).
        float my_v = -INFINITY; int my_i = vocab;
        for (int id = tid; id < vocab; id += wg_sz) {
            float v = use_slm ? sm_v[id] : (guided_logit_dev(logits, dtype, vocab, row_b, batch, branches, cb, id,
                cfg, cfg_ref, cfg_ins, penalty, seen, entries, eos, lrows, has_lrows, suppress_eos, 0) / fmax(temp, 1e-5f));
            if (v > my_v || (v == my_v && id < my_i)) { my_v = v; my_i = id; }
        }
        for (int k = 0; k < limit; ++k) {
            float smx = sub_group_reduce_max(my_v);
            int sid = sub_group_reduce_min((my_v == smx) ? my_i : vocab);
            if (lane == 0) { sg_v[sg] = smx; sg_i[sg] = sid; }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (tid == 0) {
                float gmx = sg_v[0]; int win_id = sg_i[0];
                for (int s = 1; s < nsg; ++s) {
                    if (sg_v[s] > gmx || (sg_v[s] == gmx && sg_i[s] < win_id)) { gmx = sg_v[s]; win_id = sg_i[s]; }
                }
                tk_v[k] = gmx; tk_id[k] = win_id; win_shared = win_id;
                if (use_slm && win_id < vocab) sm_v[win_id] = -INFINITY;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            int win_id = win_shared;
            if (my_i == win_id) {
                my_v = -INFINITY; my_i = vocab;
                for (int id = tid; id < vocab; id += wg_sz) {
                    float v = use_slm ? sm_v[id] : (guided_logit_dev(logits, dtype, vocab, row_b, batch, branches, cb, id,
                        cfg, cfg_ref, cfg_ins, penalty, seen, entries, eos, lrows, has_lrows, suppress_eos, 0) / fmax(temp, 1e-5f));
                    if (!use_slm) {
                        int taken = 0;
                        for (int j = 0; j <= k; ++j) if (tk_id[j] == id) { taken = 1; break; }
                        if (taken) continue;
                    }
                    if (v > my_v || (v == my_v && id < my_i)) { my_v = v; my_i = id; }
                }
            }
        }
        if (tid == 0) {
            float t_eff = fmax(temp, 1e-5f);
            float mx = nuc_before ? round_dtype(tk_v[0] / t_eff, dtype) : tk_v[0];
            float psum = 0.f;
            for (int k = 0; k < limit; ++k) {
                float lv = nuc_before ? round_dtype(tk_v[k] / t_eff, dtype) : tk_v[k];
                tk_v[k] = (tk_v[k] > -1e30f) ? exp(lv - mx) : 0.f;
                psum += tk_v[k];
            }
            float inv_p = psum > 0.f ? (1.0f / psum) : 0.f;
            float cum = 0.f;
            int keep_n = 0;
            for (int k = 0; k < limit; ++k) {
                float pr = tk_v[k] * inv_p;
                if (topp >= 1.f || k == 0 || (inc_thresh ? (cum < topp) : (cum + pr <= topp))) {
                    keep_n = k + 1; cum += pr;
                } else break;
            }
            ClRng cur_rng = rng ? rng[0] : (ClRng){0UL, 0UL};
            int rthreads = ((vocab + 255) / 256) * 256;
            float best_sc = -INFINITY; int chosen = tk_id[0];
            for (int k = 0; k < keep_n; ++k) {
                float sc = (tk_v[k] * inv_p) / philox_exp_dev(cur_rng, k, rthreads);
                if (sc > best_sc) { best_sc = sc; chosen = tk_id[k]; }
            }
            if (rng) rng[0].offset += (ulong)((keep_n - 1) / (rthreads * 4) + 1) * 4UL;
            if (cb == 0 && chosen == eos) { if (done) done[row_b] = 1; chosen = 0; }
            if (cb == 0 && (!done || !done[row_b]) && seen && chosen >= 0 && chosen < entries) seen[row_b * entries + chosen] = 1;
            codes[row_b * codebooks + cb] = chosen;
            if (cb == 0 && batch_done && done) batch_done[b] = done[row_b];
        }
    } else {
        // General full-vocab path (any vocab size, any top_k / top_p / nuc_before): exact parallel softmax + binary-search top_p.
        float mx = -INFINITY, mn = INFINITY;
        for (int id = tid; id < vocab; id += wg_sz) {
            float v = use_slm ? sm_v[id] : guided_logit_dev(logits, dtype, vocab, row_b, batch, branches, cb, id,
                cfg, cfg_ref, cfg_ins, penalty, seen, entries, eos, lrows, has_lrows, suppress_eos, 0);
            if (!use_slm) v = nuc_before ? round_dtype(v, dtype) : ((temp > 0.f) ? (v / temp) : v);
            if (v > -1e30f) { mx = fmax(mx, v); mn = fmin(mn, v); }
        }
        float smx = sub_group_reduce_max(mx), smn = sub_group_reduce_min(mn);
        if (lane == 0) { sg_v[sg] = smx; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) { float g = sg_v[0]; for (int s = 1; s < nsg; ++s) g = fmax(g, sg_v[s]); sg_v[0] = g; }
        barrier(CLK_LOCAL_MEM_FENCE);
        mx = sg_v[0];
        if (lane == 0) { sg_v[sg] = smn; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) { float g = sg_v[0]; for (int s = 1; s < nsg; ++s) g = fmin(g, sg_v[s]); sg_v[0] = g; }
        barrier(CLK_LOCAL_MEM_FENCE);
        mn = sg_v[0];

        float tau = -INFINITY;
        if (topp < 1.f && mx > mn) {
            float psum_loc = 0.f;
            for (int id = tid; id < vocab; id += wg_sz) {
                float v = use_slm ? sm_v[id] : guided_logit_dev(logits, dtype, vocab, row_b, batch, branches, cb, id,
                    cfg, cfg_ref, cfg_ins, penalty, seen, entries, eos, lrows, has_lrows, suppress_eos, 0);
                if (!use_slm) v = nuc_before ? round_dtype(v, dtype) : ((temp > 0.f) ? (v / temp) : v);
                if (v > -1e30f) psum_loc += exp(v - mx);
            }
            float sp = sub_group_reduce_add(psum_loc);
            if (lane == 0) sg_v[sg] = sp;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (tid == 0) { float g = 0.f; for (int s = 0; s < nsg; ++s) g += sg_v[s]; sg_v[0] = g; }
            barrier(CLK_LOCAL_MEM_FENCE);
            float target = topp * sg_v[0];
            float lo = mn, hi = mx;
            for (int it = 0; it < 20; ++it) {
                float mid = 0.5f * (lo + hi);
                float above = 0.f;
                for (int id = tid; id < vocab; id += wg_sz) {
                    float v = use_slm ? sm_v[id] : guided_logit_dev(logits, dtype, vocab, row_b, batch, branches, cb, id,
                        cfg, cfg_ref, cfg_ins, penalty, seen, entries, eos, lrows, has_lrows, suppress_eos, 0);
                    if (!use_slm) v = nuc_before ? round_dtype(v, dtype) : ((temp > 0.f) ? (v / temp) : v);
                    if (v >= mid) above += exp(v - mx);
                }
                float sa = sub_group_reduce_add(above);
                if (lane == 0) sg_v[sg] = sa;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (tid == 0) {
                    float g = 0.f; for (int s = 0; s < nsg; ++s) g += sg_v[s];
                    thresh_shared = g;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (thresh_shared > target) lo = mid; else hi = mid;
            }
            tau = inc_thresh ? lo : hi;
        }

        float t_eff = fmax(temp, 1e-5f);
        float mx_s = nuc_before ? round_dtype(mx / t_eff, dtype) : mx;
        ClRng cur_rng = rng ? rng[0] : (ClRng){0UL, 0UL};
        int rthreads = ((vocab + 255) / 256) * 256;
        float best_sc = -INFINITY; int best_c = vocab;
        for (int id = tid; id < vocab; id += wg_sz) {
            float v = use_slm ? sm_v[id] : guided_logit_dev(logits, dtype, vocab, row_b, batch, branches, cb, id,
                cfg, cfg_ref, cfg_ins, penalty, seen, entries, eos, lrows, has_lrows, suppress_eos, 0);
            if (!use_slm) v = nuc_before ? round_dtype(v, dtype) : ((temp > 0.f) ? (v / temp) : v);
            if (v > -1e30f && (v >= tau || v == mx)) {
                float lv = nuc_before ? round_dtype(v / t_eff, dtype) : v;
                float sc = exp(lv - mx_s) / philox_exp_dev(cur_rng, id, rthreads);
                if (sc > best_sc || (sc == best_sc && id < best_c)) { best_sc = sc; best_c = id; }
            }
        }
        float sm_sc = sub_group_reduce_max(best_sc);
        int sm_id = sub_group_reduce_min((best_sc == sm_sc) ? best_c : vocab);
        if (lane == 0) { sg_v[sg] = sm_sc; sg_i[sg] = sm_id; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            float gmx = sg_v[0]; int chosen = sg_i[0];
            for (int s = 1; s < nsg; ++s) {
                if (sg_v[s] > gmx || (sg_v[s] == gmx && sg_i[s] < chosen)) { gmx = sg_v[s]; chosen = sg_i[s]; }
            }
            if (rng) rng[0].offset += (ulong)((vocab - 1) / (rthreads * 4) + 1) * 4UL;
            if (cb == 0 && chosen == eos) { if (done) done[row_b] = 1; chosen = 0; }
            if (cb == 0 && (!done || !done[row_b]) && seen && chosen >= 0 && chosen < entries) seen[row_b * entries + chosen] = 1;
            codes[row_b * codebooks + cb] = chosen;
            if (cb == 0 && batch_done && done) batch_done[b] = done[row_b];
        }
    }
}
)OCL"
