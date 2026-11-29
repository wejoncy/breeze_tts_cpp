R"OCL(
#if defined(TTS_CL_HAS_FP16) && TTS_CL_HAS_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#if defined(TTS_CL_HAS_INTEL_SG) && TTS_CL_HAS_INTEL_SG
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define TTS_REQD_SG __attribute__((intel_reqd_sub_group_size(16)))
#elif defined(TTS_CL_HAS_KHR_SG) && TTS_CL_HAS_KHR_SG
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#define TTS_REQD_SG
#else
#define TTS_REQD_SG
#endif
#if defined(TTS_CL_HAS_INTEL_SG_SHORT) && TTS_CL_HAS_INTEL_SG_SHORT
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#endif

// Type codes: 0 = F32, 1 = F16, 2 = BF16
static inline float bf16_to_f32(ushort bits) {
    return as_float(((uint)bits) << 16);
}
static inline ushort f32_to_bf16(float v) {
    uint u = as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x0040u);
    uint rb = 0x00007fffu + ((u >> 16) & 1u);
    return (ushort)((u + rb) >> 16);
}
static inline float load_f(__global const void *p, int dtype, size_t idx) {
    if (dtype == 0) return ((__global const float *)p)[idx];
#if defined(TTS_CL_HAS_FP16) && TTS_CL_HAS_FP16
    if (dtype == 1) return (float)((__global const half *)p)[idx];
#else
    if (dtype == 1) return vload_half(idx, (__global const half *)p);
#endif
    return bf16_to_f32(((__global const ushort *)p)[idx]);
}
static inline void store_f(__global void *p, int dtype, size_t idx, float v) {
    if (dtype == 0) ((__global float *)p)[idx] = v;
#if defined(TTS_CL_HAS_FP16) && TTS_CL_HAS_FP16
    else if (dtype == 1) ((__global half *)p)[idx] = (half)v;
#else
    else if (dtype == 1) vstore_half(v, idx, (__global half *)p);
#endif
    else ((__global ushort *)p)[idx] = f32_to_bf16(v);
}
static inline float round_dtype(float v, int dtype) {
    if (dtype == 2) return bf16_to_f32(f32_to_bf16(v));
#if defined(TTS_CL_HAS_FP16) && TTS_CL_HAS_FP16
    if (dtype == 1) return (float)((half)v);
#endif
    return v;
}
static inline int tts_dp4a(int a, int b, int acc) {
#if defined(TTS_CL_HAS_DP4A) && TTS_CL_HAS_DP4A
    return dot_acc_sat_4x8packed_ss_int(a, b, acc);
#else
    char4 ca = as_char4(a), cb = as_char4(b);
    return acc + (int)ca.s0 * (int)cb.s0 + (int)ca.s1 * (int)cb.s1 + (int)ca.s2 * (int)cb.s2 + (int)ca.s3 * (int)cb.s3;
#endif
}
static inline float apply_act(float v, int kind) {
    if (kind == 0) return v / (1.0f + exp(-v)); // SiLU
    if (kind == 1) return 0.5f * v * (1.0f + tanh(0.7978845608f * (v + 0.044715f * v * v * v))); // GeLU-tanh
    if (kind == 2) return 0.5f * v * (1.0f + erf(v * 0.7071067812f)); // GeLU
    if (kind == 3) return v >= 0.0f ? v : expm1(v); // ELU
    return v;
}

static inline int dp4a4(uint4 w, uint4 x, int acc) {
    acc = tts_dp4a((int)w.s0, (int)x.s0, acc);
    acc = tts_dp4a((int)w.s1, (int)x.s1, acc);
    acc = tts_dp4a((int)w.s2, (int)x.s2, acc);
    return tts_dp4a((int)w.s3, (int)x.s3, acc);
}
static inline int dp4a4_i(int4 w, int4 x, int acc) {
    acc = tts_dp4a(w.s0, x.s0, acc);
    acc = tts_dp4a(w.s1, x.s1, acc);
    acc = tts_dp4a(w.s2, x.s2, acc);
    return tts_dp4a(w.s3, x.s3, acc);
}
static inline float4 bf16x4_to_f32x4(ushort4 w) {
    return (float4)(bf16_to_f32(w.s0), bf16_to_f32(w.s1), bf16_to_f32(w.s2), bf16_to_f32(w.s3));
}
static inline ushort4 f32x4_to_bf16x4(float4 v) {
    return (ushort4)(f32_to_bf16(v.s0), f32_to_bf16(v.s1), f32_to_bf16(v.s2), f32_to_bf16(v.s3));
}
static inline char4 f32x4_to_i8x4(float4 v) {
    return (char4)(clamp((int)rint(v.s0), -127, 127), clamp((int)rint(v.s1), -127, 127),
                   clamp((int)rint(v.s2), -127, 127), clamp((int)rint(v.s3), -127, 127));
}

// ---------- Generic INT8 W8A8 DP4A GEMV (M <= 4, W read once & reused across M rows) & Tiled GEMM (M > 4) ----------
TTS_REQD_SG
__kernel void quant_matmul_i8_gemv(
    __global const int *X, __global const float *Xs, int x_ld4,
    __global const int *W, __global const float *Ws, int w_ld4,
    __global void *Y, int y_ld, int y_dtype,
    int M, int N, int K4, int group_size, int ng, int split_k)
{
    __local int sm0[64], sm1[64], sm2[64], sm3[64];
    int sg_id = get_sub_group_id(), lane = get_sub_group_local_id();
    int nsg = get_num_sub_groups(), sg_sz = get_sub_group_size();
    int r_loc = (split_k == 2) ? (sg_id >> 1) : sg_id;
    int half_id = (split_k == 2) ? (sg_id & 1) : 0;
    int rows_per_wg = (split_k == 2) ? (nsg >> 1) : nsg;
    int row = get_group_id(0) * rows_per_wg + r_loc;

    if (group_size == 0) {
        int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        if (row < N) {
            __global const int *wrow = W + (size_t)row * (size_t)w_ld4;
#if defined(TTS_CL_HAS_INTEL_SG) && TTS_CL_HAS_INTEL_SG
            if ((K4 & 63) == 0 && (w_ld4 & 63) == 0 && (x_ld4 & 63) == 0) {
                __global const uint *wu = (__global const uint *)wrow, *xu = (__global const uint *)X;
                int step = split_k * 64;
                if (M == 1) {
                    for (int k = half_id * 64; k < K4; k += step)
                        a0 = dp4a4(intel_sub_group_block_read4(wu + k), intel_sub_group_block_read4(xu + k), a0);
                } else {
                    for (int k = half_id * 64; k < K4; k += step) {
                        uint4 wv = intel_sub_group_block_read4(wu + k);
                        a0 = dp4a4(wv, intel_sub_group_block_read4(xu + k), a0);
                        a1 = dp4a4(wv, intel_sub_group_block_read4(xu + (size_t)x_ld4 + k), a1);
                        if (M > 2) a2 = dp4a4(wv, intel_sub_group_block_read4(xu + (size_t)(2 * x_ld4) + k), a2);
                        if (M > 3) a3 = dp4a4(wv, intel_sub_group_block_read4(xu + (size_t)(3 * x_ld4) + k), a3);
                    }
                }
            } else
#endif
            if ((K4 & 3) == 0 && (w_ld4 & 3) == 0 && (x_ld4 & 3) == 0) {
                __global const int4 *w4 = (__global const int4 *)wrow, *x4 = (__global const int4 *)X;
                int K16 = K4 >> 2, x16 = x_ld4 >> 2, step = split_k * sg_sz;
                for (int k = half_id * sg_sz + lane; k < K16; k += step) {
                    int4 wv = w4[k];
                    a0 = dp4a4_i(wv, x4[k], a0);
                    if (M > 1) a1 = dp4a4_i(wv, x4[x16 + k], a1);
                    if (M > 2) a2 = dp4a4_i(wv, x4[2 * x16 + k], a2);
                    if (M > 3) a3 = dp4a4_i(wv, x4[3 * x16 + k], a3);
                }
            } else {
                int step = split_k * sg_sz;
                for (int k = half_id * sg_sz + lane; k < K4; k += step) {
                    int wv = wrow[k];
                    a0 = tts_dp4a(wv, X[k], a0);
                    if (M > 1) a1 = tts_dp4a(wv, X[x_ld4 + k], a1);
                    if (M > 2) a2 = tts_dp4a(wv, X[2 * x_ld4 + k], a2);
                    if (M > 3) a3 = tts_dp4a(wv, X[3 * x_ld4 + k], a3);
                }
            }
        }
        int s0 = sub_group_reduce_add(a0);
        int s1 = M > 1 ? sub_group_reduce_add(a1) : 0;
        int s2 = M > 2 ? sub_group_reduce_add(a2) : 0;
        int s3 = M > 3 ? sub_group_reduce_add(a3) : 0;
        if (split_k == 2) {
            if (lane == 0) { sm0[sg_id] = s0; if (M > 1) sm1[sg_id] = s1; if (M > 2) sm2[sg_id] = s2; if (M > 3) sm3[sg_id] = s3; }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (half_id == 0 && lane == 0 && row < N) {
                float ws = Ws[row];
                store_f(Y, y_dtype, (size_t)row, (float)(sm0[r_loc * 2] + sm0[r_loc * 2 + 1]) * Xs[0] * ws);
                if (M > 1) store_f(Y, y_dtype, (size_t)y_ld + (size_t)row, (float)(sm1[r_loc * 2] + sm1[r_loc * 2 + 1]) * Xs[1] * ws);
                if (M > 2) store_f(Y, y_dtype, (size_t)(2 * y_ld) + (size_t)row, (float)(sm2[r_loc * 2] + sm2[r_loc * 2 + 1]) * Xs[2] * ws);
                if (M > 3) store_f(Y, y_dtype, (size_t)(3 * y_ld) + (size_t)row, (float)(sm3[r_loc * 2] + sm3[r_loc * 2 + 1]) * Xs[3] * ws);
            }
        } else if (lane == 0 && row < N) {
            float ws = Ws[row];
            store_f(Y, y_dtype, (size_t)row, (float)s0 * Xs[0] * ws);
            if (M > 1) store_f(Y, y_dtype, (size_t)y_ld + (size_t)row, (float)s1 * Xs[1] * ws);
            if (M > 2) store_f(Y, y_dtype, (size_t)(2 * y_ld) + (size_t)row, (float)s2 * Xs[2] * ws);
            if (M > 3) store_f(Y, y_dtype, (size_t)(3 * y_ld) + (size_t)row, (float)s3 * Xs[3] * ws);
        }
    } else {
        int gs4 = group_size >> 2;
        float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
        if (row < N) {
            __global const int *wrow = W + (size_t)row * (size_t)w_ld4;
#if defined(TTS_CL_HAS_INTEL_SG) && TTS_CL_HAS_INTEL_SG
            if (gs4 == 32 && (ng & 1) == 0 && (w_ld4 & 63) == 0 && (x_ld4 & 63) == 0) {
                __global const uint *wu = (__global const uint *)wrow, *xu = (__global const uint *)X;
                int gstep = split_k * 2;
                if (M == 1) {
                    for (int g = half_id * 2; g < ng; g += gstep) {
                        int k0 = g * 32;
                        uint4 wv = intel_sub_group_block_read4(wu + k0);
                        uint4 xv = intel_sub_group_block_read4(xu + k0);
                        float sc0 = lane == 0 ? (Xs[(size_t)g] * Ws[(size_t)g * (size_t)N + (size_t)row]) : 0.f;
                        float sc1 = lane == 0 ? (Xs[(size_t)(g + 1)] * Ws[(size_t)(g + 1) * (size_t)N + (size_t)row]) : 0.f;
                        int s0 = sub_group_reduce_add(tts_dp4a((int)wv.s0, (int)xv.s0, tts_dp4a((int)wv.s1, (int)xv.s1, 0)));
                        int s1 = sub_group_reduce_add(tts_dp4a((int)wv.s2, (int)xv.s2, tts_dp4a((int)wv.s3, (int)xv.s3, 0)));
                        if (lane == 0) f0 = fma((float)s0, sc0, fma((float)s1, sc1, f0));
                    }
                } else {
                    for (int g = half_id * 2; g < ng; g += gstep) {
                        int k0 = g * 32;
                        uint4 wv = intel_sub_group_block_read4(wu + k0);
                        uint4 x0 = intel_sub_group_block_read4(xu + k0);
                        uint4 x1 = intel_sub_group_block_read4(xu + (size_t)x_ld4 + k0);
                        int a0 = tts_dp4a((int)wv.s0, (int)x0.s0, tts_dp4a((int)wv.s1, (int)x0.s1, 0));
                        int b0 = tts_dp4a((int)wv.s2, (int)x0.s2, tts_dp4a((int)wv.s3, (int)x0.s3, 0));
                        int a1 = tts_dp4a((int)wv.s0, (int)x1.s0, tts_dp4a((int)wv.s1, (int)x1.s1, 0));
                        int b1 = tts_dp4a((int)wv.s2, (int)x1.s2, tts_dp4a((int)wv.s3, (int)x1.s3, 0));
                        int a2 = 0, b2 = 0, a3 = 0, b3 = 0;
                        if (M > 2) {
                            uint4 x2 = intel_sub_group_block_read4(xu + (size_t)(2 * x_ld4) + k0);
                            a2 = tts_dp4a((int)wv.s0, (int)x2.s0, tts_dp4a((int)wv.s1, (int)x2.s1, 0));
                            b2 = tts_dp4a((int)wv.s2, (int)x2.s2, tts_dp4a((int)wv.s3, (int)x2.s3, 0));
                        }
                        if (M > 3) {
                            uint4 x3 = intel_sub_group_block_read4(xu + (size_t)(3 * x_ld4) + k0);
                            a3 = tts_dp4a((int)wv.s0, (int)x3.s0, tts_dp4a((int)wv.s1, (int)x3.s1, 0));
                            b3 = tts_dp4a((int)wv.s2, (int)x3.s2, tts_dp4a((int)wv.s3, (int)x3.s3, 0));
                        }
                        int sa0 = sub_group_reduce_add(a0), sb0 = sub_group_reduce_add(b0);
                        int sa1 = sub_group_reduce_add(a1), sb1 = sub_group_reduce_add(b1);
                        int sa2 = M > 2 ? sub_group_reduce_add(a2) : 0, sb2 = M > 2 ? sub_group_reduce_add(b2) : 0;
                        int sa3 = M > 3 ? sub_group_reduce_add(a3) : 0, sb3 = M > 3 ? sub_group_reduce_add(b3) : 0;
                        if (lane == 0) {
                            float wsa = Ws[(size_t)g * (size_t)N + (size_t)row];
                            float wsb = Ws[(size_t)(g + 1) * (size_t)N + (size_t)row];
                            size_t xa = (size_t)g * (size_t)M, xb = (size_t)(g + 1) * (size_t)M;
                            f0 = fma((float)sa0, Xs[xa + 0] * wsa, fma((float)sb0, Xs[xb + 0] * wsb, f0));
                            f1 = fma((float)sa1, Xs[xa + 1] * wsa, fma((float)sb1, Xs[xb + 1] * wsb, f1));
                            if (M > 2) f2 = fma((float)sa2, Xs[xa + 2] * wsa, fma((float)sb2, Xs[xb + 2] * wsb, f2));
                            if (M > 3) f3 = fma((float)sa3, Xs[xa + 3] * wsa, fma((float)sb3, Xs[xb + 3] * wsb, f3));
                        }
                    }
                }
            } else if (gs4 == 32 && (w_ld4 & 31) == 0 && (x_ld4 & 31) == 0) {
                __global const uint *wu = (__global const uint *)wrow, *xu = (__global const uint *)X;
                for (int g = half_id; g < ng; g += split_k) {
                    int k0 = g * 32;
                    uint2 wv = intel_sub_group_block_read2(wu + k0);
                    uint2 x0 = intel_sub_group_block_read2(xu + k0);
                    int a0 = tts_dp4a((int)wv.s0, (int)x0.s0, tts_dp4a((int)wv.s1, (int)x0.s1, 0));
                    int a1 = 0, a2 = 0, a3 = 0;
                    if (M > 1) { uint2 x1 = intel_sub_group_block_read2(xu + (size_t)x_ld4 + k0); a1 = tts_dp4a((int)wv.s0, (int)x1.s0, tts_dp4a((int)wv.s1, (int)x1.s1, 0)); }
                    if (M > 2) { uint2 x2 = intel_sub_group_block_read2(xu + (size_t)(2 * x_ld4) + k0); a2 = tts_dp4a((int)wv.s0, (int)x2.s0, tts_dp4a((int)wv.s1, (int)x2.s1, 0)); }
                    if (M > 3) { uint2 x3 = intel_sub_group_block_read2(xu + (size_t)(3 * x_ld4) + k0); a3 = tts_dp4a((int)wv.s0, (int)x3.s0, tts_dp4a((int)wv.s1, (int)x3.s1, 0)); }
                    int s0 = sub_group_reduce_add(a0), s1 = M > 1 ? sub_group_reduce_add(a1) : 0;
                    int s2 = M > 2 ? sub_group_reduce_add(a2) : 0, s3 = M > 3 ? sub_group_reduce_add(a3) : 0;
                    if (lane == 0) {
                        float ws = Ws[(size_t)g * (size_t)N + (size_t)row];
                        size_t xb = (size_t)g * (size_t)M;
                        f0 = fma((float)s0, Xs[xb + 0] * ws, f0);
                        if (M > 1) f1 = fma((float)s1, Xs[xb + 1] * ws, f1);
                        if (M > 2) f2 = fma((float)s2, Xs[xb + 2] * ws, f2);
                        if (M > 3) f3 = fma((float)s3, Xs[xb + 3] * ws, f3);
                    }
                }
            } else
#endif
            {
                if (gs4 == 32 && sg_sz == 32 && (ng & 1) == 0) {
                    int gstep = split_k * 2;
                    for (int g = half_id * 2; g < ng; g += gstep) {
                        int k0 = g * 32 + lane, k1 = k0 + 32;
                        int w0 = wrow[k0], w1 = wrow[k1];
                        int a0 = tts_dp4a(w0, X[k0], 0), b0 = tts_dp4a(w1, X[k1], 0);
                        int a1 = M > 1 ? tts_dp4a(w0, X[(size_t)x_ld4 + k0], 0) : 0;
                        int b1 = M > 1 ? tts_dp4a(w1, X[(size_t)x_ld4 + k1], 0) : 0;
                        int a2 = M > 2 ? tts_dp4a(w0, X[(size_t)(2 * x_ld4) + k0], 0) : 0;
                        int b2 = M > 2 ? tts_dp4a(w1, X[(size_t)(2 * x_ld4) + k1], 0) : 0;
                        int a3 = M > 3 ? tts_dp4a(w0, X[(size_t)(3 * x_ld4) + k0], 0) : 0;
                        int b3 = M > 3 ? tts_dp4a(w1, X[(size_t)(3 * x_ld4) + k1], 0) : 0;
                        float wsa = lane == 0 ? Ws[(size_t)g * (size_t)N + (size_t)row] : 0.f;
                        float wsb = lane == 0 ? Ws[(size_t)(g + 1) * (size_t)N + (size_t)row] : 0.f;
                        int sa0 = sub_group_reduce_add(a0), sb0 = sub_group_reduce_add(b0);
                        int sa1 = M > 1 ? sub_group_reduce_add(a1) : 0, sb1 = M > 1 ? sub_group_reduce_add(b1) : 0;
                        int sa2 = M > 2 ? sub_group_reduce_add(a2) : 0, sb2 = M > 2 ? sub_group_reduce_add(b2) : 0;
                        int sa3 = M > 3 ? sub_group_reduce_add(a3) : 0, sb3 = M > 3 ? sub_group_reduce_add(b3) : 0;
                        if (lane == 0) {
                            size_t xa = (size_t)g * (size_t)M, xb = (size_t)(g + 1) * (size_t)M;
                            f0 = fma((float)sa0, Xs[xa + 0] * wsa, fma((float)sb0, Xs[xb + 0] * wsb, f0));
                            if (M > 1) f1 = fma((float)sa1, Xs[xa + 1] * wsa, fma((float)sb1, Xs[xb + 1] * wsb, f1));
                            if (M > 2) f2 = fma((float)sa2, Xs[xa + 2] * wsa, fma((float)sb2, Xs[xb + 2] * wsb, f2));
                            if (M > 3) f3 = fma((float)sa3, Xs[xa + 3] * wsa, fma((float)sb3, Xs[xb + 3] * wsb, f3));
                        }
                    }
                } else {
                    for (int g = half_id; g < ng; g += split_k) {
                        int k0 = g * gs4, a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        for (int kk = lane; kk < gs4; kk += sg_sz) {
                            int k = k0 + kk, wv = wrow[k];
                            a0 = tts_dp4a(wv, X[k], a0);
                            if (M > 1) a1 = tts_dp4a(wv, X[x_ld4 + k], a1);
                            if (M > 2) a2 = tts_dp4a(wv, X[2 * x_ld4 + k], a2);
                            if (M > 3) a3 = tts_dp4a(wv, X[3 * x_ld4 + k], a3);
                        }
                        int s0 = sub_group_reduce_add(a0), s1 = M > 1 ? sub_group_reduce_add(a1) : 0;
                        int s2 = M > 2 ? sub_group_reduce_add(a2) : 0, s3 = M > 3 ? sub_group_reduce_add(a3) : 0;
                        if (lane == 0) {
                            float ws = Ws[(size_t)g * (size_t)N + (size_t)row];
                            size_t xb = (size_t)g * (size_t)M;
                            f0 = fma((float)s0, Xs[xb + 0] * ws, f0);
                            if (M > 1) f1 = fma((float)s1, Xs[xb + 1] * ws, f1);
                            if (M > 2) f2 = fma((float)s2, Xs[xb + 2] * ws, f2);
                            if (M > 3) f3 = fma((float)s3, Xs[xb + 3] * ws, f3);
                        }
                    }
                }
            }
        }
        if (split_k == 2) {
            if (lane == 0) {
                sm0[sg_id] = as_int(f0);
                if (M > 1) sm1[sg_id] = as_int(f1);
                if (M > 2) sm2[sg_id] = as_int(f2);
                if (M > 3) sm3[sg_id] = as_int(f3);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (half_id == 0 && lane == 0 && row < N) {
                store_f(Y, y_dtype, (size_t)row, as_float(sm0[r_loc * 2]) + as_float(sm0[r_loc * 2 + 1]));
                if (M > 1) store_f(Y, y_dtype, (size_t)y_ld + (size_t)row, as_float(sm1[r_loc * 2]) + as_float(sm1[r_loc * 2 + 1]));
                if (M > 2) store_f(Y, y_dtype, (size_t)(2 * y_ld) + (size_t)row, as_float(sm2[r_loc * 2]) + as_float(sm2[r_loc * 2 + 1]));
                if (M > 3) store_f(Y, y_dtype, (size_t)(3 * y_ld) + (size_t)row, as_float(sm3[r_loc * 2]) + as_float(sm3[r_loc * 2 + 1]));
            }
        } else if (lane == 0 && row < N) {
            store_f(Y, y_dtype, (size_t)row, f0);
            if (M > 1) store_f(Y, y_dtype, (size_t)y_ld + (size_t)row, f1);
            if (M > 2) store_f(Y, y_dtype, (size_t)(2 * y_ld) + (size_t)row, f2);
            if (M > 3) store_f(Y, y_dtype, (size_t)(3 * y_ld) + (size_t)row, f3);
        }
    }
}

// Generic tiled INT8 DP4A GEMM for all M > 1: WG = (16, 8), 16x32 tile (2x2 per thread), 256B vload4 loads.
__kernel void quant_matmul_i8_gemm(
    __global const int *X, __global const float *Xs, int x_ld4,
    __global const int *W, __global const float *Ws, int w_ld4,
    __global void *Y, int y_ld, int y_dtype,
    int M, int N, int K4, int group_size, int ng)
{
    int lx = get_local_id(0), ly = get_local_id(1);
    int bm = get_group_id(1) * 16, bn = get_group_id(0) * 32;
    int m0 = bm + ly * 2, n0 = bn + lx * 2;
    __local int smX[16][65];
    __local int smW[32][65];

    if (group_size == 0) {
        int c00 = 0, c01 = 0, c10 = 0, c11 = 0;
        bool vec4 = ((K4 & 3) == 0 && (x_ld4 & 3) == 0 && (w_ld4 & 3) == 0);
        for (int kt = 0; kt < K4; kt += 64) {
            int gk0 = kt + lx * 4;
            if (vec4 && gk0 + 3 < K4) {
                for (int r = ly; r < 16; r += 8) {
                    int gm = bm + r;
                    int4 v = (gm < M) ? vload4(0, X + (size_t)gm * (size_t)x_ld4 + gk0) : (int4)(0);
                    smX[r][lx * 4] = v.s0; smX[r][lx * 4 + 1] = v.s1; smX[r][lx * 4 + 2] = v.s2; smX[r][lx * 4 + 3] = v.s3;
                }
                for (int r = ly; r < 32; r += 8) {
                    int gn = bn + r;
                    int4 v = (gn < N) ? vload4(0, W + (size_t)gn * (size_t)w_ld4 + gk0) : (int4)(0);
                    smW[r][lx * 4] = v.s0; smW[r][lx * 4 + 1] = v.s1; smW[r][lx * 4 + 2] = v.s2; smW[r][lx * 4 + 3] = v.s3;
                }
            } else {
                for (int r = ly; r < 16; r += 8) {
                    int gm = bm + r;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        smX[r][lx * 4 + j] = (gm < M && gk0 + j < K4) ? X[(size_t)gm * (size_t)x_ld4 + gk0 + j] : 0;
                }
                for (int r = ly; r < 32; r += 8) {
                    int gn = bn + r;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        smW[r][lx * 4 + j] = (gn < N && gk0 + j < K4) ? W[(size_t)gn * (size_t)w_ld4 + gk0 + j] : 0;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (m0 < M) {
                int lr_m = ly * 2, lr_n = lx * 2;
                #pragma unroll
                for (int k = 0; k < 64; ++k) {
                    int x0 = smX[lr_m][k], x1 = smX[lr_m + 1][k];
                    int w0 = smW[lr_n][k], w1 = smW[lr_n + 1][k];
                    c00 = tts_dp4a(x0, w0, c00);
                    c01 = tts_dp4a(x0, w1, c01);
                    c10 = tts_dp4a(x1, w0, c10);
                    c11 = tts_dp4a(x1, w1, c11);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (m0 < M && n0 < N)         store_f(Y, y_dtype, (size_t)m0 * y_ld + n0,       (float)c00 * Xs[m0] * Ws[n0]);
        if (m0 < M && n0 + 1 < N)     store_f(Y, y_dtype, (size_t)m0 * y_ld + n0 + 1,   (float)c01 * Xs[m0] * Ws[n0 + 1]);
        if (m0 + 1 < M && n0 < N)     store_f(Y, y_dtype, (size_t)(m0 + 1) * y_ld + n0, (float)c10 * Xs[m0 + 1] * Ws[n0]);
        if (m0 + 1 < M && n0 + 1 < N) store_f(Y, y_dtype, (size_t)(m0 + 1) * y_ld + n0 + 1, (float)c11 * Xs[m0 + 1] * Ws[n0 + 1]);
    } else {
        int gs4 = group_size >> 2;
        bool vec2_32 = (gs4 == 32 && (x_ld4 & 1) == 0 && (w_ld4 & 1) == 0);
        float f00 = 0.f, f01 = 0.f, f10 = 0.f, f11 = 0.f;
        for (int g = 0; g < ng; ++g) {
            int k0 = g * gs4, k1 = k0 + gs4, c00 = 0, c01 = 0, c10 = 0, c11 = 0;
            if (vec2_32) {
                int gk0 = k0 + lx * 2;
                for (int r = ly; r < 16; r += 8) {
                    int gm = bm + r;
                    int2 v = (gm < M) ? vload2(0, X + (size_t)gm * (size_t)x_ld4 + gk0) : (int2)(0);
                    smX[r][lx * 2] = v.s0; smX[r][lx * 2 + 1] = v.s1;
                }
                for (int r = ly; r < 32; r += 8) {
                    int gn = bn + r;
                    int2 v = (gn < N) ? vload2(0, W + (size_t)gn * (size_t)w_ld4 + gk0) : (int2)(0);
                    smW[r][lx * 2] = v.s0; smW[r][lx * 2 + 1] = v.s1;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (m0 < M) {
                    int lr_m = ly * 2, lr_n = lx * 2;
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) {
                        int x0 = smX[lr_m][k], x1 = smX[lr_m + 1][k];
                        int w0 = smW[lr_n][k], w1 = smW[lr_n + 1][k];
                        c00 = tts_dp4a(x0, w0, c00); c01 = tts_dp4a(x0, w1, c01);
                        c10 = tts_dp4a(x1, w0, c10); c11 = tts_dp4a(x1, w1, c11);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            } else {
                for (int kt = k0; kt < k1; kt += 64) {
                    int gk0 = kt + lx * 4, klen = min(64, k1 - kt);
                    for (int r = ly; r < 16; r += 8) {
                        int gm = bm + r;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            smX[r][lx * 4 + j] = (gm < M && gk0 + j < k1) ? X[(size_t)gm * (size_t)x_ld4 + gk0 + j] : 0;
                    }
                    for (int r = ly; r < 32; r += 8) {
                        int gn = bn + r;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            smW[r][lx * 4 + j] = (gn < N && gk0 + j < k1) ? W[(size_t)gn * (size_t)w_ld4 + gk0 + j] : 0;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                    if (m0 < M) {
                        int lr_m = ly * 2, lr_n = lx * 2;
                        for (int k = 0; k < klen; ++k) {
                            int x0 = smX[lr_m][k], x1 = smX[lr_m + 1][k];
                            int w0 = smW[lr_n][k], w1 = smW[lr_n + 1][k];
                            c00 = tts_dp4a(x0, w0, c00); c01 = tts_dp4a(x0, w1, c01);
                            c10 = tts_dp4a(x1, w0, c10); c11 = tts_dp4a(x1, w1, c11);
                        }
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (m0 < M && n0 < N)         f00 += (float)c00 * Xs[(size_t)g * M + m0] * Ws[(size_t)g * N + n0];
            if (m0 < M && n0 + 1 < N)     f01 += (float)c01 * Xs[(size_t)g * M + m0] * Ws[(size_t)g * N + n0 + 1];
            if (m0 + 1 < M && n0 < N)     f10 += (float)c10 * Xs[(size_t)g * M + m0 + 1] * Ws[(size_t)g * N + n0];
            if (m0 + 1 < M && n0 + 1 < N) f11 += (float)c11 * Xs[(size_t)g * M + m0 + 1] * Ws[(size_t)g * N + n0 + 1];
        }
        if (m0 < M && n0 < N)         store_f(Y, y_dtype, (size_t)m0 * y_ld + n0, f00);
        if (m0 < M && n0 + 1 < N)     store_f(Y, y_dtype, (size_t)m0 * y_ld + n0 + 1, f01);
        if (m0 + 1 < M && n0 < N)     store_f(Y, y_dtype, (size_t)(m0 + 1) * y_ld + n0, f10);
        if (m0 + 1 < M && n0 + 1 < N) store_f(Y, y_dtype, (size_t)(m0 + 1) * y_ld + n0 + 1, f11);
    }
}

// ---------- Generic Dense GEMV (M == 1) & Tiled GEMM (M > 1) for BF16 / F16 / F32 ----------
static inline float dot_bf16_8(ushort8 wv, ushort8 xv) {
    float s = 0.f;
    s = fma(bf16_to_f32(wv.s0), bf16_to_f32(xv.s0), s);
    s = fma(bf16_to_f32(wv.s1), bf16_to_f32(xv.s1), s);
    s = fma(bf16_to_f32(wv.s2), bf16_to_f32(xv.s2), s);
    s = fma(bf16_to_f32(wv.s3), bf16_to_f32(xv.s3), s);
    s = fma(bf16_to_f32(wv.s4), bf16_to_f32(xv.s4), s);
    s = fma(bf16_to_f32(wv.s5), bf16_to_f32(xv.s5), s);
    s = fma(bf16_to_f32(wv.s6), bf16_to_f32(xv.s6), s);
    s = fma(bf16_to_f32(wv.s7), bf16_to_f32(xv.s7), s);
    return s;
}

// Dynamic-subgroup GEMV for M <= 4 (general for any GPU subgroup size & max WG size, W read once & reused across M rows).
TTS_REQD_SG
__kernel void matmul_dense_gemv(
    __global const void *X, int x_ld, int x_dtype,
    __global const void *W, int w_ld,
    __global void *Y, int y_ld, int y_dtype,
    int M, int N, int K, float acc_scale, float prod_scale)
{
    int row = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    int sg_sz = get_sub_group_size(), nsg = get_num_sub_groups(), wg_sz = get_local_size(0);
    __local float sm0[64], sm1[64], sm2[64], sm3[64];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (row < N) {
        size_t wbase = (size_t)row * (size_t)w_ld;
#if defined(TTS_CL_HAS_INTEL_SG) && TTS_CL_HAS_INTEL_SG && defined(TTS_CL_HAS_INTEL_SG_SHORT) && TTS_CL_HAS_INTEL_SG_SHORT
        if (x_dtype == 2 && sg_sz == 16 && (K & 127) == 0 && (w_ld & 127) == 0 && (x_ld & 127) == 0) {
            __global const ushort *wr = (__global const ushort *)W + wbase;
            __global const ushort *xr = (__global const ushort *)X;
            int step = nsg * 128;
            if (M == 1) {
                for (int k = sg * 128; k < K; k += step)
                    a0 += dot_bf16_8(intel_sub_group_block_read_us8(wr + k), intel_sub_group_block_read_us8(xr + k));
            } else {
                for (int k = sg * 128; k < K; k += step) {
                    ushort8 wv = intel_sub_group_block_read_us8(wr + k);
                    a0 += dot_bf16_8(wv, intel_sub_group_block_read_us8(xr + k));
                    a1 += dot_bf16_8(wv, intel_sub_group_block_read_us8(xr + (size_t)x_ld + k));
                    if (M > 2) a2 += dot_bf16_8(wv, intel_sub_group_block_read_us8(xr + (size_t)(2 * x_ld) + k));
                    if (M > 3) a3 += dot_bf16_8(wv, intel_sub_group_block_read_us8(xr + (size_t)(3 * x_ld) + k));
                }
            }
        } else
#endif
        if (x_dtype == 2 && (K & 3) == 0 && (w_ld & 3) == 0 && (x_ld & 3) == 0) {
            __global const ushort4 *w4 = (__global const ushort4 *)W + (wbase >> 2);
            __global const ushort4 *x4 = (__global const ushort4 *)X;
            int K4 = K >> 2, x4_ld = x_ld >> 2;
            for (int k = sg * sg_sz + lane; k < K4; k += wg_sz) {
                float4 wf = bf16x4_to_f32x4(w4[k]);
                a0 += dot(wf, bf16x4_to_f32x4(x4[k]));
                if (M > 1) a1 += dot(wf, bf16x4_to_f32x4(x4[x4_ld + k]));
                if (M > 2) a2 += dot(wf, bf16x4_to_f32x4(x4[2 * x4_ld + k]));
                if (M > 3) a3 += dot(wf, bf16x4_to_f32x4(x4[3 * x4_ld + k]));
            }
        } else
#if defined(TTS_CL_HAS_INTEL_SG) && TTS_CL_HAS_INTEL_SG
        if (x_dtype == 0 && sg_sz == 16 && (K & 63) == 0 && (w_ld & 63) == 0 && (x_ld & 63) == 0) {
            __global const uint *wu = (__global const uint *)((__global const float *)W + wbase);
            __global const uint *xu = (__global const uint *)X;
            int step = nsg * 64;
            for (int k = sg * 64; k < K; k += step) {
                float4 wf = as_float4(intel_sub_group_block_read4(wu + k));
                a0 += dot(wf, as_float4(intel_sub_group_block_read4(xu + k)));
                if (M > 1) a1 += dot(wf, as_float4(intel_sub_group_block_read4(xu + (size_t)x_ld + k)));
                if (M > 2) a2 += dot(wf, as_float4(intel_sub_group_block_read4(xu + (size_t)(2 * x_ld) + k)));
                if (M > 3) a3 += dot(wf, as_float4(intel_sub_group_block_read4(xu + (size_t)(3 * x_ld) + k)));
            }
        } else
#endif
        if (x_dtype == 0 && (K & 3) == 0 && (w_ld & 3) == 0 && (x_ld & 3) == 0) {
            __global const float4 *w4 = (__global const float4 *)W + (wbase >> 2);
            __global const float4 *x4 = (__global const float4 *)X;
            int K4 = K >> 2, x4_ld = x_ld >> 2;
            for (int k = sg * sg_sz + lane; k < K4; k += wg_sz) {
                float4 wv = w4[k];
                a0 += dot(wv, x4[k]);
                if (M > 1) a1 += dot(wv, x4[x4_ld + k]);
                if (M > 2) a2 += dot(wv, x4[2 * x4_ld + k]);
                if (M > 3) a3 += dot(wv, x4[3 * x4_ld + k]);
            }
        } else {
            for (int k = sg * sg_sz + lane; k < K; k += wg_sz) {
                float wv = load_f(W, x_dtype, wbase + k);
                a0 = fma(wv, load_f(X, x_dtype, k), a0);
                if (M > 1) a1 = fma(wv, load_f(X, x_dtype, (size_t)x_ld + k), a1);
                if (M > 2) a2 = fma(wv, load_f(X, x_dtype, (size_t)(2 * x_ld) + k), a2);
                if (M > 3) a3 = fma(wv, load_f(X, x_dtype, (size_t)(3 * x_ld) + k), a3);
            }
        }
    }
    a0 = sub_group_reduce_add(a0);
    a1 = M > 1 ? sub_group_reduce_add(a1) : 0.f;
    a2 = M > 2 ? sub_group_reduce_add(a2) : 0.f;
    a3 = M > 3 ? sub_group_reduce_add(a3) : 0.f;
    if (lane == 0) { sm0[sg] = a0; if (M > 1) sm1[sg] = a1; if (M > 2) sm2[sg] = a2; if (M > 3) sm3[sg] = a3; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0 && row < N) {
        float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
        for (int s = 0; s < nsg; ++s) {
            r0 += sm0[s];
            if (M > 1) r1 += sm1[s];
            if (M > 2) r2 += sm2[s];
            if (M > 3) r3 += sm3[s];
        }
        r0 *= prod_scale; r1 *= prod_scale; r2 *= prod_scale; r3 *= prod_scale;
        if (acc_scale != 0.f) {
            r0 += acc_scale * load_f(Y, y_dtype, row);
            if (M > 1) r1 += acc_scale * load_f(Y, y_dtype, (size_t)y_ld + row);
            if (M > 2) r2 += acc_scale * load_f(Y, y_dtype, (size_t)(2 * y_ld) + row);
            if (M > 3) r3 += acc_scale * load_f(Y, y_dtype, (size_t)(3 * y_ld) + row);
        }
        store_f(Y, y_dtype, row, r0);
        if (M > 1) store_f(Y, y_dtype, (size_t)y_ld + row, r1);
        if (M > 2) store_f(Y, y_dtype, (size_t)(2 * y_ld) + row, r2);
        if (M > 3) store_f(Y, y_dtype, (size_t)(3 * y_ld) + row, r3);
    }
}

static inline void store_gemm_4(__global void *Y, int y_dtype, size_t o, int n0, int N,
                                float v0, float v1, float v2, float v3, float acc_scale, float prod_scale) {
    v0 *= prod_scale; v1 *= prod_scale; v2 *= prod_scale; v3 *= prod_scale;
    if (acc_scale != 0.f) {
        if (n0 < N)     v0 = fma(acc_scale, load_f(Y, y_dtype, o),     v0);
        if (n0 + 1 < N) v1 = fma(acc_scale, load_f(Y, y_dtype, o + 1), v1);
        if (n0 + 2 < N) v2 = fma(acc_scale, load_f(Y, y_dtype, o + 2), v2);
        if (n0 + 3 < N) v3 = fma(acc_scale, load_f(Y, y_dtype, o + 3), v3);
    }
    if (n0 < N)     store_f(Y, y_dtype, o,     v0);
    if (n0 + 1 < N) store_f(Y, y_dtype, o + 1, v1);
    if (n0 + 2 < N) store_f(Y, y_dtype, o + 2, v2);
    if (n0 + 3 < N) store_f(Y, y_dtype, o + 3, v3);
}

// Unified zero-array 64x64 (4x4 register-blocked, WG=16x16, K-tile=32 full-cacheline vload2) Dense GEMM for all M > 1.
__kernel void matmul_dense_gemm(
    __global const void *X, int x_ld, int x_dtype,
    __global const void *W, int w_ld,
    __global void *Y, int y_ld, int y_dtype,
    int M, int N, int K, float acc_scale, float prod_scale)
{
    int lx = get_local_id(0), ly = get_local_id(1);
    int bm = get_group_id(1) * 64, bn = get_group_id(0) * 64;
    int m0 = bm + ly * 4, n0 = bn + lx * 4;
    __local float smX[64][33];
    __local float smW[64][33];

    float c00=0.f, c01=0.f, c02=0.f, c03=0.f, c10=0.f, c11=0.f, c12=0.f, c13=0.f;
    float c20=0.f, c21=0.f, c22=0.f, c23=0.f, c30=0.f, c31=0.f, c32=0.f, c33=0.f;

    bool vec2 = ((K & 1) == 0 && (x_ld & 1) == 0 && (w_ld & 1) == 0);
    for (int kt = 0; kt < K; kt += 32) {
        int gk0 = kt + lx * 2;
        if (vec2 && gk0 + 1 < K && x_dtype == 0) {
            __global const float *xf = (__global const float *)X, *wf = (__global const float *)W;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = ly + i * 16, gm = bm + r, gn = bn + r;
                float2 xv = (gm < M) ? vload2(0, xf + (size_t)gm * x_ld + gk0) : (float2)(0.f);
                float2 wv = (gn < N) ? vload2(0, wf + (size_t)gn * w_ld + gk0) : (float2)(0.f);
                smX[r][lx * 2] = xv.s0; smX[r][lx * 2 + 1] = xv.s1;
                smW[r][lx * 2] = wv.s0; smW[r][lx * 2 + 1] = wv.s1;
            }
        } else if (vec2 && gk0 + 1 < K && x_dtype == 2) {
            __global const ushort *xb = (__global const ushort *)X, *wb = (__global const ushort *)W;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = ly + i * 16, gm = bm + r, gn = bn + r;
                ushort2 xv = (gm < M) ? vload2(0, xb + (size_t)gm * x_ld + gk0) : (ushort2)(0);
                ushort2 wv = (gn < N) ? vload2(0, wb + (size_t)gn * w_ld + gk0) : (ushort2)(0);
                smX[r][lx * 2] = bf16_to_f32(xv.s0); smX[r][lx * 2 + 1] = bf16_to_f32(xv.s1);
                smW[r][lx * 2] = bf16_to_f32(wv.s0); smW[r][lx * 2 + 1] = bf16_to_f32(wv.s1);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = ly + i * 16, gm = bm + r, gn = bn + r;
                smX[r][lx * 2]     = (gm < M && gk0 < K)     ? load_f(X, x_dtype, (size_t)gm * x_ld + gk0)     : 0.f;
                smX[r][lx * 2 + 1] = (gm < M && gk0 + 1 < K) ? load_f(X, x_dtype, (size_t)gm * x_ld + gk0 + 1) : 0.f;
                smW[r][lx * 2]     = (gn < N && gk0 < K)     ? load_f(W, x_dtype, (size_t)gn * w_ld + gk0)     : 0.f;
                smW[r][lx * 2 + 1] = (gn < N && gk0 + 1 < K) ? load_f(W, x_dtype, (size_t)gn * w_ld + gk0 + 1) : 0.f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m0 < M) {
            int rm = ly * 4, rn = lx * 4;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                float x0 = smX[rm][k], x1 = smX[rm + 1][k], x2 = smX[rm + 2][k], x3 = smX[rm + 3][k];
                float w0 = smW[rn][k], w1 = smW[rn + 1][k], w2 = smW[rn + 2][k], w3 = smW[rn + 3][k];
                c00 = fma(x0, w0, c00); c01 = fma(x0, w1, c01); c02 = fma(x0, w2, c02); c03 = fma(x0, w3, c03);
                c10 = fma(x1, w0, c10); c11 = fma(x1, w1, c11); c12 = fma(x1, w2, c12); c13 = fma(x1, w3, c13);
                c20 = fma(x2, w0, c20); c21 = fma(x2, w1, c21); c22 = fma(x2, w2, c22); c23 = fma(x2, w3, c23);
                c30 = fma(x3, w0, c30); c31 = fma(x3, w1, c31); c32 = fma(x3, w2, c32); c33 = fma(x3, w3, c33);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (m0 < M)     store_gemm_4(Y, y_dtype, (size_t)m0 * y_ld + n0,       n0, N, c00, c01, c02, c03, acc_scale, prod_scale);
    if (m0 + 1 < M) store_gemm_4(Y, y_dtype, (size_t)(m0 + 1) * y_ld + n0, n0, N, c10, c11, c12, c13, acc_scale, prod_scale);
    if (m0 + 2 < M) store_gemm_4(Y, y_dtype, (size_t)(m0 + 2) * y_ld + n0, n0, N, c20, c21, c22, c23, acc_scale, prod_scale);
    if (m0 + 3 < M) store_gemm_4(Y, y_dtype, (size_t)(m0 + 3) * y_ld + n0, n0, N, c30, c31, c32, c33, acc_scale, prod_scale);
}

// ---------- Generic Quantization helpers (Hadamard-128 + 1-barrier subgroup per-row / grouped INT8) ----------
static inline float wg_reduce_add_16(float v, __local float *sm) {
    int sg = get_sub_group_id(), lane = get_sub_group_local_id(), nsg = get_num_sub_groups(), sg_sz = get_sub_group_size();
    v = sub_group_reduce_add(v);
    if (lane == 0) sm[sg] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    float acc = 0.f;
    for (int i = lane; i < nsg; i += sg_sz) acc += sm[i];
    return sub_group_reduce_add(acc);
}
static inline float wg_reduce_max_16(float v, __local float *sm) {
    int sg = get_sub_group_id(), lane = get_sub_group_local_id(), nsg = get_num_sub_groups(), sg_sz = get_sub_group_size();
    v = sub_group_reduce_max(v);
    if (lane == 0) sm[sg] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    float acc = 0.f;
    for (int i = lane; i < nsg; i += sg_sz) acc = fmax(acc, sm[i]);
    return sub_group_reduce_max(acc);
}

static inline float rot_sign_dev(int col) {
    uint h = (uint)col * 0x45d9f3bu;
    h = (h ^ (h >> 16)) * 0x45d9f3bu;
    return ((h ^ (h >> 16)) & 1u) ? 1.0f : -1.0f;
}

// Per-subgroup in-place randomized H_128 + 1/sqrt(128) on a 128-float SLM tile (zero WG barriers, <= 8 KiB SLM for any cols!).
static inline void fwht_128_tile_sg(__local float *tile, int base_col, int lane, int sg_sz) {
    for (int p = lane; p < 64; p += sg_sz) {
        int i0 = p << 1, i1 = i0 + 1;
        float a = tile[i0] * rot_sign_dev(base_col + i0), b0 = tile[i1] * rot_sign_dev(base_col + i1);
        tile[i0] = a + b0; tile[i1] = a - b0;
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (int len = 2; len < 128; len <<= 1) {
        int mask = len - 1;
        for (int p = lane; p < 64; p += sg_sz) {
            int i0 = ((p & ~mask) << 1) + (p & mask), i1 = i0 + len;
            float a = tile[i0], b0 = tile[i1];
            tile[i0] = a + b0; tile[i1] = a - b0;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
}

static inline void encode_128_tile_sg(__local float *tile, __global char *dst_blk, __global float *qscales,
                                      int blk, int row, int rows, int q_ld, int lane, int sg_sz) {
    __local float4 *b4 = (__local float4 *)tile;
    float am = 0.f;
    for (int i = lane; i < 32; i += sg_sz) {
        float4 v = b4[i] * 0.08838834764831845f;
        b4[i] = v;
        am = fmax(am, fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3))));
    }
    float amax = sub_group_reduce_max(am);
    float inv = amax > 0.f ? (127.f / amax) : 0.f;
    if (lane == 0) qscales[(size_t)blk * (size_t)rows + (size_t)row] = amax > 0.f ? (amax / 127.f) : 1.f;
    if ((q_ld & 3) == 0) {
        __global char4 *d4 = (__global char4 *)dst_blk;
        for (int i = lane; i < 32; i += sg_sz) d4[i] = f32x4_to_i8x4(b4[i] * inv);
    } else {
        for (int i = lane; i < 128; i += sg_sz)
            dst_blk[i] = (char)clamp((int)rint(tile[i] * inv), -127, 127);
    }
}

static inline void quantize_row_slm(__local float *buf, __local float *sm, int row, int rows, int cols,
                                    __global char *qvals, int q_ld, __global float *qscales,
                                    int group_size, int rotation_size)
{
    int tid = get_local_id(0), wg_sz = get_local_size(0);
    int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    int nsg = get_num_sub_groups(), sg_sz = get_sub_group_size();
    __global char *dst = qvals + (size_t)row * (size_t)q_ld;

    if (rotation_size == 128 && (cols % 128 == 0)) {
        int nb = cols >> 7;
        for (int b = sg; b < nb; b += nsg) {
            int base = b << 7;
            fwht_128_tile_sg(buf + base, base, lane, sg_sz);
            if (group_size == 128) {
                encode_128_tile_sg(buf + base, dst + base, qscales, b, row, rows, q_ld, lane, sg_sz);
            } else {
                for (int i = lane; i < 128; i += sg_sz) buf[base + i] *= 0.08838834764831845f;
            }
        }
        if (group_size == 128) return;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (group_size == 0) {
        float am = 0.f;
        if ((cols & 3) == 0 && (q_ld & 3) == 0) {
            __local float4 *b4 = (__local float4 *)buf;
            __global char4 *d4 = (__global char4 *)dst;
            int cols4 = cols >> 2;
            for (int c = tid; c < cols4; c += wg_sz) {
                float4 y = b4[c];
                am = fmax(am, fmax(fmax(fabs(y.s0), fabs(y.s1)), fmax(fabs(y.s2), fabs(y.s3))));
            }
            float amax = wg_reduce_max_16(am, sm);
            float inv = amax > 0.f ? (127.f / amax) : 0.f;
            if (tid == 0) qscales[row] = amax > 0.f ? (amax / 127.f) : 1.f;
            for (int c = tid; c < cols4; c += wg_sz) d4[c] = f32x4_to_i8x4(b4[c] * inv);
        } else {
            for (int c = tid; c < cols; c += wg_sz) am = fmax(am, fabs(buf[c]));
            float amax = wg_reduce_max_16(am, sm);
            float inv = amax > 0.f ? (127.f / amax) : 0.f;
            if (tid == 0) qscales[row] = amax > 0.f ? (amax / 127.f) : 1.f;
            for (int c = tid; c < cols; c += wg_sz) dst[c] = (char)clamp((int)rint(buf[c] * inv), -127, 127);
        }
    } else {
        int ng = cols / group_size;
        for (int g = sg; g < ng; g += nsg) {
            int base = g * group_size;
            float am = 0.f;
            for (int i = lane; i < group_size; i += sg_sz) am = fmax(am, fabs(buf[base + i]));
            float amax = sub_group_reduce_max(am);
            float inv = amax > 0.f ? (127.f / amax) : 0.f;
            if (lane == 0) qscales[(size_t)g * (size_t)rows + (size_t)row] = amax > 0.f ? (amax / 127.f) : 1.f;
            for (int i = lane; i < group_size; i += sg_sz) dst[base + i] = (char)clamp((int)rint(buf[base + i] * inv), -127, 127);
        }
    }
}

TTS_REQD_SG
__kernel void quantize_rows_i8_kernel(
    __global const void *X, int x_ld, int x_dtype,
    __global char *Qv, int q_ld, __global float *Qs,
    int rows, int cols, int group_size, int rotation_size, int use_full_slm,
    __local float *buf)
{
    __local float sm[64];
    int row = get_group_id(0);
    if (row >= rows) return;
    int tid = get_local_id(0), wg_sz = get_local_size(0);
    int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    int nsg = get_num_sub_groups(), sg_sz = get_sub_group_size();
    __global char *dst = Qv + (size_t)row * (size_t)q_ld;

    if (!use_full_slm && rotation_size == 128 && group_size == 128 && (cols % 128 == 0)) {
        __local float *tile = buf + sg * 128;
        int nb = cols >> 7;
        for (int b = sg; b < nb; b += nsg) {
            int base = b << 7;
            for (int i = lane; i < 128; i += sg_sz)
                tile[i] = load_f(X, x_dtype, (size_t)row * (size_t)x_ld + base + i);
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            fwht_128_tile_sg(tile, base, lane, sg_sz);
            encode_128_tile_sg(tile, dst + base, Qs, b, row, rows, q_ld, lane, sg_sz);
        }
        return;
    }
    if (!use_full_slm) {
        if (rotation_size == 128 && group_size == 0 && (cols % 128 == 0)) {
            __local float *tile = buf + sg * 128;
            int nb = cols >> 7;
            float am = 0.f;
            for (int b = sg; b < nb; b += nsg) {
                int base = b << 7;
                for (int i = lane; i < 128; i += sg_sz) tile[i] = load_f(X, x_dtype, (size_t)row * (size_t)x_ld + base + i);
                sub_group_barrier(CLK_LOCAL_MEM_FENCE);
                fwht_128_tile_sg(tile, base, lane, sg_sz);
                for (int i = lane; i < 128; i += sg_sz) am = fmax(am, fabs(tile[i] * 0.08838834764831845f));
            }
            float amax = wg_reduce_max_16(am, sm);
            float inv = amax > 0.f ? (127.f / amax) : 0.f;
            if (tid == 0) Qs[row] = amax > 0.f ? (amax / 127.f) : 1.f;
            for (int b = sg; b < nb; b += nsg) {
                int base = b << 7;
                for (int i = lane; i < 128; i += sg_sz) tile[i] = load_f(X, x_dtype, (size_t)row * (size_t)x_ld + base + i);
                sub_group_barrier(CLK_LOCAL_MEM_FENCE);
                fwht_128_tile_sg(tile, base, lane, sg_sz);
                for (int i = lane; i < 128; i += sg_sz)
                    dst[base + i] = (char)clamp((int)rint(tile[i] * (0.08838834764831845f * inv)), -127, 127);
            }
        } else if (group_size == 0) {
            float am = 0.f;
            for (int c = tid; c < cols; c += wg_sz) am = fmax(am, fabs(load_f(X, x_dtype, (size_t)row * (size_t)x_ld + c)));
            float amax = wg_reduce_max_16(am, sm);
            float inv = amax > 0.f ? (127.f / amax) : 0.f;
            if (tid == 0) Qs[row] = amax > 0.f ? (amax / 127.f) : 1.f;
            for (int c = tid; c < cols; c += wg_sz)
                dst[c] = (char)clamp((int)rint(load_f(X, x_dtype, (size_t)row * (size_t)x_ld + c) * inv), -127, 127);
        } else {
            int ng = cols / group_size;
            for (int g = sg; g < ng; g += nsg) {
                int base = g * group_size;
                float am = 0.f;
                for (int i = lane; i < group_size; i += sg_sz) am = fmax(am, fabs(load_f(X, x_dtype, (size_t)row * (size_t)x_ld + base + i)));
                float amax = sub_group_reduce_max(am);
                float inv = amax > 0.f ? (127.f / amax) : 0.f;
                if (lane == 0) Qs[(size_t)g * (size_t)rows + (size_t)row] = amax > 0.f ? (amax / 127.f) : 1.f;
                for (int i = lane; i < group_size; i += sg_sz)
                    dst[base + i] = (char)clamp((int)rint(load_f(X, x_dtype, (size_t)row * (size_t)x_ld + base + i) * inv), -127, 127);
            }
        }
        return;
    }
    for (int c = tid; c < cols; c += wg_sz)
        buf[c] = load_f(X, x_dtype, (size_t)row * (size_t)x_ld + c);
    barrier(CLK_LOCAL_MEM_FENCE);
    quantize_row_slm(buf, sm, row, rows, cols, Qv, q_ld, Qs, group_size, rotation_size);
}

TTS_REQD_SG
__kernel void quantized_norm_kernel(
    __global void *X, int x_ld, int x_dtype,
    __global const void *U, int u_ld, int has_u,
    __global const void *W, int w_dtype,
    __global const void *S, int has_s,
    __global char *Qv, int q_ld, __global float *Qs,
    int rows, int cols, float eps, int gemma, int group_size, int rotation_size, int use_full_slm,
    __local float *buf)
{
    __local float sm[64];
    int row = get_group_id(0);
    if (row >= rows) return;
    int tid = get_local_id(0), wg_sz = get_local_size(0);
    float sq = 0.f, g_add = gemma ? 1.0f : 0.0f;

    if (!use_full_slm) {
        if (x_dtype == 2 && w_dtype == 2 && (cols & 3) == 0 && (x_ld & 3) == 0 && (!has_u || (u_ld & 3) == 0)) {
            __global ushort4 *x4 = (__global ushort4 *)X + (size_t)row * (size_t)(x_ld >> 2);
            __global const ushort4 *u4 = (__global const ushort4 *)U + (size_t)row * (size_t)(u_ld >> 2);
            __global const ushort4 *s4 = (__global const ushort4 *)S;
            int cols4 = cols >> 2;
            for (int c = tid; c < cols4; c += wg_sz) {
                float4 v = bf16x4_to_f32x4(x4[c]);
                if (has_u) {
                    float4 u = bf16x4_to_f32x4(u4[c]);
                    if (has_s) u *= bf16x4_to_f32x4(s4[c]);
                    ushort4 ob = f32x4_to_bf16x4(v + u);
                    x4[c] = ob;
                    v = bf16x4_to_f32x4(ob);
                }
                sq += dot(v, v);
            }
        } else {
            for (int c = tid; c < cols; c += wg_sz) {
                float v = load_f(X, x_dtype, (size_t)row * x_ld + c);
                if (has_u) {
                    float uv = load_f(U, x_dtype, (size_t)row * u_ld + c);
                    if (has_s) uv *= load_f(S, w_dtype, c);
                    v += uv;
                    store_f(X, x_dtype, (size_t)row * x_ld + c, v);
                    v = round_dtype(v, x_dtype);
                }
                sq = fma(v, v, sq);
            }
        }
        float inv_rms = rsqrt(wg_reduce_add_16(sq, sm) / (float)cols + eps);
        int sg = get_sub_group_id(), lane = get_sub_group_local_id();
        int nsg = get_num_sub_groups(), sg_sz = get_sub_group_size();
        __global char *dst = Qv + (size_t)row * (size_t)q_ld;

        if (rotation_size == 128 && group_size == 128 && (cols % 128 == 0)) {
            __local float *tile = buf + sg * 128;
            int nb = cols >> 7;
            if (x_dtype == 2 && w_dtype == 2 && (x_ld & 3) == 0) {
                __global const ushort4 *x4 = (__global const ushort4 *)X + (size_t)row * (size_t)(x_ld >> 2);
                __global const ushort4 *w4 = (__global const ushort4 *)W;
                __local float4 *t4 = (__local float4 *)tile;
                for (int b = sg; b < nb; b += nsg) {
                    int base4 = b << 5;
                    for (int i = lane; i < 32; i += sg_sz)
                        t4[i] = bf16x4_to_f32x4(f32x4_to_bf16x4(bf16x4_to_f32x4(x4[base4 + i]) * (inv_rms * (bf16x4_to_f32x4(w4[base4 + i]) + g_add))));
                    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
                    fwht_128_tile_sg(tile, b << 7, lane, sg_sz);
                    encode_128_tile_sg(tile, dst + (b << 7), Qs, b, row, rows, q_ld, lane, sg_sz);
                }
            } else {
                for (int b = sg; b < nb; b += nsg) {
                    int base = b << 7;
                    for (int i = lane; i < 128; i += sg_sz)
                        tile[i] = round_dtype(load_f(X, x_dtype, (size_t)row * x_ld + base + i) * inv_rms * (load_f(W, w_dtype, base + i) + g_add), x_dtype);
                    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
                    fwht_128_tile_sg(tile, base, lane, sg_sz);
                    encode_128_tile_sg(tile, dst + base, Qs, b, row, rows, q_ld, lane, sg_sz);
                }
            }
        } else if (group_size == 0 && rotation_size == 0) {
            float am = 0.f;
            for (int c = tid; c < cols; c += wg_sz) {
                float v = round_dtype(load_f(X, x_dtype, (size_t)row * x_ld + c) * inv_rms * (load_f(W, w_dtype, c) + g_add), x_dtype);
                am = fmax(am, fabs(v));
            }
            float amax = wg_reduce_max_16(am, sm);
            float inv = amax > 0.f ? (127.f / amax) : 0.f;
            if (tid == 0) Qs[row] = amax > 0.f ? (amax / 127.f) : 1.f;
            for (int c = tid; c < cols; c += wg_sz) {
                float v = round_dtype(load_f(X, x_dtype, (size_t)row * x_ld + c) * inv_rms * (load_f(W, w_dtype, c) + g_add), x_dtype);
                dst[c] = (char)clamp((int)rint(v * inv), -127, 127);
            }
        } else {
            int ng = cols / group_size;
            for (int g = sg; g < ng; g += nsg) {
                int base = g * group_size;
                float am = 0.f;
                for (int i = lane; i < group_size; i += sg_sz) {
                    float v = round_dtype(load_f(X, x_dtype, (size_t)row * x_ld + base + i) * inv_rms * (load_f(W, w_dtype, base + i) + g_add), x_dtype);
                    am = fmax(am, fabs(v));
                }
                float amax = sub_group_reduce_max(am);
                float inv = amax > 0.f ? (127.f / amax) : 0.f;
                if (lane == 0) Qs[(size_t)g * (size_t)rows + (size_t)row] = amax > 0.f ? (amax / 127.f) : 1.f;
                for (int i = lane; i < group_size; i += sg_sz) {
                    float v = round_dtype(load_f(X, x_dtype, (size_t)row * x_ld + base + i) * inv_rms * (load_f(W, w_dtype, base + i) + g_add), x_dtype);
                    dst[base + i] = (char)clamp((int)rint(v * inv), -127, 127);
                }
            }
        }
        return;
    }

    if (x_dtype == 2 && w_dtype == 2 && (cols & 3) == 0 && (x_ld & 3) == 0 && (!has_u || (u_ld & 3) == 0)) {
        __global ushort4 *x4 = (__global ushort4 *)X + (size_t)row * (size_t)(x_ld >> 2);
        __global const ushort4 *u4 = (__global const ushort4 *)U + (size_t)row * (size_t)(u_ld >> 2);
        __global const ushort4 *w4 = (__global const ushort4 *)W, *s4 = (__global const ushort4 *)S;
        __local float4 *b4 = (__local float4 *)buf;
        int cols4 = cols >> 2;
        for (int c = tid; c < cols4; c += wg_sz) {
            float4 v = bf16x4_to_f32x4(x4[c]);
            if (has_u) {
                float4 u = bf16x4_to_f32x4(u4[c]);
                if (has_s) u *= bf16x4_to_f32x4(s4[c]);
                ushort4 ob = f32x4_to_bf16x4(v + u);
                x4[c] = ob;
                v = bf16x4_to_f32x4(ob);
            }
            b4[c] = v;
            sq += dot(v, v);
        }
        float inv = rsqrt(wg_reduce_add_16(sq, sm) / (float)cols + eps);
        for (int c = tid; c < cols4; c += wg_sz)
            b4[c] = bf16x4_to_f32x4(f32x4_to_bf16x4(b4[c] * (inv * (bf16x4_to_f32x4(w4[c]) + g_add))));
    } else {
        for (int c = tid; c < cols; c += wg_sz) {
            float v = load_f(X, x_dtype, (size_t)row * x_ld + c);
            if (has_u) {
                float uv = load_f(U, x_dtype, (size_t)row * u_ld + c);
                if (has_s) uv *= load_f(S, w_dtype, c);
                v += uv;
                store_f(X, x_dtype, (size_t)row * x_ld + c, v);
                v = round_dtype(v, x_dtype);
            }
            buf[c] = v;
            sq = fma(v, v, sq);
        }
        float inv = rsqrt(wg_reduce_add_16(sq, sm) / (float)cols + eps);
        for (int c = tid; c < cols; c += wg_sz)
            buf[c] = round_dtype(buf[c] * inv * (load_f(W, w_dtype, c) + g_add), x_dtype);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    quantize_row_slm(buf, sm, row, rows, cols, Qv, q_ld, Qs, group_size, rotation_size);
}

TTS_REQD_SG
__kernel void quantized_gated_kernel(
    __global const void *GU, int gu_ld, int dtype,
    __global char *Qv, int q_ld, __global float *Qs,
    int rows, int cols, int kind, int group_size, int rotation_size, int use_full_slm,
    __local float *buf)
{
    __local float sm[64];
    int row = get_group_id(0);
    if (row >= rows) return;
    int tid = get_local_id(0), wg_sz = get_local_size(0);

    if (!use_full_slm) {
        int sg = get_sub_group_id(), lane = get_sub_group_local_id();
        int nsg = get_num_sub_groups(), sg_sz = get_sub_group_size();
        __global char *dst = Qv + (size_t)row * (size_t)q_ld;

        if (rotation_size == 128 && group_size == 128 && (cols % 128 == 0)) {
            __local float *tile = buf + sg * 128;
            int nb = cols >> 7;
            if (dtype == 2 && (gu_ld & 3) == 0) {
                int cols4 = cols >> 2;
                __global const ushort4 *gu4 = (__global const ushort4 *)GU + (size_t)row * (size_t)(gu_ld >> 2);
                __local float4 *t4 = (__local float4 *)tile;
                for (int b = sg; b < nb; b += nsg) {
                    int base4 = b << 5;
                    for (int i = lane; i < 32; i += sg_sz) {
                        float4 g = bf16x4_to_f32x4(gu4[base4 + i]), u = bf16x4_to_f32x4(gu4[cols4 + base4 + i]);
                        t4[i] = bf16x4_to_f32x4(f32x4_to_bf16x4((float4)(
                            apply_act(g.s0, kind) * u.s0, apply_act(g.s1, kind) * u.s1,
                            apply_act(g.s2, kind) * u.s2, apply_act(g.s3, kind) * u.s3)));
                    }
                    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
                    fwht_128_tile_sg(tile, b << 7, lane, sg_sz);
                    encode_128_tile_sg(tile, dst + (b << 7), Qs, b, row, rows, q_ld, lane, sg_sz);
                }
            } else {
                size_t rbase = (size_t)row * (size_t)gu_ld;
                for (int b = sg; b < nb; b += nsg) {
                    int base = b << 7;
                    for (int i = lane; i < 128; i += sg_sz)
                        tile[i] = round_dtype(apply_act(load_f(GU, dtype, rbase + base + i), kind) * load_f(GU, dtype, rbase + cols + base + i), dtype);
                    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
                    fwht_128_tile_sg(tile, base, lane, sg_sz);
                    encode_128_tile_sg(tile, dst + base, Qs, b, row, rows, q_ld, lane, sg_sz);
                }
            }
        } else if (group_size == 0 && rotation_size == 0) {
            size_t rbase = (size_t)row * (size_t)gu_ld;
            float am = 0.f;
            for (int c = tid; c < cols; c += wg_sz) {
                float v = round_dtype(apply_act(load_f(GU, dtype, rbase + c), kind) * load_f(GU, dtype, rbase + cols + c), dtype);
                am = fmax(am, fabs(v));
            }
            float amax = wg_reduce_max_16(am, sm);
            float inv = amax > 0.f ? (127.f / amax) : 0.f;
            if (tid == 0) Qs[row] = amax > 0.f ? (amax / 127.f) : 1.f;
            for (int c = tid; c < cols; c += wg_sz) {
                float v = round_dtype(apply_act(load_f(GU, dtype, rbase + c), kind) * load_f(GU, dtype, rbase + cols + c), dtype);
                dst[c] = (char)clamp((int)rint(v * inv), -127, 127);
            }
        } else {
            size_t rbase = (size_t)row * (size_t)gu_ld;
            int ng = cols / group_size;
            for (int g = sg; g < ng; g += nsg) {
                int base = g * group_size;
                float am = 0.f;
                for (int i = lane; i < group_size; i += sg_sz) {
                    float v = round_dtype(apply_act(load_f(GU, dtype, rbase + base + i), kind) * load_f(GU, dtype, rbase + cols + base + i), dtype);
                    am = fmax(am, fabs(v));
                }
                float amax = sub_group_reduce_max(am);
                float inv = amax > 0.f ? (127.f / amax) : 0.f;
                if (lane == 0) Qs[(size_t)g * (size_t)rows + (size_t)row] = amax > 0.f ? (amax / 127.f) : 1.f;
                for (int i = lane; i < group_size; i += sg_sz) {
                    float v = round_dtype(apply_act(load_f(GU, dtype, rbase + base + i), kind) * load_f(GU, dtype, rbase + cols + base + i), dtype);
                    dst[base + i] = (char)clamp((int)rint(v * inv), -127, 127);
                }
            }
        }
        return;
    }

    if (dtype == 2 && (cols & 3) == 0 && (gu_ld & 3) == 0) {
        int cols4 = cols >> 2;
        __global const ushort4 *gu4 = (__global const ushort4 *)GU + (size_t)row * (size_t)(gu_ld >> 2);
        __local float4 *b4 = (__local float4 *)buf;
        for (int c = tid; c < cols4; c += wg_sz) {
            float4 g = bf16x4_to_f32x4(gu4[c]), u = bf16x4_to_f32x4(gu4[cols4 + c]);
            b4[c] = bf16x4_to_f32x4(f32x4_to_bf16x4((float4)(
                apply_act(g.s0, kind) * u.s0, apply_act(g.s1, kind) * u.s1,
                apply_act(g.s2, kind) * u.s2, apply_act(g.s3, kind) * u.s3)));
        }
    } else {
        size_t base = (size_t)row * (size_t)gu_ld;
        for (int c = tid; c < cols; c += wg_sz)
            buf[c] = round_dtype(apply_act(load_f(GU, dtype, base + c), kind) * load_f(GU, dtype, base + cols + c), dtype);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    quantize_row_slm(buf, sm, row, rows, cols, Qv, q_ld, Qs, group_size, rotation_size);
}

// ---------- Norm / ResidualNorm / ResidualNormLast ----------
TTS_REQD_SG
__kernel void norm_kernel(
    __global const void *X, int x_ld,
    __global const void *W, __global const void *B, int has_b,
    __global void *Y, int y_ld, int dtype,
    int rows, int cols, float eps, int gemma)
{
    int row = get_group_id(0);
    if (row >= rows) return;
    int tid = get_local_id(0), bdim = get_local_size(0);
    __local float sm[64];
    float mean = 0.f;
    if (has_b) {
        float s = 0.f;
        for (int c = tid; c < cols; c += bdim) s += load_f(X, dtype, (size_t)row * x_ld + c);
        mean = wg_reduce_add_16(s, sm) / (float)cols;
    }
    float sq = 0.f;
    for (int c = tid; c < cols; c += bdim) {
        float v = load_f(X, dtype, (size_t)row * x_ld + c) - mean;
        sq = fma(v, v, sq);
    }
    float inv = rsqrt(wg_reduce_add_16(sq, sm) / (float)cols + eps);
    for (int c = tid; c < cols; c += bdim) {
        float v = (load_f(X, dtype, (size_t)row * x_ld + c) - mean) * inv;
        float w = load_f(W, dtype, c) + (gemma ? 1.0f : 0.0f);
        float y = v * w + (has_b ? load_f(B, dtype, c) : 0.0f);
        store_f(Y, dtype, (size_t)row * y_ld + c, y);
    }
}

TTS_REQD_SG
__kernel void residual_norm_kernel(
    __global void *X, int x_ld,
    __global const void *U, int u_ld,
    __global const void *W,
    __global const void *S, int has_s,
    __global void *Y, int y_ld, int dtype,
    int rows, int cols, float eps, int gemma,
    __global const int *ends, int use_ends)
{
    int out_row = get_group_id(0);
    if (out_row >= rows) return;
    int in_row = use_ends ? (ends[out_row] - 1) : out_row;
    int tid = get_local_id(0), bdim = get_local_size(0);
    __local float sm[64];
    float sq = 0.f;
    for (int c = tid; c < cols; c += bdim) {
        float v = load_f(X, dtype, (size_t)in_row * x_ld + c);
        float u = load_f(U, dtype, (size_t)in_row * u_ld + c);
        if (has_s) u *= load_f(S, dtype, c);
        v += u;
        store_f(X, dtype, (size_t)in_row * x_ld + c, v);
        v = round_dtype(v, dtype);
        sq = fma(v, v, sq);
    }
    float inv = rsqrt(wg_reduce_add_16(sq, sm) / (float)cols + eps);
    for (int c = tid; c < cols; c += bdim) {
        float v = load_f(X, dtype, (size_t)in_row * x_ld + c);
        float w = load_f(W, dtype, c) + (gemma ? 1.0f : 0.0f);
        store_f(Y, dtype, (size_t)out_row * y_ld + c, v * inv * w);
    }
}

// ---------- Pointwise basic ops ----------
__kernel void add_kernel(
    __global const void *A, int a_ld, __global const void *B, int b_ld,
    __global void *Y, int y_ld, __global const void *S, int has_s,
    int dtype, int rows, int cols)
{
    size_t i = get_global_id(0);
    if (i >= (size_t)rows * (size_t)cols) return;
    int r = (int)(i / (size_t)cols), c = (int)(i % (size_t)cols);
    float b = load_f(B, dtype, (size_t)r * b_ld + c);
    if (has_s) b *= load_f(S, dtype, c);
    store_f(Y, dtype, (size_t)r * y_ld + c, load_f(A, dtype, (size_t)r * a_ld + c) + b);
}

__kernel void bias_kernel(__global void *X, int x_ld, __global const void *B, int dtype, int rows, int cols) {
    size_t i = get_global_id(0);
    if (i >= (size_t)rows * (size_t)cols) return;
    int r = (int)(i / (size_t)cols), c = (int)(i % (size_t)cols);
    store_f(X, dtype, (size_t)r * x_ld + c, load_f(X, dtype, (size_t)r * x_ld + c) + load_f(B, dtype, c));
}

__kernel void activation_kernel(__global const void *X, int x_ld, __global void *Y, int y_ld,
                                int dtype, int rows, int cols, int kind) {
    size_t i = get_global_id(0);
    if (i >= (size_t)rows * (size_t)cols) return;
    int r = (int)(i / (size_t)cols), c = (int)(i % (size_t)cols);
    store_f(Y, dtype, (size_t)r * y_ld + c, apply_act(load_f(X, dtype, (size_t)r * x_ld + c), kind));
}

__kernel void gated_activation_kernel(__global const void *GU, int gu_ld, __global void *Y, int y_ld,
                                      int dtype, int rows, int cols, int kind) {
    size_t i = get_global_id(0);
    if (i >= (size_t)rows * (size_t)cols) return;
    int r = (int)(i / (size_t)cols), c = (int)(i % (size_t)cols);
    float g = load_f(GU, dtype, (size_t)r * gu_ld + c);
    float u = load_f(GU, dtype, (size_t)r * gu_ld + cols + c);
    store_f(Y, dtype, (size_t)r * y_ld + c, apply_act(g, kind) * u);
}

__kernel void rotary_table_kernel(__global void *table, int ld, int dtype, int rows, int dim,
                                  float theta, float factor, int rope_type, float low_wave, float high_wave) {
    int half_d = dim >> 1;
    size_t i = get_global_id(0);
    if (i >= (size_t)rows * (size_t)half_d) return;
    int p = (int)(i / (size_t)half_d), d = (int)(i % (size_t)half_d);
    float freq = pow(theta, -2.0f * (float)d / (float)dim);
    if (rope_type == 1) freq /= factor;
    else if (rope_type == 2) {
        float wave = 6.28318530718f / freq;
        if (wave > low_wave) freq /= factor;
        else if (wave >= high_wave) {
            float s = (low_wave / wave - 1.0f) / (low_wave / high_wave - 1.0f);
            freq = (1.0f - s) * freq / factor + s * freq;
        }
    }
    float ang = (float)p * freq;
    store_f(table, dtype, (size_t)p * ld + d, cos(ang));
    store_f(table, dtype, (size_t)p * ld + d + half_d, sin(ang));
}

__kernel void lookup_kernel(__global const void *table, int t_ld, __global const int *ids,
                            __global void *out, int o_ld, int dtype, int rows, int cols,
                            float scale, __global const void *repl, int has_repl, int repl_id) {
    size_t i = get_global_id(0);
    if (i >= (size_t)rows * (size_t)cols) return;
    int r = (int)(i / (size_t)cols), c = (int)(i % (size_t)cols);
    int id = ids[r];
    if (has_repl && id == repl_id) store_f(out, dtype, (size_t)r * o_ld + c, load_f(repl, dtype, c));
    else store_f(out, dtype, (size_t)r * o_ld + c, load_f(table, dtype, (size_t)id * t_ld + c) * scale);
}

typedef struct {
    ulong keys, values, layer_bytes, blocks, position;
} ClCacheSeq;

__kernel void advance_positions_kernel(__global int *positions, __global const ClCacheSeq *seqs,
                                       int has_seqs, int count, int value) {
    int i = get_global_id(0);
    if (i >= count) return;
    if (has_seqs) {
        if (seqs[i].position) ((__global int *)seqs[i].position)[0] += value;
    } else if (positions) {
        positions[i] += value;
    }
}

// ---------- Audio / Mimi Decoder & Encoder kernels ----------
__kernel void audio_embed_kernel(__global const void *w, int w_ld, __global const int *codes,
                                 __global void *out, int o_ld, int dtype,
                                 int batch, int branches, int cols, int cb, int codebooks, int vocab,
                                 __global const ulong *code_rows, int has_cr,
                                 __global const int *row_request, int has_rr) {
    size_t i = get_global_id(0);
    if (i >= (size_t)batch * (size_t)branches * (size_t)cols) return;
    int row = (int)(i / (size_t)cols), c = (int)(i % (size_t)cols);
    int b = row % batch;
    int owner = has_rr ? row_request[row] : b;
    __global const int *src = has_cr ? (owner >= 0 ? (__global const int *)code_rows[owner] : 0)
                                     : (codes + b * codebooks);
    if (!src) { store_f(out, dtype, (size_t)row * o_ld + c, 0.f); return; }
    float sum = 0.f;
    int k0 = cb < 0 ? 0 : cb, k1 = cb < 0 ? codebooks : cb + 1;
    for (int k = k0; k < k1; ++k)
        sum += load_f(w, dtype, ((size_t)k * (size_t)vocab + (size_t)src[k]) * (size_t)w_ld + c);
    store_f(out, dtype, (size_t)row * o_ld + c, sum);
}

__kernel void rvq_kernel(__global const float *e, __global const int *codes, __global float *out,
                         int batch, int first, int count, int dim, int codebooks, int entries,
                         __global const ulong *code_rows, int has_cr) {
    size_t i = get_global_id(0);
    if (i >= (size_t)batch * (size_t)dim) return;
    int b = (int)(i / (size_t)dim), d = (int)(i % (size_t)dim);
    __global const int *src = has_cr ? (__global const int *)code_rows[b] : (codes + b * codebooks);
    if (!src) { out[i] = 0.f; return; }
    float sum = 0.f;
    for (int k = first; k < first + count; ++k)
        sum += e[((size_t)(k - first) * (size_t)entries + (size_t)src[k]) * (size_t)dim + d];
    out[i] = sum;
}

__kernel void snake_kernel(__global const float *x, __global const float *a, __global const float *b,
                           __global float *y, int n, int cols) {
    int i = get_global_id(0);
    if (i >= n) return;
    int c = i % cols;
    float s = sin(x[i] * exp(a[c]));
    y[i] = x[i] + s * s / (exp(b[c]) + 1e-9f);
}

typedef struct {
    ulong values;
    ulong frame;
} ClConvHist;

static inline float conv_output_dev(__global const float *projected, __global const float *pending,
                                    int b, int t, int c, int time, int channels, int kernel_sz,
                                    int dilation, int stride, int trans, int horizon, int capacity, int frame) {
    int pos = (frame * time * (trans ? stride : 1) + t) % capacity;
    float sum = t < horizon ? pending[(size_t)pos * channels + c] : 0.f;
    for (int k = 0; k < kernel_sz; ++k) {
        int src = trans ? t - k : t - (kernel_sz - 1 - k) * dilation;
        if (trans) { if (src % stride) continue; src /= stride; }
        if (src >= 0 && src < time)
            sum += projected[(((size_t)b * time + src) * kernel_sz + k) * channels + c];
    }
    return sum;
}

__kernel void conv_accumulate_kernel(
    __global const float *projected, __global float *pending, __global const float *bias, int has_b,
    __global float *out, int batch, int time, int channels, int kernel_sz, int dilation,
    int stride, int trans, int horizon, int capacity,
    __global const int *frames, __global const ClConvHist *states, int has_states)
{
    int outtime = time * (trans ? stride : 1);
    int i = get_global_id(0);
    if (outtime >= horizon) {
        if (i >= batch * capacity * channels) return;
        int c = i % channels, t = (i / channels) % capacity, b = i / channels / capacity;
        if (has_states && !states[b].frame) {
            if (t < outtime) out[((size_t)b * outtime + t) * channels + c] = 0.f;
            return;
        }
        int frame = has_states ? ((__global const int *)states[b].frame)[0] : frames[b];
        __global float *pend = has_states ? (__global float *)states[b].values : (pending + (size_t)b * capacity * channels);
        float val = conv_output_dev(projected, pend, b, t, c, time, channels, kernel_sz, dilation, stride, trans, horizon, capacity, frame);
        if (t < outtime) out[((size_t)b * outtime + t) * channels + c] = val + (has_b ? bias[c] : 0.f);
        else pend[((frame * outtime + t) % capacity) * channels + c] = val;
    } else {
        if (i >= batch * channels) return;
        int b = i / channels, c = i % channels;
        if (has_states && !states[b].frame) {
            for (int t = 0; t < outtime; ++t) out[((size_t)b * outtime + t) * channels + c] = 0.f;
            return;
        }
        int frame = has_states ? ((__global const int *)states[b].frame)[0] : frames[b];
        __global float *pend = has_states ? (__global float *)states[b].values : (pending + (size_t)b * capacity * channels);
        for (int t = 0; t < capacity; ++t) {
            float val = conv_output_dev(projected, pend, b, t, c, time, channels, kernel_sz, dilation, stride, trans, horizon, capacity, frame);
            if (t < outtime) out[((size_t)b * outtime + t) * channels + c] = val + (has_b ? bias[c] : 0.f);
            else pend[((frame * outtime + t) % capacity) * channels + c] = val;
        }
    }
}

__kernel void depthwise_kernel(
    __global const float *x, __global float *hist, __global const float *w,
    __global const float *bias, int has_b, __global float *y,
    int batch, int time, int channels, int kernel_sz,
    __global const int *frame, __global const ClConvHist *states, int has_states)
{
    int i = get_global_id(0);
    if (i >= batch * channels) return;
    int c = i % channels, b = i / channels, length = kernel_sz - 1;
    if (has_states && !states[b].frame) {
        for (int t = 0; t < time; ++t) y[((size_t)b * time + t) * channels + c] = 0.f;
        return;
    }
    int pos = has_states ? ((__global const int *)states[b].frame)[0] : frame[b];
    __global float *h = has_states ? (__global float *)states[b].values : (hist + (size_t)b * length * channels);
    for (int t = 0; t < time; ++t) {
        float sum = has_b ? bias[c] : 0.f;
        for (int k = 0; k < kernel_sz; ++k) {
            int s = t - kernel_sz + 1 + k;
            float v = s >= 0 ? x[((size_t)b * time + s) * channels + c]
                             : h[(((pos * time + s) % length + length) % length) * channels + c];
            sum += v * w[c * kernel_sz + k];
        }
        y[((size_t)b * time + t) * channels + c] = sum;
    }
    int t0 = time > length ? (time - length) : 0;
    for (int t = t0; t < time; ++t)
        h[((pos * time + t) % length) * channels + c] = x[((size_t)b * time + t) * channels + c];
}

__kernel void pcm_kernel(__global const void *x, int x_ld, int dtype, __global short *out, int n, int cols) {
    int i = get_global_id(0);
    if (i >= n) return;
    float v = load_f(x, dtype, (size_t)(i / cols) * x_ld + (i % cols));
    out[i] = (short)rint(clamp(v, -1.0f, 1.0f) * 32767.0f);
}

__kernel void encoder_first_conv_kernel(__global const float *x, __global const float *w,
                                        __global const float *b, int has_b, __global float *out,
                                        int time, int channels, int kernel_sz) {
    size_t i = get_global_id(0);
    if (i >= (size_t)time * (size_t)channels) return;
    int t = (int)(i / (size_t)channels), c = (int)(i % (size_t)channels);
    float sum = has_b ? b[c] : 0.f;
    for (int k = 0; k < kernel_sz; ++k) {
        int s = t - kernel_sz + 1 + k;
        if (s >= 0) sum += x[s] * w[(size_t)k * channels + c];
    }
    out[i] = sum;
}

__kernel void encoder_conv_finish_kernel(
    __global const float *x, __global const float *p, __global const float *w,
    __global const float *b, int has_b, __global float *out,
    __global const float *res, int has_res,
    int in_t, int in_c, int out_t, int C, int kernel_sz, int stride, int replicate, int elu, int dilation)
{
    size_t i = get_global_id(0);
    if (i >= (size_t)out_t * (size_t)C) return;
    int t = (int)(i / (size_t)C), c = (int)(i % (size_t)C);
    int taps = kernel_sz / stride, width = kernel_sz * C;
    float sum = has_b ? b[c] : 0.f;
    for (int k = 0; k < kernel_sz; ++k) {
        int src = t * stride - (kernel_sz - 1) * dilation + stride - 1 + k * dilation;
        int phase = k % stride;
        if (src >= 0 && src < in_t) sum += p[(size_t)(src / stride) * width + (phase * taps + k / stride) * C + c];
        else if (replicate) {
            __global const float *wr = w + (size_t)((phase * taps + k / stride) * C + c) * in_c;
            __global const float *xr = x + (size_t)(src < 0 ? 0 : (in_t - 1)) * in_c;
            for (int d = 0; d < in_c; ++d) sum += xr[d] * wr[d];
        }
    }
    if (has_res) sum += res[i];
    out[i] = (elu && sum < 0.f) ? expm1(sum) : sum;
}

// 1 WG (256 threads) per row
__kernel void vector_quantize_kernel(
    __global void *x, int x_ld, int dtype,
    __global const void *scores, int sc_ld,
    __global const void *table, int t_ld,
    __global const void *norms,
    __global int *codes, int rows, int entries, int dim,
    int cb, int codebooks, int subtract, int expanded)
{
    int r = get_group_id(0);
    if (r >= rows) return;
    int tid = get_local_id(0), bdim = get_local_size(0);
    __local float red_v[256];
    __local int red_i[256];
    float in_norm = 0.f;
    if (expanded) {
        float s = 0.f;
        for (int d = tid; d < dim; d += bdim) {
            float v = load_f(x, dtype, (size_t)r * x_ld + d);
            s += round_dtype(v * v, dtype);
        }
        red_v[tid] = s; barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = bdim >> 1; k > 0; k >>= 1) { if (tid < k) red_v[tid] += red_v[tid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
        in_norm = round_dtype(red_v[0], dtype);
    }
    float best = INFINITY; int best_k = 0;
    for (int k = tid; k < entries; k += bdim) {
        float sc = load_f(scores, dtype, (size_t)r * sc_ld + k);
        float nm = load_f(norms, dtype, k);
        float dist = expanded ? round_dtype(round_dtype(in_norm - sc, dtype) + nm, dtype) : (nm - 2.f * sc);
        if (dist < best || (dist == best && k < best_k)) { best = dist; best_k = k; }
    }
    red_v[tid] = best; red_i[tid] = best_k;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = bdim >> 1; k > 0; k >>= 1) {
        if (tid < k) {
            if (red_v[tid + k] < red_v[tid] || (red_v[tid + k] == red_v[tid] && red_i[tid + k] < red_i[tid])) {
                red_v[tid] = red_v[tid + k]; red_i[tid] = red_i[tid + k];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int chosen = red_i[0];
    if (tid == 0) codes[(size_t)r * codebooks + cb] = chosen;
    if (subtract) {
        for (int d = tid; d < dim; d += bdim) {
            float v = load_f(x, dtype, (size_t)r * x_ld + d) - load_f(table, dtype, (size_t)chosen * t_ld + d);
            store_f(x, dtype, (size_t)r * x_ld + d, v);
        }
    }
}
)OCL"
