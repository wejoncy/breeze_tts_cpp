#pragma once
#include <cstdint>
#include <cstring>

namespace tts::opencl {

inline float bf16_to_f32(uint16_t bits) noexcept {
    uint32_t u = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float value) noexcept {
    uint32_t u;
    std::memcpy(&u, &value, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return uint16_t((u >> 16) | 0x0040u);
    const uint32_t rounding_bias = 0x00007fffu + ((u >> 16) & 1u);
    return uint16_t((u + rounding_bias) >> 16);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant, e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            u = sign | (e << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16(float value) noexcept {
    uint32_t u;
    std::memcpy(&u, &value, sizeof(u));
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u >= 0x47800000u)
        return uint16_t(sign | (abs_u > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return sign;
        const uint32_t exp = abs_u >> 23;
        const uint32_t mant = (abs_u & 0x007fffffu) | 0x00800000u;
        const uint32_t shift = 113 - exp;
        const uint32_t half_mant = mant >> (shift + 13);
        const uint32_t rem = mant & ((1u << (shift + 13)) - 1u);
        const uint32_t halfway = 1u << (shift + 12);
        const uint32_t round = (rem > halfway || (rem == halfway && (half_mant & 1u))) ? 1u : 0u;
        return uint16_t(sign | (half_mant + round));
    }
    const uint32_t exp = ((abs_u >> 23) - 112) << 10;
    const uint32_t mant = abs_u & 0x007fffffu;
    const uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    const uint32_t round = (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) ? 1u : 0u;
    return uint16_t(sign | (exp + half_mant + round));
}

} // namespace tts::opencl
