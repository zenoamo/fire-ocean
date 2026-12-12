#include <immintrin.h>
#include <stdint.h>

#if defined(_WIN32)
#define OKU_EXPORT extern "C" __declspec(dllexport)
#else
#define OKU_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static uint64_t rotl7_scalar(uint64_t value) {
    return (value << 7) | (value >> 57);
}

static __m256i rotl7_avx(__m256i value) {
    __m256i lo = _mm256_slli_epi64(value, 7);
    __m256i hi = _mm256_srli_epi64(value, 57);
    return _mm256_or_si256(lo, hi);
}

OKU_EXPORT void oku_forward(uint64_t* a, uint64_t* b, uint64_t n) {
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i*)(b + i));
        vb = _mm256_add_epi64(vb, va);
        va = _mm256_xor_si256(va, rotl7_avx(vb));
        _mm256_storeu_si256((__m256i*)(a + i), va);
        _mm256_storeu_si256((__m256i*)(b + i), vb);
    }
    for (; i < n; ++i) {
        b[i] += a[i];
        a[i] ^= rotl7_scalar(b[i]);
    }
}

OKU_EXPORT void oku_reverse(uint64_t* a, uint64_t* b, uint64_t n) {
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i*)(b + i));
        va = _mm256_xor_si256(va, rotl7_avx(vb));
        vb = _mm256_sub_epi64(vb, va);
        _mm256_storeu_si256((__m256i*)(a + i), va);
        _mm256_storeu_si256((__m256i*)(b + i), vb);
    }
    for (; i < n; ++i) {
        a[i] ^= rotl7_scalar(b[i]);
        b[i] -= a[i];
    }
}
