#include <stdint.h>

#if defined(_WIN32)
#define OKU_EXPORT extern "C" __declspec(dllexport)
#else
#define OKU_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static uint64_t rotl7(uint64_t value) {
    return (value << 7) | (value >> 57);
}

OKU_EXPORT void oku_forward(uint64_t* a, uint64_t* b, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        b[i] += a[i];
        a[i] ^= rotl7(b[i]);
    }
}

OKU_EXPORT void oku_reverse(uint64_t* a, uint64_t* b, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        a[i] ^= rotl7(b[i]);
        b[i] -= a[i];
    }
}
