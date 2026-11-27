/*
This software is part of libcsdr.
SPDX-License-Identifier: GPL-3.0-or-later
*/

#if defined(__x86_64) || defined(__x86_64__)
#if CSDR_FMV_MODE == 1
#define TEST_TC __attribute__((target_clones("avx2,fma","avx","sse4.2","sse3","sse2","default")))
#elif CSDR_FMV_MODE == 2
#define TEST_TC __attribute__((target_clones("arch=x86-64-v3","avx","sse4.2","sse3","sse2","default")))
#else
#define TEST_TC __attribute__((target_clones("avx","sse4.2","sse3","sse2","default")))
#endif
#else
#error "target_clones only used on x86_64"
#endif

namespace {
TEST_TC
static float test_anon_static(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
} // namespace

template <typename T>
struct TplProbe {
    T scale;
    TEST_TC T eval(const T* p, int n);
};

template <typename T>
TEST_TC
T TplProbe<T>::eval(const T* p, int n) {
    T acc = 0;
    for (int i = 0; i < n; ++i) acc += p[i] * scale;
    return acc;
}

template struct TplProbe<float>;

int main() {
    float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    TplProbe<float> tp{2.0f};
    return (test_anon_static(x, x, 4) + tp.eval(x, 4) > 0.0f) ? 0 : 1;
}
