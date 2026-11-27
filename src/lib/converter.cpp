/*
Copyright (c) 2021-2023 Jakob Ketterl <jakob.ketterl@gmx.de>

This file is part of libcsdr.

libcsdr is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

libcsdr is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with libcsdr.  If not, see <https://www.gnu.org/licenses/>.
*/

#include "converter.hpp"
#include "complex.hpp"
#include "fmv.h"
#ifdef CSDR_OPENCL
#include "opencl/opencl_engine.hpp"
#endif

#include <climits>

using namespace Csdr;

namespace {

CSDR_TARGET_CLONES
static void convF32ToS16(const float* __restrict in, short* __restrict out, size_t n) {
    const float scale = (float)SHRT_MAX;
    for (size_t i = 0; i < n; ++i) {
        out[i] = (short)(in[i] * scale);
    }
}

CSDR_TARGET_CLONES
static void convS16ToF32(const short* __restrict in, float* __restrict out, size_t n) {
    const float invScale = 1.0f / (float)SHRT_MAX;
    for (size_t i = 0; i < n; ++i) {
        out[i] = (float)in[i] * invScale;
    }
}

CSDR_TARGET_CLONES
static void convU8ToF32(const unsigned char* __restrict in, float* __restrict out, size_t n) {
    const float invScale = 1.0f / ((float)UCHAR_MAX * 0.5f);
    for (size_t i = 0; i < n; ++i) {
        out[i] = (float)in[i] * invScale - 1.0f;
    }
}

CSDR_TARGET_CLONES
static void convF32ToU8(const float* __restrict in, unsigned char* __restrict out, size_t n) {
    const float scale = (float)UCHAR_MAX * 0.5f;
    for (size_t i = 0; i < n; ++i) {
        out[i] = (unsigned char)(in[i] * scale + 128.0f);
    }
}

} // namespace

template <> void Converter<float, short>::process(float* input, short* output, size_t length) {
    convF32ToS16(input, output, length);
}

template <> void Converter<short, float>::process(short* input, float* output, size_t length) {
    convS16ToF32(input, output, length);
}

template <> void Converter<unsigned char, float>::process(unsigned char *input, float *output, size_t length) {
    convU8ToF32(input, output, length);
}

template <> void Converter<float, unsigned char>::process(float *input, unsigned char *output, size_t length) {
    convF32ToU8(input, output, length);
}

template <>
void Converter<complex<float>, complex<short>>::process(complex<float> *input, complex<short> *output, size_t length) {
#ifdef CSDR_OPENCL
    if (OclAccel::converterRawProcess(this, OclAccel::OclConvertMode::CF32_TO_CS16, input, output, length)) {
        return;
    }
#endif
    convF32ToS16(reinterpret_cast<const float*>(input), reinterpret_cast<short*>(output), length * 2);
}

template <>
void Converter<complex<short>, complex<float>>::process(complex<short> *input, complex<float>* output, size_t length) {
#ifdef CSDR_OPENCL
    if (OclAccel::converterRawProcess(this, OclAccel::OclConvertMode::CS16_TO_CF32, input, output, length)) {
        return;
    }
#endif
    convS16ToF32(reinterpret_cast<const short*>(input), reinterpret_cast<float*>(output), length * 2);
}

template<>
void Converter<complex<float>, complex<unsigned char>>::process(complex<float> *input, complex<unsigned char> *output, size_t length) {
#ifdef CSDR_OPENCL
    if (OclAccel::converterRawProcess(this, OclAccel::OclConvertMode::CF32_TO_CU8, input, output, length)) {
        return;
    }
#endif
    convF32ToU8(reinterpret_cast<const float*>(input), reinterpret_cast<unsigned char*>(output), length * 2);
}

template <>
void Converter<complex<unsigned char>, complex<float>>::process(complex<unsigned char> *input, complex<float> *output, size_t length) {
#ifdef CSDR_OPENCL
    if (OclAccel::converterRawProcess(this, OclAccel::OclConvertMode::CU8_TO_CF32, input, output, length)) {
        return;
    }
#endif
    convU8ToF32(reinterpret_cast<const unsigned char*>(input), reinterpret_cast<float*>(output), length * 2);
}
