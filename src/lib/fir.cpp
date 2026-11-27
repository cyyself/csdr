/*
This software is part of libcsdr, a set of simple DSP routines for
Software Defined Radio.

Copyright (c) 2014, Andras Retzler <randras@sdr.hu>
Copyright (c) 2019-2021 Jakob Ketterl <jakob.ketterl@gmx.de>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the copyright holder nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL ANDRAS RETZLER BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include "fir.hpp"
#include "fir_internal.hpp"
#include "complex.hpp"
#include "fmv.h"
#ifdef CSDR_OPENCL
#include "opencl/opencl_engine.hpp"
#endif

#include <cmath>
#include <cstring>
#include <fftw3.h>
#include <iostream>
#include <mutex>
#include <type_traits>
#include <unordered_map>

using namespace Csdr;

namespace {

struct CpuFirRegistry {
    std::mutex mtx;
    std::unordered_map<const void*, FirInternal::TapEntry> entries;
};

CpuFirRegistry& cpuFirReg() {
    static CpuFirRegistry* r = new CpuFirRegistry();
    return *r;
}

template <typename T, typename U>
void registerFirInstance(const FirFilter<T, U>* self, const U* taps, size_t length) {
    if (!taps || length == 0) return;
    if (std::is_same<T, complex<float>>::value && std::is_same<U, float>::value) {
        FirInternal::registerFilter(self, taps, length, FirInternal::TapKind::REAL_COMPLEX);
#ifdef CSDR_OPENCL
        OclAccel::registerFirTaps(self, taps, length, OclAccel::OclTapKind::REAL_COMPLEX);
#endif
    } else if (std::is_same<T, complex<float>>::value && std::is_same<U, complex<float>>::value) {
        FirInternal::registerFilter(self, taps, length, FirInternal::TapKind::COMPLEX_COMPLEX);
#ifdef CSDR_OPENCL
        OclAccel::registerFirTaps(self, taps, length, OclAccel::OclTapKind::COMPLEX_COMPLEX);
#endif
    } else if (std::is_same<T, float>::value && std::is_same<U, float>::value) {
        FirInternal::registerFilter(self, taps, length, FirInternal::TapKind::REAL_FLOAT);
#ifdef CSDR_OPENCL
        OclAccel::registerFirTaps(self, taps, length, OclAccel::OclTapKind::REAL_FLOAT);
#endif
    }
}

CSDR_TARGET_CLONES
void firRealComplexKernel(
    const float* __restrict inReIm,
    const float* __restrict taps,
    size_t tapsLen,
    size_t stepFloats,
    float* __restrict outReIm,
    size_t outCount
) {
    size_t m = 0;
    for (; m + 4 <= outCount; m += 4) {
        const float* p0 = inReIm + (m + 0) * stepFloats;
        const float* p1 = inReIm + (m + 1) * stepFloats;
        const float* p2 = inReIm + (m + 2) * stepFloats;
        const float* p3 = inReIm + (m + 3) * stepFloats;
        float r0 = 0.0f, i0 = 0.0f;
        float r1 = 0.0f, i1 = 0.0f;
        float r2 = 0.0f, i2 = 0.0f;
        float r3 = 0.0f, i3 = 0.0f;
        for (size_t t = 0; t < tapsLen; ++t) {
            float h = taps[t];
            r0 += p0[2 * t + 0] * h;
            i0 += p0[2 * t + 1] * h;
            r1 += p1[2 * t + 0] * h;
            i1 += p1[2 * t + 1] * h;
            r2 += p2[2 * t + 0] * h;
            i2 += p2[2 * t + 1] * h;
            r3 += p3[2 * t + 0] * h;
            i3 += p3[2 * t + 1] * h;
        }
        outReIm[2 * (m + 0) + 0] = r0;
        outReIm[2 * (m + 0) + 1] = i0;
        outReIm[2 * (m + 1) + 0] = r1;
        outReIm[2 * (m + 1) + 1] = i1;
        outReIm[2 * (m + 2) + 0] = r2;
        outReIm[2 * (m + 2) + 1] = i2;
        outReIm[2 * (m + 3) + 0] = r3;
        outReIm[2 * (m + 3) + 1] = i3;
    }
    for (; m < outCount; ++m) {
        const float* p = inReIm + m * stepFloats;
        float r = 0.0f, im = 0.0f;
        for (size_t t = 0; t < tapsLen; ++t) {
            float h = taps[t];
            r += p[2 * t + 0] * h;
            im += p[2 * t + 1] * h;
        }
        outReIm[2 * m + 0] = r;
        outReIm[2 * m + 1] = im;
    }
}

CSDR_TARGET_CLONES
void firComplexComplexKernel(
    const float* __restrict inReIm,
    const float* __restrict tapsReIm,
    size_t tapsLen,
    size_t stepFloats,
    float* __restrict outReIm,
    size_t outCount
) {
    size_t m = 0;
    for (; m + 4 <= outCount; m += 4) {
        const float* p0 = inReIm + (m + 0) * stepFloats;
        const float* p1 = inReIm + (m + 1) * stepFloats;
        const float* p2 = inReIm + (m + 2) * stepFloats;
        const float* p3 = inReIm + (m + 3) * stepFloats;
        float r0 = 0.0f, i0 = 0.0f;
        float r1 = 0.0f, i1 = 0.0f;
        float r2 = 0.0f, i2 = 0.0f;
        float r3 = 0.0f, i3 = 0.0f;
        for (size_t t = 0; t < tapsLen; ++t) {
            float hr = tapsReIm[2 * t + 0];
            float hi = tapsReIm[2 * t + 1];
            float d0r = p0[2 * t + 0], d0i = p0[2 * t + 1];
            float d1r = p1[2 * t + 0], d1i = p1[2 * t + 1];
            float d2r = p2[2 * t + 0], d2i = p2[2 * t + 1];
            float d3r = p3[2 * t + 0], d3i = p3[2 * t + 1];
            r0 += d0r * hr - d0i * hi;
            i0 += d0r * hi + d0i * hr;
            r1 += d1r * hr - d1i * hi;
            i1 += d1r * hi + d1i * hr;
            r2 += d2r * hr - d2i * hi;
            i2 += d2r * hi + d2i * hr;
            r3 += d3r * hr - d3i * hi;
            i3 += d3r * hi + d3i * hr;
        }
        outReIm[2 * (m + 0) + 0] = r0;
        outReIm[2 * (m + 0) + 1] = i0;
        outReIm[2 * (m + 1) + 0] = r1;
        outReIm[2 * (m + 1) + 1] = i1;
        outReIm[2 * (m + 2) + 0] = r2;
        outReIm[2 * (m + 2) + 1] = i2;
        outReIm[2 * (m + 3) + 0] = r3;
        outReIm[2 * (m + 3) + 1] = i3;
    }
    for (; m < outCount; ++m) {
        const float* p = inReIm + m * stepFloats;
        float r = 0.0f, im = 0.0f;
        for (size_t t = 0; t < tapsLen; ++t) {
            float hr = tapsReIm[2 * t + 0];
            float hi = tapsReIm[2 * t + 1];
            float dr = p[2 * t + 0], di = p[2 * t + 1];
            r += dr * hr - di * hi;
            im += dr * hi + di * hr;
        }
        outReIm[2 * m + 0] = r;
        outReIm[2 * m + 1] = im;
    }
}

CSDR_TARGET_CLONES
void firRealFloatKernel(
    const float* __restrict input,
    const float* __restrict taps,
    size_t tapsLen,
    size_t decimation,
    float* __restrict output,
    size_t outCount
) {
    size_t m = 0;
    for (; m + 4 <= outCount; m += 4) {
        const float* p0 = input + (m + 0) * decimation;
        const float* p1 = input + (m + 1) * decimation;
        const float* p2 = input + (m + 2) * decimation;
        const float* p3 = input + (m + 3) * decimation;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (size_t t = 0; t < tapsLen; ++t) {
            float h = taps[t];
            a0 += p0[t] * h;
            a1 += p1[t] * h;
            a2 += p2[t] * h;
            a3 += p3[t] * h;
        }
        output[m + 0] = a0;
        output[m + 1] = a1;
        output[m + 2] = a2;
        output[m + 3] = a3;
    }
    for (; m < outCount; ++m) {
        const float* p = input + m * decimation;
        float a = 0.0f;
        for (size_t t = 0; t < tapsLen; ++t) {
            a += p[t] * taps[t];
        }
        output[m] = a;
    }
}

} // namespace

namespace Csdr {
namespace FirInternal {

void registerFilter(const void* filterPtr, const void* taps, size_t length, TapKind kind) {
    TapEntry e;
    e.taps = taps;
    e.length = length;
    e.kind = kind;
    std::lock_guard<std::mutex> lk(cpuFirReg().mtx);
    cpuFirReg().entries[filterPtr] = e;
}

void unregisterFilter(const void* filterPtr) {
    std::lock_guard<std::mutex> lk(cpuFirReg().mtx);
    cpuFirReg().entries.erase(filterPtr);
}

bool lookupFilter(const void* filterPtr, TapEntry& out) {
    std::lock_guard<std::mutex> lk(cpuFirReg().mtx);
    auto it = cpuFirReg().entries.find(filterPtr);
    if (it == cpuFirReg().entries.end()) return false;
    out = it->second;
    return true;
}

void firProcessRealComplex(
    const complex<float>* input,
    const float* taps,
    size_t tapsLen,
    unsigned int decimation,
    complex<float>* output,
    size_t outCount
) {
    firRealComplexKernel(
        reinterpret_cast<const float*>(input),
        taps,
        tapsLen,
        (size_t)decimation * 2,
        reinterpret_cast<float*>(output),
        outCount
    );
}

void firProcessComplexComplex(
    const complex<float>* input,
    const complex<float>* taps,
    size_t tapsLen,
    unsigned int decimation,
    complex<float>* output,
    size_t outCount
) {
    firComplexComplexKernel(
        reinterpret_cast<const float*>(input),
        reinterpret_cast<const float*>(taps),
        tapsLen,
        (size_t)decimation * 2,
        reinterpret_cast<float*>(output),
        outCount
    );
}

void firProcessRealFloat(
    const float* input,
    const float* taps,
    size_t tapsLen,
    unsigned int decimation,
    float* output,
    size_t outCount
) {
    firRealFloatKernel(input, taps, tapsLen, (size_t)decimation, output, outCount);
}

} // namespace FirInternal
} // namespace Csdr

template <typename T, typename U>
FirFilter<T, U>::FirFilter(size_t length) {
    allocateTaps(length);
}

template <typename T, typename U>
FirFilter<T, U>::FirFilter(U* taps, size_t length): FirFilter(length) {
    // better to copy the taps to our memory since that is aligned
    std::memcpy(this->taps, taps, sizeof(U) * length);
    registerFirInstance(this, this->taps, length);
}

template <typename T, typename U>
FirFilter<T, U>::~FirFilter() {
    FirInternal::unregisterFilter(this);
#ifdef CSDR_OPENCL
    OclAccel::unregisterFirTaps(this);
#endif
    free(taps);
}

template <typename T, typename U>
T FirFilter<T, U>::processSample(T *data, size_t index) {
    return processSample_fmv(data, index);
}

template <typename T, typename U>
CSDR_TARGET_CLONES
T FirFilter<T, U>::processSample_fmv(T *data, size_t index) {
    T acc = 0;
    for (size_t ti = 0; ti < taps_length; ti++) {
        acc += data[index + ti] * taps[ti];
    }
    return acc;
}

template <typename T, typename U>
size_t FirFilter<T, U>::filterLength(float transition) {
    size_t result = 4.0 / transition;
    if (result % 2 == 0) result++; //number of symmetric FIR filter taps should be odd
    return result;
}

template <typename T, typename U>
size_t FirFilter<T, U>::getOverhead() {
    return taps_length;
}

template<typename T, typename U>
void FirFilter<T, U>::allocateTaps(size_t length) {
    taps = (U*) malloc(length * sizeof(U));
    taps_length = length;
}

template<typename T>
TapGenerator<T>::TapGenerator(Window *window): window(window) {}

template <>
complex<float>* TapGenerator<complex<float>>::generateFftTaps(size_t length, size_t fftSize) {
    complex<float>* taps = generateTaps(length);
    for (size_t i = 0; i < length; i++) {
        // reverse the taps - in FFT, things are upside down
        taps[i] = { taps[i].q(), taps[i].i() };
    }
    taps = (complex<float>*) realloc(taps, sizeof(complex<float>) * fftSize);
    for (size_t i = length; i < fftSize; i++) taps[i] = 0.0f;
    fftwf_complex* output_buffer = fftwf_alloc_complex(fftSize);
    fftwf_plan plan = fftwf_plan_dft_1d(fftSize, (fftwf_complex*) taps, output_buffer, FFTW_FORWARD, FFTW_ESTIMATE);
    fftwf_execute(plan);
    fftwf_destroy_plan(plan);
    free(taps);
    return (complex<float>*) output_buffer;
}

template <>
complex<float>* TapGenerator<float>::generateFftTaps(size_t length, size_t fftSize) {
    float* taps = generateTaps(length);
    taps = (float*) realloc(taps, sizeof(float) * fftSize);
    for (size_t i = length; i < fftSize; i++) taps[i] = 0.0f;
    fftwf_complex* output_buffer = fftwf_alloc_complex(fftSize);
    fftwf_plan plan = fftwf_plan_dft_r2c_1d(fftSize, taps, output_buffer, FFTW_ESTIMATE);
    fftwf_execute(plan);
    fftwf_destroy_plan(plan);
    free(taps);
    return (complex<float>*) output_buffer;
}

template<>
void TapGenerator<float>::normalize(float* taps, size_t length) {
    //Normalize filter kernel
    float sum = 0;
    for (int i = 0; i < length; i++) sum += taps[i];
    for (int i = 0; i < length; i++) taps[i] = taps[i] / sum;
}

template<>
void TapGenerator<complex<float>>::normalize(complex<float>* taps, size_t length) {
    //Normalize filter kernel
    float sum = 0;
    for (int i = 0; i < length; i++) sum += std::abs(taps[i]);
    for (int i = 0; i < length; i++) taps[i] = taps[i] / sum;
}

LowPassTapGenerator::LowPassTapGenerator(float cutoff, Window *window):
    TapGenerator<float>(window),
    cutoff(cutoff)
{}

float* LowPassTapGenerator::generateTaps(size_t length) {
    //Generates symmetric windowed sinc FIR filter real taps
    //  cutoff_rate is (cutoff frequency/sampling frequency)
    //Explanation at Chapter 16 of dspguide.com
    int middle = length / 2;
    auto taps = (float*) malloc(sizeof(float) * length);
    taps[middle] = 2 * M_PI * cutoff * window->kernel(0);
    for (int i = 1; i <= middle; i++)  {
        // by definition: assigning a scalar to a complex assigns the real part (our i) only,
        // with the imaginary part (our q) set to zero
        taps[middle - i] = taps[middle + i] =
                (sinf(2 * M_PI * cutoff * i) / i) * window->kernel((float) i / middle);
    }
    this->normalize(taps, length);
    return taps;
}

template <typename T>
LowPassFilter<T>::LowPassFilter(float cutoff, float transition, Window *window):
    FirFilter<T, float>(LowPassFilter<T>::filterLength(transition))
{
    auto generator = new LowPassTapGenerator(cutoff, window);
    float* taps = generator->generateTaps(this->taps_length);
    memcpy(this->taps, taps, sizeof(float) * this->taps_length);
    free(taps);
    delete generator;
    registerFirInstance(this, this->taps, this->taps_length);
}

BandPassTapGenerator::BandPassTapGenerator(float lowcut, float highcut, Window *window):
    TapGenerator<complex<float>>(window),
    lowcut(lowcut),
    highcut(highcut)
{}

complex<float> * BandPassTapGenerator::generateTaps(size_t length) {
    //To generate a complex filter:
    //  1. we generate a real lowpass filter with a bandwidth of highcut-lowcut
    //  2. we shift the filter taps spectrally by multiplying with e^(j*w), so we get complex taps
    //(tnx HA5FT)

    auto lowpassGenerator = new LowPassTapGenerator((highcut - lowcut) / 2, window);
    float* realTaps = lowpassGenerator->generateTaps(length);
    delete lowpassGenerator;

    auto taps = (complex<float>*) malloc(sizeof(complex<float>) * length);
    float filter_center = (highcut + lowcut) / 2;
    float phase = 0, sinval, cosval;

    for(int i = 0; i < length; i++) {
        sincosf(phase, &sinval, &cosval);
        phase += 2.0f * M_PI * filter_center;
        while (phase > 2 * M_PI) phase -= 2 * M_PI;
        while (phase < 0) phase += 2 * M_PI;
        taps[i] = realTaps[i] * complex<float>(sinval, cosval);
    }

    free(realTaps);
    return taps;
}

template<typename T>
BandPassFilter<T>::BandPassFilter(float lowcut, float highcut, float transition, Window *window):
    FirFilter<T, complex<float>>(BandPassFilter<T>::filterLength(transition))
{
    auto generator = new BandPassTapGenerator(lowcut, highcut, window);
    complex<float>* taps = generator->generateTaps(this->taps_length);
    memcpy(this->taps, taps, sizeof(complex<float>) * this->taps_length);
    delete generator;
    free(taps);
    registerFirInstance(this, this->taps, this->taps_length);
}

namespace Csdr {
    template class FirFilter<complex<float>, complex<float>>;
    template class FirFilter<complex<float>, float>;
    template class FirFilter<float, float>;

    template class LowPassFilter<complex<float>>;
    template class LowPassFilter<float>;

    template class BandPassFilter<complex<float>>;
}
