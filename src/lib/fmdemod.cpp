/*
This software is part of libcsdr, a set of simple DSP routines for
Software Defined Radio.

Copyright (c) 2014, Andras Retzler <randras@sdr.hu>
Copyright (c) 2019-2023 Jakob Ketterl <jakob.ketterl@gmx.de>
Copyright (c) 2025-2026 Csongor Dobre <csdobre@outlook.com>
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

#include "fmdemod.hpp"
#include "fmv.h"

#include <algorithm>
#include <cmath>

using namespace Csdr;

namespace {

CSDR_TARGET_CLONES
static void fmDemodKernel(const float* __restrict inReIm, float* __restrict output, size_t workSize, float& lastPhaseRef) {
    constexpr float kPi = (float)M_PI;
    constexpr float kTwoPi = (float)(2.0 * M_PI);
    constexpr float kInvPi = (float)(1.0 / M_PI);

    float prev = lastPhaseRef;
    while (prev < -kPi) prev += kTwoPi;
    while (prev > kPi) prev -= kTwoPi;

    for (size_t i = 0; i < workSize; ++i) {
        float phase = std::atan2(inReIm[2 * i + 1], inReIm[2 * i + 0]);
        float dphase = phase - prev;
        if (dphase < -kPi) dphase += kTwoPi;
        if (dphase > kPi) dphase -= kTwoPi;
        output[i] = dphase * kInvPi;
        prev = phase;
    }
    lastPhaseRef = prev;
}

CSDR_TARGET_CLONES
static void bcFmDemodKernel(const float* __restrict inReIm, float* __restrict output, size_t workSize, float& lastPhaseRef, float& dcLevelRef, float dcAlpha) {
    constexpr float kPi = (float)M_PI;
    constexpr float kTwoPi = (float)(2.0 * M_PI);
    constexpr float kInvPi = (float)(1.0 / M_PI);

    float prev = lastPhaseRef;
    while (prev < -kPi) prev += kTwoPi;
    while (prev > kPi) prev -= kTwoPi;

    float dc = dcLevelRef;
    const float oneMinusAlpha = 1.0f - dcAlpha;

    for (size_t i = 0; i < workSize; ++i) {
        float phase = std::atan2(inReIm[2 * i + 1], inReIm[2 * i + 0]);
        float dphase = phase - prev;
        if (dphase < -kPi) dphase += kTwoPi;
        if (dphase > kPi) dphase -= kTwoPi;
        float sample = dphase * kInvPi;
        dc = oneMinusAlpha * dc + dcAlpha * sample;
        output[i] = sample - dc;
        prev = phase;
    }
    lastPhaseRef = prev;
    dcLevelRef = dc;
}

} // namespace

void FmDemod::process(complex<float>* input, float* output, size_t work_size) {
    if (work_size == 0) return;
    fmDemodKernel(reinterpret_cast<const float*>(input), output, work_size, last_phase);
}

void BCFmDemod::process(complex<float>* input, float* output, size_t work_size) {
    if (work_size == 0) return;
    bcFmDemodKernel(reinterpret_cast<const float*>(input), output, work_size, last_phase, dc_level, dc_alpha);
}
