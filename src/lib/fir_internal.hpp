/*
This software is part of libcsdr, a set of simple DSP routines for
Software Defined Radio.

SPDX-License-Identifier: GPL-3.0-or-later
*/

#pragma once

#include "complex.hpp"
#include <cstddef>

namespace Csdr {
namespace FirInternal {

    enum class TapKind {
        REAL_COMPLEX = 0,
        COMPLEX_COMPLEX = 1,
        REAL_FLOAT = 2
    };

    struct TapEntry {
        const void* taps = nullptr;
        size_t length = 0;
        TapKind kind = TapKind::REAL_COMPLEX;
    };

    void registerFilter(const void* filterPtr, const void* taps, size_t length, TapKind kind);
    void unregisterFilter(const void* filterPtr);
    bool lookupFilter(const void* filterPtr, TapEntry& out);

    void firProcessRealComplex(
        const complex<float>* input,
        const float* taps,
        size_t tapsLen,
        unsigned int decimation,
        complex<float>* output,
        size_t outCount
    );

    void firProcessComplexComplex(
        const complex<float>* input,
        const complex<float>* taps,
        size_t tapsLen,
        unsigned int decimation,
        complex<float>* output,
        size_t outCount
    );

    void firProcessRealFloat(
        const float* input,
        const float* taps,
        size_t tapsLen,
        unsigned int decimation,
        float* output,
        size_t outCount
    );

} // namespace FirInternal
} // namespace Csdr
