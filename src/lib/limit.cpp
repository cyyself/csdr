/*
Copyright (c) 2021 Jakob Ketterl <jakob.ketterl@gmx.de>
Copyright (c) 2026 Marat Fayzullin <luarvique@gmail.com>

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

#include "limit.hpp"
#include "fmv.h"
#include <algorithm>
#include <cmath>
#include <type_traits>

using namespace Csdr;

namespace {

CSDR_TARGET_CLONES
static void limitFloatKernel(const float* __restrict in, float* __restrict out, size_t n, float maxAmp) {
    const float minAmp = -maxAmp;
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::min(maxAmp, std::max(minAmp, in[i]));
    }
}

} // namespace

template <typename T>
Limit<T>::Limit(float maxAmplitude): maxAmplitude(maxAmplitude) {}

template <typename T>
void Limit<T>::process(T *input, T *output, size_t size) {
    if (std::is_same<T, float>::value) {
        limitFloatKernel(reinterpret_cast<const float*>(input), reinterpret_cast<float*>(output), size, maxAmplitude);
    } else {
        limitFloatKernel(reinterpret_cast<const float*>(input), reinterpret_cast<float*>(output), size * 2, maxAmplitude);
    }
}

template <>
float Limit<float>::limit(float in) {
    return std::min(maxAmplitude, std::max(-maxAmplitude, in));
}

template <>
complex<float> Limit<complex<float>>::limit(complex<float> in) {
    return complex<float>(std::complex<float>(
        std::min(maxAmplitude, std::max(-maxAmplitude, in.i())),
        std::min(maxAmplitude, std::max(-maxAmplitude, in.q()))
    ));
}

namespace Csdr {
    template class Limit<float>;
    template class Limit<complex<float>>;
}
