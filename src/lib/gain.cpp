/*
Copyright (c) 2021 Jakob Ketterl <jakob.ketterl@gmx.de>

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

#include "gain.hpp"
#include "fmv.h"

using namespace Csdr;

namespace {

CSDR_TARGET_CLONES
static void gainFloatKernel(const float* __restrict in, float* __restrict out, size_t n, float g) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = in[i] * g;
    }
}

} // namespace

template<typename T>
Gain<T>::Gain(float gain): gain(gain) {}

template<>
void Gain<float>::process(float *input, float *output, size_t size) {
    gainFloatKernel(input, output, size, gain);
}

template<>
void Gain<complex<float>>::process(complex<float> *input, complex<float> *output, size_t size) {
    gainFloatKernel(reinterpret_cast<const float*>(input), reinterpret_cast<float*>(output), size * 2, gain);
}

namespace Csdr {
    template class Gain<float>;
    template class Gain<complex<float>>;
}
