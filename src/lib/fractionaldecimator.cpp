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

#include "fractionaldecimator.hpp"
#include "fir_internal.hpp"
#include "fmv.h"
#include <cmath>
#include <type_traits>
#include <vector>

using namespace Csdr;

namespace {

CSDR_TARGET_CLONES
static void interpBlockComplex(
    const complex<float>* __restrict input,
    int inputBaseIndex,
    complex<float>* __restrict output,
    const float* __restrict inv_denom,
    float* __restrict coeffs_buf,
    unsigned int num_poly_points,
    int xifirst,
    double& where,
    double rate,
    size_t limit,
    int& out_count,
    int& last_index
) {
    int oi = 0;
    int index_high, index = 0;
    while ((index_high = (int)std::ceil(where)) < (int)limit) {
        index = index_high - 1;
        float xwhere = (float)(where - index);
        coeffs_buf[0] = 1.0f;
        for (unsigned int i = 1; i < num_poly_points; i++) {
            coeffs_buf[i] = coeffs_buf[i - 1] * (xwhere - (float)(xifirst + (int)i - 1));
        }
        float suffix = 1.0f;
        for (int i = (int)num_poly_points - 1; i >= 0; i--) {
            coeffs_buf[i] = (coeffs_buf[i] * suffix) * inv_denom[i];
            suffix *= (xwhere - (float)(xifirst + i));
        }
        float re = 0.0f, im = 0.0f;
        const complex<float>* p = input + (index - inputBaseIndex);
        for (unsigned int i = 0; i < num_poly_points; i++) {
            float c = coeffs_buf[i];
            re += c * p[i].i();
            im += c * p[i].q();
        }
        output[oi++] = complex<float>(re, im);
        where += rate;
    }
    out_count = oi;
    last_index = index;
}

CSDR_TARGET_CLONES
static void interpBlockFloat(
    const float* __restrict input,
    int inputBaseIndex,
    float* __restrict output,
    const float* __restrict inv_denom,
    float* __restrict coeffs_buf,
    unsigned int num_poly_points,
    int xifirst,
    double& where,
    double rate,
    size_t limit,
    int& out_count,
    int& last_index
) {
    int oi = 0;
    int index_high, index = 0;
    while ((index_high = (int)std::ceil(where)) < (int)limit) {
        index = index_high - 1;
        float xwhere = (float)(where - index);
        coeffs_buf[0] = 1.0f;
        for (unsigned int i = 1; i < num_poly_points; i++) {
            coeffs_buf[i] = coeffs_buf[i - 1] * (xwhere - (float)(xifirst + (int)i - 1));
        }
        float suffix = 1.0f;
        for (int i = (int)num_poly_points - 1; i >= 0; i--) {
            coeffs_buf[i] = (coeffs_buf[i] * suffix) * inv_denom[i];
            suffix *= (xwhere - (float)(xifirst + i));
        }
        float acc = 0.0f;
        const float* p = input + (index - inputBaseIndex);
        for (unsigned int i = 0; i < num_poly_points; i++) {
            acc += coeffs_buf[i] * p[i];
        }
        output[oi++] = acc;
        where += rate;
    }
    out_count = oi;
    last_index = index;
}

} // namespace

template <typename T>
FractionalDecimator<T>::FractionalDecimator(float rate, unsigned int num_poly_points, FirFilter<T, float> *filter):
    num_poly_points(num_poly_points &~ 1),
    poly_precalc_denomiator((float*) malloc(this->num_poly_points * sizeof(float))),
    xifirst(-(this->num_poly_points / 2) + 1),
    xilast(this->num_poly_points / 2),
    coeffs_buf((float*) malloc(this->num_poly_points * sizeof(float))),
    rate(rate),
    filter(filter)
{
    int id = 0;
    for (int xi = xifirst; xi <= xilast; xi++) {
        float denom = 1.0f;
        for(int xj = xifirst; xj <= xilast; xj++) {
            if (xi != xj) denom *= (xi - xj);
        }
        poly_precalc_denomiator[id] = 1.0f / denom;
        id++;
    }

    where = -xifirst;
}

template <typename T>
FractionalDecimator<T>::~FractionalDecimator() {
    free(poly_precalc_denomiator);
    free(coeffs_buf);
}

template <typename T>
bool FractionalDecimator<T>::canProcess() {
    std::lock_guard<std::mutex> lock(this->processMutex);
    size_t size = std::min(this->reader->available(), (size_t) std::ceil(this->writer->writeable() / rate));
    size_t filterLen = filter != nullptr ? filter->getOverhead() : 0;
    return std::ceil(where) + num_poly_points + filterLen < size;
}

template <typename T>
void FractionalDecimator<T>::process() {
    std::lock_guard<std::mutex> lock(this->processMutex);
    int oi = 0;
    int index_high, index = 0;
    size_t size = std::min(this->reader->available(), (size_t) std::ceil(this->writer->writeable() / rate));
    size_t filterLen = filter != nullptr ? filter->getOverhead() : 0;
    if (size <= num_poly_points + filterLen) return;

    size_t limit = size - num_poly_points - filterLen;
    int firstCeil = (int)std::ceil(where);
    if (firstCeil >= (int)limit) return;

    T* input = this->reader->getReadPointer();
    T* output = this->writer->getWritePointer();

    if (filter == nullptr) {
        if (std::is_same<T, complex<float>>::value) {
            interpBlockComplex(
                reinterpret_cast<const complex<float>*>(input), 0,
                reinterpret_cast<complex<float>*>(output),
                poly_precalc_denomiator, coeffs_buf, num_poly_points, xifirst,
                where, rate, limit, oi, index
            );
        } else {
            interpBlockFloat(
                reinterpret_cast<const float*>(input), 0,
                reinterpret_cast<float*>(output),
                poly_precalc_denomiator, coeffs_buf, num_poly_points, xifirst,
                where, rate, limit, oi, index
            );
        }
        int input_processed = index + xifirst;
        where -= input_processed;
        this->reader->advance(input_processed);
        this->writer->advance(oi);
        return;
    }

    // When pre-filtering is enabled and rate < num_poly_points, pre-evaluate the FIR filter once across
    // the active input window instead of re-evaluating overlapping polynomial points up to num_poly_points times.
    FirInternal::TapEntry tapEntry;
    int firstIdx = firstCeil - 1;
    if (firstIdx >= 0 && rate < (float)num_poly_points && FirInternal::lookupFilter(filter, tapEntry)) {
        size_t spanLen = (limit - 1 - (size_t)firstIdx) + num_poly_points;
        if (std::is_same<T, complex<float>>::value && tapEntry.kind == FirInternal::TapKind::REAL_COMPLEX) {
            thread_local std::vector<complex<float>> tlFilteredComplex;
            if (tlFilteredComplex.size() < spanLen) tlFilteredComplex.resize(spanLen);
            FirInternal::firProcessRealComplex(
                reinterpret_cast<const complex<float>*>(input) + firstIdx,
                static_cast<const float*>(tapEntry.taps),
                tapEntry.length,
                1u,
                tlFilteredComplex.data(),
                spanLen
            );
            interpBlockComplex(
                tlFilteredComplex.data(), firstIdx,
                reinterpret_cast<complex<float>*>(output),
                poly_precalc_denomiator, coeffs_buf, num_poly_points, xifirst,
                where, rate, limit, oi, index
            );
            int input_processed = index + xifirst;
            where -= input_processed;
            this->reader->advance(input_processed);
            this->writer->advance(oi);
            return;
        } else if (std::is_same<T, float>::value && tapEntry.kind == FirInternal::TapKind::REAL_FLOAT) {
            thread_local std::vector<float> tlFilteredFloat;
            if (tlFilteredFloat.size() < spanLen) tlFilteredFloat.resize(spanLen);
            FirInternal::firProcessRealFloat(
                reinterpret_cast<const float*>(input) + firstIdx,
                static_cast<const float*>(tapEntry.taps),
                tapEntry.length,
                1u,
                tlFilteredFloat.data(),
                spanLen
            );
            interpBlockFloat(
                tlFilteredFloat.data(), firstIdx,
                reinterpret_cast<float*>(output),
                poly_precalc_denomiator, coeffs_buf, num_poly_points, xifirst,
                where, rate, limit, oi, index
            );
            int input_processed = index + xifirst;
            where -= input_processed;
            this->reader->advance(input_processed);
            this->writer->advance(oi);
            return;
        }
    }

    while ((index_high = std::ceil(where)) + num_poly_points + filterLen < size) {
        index = index_high - 1;
        float xwhere = (float) (where - index);
        coeffs_buf[0] = 1.0f;
        for (unsigned int i = 1; i < num_poly_points; i++) {
            coeffs_buf[i] = coeffs_buf[i - 1] * (xwhere - (float)(xifirst + (int)i - 1));
        }
        float suffix = 1.0f;
        for (int i = (int)num_poly_points - 1; i >= 0; i--) {
            coeffs_buf[i] = (coeffs_buf[i] * suffix) * poly_precalc_denomiator[i];
            suffix *= (xwhere - (float)(xifirst + i));
        }
        T acc = 0;
        SparseView<T> sparse = filter->sparse(input);
        for (unsigned int i = 0; i < num_poly_points; i++) {
            acc += coeffs_buf[i] * sparse[index + i];
        }
        output[oi++] = acc;
        where += rate;
    }

    int input_processed = index + xifirst;
    where -= input_processed;

    this->reader->advance(input_processed);
    this->writer->advance(oi);
}

namespace Csdr {
    template class FractionalDecimator<float>;
    template class FractionalDecimator<complex<float>>;
}
