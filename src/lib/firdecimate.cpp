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

#include "firdecimate.hpp"
#include "fir_internal.hpp"
#ifdef CSDR_OPENCL
#include "opencl/opencl_engine.hpp"
#endif

using namespace Csdr;

FirDecimate::FirDecimate(unsigned int decimation, float transitionBandwidth, Window* window, float cutoff):
    decimation(decimation),
    lowpass(new LowPassFilter<complex<float>>(cutoff / (float) decimation, transitionBandwidth, window))
{}

FirDecimate::FirDecimate(unsigned int decimation, float transitionBandwidth, Window* window):
    FirDecimate(decimation, transitionBandwidth, window, 0.5f)
{}

FirDecimate::~FirDecimate() {
#ifdef CSDR_OPENCL
    OclAccel::unregisterFirExec(this);
#endif
    delete lowpass;
}

void FirDecimate::process() {
    std::lock_guard<std::mutex> lock(processMutex);
    size_t available = reader->available();
    size_t writeable = writer->writeable();
    size_t lpLen = lowpass->getOverhead();

    // sanity check
    // if this condition is not met, the calculation below produces impossible results due to negative numbers
    if (available < lpLen) return;

#ifdef CSDR_OPENCL
    if (OclAccel::firDecimateProcess(this, lowpass, decimation, lpLen, reader, writer)) {
        return;
    }
#endif

    size_t samples = std::min((available - lpLen) / decimation, writeable);
    if (samples == 0) return;

    complex<float>* input = reader->getReadPointer();
    complex<float>* output = writer->getWritePointer();
    FirInternal::TapEntry entry;
    if (FirInternal::lookupFilter(lowpass, entry) && entry.kind == FirInternal::TapKind::REAL_COMPLEX) {
        FirInternal::firProcessRealComplex(
            input,
            static_cast<const float*>(entry.taps),
            entry.length,
            decimation,
            output,
            samples
        );
    } else {
        SparseView<complex<float>> sparseView = lowpass->sparse(input);
        for (size_t i = 0; i < samples; i++) {
            output[i] = sparseView[i * decimation];
        }
    }
    reader->advance(samples * decimation);
    writer->advance(samples);
}

bool FirDecimate::canProcess() {
    std::lock_guard<std::mutex> lock(processMutex);
    size_t available = reader->available();
    size_t writeable = writer->writeable();
    size_t lpLen = lowpass->getOverhead();
    return available > lpLen && (available - lpLen) / decimation > 0 && writeable > 0;
}
