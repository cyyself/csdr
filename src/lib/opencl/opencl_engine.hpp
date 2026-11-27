/*
This software is part of libcsdr, a set of simple DSP routines for
Software Defined Radio.

SPDX-License-Identifier: GPL-3.0-or-later
*/

#pragma once

#include "complex.hpp"
#include "module.hpp"
#include "reader.hpp"
#include "writer.hpp"
#include "ringbuffer.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>

namespace Csdr {
namespace OclAccel {

    enum class OclTapKind : uint32_t {
        REAL_COMPLEX = 0,
        COMPLEX_COMPLEX = 1,
        REAL_FLOAT = 2
    };

    enum class OclConvertMode : uint32_t {
        CS16_TO_CF32 = 0,
        CU8_TO_CF32 = 1,
        CF32_TO_CS16 = 2,
        CF32_TO_CU8 = 3
    };

    bool isAvailable();
    bool isCpuBackend();

    // Ringbuffer<complex<float>> lifecycle & coherency hooks
    void registerRingbuffer(Ringbuffer<complex<float>>* rb, complex<float>* data, size_t size, size_t* writePosPtr);
    void unregisterRingbuffer(Ringbuffer<complex<float>>* rb);
    bool isCurrentThreadOclAdvance();
    void onRingbufferCpuAdvance(Ringbuffer<complex<float>>* rb, size_t howMuch);
    void onRingbufferCpuRead(Ringbuffer<complex<float>>* rb);
    void onRingbufferCpuWrite(Ringbuffer<complex<float>>* rb);

    void registerRingbufferReader(RingbufferReader<complex<float>>* reader, Ringbuffer<complex<float>>* rb, size_t* readPosPtr);
    void unregisterRingbufferReader(RingbufferReader<complex<float>>* reader);

    // ShiftAddfast & ShiftMath lifecycle & execution hooks
    void registerShiftAddfast(UntypedModule* mod, float rate, float* startingPhasePtr);
    void updateShiftAddfastRate(UntypedModule* mod, float rate);
    void registerShiftMath(UntypedModule* mod, float rate, float* phasePtr);
    void updateShiftMathRate(UntypedModule* mod, float rate);
    void unregisterModule(UntypedModule* mod);

    bool shiftCanProcess(UntypedModule* mod, Reader<complex<float>>* reader, Writer<complex<float>>* writer, size_t blockLen);
    bool shiftWaitIfCoalescing(UntypedModule* mod, std::unique_lock<std::mutex>& lock);
    void shiftUnblock(UntypedModule* mod);
    bool shiftProcess(UntypedModule* mod, Reader<complex<float>>* reader, Writer<complex<float>>* writer, size_t blockLen);
    bool shiftMathModuleProcess(UntypedModule* mod, Reader<complex<float>>* reader, Writer<complex<float>>* writer);
    bool shiftMathRawProcess(UntypedModule* mod, const complex<float>* input, complex<float>* output, size_t count);

    // FirFilter, FilterModule & FirDecimate hooks
    void registerFirTaps(const void* filterPtr, const void* taps, size_t length, OclTapKind kind);
    void unregisterFirTaps(const void* filterPtr);
    void unregisterFirExec(const void* execPtr);

    bool firDecimateProcess(
        const void* firDecPtr,
        const void* lowpassPtr,
        unsigned int decimation,
        size_t tapsLength,
        Reader<complex<float>>* reader,
        Writer<complex<float>>* writer
    );

    bool firFilterModuleComplexProcess(
        const void* modPtr,
        const void* filterPtr,
        size_t filterOverhead,
        size_t minProcSize,
        Reader<complex<float>>* reader,
        Writer<complex<float>>* writer
    );

    bool firFilterModuleFloatProcess(
        const void* modPtr,
        const void* filterPtr,
        size_t filterOverhead,
        size_t minProcSize,
        Reader<float>* reader,
        Writer<float>* writer
    );

    bool firRawComplexProcess(const void* filterPtr, const complex<float>* input, complex<float>* output, size_t count);
    bool firRawFloatProcess(const void* filterPtr, const float* input, float* output, size_t count);

    // Wideband Converter hooks
    bool converterModuleProcess(UntypedModule* mod, OclConvertMode mode, void* readerVoid, void* writerVoid);
    bool converterRawProcess(UntypedModule* mod, OclConvertMode mode, const void* input, void* output, size_t count);

} // namespace OclAccel
} // namespace Csdr
