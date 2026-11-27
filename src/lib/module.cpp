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

#include "module.hpp"
#ifdef CSDR_OPENCL
#include "shift.hpp"
#include "converter.hpp"
#include "opencl/opencl_engine.hpp"
#include <type_traits>
#include <typeinfo>
#endif

#include <algorithm>

using namespace Csdr;

template <typename T, typename U>
Module<T, U>::~Module() {
    std::lock_guard<std::mutex> lock(processMutex);
#ifdef CSDR_OPENCL
    OclAccel::unregisterModule(this);
#endif
}

template <typename T, typename U>
void Module<T, U>::wait(std::unique_lock<std::mutex>& lock) {
#ifdef CSDR_OPENCL
    if (std::is_same<T, complex<float>>::value && std::is_same<U, complex<float>>::value) {
        if (OclAccel::shiftWaitIfCoalescing(this, lock)) {
            return;
        }
    }
#endif
    waitingReader = this->getReader();

    // we are in a consistent state, so we can unlock during the blocking op
    lock.unlock();
    waitingReader->wait();
    lock.lock();

    waitingReader = nullptr;
}

template <typename T, typename U>
void Module<T, U>::unblock() {
#ifdef CSDR_OPENCL
    if (std::is_same<T, complex<float>>::value && std::is_same<U, complex<float>>::value) {
        OclAccel::shiftUnblock(this);
    }
#endif
    auto r = waitingReader;
    if (r != nullptr) {
        r->unblock();
    }
}

template <typename T, typename U>
void Module<T, U>::setWriter(Writer<U> *writer) {
    std::lock_guard<std::mutex> lock(processMutex);
    Source<U>::setWriter(writer);
}

template <typename T, typename U>
void Module<T, U>::setReader(Reader<T> *reader) {
    std::lock_guard<std::mutex> lock(processMutex);
    Sink<T>::setReader(reader);
    if (reader != waitingReader) waitingReader = nullptr;
}

template <typename T, typename U>
bool AnyLengthModule<T, U>::canProcess() {
    std::lock_guard<std::mutex> lock(this->processMutex);
    return getWorkSize() > 0;
}

template <typename T, typename U>
size_t AnyLengthModule<T, U>::getWorkSize() {
    return std::min({this->reader->available(), this->writer->writeable(), maxLength()});
}

template <typename T, typename U>
void AnyLengthModule<T, U>::process() {
    std::lock_guard<std::mutex> lock(this->processMutex);
#ifdef CSDR_OPENCL
    if (OclAccel::isAvailable()) {
        if (std::is_same<T, complex<float>>::value && std::is_same<U, complex<float>>::value &&
            typeid(*this) == typeid(ShiftMath)) {
            if (OclAccel::shiftMathModuleProcess(
                    this,
                    reinterpret_cast<Reader<complex<float>>*>(this->reader),
                    reinterpret_cast<Writer<complex<float>>*>(this->writer))) {
                return;
            }
        } else if (std::is_same<T, complex<short>>::value && std::is_same<U, complex<float>>::value &&
                   typeid(*this) == typeid(Converter<complex<short>, complex<float>>)) {
            if (OclAccel::converterModuleProcess(this, OclAccel::OclConvertMode::CS16_TO_CF32, this->reader, this->writer)) {
                return;
            }
        } else if (std::is_same<T, complex<unsigned char>>::value && std::is_same<U, complex<float>>::value &&
                   typeid(*this) == typeid(Converter<complex<unsigned char>, complex<float>>)) {
            if (OclAccel::converterModuleProcess(this, OclAccel::OclConvertMode::CU8_TO_CF32, this->reader, this->writer)) {
                return;
            }
        } else if (std::is_same<T, complex<float>>::value && std::is_same<U, complex<short>>::value &&
                   typeid(*this) == typeid(Converter<complex<float>, complex<short>>)) {
            if (OclAccel::converterModuleProcess(this, OclAccel::OclConvertMode::CF32_TO_CS16, this->reader, this->writer)) {
                return;
            }
        } else if (std::is_same<T, complex<float>>::value && std::is_same<U, complex<unsigned char>>::value &&
                   typeid(*this) == typeid(Converter<complex<float>, complex<unsigned char>>)) {
            if (OclAccel::converterModuleProcess(this, OclAccel::OclConvertMode::CF32_TO_CU8, this->reader, this->writer)) {
                return;
            }
        }
    }
#endif
    size_t available = getWorkSize();
    process(this->reader->getReadPointer(), this->writer->getWritePointer(), available);
    this->reader->advance(available);
    this->writer->advance(available);
}

template <typename T, typename U>
bool FixedLengthModule<T, U>::canProcess() {
    std::lock_guard<std::mutex> lock(this->processMutex);
    size_t length = getLength();
#ifdef CSDR_OPENCL
    if (std::is_same<T, complex<float>>::value && std::is_same<U, complex<float>>::value &&
        OclAccel::isAvailable() && typeid(*this) == typeid(ShiftAddfast)) {
        return OclAccel::shiftCanProcess(
            this,
            reinterpret_cast<Reader<complex<float>>*>(this->reader),
            reinterpret_cast<Writer<complex<float>>*>(this->writer),
            length
        );
    }
#endif
    return (this->reader->available() > length && this->writer->writeable() > length);
}

template <typename T, typename U>
void FixedLengthModule<T, U>::process () {
    std::lock_guard<std::mutex> lock(this->processMutex);
    size_t length = getLength();
#ifdef CSDR_OPENCL
    if (std::is_same<T, complex<float>>::value && std::is_same<U, complex<float>>::value &&
        OclAccel::isAvailable() && typeid(*this) == typeid(ShiftAddfast)) {
        if (OclAccel::shiftProcess(
                this,
                reinterpret_cast<Reader<complex<float>>*>(this->reader),
                reinterpret_cast<Writer<complex<float>>*>(this->writer),
                length)) {
            return;
        }
    }
#endif
    process(this->reader->getReadPointer(), this->writer->getWritePointer());
    this->reader->advance(length);
    this->writer->advance(length);
}

namespace Csdr {
    template class Module<short, short>;
    template class Module<float, float>;
    template class Module<float, complex<float>>;
    template class Module<complex<float>, float>;
    template class Module<short, float>;
    template class Module<float, short>;
    template class Module<complex<short>, complex<short>>;
    template class Module<complex<float>, complex<float>>;
    template class Module<short, unsigned char>;
    template class Module<unsigned char, short>;
    template class Module<float, unsigned char>;
    template class Module<unsigned char, float>;
    template class Module<unsigned char, complex<short>>;
    template class Module<complex<float>, unsigned char>;
    template class Module<unsigned char, unsigned char>;
    template class Module<complex<float>, complex<short>>;
    template class Module<complex<short>, complex<float>>;
    template class Module<complex<short>, short>;
    template class Module<complex<short>, unsigned char>;
    template class Module<complex<float>, complex<unsigned char>>;
    template class Module<complex<unsigned char>, complex<float>>;
    template class Module<complex<unsigned char>, short>;

    template class AnyLengthModule<short, short>;
    template class AnyLengthModule<float, float>;
    template class AnyLengthModule<complex<float>, float>;
    template class AnyLengthModule<short, float>;
    template class AnyLengthModule<float, short>;
    template class AnyLengthModule<unsigned char, float>;
    template class AnyLengthModule<float, unsigned char>;
    template class AnyLengthModule<complex<float>, complex<float>>;
    template class AnyLengthModule<complex<float>, unsigned char>;
    template class AnyLengthModule<complex<float>, complex<short>>;
    template class AnyLengthModule<complex<short>, complex<float>>;
    template class AnyLengthModule<complex<float>, complex<unsigned char>>;
    template class AnyLengthModule<complex<unsigned char>, complex<float>>;

    template class FixedLengthModule<float, float>;
    template class FixedLengthModule<complex<float>, complex<float>>;
}
