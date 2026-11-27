# Copyright (c) 2021-2022 Jakob Ketterl <jakob.ketterl@gmx.de>
#
# This file is part of libcsdr.
#
# libcsdr is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# libcsdr is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with libcsdr.  If not, see <https://www.gnu.org/licenses/>.

option(USE_FMV "Enable Function Multi-Versioning (target_clones) when supported by compiler" ON)

set(HAS_IFUNC FALSE)
set(CSDR_FMV_MODE 0)

if (USE_FMV AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    foreach (_fmv_mode 1 2 3)
        try_compile(
            _has_fmv_mode_${_fmv_mode}
            "${CMAKE_CURRENT_BINARY_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ifunc_test.cpp"
            COMPILE_DEFINITIONS "-DCSDR_FMV_MODE=${_fmv_mode}"
        )
        if (_has_fmv_mode_${_fmv_mode})
            set(HAS_IFUNC TRUE)
            set(CSDR_FMV_MODE ${_fmv_mode})
            message(STATUS "Function multi-versioning (target_clones) enabled (mode ${CSDR_FMV_MODE})")
            break()
        endif()
    endforeach()
    if (NOT HAS_IFUNC)
        message(STATUS "Compiler/libc does not support C++ target_clones; building without FMV")
    endif()
endif()
