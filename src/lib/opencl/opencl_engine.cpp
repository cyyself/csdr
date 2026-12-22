/*
This software is part of libcsdr, a set of simple DSP routines for
Software Defined Radio.

SPDX-License-Identifier: GPL-3.0-or-later
*/

#define CL_TARGET_OPENCL_VERSION 120
#include "opencl/opencl_engine.hpp"

#include <CL/cl.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace Csdr {
namespace OclAccel {

namespace {

static const char* kOpenClKernelSource = R"CLC(
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void shift_kernel(
    __global const float2* restrict in_data,
    __global float2* restrict out_data,
    uint count,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask,
    ulong phase0,
    ulong step,
    uint step_offset
) {
    uint idx = get_global_id(0);
    if (idx >= count) return;

    ulong ph = phase0 + (ulong)(idx + step_offset) * step;
    int phase_hi = (int)(ph >> 32);
    float angle = (float)phase_hi * 1.46291807926715968105e-9f;
#ifdef CSDR_PRECISE_SHIFT
    float c;
    float s = sincos(angle, &c);
#else
    // Hardware sin/cos: angle is already reduced to [-pi, pi) by the fixed-point phase, where the native
    // instructions are accurate to ~1e-6 (spurs far below a 12-bit ADC's noise floor) and ~1.7x faster.
    float s = native_sin(angle);
    float c = native_cos(angle);
#endif

    float2 x = in_data[(in_offset + idx) & in_mask];
    out_data[(out_offset + idx) & out_mask] = (float2)(c * x.x - s * x.y, s * x.x + c * x.y);
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void fir_decimate_many_kernel(
    __global const float2* restrict in_data,
    __global const float* restrict taps,
    __global float2* restrict out_data,
    uint out_count,
    uint decimation,
    uint taps_len,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask
) {
    __local float2 s_in[2048];
    uint wg_m0 = get_group_id(0) * 64u;
    if (wg_m0 >= out_count) return;

    uint lid = get_local_id(0);
    uint valid_m = min(64u, out_count - wg_m0);
    uint span = (valid_m - 1u) * decimation + taps_len;
    uint wg_in_base = in_offset + wg_m0 * decimation;

    for (uint i = lid; i < span; i += 64u) {
        s_in[i] = in_data[(wg_in_base + i) & in_mask];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint m = wg_m0 + lid;
    if (m >= out_count) return;

    uint local_base = lid * decimation;
    float2 acc = (float2)(0.0f, 0.0f);
    for (uint t = 0u; t < taps_len; ++t) {
        float h = taps[t];
        acc = mad(s_in[local_base + t], (float2)(h, h), acc);
    }
    out_data[(out_offset + m) & out_mask] = acc;
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void fir_decimate_reduce_kernel(
    __global const float2* restrict in_data,
    __global const float* restrict taps,
    __global float2* restrict out_data,
    uint out_count,
    uint decimation,
    uint taps_len,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask
) {
    __local float2 s_sum0[256];
    __local float2 s_sum1[256];
    __local float2 s_sum2[256];
    __local float2 s_sum3[256];

    uint m0 = get_group_id(0) * 4u;
    if (m0 >= out_count) return;

    uint tid = get_local_id(0);
    uint base0 = in_offset + m0 * decimation;
    uint base1 = (m0 + 1u < out_count) ? (base0 + decimation) : base0;
    uint base2 = (m0 + 2u < out_count) ? (base0 + 2u * decimation) : base0;
    uint base3 = (m0 + 3u < out_count) ? (base0 + 3u * decimation) : base0;

    float2 acc0 = (float2)(0.0f, 0.0f);
    float2 acc1 = (float2)(0.0f, 0.0f);
    float2 acc2 = (float2)(0.0f, 0.0f);
    float2 acc3 = (float2)(0.0f, 0.0f);

    for (uint t = tid; t < taps_len; t += 256u) {
        float h = taps[t];
        float2 hv = (float2)(h, h);
        acc0 = mad(in_data[(base0 + t) & in_mask], hv, acc0);
        acc1 = mad(in_data[(base1 + t) & in_mask], hv, acc1);
        acc2 = mad(in_data[(base2 + t) & in_mask], hv, acc2);
        acc3 = mad(in_data[(base3 + t) & in_mask], hv, acc3);
    }

    s_sum0[tid] = acc0;
    s_sum1[tid] = acc1;
    s_sum2[tid] = acc2;
    s_sum3[tid] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = 128u; s >= 2u; s >>= 1u) {
        if (tid < s) {
            s_sum0[tid] += s_sum0[tid + s];
            s_sum1[tid] += s_sum1[tid + s];
            s_sum2[tid] += s_sum2[tid + s];
            s_sum3[tid] += s_sum3[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid == 0u) {
        out_data[(out_offset + m0) & out_mask] = s_sum0[0] + s_sum0[1];
        if (m0 + 1u < out_count) out_data[(out_offset + m0 + 1u) & out_mask] = s_sum1[0] + s_sum1[1];
        if (m0 + 2u < out_count) out_data[(out_offset + m0 + 2u) & out_mask] = s_sum2[0] + s_sum2[1];
        if (m0 + 3u < out_count) out_data[(out_offset + m0 + 3u) & out_mask] = s_sum3[0] + s_sum3[1];
    }
}

// Polyphase tiled decimating FIR (real taps, complex data) for long filters; replaces fir_decimate_reduce_kernel
// when Q = ceil(taps_len / decimation) <= POLY_QMAX. Same taps and math, ~1.5-5x faster on long OpenWebRX filters:
//   y[m] = sum_t h[t] x[m*D + t],  t = q*D + r  ->  y[m] = sum_r sum_q h[q*D + r] * x[(m+q)*D + r]
// Work-group = 32 column lanes (s) x 8 output groups (g) = 256 threads, tile = 32 consecutive outputs.
// For each 32-column chunk of r, the (32+Q-1) x 32 input tile and Q x 32 tap tile are staged in local memory,
// so each input/tap is fetched from global memory once per 32 outputs (the reduce kernel: once per 1-4 outputs).
// Thread (g, s) owns column r0+s and outputs 4g..4g+3; the 4 x values slide along q (register blocking: every
// local read feeds 4 MACs). The next chunk's global loads are issued before computing the current chunk.
// The 32 lane partials per output are summed in local memory at the end (aliasing the x tile).
#define POLY_S 32
#define POLY_G 8
#define POLY_R 4
#define POLY_M (POLY_G * POLY_R)
#define POLY_QMAX 32
#define POLY_ROWS 65
#define POLY_NT (POLY_S * POLY_G)
#define POLY_XL ((POLY_ROWS * POLY_S + POLY_NT - 1) / POLY_NT)
#define POLY_HL ((POLY_QMAX * POLY_S + POLY_NT - 1) / POLY_NT)

__kernel __attribute__((reqd_work_group_size(POLY_NT, 1, 1)))
void fir_decimate_poly_kernel(
    __global const float2* restrict in_data,
    __global const float* restrict taps,
    __global float2* restrict out_data,
    uint out_count,
    uint decimation,
    uint taps_len,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask
) {
    __local float2 xs[POLY_S * POLY_ROWS];
    __local float hs[POLY_QMAX * POLY_S];

    const uint lid = get_local_id(0);
    const uint s = lid % POLY_S;
    const uint g = lid / POLY_S;
    const uint m0 = get_group_id(0) * POLY_M;
    if (m0 >= out_count) return;
    const uint D = decimation;
    const uint L = taps_len;
    const uint nOut = min((uint)POLY_M, out_count - m0);
    const uint Q = (L + D - 1u) / D;
    const uint rows = nOut + Q - 1u;
    const uint base = in_offset + m0 * D;

    float2 xv[POLY_XL];
    float hv[POLY_HL];
    #pragma unroll
    for (uint k = 0; k < POLY_XL; ++k) {
        const uint idx = lid + k * POLY_NT; const uint j = idx / POLY_S; const uint c = idx % POLY_S;
        xv[k] = (j < rows && c < D) ? in_data[(base + j * D + c) & in_mask] : (float2)(0.0f, 0.0f);
    }
    #pragma unroll
    for (uint k = 0; k < POLY_HL; ++k) {
        const uint idx = lid + k * POLY_NT; const uint q = idx / POLY_S; const uint c = idx % POLY_S; const uint t = q * D + c;
        hv[k] = (q < Q && c < D && t < L) ? taps[t] : 0.0f;
    }

    float2 a0 = (float2)(0.0f), a1 = (float2)(0.0f), a2 = (float2)(0.0f), a3 = (float2)(0.0f);
    for (uint r0 = 0; r0 < D; r0 += POLY_S) {
        #pragma unroll
        for (uint k = 0; k < POLY_XL; ++k) {
            const uint idx = lid + k * POLY_NT;
            if (idx < POLY_ROWS * POLY_S) xs[(idx % POLY_S) * POLY_ROWS + idx / POLY_S] = xv[k];
        }
        #pragma unroll
        for (uint k = 0; k < POLY_HL; ++k) {
            const uint idx = lid + k * POLY_NT;
            if (idx < POLY_QMAX * POLY_S) hs[idx] = hv[k];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint r1 = r0 + POLY_S;
        if (r1 < D) {
            #pragma unroll
            for (uint k = 0; k < POLY_XL; ++k) {
                const uint idx = lid + k * POLY_NT; const uint j = idx / POLY_S; const uint c = idx % POLY_S;
                xv[k] = (j < rows && r1 + c < D) ? in_data[(base + j * D + r1 + c) & in_mask] : (float2)(0.0f, 0.0f);
            }
            #pragma unroll
            for (uint k = 0; k < POLY_HL; ++k) {
                const uint idx = lid + k * POLY_NT; const uint q = idx / POLY_S; const uint c = idx % POLY_S; const uint t = q * D + r1 + c;
                hv[k] = (q < Q && r1 + c < D && t < L) ? taps[t] : 0.0f;
            }
        }

        __local const float2* xc = xs + s * POLY_ROWS + g * POLY_R;
        __local const float* hc = hs + s;
        float2 x0 = xc[0], x1 = xc[1], x2 = xc[2];
        for (uint q = 0; q < Q; ++q) {
            const float2 x3 = xc[q + 3];
            const float h = hc[q * POLY_S];
            const float2 hh = (float2)(h, h);
            a0 = mad(x0, hh, a0);
            a1 = mad(x1, hh, a1);
            a2 = mad(x2, hh, a2);
            a3 = mad(x3, hh, a3);
            x0 = x1; x1 = x2; x2 = x3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __local float2* red = xs;
    const uint o = g * POLY_R;
    red[s * POLY_M + o + 0] = a0;
    red[s * POLY_M + o + 1] = a1;
    red[s * POLY_M + o + 2] = a2;
    red[s * POLY_M + o + 3] = a3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < nOut) {
        float2 sum = (float2)(0.0f, 0.0f);
        #pragma unroll 8
        for (uint k = 0; k < POLY_S; ++k) sum += red[k * POLY_M + lid];
        out_data[(out_offset + m0 + lid) & out_mask] = sum;
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void fir_complex_many_kernel(
    __global const float2* restrict in_data,
    __global const float2* restrict taps,
    __global float2* restrict out_data,
    uint out_count,
    uint decimation,
    uint taps_len,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask
) {
    __local float2 s_in[2048];
    uint wg_m0 = get_group_id(0) * 64u;
    if (wg_m0 >= out_count) return;

    uint lid = get_local_id(0);
    uint valid_m = min(64u, out_count - wg_m0);
    uint span = (valid_m - 1u) * decimation + taps_len;
    uint wg_in_base = in_offset + wg_m0 * decimation;

    for (uint i = lid; i < span; i += 64u) {
        s_in[i] = in_data[(wg_in_base + i) & in_mask];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint m = wg_m0 + lid;
    if (m >= out_count) return;

    uint local_base = lid * decimation;
    float2 acc = (float2)(0.0f, 0.0f);
    for (uint t = 0u; t < taps_len; ++t) {
        float2 d = s_in[local_base + t];
        float2 h = taps[t];
        acc += (float2)(d.x * h.x - d.y * h.y, d.x * h.y + d.y * h.x);
    }
    out_data[(out_offset + m) & out_mask] = acc;
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void fir_complex_reduce_kernel(
    __global const float2* restrict in_data,
    __global const float2* restrict taps,
    __global float2* restrict out_data,
    uint out_count,
    uint decimation,
    uint taps_len,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask
) {
    __local float2 s_sum0[256];
    __local float2 s_sum1[256];
    __local float2 s_sum2[256];
    __local float2 s_sum3[256];

    uint m0 = get_group_id(0) * 4u;
    if (m0 >= out_count) return;

    uint tid = get_local_id(0);
    uint base0 = in_offset + m0 * decimation;
    uint base1 = (m0 + 1u < out_count) ? (base0 + decimation) : base0;
    uint base2 = (m0 + 2u < out_count) ? (base0 + 2u * decimation) : base0;
    uint base3 = (m0 + 3u < out_count) ? (base0 + 3u * decimation) : base0;

    float2 acc0 = (float2)(0.0f, 0.0f);
    float2 acc1 = (float2)(0.0f, 0.0f);
    float2 acc2 = (float2)(0.0f, 0.0f);
    float2 acc3 = (float2)(0.0f, 0.0f);

    for (uint t = tid; t < taps_len; t += 256u) {
        float2 h = taps[t];
        float2 d0 = in_data[(base0 + t) & in_mask];
        float2 d1 = in_data[(base1 + t) & in_mask];
        float2 d2 = in_data[(base2 + t) & in_mask];
        float2 d3 = in_data[(base3 + t) & in_mask];
        acc0 += (float2)(d0.x * h.x - d0.y * h.y, d0.x * h.y + d0.y * h.x);
        acc1 += (float2)(d1.x * h.x - d1.y * h.y, d1.x * h.y + d1.y * h.x);
        acc2 += (float2)(d2.x * h.x - d2.y * h.y, d2.x * h.y + d2.y * h.x);
        acc3 += (float2)(d3.x * h.x - d3.y * h.y, d3.x * h.y + d3.y * h.x);
    }

    s_sum0[tid] = acc0;
    s_sum1[tid] = acc1;
    s_sum2[tid] = acc2;
    s_sum3[tid] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = 128u; s >= 2u; s >>= 1u) {
        if (tid < s) {
            s_sum0[tid] += s_sum0[tid + s];
            s_sum1[tid] += s_sum1[tid + s];
            s_sum2[tid] += s_sum2[tid + s];
            s_sum3[tid] += s_sum3[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid == 0u) {
        out_data[(out_offset + m0) & out_mask] = s_sum0[0] + s_sum0[1];
        if (m0 + 1u < out_count) out_data[(out_offset + m0 + 1u) & out_mask] = s_sum1[0] + s_sum1[1];
        if (m0 + 2u < out_count) out_data[(out_offset + m0 + 2u) & out_mask] = s_sum2[0] + s_sum2[1];
        if (m0 + 3u < out_count) out_data[(out_offset + m0 + 3u) & out_mask] = s_sum3[0] + s_sum3[1];
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void fir_float_kernel(
    __global const float* restrict in_data,
    __global const float* restrict taps,
    __global float* restrict out_data,
    uint out_count,
    uint decimation,
    uint taps_len,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask
) {
    __local float s_in[4096];
    uint wg_m0 = get_group_id(0) * 64u;
    if (wg_m0 >= out_count) return;

    uint lid = get_local_id(0);
    uint valid_m = min(64u, out_count - wg_m0);
    uint m = wg_m0 + lid;
    float acc = 0.0f;

    for (uint t0 = 0u; t0 < taps_len; t0 += 2048u) {
        uint t_chunk = min(2048u, taps_len - t0);
        uint span = (valid_m - 1u) * decimation + t_chunk;
        uint wg_in_base = in_offset + wg_m0 * decimation + t0;

        for (uint i = lid; i < span; i += 64u) {
            s_in[i] = in_data[(wg_in_base + i) & in_mask];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m < out_count) {
            uint local_base = lid * decimation;
            for (uint t = 0u; t < t_chunk; ++t) {
                acc = mad(s_in[local_base + t], taps[t0 + t], acc);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (m < out_count) {
        out_data[(out_offset + m) & out_mask] = acc;
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void convert_kernel(
    __global uint* packed_data,
    __global float2* cf_data,
    uint count,
    uint cf_offset,
    uint cf_mask,
    uint packed_offset,
    uint mode
) {
    uint idx = get_global_id(0);
    if (mode == 0u) {
        if (idx >= count) return;
        uint w = packed_data[packed_offset + idx];
        short re = (short)(w & 0xFFFFu);
        short im = (short)(w >> 16);
        cf_data[(cf_offset + idx) & cf_mask] = (float2)((float)re, (float)im) * (1.0f / 32767.0f);
    } else if (mode == 1u) {
        uint base = idx * 2u;
        if (base >= count) return;
        uint w = packed_data[packed_offset + idx];
        uint b0 = w & 0xFFu;
        uint b1 = (w >> 8) & 0xFFu;
        cf_data[(cf_offset + base) & cf_mask] = (float2)((float)b0, (float)b1) * (1.0f / 127.5f) - (float2)(1.0f, 1.0f);
        if (base + 1u < count) {
            uint b2 = (w >> 16) & 0xFFu;
            uint b3 = (w >> 24) & 0xFFu;
            cf_data[(cf_offset + base + 1u) & cf_mask] = (float2)((float)b2, (float)b3) * (1.0f / 127.5f) - (float2)(1.0f, 1.0f);
        }
    } else if (mode == 2u) {
        if (idx >= count) return;
        float2 c = cf_data[(cf_offset + idx) & cf_mask] * 32767.0f;
        int re = (int)c.x;
        int im = (int)c.y;
        packed_data[packed_offset + idx] = ((uint)re & 0xFFFFu) | (((uint)im & 0xFFFFu) << 16);
    } else {
        uint base = idx * 2u;
        if (base + 1u >= count) return;
        float2 c0 = cf_data[(cf_offset + base) & cf_mask] * 127.5f + (float2)(128.0f, 128.0f);
        float2 c1 = cf_data[(cf_offset + base + 1u) & cf_mask] * 127.5f + (float2)(128.0f, 128.0f);
        uint b0 = (uint)((int)c0.x) & 0xFFu;
        uint b1 = (uint)((int)c0.y) & 0xFFu;
        uint b2 = (uint)((int)c1.x) & 0xFFu;
        uint b3 = (uint)((int)c1.y) & 0xFFu;
        packed_data[packed_offset + idx] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

__kernel void shift_cpu_kernel(
    __global const float2* restrict in_data,
    __global float2* restrict out_data,
    uint count,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask,
    ulong phase0,
    ulong step,
    uint step_offset
) {
    uint idx = get_global_id(0);
    if (idx >= count) return;
    ulong ph = phase0 + (ulong)(idx + step_offset) * step;
    int phase_hi = (int)(ph >> 32);
    float angle = (float)phase_hi * 1.46291807926715968105e-9f;
    float c;
    float s = sincos(angle, &c);
    float2 x = in_data[(in_offset + idx) & in_mask];
    out_data[(out_offset + idx) & out_mask] = (float2)(c * x.x - s * x.y, s * x.x + c * x.y);
}

__kernel void fir_decimate_cpu_kernel(
    __global const float2* restrict in_data,
    __global const float* restrict taps,
    __global float2* restrict out_data,
    uint out_count,
    uint decimation,
    uint taps_len,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask
) {
    uint m0 = get_global_id(0) * 4u;
    if (m0 >= out_count) return;

    __global const float* restrict in_f = (__global const float* restrict)in_data;
    uint base0 = (in_offset + m0 * decimation) & in_mask;
    uint base1 = (m0 + 1u < out_count) ? ((in_offset + (m0 + 1u) * decimation) & in_mask) : base0;
    uint base2 = (m0 + 2u < out_count) ? ((in_offset + (m0 + 2u) * decimation) & in_mask) : base0;
    uint base3 = (m0 + 3u < out_count) ? ((in_offset + (m0 + 3u) * decimation) & in_mask) : base0;

    float8 v0 = (float8)(0.0f);
    float8 v1 = (float8)(0.0f);
    float8 v2 = (float8)(0.0f);
    float8 v3 = (float8)(0.0f);

    uint t = 0u;
    for (; t + 4u <= taps_len; t += 4u) {
        float4 h = vload4(0, taps + t);
        float8 hv = (float8)(h.x, h.x, h.y, h.y, h.z, h.z, h.w, h.w);
        v0 = mad(vload8(0, in_f + 2u * (base0 + t)), hv, v0);
        v1 = mad(vload8(0, in_f + 2u * (base1 + t)), hv, v1);
        v2 = mad(vload8(0, in_f + 2u * (base2 + t)), hv, v2);
        v3 = mad(vload8(0, in_f + 2u * (base3 + t)), hv, v3);
    }

    float2 acc0 = v0.s01 + v0.s23 + v0.s45 + v0.s67;
    float2 acc1 = v1.s01 + v1.s23 + v1.s45 + v1.s67;
    float2 acc2 = v2.s01 + v2.s23 + v2.s45 + v2.s67;
    float2 acc3 = v3.s01 + v3.s23 + v3.s45 + v3.s67;

    for (; t < taps_len; ++t) {
        float h = taps[t];
        float2 hv = (float2)(h, h);
        acc0 = mad(in_data[base0 + t], hv, acc0);
        acc1 = mad(in_data[base1 + t], hv, acc1);
        acc2 = mad(in_data[base2 + t], hv, acc2);
        acc3 = mad(in_data[base3 + t], hv, acc3);
    }

    out_data[(out_offset + m0) & out_mask] = acc0;
    if (m0 + 1u < out_count) out_data[(out_offset + m0 + 1u) & out_mask] = acc1;
    if (m0 + 2u < out_count) out_data[(out_offset + m0 + 2u) & out_mask] = acc2;
    if (m0 + 3u < out_count) out_data[(out_offset + m0 + 3u) & out_mask] = acc3;
}

__kernel void fir_complex_cpu_kernel(
    __global const float2* restrict in_data,
    __global const float2* restrict taps,
    __global float2* restrict out_data,
    uint out_count,
    uint decimation,
    uint taps_len,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask
) {
    uint m0 = get_global_id(0) * 4u;
    if (m0 >= out_count) return;

    __global const float* restrict in_f = (__global const float* restrict)in_data;
    __global const float* restrict tap_f = (__global const float* restrict)taps;
    uint base0 = (in_offset + m0 * decimation) & in_mask;
    uint base1 = (m0 + 1u < out_count) ? ((in_offset + (m0 + 1u) * decimation) & in_mask) : base0;
    uint base2 = (m0 + 2u < out_count) ? ((in_offset + (m0 + 2u) * decimation) & in_mask) : base0;
    uint base3 = (m0 + 3u < out_count) ? ((in_offset + (m0 + 3u) * decimation) & in_mask) : base0;

    float8 v0 = (float8)(0.0f);
    float8 v1 = (float8)(0.0f);
    float8 v2 = (float8)(0.0f);
    float8 v3 = (float8)(0.0f);
    const float8 sign_conj = (float8)(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);

    uint t = 0u;
    for (; t + 4u <= taps_len; t += 4u) {
        float8 h = vload8(0, tap_f + 2u * t);
        float8 hr = h.s00224466;
        float8 hi = h.s11335577 * sign_conj;

        float8 d0 = vload8(0, in_f + 2u * (base0 + t));
        float8 d1 = vload8(0, in_f + 2u * (base1 + t));
        float8 d2 = vload8(0, in_f + 2u * (base2 + t));
        float8 d3 = vload8(0, in_f + 2u * (base3 + t));

        v0 = mad(d0, hr, mad(d0.s10325476, hi, v0));
        v1 = mad(d1, hr, mad(d1.s10325476, hi, v1));
        v2 = mad(d2, hr, mad(d2.s10325476, hi, v2));
        v3 = mad(d3, hr, mad(d3.s10325476, hi, v3));
    }

    float2 acc0 = v0.s01 + v0.s23 + v0.s45 + v0.s67;
    float2 acc1 = v1.s01 + v1.s23 + v1.s45 + v1.s67;
    float2 acc2 = v2.s01 + v2.s23 + v2.s45 + v2.s67;
    float2 acc3 = v3.s01 + v3.s23 + v3.s45 + v3.s67;

    for (; t < taps_len; ++t) {
        float2 h = taps[t];
        float2 d0 = in_data[base0 + t];
        float2 d1 = in_data[base1 + t];
        float2 d2 = in_data[base2 + t];
        float2 d3 = in_data[base3 + t];
        acc0 += (float2)(d0.x * h.x - d0.y * h.y, d0.x * h.y + d0.y * h.x);
        acc1 += (float2)(d1.x * h.x - d1.y * h.y, d1.x * h.y + d1.y * h.x);
        acc2 += (float2)(d2.x * h.x - d2.y * h.y, d2.x * h.y + d2.y * h.x);
        acc3 += (float2)(d3.x * h.x - d3.y * h.y, d3.x * h.y + d3.y * h.x);
    }

    out_data[(out_offset + m0) & out_mask] = acc0;
    if (m0 + 1u < out_count) out_data[(out_offset + m0 + 1u) & out_mask] = acc1;
    if (m0 + 2u < out_count) out_data[(out_offset + m0 + 2u) & out_mask] = acc2;
    if (m0 + 3u < out_count) out_data[(out_offset + m0 + 3u) & out_mask] = acc3;
}

__kernel void fir_float_cpu_kernel(
    __global const float* restrict in_data,
    __global const float* restrict taps,
    __global float* restrict out_data,
    uint out_count,
    uint decimation,
    uint taps_len,
    uint in_offset,
    uint in_mask,
    uint out_offset,
    uint out_mask
) {
    uint m0 = get_global_id(0) * 4u;
    if (m0 >= out_count) return;

    uint base0 = (in_offset + m0 * decimation) & in_mask;
    uint base1 = (m0 + 1u < out_count) ? ((in_offset + (m0 + 1u) * decimation) & in_mask) : base0;
    uint base2 = (m0 + 2u < out_count) ? ((in_offset + (m0 + 2u) * decimation) & in_mask) : base0;
    uint base3 = (m0 + 3u < out_count) ? ((in_offset + (m0 + 3u) * decimation) & in_mask) : base0;

    float8 v0 = (float8)(0.0f);
    float8 v1 = (float8)(0.0f);
    float8 v2 = (float8)(0.0f);
    float8 v3 = (float8)(0.0f);

    uint t = 0u;
    for (; t + 8u <= taps_len; t += 8u) {
        float8 h = vload8(0, taps + t);
        v0 = mad(vload8(0, in_data + base0 + t), h, v0);
        v1 = mad(vload8(0, in_data + base1 + t), h, v1);
        v2 = mad(vload8(0, in_data + base2 + t), h, v2);
        v3 = mad(vload8(0, in_data + base3 + t), h, v3);
    }

    float4 s0 = v0.lo + v0.hi; float acc0 = s0.x + s0.y + s0.z + s0.w;
    float4 s1 = v1.lo + v1.hi; float acc1 = s1.x + s1.y + s1.z + s1.w;
    float4 s2 = v2.lo + v2.hi; float acc2 = s2.x + s2.y + s2.z + s2.w;
    float4 s3 = v3.lo + v3.hi; float acc3 = s3.x + s3.y + s3.z + s3.w;

    for (; t < taps_len; ++t) {
        float h = taps[t];
        acc0 = mad(in_data[base0 + t], h, acc0);
        acc1 = mad(in_data[base1 + t], h, acc1);
        acc2 = mad(in_data[base2 + t], h, acc2);
        acc3 = mad(in_data[base3 + t], h, acc3);
    }

    out_data[(out_offset + m0) & out_mask] = acc0;
    if (m0 + 1u < out_count) out_data[(out_offset + m0 + 1u) & out_mask] = acc1;
    if (m0 + 2u < out_count) out_data[(out_offset + m0 + 2u) & out_mask] = acc2;
    if (m0 + 3u < out_count) out_data[(out_offset + m0 + 3u) & out_mask] = acc3;
}
)CLC";

static uint64_t fnv1a64(const void* data, size_t len, uint64_t h = 14695981039346656037ULL) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool shouldSkipGpuProbeForUnreadableRenderNode() {
#ifdef __linux__
    bool anyRenderNodeExists = false;
    for (int i = 128; i < 136; ++i) {
        char path[64];
        std::snprintf(path, sizeof(path), "/dev/dri/renderD%d", i);
        if (::access(path, F_OK) == 0) {
            anyRenderNodeExists = true;
            if (::access(path, R_OK | W_OK) == 0) return false;
        }
    }
    if (::access("/dev/nvidiactl", R_OK | W_OK) == 0) return false;
    if (::access("/dev/kfd", R_OK | W_OK) == 0) return false;
    return anyRenderNodeExists;
#else
    return false;
#endif
}

thread_local bool g_inOclAdvance = false;

struct ScopedOclAdvance {
    ScopedOclAdvance() { g_inOclAdvance = true; }
    ~ScopedOclAdvance() { g_inOclAdvance = false; }
};

enum class MemKind {
    DEVICE_LOCAL,
    HOST_PINNED
};

struct OclBuffer {
    cl_mem buf = nullptr;
    size_t bytes = 0;
    MemKind kind = MemKind::DEVICE_LOCAL;
};

struct PendingUpload {
    cl_mem dstBuf = nullptr;
    size_t dstOffset = 0;
    const void* srcHost = nullptr;
    size_t bytes = 0;
};

enum class JobKind {
    READ_BUF,
    SHIFT,
    FIR,
    CONVERT
};

enum class PipeId {
    SHIFT = 0,
    FIR_REDUCE = 1,
    FIR_MANY = 2,
    FIR_COMPLEX_REDUCE = 3,
    FIR_COMPLEX_MANY = 4,
    FIR_FLOAT = 5,
    CONVERT = 6,
    FIR_POLY = 7
};

struct DispatchJob {
    JobKind kind = JobKind::SHIFT;
    PipeId pipe = PipeId::SHIFT;

    // Direct READ_BUF args (only used when CPU reads back a GPU-written Ringbuffer)
    cl_mem xferBuf = nullptr;
    size_t xferOffset = 0;
    size_t xferBytes = 0;
    void* hostPtr = nullptr;

    // Optional inline host->device upload before this job
    cl_mem preWriteBuf = nullptr;
    size_t preWriteOffset = 0;
    size_t preWriteBytes = 0;
    const void* preWriteHost = nullptr;

    // Batched Output Arena readback (packs all 32+ channel outputs into 1 single DMA transfer!)
    void* arenaHostDst = nullptr;
    size_t arenaCopyBytes = 0;
    size_t arenaElemSize = 8; // 8 for float2, 4 for float/uint
    size_t assignedArenaByteOff = 0;

    // Compute args
    cl_mem buffers[3] = {nullptr, nullptr, nullptr};
    size_t localSize = 256;
    size_t globalSize = 256;

    uint32_t count = 0;
    uint32_t inOffset = 0;
    uint32_t inMask = 0xFFFFFFFFu;
    uint32_t outOffset = 0;
    uint32_t outMask = 0xFFFFFFFFu;
    uint32_t packedOffset = 0;
    uint64_t phase0 = 0;
    uint64_t step = 0;
    uint32_t stepOffset = 1;

    uint32_t decimation = 1;
    uint32_t tapsLen = 0;
    uint32_t mode = 0;

    uint32_t siblingHint = 1;
    std::condition_variable* waitCv = nullptr;
    bool completed = false;
    bool ok = false;
};

struct ClDispatchTable {
    void* libHandle = nullptr;

    cl_int (CL_API_CALL* GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (CL_API_CALL* GetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void*, size_t*) = nullptr;
    cl_int (CL_API_CALL* GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (CL_API_CALL* GetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*) = nullptr;
    cl_context (CL_API_CALL* CreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*, void (CL_CALLBACK*)(const char*, const void*, size_t, void*), void*, cl_int*) = nullptr;
    cl_int (CL_API_CALL* ReleaseContext)(cl_context) = nullptr;
    cl_command_queue (CL_API_CALL* CreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*) = nullptr;
    cl_int (CL_API_CALL* ReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_program (CL_API_CALL* CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_program (CL_API_CALL* CreateProgramWithBinary)(cl_context, cl_uint, const cl_device_id*, const size_t*, const unsigned char**, cl_int*, cl_int*) = nullptr;
    cl_int (CL_API_CALL* BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void (CL_CALLBACK*)(cl_program, void*), void*) = nullptr;
    cl_int (CL_API_CALL* GetProgramInfo)(cl_program, cl_program_info, size_t, void*, size_t*) = nullptr;
    cl_int (CL_API_CALL* GetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*) = nullptr;
    cl_int (CL_API_CALL* ReleaseProgram)(cl_program) = nullptr;
    cl_kernel (CL_API_CALL* CreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (CL_API_CALL* ReleaseKernel)(cl_kernel) = nullptr;
    cl_int (CL_API_CALL* SetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_mem (CL_API_CALL* CreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (CL_API_CALL* ReleaseMemObject)(cl_mem) = nullptr;
    void* (CL_API_CALL* EnqueueMapBuffer)(cl_command_queue, cl_mem, cl_bool, cl_map_flags, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*) = nullptr;
    cl_int (CL_API_CALL* EnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL* EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL* EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL* EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (CL_API_CALL* Flush)(cl_command_queue) = nullptr;
    cl_int (CL_API_CALL* Finish)(cl_command_queue) = nullptr;
    cl_int (CL_API_CALL* GetEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void*, size_t*) = nullptr;
    cl_int (CL_API_CALL* ReleaseEvent)(cl_event) = nullptr;

    bool load(bool debugLog) {
        if (!std::getenv("RUSTICL_ENABLE")) {
            ::setenv("RUSTICL_ENABLE", "radeonsi,iris", 0);
        }
        const char* libName = std::getenv("CSDR_OPENCL_LIB");
        if (!libName) libName = std::getenv("CSDR_OCL_LIB");
        if (!libName || !*libName) {
            libName = "libOpenCL.so.1";
        }
        libHandle = ::dlopen(libName, RTLD_NOW | RTLD_LOCAL);
        if (!libHandle) {
            if (debugLog) {
                std::fprintf(stderr, "[csdr-opencl] dlopen('%s') failed (%s); falling back to CPU.\n",
                             libName, ::dlerror());
            }
            return false;
        }

#define CSDR_LOAD_CL(fn) \
        fn = reinterpret_cast<decltype(fn)>(::dlsym(libHandle, "cl" #fn)); \
        if (!fn) { unload(); return false; }

        CSDR_LOAD_CL(GetPlatformIDs);
        CSDR_LOAD_CL(GetPlatformInfo);
        CSDR_LOAD_CL(GetDeviceIDs);
        CSDR_LOAD_CL(GetDeviceInfo);
        CSDR_LOAD_CL(CreateContext);
        CSDR_LOAD_CL(ReleaseContext);
        CSDR_LOAD_CL(CreateCommandQueue);
        CSDR_LOAD_CL(ReleaseCommandQueue);
        CSDR_LOAD_CL(CreateProgramWithSource);
        CSDR_LOAD_CL(CreateProgramWithBinary);
        CSDR_LOAD_CL(BuildProgram);
        CSDR_LOAD_CL(GetProgramInfo);
        CSDR_LOAD_CL(GetProgramBuildInfo);
        CSDR_LOAD_CL(ReleaseProgram);
        CSDR_LOAD_CL(CreateKernel);
        CSDR_LOAD_CL(ReleaseKernel);
        CSDR_LOAD_CL(SetKernelArg);
        CSDR_LOAD_CL(CreateBuffer);
        CSDR_LOAD_CL(ReleaseMemObject);
        CSDR_LOAD_CL(EnqueueMapBuffer);
        CSDR_LOAD_CL(EnqueueUnmapMemObject);
        CSDR_LOAD_CL(EnqueueReadBuffer);
        CSDR_LOAD_CL(EnqueueWriteBuffer);
        CSDR_LOAD_CL(EnqueueNDRangeKernel);
        CSDR_LOAD_CL(Flush);
        CSDR_LOAD_CL(Finish);
        CSDR_LOAD_CL(GetEventProfilingInfo);
        CSDR_LOAD_CL(ReleaseEvent);
#undef CSDR_LOAD_CL
        return true;
    }

    void unload() {
        if (libHandle) {
            ::dlclose(libHandle);
            libHandle = nullptr;
        }
    }
};

class OclContext {
public:
    bool available = false;
    bool isCpuDevice = false;
    bool debugLog = false;
    ClDispatchTable cl;

    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;

    cl_kernel kernShift = nullptr;
    cl_kernel kernFirMany = nullptr;
    cl_kernel kernFirReduce = nullptr;
    cl_kernel kernFirComplexMany = nullptr;
    cl_kernel kernFirComplexReduce = nullptr;
    cl_kernel kernFirFloat = nullptr;
    cl_kernel kernFirPoly = nullptr;
    cl_kernel kernConvert = nullptr;

    cl_kernel kernShiftCpu = nullptr;
    cl_kernel kernFirDecCpu = nullptr;
    cl_kernel kernFirComplexCpu = nullptr;
    cl_kernel kernFirFloatCpu = nullptr;

    // Shared Batched Output Arena (1 single DMA readback per coalesced batch!)
    cl_mem arenaDevBuf = nullptr;
    cl_mem arenaPinBuf = nullptr;
    void* arenaPinPtr = nullptr;
    size_t arenaCapBytes = 0;

    // Optional GPU profiling (CSDR_OPENCL_PROFILE=1): per-pipe GPU time from CL events, printed every 10 s.
    enum ProfCat { PC_SHIFT = 0, PC_FIR_REDUCE, PC_FIR_MANY, PC_FIRC_REDUCE, PC_FIRC_MANY, PC_FIR_FLOAT, PC_CONVERT,
                   PC_FIR_POLY, PC_UPLOAD, PC_READBACK, PC_READ_BUF, PC_COUNT };
    struct ProfStat { uint64_t jobs = 0, items = 0, gpuNs = 0, taps = 0, bytes = 0; };
    bool profile = false;
    ProfStat prof[PC_COUNT];
    uint64_t profBatches = 0, profBatchJobs = 0, profWallNs = 0;
    uint64_t profPhaseNs[4] = {0, 0, 0, 0};   // enqueue uploads, enqueue kernels, wait for GPU, memcpy out
    std::chrono::steady_clock::time_point profLast = std::chrono::steady_clock::now();

    void profAccount(std::vector<std::pair<int, cl_event>>& evs) {
        for (auto& e : evs) {
            cl_ulong s = 0, t = 0;
            if (e.second && cl.GetEventProfilingInfo(e.second, CL_PROFILING_COMMAND_START, sizeof(s), &s, nullptr) == CL_SUCCESS &&
                cl.GetEventProfilingInfo(e.second, CL_PROFILING_COMMAND_END, sizeof(t), &t, nullptr) == CL_SUCCESS && t > s) {
                prof[e.first].gpuNs += (t - s);
            }
            if (e.second) cl.ReleaseEvent(e.second);
        }
        evs.clear();
    }

    void profReport() {
        auto now = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(now - profLast).count();
        if (secs < 10.0) return;
        static const char* names[PC_COUNT] = {"shift", "fir_reduce", "fir_many", "firc_reduce", "firc_many", "fir_float",
                                              "convert", "fir_poly", "upload", "readback", "read_buf"};
        double gpuTotal = 0;
        for (int i = 0; i < PC_COUNT; i++) gpuTotal += prof[i].gpuNs;
        std::fprintf(stderr, "[csdr-opencl] profile %.1fs: GPU %.1f%% | batches %.0f/s avg %.1f jobs | host wall in batches %.1f%%\n",
                     secs, gpuTotal / 1e9 / secs * 100.0, profBatches / secs,
                     profBatches ? (double)profBatchJobs / profBatches : 0.0, profWallNs / 1e9 / secs * 100.0);
        std::fprintf(stderr, "[csdr-opencl]   phases (%% of wall): enqueue-uploads %.1f  enqueue-kernels %.1f  wait-gpu %.1f  memcpy-out %.1f\n",
                     profPhaseNs[0] / 1e9 / secs * 100.0, profPhaseNs[1] / 1e9 / secs * 100.0,
                     profPhaseNs[2] / 1e9 / secs * 100.0, profPhaseNs[3] / 1e9 / secs * 100.0);
        for (auto& v : profPhaseNs) v = 0;
        for (int i = 0; i < PC_COUNT; i++) {
            const ProfStat& p = prof[i];
            if (!p.jobs) continue;
            std::fprintf(stderr, "[csdr-opencl]   %-11s %7.0f jobs/s  %8.0f items/job  taps %6.0f  %7.1f MB/s  GPU %5.1f%%  (%.1f us/job)\n",
                         names[i], p.jobs / secs, (double)p.items / p.jobs, p.taps ? (double)p.taps / p.jobs : 0.0,
                         p.bytes / secs / 1e6, p.gpuNs / 1e9 / secs * 100.0, p.gpuNs / 1e3 / p.jobs);
        }
        for (auto& p : prof) p = ProfStat();
        profBatches = profBatchJobs = profWallNs = 0;
        profLast = now;
    }

    std::mutex jobMtx;
    std::condition_variable jobCv;
    std::condition_variable doneCv;
    std::vector<PendingUpload> pendingUploads;
    std::vector<DispatchJob*> pendingJobs;
    bool stopWorker = false;
    bool batchInFlight = false;
    std::thread workerThread;

    enum class DevicePref {
        GPU_ONLY,
        CPU_ONLY,
        GPU_THEN_CPU
    };

    OclContext() {
        const char* dbg = std::getenv("CSDR_OPENCL_DEBUG");
        if (!dbg) dbg = std::getenv("CSDR_OCL_DEBUG");
        debugLog = (dbg && std::strcmp(dbg, "1") == 0);
        const char* prf = std::getenv("CSDR_OPENCL_PROFILE");
        profile = (prf && std::strcmp(prf, "1") == 0);

        const char* dis = std::getenv("CSDR_OPENCL_DISABLE");
        if (!dis) dis = std::getenv("CSDR_OCL_DISABLE");
        if (dis && std::strcmp(dis, "1") == 0) {
            if (debugLog) {
                std::fprintf(stderr, "[csdr-opencl] Disabled via env; using CPU.\n");
            }
            return;
        }

        DevicePref pref = DevicePref::GPU_ONLY;
        const char* devPrefEnv = std::getenv("CSDR_OPENCL_DEVICE");
        if (!devPrefEnv) devPrefEnv = std::getenv("CSDR_OCL_DEVICE");
        const char* allowCpuEnv = std::getenv("CSDR_OCL_ALLOW_CPU");
        if (devPrefEnv && std::strcmp(devPrefEnv, "cpu") == 0) {
            pref = DevicePref::CPU_ONLY;
        } else if ((devPrefEnv && (std::strcmp(devPrefEnv, "any") == 0 || std::strcmp(devPrefEnv, "auto") == 0)) ||
                   (allowCpuEnv && std::strcmp(allowCpuEnv, "1") == 0)) {
            pref = DevicePref::GPU_THEN_CPU;
        }

        if (pref == DevicePref::GPU_ONLY && shouldSkipGpuProbeForUnreadableRenderNode()) {
            if (debugLog) {
                std::fprintf(stderr, "[csdr-opencl] Render node exists without read/write permission; falling back to CPU.\n");
            }
            return;
        }

        auto tInit0 = std::chrono::steady_clock::now();
        if (!initOpenCl(pref)) {
            cleanupInitFailure();
            return;
        }
        double initMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tInit0).count();
        if (debugLog) {
            std::fprintf(stderr, "[csdr-opencl] OpenCL ready in %.2f ms\n", initMs);
        }
        available = true;
        workerThread = std::thread([this]() { submitLoop(); });
    }

    bool allocBuffer(size_t bytes, MemKind kind, OclBuffer& out) {
        if (bytes == 0) bytes = 64;
        cl_int err = CL_SUCCESS;
        cl_mem_flags flags = CL_MEM_READ_WRITE;
        if (kind == MemKind::HOST_PINNED || isCpuDevice) {
            flags |= CL_MEM_ALLOC_HOST_PTR;
        }
        out.buf = cl.CreateBuffer(context, flags, bytes, nullptr, &err);
        if (err != CL_SUCCESS || !out.buf) {
            out.buf = nullptr;
            return false;
        }
        out.bytes = bytes;
        out.kind = kind;
        return true;
    }

    bool allocHostWrapped(void* hostPtr, size_t bytes, cl_mem_flags accessFlags, OclBuffer& out) {
        if (bytes == 0 || !hostPtr) return false;
        cl_int err = CL_SUCCESS;
        out.buf = cl.CreateBuffer(context, accessFlags | CL_MEM_USE_HOST_PTR, bytes, hostPtr, &err);
        if (err != CL_SUCCESS || !out.buf) {
            out.buf = nullptr;
            return false;
        }
        out.bytes = bytes;
        out.kind = MemKind::HOST_PINNED;
        return true;
    }

    void freeBuffer(OclBuffer& b) {
        if (!b.buf) return;
        {
            std::unique_lock<std::mutex> lk(jobMtx);
            doneCv.wait(lk, [this]() { return pendingUploads.empty() && pendingJobs.empty() && !batchInFlight; });
        }
        cl.ReleaseMemObject(b.buf);
        b.buf = nullptr;
        b.bytes = 0;
    }

    void enqueueAsyncUpload(cl_mem dstBuf, size_t dstOffset, const void* srcHost, size_t bytes) {
        if (bytes == 0) return;
        std::lock_guard<std::mutex> lk(jobMtx);
        PendingUpload u;
        u.dstBuf = dstBuf;
        u.dstOffset = dstOffset;
        u.srcHost = srcHost;
        u.bytes = bytes;
        pendingUploads.push_back(u);
    }

    bool submitAndWait(DispatchJob& job) {
        thread_local std::condition_variable tlDoneCv;
        job.waitCv = &tlDoneCv;
        std::unique_lock<std::mutex> lk(jobMtx);
        pendingJobs.push_back(&job);
        jobCv.notify_one();
        tlDoneCv.wait(lk, [&job]() { return job.completed; });
        return job.ok;
    }

    bool readBufferSync(cl_mem buf, size_t offset, void* hostPtr, size_t bytes) {
        DispatchJob job{};
        job.kind = JobKind::READ_BUF;
        job.xferBuf = buf;
        job.xferOffset = offset;
        job.xferBytes = bytes;
        job.hostPtr = hostPtr;
        return submitAndWait(job);
    }

private:
    bool ensureArenaCapacity(size_t neededBytes) {
        if (arenaCapBytes >= neededBytes && arenaDevBuf && arenaPinPtr) return true;
        if (arenaPinBuf && arenaPinPtr) {
            cl.EnqueueUnmapMemObject(queue, arenaPinBuf, arenaPinPtr, 0, nullptr, nullptr);
            cl.Finish(queue);
            arenaPinPtr = nullptr;
        }
        if (arenaPinBuf) { cl.ReleaseMemObject(arenaPinBuf); arenaPinBuf = nullptr; }
        if (arenaDevBuf) { cl.ReleaseMemObject(arenaDevBuf); arenaDevBuf = nullptr; }

        size_t allocSz = std::max<size_t>(neededBytes, 8ULL * 1024 * 1024);
        cl_int err = CL_SUCCESS;
        arenaDevBuf = cl.CreateBuffer(context, CL_MEM_READ_WRITE, allocSz, nullptr, &err);
        if (err != CL_SUCCESS || !arenaDevBuf) return false;

        arenaPinBuf = cl.CreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, allocSz, nullptr, &err);
        if (err != CL_SUCCESS || !arenaPinBuf) return false;

        arenaPinPtr = cl.EnqueueMapBuffer(queue, arenaPinBuf, CL_TRUE, CL_MAP_READ, 0, allocSz, 0, nullptr, nullptr, &err);
        if (err != CL_SUCCESS || !arenaPinPtr) return false;

        arenaCapBytes = allocSz;
        return true;
    }

    bool loadOrBuildProgram(const std::string& platName, const std::string& devName) {
        // CSDR_OPENCL_PRECISE_SHIFT=1 restores the full-precision sincos() in shift_kernel (default: native_sin/cos)
        const char* preciseEnv = std::getenv("CSDR_OPENCL_PRECISE_SHIFT");
        const bool preciseShift = preciseEnv && std::strcmp(preciseEnv, "1") == 0;
        const char* buildOpts = preciseShift ? "-cl-mad-enable -cl-no-signed-zeros -DCSDR_PRECISE_SHIFT"
                                             : "-cl-mad-enable -cl-no-signed-zeros";
        uint64_t h = fnv1a64(platName.data(), platName.size());
        h = fnv1a64(devName.data(), devName.size(), h);
        h = fnv1a64(buildOpts, std::strlen(buildOpts), h);
        h = fnv1a64(kOpenClKernelSource, std::strlen(kOpenClKernelSource), h);

        char cachePath[256];
        std::snprintf(cachePath, sizeof(cachePath), "/tmp/csdr_ocl_bin_%u_%016llx.bin",
                      (unsigned)::getuid(), (unsigned long long)h);

        // 1. Try loading precompiled GPU binary from cache
        if (FILE* f = std::fopen(cachePath, "rb")) {
            std::fseek(f, 0, SEEK_END);
            long fsz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (fsz > 0 && fsz < 64 * 1024 * 1024) {
                std::vector<unsigned char> bin((size_t)fsz);
                if (std::fread(bin.data(), 1, (size_t)fsz, f) == (size_t)fsz) {
                    std::fclose(f);
                    size_t binSz = bin.size();
                    const unsigned char* binPtr = bin.data();
                    cl_int binSt = CL_SUCCESS, err = CL_SUCCESS;
                    cl_program p = cl.CreateProgramWithBinary(context, 1, &device, &binSz, &binPtr, &binSt, &err);
                    if (err == CL_SUCCESS && binSt == CL_SUCCESS && p) {
                        if (cl.BuildProgram(p, 1, &device, nullptr, nullptr, nullptr) == CL_SUCCESS) {
                            program = p;
                            if (debugLog) {
                                std::fprintf(stderr, "[csdr-opencl] Loaded cached binary (%zu bytes) from %s\n", binSz, cachePath);
                            }
                            return true;
                        }
                        cl.ReleaseProgram(p);
                    }
                } else {
                    std::fclose(f);
                }
            } else {
                std::fclose(f);
            }
        }

        // 2. Compile from OpenCL C source and atomically cache binary
        cl_int err = CL_SUCCESS;
        const char* src = kOpenClKernelSource;
        size_t srcLen = std::strlen(src);
        program = cl.CreateProgramWithSource(context, 1, &src, &srcLen, &err);
        if (err != CL_SUCCESS || !program) return false;

        err = cl.BuildProgram(program, 1, &device, buildOpts, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            if (debugLog) {
                size_t logSz = 0;
                cl.GetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSz);
                std::string log(logSz + 1, '\0');
                cl.GetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSz, &log[0], nullptr);
                std::fprintf(stderr, "[csdr-opencl] Kernel build failed:\n%s\n", log.c_str());
            }
            return false;
        }

        size_t binSz = 0;
        if (cl.GetProgramInfo(program, CL_PROGRAM_BINARY_SIZES, sizeof(size_t), &binSz, nullptr) == CL_SUCCESS && binSz > 0) {
            std::vector<unsigned char> bin(binSz);
            unsigned char* binPtr = bin.data();
            if (cl.GetProgramInfo(program, CL_PROGRAM_BINARIES, sizeof(unsigned char*), &binPtr, nullptr) == CL_SUCCESS) {
                char tmpPath[300];
                std::snprintf(tmpPath, sizeof(tmpPath), "%s.%d.tmp", cachePath, (int)::getpid());
                if (FILE* wf = std::fopen(tmpPath, "wb")) {
                    if (std::fwrite(bin.data(), 1, binSz, wf) == binSz) {
                        std::fclose(wf);
                        ::rename(tmpPath, cachePath);
                    } else {
                        std::fclose(wf);
                        ::unlink(tmpPath);
                    }
                }
            }
        }
        return true;
    }

    bool initOpenCl(DevicePref pref) {
        if (!cl.load(debugLog)) return false;

        cl_uint numPlats = 0;
        if (cl.GetPlatformIDs(0, nullptr, &numPlats) != CL_SUCCESS || numPlats == 0) {
            if (debugLog) std::fprintf(stderr, "[csdr-opencl] No OpenCL platforms found; falling back to CPU.\n");
            return false;
        }
        std::vector<cl_platform_id> plats(numPlats);
        cl.GetPlatformIDs(numPlats, plats.data(), nullptr);

        const char* wantPlat = std::getenv("CSDR_OPENCL_PLATFORM");
        if (!wantPlat) wantPlat = std::getenv("CSDR_OCL_PLATFORM");
        int bestScore = -1;
        cl_device_type chosenDevType = 0;
        std::string chosenPlatName, chosenDevName;

        for (cl_platform_id pid : plats) {
            char pname[256] = {};
            cl.GetPlatformInfo(pid, CL_PLATFORM_NAME, sizeof(pname) - 1, pname, nullptr);
            if (wantPlat && *wantPlat && std::strstr(pname, wantPlat) == nullptr) {
                continue;
            }

            cl_device_type dtype = CL_DEVICE_TYPE_GPU;
            if (pref == DevicePref::CPU_ONLY) dtype = CL_DEVICE_TYPE_CPU;
            else if (pref == DevicePref::GPU_THEN_CPU) dtype = (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_CPU);

            cl_uint numDevs = 0;
            if (cl.GetDeviceIDs(pid, dtype, 0, nullptr, &numDevs) != CL_SUCCESS || numDevs == 0) {
                continue;
            }
            std::vector<cl_device_id> devs(numDevs);
            cl.GetDeviceIDs(pid, dtype, numDevs, devs.data(), nullptr);

            for (cl_device_id did : devs) {
                cl_ulong localMem = 0;
                cl.GetDeviceInfo(did, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(localMem), &localMem, nullptr);
                if (localMem < 16384) continue;

                cl_device_type devType = 0;
                cl.GetDeviceInfo(did, CL_DEVICE_TYPE, sizeof(devType), &devType, nullptr);

                char dname[256] = {};
                cl.GetDeviceInfo(did, CL_DEVICE_NAME, sizeof(dname) - 1, dname, nullptr);
                if (pref == DevicePref::GPU_ONLY && std::strstr(dname, "llvmpipe") != nullptr) {
                    continue;
                }

                int score = (devType & CL_DEVICE_TYPE_GPU) ? 500 : 10;
                // Prefer vendor ICDs (ROCm / Intel NEO / NVIDIA) > Clover (2.3x faster DMA on RadeonSI) > Rusticl
                if (std::strstr(pname, "Clover") != nullptr) score += 200;
                else if (std::strstr(pname, "rusticl") != nullptr) score += 100;
                else score += 300;

                if (score > bestScore) {
                    bestScore = score;
                    platform = pid;
                    device = did;
                    chosenDevType = devType;
                    chosenPlatName = pname;
                    chosenDevName = dname;
                }
            }
        }

        if (!device) {
            if (debugLog) {
                std::fprintf(stderr, "[csdr-opencl] No hardware OpenCL GPU found; falling back to CPU.\n");
            }
            return false;
        }

        isCpuDevice = (chosenDevType & CL_DEVICE_TYPE_CPU) != 0;

        cl_int err = CL_SUCCESS;
        context = cl.CreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        if (err != CL_SUCCESS || !context) return false;

        queue = cl.CreateCommandQueue(context, device, profile ? CL_QUEUE_PROFILING_ENABLE : 0, &err);
        if (err != CL_SUCCESS || !queue) return false;

        if (!loadOrBuildProgram(chosenPlatName, chosenDevName)) return false;

        auto mkKern = [&](const char* name, cl_kernel& outK) -> bool {
            cl_int kerr = CL_SUCCESS;
            outK = cl.CreateKernel(program, name, &kerr);
            return (kerr == CL_SUCCESS && outK != nullptr);
        };

        if (!mkKern("shift_kernel", kernShift)) return false;
        if (!mkKern("fir_decimate_many_kernel", kernFirMany)) return false;
        if (!mkKern("fir_decimate_reduce_kernel", kernFirReduce)) return false;
        if (!mkKern("fir_complex_many_kernel", kernFirComplexMany)) return false;
        if (!mkKern("fir_complex_reduce_kernel", kernFirComplexReduce)) return false;
        if (!mkKern("fir_float_kernel", kernFirFloat)) return false;
        if (!mkKern("fir_decimate_poly_kernel", kernFirPoly)) return false;
        if (!mkKern("convert_kernel", kernConvert)) return false;
        if (!mkKern("shift_cpu_kernel", kernShiftCpu)) return false;
        if (!mkKern("fir_decimate_cpu_kernel", kernFirDecCpu)) return false;
        if (!mkKern("fir_complex_cpu_kernel", kernFirComplexCpu)) return false;
        if (!mkKern("fir_float_cpu_kernel", kernFirFloatCpu)) return false;

        if (!isCpuDevice && !ensureArenaCapacity(8ULL * 1024 * 1024)) return false;

        if (debugLog) {
            std::fprintf(stderr, "[csdr-opencl] Enabled OpenCL compute on [%s] '%s'\n",
                         chosenPlatName.c_str(), chosenDevName.c_str());
        }
        return true;
    }

    void cleanupInitFailure() {
        if (arenaPinBuf && arenaPinPtr && cl.EnqueueUnmapMemObject && queue) {
            cl.EnqueueUnmapMemObject(queue, arenaPinBuf, arenaPinPtr, 0, nullptr, nullptr);
            arenaPinPtr = nullptr;
        }
        if (arenaPinBuf && cl.ReleaseMemObject) cl.ReleaseMemObject(arenaPinBuf);
        if (arenaDevBuf && cl.ReleaseMemObject) cl.ReleaseMemObject(arenaDevBuf);
        if (kernFirFloatCpu && cl.ReleaseKernel) cl.ReleaseKernel(kernFirFloatCpu);
        if (kernFirComplexCpu && cl.ReleaseKernel) cl.ReleaseKernel(kernFirComplexCpu);
        if (kernFirDecCpu && cl.ReleaseKernel) cl.ReleaseKernel(kernFirDecCpu);
        if (kernShiftCpu && cl.ReleaseKernel) cl.ReleaseKernel(kernShiftCpu);
        if (kernConvert && cl.ReleaseKernel) cl.ReleaseKernel(kernConvert);
        if (kernFirFloat && cl.ReleaseKernel) cl.ReleaseKernel(kernFirFloat);
        if (kernFirPoly && cl.ReleaseKernel) cl.ReleaseKernel(kernFirPoly);
        if (kernFirComplexReduce && cl.ReleaseKernel) cl.ReleaseKernel(kernFirComplexReduce);
        if (kernFirComplexMany && cl.ReleaseKernel) cl.ReleaseKernel(kernFirComplexMany);
        if (kernFirReduce && cl.ReleaseKernel) cl.ReleaseKernel(kernFirReduce);
        if (kernFirMany && cl.ReleaseKernel) cl.ReleaseKernel(kernFirMany);
        if (kernShift && cl.ReleaseKernel) cl.ReleaseKernel(kernShift);
        if (program && cl.ReleaseProgram) cl.ReleaseProgram(program);
        if (queue && cl.ReleaseCommandQueue) cl.ReleaseCommandQueue(queue);
        if (context && cl.ReleaseContext) cl.ReleaseContext(context);
        context = nullptr;
        cl.unload();
    }

    void submitLoop() {
        std::vector<PendingUpload> uploads;
        uploads.reserve(16);
        std::vector<DispatchJob*> batch;
        batch.reserve(64);
        std::vector<std::pair<int, cl_event>> profEvents;
        profEvents.reserve(512);
        // returns an event slot for an enqueue when profiling, else nullptr
        auto pev = [&](int cat) -> cl_event* {
            if (!profile) return nullptr;
            profEvents.emplace_back(cat, nullptr);
            return &profEvents.back().second;
        };

        while (true) {
            uploads.clear();
            batch.clear();
            {
                std::unique_lock<std::mutex> lk(jobMtx);
                jobCv.wait(lk, [this]() { return stopWorker || !pendingJobs.empty(); });
                if (stopWorker && pendingJobs.empty()) return;

                uint32_t maxSiblings = 1;
                for (DispatchJob* j : pendingJobs) {
                    maxSiblings = std::max(maxSiblings, j->siblingHint);
                }
                if (maxSiblings > 1 && pendingJobs.size() < maxSiblings) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(120);
                    jobCv.wait_until(lk, deadline, [this, maxSiblings]() {
                        return stopWorker || pendingJobs.size() >= maxSiblings || pendingJobs.size() >= 256;
                    });
                }

                uploads.swap(pendingUploads);
                size_t take = std::min(pendingJobs.size(), (size_t)256);
                batch.assign(pendingJobs.begin(), pendingJobs.begin() + take);
                pendingJobs.erase(pendingJobs.begin(), pendingJobs.begin() + take);
                batchInFlight = true;
            }
            auto profBatchStart = std::chrono::steady_clock::now();
            if (profile) {
                profBatches++;
                profBatchJobs += batch.size();
                for (DispatchJob* j : batch) {
                    int cat = (j->kind == JobKind::READ_BUF) ? PC_READ_BUF : (int)j->pipe;
                    prof[cat].jobs++;
                    prof[cat].items += (j->kind == JobKind::READ_BUF) ? j->xferBytes / 8 : j->count;
                    prof[cat].taps += j->tapsLen;
                    if (j->preWriteBytes) { prof[PC_UPLOAD].jobs++; prof[PC_UPLOAD].bytes += j->preWriteBytes; }
                    if (j->arenaCopyBytes) prof[PC_READBACK].bytes += j->arenaCopyBytes;
                    if (j->kind == JobKind::READ_BUF) prof[PC_READ_BUF].bytes += j->xferBytes;
                }
                for (const PendingUpload& u : uploads) { prof[PC_UPLOAD].jobs++; prof[PC_UPLOAD].bytes += u.bytes; }
            }

            // Calculate total Batched Output Arena space needed for all host-readback jobs in this batch
            size_t totalArenaBytes = 0;
            if (!isCpuDevice) {
                for (DispatchJob* j : batch) {
                    if (j->arenaHostDst && j->arenaCopyBytes > 0) {
                        totalArenaBytes = (totalArenaBytes + 7ULL) & ~7ULL;
                        j->assignedArenaByteOff = totalArenaBytes;
                        totalArenaBytes += j->arenaCopyBytes;
                    }
                }
            }

            bool allOk = true;
            if (!isCpuDevice && totalArenaBytes > 0 && !ensureArenaCapacity(totalArenaBytes)) {
                allOk = false;
            }

            std::vector<cl_mem> tempHostBufs;

            // 1. Enqueue all ringbuffer & tap uploads back-to-back at the head of the batch
            if (allOk && !isCpuDevice) {
                for (const PendingUpload& u : uploads) {
                    if (cl.EnqueueWriteBuffer(queue, u.dstBuf, CL_FALSE, u.dstOffset, u.bytes, u.srcHost, 0, nullptr, pev(PC_UPLOAD)) != CL_SUCCESS) {
                        allOk = false;
                    }
                }
                for (DispatchJob* j : batch) {
                    if (j->preWriteBuf && j->preWriteBytes > 0) {
                        if (cl.EnqueueWriteBuffer(queue, j->preWriteBuf, CL_FALSE, j->preWriteOffset, j->preWriteBytes, j->preWriteHost, 0, nullptr, pev(PC_UPLOAD)) != CL_SUCCESS) {
                            allOk = false;
                        }
                    }
                }
            }
            auto profT1 = std::chrono::steady_clock::now();

            auto wrapHostZeroCopy = [&](void* ptr, size_t sz, cl_mem_flags flags) -> cl_mem {
                cl_int herr = CL_SUCCESS;
                cl_mem m = cl.CreateBuffer(context, flags | CL_MEM_USE_HOST_PTR, sz, ptr, &herr);
                if (herr != CL_SUCCESS || !m) return nullptr;
                tempHostBufs.push_back(m);
                return m;
            };

            // 2. Enqueue all compute kernels back-to-back with ZERO intervening ReadBuffer stalls!
            if (allOk) {
                for (DispatchJob* j : batch) {
                    cl_int err = CL_SUCCESS;
                    if (isCpuDevice && j->preWriteHost && j->preWriteBytes > 0) {
                        cl_mem zIn = wrapHostZeroCopy(const_cast<void*>(j->preWriteHost), j->preWriteBytes, CL_MEM_READ_ONLY);
                        if (!zIn) { allOk = false; break; }
                        j->buffers[0] = zIn;
                    }

                    if (j->kind == JobKind::READ_BUF) {
                        if (!isCpuDevice) {
                            err = cl.EnqueueReadBuffer(queue, j->xferBuf, CL_FALSE, j->xferOffset, j->xferBytes, j->hostPtr, 0, nullptr, pev(PC_READ_BUF));
                        }
                    } else if (j->kind == JobKind::SHIFT) {
                        if (j->arenaHostDst && j->arenaCopyBytes > 0) {
                            if (isCpuDevice) {
                                cl_mem zOut = wrapHostZeroCopy(j->arenaHostDst, j->arenaCopyBytes, CL_MEM_WRITE_ONLY);
                                if (!zOut) { allOk = false; break; }
                                j->buffers[1] = zOut;
                                j->outOffset = 0;
                                j->outMask = 0xFFFFFFFFu;
                            } else {
                                j->buffers[1] = arenaDevBuf;
                                j->outOffset = (uint32_t)(j->assignedArenaByteOff / 8);
                                j->outMask = 0xFFFFFFFFu;
                            }
                        }
                        cl_kernel ks = isCpuDevice ? kernShiftCpu : kernShift;
                        cl.SetKernelArg(ks, 0, sizeof(cl_mem), &j->buffers[0]);
                        cl.SetKernelArg(ks, 1, sizeof(cl_mem), &j->buffers[1]);
                        cl.SetKernelArg(ks, 2, sizeof(uint32_t), &j->count);
                        cl.SetKernelArg(ks, 3, sizeof(uint32_t), &j->inOffset);
                        cl.SetKernelArg(ks, 4, sizeof(uint32_t), &j->inMask);
                        cl.SetKernelArg(ks, 5, sizeof(uint32_t), &j->outOffset);
                        cl.SetKernelArg(ks, 6, sizeof(uint32_t), &j->outMask);
                        cl.SetKernelArg(ks, 7, sizeof(uint64_t), &j->phase0);
                        cl.SetKernelArg(ks, 8, sizeof(uint64_t), &j->step);
                        cl.SetKernelArg(ks, 9, sizeof(uint32_t), &j->stepOffset);
                        size_t cpuShiftLocal = 256;
                        const size_t* lsz = isCpuDevice ? &cpuShiftLocal : &j->localSize;
                        err = cl.EnqueueNDRangeKernel(queue, ks, 1, nullptr, &j->globalSize, lsz, 0, nullptr, pev(PC_SHIFT));
                    } else if (j->kind == JobKind::FIR) {
                        if (j->arenaHostDst && j->arenaCopyBytes > 0) {
                            if (isCpuDevice) {
                                cl_mem zOut = wrapHostZeroCopy(j->arenaHostDst, j->arenaCopyBytes, CL_MEM_WRITE_ONLY);
                                if (!zOut) { allOk = false; break; }
                                j->buffers[2] = zOut;
                                j->outOffset = 0;
                                j->outMask = 0xFFFFFFFFu;
                            } else {
                                j->buffers[2] = arenaDevBuf;
                                j->outOffset = (uint32_t)(j->assignedArenaByteOff / j->arenaElemSize);
                                j->outMask = 0xFFFFFFFFu;
                            }
                        }
                        cl_kernel k = kernFirReduce;
                        size_t gsz = j->globalSize;
                        size_t cpuFirLocal = 4;
                        const size_t* lsz = &j->localSize;
                        if (isCpuDevice) {
                            if (j->pipe == PipeId::FIR_FLOAT) k = kernFirFloatCpu;
                            else if (j->pipe == PipeId::FIR_COMPLEX_REDUCE || j->pipe == PipeId::FIR_COMPLEX_MANY) k = kernFirComplexCpu;
                            else k = kernFirDecCpu;
                            size_t items = (j->count + 3) / 4;
                            gsz = ((items + 3) / 4) * 4;
                            if (gsz == 0) gsz = 4;
                            lsz = &cpuFirLocal;
                        } else {
                            if (j->pipe == PipeId::FIR_MANY) k = kernFirMany;
                            else if (j->pipe == PipeId::FIR_COMPLEX_REDUCE) k = kernFirComplexReduce;
                            else if (j->pipe == PipeId::FIR_COMPLEX_MANY) k = kernFirComplexMany;
                            else if (j->pipe == PipeId::FIR_FLOAT) k = kernFirFloat;
                            else if (j->pipe == PipeId::FIR_POLY) k = kernFirPoly;
                        }

                        cl.SetKernelArg(k, 0, sizeof(cl_mem), &j->buffers[0]);
                        cl.SetKernelArg(k, 1, sizeof(cl_mem), &j->buffers[1]);
                        cl.SetKernelArg(k, 2, sizeof(cl_mem), &j->buffers[2]);
                        cl.SetKernelArg(k, 3, sizeof(uint32_t), &j->count);
                        cl.SetKernelArg(k, 4, sizeof(uint32_t), &j->decimation);
                        cl.SetKernelArg(k, 5, sizeof(uint32_t), &j->tapsLen);
                        cl.SetKernelArg(k, 6, sizeof(uint32_t), &j->inOffset);
                        cl.SetKernelArg(k, 7, sizeof(uint32_t), &j->inMask);
                        cl.SetKernelArg(k, 8, sizeof(uint32_t), &j->outOffset);
                        cl.SetKernelArg(k, 9, sizeof(uint32_t), &j->outMask);
                        err = cl.EnqueueNDRangeKernel(queue, k, 1, nullptr, &gsz, lsz, 0, nullptr, pev((int)j->pipe));
                    } else if (j->kind == JobKind::CONVERT) {
                        if (j->arenaHostDst && j->arenaCopyBytes > 0) {
                            if (isCpuDevice) {
                                cl_mem zOut = wrapHostZeroCopy(j->arenaHostDst, j->arenaCopyBytes, CL_MEM_WRITE_ONLY);
                                if (!zOut) { allOk = false; break; }
                                j->buffers[0] = zOut;
                                j->packedOffset = 0;
                            } else {
                                j->buffers[0] = arenaDevBuf;
                                j->packedOffset = (uint32_t)(j->assignedArenaByteOff / 4);
                            }
                        }
                        cl.SetKernelArg(kernConvert, 0, sizeof(cl_mem), &j->buffers[0]);
                        cl.SetKernelArg(kernConvert, 1, sizeof(cl_mem), &j->buffers[1]);
                        cl.SetKernelArg(kernConvert, 2, sizeof(uint32_t), &j->count);
                        cl.SetKernelArg(kernConvert, 3, sizeof(uint32_t), &j->inOffset);
                        cl.SetKernelArg(kernConvert, 4, sizeof(uint32_t), &j->inMask);
                        cl.SetKernelArg(kernConvert, 5, sizeof(uint32_t), &j->packedOffset);
                        cl.SetKernelArg(kernConvert, 6, sizeof(uint32_t), &j->mode);
                        const size_t* lsz = isCpuDevice ? nullptr : &j->localSize;
                        err = cl.EnqueueNDRangeKernel(queue, kernConvert, 1, nullptr, &j->globalSize, lsz, 0, nullptr, pev(PC_CONVERT));
                    }
                    if (err != CL_SUCCESS) allOk = false;
                }
            }

            // 3. Single combined DMA readback into pinned host memory (or single clFinish for VRAM-only / CPU zero-copy batch)
            auto profT2 = std::chrono::steady_clock::now();
            auto profT3 = profT2;
            if (allOk) {
                if (!isCpuDevice && totalArenaBytes > 0) {
                    if (cl.EnqueueReadBuffer(queue, arenaDevBuf, CL_TRUE, 0, totalArenaBytes, arenaPinPtr, 0, nullptr, pev(PC_READBACK)) != CL_SUCCESS) {
                        allOk = false;
                    } else {
                        profT3 = std::chrono::steady_clock::now();
                        const auto* srcBase = static_cast<const uint8_t*>(arenaPinPtr);
                        for (DispatchJob* j : batch) {
                            if (j->arenaHostDst && j->arenaCopyBytes > 0) {
                                std::memcpy(j->arenaHostDst, srcBase + j->assignedArenaByteOff, j->arenaCopyBytes);
                            }
                        }
                    }
                } else {
                    if (cl.Finish(queue) != CL_SUCCESS) {
                        allOk = false;
                    }
                    profT3 = std::chrono::steady_clock::now();
                }
            }

            if (profile) {
                if (!allOk) cl.Finish(queue);
                auto profT4 = std::chrono::steady_clock::now();
                auto ns = [](std::chrono::steady_clock::duration d) {
                    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
                };
                profPhaseNs[0] += ns(profT1 - profBatchStart);
                profPhaseNs[1] += ns(profT2 - profT1);
                profPhaseNs[2] += ns(profT3 - profT2);
                profPhaseNs[3] += ns(profT4 - profT3);
                profAccount(profEvents);
                profWallNs += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - profBatchStart).count();
                profReport();
            }

            for (cl_mem m : tempHostBufs) {
                cl.ReleaseMemObject(m);
            }

            {
                std::lock_guard<std::mutex> lk(jobMtx);
                for (DispatchJob* j : batch) {
                    j->ok = allOk;
                    j->completed = true;
                    if (j->waitCv) j->waitCv->notify_one();
                }
                batchInFlight = false;
                doneCv.notify_all();
            }
        }
    }
};

OclContext& ctx() {
    static OclContext* instance = new OclContext();
    return *instance;
}

// ============================================================================
// Object State Registries
// ============================================================================

struct RingState {
    Ringbuffer<complex<float>>* rb = nullptr;
    complex<float>* cpuData = nullptr;
    size_t size = 0;
    size_t mask = 0;
    size_t* writePosPtr = nullptr;

    std::mutex mtx;
    std::atomic<uint64_t> writeSeq{0};
    std::atomic<uint64_t> cpuSyncedSeq{0};
    std::atomic<uint64_t> oclSyncedSeq{0};
    std::atomic<bool> cpuReaderSeen{false};
    std::atomic<bool> oclReaderSeen{false};
    std::atomic<uint32_t> readerCount{0};

    OclBuffer devBuf;
};

struct ReaderState {
    RingbufferReader<complex<float>>* reader = nullptr;
    Ringbuffer<complex<float>>* rb = nullptr;
    size_t* readPosPtr = nullptr;
};

struct ShiftState {
    UntypedModule* mod = nullptr;
    float* phasePtr = nullptr;
    bool isMath = false;
    std::atomic<uint64_t> stepU64{0};
    uint64_t phaseU64 = 0;
    bool phaseInitialized = false;

    std::mutex coalesceMtx;
    std::condition_variable coalesceCv;
    std::chrono::steady_clock::time_point nextBatchDeadline = std::chrono::steady_clock::time_point::min();
    bool coalesceWaiting = false;
    bool unblocked = false;

    OclBuffer fallbackInBuf;
};

struct FirTapsState {
    OclTapKind kind = OclTapKind::REAL_COMPLEX;
    size_t tapsLen = 0;
    std::vector<uint8_t> hostBytes;
    OclBuffer devTaps;
    std::mutex initMtx;
};

struct FirExecState {
    std::mutex mtx;
    OclBuffer fallbackInBuf;
};

struct ConvertExecState {
    std::mutex mtx;
    OclBuffer packedBuf;
};

struct Registry {
    std::mutex ringMtx;
    std::unordered_map<const void*, std::shared_ptr<RingState>> rings;
    std::unordered_map<const void*, ReaderState> readers;

    std::mutex modMtx;
    std::unordered_map<const void*, std::shared_ptr<ShiftState>> shifts;
    std::unordered_map<const void*, std::shared_ptr<ConvertExecState>> converters;

    std::mutex firMtx;
    std::unordered_map<const void*, std::shared_ptr<FirTapsState>> firTaps;
    std::unordered_map<const void*, std::shared_ptr<FirExecState>> firExecs;
};

Registry& reg() {
    static Registry* r = new Registry();
    return *r;
}

std::shared_ptr<RingState> findRing(const void* ptr) {
    std::lock_guard<std::mutex> lk(reg().ringMtx);
    auto it = reg().rings.find(ptr);
    return (it != reg().rings.end()) ? it->second : nullptr;
}

bool findReader(const void* ptr, ReaderState& out) {
    std::lock_guard<std::mutex> lk(reg().ringMtx);
    auto it = reg().readers.find(ptr);
    if (it == reg().readers.end()) return false;
    out = it->second;
    return true;
}

std::shared_ptr<ShiftState> findShift(const void* ptr) {
    std::lock_guard<std::mutex> lk(reg().modMtx);
    auto it = reg().shifts.find(ptr);
    return (it != reg().shifts.end()) ? it->second : nullptr;
}

std::shared_ptr<ConvertExecState> getOrCreateConvertExec(const void* ptr) {
    std::lock_guard<std::mutex> lk(reg().modMtx);
    auto& slot = reg().converters[ptr];
    if (!slot) slot = std::make_shared<ConvertExecState>();
    return slot;
}

uint64_t rateToStepU64(float rate) {
    double r = (double)rate - std::floor((double)rate);
    if (r <= 0.0 || r >= 1.0) return 0ULL;
    return (uint64_t)(r * 18446744073709551616.0);
}

uint64_t radiansToPhaseU64(float rad) {
    double turns = (double)rad / (2.0 * M_PI);
    turns -= std::floor(turns);
    if (turns <= 0.0 || turns >= 1.0) return 0ULL;
    return (uint64_t)(turns * 18446744073709551616.0);
}

float phaseU64ToRadiansSigned(uint64_t phaseU64) {
    int32_t hi = (int32_t)(phaseU64 >> 32);
    return (float)hi * 1.46291807926715968105e-9f;
}

float phaseU64ToRadiansPositive(uint64_t phaseU64) {
    uint32_t hi = (uint32_t)(phaseU64 >> 32);
    return (float)((double)hi * 1.46291807926715968105e-9);
}

bool ensureRingGpuSynced(RingState& rs) {
    rs.oclReaderSeen.store(true, std::memory_order_relaxed);
    uint64_t ws = rs.writeSeq.load(std::memory_order_acquire);
    if (rs.oclSyncedSeq.load(std::memory_order_acquire) >= ws && rs.devBuf.buf != nullptr) {
        return true;
    }

    std::lock_guard<std::mutex> lk(rs.mtx);
    ws = rs.writeSeq.load(std::memory_order_acquire);
    uint64_t gs = rs.oclSyncedSeq.load(std::memory_order_relaxed);

    if (rs.devBuf.buf == nullptr) {
        if (ctx().isCpuDevice) {
            if (!ctx().allocHostWrapped(rs.cpuData, 2 * rs.size * sizeof(complex<float>), CL_MEM_READ_WRITE, rs.devBuf)) {
                return false;
            }
        } else if (!ctx().allocBuffer(rs.size * sizeof(complex<float>), MemKind::DEVICE_LOCAL, rs.devBuf)) {
            return false;
        }
    }

    if (ctx().isCpuDevice || gs >= ws) {
        rs.oclSyncedSeq.store(ws, std::memory_order_release);
        return true;
    }

    uint64_t diff = ws - gs;
    if (diff > rs.size) {
        gs = ws - rs.size;
        diff = rs.size;
    }

    size_t start = (size_t)(gs & rs.mask);
    size_t first = std::min((size_t)diff, rs.size - start);

    // Queue non-blocking uploads to execute right at the head of the coalesced kernel batch!
    ctx().enqueueAsyncUpload(rs.devBuf.buf, start * sizeof(complex<float>), rs.cpuData + start, first * sizeof(complex<float>));
    if (diff > first) {
        ctx().enqueueAsyncUpload(rs.devBuf.buf, 0, rs.cpuData, (size_t)(diff - first) * sizeof(complex<float>));
    }

    rs.oclSyncedSeq.store(ws, std::memory_order_release);
    return true;
}

void ensureRingCpuSyncedImpl(RingState& rs, bool markCpuReader) {
    if (markCpuReader) {
        rs.cpuReaderSeen.store(true, std::memory_order_relaxed);
    }
    uint64_t ws = rs.writeSeq.load(std::memory_order_acquire);
    if (rs.cpuSyncedSeq.load(std::memory_order_acquire) >= ws) {
        return;
    }

    std::lock_guard<std::mutex> lk(rs.mtx);
    ws = rs.writeSeq.load(std::memory_order_acquire);
    uint64_t cs = rs.cpuSyncedSeq.load(std::memory_order_relaxed);
    if (ctx().isCpuDevice || cs >= ws || rs.devBuf.buf == nullptr) {
        rs.cpuSyncedSeq.store(ws, std::memory_order_release);
        return;
    }

    uint64_t diff = ws - cs;
    if (diff > rs.size) {
        cs = ws - rs.size;
        diff = rs.size;
    }

    size_t start = (size_t)(cs & rs.mask);
    size_t first = std::min((size_t)diff, rs.size - start);

    ctx().readBufferSync(rs.devBuf.buf, start * sizeof(complex<float>), rs.cpuData + start, first * sizeof(complex<float>));
    if (diff > first) {
        ctx().readBufferSync(rs.devBuf.buf, 0, rs.cpuData, (size_t)(diff - first) * sizeof(complex<float>));
    }

    rs.cpuSyncedSeq.store(ws, std::memory_order_release);
}

bool ensureRingVramAllocatedForGpuWrite(RingState& rs) {
    if (rs.devBuf.buf != nullptr) return true;
    std::lock_guard<std::mutex> lk(rs.mtx);
    if (rs.devBuf.buf != nullptr) return true;
    if (ctx().isCpuDevice) {
        return ctx().allocHostWrapped(rs.cpuData, 2 * rs.size * sizeof(complex<float>), CL_MEM_READ_WRITE, rs.devBuf);
    }
    return ctx().allocBuffer(rs.size * sizeof(complex<float>), MemKind::DEVICE_LOCAL, rs.devBuf);
}

bool ensureFirTapsUploaded(FirTapsState& tapsSt) {
    if (tapsSt.devTaps.buf != nullptr) return true;
    std::lock_guard<std::mutex> tlk(tapsSt.initMtx);
    if (tapsSt.devTaps.buf != nullptr) return true;
    size_t tapBytes = tapsSt.hostBytes.size();
    if (ctx().isCpuDevice) {
        return ctx().allocHostWrapped(tapsSt.hostBytes.data(), tapBytes, CL_MEM_READ_ONLY, tapsSt.devTaps);
    }
    if (!ctx().allocBuffer(tapBytes, MemKind::DEVICE_LOCAL, tapsSt.devTaps)) {
        return false;
    }
    ctx().enqueueAsyncUpload(tapsSt.devTaps.buf, 0, tapsSt.hostBytes.data(), tapBytes);
    return true;
}

bool lookupFirExecAndTaps(const void* execPtr, const void* filterPtr, std::shared_ptr<FirTapsState>& tapsSt, std::shared_ptr<FirExecState>& execSt) {
    std::lock_guard<std::mutex> lk(reg().firMtx);
    auto tit = reg().firTaps.find(filterPtr);
    if (tit == reg().firTaps.end()) return false;
    tapsSt = tit->second;
    auto& dslot = reg().firExecs[execPtr];
    if (!dslot) dslot = std::make_shared<FirExecState>();
    execSt = dslot;
    return true;
}

bool runShiftModuleCommon(
    ShiftState& st,
    Reader<complex<float>>* reader,
    Writer<complex<float>>* writer,
    size_t count,
    uint32_t stepOffset
) {
    if (!st.phaseInitialized) {
        st.phaseU64 = radiansToPhaseU64(*st.phasePtr);
        st.phaseInitialized = true;
    }

    ReaderState rinfo{};
    std::shared_ptr<RingState> inRing;
    if (findReader(reader, rinfo)) {
        inRing = findRing(rinfo.rb);
    }
    std::shared_ptr<RingState> outRing = findRing(writer);

    bool inputOnGpu = (inRing && inRing->oclSyncedSeq.load(std::memory_order_acquire) > inRing->cpuSyncedSeq.load(std::memory_order_acquire));
    bool outputCanStayOnGpu = (outRing && !outRing->cpuReaderSeen.load(std::memory_order_relaxed));
    if (!inRing && !outputCanStayOnGpu) {
        return false;
    }
    if (count < 4096 && !inputOnGpu) {
        return false;
    }

    cl_mem inClBuf = nullptr;
    uint32_t inOffset = 0;
    uint32_t inMask = 0xFFFFFFFFu;
    uint32_t siblingHint = 1;

    DispatchJob job{};
    job.kind = JobKind::SHIFT;
    job.pipe = PipeId::SHIFT;

    if (inRing) {
        if (!ensureRingGpuSynced(*inRing)) return false;
        inClBuf = inRing->devBuf.buf;
        inOffset = (uint32_t)(*rinfo.readPosPtr);
        inMask = (uint32_t)inRing->mask;
        siblingHint = std::max(1u, inRing->readerCount.load(std::memory_order_relaxed));
    } else {
        size_t needBytes = count * sizeof(complex<float>);
        if (st.fallbackInBuf.bytes < needBytes) {
            ctx().freeBuffer(st.fallbackInBuf);
            if (!ctx().allocBuffer(std::max<size_t>(needBytes, 1024 * 1024), MemKind::DEVICE_LOCAL, st.fallbackInBuf)) {
                return false;
            }
        }
        job.preWriteBuf = st.fallbackInBuf.buf;
        job.preWriteOffset = 0;
        job.preWriteBytes = needBytes;
        job.preWriteHost = reader->getReadPointer();
        inClBuf = st.fallbackInBuf.buf;
    }

    bool writeToOutRingVram = ctx().isCpuDevice ? (outRing != nullptr) : outputCanStayOnGpu;
    cl_mem outClBuf = nullptr;
    uint32_t outOffset = 0;
    uint32_t outMask = 0xFFFFFFFFu;

    if (writeToOutRingVram) {
        if (!ensureRingVramAllocatedForGpuWrite(*outRing)) {
            writeToOutRingVram = false;
        } else {
            outClBuf = outRing->devBuf.buf;
            outOffset = (uint32_t)(*outRing->writePosPtr);
            outMask = (uint32_t)outRing->mask;
        }
    }

    if (!writeToOutRingVram) {
        job.arenaHostDst = writer->getWritePointer();
        job.arenaCopyBytes = count * sizeof(complex<float>);
        job.arenaElemSize = sizeof(complex<float>);
    }

    uint64_t step = st.stepU64.load(std::memory_order_relaxed);
    job.buffers[0] = inClBuf;
    job.buffers[1] = outClBuf;
    job.count = (uint32_t)count;
    job.inOffset = inOffset;
    job.inMask = inMask;
    job.outOffset = outOffset;
    job.outMask = outMask;
    job.phase0 = st.phaseU64;
    job.step = step;
    job.stepOffset = stepOffset;
    job.localSize = 256;
    job.globalSize = ((count + 255) / 256) * 256;
    job.siblingHint = siblingHint;

    if (!ctx().submitAndWait(job)) return false;

    st.phaseU64 += (uint64_t)count * step;
    *st.phasePtr = st.isMath ? phaseU64ToRadiansPositive(st.phaseU64) : phaseU64ToRadiansSigned(st.phaseU64);

    if (!st.isMath) {
        std::lock_guard<std::mutex> clk(st.coalesceMtx);
        st.nextBatchDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(18);
    }

    reader->advance(count);
    if (writeToOutRingVram) {
        {
            std::lock_guard<std::mutex> rlk(outRing->mtx);
            uint64_t ws = outRing->writeSeq.load(std::memory_order_relaxed) + count;
            outRing->writeSeq.store(ws, std::memory_order_release);
            outRing->oclSyncedSeq.store(ws, std::memory_order_release);
            if (ctx().isCpuDevice) {
                outRing->cpuSyncedSeq.store(ws, std::memory_order_release);
            }
        }
        ScopedOclAdvance guard;
        writer->advance(count);
    } else {
        writer->advance(count);
    }
    return true;
}

// CSDR_OPENCL_NO_POLY=1 disables the polyphase FIR kernel (falls back to fir_decimate_reduce_kernel).
static bool polyDisabled() {
    static const bool disabled = []() {
        const char* e = std::getenv("CSDR_OPENCL_NO_POLY");
        return e && std::strcmp(e, "1") == 0;
    }();
    return disabled;
}

bool runComplexFirCommon(
    const void* execPtr,
    const void* filterPtr,
    unsigned int decimation,
    Reader<complex<float>>* reader,
    Writer<complex<float>>* writer,
    size_t minInputSamples
) {
    if (!ctx().available) return false;

    std::shared_ptr<FirTapsState> tapsSt;
    std::shared_ptr<FirExecState> execSt;
    if (!lookupFirExecAndTaps(execPtr, filterPtr, tapsSt, execSt)) return false;
    if (tapsSt->kind != OclTapKind::REAL_COMPLEX && tapsSt->kind != OclTapKind::COMPLEX_COMPLEX) {
        return false;
    }

    size_t tapsLength = tapsSt->tapsLen;
    size_t available = reader->available();
    if (available < tapsLength) return true;
    size_t writeable = writer->writeable();
    size_t samples = std::min((available - tapsLength) / (size_t)decimation, writeable);
    if (samples == 0 || samples < minInputSamples) return (samples == 0);
    if (samples > 262144) samples = 262144;

    ReaderState rinfo{};
    std::shared_ptr<RingState> inRing;
    if (findReader(reader, rinfo)) {
        inRing = findRing(rinfo.rb);
    }

    bool inputAlreadyOnGpu = (inRing && inRing->oclSyncedSeq.load(std::memory_order_acquire) > inRing->cpuSyncedSeq.load(std::memory_order_acquire));
    size_t minOpsThreshold = (decimation == 1) ? 32768 : 8192;
    if (!inputAlreadyOnGpu && samples * tapsLength < minOpsThreshold) {
        return false;
    }

    if (!ensureFirTapsUploaded(*tapsSt)) return false;

    std::lock_guard<std::mutex> elk(execSt->mtx);

    DispatchJob job{};
    job.kind = JobKind::FIR;

    cl_mem inClBuf = nullptr;
    uint32_t inOffset = 0;
    uint32_t inMask = 0xFFFFFFFFu;

    if (inRing) {
        if (!ensureRingGpuSynced(*inRing)) return false;
        inClBuf = inRing->devBuf.buf;
        inOffset = (uint32_t)(*rinfo.readPosPtr);
        inMask = (uint32_t)inRing->mask;
    } else {
        size_t inputSpan = (samples - 1) * (size_t)decimation + tapsLength;
        size_t needBytes = inputSpan * sizeof(complex<float>);
        if (execSt->fallbackInBuf.bytes < needBytes) {
            ctx().freeBuffer(execSt->fallbackInBuf);
            if (!ctx().allocBuffer(std::max<size_t>(needBytes, 1024 * 1024), MemKind::DEVICE_LOCAL, execSt->fallbackInBuf)) {
                return false;
            }
        }
        inClBuf = execSt->fallbackInBuf.buf;
        job.preWriteBuf = inClBuf;
        job.preWriteOffset = 0;
        job.preWriteBytes = needBytes;
        job.preWriteHost = reader->getReadPointer();
    }

    std::shared_ptr<RingState> outRing = findRing(writer);
    bool writeToOutRingVram = ctx().isCpuDevice
        ? (outRing != nullptr)
        : (outRing && outRing->oclReaderSeen.load(std::memory_order_relaxed) && !outRing->cpuReaderSeen.load(std::memory_order_relaxed));
    cl_mem outClBuf = nullptr;
    uint32_t outOffset = 0;
    uint32_t outMask = 0xFFFFFFFFu;

    if (writeToOutRingVram) {
        if (!ensureRingVramAllocatedForGpuWrite(*outRing)) {
            writeToOutRingVram = false;
        } else {
            outClBuf = outRing->devBuf.buf;
            outOffset = (uint32_t)(*outRing->writePosPtr);
            outMask = (uint32_t)outRing->mask;
        }
    }

    if (!writeToOutRingVram) {
        job.arenaHostDst = writer->getWritePointer();
        job.arenaCopyBytes = samples * sizeof(complex<float>);
        job.arenaElemSize = sizeof(complex<float>);
    }

    bool useManyPipe = (samples >= 128 && (63ULL * (uint64_t)decimation + tapsLength) <= 2048ULL);
    // Long real-tap decimators (every OpenWebRX channel selector / service decoder) -> polyphase tiled kernel.
    // Q = ceil(taps/decimation) is ~27 for OpenWebRX's 0.15*out/in transition, at most 54; the kernel takes Q <= 32.
    const uint64_t polyQ = ((uint64_t)tapsLength + decimation - 1) / decimation;
    bool usePolyPipe = !useManyPipe && !ctx().isCpuDevice && tapsSt->kind == OclTapKind::REAL_COMPLEX &&
                       decimation >= 2 && polyQ <= 32 && !polyDisabled();
    if (tapsSt->kind == OclTapKind::REAL_COMPLEX) {
        job.pipe = useManyPipe ? PipeId::FIR_MANY : (usePolyPipe ? PipeId::FIR_POLY : PipeId::FIR_REDUCE);
    } else {
        job.pipe = useManyPipe ? PipeId::FIR_COMPLEX_MANY : PipeId::FIR_COMPLEX_REDUCE;
    }
    if (usePolyPipe) {
        job.localSize = 256;                                  // 32 outputs per work-group
        job.globalSize = ((samples + 31) / 32) * 256;
    } else {
        job.localSize = useManyPipe ? 64 : 256;
        job.globalSize = useManyPipe ? (((samples + 63) / 64) * 64) : (((samples + 3) / 4) * 256);
    }
    job.buffers[0] = inClBuf;
    job.buffers[1] = tapsSt->devTaps.buf;
    job.buffers[2] = outClBuf;
    job.count = (uint32_t)samples;
    job.decimation = decimation;
    job.tapsLen = (uint32_t)tapsLength;
    job.inOffset = inOffset;
    job.inMask = inMask;
    job.outOffset = outOffset;
    job.outMask = outMask;
    job.siblingHint = 16;

    if (!ctx().submitAndWait(job)) return false;

    reader->advance(samples * (size_t)decimation);
    if (writeToOutRingVram) {
        {
            std::lock_guard<std::mutex> rlk(outRing->mtx);
            uint64_t ws = outRing->writeSeq.load(std::memory_order_relaxed) + samples;
            outRing->writeSeq.store(ws, std::memory_order_release);
            outRing->oclSyncedSeq.store(ws, std::memory_order_release);
            if (ctx().isCpuDevice) {
                outRing->cpuSyncedSeq.store(ws, std::memory_order_release);
            }
        }
        ScopedOclAdvance guard;
        writer->advance(samples);
    } else {
        writer->advance(samples);
    }
    return true;
}

} // namespace

bool isAvailable() {
    return ctx().available;
}

bool isCpuBackend() {
    return ctx().available && ctx().isCpuDevice;
}

void registerRingbuffer(Ringbuffer<complex<float>>* rb, complex<float>* data, size_t size, size_t* writePosPtr) {
    if (!ctx().available || (size & (size - 1)) != 0) return;
    auto st = std::make_shared<RingState>();
    st->rb = rb;
    st->cpuData = data;
    st->size = size;
    st->mask = size - 1;
    st->writePosPtr = writePosPtr;
    std::lock_guard<std::mutex> lk(reg().ringMtx);
    reg().rings[rb] = std::move(st);
}

void unregisterRingbuffer(Ringbuffer<complex<float>>* rb) {
    std::shared_ptr<RingState> st;
    {
        std::lock_guard<std::mutex> lk(reg().ringMtx);
        auto it = reg().rings.find(rb);
        if (it != reg().rings.end()) {
            st = std::move(it->second);
            reg().rings.erase(it);
        }
    }
    if (st && ctx().available) {
        ctx().freeBuffer(st->devBuf);
    }
}

bool isCurrentThreadOclAdvance() {
    return g_inOclAdvance;
}

void onRingbufferCpuAdvance(Ringbuffer<complex<float>>* rb, size_t howMuch) {
    auto st = findRing(rb);
    if (!st) return;
    std::lock_guard<std::mutex> lk(st->mtx);
    uint64_t ws = st->writeSeq.load(std::memory_order_relaxed) + howMuch;
    st->writeSeq.store(ws, std::memory_order_release);
    st->cpuSyncedSeq.store(ws, std::memory_order_release);
}

void onRingbufferCpuRead(Ringbuffer<complex<float>>* rb) {
    auto st = findRing(rb);
    if (!st) return;
    ensureRingCpuSyncedImpl(*st, true);
}

void onRingbufferCpuWrite(Ringbuffer<complex<float>>* rb) {
    auto st = findRing(rb);
    if (!st) return;
    ensureRingCpuSyncedImpl(*st, false);
}

void registerRingbufferReader(RingbufferReader<complex<float>>* reader, Ringbuffer<complex<float>>* rb, size_t* readPosPtr) {
    if (!ctx().available) return;
    std::lock_guard<std::mutex> lk(reg().ringMtx);
    ReaderState rs;
    rs.reader = reader;
    rs.rb = rb;
    rs.readPosPtr = readPosPtr;
    reg().readers[reader] = rs;
    auto it = reg().rings.find(rb);
    if (it != reg().rings.end()) {
        it->second->readerCount.fetch_add(1, std::memory_order_relaxed);
    }
}

void unregisterRingbufferReader(RingbufferReader<complex<float>>* reader) {
    std::lock_guard<std::mutex> lk(reg().ringMtx);
    auto it = reg().readers.find(reader);
    if (it != reg().readers.end()) {
        auto rit = reg().rings.find(it->second.rb);
        if (rit != reg().rings.end()) {
            rit->second->readerCount.fetch_sub(1, std::memory_order_relaxed);
        }
        reg().readers.erase(it);
    }
}

void registerShiftAddfast(UntypedModule* mod, float rate, float* startingPhasePtr) {
    if (!ctx().available) return;
    auto st = std::make_shared<ShiftState>();
    st->mod = mod;
    st->phasePtr = startingPhasePtr;
    st->isMath = false;
    st->stepU64.store(rateToStepU64(rate), std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(reg().modMtx);
    reg().shifts[mod] = std::move(st);
}

void updateShiftAddfastRate(UntypedModule* mod, float rate) {
    auto st = findShift(mod);
    if (!st) return;
    st->stepU64.store(rateToStepU64(rate), std::memory_order_relaxed);
}

void registerShiftMath(UntypedModule* mod, float rate, float* phasePtr) {
    if (!ctx().available) return;
    auto st = std::make_shared<ShiftState>();
    st->mod = mod;
    st->phasePtr = phasePtr;
    st->isMath = true;
    st->stepU64.store(rateToStepU64(rate), std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(reg().modMtx);
    reg().shifts[mod] = std::move(st);
}

void updateShiftMathRate(UntypedModule* mod, float rate) {
    auto st = findShift(mod);
    if (!st) return;
    st->stepU64.store(rateToStepU64(rate), std::memory_order_relaxed);
}

void unregisterModule(UntypedModule* mod) {
    std::shared_ptr<ShiftState> st;
    std::shared_ptr<ConvertExecState> cst;
    {
        std::lock_guard<std::mutex> lk(reg().modMtx);
        auto it = reg().shifts.find(mod);
        if (it != reg().shifts.end()) {
            st = std::move(it->second);
            reg().shifts.erase(it);
        }
        auto cit = reg().converters.find(mod);
        if (cit != reg().converters.end()) {
            cst = std::move(cit->second);
            reg().converters.erase(cit);
        }
    }
    if (ctx().available) {
        if (st) ctx().freeBuffer(st->fallbackInBuf);
        if (cst) ctx().freeBuffer(cst->packedBuf);
    }
    unregisterFirExec(mod);
}

bool shiftCanProcess(UntypedModule* mod, Reader<complex<float>>* reader, Writer<complex<float>>* writer, size_t blockLen) {
    auto st = findShift(mod);
    if (!st) {
        return reader->available() > blockLen && writer->writeable() > blockLen;
    }

    size_t avail = reader->available();
    size_t writable = writer->writeable();
    if (avail <= blockLen || writable <= blockLen) {
        std::lock_guard<std::mutex> clk(st->coalesceMtx);
        st->coalesceWaiting = false;
        return false;
    }

    ReaderState rinfo{};
    if (!findReader(reader, rinfo)) {
        return true;
    }

    if (avail >= 262144 || writable < 262144) {
        std::lock_guard<std::mutex> clk(st->coalesceMtx);
        st->coalesceWaiting = false;
        return true;
    }

    auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> clk(st->coalesceMtx);
    if (st->unblocked || now >= st->nextBatchDeadline) {
        st->coalesceWaiting = false;
        return true;
    }

    st->coalesceWaiting = true;
    return false;
}

bool shiftWaitIfCoalescing(UntypedModule* mod, std::unique_lock<std::mutex>& lock) {
    auto st = findShift(mod);
    if (!st) return false;

    std::unique_lock<std::mutex> clk(st->coalesceMtx);
    if (!st->coalesceWaiting) {
        return false;
    }
    st->coalesceWaiting = false;
    auto deadline = st->nextBatchDeadline;

    lock.unlock();
    if (!st->unblocked) {
        st->coalesceCv.wait_until(clk, deadline, [&st]() { return st->unblocked; });
    }
    clk.unlock();
    lock.lock();
    return true;
}

void shiftUnblock(UntypedModule* mod) {
    auto st = findShift(mod);
    if (!st) return;
    std::lock_guard<std::mutex> clk(st->coalesceMtx);
    st->unblocked = true;
    st->coalesceCv.notify_all();
}

bool shiftProcess(UntypedModule* mod, Reader<complex<float>>* reader, Writer<complex<float>>* writer, size_t blockLen) {
    auto st = findShift(mod);
    if (!st) return false;

    size_t avail = reader->available();
    size_t writable = writer->writeable();
    if (avail <= blockLen || writable <= blockLen) return true;

    size_t maxSamples = std::min({avail - 1, writable - 1, (size_t)524288});
    size_t count = (maxSamples / blockLen) * blockLen;
    if (count == 0) count = blockLen;

    return runShiftModuleCommon(*st, reader, writer, count, 1u);
}

bool shiftMathModuleProcess(UntypedModule* mod, Reader<complex<float>>* reader, Writer<complex<float>>* writer) {
    auto st = findShift(mod);
    if (!st) return false;

    size_t avail = reader->available();
    size_t writable = writer->writeable();
    size_t count = std::min({avail, writable, (size_t)524288});
    if (count == 0) return true;

    return runShiftModuleCommon(*st, reader, writer, count, 0u);
}

bool shiftMathRawProcess(UntypedModule* /*mod*/, const complex<float>* /*input*/, complex<float>* /*output*/, size_t /*count*/) {
    return false;
}

void registerFirTaps(const void* filterPtr, const void* taps, size_t length, OclTapKind kind) {
    if (!ctx().available || taps == nullptr || length == 0) return;
    size_t elemSize = (kind == OclTapKind::COMPLEX_COMPLEX) ? sizeof(complex<float>) : sizeof(float);
    auto st = std::make_shared<FirTapsState>();
    st->kind = kind;
    st->tapsLen = length;
    const auto* srcBytes = static_cast<const uint8_t*>(taps);
    st->hostBytes.assign(srcBytes, srcBytes + length * elemSize);
    std::lock_guard<std::mutex> lk(reg().firMtx);
    reg().firTaps[filterPtr] = std::move(st);
}

void unregisterFirTaps(const void* filterPtr) {
    std::shared_ptr<FirTapsState> st;
    {
        std::lock_guard<std::mutex> lk(reg().firMtx);
        auto it = reg().firTaps.find(filterPtr);
        if (it != reg().firTaps.end()) {
            st = std::move(it->second);
            reg().firTaps.erase(it);
        }
    }
    if (st && ctx().available) {
        ctx().freeBuffer(st->devTaps);
    }
    unregisterFirExec(filterPtr);
}

void unregisterFirExec(const void* execPtr) {
    std::shared_ptr<FirExecState> st;
    {
        std::lock_guard<std::mutex> lk(reg().firMtx);
        auto it = reg().firExecs.find(execPtr);
        if (it != reg().firExecs.end()) {
            st = std::move(it->second);
            reg().firExecs.erase(it);
        }
    }
    if (st && ctx().available) {
        ctx().freeBuffer(st->fallbackInBuf);
    }
}

bool firDecimateProcess(
    const void* firDecPtr,
    const void* lowpassPtr,
    unsigned int decimation,
    size_t /*tapsLength*/,
    Reader<complex<float>>* reader,
    Writer<complex<float>>* writer
) {
    return runComplexFirCommon(firDecPtr, lowpassPtr, decimation, reader, writer, 1);
}

bool firFilterModuleComplexProcess(
    const void* modPtr,
    const void* filterPtr,
    size_t /*filterOverhead*/,
    size_t minProcSize,
    Reader<complex<float>>* reader,
    Writer<complex<float>>* writer
) {
    return runComplexFirCommon(modPtr, filterPtr, 1u, reader, writer, std::max<size_t>(1, minProcSize));
}

bool firFilterModuleFloatProcess(
    const void* modPtr,
    const void* filterPtr,
    size_t /*filterOverhead*/,
    size_t minProcSize,
    Reader<float>* reader,
    Writer<float>* writer
) {
    if (!ctx().available) return false;

    std::shared_ptr<FirTapsState> tapsSt;
    std::shared_ptr<FirExecState> execSt;
    if (!lookupFirExecAndTaps(modPtr, filterPtr, tapsSt, execSt)) return false;
    if (tapsSt->kind != OclTapKind::REAL_FLOAT) return false;

    size_t tapsLength = tapsSt->tapsLen;
    size_t available = reader->available();
    if (available < tapsLength) return true;
    size_t writeable = writer->writeable();
    size_t samples = std::min(available - tapsLength, writeable);
    if (samples == 0 || samples < minProcSize) return (samples == 0);
    if (samples > 262144) samples = 262144;

    if (samples * tapsLength < 65536) return false;
    if (!ensureFirTapsUploaded(*tapsSt)) return false;

    std::lock_guard<std::mutex> elk(execSt->mtx);
    size_t inputSpan = samples - 1 + tapsLength;
    size_t inBytes = inputSpan * sizeof(float);
    size_t outBytes = samples * sizeof(float);

    if (execSt->fallbackInBuf.bytes < inBytes) {
        ctx().freeBuffer(execSt->fallbackInBuf);
        if (!ctx().allocBuffer(std::max<size_t>(inBytes, 262144), MemKind::DEVICE_LOCAL, execSt->fallbackInBuf)) {
            return false;
        }
    }

    DispatchJob job{};
    job.kind = JobKind::FIR;
    job.pipe = PipeId::FIR_FLOAT;
    job.preWriteBuf = execSt->fallbackInBuf.buf;
    job.preWriteOffset = 0;
    job.preWriteBytes = inBytes;
    job.preWriteHost = reader->getReadPointer();
    job.arenaHostDst = writer->getWritePointer();
    job.arenaCopyBytes = outBytes;
    job.arenaElemSize = sizeof(float);
    job.localSize = 64;
    job.globalSize = ((samples + 63) / 64) * 64;
    job.buffers[0] = execSt->fallbackInBuf.buf;
    job.buffers[1] = tapsSt->devTaps.buf;
    job.count = (uint32_t)samples;
    job.decimation = 1u;
    job.tapsLen = (uint32_t)tapsLength;
    job.inOffset = 0u;
    job.inMask = 0xFFFFFFFFu;
    job.outOffset = 0u;
    job.outMask = 0xFFFFFFFFu;

    if (!ctx().submitAndWait(job)) return false;

    reader->advance(samples);
    writer->advance(samples);
    return true;
}

bool firRawComplexProcess(const void* filterPtr, const complex<float>* input, complex<float>* output, size_t count) {
    if (!ctx().available || count == 0) return false;

    std::shared_ptr<FirTapsState> tapsSt;
    std::shared_ptr<FirExecState> execSt;
    if (!lookupFirExecAndTaps(filterPtr, filterPtr, tapsSt, execSt)) return false;
    if (tapsSt->kind != OclTapKind::REAL_COMPLEX && tapsSt->kind != OclTapKind::COMPLEX_COMPLEX) return false;

    size_t tapsLength = tapsSt->tapsLen;
    if (count * tapsLength < 65536) return false;
    if (!ensureFirTapsUploaded(*tapsSt)) return false;

    std::lock_guard<std::mutex> elk(execSt->mtx);
    size_t offset = 0;
    while (offset < count) {
        size_t chunk = std::min(count - offset, (size_t)262144);
        size_t inputSpan = chunk - 1 + tapsLength;
        size_t inBytes = inputSpan * sizeof(complex<float>);
        size_t outBytes = chunk * sizeof(complex<float>);

        if (execSt->fallbackInBuf.bytes < inBytes) {
            ctx().freeBuffer(execSt->fallbackInBuf);
            if (!ctx().allocBuffer(std::max<size_t>(inBytes, 1024 * 1024), MemKind::DEVICE_LOCAL, execSt->fallbackInBuf)) {
                return false;
            }
        }

        DispatchJob job{};
        job.kind = JobKind::FIR;
        job.preWriteBuf = execSt->fallbackInBuf.buf;
        job.preWriteOffset = 0;
        job.preWriteBytes = inBytes;
        job.preWriteHost = input + offset;
        job.arenaHostDst = output + offset;
        job.arenaCopyBytes = outBytes;
        job.arenaElemSize = sizeof(complex<float>);

        bool useMany = (chunk >= 128 && (63ULL + tapsLength) <= 2048ULL);
        if (tapsSt->kind == OclTapKind::REAL_COMPLEX) {
            job.pipe = useMany ? PipeId::FIR_MANY : PipeId::FIR_REDUCE;
        } else {
            job.pipe = useMany ? PipeId::FIR_COMPLEX_MANY : PipeId::FIR_COMPLEX_REDUCE;
        }
        job.localSize = useMany ? 64 : 256;
        job.globalSize = useMany ? (((chunk + 63) / 64) * 64) : (((chunk + 3) / 4) * 256);
        job.buffers[0] = execSt->fallbackInBuf.buf;
        job.buffers[1] = tapsSt->devTaps.buf;
        job.count = (uint32_t)chunk;
        job.decimation = 1u;
        job.tapsLen = (uint32_t)tapsLength;
        job.inOffset = 0u;
        job.inMask = 0xFFFFFFFFu;
        job.outOffset = 0u;
        job.outMask = 0xFFFFFFFFu;

        if (!ctx().submitAndWait(job)) return false;
        offset += chunk;
    }
    return true;
}

bool firRawFloatProcess(const void* filterPtr, const float* input, float* output, size_t count) {
    if (!ctx().available || count == 0) return false;

    std::shared_ptr<FirTapsState> tapsSt;
    std::shared_ptr<FirExecState> execSt;
    if (!lookupFirExecAndTaps(filterPtr, filterPtr, tapsSt, execSt)) return false;
    if (tapsSt->kind != OclTapKind::REAL_FLOAT) return false;

    size_t tapsLength = tapsSt->tapsLen;
    if (count * tapsLength < 65536) return false;
    if (!ensureFirTapsUploaded(*tapsSt)) return false;

    std::lock_guard<std::mutex> elk(execSt->mtx);
    size_t offset = 0;
    while (offset < count) {
        size_t chunk = std::min(count - offset, (size_t)262144);
        size_t inputSpan = chunk - 1 + tapsLength;
        size_t inBytes = inputSpan * sizeof(float);
        size_t outBytes = chunk * sizeof(float);

        if (execSt->fallbackInBuf.bytes < inBytes) {
            ctx().freeBuffer(execSt->fallbackInBuf);
            if (!ctx().allocBuffer(std::max<size_t>(inBytes, 262144), MemKind::DEVICE_LOCAL, execSt->fallbackInBuf)) {
                return false;
            }
        }

        DispatchJob job{};
        job.kind = JobKind::FIR;
        job.pipe = PipeId::FIR_FLOAT;
        job.preWriteBuf = execSt->fallbackInBuf.buf;
        job.preWriteOffset = 0;
        job.preWriteBytes = inBytes;
        job.preWriteHost = input + offset;
        job.arenaHostDst = output + offset;
        job.arenaCopyBytes = outBytes;
        job.arenaElemSize = sizeof(float);
        job.localSize = 64;
        job.globalSize = ((chunk + 63) / 64) * 64;
        job.buffers[0] = execSt->fallbackInBuf.buf;
        job.buffers[1] = tapsSt->devTaps.buf;
        job.count = (uint32_t)chunk;
        job.decimation = 1u;
        job.tapsLen = (uint32_t)tapsLength;
        job.inOffset = 0u;
        job.inMask = 0xFFFFFFFFu;
        job.outOffset = 0u;
        job.outMask = 0xFFFFFFFFu;

        if (!ctx().submitAndWait(job)) return false;
        offset += chunk;
    }
    return true;
}

bool converterModuleProcess(UntypedModule* mod, OclConvertMode mode, void* readerVoid, void* writerVoid) {
    if (!ctx().available) return false;

    if (mode == OclConvertMode::CS16_TO_CF32 || mode == OclConvertMode::CU8_TO_CF32) {
        auto* writer = static_cast<Writer<complex<float>>*>(writerVoid);
        std::shared_ptr<RingState> outRing = findRing(writer);
        bool writeToVram = (outRing && outRing->oclReaderSeen.load(std::memory_order_relaxed) && !outRing->cpuReaderSeen.load(std::memory_order_relaxed));

        size_t avail = (mode == OclConvertMode::CS16_TO_CF32)
            ? static_cast<Reader<complex<short>>*>(readerVoid)->available()
            : static_cast<Reader<complex<unsigned char>>*>(readerVoid)->available();
        size_t count = std::min({avail, writer->writeable(), (size_t)524288});
        if (count == 0) return true;
        if (!writeToVram || count < 4096) return false;

        if (!ensureRingVramAllocatedForGpuWrite(*outRing)) return false;

        const void* srcPtr = (mode == OclConvertMode::CS16_TO_CF32)
            ? static_cast<const void*>(static_cast<Reader<complex<short>>*>(readerVoid)->getReadPointer())
            : static_cast<const void*>(static_cast<Reader<complex<unsigned char>>*>(readerVoid)->getReadPointer());
        size_t packedElemSize = (mode == OclConvertMode::CS16_TO_CF32) ? sizeof(complex<short>) : sizeof(complex<unsigned char>);
        size_t packedBytes = ((count * packedElemSize + 3) & ~3ULL);

        auto cst = getOrCreateConvertExec(mod);
        std::lock_guard<std::mutex> clk(cst->mtx);
        if (cst->packedBuf.bytes < packedBytes) {
            ctx().freeBuffer(cst->packedBuf);
            if (!ctx().allocBuffer(std::max<size_t>(packedBytes, 512 * 1024), MemKind::DEVICE_LOCAL, cst->packedBuf)) {
                return false;
            }
        }

        size_t threads = (mode == OclConvertMode::CS16_TO_CF32) ? count : ((count + 1) / 2);
        DispatchJob job{};
        job.kind = JobKind::CONVERT;
        job.pipe = PipeId::CONVERT;
        job.preWriteBuf = cst->packedBuf.buf;
        job.preWriteOffset = 0;
        job.preWriteBytes = count * packedElemSize;
        job.preWriteHost = srcPtr;
        job.buffers[0] = cst->packedBuf.buf;
        job.buffers[1] = outRing->devBuf.buf;
        job.count = (uint32_t)count;
        job.inOffset = (uint32_t)(*outRing->writePosPtr);
        job.inMask = (uint32_t)outRing->mask;
        job.packedOffset = 0u;
        job.mode = (uint32_t)mode;
        job.localSize = 256;
        job.globalSize = ((threads + 255) / 256) * 256;

        if (!ctx().submitAndWait(job)) return false;

        if (mode == OclConvertMode::CS16_TO_CF32) {
            static_cast<Reader<complex<short>>*>(readerVoid)->advance(count);
        } else {
            static_cast<Reader<complex<unsigned char>>*>(readerVoid)->advance(count);
        }
        {
            std::lock_guard<std::mutex> rlk(outRing->mtx);
            uint64_t ws = outRing->writeSeq.load(std::memory_order_relaxed) + count;
            outRing->writeSeq.store(ws, std::memory_order_release);
            outRing->oclSyncedSeq.store(ws, std::memory_order_release);
        }
        ScopedOclAdvance guard;
        writer->advance(count);
        return true;
    } else {
        auto* reader = static_cast<Reader<complex<float>>*>(readerVoid);
        ReaderState rinfo{};
        std::shared_ptr<RingState> inRing;
        if (findReader(reader, rinfo)) {
            inRing = findRing(rinfo.rb);
        }
        bool inputOnGpu = (inRing && inRing->oclSyncedSeq.load(std::memory_order_acquire) > inRing->cpuSyncedSeq.load(std::memory_order_acquire));
        size_t writeable = (mode == OclConvertMode::CF32_TO_CS16)
            ? static_cast<Writer<complex<short>>*>(writerVoid)->writeable()
            : static_cast<Writer<complex<unsigned char>>*>(writerVoid)->writeable();
        size_t count = std::min({reader->available(), writeable, (size_t)524288});
        if (mode == OclConvertMode::CF32_TO_CU8) count &= ~(size_t)1;
        if (!inputOnGpu || count < 4096) return false;
        if (!ensureRingGpuSynced(*inRing)) return false;

        size_t packedElemSize = (mode == OclConvertMode::CF32_TO_CS16) ? sizeof(complex<short>) : sizeof(complex<unsigned char>);
        void* dstPtr = (mode == OclConvertMode::CF32_TO_CS16)
            ? static_cast<void*>(static_cast<Writer<complex<short>>*>(writerVoid)->getWritePointer())
            : static_cast<void*>(static_cast<Writer<complex<unsigned char>>*>(writerVoid)->getWritePointer());

        size_t threads = (mode == OclConvertMode::CF32_TO_CS16) ? count : (count / 2);
        DispatchJob job{};
        job.kind = JobKind::CONVERT;
        job.pipe = PipeId::CONVERT;
        job.arenaHostDst = dstPtr;
        job.arenaCopyBytes = count * packedElemSize;
        job.arenaElemSize = sizeof(uint32_t);
        job.buffers[1] = inRing->devBuf.buf;
        job.count = (uint32_t)count;
        job.inOffset = (uint32_t)(*rinfo.readPosPtr);
        job.inMask = (uint32_t)inRing->mask;
        job.mode = (uint32_t)mode;
        job.localSize = 256;
        job.globalSize = ((threads + 255) / 256) * 256;

        if (!ctx().submitAndWait(job)) return false;

        reader->advance(count);
        if (mode == OclConvertMode::CF32_TO_CS16) {
            static_cast<Writer<complex<short>>*>(writerVoid)->advance(count);
        } else {
            static_cast<Writer<complex<unsigned char>>*>(writerVoid)->advance(count);
        }
        return true;
    }
}

bool converterRawProcess(UntypedModule* /*mod*/, OclConvertMode /*mode*/, const void* /*input*/, void* /*output*/, size_t /*count*/) {
    return false;
}

} // namespace OclAccel
} // namespace Csdr
