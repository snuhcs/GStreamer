//
//  OCLRadixSort_Metal.metal
//  nerf-benchmark
//
//  Created by Hyunwoo Jung on 5/3/24.
//

#include <metal_stdlib>
using namespace metal;

#define KEY_TYPE uint64_t
#define INDEX_TYPE uint32_t
#define _BITS 8
#define _RADIX (1 << 8)
#define _GROUPS 128
#define _ITEMS 4

#define HOST_PTR_IS_32bit

#ifdef HOST_PTR_IS_32bit
    #define SIZE uint
#else
    #define SIZE ulong
#endif

inline SIZE index(SIZE i, SIZE n) {
#ifdef TRANSPOSE
    const SIZE k = i / ( n / (_GROUPS * _ITEMS) );
    const SIZE l = i % ( n / (_GROUPS * _ITEMS) );
    return l * (_GROUPS * _ITEMS) + k;
#else
    return i;
#endif
}

//#include "NSLib/Utils/MetalShaderTypes.h"

// this kernel creates histograms from key vector
// defines required: _RADIX (radix), _BITS (size of radix in bits)
// it is possible to unroll 2 loops inside this kernel, take this into account
// when providing options to CL C compiler
kernel void histogram(
                      // in
                      device KEY_TYPE *keys [[ buffer(0) ]],
                      constant SIZE &length [[ buffer(1) ]],
                      constant int &pass [[ buffer(2) ]],
                      // out
                      device KEY_TYPE *global_histograms [[ buffer(3) ]],
                      // local
                      threadgroup KEY_TYPE *histograms [[ threadgroup(0) ]],
                      uint group [[ threadgroup_position_in_grid ]],
                      uint item [[ thread_position_in_threadgroup ]],
                      uint tg_size [[ threads_per_threadgroup ]]
                      ) {
    const uint i_g    = group * tg_size + item;
    for (int i = 0; i < _RADIX; ++i) { histograms[i * _ITEMS + item] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    const SIZE size = length / ( _GROUPS * _ITEMS );
    const SIZE start = i_g * size;

    for (SIZE i = start; i < start + size; ++i) {
        const KEY_TYPE key = keys[ index(i, length) ];
        const KEY_TYPE shortKey = ((key >> (pass * _BITS)) & (_RADIX - 1));
        ++histograms[shortKey * _ITEMS + item];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = 0; i < _RADIX; ++i) {
        global_histograms[i * _GROUPS * _ITEMS + _ITEMS * group + item] = histograms[i * _ITEMS + item];
    }
                          
}

kernel void merge(
// in
    device KEY_TYPE *sum [[ buffer(0) ]],
// in-out
    device KEY_TYPE *histogram [[ buffer(1) ]],
    uint group [[ threadgroup_position_in_grid ]],
    uint item [[ thread_position_in_threadgroup ]],
    uint tg_size [[ threads_per_threadgroup ]]
) {
    const KEY_TYPE s = sum[ group ];
    const uint i_g    = group * tg_size + item;
    const uint gid2 = i_g << 1;

    histogram[gid2]     += s;
    histogram[gid2 + 1] += s;
}

// see Blelloch 1990
kernel void scan(
                 // in-out
                 device KEY_TYPE *input [[ buffer(0) ]],
                 // out
                 device KEY_TYPE *sum [[ buffer(1) ]],
                 // local
                 threadgroup KEY_TYPE *temp [[ threadgroup(0)]],
                 uint group [[ threadgroup_position_in_grid ]],
                 uint item [[ thread_position_in_threadgroup ]],
                 uint tg_size [[ threads_per_threadgroup ]]
                 ) {
    const uint gid2  = (group * tg_size + item) << 1;
    const uint n     = tg_size << 1;

    temp[2 * item]     = input[gid2];
    temp[2 * item + 1] = input[gid2 + 1];

    // parallel prefix sum (algorithm of Blelloch 1990)
    int decale = 1;
    // up sweep phase
    for (uint d = n >> 1; d > 0; d >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (item < d) {
            const int ai = decale * ((item << 1) + 1) - 1;
            const int bi = decale * ((item << 1) + 2) - 1;
            temp[bi] += temp[ai];
        }
        decale <<= 1;
    }

    // store the last element in the global sum vector
    // (maybe used in the next step for constructing the global scan)
    // clear the last element
    if (item == 0) {
        sum[group] = temp[n - 1];
        temp[n - 1] = 0;
    }

    // down sweep phase
    for (uint d = 1; d < n; d <<= 1) {
        decale >>= 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (item < d) {
            const int ai = decale * ((item << 1) + 1) - 1;
            const int bi = decale * ((item << 1) + 2) - 1;
            const int t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    input[gid2]     = temp[ item << 1 ];
    input[gid2 + 1] = temp[(item << 1) + 1];
}

kernel void reorder(
                    // in
                    device KEY_TYPE *keysIn [[ buffer(0) ]],
                    device INDEX_TYPE *valuesIn [[ buffer(1) ]],
                    constant size_t &length [[ buffer(2) ]],
                    device uint64_t *histograms [[ buffer(3) ]],
                    constant int &pass [[ buffer(4) ]],
                    // out
                    device KEY_TYPE *keysOut [[ buffer(5) ]],
                    device INDEX_TYPE *valuesOut [[ buffer(6) ]],
                    // local
                    threadgroup KEY_TYPE *local_histograms [[ threadgroup(0) ]],
                    uint group [[threadgroup_position_in_grid]],
                    uint item [[thread_position_in_threadgroup]],
                    uint tg_size [[threads_per_threadgroup]]
) {
    const SIZE size = length / (_GROUPS * _ITEMS);
    const SIZE start = (group * tg_size + item) * size;

    for (int i = 0; i < _RADIX; ++i) {
        local_histograms[i * _ITEMS + item] = histograms[i * _GROUPS * _ITEMS + _ITEMS * group + item];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (SIZE i = start; i < start + size; ++i) {
        const KEY_TYPE key = keysIn[i];
        const INDEX_TYPE value = valuesIn[i];
        const KEY_TYPE digit = ((key >> (pass * _BITS)) & (_RADIX - 1));
        const KEY_TYPE newPosition = local_histograms[digit * _ITEMS + item];

        local_histograms[digit * _ITEMS + item] = newPosition + 1;

        // WRITE TO GLOBAL (slow)
        keysOut       [index(newPosition, length)] = key;
        valuesOut     [index(newPosition, length)] = value;
        //
    }
}
