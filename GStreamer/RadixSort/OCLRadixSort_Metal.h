//
//  OCLRadixSort_Metal.h
//  nerf-benchmark
//
//  Created by Hyunwoo Jung on 5/7/24.
//

#ifndef OCLRadixSort_Metal_h
#define OCLRadixSort_Metal_h

#include <algorithm>
#include <numeric>

#include "../Utils/MemoryBlock.h"

namespace OCLRadixSort_Metal {
    template<size_t v>
    struct is_power_of_2 {
        static constexpr bool value = v == 0 || ((v - 1) & v) == 0;
    };
}

template<typename P>
void showMetalBuffer(id<MTLBuffer> buffer, size_t s) {
    P *temp = new P[s];
    memcpy(temp, buffer.contents, sizeof(P) * s);
//    Read temp with "*(uint64_t(*)[<ARRAY_LENGTH>])temp" in debugger.
    delete[] temp;
}

template<
    int bits,
    int totalBits,

    typename _DataType,
    typename _IndexType,

    size_t groups,              // TODO move this to runtime?
    size_t items,               // todo same^

    bool computePermutation,

    size_t histosplit,

    bool transpose,             // todo same^
    size_t tileSize,            // todo same^

    bool enableProfiling,

    typename ProfilingInfoType = double,
    int passes = totalBits / bits,

    _DataType radix = 1 << bits,
    _DataType maxInt = (static_cast<_DataType>(1) << (static_cast<_DataType>(totalBits) - 1)) - static_cast<_DataType>(1),

    typename = ::std::enable_if_t<
        ::std::is_integral<_DataType>::value
        && ::std::is_integral<_IndexType>::value
        && ( totalBits / 8 <= sizeof(_DataType) )
        && OCLRadixSort_Metal::is_power_of_2<groups>::value
        && OCLRadixSort_Metal::is_power_of_2<items>::value
        && (totalBits % bits == 0)
        && ((groups * items * radix) % histosplit == 0)
    >
>
class RadixSortBase_Metal {
public:
    // Accumulated GPU kernel execution time (seconds) of the last sort() call
    double gpuTime = 0;
private:

    using HistogramType = _DataType;

    id<MTLFunction> f_histogram;
    id<MTLComputePipelineState> p_histogram;
    id<MTLFunction> f_scan;
    id<MTLComputePipelineState> p_scan;
    id<MTLFunction> f_merge;
    id<MTLComputePipelineState> p_merge;
    id<MTLFunction> f_reorder;
    id<MTLComputePipelineState> p_reorder;
    
    id<MTLBuffer> deviceHistograms;
    id<MTLBuffer> deviceSum;
    id<MTLBuffer> deviceTempSum;
    
    id<MTLBuffer> keysIn;
    id<MTLBuffer> keysOut;
    id<MTLBuffer> valuesIn;
    id<MTLBuffer> valuesOut;
    
    size_t size;
    
    // helper vars
    bool bound = false;
    
    size_t colCount;
    size_t rowCount;

    void _init(size_t input_length) {
        const size_t baseSize = input_length;
        const size_t rest = baseSize % (groups * items);
        size = rest == 0 ? baseSize : (baseSize - rest + (groups * items));
        
        id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
        
        if (rest != 0) {
            // TODO do not allocate vector? enqMap + std::fill maybe?
            ::std::vector<_DataType> pad(groups * items - rest, maxInt);
            
            [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull cmdBuffer) {
                memcpy(keysIn.contents, pad.data(), sizeof(_DataType) * pad.size());
            }];
            [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull cmdBuffer) {
                memcpy(valuesIn.contents, pad.data(), sizeof(_IndexType) * pad.size());
            }];
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
        }
        [commandEncoder endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        keysOut = BUFFEREMPTY(sizeof(_DataType) * size);
        valuesOut = BUFFEREMPTY(sizeof(_IndexType) * size);
        deviceHistograms = BUFFEREMPTY(sizeof(HistogramType) * radix * groups * items);
        deviceSum = BUFFEREMPTY(sizeof(HistogramType) * histosplit);
        deviceTempSum = BUFFEREMPTY(sizeof(HistogramType) * histosplit);

        this->bound = true;
    }
    
    void _histogram(int pass) {
        id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
        [commandEncoder setLabel:@"p_histogram"];
        [commandEncoder setComputePipelineState:p_histogram];
        [commandEncoder setBuffer:keysIn offset:0 atIndex:0];
        [commandEncoder setBytes:&size length:sizeof(size) atIndex:1];
        [commandEncoder setBytes:&pass length:sizeof(pass) atIndex:2];
        [commandEncoder setBuffer:deviceHistograms offset:0 atIndex:3];
        [commandEncoder setThreadgroupMemoryLength:(sizeof(HistogramType) * radix * items) atIndex:0];
        [commandEncoder dispatchThreads:MTLSizeMake(groups * items, 1, 1) threadsPerThreadgroup:MTLSizeMake(items, 1, 1)];
        [commandEncoder endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        gpuTime += [commandBuffer GPUEndTime] - [commandBuffer GPUStartTime];
    }

    void _scan() {
        size_t local_size = sizeof(HistogramType) * ::std::max<long long int>(histosplit, radix * groups * items / histosplit);
        
        {
            id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
            id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
            
            size_t totalLocalScanItems = radix * groups * items / 2;
            size_t localItems = totalLocalScanItems / histosplit;
            [commandEncoder setLabel:@"p_scan_1"];
            [commandEncoder setComputePipelineState:p_scan];
            [commandEncoder setBuffer:deviceHistograms offset:0 atIndex:0];
            [commandEncoder setBuffer:deviceSum offset:0 atIndex:1];
            [commandEncoder setThreadgroupMemoryLength:local_size atIndex:0];
            [commandEncoder dispatchThreads:MTLSizeMake(totalLocalScanItems, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(localItems, 1, 1)];
            [commandEncoder endEncoding];
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
            gpuTime += [commandBuffer GPUEndTime] - [commandBuffer GPUStartTime];
        }
        
//        showMetalBuffer<_DataType>(deviceHistograms, radix * groups * items);
//        showMetalBuffer<HistogramType>(deviceSum, histosplit);
        
        {
            id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
            id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
            size_t totalLocalScanItems = histosplit / 2;
            size_t localItems = totalLocalScanItems;
            [commandEncoder setLabel:@"p_scan_2"];
            [commandEncoder setComputePipelineState:p_scan];
            [commandEncoder setBuffer:deviceSum offset:0 atIndex:0];
            [commandEncoder setBuffer:deviceTempSum offset:0 atIndex:1];
            [commandEncoder setThreadgroupMemoryLength:local_size atIndex:0];
            [commandEncoder dispatchThreads:MTLSizeMake(totalLocalScanItems, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(localItems, 1, 1)];
            [commandEncoder endEncoding];
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
            gpuTime += [commandBuffer GPUEndTime] - [commandBuffer GPUStartTime];
        }
        
//        showMetalBuffer<HistogramType>(deviceSum, histosplit);
        
        {
            id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
            id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
            size_t totalLocalScanItems = radix * groups * items / 2;
            size_t localItems = totalLocalScanItems / histosplit;
            [commandEncoder setLabel:@"p_merge"];
            [commandEncoder setComputePipelineState:p_merge];
            [commandEncoder setBuffer:deviceSum offset:0 atIndex:0];
            [commandEncoder setBuffer:deviceHistograms offset:0 atIndex:1];
            [commandEncoder dispatchThreads:MTLSizeMake(totalLocalScanItems, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(localItems, 1, 1)];
            [commandEncoder endEncoding];
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
            gpuTime += [commandBuffer GPUEndTime] - [commandBuffer GPUStartTime];
        }
    }
    
    void _reorder(int pass) {
        id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];

        [commandEncoder setComputePipelineState:p_reorder];
        [commandEncoder setLabel:@"p_reorder"];
        [commandEncoder setBuffer:keysIn offset:0 atIndex:0];
        [commandEncoder setBuffer:valuesIn offset:0 atIndex:1];
        [commandEncoder setBytes:&size length:sizeof(size) atIndex:2];
        [commandEncoder setBuffer:deviceHistograms offset:0 atIndex:3];
        [commandEncoder setBytes:&pass length:sizeof(pass) atIndex:4];
        [commandEncoder setBuffer:keysOut offset:0 atIndex:5];
        [commandEncoder setBuffer:valuesOut offset:0 atIndex:6];
        [commandEncoder setThreadgroupMemoryLength:sizeof(HistogramType) * radix * items atIndex:0];
        [commandEncoder dispatchThreads:MTLSizeMake(groups * items, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(items, 1, 1)];
        [commandEncoder endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        gpuTime += [commandBuffer GPUEndTime] - [commandBuffer GPUStartTime];
        std::memcpy(keysIn.contents, keysOut.contents, keysOut.length);
        std::memcpy(valuesIn.contents, valuesOut.contents, valuesOut.length);
    }
    
    void _sort(size_t input_length) {
        NSDate *methodStart;
        NSTimeInterval histogramTime = 0;
        NSTimeInterval scanTime = 0;
        NSTimeInterval reorderTime = 0;
        for (int pass = 0; pass < passes; ++pass) {
            methodStart = [NSDate date];
            _histogram(pass);
            histogramTime += [[NSDate date] timeIntervalSinceDate:methodStart];
            
//            showMetalBuffer<_DataType>(deviceHistograms, radix * groups * items);
            methodStart = [NSDate date];
            _scan();
            scanTime += [[NSDate date] timeIntervalSinceDate:methodStart];
            
            methodStart = [NSDate date];
            _reorder(pass);
            reorderTime += [[NSDate date] timeIntervalSinceDate:methodStart];
//            showMetalBuffer<_DataType>(keysIn, input_length);
        }
        
        NSLog(@"histogramTime = %f", histogramTime);
        NSLog(@"scanTime = %f", scanTime);
        NSLog(@"reorderTime = %f", reorderTime);
    }

public:
    
    typedef _DataType KeyType;
    typedef _IndexType IndexType;
    
    RadixSortBase_Metal() {
        NSError *errors;
        f_histogram = [[[MetalContext instance]library]newFunctionWithName:@"histogram"];
        p_histogram = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_histogram error:&errors];
        f_scan = [[[MetalContext instance]library]newFunctionWithName:@"scan"];
        p_scan = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_scan error:&errors];
        f_merge = [[[MetalContext instance]library]newFunctionWithName:@"merge"];
        p_merge = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_merge error:&errors];
        f_reorder = [[[MetalContext instance]library]newFunctionWithName:@"reorder"];
        p_reorder = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_reorder error:&errors];
    }
    
    /**
     * @brief Sort given iterable using radix sort algorithm.
     * @tparam rebind recreate permutation and all information needed to run sort <p/>

     */
    void sort(id<MTLBuffer> keysIn, id<MTLBuffer> valuesIn, size_t input_length) {
        bool rebind = true;
        this->keysIn = keysIn;
        this->valuesIn = valuesIn;
        gpuTime = 0;
        
        NSDate* methodStart = [NSDate date];
        if (!bound || rebind) {
            printf("init\n");
            _init(input_length);
        }
        NSLog(@"initTime = %f", [[NSDate date] timeIntervalSinceDate:methodStart]);
        
        _sort(input_length);
//        showMetalBuffer<uint64_t>(keysIn, input_length);
    }
};


/**
 * @brief Radix sort implementation
 * @tparam bits size of radix in bits
 * @tparam totalBits size of key in bits
 * @tparam DataType data type for key
 * @tparam IndexType data type for permutation vector
 * @tparam groups global work items count for algorithm
 * @tparam items local work items count for algorithm
 * @tparam computePermutation whether or not to compute permutation of key vector.
 * @tparam histosplit size of histogram local part for "scan" part of Radix Sort
 * @tparam transpose whether or not to perform transposition of key vector. This may improve cache usage on some plaforms
 * @tparam tileSize size of tile for transpose step
 * @tparam enableProfiling whether or not to enable commands profiling. Only kernel executions are profiled!
 */
template<
        int bits = 8,
        int totalBits = 32,

        typename DataType = unsigned int,
        typename IndexType = unsigned int,

        size_t groups = 128,
        size_t items = 8,

        bool computePermutation = true,  // Not used anymore

        size_t histosplit = 512,

        bool transpose = true,
        size_t tileSize = 32,

        bool enableProfiling = false
>
using RadixSort_Metal = RadixSortBase_Metal<
        bits, totalBits, DataType, IndexType, groups, items,
        computePermutation, histosplit, transpose, tileSize, enableProfiling
>;

// sample Radix Sort configuration
using SimpleRadixSort64bit_Metal = RadixSort_Metal<8, 64, uint64_t, uint32_t, 128, 4, true, 256, false, 32, true>;
using SimpleRadixSort32bit_Metal = RadixSort_Metal<8, 32, uint32_t, uint32_t, 128, 4, true, 256, false, 32, true>;

#endif  // OCLRadixSort_Metal_h
