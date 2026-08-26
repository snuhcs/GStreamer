//
//  GrootDecoder.hpp
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//

#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

#import <simd/simd.h>

#include "CompressionCommons.h"

using namespace std;

class GrootDecoder{
    public:
        GrootDecoder(){}
        ~GrootDecoder(){}

        void run(int num_points, GrootParams header, uint8_t* obb_bytes, uint8_t* odb_bytes, int* odb_leaf_cnt, std::shared_ptr<float[]> out_xyz);


        private:
        simd_float3 getChildCenter(simd_float3 parentCenter, float sidelen, uint8_t idx);

        
};
