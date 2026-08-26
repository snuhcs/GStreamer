//
//  GrootDecoder.cpp
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//

#include "GrootDecoder.h"
#include <vector>

simd_float3 GrootDecoder::getChildCenter(simd_float3 parentCenter, float sidelen, uint8_t idx)
{
    float margin = sidelen / 4;
    simd_float3 childCenter = parentCenter;
    switch(idx)
    {
        case 0:
            childCenter[0] -= margin;
            childCenter[1] -= margin;
            childCenter[2] -= margin;
            break;
        case 1:
            childCenter[0] -= margin;
            childCenter[1] -= margin;
            childCenter[2] += margin;
            break;
        case 2:
            childCenter[0] -= margin;
            childCenter[1] += margin;
            childCenter[2] -= margin;
            break;
        case 3:
            childCenter[0] -= margin;
            childCenter[1] += margin;
            childCenter[2] += margin;
            break;
        case 4:
            childCenter[0] += margin;
            childCenter[1] -= margin;
            childCenter[2] -= margin;
            break;
        case 5:
            childCenter[0] += margin;
            childCenter[1] -= margin;
            childCenter[2] += margin;
            break;
        case 6:
            childCenter[0] += margin;
            childCenter[1] += margin;
            childCenter[2] -= margin;
            break;
        case 7:
            childCenter[0] += margin;
            childCenter[1] += margin;
            childCenter[2] += margin;
            break;
        default:

            break;

    }
    return childCenter;

}


// Function to decompress 3 bytes back into 8 bytes
std::vector<uint8_t> decompress3BytesTo8Bytes(const std::vector<uint8_t>& input) {
    if (input.size() != 3) {
        throw std::invalid_argument("Input must be exactly 3 bytes.");
    }

    std::vector<uint8_t> output(8, 0);

    for (int i = 0; i < 8; ++i) {
    int bit_position = i * 3;
    int idx = bit_position % 8;

    uint8_t value = 0;

    if( (bit_position % 8) < 6){
        value = input[ (bit_position / 8) ] << (bit_position % 8);
        value = value >> 5;
        }else{
        value = input[ (bit_position / 8) ] << (bit_position % 8);
        value = value >> 5;
        value |= input[(bit_position / 8) + 1] >> (8 -  (bit_position + 3) % 8);

        }



        output[i] = value;
    }

    return output;
}




void GrootDecoder::run(int num_points, GrootParams header, uint8_t* obb_bytes, uint8_t* odb_bytes, int* odb_leaf_cnt,std::shared_ptr<float[]>  out_xyz){
    std::vector<simd_float3> xyz(num_points);
    std::vector<simd_float3> next_xyz(num_points);

    xyz[0][0] = header.root_center[0];
    xyz[0][1] = header.root_center[1];
    xyz[0][2] = header.root_center[2];
    printf("root center: %f %f %f\n", header.root_center[0], header.root_center[1], header.root_center[1]);


    float curr_sidelen = header.root_side_length;
    int cnt_depth = 0;
    int cnt_bytes = 0;
    int cnt_xyz = 1;
    int curr_depth_nodes = 1;

    while(cnt_bytes < header.num_breadth_bytes - 1){
        int cnt_next_xyz = 0;
        for(int i = 0 ; i < cnt_xyz; i++){
            uint8_t curr_byte = obb_bytes[cnt_bytes + i];
            for(int k = 0 ; k < 8 ; k++){
                if(((curr_byte >> k) & 1) == 1){
                    simd_float3 child_center = getChildCenter(xyz[i], curr_sidelen, k);
                    next_xyz[cnt_next_xyz] = child_center;
                        cnt_next_xyz += 1;
                }
            }
        }

        cnt_bytes += cnt_xyz;
        cnt_xyz = cnt_next_xyz;
        for(int i = 0 ; i < cnt_next_xyz; i++){
            xyz[i] = next_xyz[i];
        }
        curr_sidelen = curr_sidelen / 2.0f;


    }



    assert(cnt_xyz == header.num_odb_start_nodes);
    
     int leaf_start_idx = 0;
    for(int i = 0 ; i < header.num_odb_start_nodes;i++){
        int curr_leaf_cnt = odb_leaf_cnt[i];
        for(int j = 0 ; j < curr_leaf_cnt ; j++){
            xyz[leaf_start_idx + j] = next_xyz[i];
        }
        leaf_start_idx += curr_leaf_cnt;

    }


    for(int i = 0; i < num_points ; i++){
        simd_float3 curr_xyz = xyz[i];
        std::vector<uint8_t> curr_odb_compressed;
            curr_odb_compressed.push_back(odb_bytes[3 * i]);
            curr_odb_compressed.push_back(odb_bytes[3 * i + 1]);
            curr_odb_compressed.push_back(odb_bytes[3 * i + 2]);
        std::vector<uint8_t> curr_odb = decompress3BytesTo8Bytes(curr_odb_compressed);
                    
        float odb_sidelen = curr_sidelen;
        for(int j = 0 ; j < curr_odb.size() ; j++){
            simd_float3 temp = getChildCenter(curr_xyz, odb_sidelen, curr_odb[j]);
            curr_xyz = temp;
            odb_sidelen = odb_sidelen/2.0;

        }
        out_xyz[3*i+0] = curr_xyz[0];
        out_xyz[3*i+1] = curr_xyz[1];
        out_xyz[3*i+2] = curr_xyz[2];
    }
}
