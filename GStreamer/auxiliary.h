//
//  auxiliary.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/23/24.
//

#ifndef auxiliary_h
#define auxiliary_h

#include <metal_stdlib>

#include "config.h"
using namespace metal;


inline float3 transformPoint4x3(float3 p, matrix_float4x4 matrix)
{
    float3 transformed = {
        matrix.columns[0].x * p.x + matrix.columns[1].x * p.y + matrix.columns[2].x * p.z + matrix.columns[3].x,
        matrix.columns[0].y * p.x + matrix.columns[1].y * p.y + matrix.columns[2].y * p.z + matrix.columns[3].y,
        matrix.columns[0].z * p.x + matrix.columns[1].z * p.y + matrix.columns[2].z * p.z + matrix.columns[3].z,
    };
    return transformed;
}

inline float4 transformPoint4x4(float3 p, matrix_float4x4 matrix)
{
    float4 transformed = {
        matrix.columns[0].x * p.x + matrix.columns[1].x * p.y + matrix.columns[2].x * p.z + matrix.columns[3].x,
        matrix.columns[0].y * p.x + matrix.columns[1].y * p.y + matrix.columns[2].y * p.z + matrix.columns[3].y,
        matrix.columns[0].z * p.x + matrix.columns[1].z * p.y + matrix.columns[2].z * p.z + matrix.columns[3].z,
        matrix.columns[0].w * p.x + matrix.columns[1].w * p.y + matrix.columns[2].w * p.z + matrix.columns[3].w,
    };
    return transformed;
}

inline float3 transformVec4x3(float3 p, matrix_float4x4 matrix)
{
    float3 transformed = {
        matrix.columns[0].x * p.x + matrix.columns[1].x * p.y + matrix.columns[2].x * p.z,
        matrix.columns[0].y * p.x + matrix.columns[1].y * p.y + matrix.columns[2].y * p.z,
        matrix.columns[0].z * p.x + matrix.columns[1].z * p.y + matrix.columns[2].z * p.z,
    };
    return transformed;
}

inline float3 transformVec4x3Transpose(float3 p, matrix_float4x4 matrix)
{
    float3 transformed = {
        matrix.columns[0].x * p.x + matrix.columns[0].y * p.y + matrix.columns[0].z * p.z,
        matrix.columns[1].x * p.x + matrix.columns[1].y * p.y + matrix.columns[1].z * p.z,
        matrix.columns[2].x * p.x + matrix.columns[2].y * p.y + matrix.columns[2].z * p.z,
    };
    return transformed;
}


inline bool in_frustum(int idx,
    float3 p_orig,
    matrix_float4x4 viewmatrix,
    matrix_float4x4 projmatrix,
    thread float3 &p_view)
{

    // Bring points to screen space
    float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
    float3 p_view_val = transformPoint4x3(p_orig, viewmatrix);
    p_view.x = p_view_val.x;
    p_view.y = p_view_val.y;
    p_view.z = p_view_val.z;


    if (p_view.z <= 0.2f)// || ((p_proj.x < -1.3 || p_proj.x > 1.3 || p_proj.y < -1.3 || p_proj.y > 1.3)))
    {
        return false;
    }
    return true;
}


inline float ndc2Pix(float v, int S)
{
    return ((v + 1.0) * S - 1.0) * 0.5;
}

inline float pix2ndc(float v, int S){
    return (v * 2.0f + 1.0f) / S - 1.0f;
}

inline half pix2ndc(half v, int S){
    return (v * 2.0h + 1.0h) / S - 1.0h;
}






inline void getRect(const float2 p, int max_radius, thread uint2 &rect_min, thread uint2 &rect_max, uint3 grid)
{
    
    rect_min = {
        static_cast<unsigned int>(min(static_cast<int>(grid.x), max((int)0, (int)((p.x - max_radius) / BLOCK_X)))),
        static_cast<unsigned int>(min(static_cast<int>(grid.y), max((int)0, (int)((p.y - max_radius) / BLOCK_Y))))
    };
    rect_max = {
        static_cast<unsigned int>(min(static_cast<int>(grid.x), max((int)0, (int)((p.x + max_radius + BLOCK_X - 1) / BLOCK_X)))),
        static_cast<unsigned int>(min(static_cast<int>(grid.y), max((int)0, (int)((p.y + max_radius + BLOCK_Y - 1) / BLOCK_Y))))
    };
}

inline float trbf_function(float x) {
    return exp(-1 * pow(x, 2));
}









#endif /* auxiliary_h */
