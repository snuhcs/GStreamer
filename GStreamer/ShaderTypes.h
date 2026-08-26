//
//  ShaderTypes.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/22/24.
//

#ifndef ShaderTypes_h
#define ShaderTypes_h

struct Vertex {
    vector_float3 position;
};

// Data constant across all threads, vertices, and fragments
typedef struct
{
    // Camera Uniforms
    matrix_float4x4 projmatrix;
    matrix_float4x4 viewmatrix;
    vector_float3 cam_pos;
    vector_float3 background_color;

    
    int num_points;
    int num_rendered;
    int degree;
    int max_sh_coeffs;
    int height;
    int width;
    float scale_modifier;
    float tan_fovx;
    float tan_fovy;
    float focal_x;
    float focal_y;
    vector_uint3 grid;
    
} Uniforms;


typedef struct
{
    // Camera Uniforms
    matrix_float4x4 projmatrix;
    matrix_float4x4 viewmatrix;
    matrix_float4x4 cam_invprojmatrix;
    matrix_float3x3 cam_invviewmatrix;
    vector_float3 cam_pos;
    vector_float3 background_color;

    float timestamp;
    int num_points;
    int num_rendered;
    int degree;
    int max_sh_coeffs;
    int height;
    int width;
    float scale_modifier;
    float tan_fovx;
    float tan_fovy;
    float focal_x;
    float focal_y;
    vector_uint3 grid;
    
} TemporalUniforms;



struct zItem {
    uint32_t index;
    uint32_t z;
};


#endif /* ShaderTypes_h */
