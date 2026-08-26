//
//  Shaders.metal
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/22/24.
//

#include <metal_stdlib>
#include <simd/simd.h>
#include "auxiliary.h"
#include "ShaderTypes.h"
using namespace metal;


#define MIN(a,b) a<b?a:b
#define MAX(a,b) a>b?a:b

// Spherical harmonics coefficients
constant float SH_C0 = 0.28209479177387814f;
constant float SH_C1 = 0.4886025119029199f;
constant float SH_C2[5] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f
};
constant float SH_C3[7] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f
};


void computeCov3D(float3 scale, float mod, float4 rot, device float* cov3D)
{
    // Create scaling matrix
    matrix_float3x3 S =  matrix_float3x3(1.0);
    S[0][0] = mod * scale.x;
    S[1][1] = mod * scale.y;
    S[2][2] = mod * scale.z;

    // Normalize quaternion to get valid rotation
    float4 q = rot;// / glm::length(rot);
    float r = q.x;
    float x = q.y;
    float y = q.z;
    float z = q.w;

    // Compute rotation matrix from quaternion
    matrix_float3x3 R = matrix_float3x3(
        1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
        2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
        2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
    );

    matrix_float3x3 M = S * R;

    // Compute 3D world covariance matrix Sigma
    matrix_float3x3 Sigma = transpose(M) * M;

    // Covariance is symmetric, only store upper right
    cov3D[0] = Sigma[0][0];
    cov3D[1] = Sigma[0][1];
    cov3D[2] = Sigma[0][2];
    cov3D[3] = Sigma[1][1];
    cov3D[4] = Sigma[1][2];
    cov3D[5] = Sigma[2][2];
}

// Forward version of 2D covariance matrix computation
float3 computeCov2D(float3 mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, device float* cov3D, matrix_float4x4 viewmatrix)
{
    // The following models the steps outlined by equations 29
    // and 31 in "EWA Splatting" (Zwicker et al., 2002).
    // Additionally considers aspect / scaling of viewport.
    // Transposes used to account for row-/column-major conventions.
    float3 t = transformPoint4x3(mean, viewmatrix);
    

    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;

    matrix_float3x3 J = matrix_float3x3(vector_float3(focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z)), vector_float3(0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z)), vector_float3(0, 0, 0));
    
    matrix_float3x3 W = matrix_float3x3(vector_float3(viewmatrix.columns[0].x, viewmatrix.columns[1].x, viewmatrix.columns[2].x),
                                        vector_float3(viewmatrix.columns[0].y, viewmatrix.columns[1].y, viewmatrix.columns[2].y),
                                        vector_float3(viewmatrix.columns[0].z, viewmatrix.columns[1].z, viewmatrix.columns[2].z));

    matrix_float3x3 T = W * J;


    matrix_float3x3 Vrk = matrix_float3x3(
        cov3D[0], cov3D[1], cov3D[2],
        cov3D[1], cov3D[3], cov3D[4],
        cov3D[2], cov3D[4], cov3D[5]);

    matrix_float3x3 cov = transpose(T) * transpose(Vrk) * T;


    // Apply low-pass filter: every Gaussian should be at least
    // one pixel wide/high. Discard 3rd row and column.
    cov[0][0] += 0.3f;
    cov[1][1] += 0.3f;
    return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
    // glm::transpose(T)[1][0] not the same
}



// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
float3 computeColorFromSH(int idx, int deg, int max_coeffs, float3 means, float3 campos, device float* shs, device char* clamped)
{
    // The implementation is loosely based on code for
    // "Differentiable Point-Based Radiance Fields for
    // Efficient View Synthesis" by Zhang et al. (2022)
    float3 pos = means;
    float3 dir = pos - campos;
    dir = dir / length(dir);
    
    float3 p_sh[SH_DEGREE];
    for(int i= 0 ; i < SH_DEGREE ; i++){
        p_sh[i] = float3(shs[3*i], shs[3*i+1], shs[3*i+2]);
    }
    
    float3 result = SH_C0 * p_sh[0];

    if (deg > 0)
    {
        float x = dir.x;
        float y = dir.y;
        float z = dir.z;
        result = result - SH_C1 * y * p_sh[1] + SH_C1 * z * p_sh[2] - SH_C1 * x * p_sh[3];

        if (deg > 1)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                SH_C2[0] * xy * p_sh[4] +
                SH_C2[1] * yz * p_sh[5] +
                SH_C2[2] * (2.0f * zz - xx - yy) * p_sh[6] +
                SH_C2[3] * xz * p_sh[7] +
                SH_C2[4] * (xx - yy) * p_sh[8];

            if (deg > 2)
            {
                result = result +
                    SH_C3[0] * y * (3.0f * xx - yy) * p_sh[9] +
                    SH_C3[1] * xy * z * p_sh[10] +
                    SH_C3[2] * y * (4.0f * zz - xx - yy) * p_sh[11] +
                    SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * p_sh[12] +
                    SH_C3[4] * x * (4.0f * zz - xx - yy) * p_sh[13] +
                    SH_C3[5] * z * (xx - yy) * p_sh[14] +
                    SH_C3[6] * x * (xx - 3.0f * yy) * p_sh[15];
            }
        }
    }
    result += 0.5f;


    
    // RGB colors are clamped to positive values. If values are
    // clamped, we need to keep track of this for the backward pass.
    clamped[4 * idx + 0] = (result.x < 0);
    clamped[4 * idx + 1] = (result.y < 0);
    clamped[4 * idx + 2] = (result.z < 0);

    return max(result, 0.0f);
}






kernel void preprocess_device(device float *means3D [[ buffer(0) ]],
                              device float *scales [[ buffer(1) ]],
                              device float *rotations [[ buffer(2) ]],
                              device float *opacities [[ buffer(3) ]],
                              device float *shs [[ buffer(4) ]],
                              device char *clamped [[ buffer(5) ]], // out
                              device float *radii [[ buffer(6) ]], // out
                              device float *means2D [[ buffer(7) ]], // out
                              device uint32_t *depths [[ buffer(8) ]],  // out
                              device float *cov3D [[ buffer(9)]], // out
                              device float *rgb [[ buffer(10) ]], // out
                              device float *conic_opacity [[ buffer(11) ]], // out
                              device uint32_t *tiles_touched [[ buffer(12) ]], // out
                              device uint32_t *out_rect_min [[ buffer(13) ]],
                              device uint32_t *out_rect_max [[ buffer(14) ]],
                              device Uniforms *uniforms [[ buffer(15) ]],
                              
                              uint3 position [[thread_position_in_grid]]){
    
    
    int idx = position.x;
    
    if (idx > uniforms->num_points) return;
  
    
    radii[idx] = 0;
    tiles_touched[idx] = 0.0f;
    
    
    float3 p_orig = float3(means3D[3*idx + 0], means3D[3*idx + 1], means3D[3*idx + 2]);
    
    
    float3 p_view;
    if (!in_frustum(idx, p_orig, uniforms->viewmatrix, uniforms->projmatrix, p_view))
        return;
   
  
    
    // Transform point by projecting
    float4 p_hom = transformPoint4x4(p_orig, uniforms->projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
    
    // If 3D covariance matrix is precomputed, use it, otherwise compute
    // from scaling and rotation parameters.
    float3 p_scales = float3(scales[3*idx], scales[3*idx+1],scales[3*idx+2]);
    float4 p_rotations = float4(rotations[4*idx], rotations[4*idx+1], rotations[4*idx+2], rotations[4*idx+3]);
    
    device float* p_cov3D = cov3D + idx * 6;
    computeCov3D(p_scales, uniforms->scale_modifier, p_rotations, p_cov3D);
   
    
    // Compute 2D screen-space covariance matrix
    float3 cov = computeCov2D(p_orig, uniforms->focal_x, uniforms->focal_y, uniforms->tan_fovx, uniforms->tan_fovy, p_cov3D, uniforms->viewmatrix);


    // Invert covariance (EWA algorithm)
    float det = (cov.x * cov.z - cov.y * cov.y);
    if (det == 0.0f)
        return;
    
    

    float det_inv = 1.f / det;
    float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };
    
    
    // Compute extent in screen space (by finding eigenvalues of
    // 2D covariance matrix). Use extent to compute a bounding rectangle
    // of screen-space tiles that this Gaussian overlaps with. Quit if
    // rectangle covers 0 tiles.
    float mid = 0.5f * (cov.x + cov.z);
    float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
    float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
    float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
    float2 point_image = { ndc2Pix(p_proj.x, uniforms->width), ndc2Pix(p_proj.y, uniforms->height) };
    uint2 rect_min, rect_max;
    getRect(point_image, my_radius, rect_min, rect_max, uniforms->grid);
    out_rect_min[2*idx+ 0] = rect_min.x;
    out_rect_min[2*idx + 1] = rect_min.y;
    
    out_rect_max[2*idx + 0] = rect_max.x;
    out_rect_max[2*idx+ 1] = rect_max.y;
    

    if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
        return;
    
   
    
    // If colors have been precomputed, use them, otherwise convert
    // spherical harmonics coefficients to RGB color.
    float3 result = computeColorFromSH(idx, DEGREE, SH_DEGREE, p_orig, uniforms->cam_pos, shs + 3 * SH_DEGREE * idx, clamped);
    rgb[idx * CHANNELS + 0] = result.x;
    rgb[idx * CHANNELS + 1] = result.y;
    rgb[idx * CHANNELS + 2] = result.z;

    // Store some useful helper data for the next steps.
    
    depths[idx] = as_type<uint32_t>(p_view.z);
    radii[idx] = my_radius;

    means2D[2*idx+0] = point_image.x;
    means2D[2*idx+1] = point_image.y;
    // Inverse 2D covariance and opacity neatly pack into one float4
    conic_opacity[4*idx+0] = conic.x;
    conic_opacity[4*idx+1] = conic.y;
    conic_opacity[4*idx+2] = conic.z;
    conic_opacity[4*idx+3] = opacities[idx];
    tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
    


      

    
}

kernel void duplicate_keys_device(device float *means2D [[ buffer(0) ]],
                              device uint32_t *depths [[ buffer(1) ]],
                              device uint32_t *offsets [[ buffer(2) ]],
                              device uint64_t *gaussian_keys_unsorted [[ buffer(3) ]], // out
                              device uint32_t *gaussian_values_unsorted [[ buffer(4) ]], // out
                              device float *radii [[ buffer(5) ]],
                                  device Uniforms *uniforms  [[ buffer(6) ]],
                              uint3 position [[thread_position_in_grid]]){
    
    
    int idx = position.x;
    if (idx > uniforms->num_points) return;
   

    
    // Generate no key/value pair for invisible Gaussians
    if (radii[idx] > 0)
    {
            // Find this Gaussian's offset in buffer for writing keys/values.
        uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
       
            uint2 rect_min, rect_max;
        
            float2 point_image = { means2D[2*idx], means2D[2*idx+1]};

            getRect(point_image, radii[idx], rect_min, rect_max, uniforms->grid);


            // For each tile that the bounding rect overlaps, emit a
            // key/value pair. The key is |  tile ID  |      depth      |,
            // and the value is the ID of the Gaussian. Sorting the values
            // with this key yields Gaussian IDs in a list, such that they
            // are first sorted by tile and then by depth.
            for (uint y = rect_min.y; y < rect_max.y; y++)
            {
                for (uint x = rect_min.x; x < rect_max.x; x++)
                {
                    uint64_t key = y * uniforms->grid.x + x;
                    key <<= 32;
                    key |= depths[idx];
                    gaussian_keys_unsorted[off] = key;
                    gaussian_values_unsorted[off] = idx;
                    off++;
                }
            }
    }
}

kernel void identify_tile_device(device uint64_t *point_list_keys [[ buffer(0) ]],
                              device uint32_t *ranges [[ buffer(1) ]], // out
                              device Uniforms* uniforms [[ buffer(2) ]],
                              uint3 position [[thread_position_in_grid]]){
    
    
    int idx = position.x;
    int L = uniforms->num_rendered;
    if (idx > L) return;
    
    uint64_t key = point_list_keys[idx] >> 32;
    uint32_t currtile = (uint32_t)(key);
    
    if (idx == 0)
        ranges[2*currtile] = 0;
    else
    {
        uint32_t prevtile = (uint32_t)(point_list_keys[idx - 1] >> 32);
        if (currtile != prevtile)
        {
                ranges[2*prevtile+1] = idx;
                ranges[2*currtile] = idx;
        }
    }
    if (idx == L - 1)
        ranges[2*currtile+1] = L;
    

}


kernel void render_device(device uint32_t* ranges [[ buffer(0) ]],
                   device uint32_t* point_values_list [[ buffer(1)  ]],
                   device float* means2D [[ buffer(2)  ]],
                   device float* rgb [[ buffer(3) ]],
                   device float* conic_opacity [[ buffer(4) ]],
                   device float* final_T [[ buffer(5) ]],
                   device uint32_t* n_contrib [[ buffer(6) ]],
                   device uint8_t* out_color [[ buffer(7) ]],
                   device Uniforms* uniforms [[ buffer(8) ]],
                   uint3 local_index [[ thread_position_in_threadgroup ]],
                   uint3 group_index [[ threadgroup_position_in_grid ]],
                   uint3 group_size [[ threadgroups_per_grid ]])
                   
{

    uint W = (uint) uniforms->width;
    uint H = (uint) uniforms->height;
    auto block = group_index;
    uint32_t horizontal_blocks =  uniforms->grid.x;
    uint2 pix_min = { block.x * BLOCK_X , block.y * BLOCK_Y};
    uint2 pix_max = { MIN(pix_min.x + BLOCK_X, W), MIN(pix_min.y + BLOCK_Y, H)};
    uint2 pix = { pix_min.x + local_index.x, pix_min.y + local_index.y};
    uint32_t pix_id = W * pix.y + pix.x;
    float2 pixf = { (float)pix.x, (float)pix.y };
    

    // Check if this thread is associated with a valid pixel or outside.
    bool inside = pix.x < W && pix.y < H;
    // Done threads can help with fetching, but don't rasterize
    bool done = !inside;

    // Load start/end range of IDs to process in bit sorted list.
    uint32_t idx = block.y * horizontal_blocks + block.x;
    uint2 range = {ranges[2*idx], ranges[2*idx+1]};
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;
    

    
    // Allocate storage for batches of collectively fetched data.
    threadgroup int collected_id[BLOCK_SIZE];
    threadgroup float2 collected_xy[BLOCK_SIZE];
    threadgroup float4 collected_conic_opacity[BLOCK_SIZE];

    // Initialize helper variables
    float T = 1.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float C[CHANNELS] = { 0 };

    int thread_rank = local_index.y * BLOCK_X + local_index.x;
    
    
    // Iterate over batches until all done or range is complete
    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        // End if entire block votes that it is done rasterizing
        //int num_done = __syncthreads_count(done);
        //if (num_done == BLOCK_SIZE)
        //    break;

        // Collectively fetch per-Gaussian data from global to shared
        int progress = i * BLOCK_SIZE + thread_rank;
        if (range.x + progress < range.y)
        {
            int coll_id = point_values_list[range.x + progress];
            collected_id[thread_rank] = coll_id;
            collected_xy[thread_rank] = float2(means2D[2*coll_id], means2D[2*coll_id+1]);
            collected_conic_opacity[thread_rank] = float4(conic_opacity[4*coll_id], conic_opacity[4*coll_id+1], conic_opacity[4*coll_id+2], conic_opacity[4*coll_id+3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        
    

        // Iterate over current batch
        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
        {
            // Keep track of current position in range
            contributor++;

            // Resample using conic matrix (cf. "Surface
            // Splatting" by Zwicker et al., 2001)
            float2 xy = collected_xy[j];
            float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            float4 con_o = collected_conic_opacity[j];
            float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f)
                continue;

            // Eq. (2) from 3D Gaussian splatting paper.
            // Obtain alpha by multiplying with Gaussian opacity
            // and its exponential falloff from mean.
            // Avoid numerical instabilities (see paper appendix).
            float alpha = min(0.99f, con_o.w * exp(power));
            if (alpha < 1.0f / 255.0f)
                continue;
            float test_T = T * (1 - alpha);
            if (test_T < 0.0001f)
            {
                done = true;
                continue;
            }

            // Eq. (3) from 3D Gaussian splatting paper.
            for (int ch = 0; ch < CHANNELS; ch++)
                C[ch] += rgb[collected_id[j] * CHANNELS + ch] * alpha * T;

            T = test_T;

            // Keep track of last range entry to update this
            // pixel.
            last_contributor = contributor;
        }
        
        
        threadgroup_barrier(mem_flags::mem_threadgroup);

    }

    
    // All threads that treat valid pixel write out their final
    // rendering data to the frame and auxiliary buffers.
    if (inside)
    {
        final_T[pix_id] = T;
        n_contrib[pix_id] = last_contributor;
        for (int ch = 0; ch < CHANNELS; ch++){
            float val = C[ch] + T * uniforms->background_color[ch];
            out_color[4*pix_id + ch] = (uint8_t)(fmin(1.0, val) * 255.0);
            //out_color[ch * H * W + pix_id] =  C[ch] + T * params->background_color[ch];
        }
        
        out_color[4*pix_id + 3] = 255;
    }

    
    //threadgroup_barrier(mem_flags::mem_threadgroup)
}





struct VertexOut {
    float4 position [[position]];
    float2 pix_pos;
    float2 means2d [[flat]];
    float4 conic_opacity [[flat]];
    float3 rgb [[flat]];
    float depths [[flat]];
};




vertex VertexOut vertexShader(const device Vertex *vertexArray [[buffer(0)]],
                              const device float *means2d [[buffer(1)]],
                              const device float *conic_opacity [[buffer(2)]],
                              const device float *rgb [[buffer(3)]],
                              const device zItem *depths_index [[buffer(4)]],
                              const device uint32_t *rect_min [[buffer(5)]],
                              const device uint32_t *rect_max [[buffer(6)]],
                             // const device uint32_t *sorted_index [[buffer(7)]],
                              const device Uniforms *uniforms [[buffer(7)]],
                              unsigned int vid [[vertex_id]],
                              unsigned int iid [[instance_id]]) {
    
    uint32_t idx = depths_index[iid].index;
    float3 quadVertex = vertexArray[vid].position;
    
    VertexOut output;
    output.means2d = float2(means2d[2*idx], means2d[2*idx+1]);
    output.conic_opacity = float4(conic_opacity[4*idx], conic_opacity[4*idx+1], conic_opacity[4*idx+2], conic_opacity[4*idx+3]);
    output.rgb = float3(rgb[3*idx], rgb[3*idx+1], rgb[3*idx+2]);
    output.depths = depths_index[iid].z;
    
    
    uint32_t rect_min_x = rect_min[2*idx+0];
    uint32_t rect_min_y = rect_min[2*idx+1];
    
    uint32_t rect_max_x = rect_max[2*idx+0];
    uint32_t rect_max_y = rect_max[2*idx+1];
    
    uint32_t rect_center_x = 16 * rect_min_x + 8 * (rect_max_x - rect_min_x);
    uint32_t rect_center_y = 16 * rect_min_y + 8 * (rect_max_y - rect_min_y);
    
    uint32_t half_width = 8 * (rect_max_x - rect_min_x);
    uint32_t half_height = 8 * (rect_max_y - rect_min_y);
    
    output.pix_pos = float2(rect_center_x + quadVertex.x * half_width, rect_center_y + quadVertex.y * half_height);
    float pos_x = 2.0 / uniforms->width * output.pix_pos.x - 1.0f ;
    float pos_y = - 2.0 / uniforms->height * output.pix_pos.y + 1.0f ;
    output.position = float4(pos_x, pos_y, 0.0, 1.0 );
  
    
    return output;
}

fragment float4 fragmentShader(VertexOut input [[stage_in]]) {

    float4 conic = input.conic_opacity;
    float2 pix_pos = input.pix_pos;
    float3 rgb = input.rgb;
    float2 xy = input.means2d;
    
    float2 d = float2(xy.x - pix_pos.x, xy.y - pix_pos.y);
    float power = -0.5f * (conic.x * d.x * d.x + conic.z * d.y * d.y) - conic.y * d.x * d.y;
    if (power > 0.0f) discard_fragment();
    
    float alpha = fmin(0.99f, conic.w * exp(power));
    
    if(alpha < 1.0f / 255.0f) discard_fragment();
    
    float4 color = float4(rgb * alpha, alpha);
    return color;
}

kernel void bitonic_sort_device(device zItem *zBuffer [[buffer(0)]],
                        constant uint &k [[buffer(1)]],
                        constant uint &j [[buffer(2)]],
                        constant uint &logJ [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    uint l = i ^ j;
    bool dir = (i & k) == 0;
    bool swap = (l > i) && (dir && zBuffer[i].z > zBuffer[l].z || !dir && (zBuffer[i].z < zBuffer[l].z));
    if (swap) {
        zItem t = zBuffer[i];
        zBuffer[i] = zBuffer[l];
        zBuffer[l] = t;
    }
}

kernel void bitonic_sort_threadgroup_device(device zItem *zBuffer [[buffer(0)]],
                        constant uint &k [[buffer(1)]],
                        constant uint &jStart [[buffer(2)]],
                        threadgroup zItem *localZBuffer [[threadgroup(0)]],
                        uint i [[thread_position_in_grid]],
                        uint threadGroupId [[threadgroup_position_in_grid]],
                        uint threadGroupSize [[threads_per_threadgroup]],
                        uint iLoc [[thread_position_in_threadgroup]]) {
    localZBuffer[iLoc] = zBuffer[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool dir = (i & k) == 0;
    for (uint j = jStart; j > 0; j >>= 1) {
        uint l = i ^ j;
        uint lLoc = l & (threadGroupSize - 1);
        if ((l > i) && (dir && localZBuffer[iLoc].z > localZBuffer[lLoc].z || !dir && (localZBuffer[iLoc].z < localZBuffer[lLoc].z))) {
            zItem t = localZBuffer[iLoc];
            localZBuffer[iLoc] = localZBuffer[lLoc];
            localZBuffer[lLoc] = t;
        }
        threadgroup_barrier(mem_flags::mem_none);
    }
    zBuffer[i] = localZBuffer[iLoc];
}




kernel void temporal_preprocess_device(device float *means3D [[ buffer(0) ]],
                                       device float *rotations [[ buffer(1) ]],
                                       device float *opacities [[ buffer(2) ]],
                                       device float *features [[ buffer(3) ]],
                                       device float *trbf_centers [[ buffer(4) ]],
                                       device float *trbf_scales [[ buffer(5) ]],
                                       device float *omegas [[ buffer(6) ]],
                                       device float *motions [[ buffer(7) ]],
                                       device float *output_means3D [[ buffer (8)]],
                                       device float *output_rotations [[ buffer(9) ]],
                                       device float *output_opacities [[ buffer(10) ]],
                                       device float *output_features [[ buffer(11) ]],
                                       device TemporalUniforms *uniforms [[ buffer(12) ]],
                                       uint3 position [[thread_position_in_grid]])
{
    
    int idx = position.x;
    if (idx > uniforms->num_points) return;
    
    float trbf_center = trbf_centers[idx];
    float trbf_scale = trbf_scales[idx];
    float opacity = opacities[idx];
   
    float trbf_distance_offset = uniforms->timestamp - trbf_center;
    float trbf_distance = trbf_distance_offset / exp(trbf_scale);
    
    //TBD: define trbffunction
    float trbf_output = trbf_function(trbf_distance);
    opacity = opacity * trbf_output;  // - 0.5
    output_opacities[idx] = opacity;
    
    float delta_t = trbf_distance_offset; // detach in python codes

    for (int i = 0; i < 3; i++) {
        output_means3D[3 * idx + i] = means3D[3*idx + i] + motions[9 * idx + i] * delta_t +
                                motions[9 * idx + 3 + i] * delta_t * delta_t +
                                motions[9 * idx + 6 + i] * delta_t * delta_t * delta_t;
    }
    
    // get_rotation computation
    for (int i = 0; i < 4; i++) {
        output_rotations[4 * idx + i] = rotations[4*idx+i] + delta_t * omegas[4 * idx + i] ;
   }
    
    
    // get_features(feautre concatenation)
    for (int i = 0; i < 6; i++) {
        output_features[9 * idx + i] = features[9 * idx + i];  // Copying direct values from features_dc
    }
    for (int i = 0; i < 3; i++) {
        output_features[9 * idx + 6 + i] = delta_t * features[9 * idx + 6 + i];  // Appending delta_t scaled features_t
    }
    
    
}

kernel void temporal_preprocess_device_half(device float *means3D [[ buffer(0) ]],
                                       device float *rotations [[ buffer(1) ]],
                                       device float *opacities [[ buffer(2) ]],
                                       device float *features [[ buffer(3) ]],
                                       device float *trbf_centers [[ buffer(4) ]],
                                       device float *trbf_scales [[ buffer(5) ]],
                                       device float *omegas [[ buffer(6) ]],
                                       device float *motions [[ buffer(7) ]],
                                       device float *output_means3D [[ buffer (8)]],
                                       device float *output_rotations [[ buffer(9) ]],
                                       device half *output_opacities [[ buffer(10) ]],
                                       device half *output_features [[ buffer(11) ]],
                                       device TemporalUniforms *uniforms [[ buffer(12) ]],
                                       uint3 position [[thread_position_in_grid]])
{
    
    int idx = position.x;
    if (idx > uniforms->num_points) return;
    
    float trbf_center = trbf_centers[idx];
    float trbf_scale = trbf_scales[idx];
    float opacity = float(opacities[idx]);
   
    float trbf_distance_offset = uniforms->timestamp - trbf_center;
    float trbf_distance = trbf_distance_offset / exp(trbf_scale);
    
    //TBD: define trbffunction
    float trbf_output = trbf_function(trbf_distance);
    opacity = opacity * trbf_output;  // - 0.5
    output_opacities[idx] = opacity;
    
    float delta_t = trbf_distance_offset; // detach in python codes

    for (int i = 0; i < 3; i++) {
        output_means3D[3 * idx + i] = means3D[3*idx + i] + motions[9 * idx + i] * delta_t +
                                motions[9 * idx + 3 + i] * delta_t * delta_t +
                                motions[9 * idx + 6 + i] * delta_t * delta_t * delta_t;
    }
    
    // get_rotation computation
    for (int i = 0; i < 4; i++) {
        output_rotations[4 * idx + i] = rotations[4*idx+i] + delta_t * omegas[4 * idx + i] ;
   }
    
    
    // get_features(feautre concatenation)
    for (int i = 0; i < 6; i++) {
        output_features[9 * idx + i] = half(features[9 * idx + i]);  // Copying direct values from features_dc
    }
    for (int i = 0; i < 3; i++) {
        output_features[9 * idx + 6 + i] = half(delta_t * features[9 * idx + 6 + i]);  // Appending delta_t scaled features_t
    }
    
    
}

kernel void spacetime_preprocess_device(device float *scales [[ buffer(0) ]],
                              device float *means3D [[ buffer(1) ]],
                              device float *rotations [[ buffer(2) ]],
                              device float *opacities [[ buffer(3) ]], // in out
                              device float *radii [[ buffer(4) ]], // out
                              device float *means2D [[ buffer(5) ]], // out
                              device uint32_t *depths [[ buffer(6) ]],  // out
                              device float *cov3D [[ buffer(7)]], // out
                              device float *conic [[ buffer(8) ]], // out
                              device uint32_t *tiles_touched [[ buffer(9) ]], // out
                              device uint32_t *out_rect_min [[ buffer(10) ]],
                              device uint32_t *out_rect_max [[ buffer(11) ]],
                              device TemporalUniforms *uniforms [[ buffer(12) ]],
                              uint3 position [[thread_position_in_grid]]){
    
    
    int idx = position.x;
    
    if (idx > uniforms->num_points) return;
  
    
    
    float3 p_orig = float3(means3D[3*idx + 0], means3D[3*idx + 1], means3D[3*idx + 2]);
    
    
    float3 p_view;
    if (!in_frustum(idx, p_orig, uniforms->viewmatrix, uniforms->projmatrix, p_view))
        return;
   
  
    
    // Transform point by projecting
    float4 p_hom = transformPoint4x4(p_orig, uniforms->projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
    
    // If 3D covariance matrix is precomputed, use it, otherwise compute
    // from scaling and rotation parameters.
    float3 p_scales = float3(scales[3*idx], scales[3*idx+1],scales[3*idx+2]);
    float4 p_rotations = float4(rotations[4*idx], rotations[4*idx+1], rotations[4*idx+2], rotations[4*idx+3]);
    
    
    float rot_len = length(p_rotations);
    if(rot_len > 0.0){
        p_rotations = p_rotations / rot_len;
    }
    
    
    
    
    
    device float* p_cov3D = cov3D + idx * 6;
    
    computeCov3D(p_scales, uniforms->scale_modifier, p_rotations, p_cov3D);
    
   
    // Compute 2D screen-space covariance matrix
    float3 cov = computeCov2D(p_orig, uniforms->focal_x, uniforms->focal_y, uniforms->tan_fovx, uniforms->tan_fovy, p_cov3D, uniforms->viewmatrix);


    // Invert covariance (EWA algorithm)
    float det = (cov.x * cov.z - cov.y * cov.y);
    if (det == 0.0f)
        return;
    
    

    float det_inv = 1.f / det;
    float3 conic_val = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };
    
    
    // Compute extent in screen space (by finding eigenvalues of
    // 2D covariance matrix). Use extent to compute a bounding rectangle
    // of screen-space tiles that this Gaussian overlaps with. Quit if
    // rectangle covers 0 tiles.
    float mid = 0.5f * (cov.x + cov.z);
    float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
    float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
    float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
    float2 point_image = { ndc2Pix(p_proj.x, uniforms->width), ndc2Pix(p_proj.y, uniforms->height) };
    uint2 rect_min, rect_max;
    getRect(point_image, my_radius, rect_min, rect_max, uniforms->grid);
    out_rect_min[2*idx+ 0] = rect_min.x;
    out_rect_min[2*idx + 1] = rect_min.y;
    
    out_rect_max[2*idx + 0] = rect_max.x;
    out_rect_max[2*idx+ 1] = rect_max.y;

    if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
        return;

    // Store some useful helper data for the next steps.
    
    depths[idx] = as_type<uint32_t>(p_view.z);
    radii[idx] = my_radius;

    means2D[2*idx+0] = point_image.x;
    means2D[2*idx+1] = point_image.y;
    // Inverse 2D covariance and opacity neatly pack into one float4
    conic[3*idx+0] = conic_val.x;
    conic[3*idx+1] = conic_val.y;
    conic[3*idx+2] = conic_val.z;
    tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

kernel void spacetime_preprocess_device_half(device float *scales [[ buffer(0) ]],
                              device float *means3D [[ buffer(1) ]],
                              device float *rotations [[ buffer(2) ]],
                              device half *opacities [[ buffer(3) ]], // in out
                              device float *radii [[ buffer(4) ]], // out
                              device half *means2D [[ buffer(5) ]], // out
                              device uint32_t *depths [[ buffer(6) ]],  // out
                              device float *cov3D [[ buffer(7)]], // out
                              device half *conic [[ buffer(8) ]], // out
                              device uint32_t *tiles_touched [[ buffer(9) ]], // out
                              device uint32_t *out_rect_min [[ buffer(10) ]],
                              device uint32_t *out_rect_max [[ buffer(11) ]],
                              device TemporalUniforms *uniforms [[ buffer(12) ]],
                              uint3 position [[thread_position_in_grid]]){
    
    
    int idx = position.x;
    
    if (idx > uniforms->num_points) return;
  
    
    
    float3 p_orig = float3(means3D[3*idx + 0], means3D[3*idx + 1], means3D[3*idx + 2]);
    
    
    float3 p_view;
    if (!in_frustum(idx, p_orig, uniforms->viewmatrix, uniforms->projmatrix, p_view))
        return;
   
  
    
    // Transform point by projecting
    float4 p_hom = transformPoint4x4(p_orig, uniforms->projmatrix);
    float p_w = 1.0f / (p_hom.w + 0.0000001f);
    float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
    
    // If 3D covariance matrix is precomputed, use it, otherwise compute
    // from scaling and rotation parameters.
    float3 p_scales = float3(scales[3*idx], scales[3*idx+1],scales[3*idx+2]);
    float4 p_rotations = float4(rotations[4*idx], rotations[4*idx+1], rotations[4*idx+2], rotations[4*idx+3]);
    
    
    float rot_len = length(p_rotations);
    if(rot_len > 0.0){
        p_rotations = p_rotations / rot_len;
    }
    
    
    
    
    
    device float* p_cov3D = cov3D + idx * 6;
    
    computeCov3D(p_scales, uniforms->scale_modifier, p_rotations, p_cov3D);
    
   
    // Compute 2D screen-space covariance matrix
    float3 cov = computeCov2D(p_orig, uniforms->focal_x, uniforms->focal_y, uniforms->tan_fovx, uniforms->tan_fovy, p_cov3D, uniforms->viewmatrix);


    // Invert covariance (EWA algorithm)
    float det = (cov.x * cov.z - cov.y * cov.y);
    if (det == 0.0f)
        return;
    
    

    float det_inv = 1.f / det;
    half3 conic_val = { half(cov.z * det_inv), -half(cov.y * det_inv), half(cov.x * det_inv) };
    
    
    // Compute extent in screen space (by finding eigenvalues of
    // 2D covariance matrix). Use extent to compute a bounding rectangle
    // of screen-space tiles that this Gaussian overlaps with. Quit if
    // rectangle covers 0 tiles.
    float mid = 0.5f * (cov.x + cov.z);
    float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
    float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
    float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
    float2 point_image = { ndc2Pix(p_proj.x, uniforms->width), ndc2Pix(p_proj.y, uniforms->height) };
    uint2 rect_min, rect_max;
    getRect(point_image, my_radius, rect_min, rect_max, uniforms->grid);
    out_rect_min[2*idx+ 0] = rect_min.x;
    out_rect_min[2*idx + 1] = rect_min.y;
    
    out_rect_max[2*idx + 0] = rect_max.x;
    out_rect_max[2*idx+ 1] = rect_max.y;

    if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
        return;

    // Store some useful helper data for the next steps.
    
    depths[idx] = as_type<uint32_t>(p_view.z);
    radii[idx] = my_radius;

    means2D[2*idx+0] = half(point_image.x);
    means2D[2*idx+1] = half(point_image.y);
    // Inverse 2D covariance and opacity neatly pack into one float4
    conic[3*idx+0] = conic_val.x;
    conic[3*idx+1] = conic_val.y;
    conic[3*idx+2] = conic_val.z;
    tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}


kernel void spacetime_duplicate_keys_device(device float *means2D [[ buffer(0) ]],
                              device uint32_t *depths [[ buffer(1) ]],
                              device uint32_t *offsets [[ buffer(2) ]],
                              device uint64_t *gaussian_keys_unsorted [[ buffer(3) ]], // out
                              device uint32_t *gaussian_values_unsorted [[ buffer(4) ]], // out
                              device float *radii [[ buffer(5) ]],
                                  device TemporalUniforms *uniforms  [[ buffer(6) ]],
                              uint3 position [[thread_position_in_grid]]){
    
    
    int idx = position.x;
    if (idx > uniforms->num_points) return;
   

    
    // Generate no key/value pair for invisible Gaussians
    if (radii[idx] > 0)
    {
            // Find this Gaussian's offset in buffer for writing keys/values.
        uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
       
            uint2 rect_min, rect_max;
        
            float2 point_image = { means2D[2*idx], means2D[2*idx+1]};

            getRect(point_image, radii[idx], rect_min, rect_max, uniforms->grid);


            // For each tile that the bounding rect overlaps, emit a
            // key/value pair. The key is |  tile ID  |      depth      |,
            // and the value is the ID of the Gaussian. Sorting the values
            // with this key yields Gaussian IDs in a list, such that they
            // are first sorted by tile and then by depth.
            for (uint y = rect_min.y; y < rect_max.y; y++)
            {
                for (uint x = rect_min.x; x < rect_max.x; x++)
                {
                    uint64_t key = y * uniforms->grid.x + x;
                    key <<= 32;
                    key |= depths[idx];
                    gaussian_keys_unsorted[off] = key;
                    gaussian_values_unsorted[off] = idx;
                    off++;
                }
            }
    }
}



kernel void spacetime_identify_tile_device(device uint64_t *point_list_keys [[ buffer(0) ]],
                              device uint32_t *ranges [[ buffer(1) ]], // out
                              device TemporalUniforms* uniforms [[ buffer(2) ]],
                              uint3 position [[thread_position_in_grid]]){
    
    
    int idx = position.x;
    int L = uniforms->num_rendered;
    if (idx > L) return;
    
    uint64_t key = point_list_keys[idx] >> 32;
    uint32_t currtile = (uint32_t)(key);
    
    if (idx == 0)
        ranges[2*currtile] = 0;
    else
    {
        uint32_t prevtile = (uint32_t)(point_list_keys[idx - 1] >> 32);
        if (currtile != prevtile)
        {
                ranges[2*prevtile+1] = idx;
                ranges[2*currtile] = idx;
        }
    }
    if (idx == L - 1)
        ranges[2*currtile+1] = L;
    

}


kernel void spacetime_render_device(device uint32_t* ranges [[ buffer(0) ]],
                   device uint32_t* point_values_list [[ buffer(1)  ]],
                   device float* means2D [[ buffer(2)  ]],
                   device float* features [[ buffer(3) ]],
                   device float* conic [[ buffer(4) ]],
                   device float* opacity [[ buffer(5) ]],
                   device float* out_features [[ buffer(6) ]],
                //   device float* out_rays [[ buffer(9) ]],
                   device TemporalUniforms* uniforms [[ buffer(7) ]],
                   uint3 local_index [[ thread_position_in_threadgroup ]],
                   uint3 group_index [[ threadgroup_position_in_grid ]],
                   uint3 group_size [[ threadgroups_per_grid ]])
                   
{

    uint W = (uint) uniforms->width;
    uint H = (uint) uniforms->height;
    auto block = group_index;
    uint32_t horizontal_blocks =  uniforms->grid.x;
    uint2 pix_min = { block.x * BLOCK_X , block.y * BLOCK_Y};
    uint2 pix_max = { MIN(pix_min.x + BLOCK_X, W), MIN(pix_min.y + BLOCK_Y, H)};
    uint2 pix = { pix_min.x + local_index.x, pix_min.y + local_index.y};
    
    uint32_t pix_id = W * pix.y + pix.x;
    float2 pixf = { (float)pix.x, (float)pix.y };
    
    // Check if this thread is associated with a valid pixel or outside.
    bool inside = pix.x < W && pix.y < H;
    // Done threads can help with fetching, but don't rasterize
    bool done = !inside;

    // Load start/end range of IDs to process in bit sorted list.
    uint32_t idx = block.y * horizontal_blocks + block.x;
    uint2 range = {ranges[2*idx], ranges[2*idx+1]};
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;
    

    // Allocate storage for batches of collectively fetched data.
    threadgroup int collected_id[BLOCK_SIZE];
    threadgroup float2 collected_xy[BLOCK_SIZE];
    threadgroup float4 collected_conic_opacity[BLOCK_SIZE];

    // Initialize helper variables
    float T = 1.0f;
    //uint32_t contributor = 0;
    //uint32_t last_contributor = 0;
    float C[CHANNELS] = { 0 };

    int thread_rank = local_index.y * BLOCK_X + local_index.x;
    
    
    // Iterate over batches until all done or range is complete
    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        // End if entire block votes that it is done rasterizing
        //int num_done = __syncthreads_count(done);
        //if (num_done == BLOCK_SIZE)
        //    break;

        // Collectively fetch per-Gaussian data from global to shared
        int progress = i * BLOCK_SIZE + thread_rank;
        if (range.x + progress < range.y)
        {
            int coll_id = point_values_list[range.x + progress];
            collected_id[thread_rank] = coll_id;
            collected_xy[thread_rank] = float2(means2D[2*coll_id], means2D[2*coll_id+1]);
            collected_conic_opacity[thread_rank] = float4(conic[3*coll_id], conic[3*coll_id+1], conic[3*coll_id+2], opacity[coll_id]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        
    

        // Iterate over current batch
        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
        {
            // Keep track of current position in range
           // contributor++;

            // Resample using conic matrix (cf. "Surface
            // Splatting" by Zwicker et al., 2001)
            float2 xy = collected_xy[j];
            float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            float4 con_o = collected_conic_opacity[j];
            float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f)
                continue;

            // Eq. (2) from 3D Gaussian splatting paper.
            // Obtain alpha by multiplying with Gaussian opacity
            // and its exponential falloff from mean.
            // Avoid numerical instabilities (see paper appendix).
            float alpha = min(0.99f, con_o.w * exp(power));
            if (alpha < 1.0f / 255.0f)
                continue;
            float test_T = T * (1 - alpha);
            if (test_T < 0.0001f)
            {
                done = true;
                continue;
            }

            // Eq. (3) from 3D Gaussian splatting paper.
            for (int ch = 0; ch < SPACETIME_CHANNELS; ch++)
                C[ch] += features[collected_id[j] * SPACETIME_CHANNELS + ch] * alpha * T;

            T = test_T;

            // Keep track of last range entry to update this
            // pixel.
            //last_contributor = contributor;
        }
        
        
        threadgroup_barrier(mem_flags::mem_threadgroup);

    }

    
    // All threads that treat valid pixel write out their final
    // rendering data to the frame and auxiliary buffers.
    if (inside)
    {
       // final_T[pix_id] = T;
       // n_contrib[pix_id] = last_contributor;
        for (int ch = 0; ch < SPACETIME_CHANNELS; ch++){
            out_features[pix_id +  ch * H * W] = C[ch] + T * uniforms->background_color[ch];

        }
        
    }

    
    //threadgroup_barrier(mem_flags::mem_threadgroup)
}


kernel void spacetime_render_device_fused(device uint32_t* ranges [[ buffer(0) ]],
                   device uint32_t* point_values_list [[ buffer(1)  ]],
                   device float* means2D [[ buffer(2)  ]],
                   device float* features [[ buffer(3) ]],
                   device float* conic [[ buffer(4) ]],
                   device float* opacity [[ buffer(5) ]],
                   device uint8_t* out_color [[ buffer(6) ]],
                   device float* mlp1 [[ buffer(7) ]],
                   device float* mlp2 [[ buffer(8) ]],
                //   device float* out_rays [[ buffer(9) ]],
                   device TemporalUniforms* uniforms [[ buffer(9) ]],
                   uint3 local_index [[ thread_position_in_threadgroup ]],
                   uint3 group_index [[ threadgroup_position_in_grid ]],
                   uint3 group_size [[ threadgroups_per_grid ]])
                   
{

    uint W = (uint) uniforms->width;
    uint H = (uint) uniforms->height;
    auto block = group_index;
    uint32_t horizontal_blocks =  uniforms->grid.x;
    uint2 pix_min = { block.x * BLOCK_X , block.y * BLOCK_Y};
    uint2 pix_max = { MIN(pix_min.x + BLOCK_X, W), MIN(pix_min.y + BLOCK_Y, H)};
    uint2 pix = { pix_min.x + local_index.x, pix_min.y + local_index.y};
    
    uint32_t pix_id = W * pix.y + pix.x;
    float2 pixf = { (float)pix.x, (float)pix.y };
    
    // Check if this thread is associated with a valid pixel or outside.
    bool inside = pix.x < W && pix.y < H;
    // Done threads can help with fetching, but don't rasterize
    bool done = !inside;

    // Load start/end range of IDs to process in bit sorted list.
    uint32_t idx = block.y * horizontal_blocks + block.x;
    uint2 range = {ranges[2*idx], ranges[2*idx+1]};
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;
    

    // Allocate storage for batches of collectively fetched data.
    threadgroup int collected_id[BLOCK_SIZE];
    threadgroup float2 collected_xy[BLOCK_SIZE];
    threadgroup float4 collected_conic_opacity[BLOCK_SIZE];

    // Initialize helper variables
    float T = 1.0f;
    float C[SPACETIME_CHANNELS] = { 0 };
    float rayimage[SPACETIME_RAY_CHANNELS];
    half mlpresult1[6];
    half mlpresult2[3];

    int thread_rank = local_index.y * BLOCK_X + local_index.x;
    
    
    // Iterate over batches until all done or range is complete
    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        // End if entire block votes that it is done rasterizing
        //int num_done = __syncthreads_count(done);
        //if (num_done == BLOCK_SIZE)
        //    break;

        // Collectively fetch per-Gaussian data from global to shared
        int progress = i * BLOCK_SIZE + thread_rank;
        if (range.x + progress < range.y)
        {
            int coll_id = point_values_list[range.x + progress];
            collected_id[thread_rank] = coll_id;
            collected_xy[thread_rank] = float2(means2D[2*coll_id], means2D[2*coll_id+1]);
            collected_conic_opacity[thread_rank] = float4(conic[3*coll_id], conic[3*coll_id+1], conic[3*coll_id+2], opacity[coll_id]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        
    

        // Iterate over current batch
        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
        {
            // Keep track of current position in range
           // contributor++;

            // Resample using conic matrix (cf. "Surface
            // Splatting" by Zwicker et al., 2001)
            float2 xy = collected_xy[j];
            float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            float4 con_o = collected_conic_opacity[j];
            float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f)
                continue;

            // Eq. (2) from 3D Gaussian splatting paper.
            // Obtain alpha by multiplying with Gaussian opacity
            // and its exponential falloff from mean.
            // Avoid numerical instabilities (see paper appendix).
            float alpha = min(0.99f, con_o.w * exp(power));
            if (alpha < 1.0f / 255.0f)
                continue;
            float test_T = T * (1 - alpha);
            if (test_T < 0.0001f)
            {
                done = true;
                continue;
            }

            // Eq. (3) from 3D Gaussian splatting paper.
            for (int ch = 0; ch < SPACETIME_CHANNELS; ch++)
                C[ch] += features[collected_id[j] * SPACETIME_CHANNELS + ch] * alpha * T;

            T = test_T;

            // Keep track of last range entry to update this
            // pixel.
            //last_contributor = contributor;
        }
        
        
        threadgroup_barrier(mem_flags::mem_threadgroup);

    }

    
    // All threads that treat valid pixel write out their final
    // rendering data to the frame and auxiliary buffers.
    if (inside)
    {
        for (int ch = 0; ch < SPACETIME_CHANNELS; ch++){
            C[ch] += T * uniforms->background_color[ch];
        }

        float ndcx = pix2ndc(pixf.x, W);
        float ndcy = pix2ndc(pixf.y, H);
        float4 ndc_camera = float4(ndcx, ndcy, 1.0f, 1.0f);
        float4 projected = uniforms->cam_invprojmatrix * ndc_camera;
        float4 directionInLocal = projected / projected.w;
        float3 direction = normalize(uniforms->cam_invviewmatrix * float3(directionInLocal));
        rayimage[0] = uniforms->cam_pos[0];
        rayimage[1] = uniforms->cam_pos[1];
        rayimage[2] = uniforms->cam_pos[2];
        rayimage[3] = direction.x;
        rayimage[4] = direction.y;
        rayimage[5] = direction.z;

        for (int ch =0; ch < 6; ch++){
            int mlpoffset = ch * 12 ;
            mlpresult1[ch] = C[3] * mlp1[mlpoffset] + C[4] * mlp1[1+mlpoffset] +  C[5] * mlp1[2+mlpoffset] +  C[6] * mlp1[3+mlpoffset] + C[7] * mlp1[4+mlpoffset] + C[8] * mlp1[5+mlpoffset]  + rayimage[0] * mlp1[6+mlpoffset] + rayimage[1] * mlp1[7+mlpoffset] + rayimage[2] * mlp1[8+mlpoffset] + rayimage[3] * mlp1[9+mlpoffset]  + rayimage[4] * mlp1[10+mlpoffset] + rayimage[5] * mlp1[11+mlpoffset] ;
            mlpresult1[ch] = mlpresult1[ch] > 0.0f ? mlpresult1[ch] : 0.0f;
        }
        for (int ch =0; ch < 3; ch++){
            int mlpoffset = ch * 6;
            mlpresult2[ch] = mlpresult1[0] * mlp2[mlpoffset] + mlpresult1[1] * mlp2[1+mlpoffset] +  mlpresult1[2] * mlp2[2+mlpoffset] + mlpresult1[3] * mlp2[3+mlpoffset] + mlpresult1[4] * mlp2[4+mlpoffset] + mlpresult1[5] * mlp2[5+mlpoffset];
        }

        out_color[4 * pix_id + 0] = static_cast<ushort>(255.0f / (1.0f + exp(-C[0] - mlpresult2[0])));
        out_color[4 * pix_id + 1] = static_cast<ushort>(255.0f / (1.0f + exp(-C[1] - mlpresult2[1])));
        out_color[4 * pix_id + 2] = static_cast<ushort>(255.0f / (1.0f + exp(-C[2] - mlpresult2[2])));
        out_color[4 * pix_id + 3] = 255u;
    }
}



kernel void spacetime_render_device_half(device uint32_t* ranges [[ buffer(0) ]],
                   device uint32_t* point_values_list [[ buffer(1)  ]],
                   device half* means2D [[ buffer(2)  ]],
                   device half* features [[ buffer(3) ]],
                   device half* conic [[ buffer(4) ]],
                   device half* opacity [[ buffer(5) ]],
                   device half* out_features [[ buffer(6) ]],
                //   device float* out_rays [[ buffer(9) ]],
                   device TemporalUniforms* uniforms [[ buffer(7) ]],
                   uint3 local_index [[ thread_position_in_threadgroup ]],
                   uint3 group_index [[ threadgroup_position_in_grid ]],
                   uint3 group_size [[ threadgroups_per_grid ]])
                   
{

    uint W = (uint) uniforms->width;
    uint H = (uint) uniforms->height;
    auto block = group_index;
    uint32_t horizontal_blocks =  uniforms->grid.x;
    uint2 pix_min = { block.x * BLOCK_X , block.y * BLOCK_Y};
    uint2 pix_max = { MIN(pix_min.x + BLOCK_X, W), MIN(pix_min.y + BLOCK_Y, H)};
    uint2 pix = { pix_min.x + local_index.x, pix_min.y + local_index.y};
    
    uint32_t pix_id = W * pix.y + pix.x;
    half2 pixf = { (half)pix.x, (half)pix.y };
    
    // Check if this thread is associated with a valid pixel or outside.
    bool inside = pix.x < W && pix.y < H;
    // Done threads can help with fetching, but don't rasterize
    bool done = !inside;

    // Load start/end range of IDs to process in bit sorted list.
    uint32_t idx = block.y * horizontal_blocks + block.x;
    uint2 range = {ranges[2*idx], ranges[2*idx+1]};
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;
    

    // Allocate storage for batches of collectively fetched data.
    threadgroup int collected_id[BLOCK_SIZE];
    threadgroup half2 collected_xy[BLOCK_SIZE];
    threadgroup half3 collected_cov[BLOCK_SIZE];
    threadgroup half collected_opacity[BLOCK_SIZE];

    // Initialize helper variables
    half T = 1.0h;
    //uint32_t contributor = 0;
    //uint32_t last_contributor = 0;
    half C[CHANNELS] = { 0 };

    int thread_rank = local_index.y * BLOCK_X + local_index.x;
    
    
    // Iterate over batches until all done or range is complete
    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        // End if entire block votes that it is done rasterizing
        //int num_done = __syncthreads_count(done);
        //if (num_done == BLOCK_SIZE)
        //    break;

        // Collectively fetch per-Gaussian data from global to shared
        int progress = i * BLOCK_SIZE + thread_rank;
        if (range.x + progress < range.y)
        {
            int coll_id = point_values_list[range.x + progress];
            collected_id[thread_rank] = coll_id;
            collected_xy[thread_rank] = half2(means2D[2*coll_id], means2D[2*coll_id+1]);
            collected_cov[thread_rank] = half3(conic[3*coll_id], conic[3*coll_id+1], conic[3*coll_id+2]);
            collected_opacity[thread_rank] = opacity[coll_id];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        
    

        // Iterate over current batch
        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
        {
            // Keep track of current position in range
           // contributor++;

            // Resample using conic matrix (cf. "Surface
            // Splatting" by Zwicker et al., 2001)
            half2 xy = collected_xy[j];
            half2 d = xy - pixf;
            half3 con_o = collected_cov[j];
            half power = -0.5h * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power >= 0.0f || isnan(power))
                continue;

            // Eq. (2) from 3D Gaussian splatting paper.
            // Obtain alpha by multiplying with Gaussian opacity
            // and its exponential falloff from mean.
            // Avoid numerical instabilities (see paper appendix).
            half alpha = min(0.99h, collected_opacity[j] * exp(power));
            // negated comparison also skips NaN alpha (half-precision overflow
            // in opacity/conic would otherwise poison T for the whole pixel)
            if (!(alpha >= 1.0h / 255.0h))
                continue;
            half test_T = T * (1.0h - alpha);
            if (test_T < 0.0001h)
            {
                done = true;
                continue;
            }

            // Eq. (3) from 3D Gaussian splatting paper.
            for (int ch = 0; ch < SPACETIME_CHANNELS; ch++)
                C[ch] += features[collected_id[j] * SPACETIME_CHANNELS + ch] * alpha * T;

            T = test_T;

            // Keep track of last range entry to update this
            // pixel.
            //last_contributor = contributor;
        }
        
        
        threadgroup_barrier(mem_flags::mem_threadgroup);

    }

    
    // All threads that treat valid pixel write out their final
    // rendering data to the frame and auxiliary buffers.
    if (inside)
    {
       // final_T[pix_id] = T;
       // n_contrib[pix_id] = last_contributor;
        for (int ch = 0; ch < SPACETIME_CHANNELS; ch++){
            half v = C[ch] + T * static_cast<half>(uniforms->background_color[ch]);
            // half overflow upstream can produce inf/NaN; zero it instead of
            // feeding it to the MLP
            out_features[pix_id +  ch * H * W] = isfinite(v) ? v : 0.0h;

        }
        
    }

    
    //threadgroup_barrier(mem_flags::mem_threadgroup)
}

#define UNROLL_LOOP_C(ch) \
    C[ch] += features[collected_id[j] * SPACETIME_CHANNELS + ch] * alpha * T;

#define UNROLL_LOOP_CH(ch) \
    int mlpoffset_##ch = ch * 12; \
    mlpresult1[ch] = C[3] * mlp1[mlpoffset_##ch] + C[4] * mlp1[1 + mlpoffset_##ch] + C[5] * mlp1[2 + mlpoffset_##ch] + C[6] * mlp1[3 + mlpoffset_##ch] + C[7] * mlp1[4 + mlpoffset_##ch] + C[8] * mlp1[5 + mlpoffset_##ch] + rayimage[0] * mlp1[6 + mlpoffset_##ch] + rayimage[1] * mlp1[7 + mlpoffset_##ch] + rayimage[2] * mlp1[8 + mlpoffset_##ch] + rayimage[3] * mlp1[9 + mlpoffset_##ch] + rayimage[4] * mlp1[10 + mlpoffset_##ch] + rayimage[5] * mlp1[11 + mlpoffset_##ch]; \
    mlpresult1[ch] = mlpresult1[ch] > 0.0h ? mlpresult1[ch] : 0.0h;

#define UNROLL_LOOP_CH_MLP2(ch) \
    int mlpoffset2_##ch = ch * 6; \
    mlpresult2[ch] = mlpresult1[0] * mlp2[mlpoffset2_##ch] + mlpresult1[1] * mlp2[1 + mlpoffset2_##ch] + mlpresult1[2] * mlp2[2 + mlpoffset2_##ch] + mlpresult1[3] * mlp2[3 + mlpoffset2_##ch] + mlpresult1[4] * mlp2[4 + mlpoffset2_##ch] + mlpresult1[5] * mlp2[5 + mlpoffset2_##ch];


kernel void spacetime_render_device_half_fused(device uint32_t* ranges [[ buffer(0) ]],
                   device uint32_t* point_values_list [[ buffer(1)  ]],
                   device half* means2D [[ buffer(2)  ]],
                   device half* features [[ buffer(3) ]],
                   device half* conic [[ buffer(4) ]],
                   device half* opacity [[ buffer(5) ]],
                   device uint8_t* out_color [[ buffer(6) ]],
                   device half* mlp1 [[ buffer(7) ]],
                   device half* mlp2 [[ buffer(8) ]],
//                   device half* rayimage [[ buffer(9) ]],
                   device TemporalUniforms* uniforms [[ buffer(9) ]],
                   uint3 local_index [[ thread_position_in_threadgroup ]],
                   uint3 group_index [[ threadgroup_position_in_grid ]],
                   uint3 group_size [[ threadgroups_per_grid ]])
                   
{

    uint W = (uint) uniforms->width;
    uint H = (uint) uniforms->height;
    auto block = group_index;
    uint32_t horizontal_blocks =  uniforms->grid.x;
    uint2 pix_min = { block.x * BLOCK_X , block.y * BLOCK_Y};
//    uint2 pix_max = { MIN(pix_min.x + BLOCK_X, W), MIN(pix_min.y + BLOCK_Y, H)};
    uint2 pix = { pix_min.x + local_index.x, pix_min.y + local_index.y};
    half rayimage[SPACETIME_RAY_CHANNELS];
    
    uint32_t pix_id = W * pix.y + pix.x;
    half2 pixf = { (half)pix.x, (half)pix.y };
    
    // Check if this thread is associated with a valid pixel or outside.
    bool inside = pix.x < W && pix.y < H;
    // Done threads can help with fetching, but don't rasterize
    bool done = !inside;

    // Load start/end range of IDs to process in bit sorted list.
    uint32_t idx = block.y * horizontal_blocks + block.x;
    uint2 range = {ranges[2*idx], ranges[2*idx+1]};
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;
    

    // Allocate storage for batches of collectively fetched data.
    threadgroup int collected_id[BLOCK_SIZE];
    threadgroup half2 collected_xy[BLOCK_SIZE];
    threadgroup half3 collected_cov[BLOCK_SIZE];
    threadgroup half collected_opacity[BLOCK_SIZE];

    // Initialize helper variables
    half T = 1.0h;
    //uint32_t contributor = 0;
    //uint32_t last_contributor = 0;
    half C[SPACETIME_CHANNELS] = { 0 };
    half mlpresult1[6];
    half mlpresult2[3];

    int thread_rank = local_index.y * BLOCK_X + local_index.x;
    
    
    // Iterate over batches until all done or range is complete
    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        // End if entire block votes that it is done rasterizing
//        int num_done = __syncthreads_count(done);
//        if (num_done == BLOCK_SIZE)
//            break;
        threadgroup atomic_uint done_count;
        if (thread_rank == 0) {
            atomic_store_explicit(&done_count, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (done) {
            atomic_fetch_add_explicit(&done_count, 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&done_count, memory_order_relaxed) == BLOCK_SIZE) {
            break;
        }

        // Collectively fetch per-Gaussian data from global to shared
        int progress = i * BLOCK_SIZE + thread_rank;
        if (range.x + progress < range.y)
        {
            int coll_id = point_values_list[range.x + progress];
            collected_id[thread_rank] = coll_id;
            collected_xy[thread_rank] = half2(means2D[2*coll_id], means2D[2*coll_id+1]);
            collected_cov[thread_rank] = half3(conic[3*coll_id], conic[3*coll_id+1], conic[3*coll_id+2]);
            collected_opacity[thread_rank] = opacity[coll_id];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        
    

        // Iterate over current batch
        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
        {
            // Keep track of current position in range
           // contributor++;

            // Resample using conic matrix (cf. "Surface
            // Splatting" by Zwicker et al., 2001)
            half2 xy = collected_xy[j];
            half2 d = xy - pixf;
            half3 con_o = collected_cov[j];
            half power = -0.5h * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power >= 0.0h || isnan(power))
                continue;

            // Eq. (2) from 3D Gaussian splatting paper.
            // Obtain alpha by multiplying with Gaussian opacity
            // and its exponential falloff from mean.
            // Avoid numerical instabilities (see paper appendix).
            half alpha = min(0.99h, collected_opacity[j] * exp(power));
            // negated comparison also skips NaN alpha (half-precision overflow
            // in opacity/conic would otherwise poison T for the whole pixel)
            if (!(alpha >= 1.0h / 255.0h))
                continue;
            half test_T = T * (1.0h - alpha);
            if (test_T < 0.0001h)
            {
                done = true;
                continue;
            }

            // Eq. (3) from 3D Gaussian splatting paper.
//            for (int ch = 0; ch < SPACETIME_CHANNELS; ch++)
//                C[ch] += features[collected_id[j] * SPACETIME_CHANNELS + ch] * alpha * T;
            UNROLL_LOOP_C(0)
            UNROLL_LOOP_C(1)
            UNROLL_LOOP_C(2)
            UNROLL_LOOP_C(3)
            UNROLL_LOOP_C(4)
            UNROLL_LOOP_C(5)
            UNROLL_LOOP_C(6)
            UNROLL_LOOP_C(7)
            UNROLL_LOOP_C(8)

            T = test_T;

            // Keep track of last range entry to update this
            // pixel.
            //last_contributor = contributor;
        }
        
        
        threadgroup_barrier(mem_flags::mem_threadgroup);

    }

    
    // All threads that treat valid pixel write out their final
    // rendering data to the frame and auxiliary buffers.
    if (inside)
    {
        half ndcx = pix2ndc(pixf.x, W);
        half ndcy = pix2ndc(pixf.y, H);
        half4 ndc_camera = half4(ndcx, ndcy, 1.0h, 1.0h);
        half4 projected = matrix_half4x4(uniforms->cam_invprojmatrix) * ndc_camera;
        half4 directionInLocal = projected / projected.w;
        half3 direction = normalize(matrix_half3x3(uniforms->cam_invviewmatrix) * half3(directionInLocal));
        rayimage[0] = uniforms->cam_pos[0];
        rayimage[1] = uniforms->cam_pos[1];
        rayimage[2] = uniforms->cam_pos[2];
        rayimage[3] = direction.x;
        rayimage[4] = direction.y;
        rayimage[5] = direction.z;
        
        // mlp1, spec, time, camera 12 input feature output 6
//        for (int ch =0; ch < 6; ch++){
//            int mlpoffset = ch * 12 ;
//            mlpresult1[ch] = C[3] * mlp1[mlpoffset] + C[4] * mlp1[1+mlpoffset] +  C[5] * mlp1[2+mlpoffset] +  C[6] * mlp1[3+mlpoffset] + C[7] * mlp1[4+mlpoffset] + C[8] * mlp1[5+mlpoffset]  + rayimage[0] * mlp1[6+mlpoffset] + rayimage[1] * mlp1[7+mlpoffset] + rayimage[2] * mlp1[8+mlpoffset] + rayimage[3] * mlp1[9+mlpoffset]  + rayimage[4] * mlp1[10+mlpoffset] + rayimage[5] * mlp1[11+mlpoffset] ;
//            mlpresult1[ch] = mlpresult1[ch] >= 0.0h ? mlpresult1[ch] : 0.0h;
//        }
        UNROLL_LOOP_CH(0)
        UNROLL_LOOP_CH(1)
        UNROLL_LOOP_CH(2)
        UNROLL_LOOP_CH(3)
        UNROLL_LOOP_CH(4)
        UNROLL_LOOP_CH(5)
        // mlp2
//        for (int ch =0; ch < 3; ch++){
//            int mlpoffset = ch * 6 ;  //
//            mlpresult2[ch] = mlpresult1[0] * mlp2[mlpoffset] + mlpresult1[1] * mlp2[1+mlpoffset] +  mlpresult1[2] * mlp2[2+mlpoffset] + mlpresult1[3] * mlp2[3+mlpoffset] + mlpresult1[4] * mlp2[4+mlpoffset] + mlpresult1[5] * mlp2[5+mlpoffset];
//        }
        UNROLL_LOOP_CH_MLP2(0)
        UNROLL_LOOP_CH_MLP2(1)
        UNROLL_LOOP_CH_MLP2(2)

        half r = 255.0h / (1.0h + exp(-C[0] - mlpresult2[0]));
        half g = 255.0h / (1.0h + exp(-C[1] - mlpresult2[1]));
        half b = 255.0h / (1.0h + exp(-C[2] - mlpresult2[2]));
        // sigmoid bounds the value unless C/mlp went NaN via half overflow;
        // clamp before the uint8 cast so the written color is always in range
        out_color[4 * pix_id + 0] = (uint8_t)clamp(isnan(r) ? 0.0h : r, 0.0h, 255.0h);
        out_color[4 * pix_id + 1] = (uint8_t)clamp(isnan(g) ? 0.0h : g, 0.0h, 255.0h);
        out_color[4 * pix_id + 2] = (uint8_t)clamp(isnan(b) ? 0.0h : b, 0.0h, 255.0h);
        out_color[4 * pix_id + 3] = 255u;
    }
}



kernel void spacetime_calculate_rays_device(device float* out_rays [[ buffer(0) ]],
                                     device TemporalUniforms* uniforms [[ buffer(1) ]],uint3 local_index [[ thread_position_in_threadgroup ]],
                                     uint3 group_index [[ threadgroup_position_in_grid ]],
                                     uint3 group_size [[ threadgroups_per_grid ]])
{
    
    uint W = (uint) uniforms->width;
    uint H = (uint) uniforms->height;
    auto block = group_index;
    uint32_t horizontal_blocks =  uniforms->grid.x;
    uint2 pix_min = { block.x * BLOCK_X , block.y * BLOCK_Y};
    uint2 pix_max = { MIN(pix_min.x + BLOCK_X, W), MIN(pix_min.y + BLOCK_Y, H)};
    uint2 pix = { pix_min.x + local_index.x, pix_min.y + local_index.y};
    uint32_t pix_id = W * pix.y + pix.x;
    
    if(pix.x > W) return;
    if(pix.y > H) return;
    float2 pixf = { (float)pix.x, (float)pix.y };
    
    float ndcx = pix2ndc(pixf.x, W);
    float ndcy = pix2ndc(pixf.y, H);
   
    float4 ndc_camera = float4(ndcx, ndcy, 1.0f, 1.0f);
    float4 projected = uniforms->cam_invprojmatrix * ndc_camera;
    float4 directionInLocal = projected / projected.w;
   
    float3 direction = normalize(uniforms->cam_invviewmatrix * float3(directionInLocal));
   
    out_rays[6*pix_id + 0] = uniforms->cam_pos[0];
    out_rays[6*pix_id + 1] = uniforms->cam_pos[1];
    out_rays[6*pix_id + 2] = uniforms->cam_pos[2];
    out_rays[6*pix_id + 3] = direction.x;
    out_rays[6*pix_id + 4] = direction.y;
    out_rays[6*pix_id + 5] = direction.z;
    
}





struct VertexTextureOut {
    float4 position [[position]];
    float2 texCoord;
};


// Vertex Shader
vertex VertexTextureOut vertexTextureShader(uint vertexID [[vertex_id]])
{
    float4 vertices[] = {
        float4(-1.0,  1.0, 0.0, 1.0),
        float4(-1.0, -1.0, 0.0, 1.0),
        float4( 1.0, -1.0, 0.0, 1.0),
        float4(-1.0,  1.0, 0.0, 1.0),
        float4( 1.0, -1.0, 0.0, 1.0),
        float4( 1.0,  1.0, 0.0, 1.0)
    };

    VertexTextureOut out;
    out.position = vertices[vertexID];
    out.texCoord = vertices[vertexID].xy * 0.5 + 0.5;
    out.texCoord = float2(out.texCoord.x, 1.0 - out.texCoord.y);

    return out;
}

// Fragment Shader
fragment float4 fragmentTextureShader(VertexTextureOut interpolated [[stage_in]], texture2d<float, access::sample> texture [[texture(0)]])
{
    constexpr sampler textureSampler(mag_filter::linear, min_filter::linear);
    float4 color = texture.sample(textureSampler, interpolated.texCoord);
    return color;
}




kernel void reordered_duplicate_keys_device(device float* means2D[[ buffer(0) ]],
                                            device zItem* depth_idx [[ buffer(1) ]],
                                            device uint32_t* offsets [[ buffer(2) ]],
                                            device uint32_t *gaussian_keys_unsorted [[ buffer(3) ]], // out
                                            device uint32_t *gaussian_values_unsorted [[ buffer(4) ]], // out
                                            device float *radii [[ buffer(5) ]],
                                            device Uniforms *uniforms  [[ buffer(6) ]],
                                            uint3 position [[thread_position_in_grid]]){
    
    
    int idx = position.x;
    if (idx > uniforms->num_points) return;
    
    int reordered_idx = depth_idx[idx].index;

    
    // Generate no key/value pair for invisible Gaussians
    if (radii[reordered_idx] > 0)
    {
            // Find this Gaussian's offset in buffer for writing keys/values.
        uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
       
            uint2 rect_min, rect_max;
        
            float2 point_image = { means2D[2*reordered_idx], means2D[2*reordered_idx+1]};

            getRect(point_image, radii[reordered_idx], rect_min, rect_max, uniforms->grid);


            // For each tile that the bounding rect overlaps, emit a
            // key/value pair. The key is |  tile ID  |      depth      |,
            // and the value is the ID of the Gaussian. Sorting the values
            // with this key yields Gaussian IDs in a list, such that they
            // are first sorted by tile and then by depth.
            for (uint y = rect_min.y; y < rect_max.y; y++)
            {
                for (uint x = rect_min.x; x < rect_max.x; x++)
                {
                    uint32_t key = y * uniforms->grid.x + x;
                    gaussian_keys_unsorted[off] = key;
                    gaussian_values_unsorted[off] = reordered_idx;
                    off++;
                }
            }
    }
}



kernel void reordered_render_device(device uint32_t* ranges [[ buffer(0) ]],
                   device uint32_t* point_values_list [[ buffer(1)  ]],
                   device float* means2D [[ buffer(2)  ]],
                   device float* rgb [[ buffer(3) ]],
                   device float* conic_opacity [[ buffer(4) ]],
                   device uint8_t* out_color [[ buffer(5) ]],
                   device Uniforms* uniforms [[ buffer(6) ]],
                   uint3 local_index [[ thread_position_in_threadgroup ]],
                   uint3 group_index [[ threadgroup_position_in_grid ]],
                   uint3 group_size [[ threadgroups_per_grid ]])
                   
{

    uint W = (uint) uniforms->width;
    uint H = (uint) uniforms->height;
    auto block = group_index;
    uint32_t horizontal_blocks =  uniforms->grid.x;
    uint2 pix_min = { block.x * BLOCK_X , block.y * BLOCK_Y};
    uint2 pix_max = { MIN(pix_min.x + BLOCK_X, W), MIN(pix_min.y + BLOCK_Y, H)};
    uint2 pix = { pix_min.x + local_index.x, pix_min.y + local_index.y};
    uint32_t pix_id = W * pix.y + pix.x;
    float2 pixf = { (float)pix.x, (float)pix.y };
    

    // Check if this thread is associated with a valid pixel or outside.
    bool inside = pix.x < W && pix.y < H;
    // Done threads can help with fetching, but don't rasterize
    bool done = !inside;

    // Load start/end range of IDs to process in bit sorted list.
    uint32_t idx = block.y * horizontal_blocks + block.x;
    uint2 range = {ranges[2*idx], ranges[2*idx+1]};
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;
    

    
    // Allocate storage for batches of collectively fetched data.
    threadgroup int collected_id[BLOCK_SIZE];
    threadgroup float2 collected_xy[BLOCK_SIZE];
    threadgroup float4 collected_conic_opacity[BLOCK_SIZE];

    // Initialize helper variables
    float T = 1.0f;
   // uint32_t contributor = 0;
   // uint32_t last_contributor = 0;
    float C[CHANNELS] = { 0 };

    int thread_rank = local_index.y * BLOCK_X + local_index.x;
    
    
    // Iterate over batches until all done or range is complete
    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        // End if entire block votes that it is done rasterizing
        //int num_done = __syncthreads_count(done);
        //if (num_done == BLOCK_SIZE)
        //    break;

        // Collectively fetch per-Gaussian data from global to shared
        int progress = i * BLOCK_SIZE + thread_rank;
        if (range.x + progress < range.y)
        {
            int coll_id = point_values_list[range.x + progress];
            collected_id[thread_rank] = coll_id;
            collected_xy[thread_rank] = float2(means2D[2*coll_id], means2D[2*coll_id+1]);
            collected_conic_opacity[thread_rank] = float4(conic_opacity[4*coll_id], conic_opacity[4*coll_id+1], conic_opacity[4*coll_id+2], conic_opacity[4*coll_id+3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        
        
    

        // Iterate over current batch
        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
        {
            // Keep track of current position in range
          //  contributor++;

            // Resample using conic matrix (cf. "Surface
            // Splatting" by Zwicker et al., 2001)
            float2 xy = collected_xy[j];
            float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            float4 con_o = collected_conic_opacity[j];
            float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f)
                continue;

            // Eq. (2) from 3D Gaussian splatting paper.
            // Obtain alpha by multiplying with Gaussian opacity
            // and its exponential falloff from mean.
            // Avoid numerical instabilities (see paper appendix).
            float alpha = min(0.99f, con_o.w * exp(power));
            if (alpha < 1.0f / 255.0f)
                continue;
            float test_T = T * (1 - alpha);
            if (test_T < 0.0001f)
            {
                done = true;
                continue;
            }

            // Eq. (3) from 3D Gaussian splatting paper.
            for (int ch = 0; ch < CHANNELS; ch++)
                C[ch] += rgb[collected_id[j] * CHANNELS + ch] * alpha * T;

            T = test_T;

            // Keep track of last range entry to update this
            // pixel.
            //last_contributor = contributor;
        }
        
        
        threadgroup_barrier(mem_flags::mem_threadgroup);

    }

    
    // All threads that treat valid pixel write out their final
    // rendering data to the frame and auxiliary buffers.
    if (inside)
    {
       // final_T[pix_id] = T;
       // n_contrib[pix_id] = last_contributor;
        for (int ch = 0; ch < CHANNELS; ch++){
            float val = C[ch] + T * uniforms->background_color[ch];
            out_color[4*pix_id + ch] = (uint8_t)(fmin(1.0, val) * 255.0);
            //out_color[ch * H * W + pix_id] =  C[ch] + T * params->background_color[ch];
        }
        
        out_color[4*pix_id + 3] = 255;
    }

    
    //threadgroup_barrier(mem_flags::mem_threadgroup)
}

kernel void convertFloatToHalf(device float* srcBuffer [[buffer(0)]],
                               device half* dstBuffer [[buffer(1)]],
                               uint id [[thread_position_in_grid]]) {
    dstBuffer[id] = static_cast<half>(srcBuffer[id]);
}

kernel void convertHalfToFloat(device half* srcBuffer [[buffer(0)]],
                               device float* dstBuffer [[buffer(1)]],
                               uint id [[thread_position_in_grid]]) {
    dstBuffer[id] = static_cast<float>(srcBuffer[id]);
}

kernel void convertHalfToUint8(device half* srcBuffer [[buffer(0)]],
                               device uint8_t* dstBuffer [[buffer(1)]],
                               uint id [[thread_position_in_grid]]) {
    dstBuffer[id] = static_cast<uint8_t>(srcBuffer[id]);
}
