//
//  CompressionCommons.h
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//

#pragma once
#include <vector>

struct GrootParams{
    float root_center[3];
    float root_side_length;
    int num_breadth_bytes;
    int num_depth_bytes;
        int num_odb_start_nodes;

};

struct OctreeParams{
    float octree_center[3];
    float octree_bounding_box; // bounding box should be a cube
    float octree_voxel_size;
    int octree_depth;
};

struct RahtParams{
    
    double qstep;
    int rlgr_size;

};

struct FrameHeader{
    int num_points;
    int num_attrs;
    std::vector<int> attrs;
    
    

};

struct FramePayload{
    uint8_t* obb_bytes;
    uint8_t* odb_bytes;
    int* odb_leaf_count;
    uint8_t* rlgr_bytes;
    float* feature_min;
    float* feature_max;
    
    // Constructor to initialize pointers
       FramePayload()
           : obb_bytes(nullptr),
             odb_bytes(nullptr),
             odb_leaf_count(nullptr),
             rlgr_bytes(nullptr),
             feature_min(nullptr),
             feature_max(nullptr)
       {}

       // Destructor to free dynamically allocated memory
       ~FramePayload() {
           delete[] obb_bytes;
           delete[] odb_bytes;
           delete[] odb_leaf_count;
           delete[] rlgr_bytes;
           delete[] feature_min;
           delete[] feature_max;
       }
};
