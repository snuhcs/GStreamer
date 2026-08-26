//
//  SpaceTimeGeomState.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/28/24.
//

#ifndef SpaceTimeGeomState_h
#define SpaceTimeGeomState_h

// float16_t comes from arm_neon.h; it is not in scope by default on every
// Apple platform (e.g. the iOS simulator SDK), so pull it in explicitly.
#if defined(__ARM_NEON)
#include <arm_neon.h>
#else
typedef _Float16 float16_t;
#endif


#include "Utils/MemoryBlock.h"

class SpaceTimeGeomState{
private:
    
    MemoryBlock<float> *radii;
    MemoryBlock<float> *means3D;
    MemoryBlock<float> *rotations;
    MemoryBlock<float> *means2D;
    MemoryBlock<uint32_t> *depths;
    MemoryBlock<float> *cov3D;
    MemoryBlock<float> *features;
    MemoryBlock<float> *conic;
    MemoryBlock<float> *opacities;
    MemoryBlock<uint32_t> *tiles_touched;
    MemoryBlock<uint32_t> *point_offsets;
    
    MemoryBlock<float16_t> *means2D_half;
    MemoryBlock<float16_t> *features_half;
    MemoryBlock<float16_t> *opacities_half;
    MemoryBlock<float16_t> *conic_half;
    
    MemoryBlock<uint32_t> *rect_min;
    MemoryBlock<uint32_t> *rect_max;
    
    MemoryDeviceType memoryType;
    
    
    
public:

    inline float *GetRadiiData(void) {return radii->GetData();}
    inline const float *GetRadiiData(void) const {return radii->GetData();}
    
    inline float *GetMeans2DData(void) {return means2D->GetData();}
    inline const float *GetMeans2DData(void) const {return means2D->GetData();}
    
    inline float *GetMeans3DData(void) {return means3D->GetData();}
    inline const float *GetMeans3DData(void) const {return means3D->GetData();}
    
    inline float *GetRotationsData(void) {return rotations->GetData();}
    inline const float *GetRotationsData(void) const {return rotations->GetData();}
    
    inline uint32_t *GetDepthsData(void) {return depths->GetData();}
    inline const uint32_t *GetDepthsData(void) const {return depths->GetData();}
    
    inline float *GetCov3DData(void) {return cov3D->GetData();}
    inline const float *GetCov3DData(void) const {return cov3D->GetData();}
    
    
    
    inline float *GetFeatureData(void) {return features->GetData();}
    inline const float *GetFeatureData(void) const {return features->GetData();}
    
    inline float *GetConicData(void) {return conic->GetData();}
    inline const float *GetConicData(void) const {return conic->GetData();}
    
    inline float *GetOpacityData(void) {return opacities->GetData();}
    inline const float *GetOpacityData(void) const {return opacities->GetData();}
    
    inline uint32_t *GetTilesTouchedData(void) {return tiles_touched->GetData();}
    inline const uint32_t *GetTilesTouchedData(void) const {return tiles_touched->GetData();}
    
    inline uint32_t *GetPointOffsetsData(void) {return point_offsets->GetData();}
    inline const uint32_t *GetPointOffsetsData(void) const {return point_offsets->GetData();}
    
    inline uint32_t *GetRectMinData(void) {return rect_min->GetData();}
    inline const uint32_t *GetRectMinData(void) const {return rect_min->GetData();}
    inline uint32_t *GetRectMaxData(void) {return rect_max->GetData();}
    inline const uint32_t *GetRectMaxData(void) const {return rect_max->GetData();}
    
  
    const void* GetRadiiData_MB() const { return radii->GetMetalBuffer(); }
    const void* GetMeans2DData_MB() const { return means2D->GetMetalBuffer(); }
    const void* GetMeans3DData_MB() const { return means3D->GetMetalBuffer(); }
    const void* GetRotationsData_MB() const { return rotations->GetMetalBuffer(); }
    const void* GetDepthsData_MB() const { return depths->GetMetalBuffer(); }
    const void* GetCov3DData_MB() const { return cov3D->GetMetalBuffer(); }
    const void* GetFeatureData_MB() const { return features->GetMetalBuffer(); }
    const void* GetConicData_MB() const { return conic->GetMetalBuffer(); }
    const void* GetOpacityData_MB() const {return opacities->GetMetalBuffer();}
    const void* GetTilesTouchedData_MB() const { return tiles_touched->GetMetalBuffer(); }
    const void* GetPointOffsetsData_MB() const { return point_offsets->GetMetalBuffer();}
    const void* GetRectMinData_MB() const { return rect_min->GetMetalBuffer();}
    const void* GetRectMaxData_MB() const { return rect_max->GetMetalBuffer();}
    
    const void* GetMeans2DHalfData_MB() const { return means2D_half->GetMetalBuffer(); }
    const void* GetFeatureHalfData_MB() const { return features_half->GetMetalBuffer(); }
    const void* GetOpacityHalfData_MB() const {return opacities_half->GetMetalBuffer();}
    const void* GetConicHalfData_MB() const { return conic_half->GetMetalBuffer(); }
    
    int allocatedSize;
    
    SpaceTimeGeomState(int noSplats)
    {

        allocatedSize = noSplats;

        radii = new MemoryBlock<float>(allocatedSize);
        means2D = new MemoryBlock<float>(allocatedSize * 2);
        means3D = new MemoryBlock<float>(allocatedSize * 3);
        rotations = new MemoryBlock<float>(allocatedSize * 4);
        depths = new MemoryBlock<uint32_t>(allocatedSize);
        
        cov3D = new MemoryBlock<float>(allocatedSize * 6);
        features = new MemoryBlock<float>(allocatedSize * 9);
        conic = new MemoryBlock<float>(allocatedSize * 3);
        opacities = new MemoryBlock<float>(allocatedSize);
        tiles_touched = new MemoryBlock<uint32_t>(allocatedSize);
        point_offsets = new MemoryBlock<uint32_t>(allocatedSize);

        means2D_half = new MemoryBlock<float16_t>(allocatedSize * 2);
        features_half = new MemoryBlock<float16_t>(allocatedSize * 9);
        opacities_half = new MemoryBlock<float16_t>(allocatedSize);
        conic_half = new MemoryBlock<float16_t>(allocatedSize * 3);
        
        rect_min = new MemoryBlock<uint32_t>(allocatedSize * 2);
        rect_max = new MemoryBlock<uint32_t>(allocatedSize * 2);
        
        
        
    }

    ~SpaceTimeGeomState(void)
    {
        delete radii;
        delete means2D;
        delete means3D;
        delete rotations;
        delete depths;
        delete cov3D;
        delete features;
        delete conic;
        delete opacities;
        delete tiles_touched;
        delete point_offsets;
        delete rect_min;
        delete rect_max;
        
        delete means2D_half;
        delete features_half;
        delete opacities_half;
        delete conic_half;
    }

    // Suppress the default copy constructor and assignment operator
    SpaceTimeGeomState(const SpaceTimeGeomState&);
    SpaceTimeGeomState& operator=(const SpaceTimeGeomState&);
    
    
    
    
};

#endif /* SpaceTimeGeomState_h */
