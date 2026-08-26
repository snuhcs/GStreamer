//
//  SpaceTimeImageState.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/30/24.
//

#ifndef SpaceTimeImageState_h
#define SpaceTimeImageState_h
#include "Utils/MemoryBlock.h"


class SpaceTimeImageState{
private:
    
    MemoryBlock<uint32_t> *ranges;
    MemoryBlock<uint32_t> *n_contrib;
    MemoryBlock<float> *accum_alpha;
    MemoryBlock<float> *pixel_features;
    MemoryBlock<float> *rays;
    MemoryBlock<uint8_t> *pixel;
    
    
public:
    inline uint32_t *GetRangesData(void) {return ranges->GetData();}
    inline const uint32_t *GetRangesData(void) const {return ranges->GetData();}
    
    inline uint32_t *GetNContribData(void) {return n_contrib->GetData();}
    inline const uint32_t *GetNContribData(void) const {return n_contrib->GetData();}
    
    inline float *GetAccumAlphaData(void) {return accum_alpha->GetData();}
    inline const float *GetAccumAlphaData(void) const {return accum_alpha->GetData();}
    
    inline float* GetPixelFeatureData(void) {return pixel_features->GetData();}
    inline const float *GetPixelFeatureData(void) const {return pixel_features->GetData();}
    
    inline float* GetRaysData(void) {return rays->GetData();}
    inline const float* GetRaysData(void) const {return rays->GetData();}
    
    inline uint8_t* GetPixelData(void) {return pixel->GetData();}
    inline const uint8_t *GetPixelData(void) const {return pixel->GetData();}
  
  
    const void* GetRangesData_MB() const { return ranges->GetMetalBuffer();}
    const void* GetNContribData_MB() const { return n_contrib->GetMetalBuffer();}
    const void* GetAccumAlphaData_MB() const { return accum_alpha->GetMetalBuffer();}
    const void* GetPixelFeatureData_MB() const { return pixel_features->GetMetalBuffer();}
    const void* GetRaysData_MB() const {return rays->GetMetalBuffer();}
    const void* GetPixelData_MB() const { return pixel->GetMetalBuffer();}

    int allocatedSize;
    
    SpaceTimeImageState(int noRendered)
    {

        allocatedSize = noRendered;
        
        ranges = new MemoryBlock<uint32_t>(allocatedSize* 2);
        n_contrib = new MemoryBlock<uint32_t>(allocatedSize);
        accum_alpha = new MemoryBlock<float>(allocatedSize);
        pixel_features = new MemoryBlock<float>(allocatedSize*9);
        rays = new MemoryBlock<float>(allocatedSize * 6);
        pixel = new MemoryBlock<uint8_t>(allocatedSize*4);

   
    }

    ~SpaceTimeImageState(void)
    {
        delete ranges;
        delete n_contrib;
        delete accum_alpha;
        delete pixel_features;
        delete rays;
        delete pixel;
    }

    // Suppress the default copy constructor and assignment operator
    SpaceTimeImageState(const SpaceTimeImageState&);
    SpaceTimeImageState& operator=(const SpaceTimeImageState&);
    
    
    
    
};

#endif /* SpaceTimeImageState_h */
