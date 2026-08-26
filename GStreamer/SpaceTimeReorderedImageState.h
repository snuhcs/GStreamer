//
//  SpaceTimeReorderedImageState.h
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/12/24.
//

#ifndef SpaceTimeReorderedImageState_h
#define SpaceTimeReorderedImageState_h

// float16_t comes from arm_neon.h; it is not in scope by default on every
// Apple platform (e.g. the iOS simulator SDK), so pull it in explicitly.
#if defined(__ARM_NEON)
#include <arm_neon.h>
#else
typedef _Float16 float16_t;
#endif
#include "Utils/MemoryBlock.h"


class SpaceTimeReorderedImageState{
private:
    
   
    MemoryBlock<float> *pixel_features;
    MemoryBlock<float> *rays;
    MemoryBlock<uint8_t> *pixel;
    
    MemoryBlock<float16_t> *pixel_features_half;
    
    
public:
    
    
    inline float* GetPixelFeatureData(void) {return pixel_features->GetData();}
    inline const float *GetPixelFeatureData(void) const {return pixel_features->GetData();}
    
    inline float* GetRaysData(void) {return rays->GetData();}
    inline const float* GetRaysData(void) const {return rays->GetData();}
    
    inline uint8_t* GetPixelData(void) {return pixel->GetData();}
    inline const uint8_t *GetPixelData(void) const {return pixel->GetData();}
  
  
    
    const void* GetPixelFeatureData_MB() const { return pixel_features->GetMetalBuffer();}
    const void* GetRaysData_MB() const {return rays->GetMetalBuffer();}
    const void* GetPixelData_MB() const { return pixel->GetMetalBuffer();}
    
    const void* GetPixelFeatureHalfData_MB() const { return pixel_features_half->GetMetalBuffer();}

    int allocatedSize;
    
    SpaceTimeReorderedImageState(int noRendered)
    {

        allocatedSize = noRendered;
        
       
        pixel_features = new MemoryBlock<float>(allocatedSize*9);
        rays = new MemoryBlock<float>(allocatedSize * 6);
        pixel = new MemoryBlock<uint8_t>(allocatedSize*4);
        
        pixel_features_half = new MemoryBlock<float16_t>(allocatedSize*9);
    }

    ~SpaceTimeReorderedImageState(void)
    {
      
        delete pixel_features;
        delete rays;
        delete pixel;
        
        delete pixel_features_half;
    }

    // Suppress the default copy constructor and assignment operator
    SpaceTimeReorderedImageState(const SpaceTimeReorderedImageState&);
    SpaceTimeReorderedImageState& operator=(const SpaceTimeReorderedImageState&);
    
    
    
    
};

#endif /* SpaceTimeReorderedImageState_h */
