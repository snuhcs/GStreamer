//
//  ReorderedImageState.h
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/9/24.
//

#ifndef ReorderedImageState_h
#define ReorderedImageState_h

#include "Utils/MemoryBlock.h"

class GaussianReorderedImageState{
private:
    
    MemoryBlock<uint8_t> *pixel;
    
    
    
public:
    
    
    inline uint8_t* GetPixelData(void) {return pixel->GetData();}
    inline const uint8_t *GetPixelData(void) const {return pixel->GetData();}
  
    const void* GetPixelData_MB() const { return pixel->GetMetalBuffer();}
    
    int allocatedSize;
    
    GaussianReorderedImageState(int noRendered)
    {

        allocatedSize = noRendered;
        
        pixel = new MemoryBlock<uint8_t>(allocatedSize*4);
        
   
    }

    ~GaussianReorderedImageState(void)
    {
        delete pixel;
    }

    // Suppress the default copy constructor and assignment operator
    GaussianReorderedImageState(const GaussianReorderedImageState&);
    GaussianReorderedImageState& operator=(const GaussianReorderedImageState&);
    
    
    
    
};

#endif /* ReorderedImageState_h */
