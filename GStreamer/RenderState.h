//
//  RenderState.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/25/24.
//

#ifndef RenderState_h
#define RenderState_h


#include "Utils/MemoryBlock.h"
#include "ShaderTypes.h"
class GaussianRenderState{
private:
    
   
    
    MemoryBlock<zItem> *depth_idx;
    
    MemoryDeviceType memoryType;
    
    
    
public:
   
    
  
   // inline uint32_t* GetSortedIndexData(void) {return sorted_index->GetData();}
  //  inline const uint32_t* GetSortedIndexData(void) const {return sorted_index->GetData();}
    
    
    inline zItem* GetZItemData(void){return depth_idx->GetData();}
    inline const zItem* GetZItemData(void) const{return depth_idx->GetData();}
  
    
    const void* GetZItemData_MB() const { return depth_idx->GetMetalBuffer();}
    
    int allocatedSize;
    
    GaussianRenderState(int noSplats)
    {

        allocatedSize = noSplats;


        
        depth_idx = new MemoryBlock<zItem>(allocatedSize);
        
        
        
        
    }

    ~GaussianRenderState(void)
    {
       
        delete depth_idx;
    }

    // Suppress the default copy constructor and assignment operator
    GaussianRenderState(const GaussianRenderState&);
    GaussianRenderState& operator=(const GaussianRenderState&);
    
    
    
    
};

#endif /* RenderState_h */
