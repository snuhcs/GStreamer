//
//  ReorderedBinningState.h
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/8/24.
//

#ifndef ReorderedBinningState_h
#define ReorderedBinningState_h
#include "Utils/MemoryBlock.h"

class GaussianReorderedBinningState{
private:
    
  
    MemoryBlock<uint32_t> *point_list_values;
    size_t sorting_size;
        
    
    
public:
    inline uint32_t *GetPointListValuesData(void) {return point_list_values->GetData();}
    inline const uint32_t *GetPointListValuesData(void) const {return point_list_values->GetData();}
    
    
    
    const void* GetPointListValuesData_MB() const { return point_list_values->GetMetalBuffer(); }
    
    
    int allocatedSize;
    
    GaussianReorderedBinningState(int noRendered)
    {

        allocatedSize = noRendered;
        
        point_list_values = new MemoryBlock<uint32_t>(allocatedSize);
        
        

      
        
        
        
        
    }

    ~GaussianReorderedBinningState(void)
    {
      
        delete point_list_values;
    }

    // Suppress the default copy constructor and assignment operator
    GaussianReorderedBinningState(const GaussianReorderedBinningState&);
    GaussianReorderedBinningState& operator=(const GaussianReorderedBinningState&);
    
    
    
    
};
#endif /* ReorderedBinningState_h */
