//
//  BinningState.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/27/24.
//

#ifndef BinningState_h
#define BinningState_h
#include "Utils/MemoryBlock.h"

class GaussianBinningState{
private:
    
    MemoryBlock<uint64_t> *point_list_keys_unsorted;
    MemoryBlock<uint64_t> *point_list_keys;
    MemoryBlock<uint32_t> *point_list_values_unsorted;
    MemoryBlock<uint32_t> *point_list_values;
    size_t sorting_size;
        
    
    
public:
 
    inline uint64_t *GetPointListKeysUnsortedData(void) {return point_list_keys_unsorted->GetData();}
    inline const uint64_t *GetPointListKeysUnsortedData(void) const {return point_list_keys_unsorted->GetData();}
    
    inline uint64_t *GetPointListKeysData(void) {return point_list_keys->GetData();}
    inline const uint64_t *GetPointListKeysData(void) const {return point_list_keys->GetData();}
    
    inline uint32_t *GetPointListValuesUnsortedData(void) {return point_list_values_unsorted->GetData();}
    inline const uint32_t *GetPointListValuesUnsortedData(void) const {return point_list_values_unsorted->GetData();}
    
    inline uint32_t *GetPointListValuesData(void) {return point_list_values->GetData();}
    inline const uint32_t *GetPointListValuesData(void) const {return point_list_values->GetData();}
    
    
    
  
    const void* GetPointListKeysUnsortedData_MB() const { return point_list_keys_unsorted->GetMetalBuffer(); }
    const void* GetPointListKeysData_MB() const { return point_list_keys->GetMetalBuffer(); }
    const void* GetPointListValuesUnsortedData_MB() const { return point_list_values_unsorted->GetMetalBuffer(); }
    const void* GetPointListValuesData_MB() const { return point_list_values->GetMetalBuffer(); }
    
    
    int allocatedSize;
    
    GaussianBinningState(int noRendered)
    {

        allocatedSize = noRendered;
        
        point_list_keys_unsorted = new MemoryBlock<uint64_t>(allocatedSize);
        point_list_keys = new MemoryBlock<uint64_t>(allocatedSize);
        point_list_values_unsorted = new MemoryBlock<uint32_t>(allocatedSize);
        point_list_values = new MemoryBlock<uint32_t>(allocatedSize);
        
        

      
        
        
        
        
    }

    ~GaussianBinningState(void)
    {
        delete point_list_keys_unsorted;
        delete point_list_keys;
        delete point_list_values_unsorted;
        delete point_list_values;
    }

    // Suppress the default copy constructor and assignment operator
    GaussianBinningState(const GaussianBinningState&);
    GaussianBinningState& operator=(const GaussianBinningState&);
    
    
    
    
};

#endif /* BinningState_h */
