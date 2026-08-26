//
//  ReorderedTileState.h
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/9/24.
//

#ifndef ReorderedTileState_h
#define ReorderedTileState_h
#include "Utils/MemoryBlock.h"

class GaussianReorderedTileState{
private:
    
    MemoryBlock<uint32_t> *tile_gaussian_count;
    MemoryBlock<uint32_t> *tile_offset;
    MemoryBlock<uint32_t> *ranges;
    size_t sorting_size;
        
    
    
public:
    inline uint32_t *GetTileGaussianCountData(void) {return tile_gaussian_count->GetData();}
    inline const uint32_t* GetTileGaussianCountData(void) const {return tile_gaussian_count->GetData();}
    
    inline uint32_t *GetTileOffsetData(void) {return tile_offset->GetData();}
    inline const uint32_t* GetTileOffsetData(void) const {return tile_offset->GetData();}
    
    inline uint32_t* GetRangesData(void) {return ranges->GetData();}
    inline const uint32_t* GetRangesData(void) const {return ranges->GetData();}

    const void* GetTileGaussianCountData_MB() const {return tile_gaussian_count->GetMetalBuffer();}
    const void* GetTileOFfsetData_MB() const {return tile_offset->GetMetalBuffer();}
    const void* GetRangesData_MB() const {return ranges->GetMetalBuffer();}

    
    
    int allocatedSize;
    
    GaussianReorderedTileState(int num_tiles)
    {

        allocatedSize = num_tiles;
        
        tile_gaussian_count = new MemoryBlock<uint32_t>(allocatedSize);
        tile_offset = new MemoryBlock<uint32_t>(allocatedSize + 1); // for prefix scan start from 0 and end with num_rendered
        ranges = new MemoryBlock<uint32_t>(allocatedSize * 2);
        
        
        

      
        
        
        
        
    }

    ~GaussianReorderedTileState(void)
    {
      
        delete tile_gaussian_count;
        delete tile_offset;
        delete ranges;
    }

    // Suppress the default copy constructor and assignment operator
    GaussianReorderedTileState(const GaussianReorderedTileState&);
    GaussianReorderedTileState& operator=(const GaussianReorderedTileState&);
    
    
    
    
};
#endif /* ReorderedTileState_h */
