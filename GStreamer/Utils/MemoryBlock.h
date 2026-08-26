//
//  MemoryBlock.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/23/24.
//

#ifndef MemoryBlock_h
#define MemoryBlock_h


#include <stdlib.h>
#include <string.h>
#include <stdexcept>
#include <algorithm>
#include "MemoryDeviceType.h"
#include "MetalContext.h"

/** \brief
Represents memory blocks, templated on the data type
*/
template <typename T>
class MemoryBlock
{
protected:
    /** Pointer to memory on CPU host. */
    bool isAllocated_CPU, isMetalCompatible;;
    T* data_cpu;
    
    void *data_metalBuffer;


public:
    /** Total number of allocated entries in the data array. */
    size_t dataSize;

    /** Get the data pointer on CPU or GPU. */
    inline T* GetData()
    {
        return data_cpu;

    }



    /** Get the data pointer on CPU or GPU. */
    inline const T* GetData() const
    {
        return data_cpu;
    }

    


    inline const void *GetMetalBuffer() const { return data_metalBuffer; }



    /** Initialize an empty memory block of the given size,
    on CPU only or GPU only or on both. CPU might also use the
    Metal compatible allocator (i.e. with 16384 alignment).
    */
    MemoryBlock(size_t dataSize)
    {
        
        Allocate(dataSize);
        Clear();
    }
  

    /** Set all image data to the given @p defaultValue. */
    void Clear(unsigned char defaultValue = 0)
    {
        memset(data_cpu, defaultValue, dataSize * sizeof(T));
       
    }


    /** Resize a memory block, losing all old data.
    Essentially any previously allocated data is
    released, new memory is allocated.
    */
    void Resize(size_t newDataSize, bool forceReallocation = true)
    {
        if(newDataSize == dataSize) return;

        if(newDataSize > dataSize || forceReallocation)
        {
            this->Free();
            this->Allocate(newDataSize);
        }

        this->dataSize = newDataSize;
    }





    virtual ~MemoryBlock() { this->Free(); }

    /** Allocate image data of the specified size. If the
    data has been allocated before, the data is freed.
    */
    void Allocate(size_t dataSize)
    {
        Free();
        this->dataSize = dataSize;
        if (dataSize == 0) data_cpu = NULL;
        else allocateMetalData((void**)&data_cpu, (void**)&data_metalBuffer, (int)(dataSize * sizeof(T)), true);

        
       
    }

    void Free()
    {
        if (data_cpu != NULL) freeMetalData((void**)&data_cpu, (void**)&data_metalBuffer, (int)(dataSize * sizeof(T)), true);
    }

    void Swap(MemoryBlock<T>& rhs)
    {
        std::swap(this->dataSize, rhs.dataSize);
        std::swap(this->data_cpu, rhs.data_cpu);
        std::swap(this->data_metalBuffer, rhs.data_metalBuffer);
    }
        // Suppress the default copy constructor and assignment operator
        MemoryBlock(const MemoryBlock&);
        MemoryBlock& operator=(const MemoryBlock&);
};




#endif /* MemoryBlock_h */
