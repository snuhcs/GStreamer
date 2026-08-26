//
//  GeomState.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/23/24.
//

#ifndef GeomState_h
#define GeomState_h



#include "Utils/MemoryBlock.h"
#include "ShaderTypes.h"
class GaussianGeomState{
private:
    
    MemoryBlock<char> *clamped;
    MemoryBlock<float> *radii;
    MemoryBlock<float> *means2D;
    MemoryBlock<uint32_t> *depths;
    MemoryBlock<float> *cov3D;
    MemoryBlock<float> *rgb;
    MemoryBlock<float> *conic_opacity;
    MemoryBlock<uint32_t> *tiles_touched;
    MemoryBlock<uint32_t> *point_offsets;
    //MemoryBlock<uint32_t> *sorted_index;
    
    MemoryBlock<uint32_t> *rect_min;
    MemoryBlock<uint32_t> *rect_max;
    
   // MemoryBlock<zItem> *depth_idx;
    
    MemoryDeviceType memoryType;
    
    
    
public:
    inline char *GetClampedData(void) {return clamped->GetData();}
    inline const char *GetClampedData(void) const {return clamped->GetData();}
    
    inline float *GetRadiiData(void) {return radii->GetData();}
    inline const float *GetRadiiData(void) const {return radii->GetData();}
    
    inline float *GetMeans2DData(void) {return means2D->GetData();}
    inline const float *GetMeans2DData(void) const {return means2D->GetData();}
    
    inline uint32_t *GetDepthsData(void) {return depths->GetData();}
    inline const uint32_t *GetDepthsData(void) const {return depths->GetData();}
    
    inline float *GetCov3DData(void) {return cov3D->GetData();}
    inline const float *GetCov3DData(void) const {return cov3D->GetData();}
    
    
    
    inline float *GetRgbData(void) {return rgb->GetData();}
    inline const float *GetRgbData(void) const {return rgb->GetData();}
    
    inline float *GetConicOpacityData(void) {return conic_opacity->GetData();}
    inline const float *GetConicOpacityData(void) const {return conic_opacity->GetData();}
    
    inline uint32_t *GetTilesTouchedData(void) {return tiles_touched->GetData();}
    inline const uint32_t *GetTilesTouchedData(void) const {return tiles_touched->GetData();}
    
    inline uint32_t *GetPointOffsetsData(void) {return point_offsets->GetData();}
    inline const uint32_t *GetPointOffsetsData(void) const {return point_offsets->GetData();}
    
    inline uint32_t *GetRectMinData(void) {return rect_min->GetData();}
    inline const uint32_t *GetRectMinData(void) const {return rect_min->GetData();}
    inline uint32_t *GetRectMaxData(void) {return rect_max->GetData();}
    inline const uint32_t *GetRectMaxData(void) const {return rect_max->GetData();}
    
   // inline uint32_t* GetSortedIndexData(void) {return sorted_index->GetData();}
  //  inline const uint32_t* GetSortedIndexData(void) const {return sorted_index->GetData();}
    
    
  //  inline zItem* GetZItemData(void){return depth_idx->GetData();}
 //   inline const zItem* GetZItemData(void) const{return depth_idx->GetData();}
  
    const void* GetClampedData_MB() const { return clamped->GetMetalBuffer(); }
    const void* GetRadiiData_MB() const { return radii->GetMetalBuffer(); }
    const void* GetMeans2DData_MB() const { return means2D->GetMetalBuffer(); }
    const void* GetDepthsData_MB() const { return depths->GetMetalBuffer(); }
    const void* GetCov3DData_MB() const { return cov3D->GetMetalBuffer(); }
    const void* GetRgbData_MB() const { return rgb->GetMetalBuffer(); }
    const void* GetConicOpacityData_MB() const { return conic_opacity->GetMetalBuffer(); }
    const void* GetTilesTouchedData_MB() const { return tiles_touched->GetMetalBuffer(); }
    const void* GetPointOffsetsData_MB() const { return point_offsets->GetMetalBuffer();}
    const void* GetRectMinData_MB() const { return rect_min->GetMetalBuffer();}
    const void* GetRectMaxData_MB() const { return rect_max->GetMetalBuffer();}
  //  const void* GetSortedIndexData_MB() const { return sorted_index->GetMetalBuffer();}
    
  //  const void* GetZItemData_MB() const { return depth_idx->GetMetalBuffer();}
    
    int allocatedSize;
    
    GaussianGeomState(int noSplats)
    {

        allocatedSize = noSplats;

        clamped = new MemoryBlock<char>(allocatedSize * 4);
        radii = new MemoryBlock<float>(allocatedSize);
        means2D = new MemoryBlock<float>(allocatedSize * 2);
        depths = new MemoryBlock<uint32_t>(allocatedSize);
        cov3D = new MemoryBlock<float>(allocatedSize * 6);
        rgb = new MemoryBlock<float>(allocatedSize * 3);
        conic_opacity = new MemoryBlock<float>(allocatedSize * 4);
        tiles_touched = new MemoryBlock<uint32_t>(allocatedSize);
        point_offsets = new MemoryBlock<uint32_t>(allocatedSize);
        
        rect_min = new MemoryBlock<uint32_t>(allocatedSize * 2);
        rect_max = new MemoryBlock<uint32_t>(allocatedSize * 2);
        
    //    sorted_index = new MemoryBlock<uint32_t>(allocatedSize);

        
       // depth_idx = new MemoryBlock<zItem>(allocatedSize);
        
        
        
        
    }

    ~GaussianGeomState(void)
    {
        delete clamped;
        delete radii;
        delete means2D;
        delete depths;
        delete cov3D;
        delete rgb;
        delete conic_opacity;
        delete tiles_touched;
        delete point_offsets;
        
        delete rect_min;
        delete rect_max;
      //  delete sorted_index;
      //  delete depth_idx;
    }

    // Suppress the default copy constructor and assignment operator
    GaussianGeomState(const GaussianGeomState&);
    GaussianGeomState& operator=(const GaussianGeomState&);
    
    
    
    
};

#endif /* GaussianGeomState_h */

