//
//  GaussianScene.hpp
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/23/24.
//

#ifndef GaussianScene_hpp
#define GaussianScene_hpp

#include <stdio.h>



#include <string>
#include <vector>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <math.h>
#include "Utils/MemoryBlock.h"

class GaussianScene {
public:
    
    GaussianScene();
    explicit GaussianScene(const char* path);
    ~GaussianScene();

    // Open Ply file
    void open(const std::string& path);


    float* getMeans3d(){return means3D->GetData();}
    float* getOpacities(){return opacities->GetData();}
    float* getScales(){return scales->GetData();}
    float* getRotations(){return rotations->GetData();}
    float* getShs(){return shs->GetData();}
    int getNumPoints(){return num_points;}
    

    const void* getMeans3D_MB() const { return means3D->GetMetalBuffer();}
    const void* getOpacities_MB() const { return opacities->GetMetalBuffer();}
    const void* getScales_MB() const {return scales->GetMetalBuffer();}
    const void* getRotations_MB() const {return rotations->GetMetalBuffer();}
    const void* getShs_MB() const {return shs->GetMetalBuffer();}
    



private:

    int num_points;
    MemoryBlock<float>* means3D;
    MemoryBlock<float>* opacities;
    MemoryBlock<float>* scales;
    MemoryBlock<float>* rotations;
    MemoryBlock<float>* shs;

    
    int active_sh_degree;
    int max_sh_degree = 3;

    



    
};


#endif /* GaussianScene_hpp */
