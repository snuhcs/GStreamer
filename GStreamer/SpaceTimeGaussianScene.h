//
//  SpaceTimeGaussianScene.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/27/24.
//

#ifndef SpaceTimeGaussianScene_h
#define SpaceTimeGaussianScene_h

#include <stdio.h>
#include <string>
#include <vector>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <math.h>
#include "Utils/MemoryBlock.h"

class SpaceTimeGaussianScene {
public:
    
    SpaceTimeGaussianScene();
    explicit SpaceTimeGaussianScene(const char* path);
    ~SpaceTimeGaussianScene();

    // Open Ply file
    void open(const std::string& path);


    float* getMeans3d(){return means3D->GetData();}
    float* getOpacities(){return opacities->GetData();}
    float* getScales(){return scales->GetData();}
    float* getRotations(){return rotations->GetData();}
    int getNumPoints(){return num_points;}
    
    float* getRays(){return rays->GetData();}
    float* getTrbfCenter(){return trbf_center->GetData();}
    float* getTrbfScale(){return trbf_scale->GetData();}
    float* getMotions(){return motions->GetData();}
    float* getOmegas(){return omegas->GetData();}
    float* getFeatures(){return features->GetData();}

    const void* getMeans3D_MB() const { return means3D->GetMetalBuffer();}
    const void* getOpacities_MB() const { return opacities->GetMetalBuffer();}
    const void* getScales_MB() const {return scales->GetMetalBuffer();}
    const void* getRotations_MB() const {return rotations->GetMetalBuffer();}
    
    const void* getRays_MB() const {return rays->GetMetalBuffer();}
    const void* getTrbfCenter_MB() const {return trbf_center->GetMetalBuffer();}
    const void* getTrbfScale_MB() const {return trbf_scale->GetMetalBuffer();}
    const void* getMotions_MB() const {return motions->GetMetalBuffer();}
    const void* getOmegas_MB() const {return omegas->GetMetalBuffer();}
    const void* getFeatures_MB() const {return features->GetMetalBuffer();}


private:

    int num_points;
    MemoryBlock<float>* means3D;
    MemoryBlock<float>* opacities;
    MemoryBlock<float>* scales;
    MemoryBlock<float>* rotations;
    
    // STGS
    MemoryBlock<float>* rays;
    MemoryBlock<float>* trbf_center;
    MemoryBlock<float>* trbf_scale;
    MemoryBlock<float>* motions;
    MemoryBlock<float>* omegas;
    // features_t features_dc -> integrated to features
    //MemoryBlock<float>* features_t;
    //MemoryBlock<float>* features_dc;
    MemoryBlock<float>* features;
    
    // MLP
    MemoryBlock<float>* mlp1_weights;
    MemoryBlock<float>* mlp2_weights;

    
    int active_sh_degree;
    int max_sh_degree = 3;

    



    
};


#endif /* SpaceTimeGaussianScene_h */
