//
//  SpaceTimeGaussianScene.cpp
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/27/24.
//

#include "SpaceTimeGaussianScene.h"
#include "Utils/happly.h"


SpaceTimeGaussianScene::SpaceTimeGaussianScene(){
    means3D = new MemoryBlock<float>(0);
    opacities = new MemoryBlock<float>(0);
    scales = new MemoryBlock<float>(0);
    rotations = new MemoryBlock<float>(0);
    
    //# STgs
    rays = new MemoryBlock<float>(0);
    trbf_center = new MemoryBlock<float>(0);
    trbf_scale = new MemoryBlock<float>(0);
    motions = new MemoryBlock<float>(0);
    omegas = new MemoryBlock<float>(0);
    features = new MemoryBlock<float>(0);
    
    // rays

    num_points = 0;

}

SpaceTimeGaussianScene::~SpaceTimeGaussianScene() {
    delete means3D;
    delete opacities;
    delete scales;
    delete rotations;
    delete rays;
    delete trbf_center;
    delete trbf_scale;
    delete motions;
    delete omegas;
    delete features;
}


SpaceTimeGaussianScene::SpaceTimeGaussianScene(const char* path){
    means3D = new MemoryBlock<float>(0);
    opacities = new MemoryBlock<float>(0);
    scales = new MemoryBlock<float>(0);
    rotations = new MemoryBlock<float>(0);
    
    //# STgs
    rays = new MemoryBlock<float>(0);
    trbf_center = new MemoryBlock<float>(0);
    trbf_scale = new MemoryBlock<float>(0);
    motions = new MemoryBlock<float>(0);
    omegas = new MemoryBlock<float>(0);
    features = new MemoryBlock<float>(0);
    open(path);
}


void SpaceTimeGaussianScene::open(const std::string& path){
    // Load model
    std::cout << "Loading model..." << std::endl;

    happly::PLYData plyIn(path, true);

    std::vector<float> x = plyIn.getElement("vertex").getProperty<float>("x");
    std::vector<float> y = plyIn.getElement("vertex").getProperty<float>("y");
    std::vector<float> z = plyIn.getElement("vertex").getProperty<float>("z");

    num_points = x.size();
    means3D->Resize(num_points * 3);
    float* means3D_cpu = means3D->GetData();
    for(int i = 0 ; i < num_points ; i++){
        means3D_cpu[i * 3 + 0] = x[i];
        means3D_cpu[i * 3 + 1] = y[i];
        means3D_cpu[i * 3 + 2] = z[i];
    }


    std::vector<float> opacity = plyIn.getElement("vertex").getProperty<float>("opacity");

    opacities->Resize(num_points);
    float* opacities_cpu = opacities->GetData();
    for(int i = 0 ; i < num_points ; i++){
        opacities_cpu[i] = 1 / (1 + exp(-opacity[i]));
    }

    

    std::vector<float> scales_0 = plyIn.getElement("vertex").getProperty<float>("scale_0");
    std::vector<float> scales_1 = plyIn.getElement("vertex").getProperty<float>("scale_1");
    std::vector<float> scales_2 = plyIn.getElement("vertex").getProperty<float>("scale_2");

    scales->Resize(num_points * 3);
    float* scales_cpu = scales->GetData();
    for(int i = 0 ; i < num_points ; i++){
        scales_cpu[i * 3 + 0] = exp(scales_0[i]);
        scales_cpu[i * 3 + 1] = exp(scales_1[i]);
        scales_cpu[i * 3 + 2] = exp(scales_2[i]);
    }

    

    std::vector<float> rot_0 = plyIn.getElement("vertex").getProperty<float>("rot_0");
    std::vector<float> rot_1 = plyIn.getElement("vertex").getProperty<float>("rot_1");
    std::vector<float> rot_2 = plyIn.getElement("vertex").getProperty<float>("rot_2");
    std::vector<float> rot_3 = plyIn.getElement("vertex").getProperty<float>("rot_3");

    rotations->Resize(num_points * 4);
    float* rotations_cpu = rotations->GetData();

    float rot_max[4] = {0, 0, 0, 0};
    float rot_min[4] = {10000, 10000, 10000, 10000};
    for(int i = 0 ; i < num_points ; i++){
        rotations_cpu[i * 4 + 0] = rot_0[i];
        rotations_cpu[i * 4 + 1] = rot_1[i];
        rotations_cpu[i * 4 + 2] = rot_2[i];
        rotations_cpu[i * 4 + 3] = rot_3[i];
        float norm = sqrt(rot_0[i] * rot_0[i] + rot_1[i] * rot_1[i] + rot_2[i] * rot_2[i] + rot_3[i] * rot_3[i]);
        if(norm > 0.0){
            rotations_cpu[i * 4 + 0] /= norm;
            rotations_cpu[i * 4 + 1] /= norm;
            rotations_cpu[i * 4 + 2] /= norm;
            rotations_cpu[i * 4 + 3] /= norm;
        }
    }

    
    //# Read STgs
    // TrbfCenter
    std::vector<float> ply_trbf_center = plyIn.getElement("vertex").getProperty<float>("trbf_center");
    trbf_center->Resize(num_points);
    float* trbf_center_cpu = trbf_center->GetData();
    for(int i = 0 ; i < num_points ; i++){
        trbf_center_cpu[i] = ply_trbf_center[i];
    }
   // printf("trbf_center: %f\n", trbf_center_cpu[0]);

    //# TrbfScale
    std::vector<float> ply_trbf_scale = plyIn.getElement("vertex").getProperty<float>("trbf_scale");
    trbf_scale->Resize(num_points);
    float* trbf_scale_cpu = trbf_scale->GetData();
    for(int i = 0 ; i < num_points ; i++){
        trbf_scale_cpu[i] = ply_trbf_scale[i];
    }
   // printf("trbf_scale: %f\n", trbf_scale_cpu[0]);

    
    // Handling motion properties
    std::vector<std::vector<float>> motion_ply(9);
    for (int i = 0; i < 9; i++) {
        motion_ply[i] = plyIn.getElement("vertex").getProperty<float>("motion_" + std::to_string(i));
    }
    motions->Resize(num_points * 9);
    float* motion_cpu = motions->GetData();
    for(int i = 0 ; i < num_points ; i++){
        for(int j = 0 ; j < 9 ; j++){
            motion_cpu[i * 9 + j] = motion_ply[j][i];
        }
    }
   // printf("motion: %f %f %f %f %f %f %f %f %f\n", motion_cpu[0], motion_cpu[1], motion_cpu[2], motion_cpu[3], motion_cpu[4], motion_cpu[5], motion_cpu[6], motion_cpu[7], motion_cpu[8]);

    // Handling omega properties
    std::vector<std::vector<float>> omegas_ply(4);
    for (int i = 0; i < 4; i++) {
        omegas_ply[i] = plyIn.getElement("vertex").getProperty<float>("omega_" + std::to_string(i));
    }
    omegas->Resize(num_points * 4);
    float* omegas_cpu = omegas->GetData();
    for(int i = 0 ; i < num_points ; i++){
        for(int j = 0 ; j < 4 ; j++){
            omegas_cpu[i * 4 + j] = omegas_ply[j][i];
        }
    }
   // printf("omega: %f %f %f %f\n", omegas_cpu[0], omegas_cpu[1], omegas_cpu[2], omegas_cpu[3]);

    // Handling diffuse color properties (f_dc expanded to f_dc_5)
    std::vector<std::vector<float>> f_dc_ply(6);
    for (int i = 0; i < 6; i++) {
        f_dc_ply[i] = plyIn.getElement("vertex").getProperty<float>("f_dc_" + std::to_string(i));
    }
    // Handling force tensor properties (f_t expanded)
    std::vector<std::vector<float>> f_t_ply(3);
    for (int i = 0; i < 3; i++) {
        f_t_ply[i] = plyIn.getElement("vertex").getProperty<float>("f_t_" + std::to_string(i));
    }
    
    features->Resize(num_points * 9);
    float* features_cpu = features->GetData();
    for(int i = 0 ; i < num_points ; i++){
        for(int j = 0 ; j < 6 ; j++){
            features_cpu[i * 9 + j] = f_dc_ply[j][i];
        }
        for(int j = 0 ; j <3 ; j++){
            features_cpu[i * 9 + 6 + j] = f_t_ply[j][i];
        }
        
    }
    //printf("f_dc: %f %f %f %f %f %f\n", features_dc_cpu[0], features_dc_cpu[1], features_dc_cpu[2], features_dc_cpu[3], features_dc_cpu[4], features_dc_cpu[5]);
    

    


    //model = new Model(path);
    std::cout << "Done." << std::endl;
}


