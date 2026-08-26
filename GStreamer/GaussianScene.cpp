//
//  GaussianScene.cpp
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/23/24.
//

#include "GaussianScene.h"
#include "Utils/happly.h"


GaussianScene::GaussianScene(){
    means3D = new MemoryBlock<float>(0);
    opacities = new MemoryBlock<float>(0);
    scales = new MemoryBlock<float>(0);
    rotations = new MemoryBlock<float>(0);
    shs = new MemoryBlock<float>(0);
    
    num_points = 0;

}


GaussianScene::GaussianScene(const char* path){
    means3D = new MemoryBlock<float>(0);
    opacities = new MemoryBlock<float>(0);
    scales = new MemoryBlock<float>(0);
    rotations = new MemoryBlock<float>(0);
    shs = new MemoryBlock<float>(0);
    
    num_points = 0;
    
    open(path);
}

GaussianScene::~GaussianScene() {
    delete means3D;
    delete opacities;
    delete scales;
    delete rotations;
    delete shs;
}

void GaussianScene::open(const std::string& path){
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


    printf("scales: %f %f %f\n", scales_cpu[0], scales_cpu[1], scales_cpu[2]);

    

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

   

    
    int len_sh = 3*(max_sh_degree + 1)*(max_sh_degree + 1);
    int len_extras = len_sh - 3;

    std::vector<float> f_dc_0 = plyIn.getElement("vertex").getProperty<float>("f_dc_0");
    std::vector<float> f_dc_1 = plyIn.getElement("vertex").getProperty<float>("f_dc_1");
    std::vector<float> f_dc_2 = plyIn.getElement("vertex").getProperty<float>("f_dc_2");

    shs->Resize(num_points * (3 + len_extras));
    float* shs_cpu = shs->GetData();

    for(int i = 0 ; i < num_points ; i++){

        shs_cpu[i * len_sh + 0] = f_dc_0[i];
        shs_cpu[i * len_sh + 1] = f_dc_1[i];
        shs_cpu[i * len_sh + 2] = f_dc_2[i];
    }


  
    for(int i = 0 ; i < 15 ; i++){
        std::vector<float> f_rest_cur_0 = plyIn.getElement("vertex").getProperty<float>("f_rest_" + std::to_string(i));
        std::vector<float> f_rest_cur_1 = plyIn.getElement("vertex").getProperty<float>("f_rest_" + std::to_string(15 + i));
        std::vector<float> f_rest_cur_2 = plyIn.getElement("vertex").getProperty<float>("f_rest_" + std::to_string(30 + i));

        for(int j = 0 ; j < num_points ; j++){
            shs_cpu[j * len_sh + 3 + 3 * i] = f_rest_cur_0[j];
            shs_cpu[j * len_sh + 3 + 3 * i + 1] = f_rest_cur_1[j];
            shs_cpu[j * len_sh + 3 + 3 * i + 2] = f_rest_cur_2[j];
        }
    }

    //model = new Model(path);
    std::cout << "Done." << std::endl;
}



