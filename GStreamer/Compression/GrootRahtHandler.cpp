//
//  GrootRahtHandler.cpp
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//
#include <iostream>
#include <fstream>
#include "GrootRahtHandler.h"

GrootRahtHandler::GrootRahtHandler(){
    groot_decoder = new GrootDecoder();
    raht_decoder = new RahtDecoder();
    rlgr_handler = new RlgrHandler();
}

void GrootRahtHandler::open(const char* filename, std::shared_ptr<SpacetimeModel> model){
    // set new gaussian model
        std::ifstream inFile(std::string(filename), std::ios::binary);
        if (!inFile) {
            std::cerr << "Error opening file for reading." << std::endl;
            return;
        }
    
        GaussianAttributes attributeManager;

        // Read GrootResult
        inFile.read(reinterpret_cast<char*>(&header.num_points), sizeof(header.num_points));
        inFile.read(reinterpret_cast<char*>(&header.num_attrs), sizeof(header.num_attrs));
        for(int i = 0 ; i < header.num_attrs; i++){
            int curr_attrs;
            inFile.read(reinterpret_cast<char*>(&curr_attrs), sizeof(int));
            header.attrs.push_back(curr_attrs);
        }
    
        
        attrs_size = 0;
        for(int i = 0 ; i < header.attrs.size(); i++){
            int curr_attrs = header.attrs[i];
            std::string name;
            int num_floats;
            if (attributeManager.getAttributeInfoById(curr_attrs, name, num_floats)) {
                std::cout << "ID: " << curr_attrs << ", Attribute: " << name << ", NumFloats: " << num_floats << std::endl;
                attrs_size += num_floats;
            } else {
                std::cout << "ID: " << curr_attrs << " not found." << std::endl;
            }
           
        }


        inFile.read(reinterpret_cast<char*>(&octree_params), sizeof(OctreeParams));
        inFile.read(reinterpret_cast<char*>(&groot_params), sizeof(GrootParams));
        inFile.read(reinterpret_cast<char*>(&raht_params), sizeof(RahtParams));
        payload.obb_bytes = new uint8_t[groot_params.num_breadth_bytes];
        payload.odb_bytes = new uint8_t[groot_params.num_depth_bytes];
        payload.odb_leaf_count = new int[groot_params.num_odb_start_nodes];
        payload.rlgr_bytes = new uint8_t[raht_params.rlgr_size];
        payload.feature_min = new float[attrs_size];
        payload.feature_max = new float[attrs_size];
        inFile.read(reinterpret_cast<char*>(payload.obb_bytes), sizeof(uint8_t) * groot_params.num_breadth_bytes);
        inFile.read(reinterpret_cast<char*>(payload.odb_bytes), sizeof(uint8_t) * groot_params.num_depth_bytes);
        inFile.read(reinterpret_cast<char*>(payload.odb_leaf_count), sizeof(int) * groot_params.num_odb_start_nodes);
        inFile.read(reinterpret_cast<char*>(payload.rlgr_bytes), sizeof(uint8_t) * raht_params.rlgr_size);
        inFile.read(reinterpret_cast<char*>(payload.feature_min), sizeof(float) * attrs_size);
        inFile.read(reinterpret_cast<char*>(payload.feature_max), sizeof(float) * attrs_size);

        inFile.close();
    
}

void GrootRahtHandler::decode(){
    
    std::shared_ptr<float[]> means3d_reconstruct(new float[3 * header.num_points]);

    groot_decoder->run(header.num_points, groot_params, payload.obb_bytes, payload.odb_bytes, payload.odb_leaf_count, means3d_reconstruct);
    
    auto start = std::chrono::high_resolution_clock::now();


    rlgr_handler->setBuffer(payload.rlgr_bytes, raht_params.rlgr_size);
    std::vector<float> out_features;
    raht_decoder->run(means3d_reconstruct, rlgr_handler, payload.feature_min, payload.feature_max, header.num_points, attrs_size, raht_params.qstep, out_features);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    std::cout << "RAHT decoder time: " << duration.count() << " ms" << std::endl;
    

    

    
}
