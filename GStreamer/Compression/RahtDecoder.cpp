//
//  RahtDecoder.cpp
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//

#include "RahtDecoder.h"
#include "haar3D.h"


void RahtDecoder::run(std::shared_ptr<float[]> means3D, RlgrHandler* f, float* feature_min, float* feature_max, int num_points, int num_attrs, double Qstep, std::vector<float>& output){



    double *V = new double[3 * num_points];
    uint64_t *W = new uint64_t[num_points];
    for (size_t i = 0; i < num_points; ++i) {
        V[3 * i + 0] = static_cast<double>(means3D[3 * i + 0]);
        V[3 * i + 1] = static_cast<double>(means3D[3 * i + 1]);
        V[3 * i + 2] = static_cast<double>(means3D[3 * i + 2]);
        W[i] = 1;
    }

    

    int64_t *CT = new int64_t[num_attrs * num_points];

    auto start = std::chrono::high_resolution_clock::now();

    f->rlgrRead(CT, num_points * num_attrs);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    std::cout << "RLGR decoder time: " << duration.count() << " ms" << std::endl;
    

    start = std::chrono::high_resolution_clock::now();
    std::shared_ptr<float[]> compressColumnDecoded(
    new float[num_attrs * num_points]);
    inv_haar3D(Qstep, V, CT, W, num_points, num_attrs,
             compressColumnDecoded.get());
    end = std::chrono::high_resolution_clock::now();
    duration = end - start;
    std::cout << "inv haar decoder time: " << duration.count() << " ms" << std::endl;

    output.resize(num_attrs * num_points);
    for(size_t i = 0 ; i < num_points ; i++){
        for(size_t j = 0 ; j < num_attrs; j++){
            assert(compressColumnDecoded[num_attrs * i + j] >= -1 &&
               compressColumnDecoded[num_attrs * i + j] <= 1);
            output[num_attrs * i + j] = compressColumnDecoded[num_attrs * i + j] * (feature_max[j] - feature_min[j]) + feature_min[j];
        }
    }
         
    

   // float  *C = new float[num_points * num_attrs];

   // output.resize(num_points * num_attrs);
   // inv_haar3D(Qstep, V, CT, W, num_points, num_attrs, C);

    delete [] V;
    delete [] CT;


}
