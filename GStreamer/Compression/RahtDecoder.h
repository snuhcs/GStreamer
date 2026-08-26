//
//  RahtDecoder.hpp
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//

#pragma once

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <limits>
#include <cassert>
#include "RlgrHandler.h"


class RahtDecoder {
public:
RahtDecoder(){}
~RahtDecoder(){}
void run(std::shared_ptr<float[]> means3D, RlgrHandler* f, float* feature_min, float* feature_max, int num_points, int num_attrs, double Qstep, std::vector<float>& output);
};
