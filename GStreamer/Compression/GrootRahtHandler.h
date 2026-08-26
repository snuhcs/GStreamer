//
//  GrootRahtHandler.hpp
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//

#ifndef GrootRahtHandler_hpp
#define GrootRahtHandler_hpp

#include <stdio.h>
#include "GrootDecoder.h"
#include "RahtDecoder.h"
#include "RlgrHandler.h"
#include "CompressionCommons.h"
#include "GaussianAttributes.h"
#include "../GaussianModel.h"

class GrootRahtHandler{
public:
    GrootRahtHandler();
    ~GrootRahtHandler(){
        delete groot_decoder;
        delete raht_decoder;
        delete rlgr_handler;
    }
    void open(const char* filename, std::shared_ptr<SpacetimeModel> model);
    void decode();
    
private:

    GrootDecoder* groot_decoder;
    RahtDecoder* raht_decoder;
    RlgrHandler* rlgr_handler;
    FrameHeader header;
    FramePayload payload;
    OctreeParams octree_params;
    GrootParams groot_params;
    RahtParams raht_params;
    int attrs_size;


};

#endif /* GrootRahtHandler_hpp */
