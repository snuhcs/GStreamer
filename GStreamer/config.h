//
//  config.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/23/24.
//

#ifndef config_h
#define config_h

#define NUM_CHANNELS 3 // Default 3, RGB
#define BLOCK_X 16
#define BLOCK_Y 16
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define PREFIX_BLOCK_SIZE 32

#define CHANNELS 3
#define DEGREE 3
#define SH_DEGREE 16

#define SPACETIME_CHANNELS 9
#define SPACETIME_RAY_CHANNELS 6

#endif /* config_h */
