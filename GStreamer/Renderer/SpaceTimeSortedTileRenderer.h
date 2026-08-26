//
//  SpaceTimeSortedTileRenderer.h
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/12/24.
//

#ifndef SpaceTimeSortedTileRenderer_h
#define SpaceTimeSortedTileRenderer_h

#import <MetalKit/MetalKit.h>
#import "BaseRenderer.h"

@interface SpaceTimeSortedTileRenderer : BaseRenderer

- (instancetype)init ;
- (void) setView: (nonnull MTKView* )view;
//-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;

@end



#endif /* SpaceTimeSortedTileRenderer_h */
