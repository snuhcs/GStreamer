//
//  SpaceTimeSortedTileHalfRenderer.h
//  3d-gaussian-streaming-client
//
//  Created by Hyunwoo Jung on 8/27/24.
//

#ifndef SpaceTimeSortedTileHalfRenderer_h
#define SpaceTimeSortedTileHalfRenderer_h

#import <MetalKit/MetalKit.h>
#import "BaseRenderer.h"

@interface SpaceTimeSortedTileHalfRenderer : BaseRenderer

- (instancetype)init ;
- (void) setView: (nonnull MTKView* )view;
//-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;

@end


#endif /* SpaceTimeSortedTileHalfRenderer_h */
