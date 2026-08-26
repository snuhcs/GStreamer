//
//  SpaceTimeSortedTileHalfFusedRenderer.h
//  3d-gaussian-streaming-client
//
//  Created by Hyunwoo Jung on 8/29/24.
//

#ifndef SpaceTimeSortedTileHalfFusedRenderer_h
#define SpaceTimeSortedTileHalfFusedRenderer_h

#import <MetalKit/MetalKit.h>
#import "BaseRenderer.h"

@interface SpaceTimeSortedTileHalfFusedRenderer : BaseRenderer

- (instancetype)init ;
- (void) setView: (nonnull MTKView* )view;
//-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;

@end

#endif /* SpaceTimeSortedTileHalfFusedRenderer_h */
