//
//  SpaceTimeSortedTileFusedRenderer.h
//  3d-gaussian-streaming-client
//
//  Created by Hyunwoo Jung on 8/30/24.
//

#ifndef SpaceTimeSortedTileFusedRenderer_h
#define SpaceTimeSortedTileFusedRenderer_h

#import <MetalKit/MetalKit.h>
#import "BaseRenderer.h"

@interface SpaceTimeSortedTileFusedRenderer : BaseRenderer

- (instancetype)init ;
- (void) setView: (nonnull MTKView* )view;
//-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;

@end



#endif /* SpaceTimeSortedTileFusedRenderer_h */
