//
//  SortedTileRenderer.h
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/8/24.
//

#ifndef SortedTileRenderer_h
#define SortedTileRenderer_h

#import <MetalKit/MetalKit.h>
#import "BaseRenderer.h"

@interface SortedTileRenderer : BaseRenderer

- (instancetype)init ;
- (void) setView: (nonnull MTKView* )view;
//-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;

@end

#endif /* SortedTileRenderer_h */
