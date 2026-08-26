//
//  TileRenderer.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/27/24.
//

#ifndef TileRenderer_h
#define TileRenderer_h



#import <MetalKit/MetalKit.h>
#import "BaseRenderer.h"

@interface TileRenderer : BaseRenderer

- (instancetype)init ;
- (void) setView: (nonnull MTKView* )view;
//-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;

@end

#endif /* TileRenderer_h */
