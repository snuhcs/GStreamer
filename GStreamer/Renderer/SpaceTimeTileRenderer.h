//
//  SpaceTimeTileRenderer.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/28/24.
//

#ifndef SpaceTimeTileRenderer_h
#define SpaceTimeTileRenderer_h




#import <MetalKit/MetalKit.h>
#import "BaseRenderer.h"

@interface SpaceTimeTileRenderer : BaseRenderer

- (instancetype)init ;
- (void) setView: (nonnull MTKView* )view;
//-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;

@end

#endif /* SpaceTimeTileRenderer_h */
