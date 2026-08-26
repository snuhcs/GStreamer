//
//  Rasterizer.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/21/24.
//


#import <MetalKit/MetalKit.h>
#import "BaseRenderer.h"
@interface Rasterizer : BaseRenderer

- (instancetype)init ;
- (void) setView: (nonnull MTKView* )view;
//-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;

@end


