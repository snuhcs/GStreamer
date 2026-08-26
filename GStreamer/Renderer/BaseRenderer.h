//
//  BaseRenderer.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/27/24.
//

#ifndef BaseRenderer_h
#define BaseRenderer_h

#import <Metal/Metal.h>
#import "Camera.h"

@interface BaseRenderer : NSObject <MTKViewDelegate>

@property (nonatomic, strong) Camera* camera;

- (instancetype)init ;
//-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;

// Implemented by every concrete renderer: stores the view's device and builds
// the on-screen pipeline. Declared here so callers can drive any renderer
// polymorphically (e.g. the mode-switching viewer app).
- (void) setView:(nonnull MTKView*) view;

// Per-frame profiling shared by all renderers. Stages record one sample per
// frame under a stable name; the summary prints avg/std per stage so the
// renderer variants can be compared step by step.
- (void) statAdd:(NSString*)name value:(double)value;
- (void) frameGpuReset;
- (void) frameGpuAccum:(id<MTLCommandBuffer>)commandBuffer stat:(NSString*)name;
- (void) frameGpuAdd:(double)seconds stat:(NSString*)name;
- (double) frameGpuTotal;
- (void) statPrintSummaryAndReset;





-(void) goForward;

-(void) goBackward;

-(void) goRight;

-(void) goLeft;

-(void) resetToHorizontal;

-(void) rotateCameraDeltaX:(float) deltaX deltaY:(float)deltaY;


@end


#endif /* BaseRenderer_h */
