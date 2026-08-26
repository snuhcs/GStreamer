//
//  MetalView.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/22/24.
//

#ifndef MetalView_h
#define MetalView_h


#import <MetalKit/MetalKit.h>
#import <TargetConditionals.h>

#if TARGET_OS_OSX
typedef NSEvent InputEvent;
#elif TARGET_OS_IPHONE
typedef UIGestureRecognizer InputEvent;
#endif

@interface MetalView : MTKView

// Benchmark hook: called once per presented frame with the interval (seconds)
// since the previous presented frame. Skipped draws (no free drawable) are not
// reported, but their time is included in the interval, so 1/interval matches
// the true presentation rate. The first frame after resetFrameTiming only
// establishes the reference timestamp and does not fire the callback.
@property (nonatomic, copy) void (^onFramePresented)(double frameInterval);
- (void)resetFrameTiming;

#if TARGET_OS_OSX

@property (nonatomic, copy) void (^onKeyUpCallback)(InputEvent *);
@property (nonatomic, copy) void (^onKeyDownCallback)(InputEvent *);
@property (nonatomic, copy) void (^onMouseDraggedCallback)(InputEvent *);

- (MetalView *)onKeyDown:(void (^)(InputEvent *))eventCallback;
- (MetalView *)onKeyUp:(void (^)(InputEvent *))eventCallback;
- (MetalView *)onMouseDragged:(void (^)(InputEvent *))eventCallback;
#elif TARGET_OS_IPHONE
@property (nonatomic, copy) void (^onRotateCallback)(InputEvent *);
@property (nonatomic, copy) void (^onZoomCallback)(InputEvent *);

- (MetalView *)onRotate:(void (^)(InputEvent *))eventCallback;
- (MetalView *)onZoom:(void (^)(InputEvent *))eventCallback;
#endif

@end


#endif /* MetalView_h */


