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


