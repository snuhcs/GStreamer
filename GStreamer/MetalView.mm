//
//  MetalView.m
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/22/24.
//

#import <Foundation/Foundation.h>
#import <TargetConditionals.h>
#import <QuartzCore/QuartzCore.h>
#import "MetalView.h"



@implementation MetalView
{
    CATextLayer* _fpsLayer;
    CFTimeInterval _fpsWindowStart;
    NSUInteger _fpsFrameCount;
    CFTimeInterval _lastPresentedFrameTime;
}

- (void)resetFrameTiming {
    _lastPresentedFrameTime = 0;
    _fpsWindowStart = 0;
    _fpsFrameCount = 0;
}

- (instancetype)initWithFrame:(CGRect)frame {
    self = [super initWithFrame:frame];
#if TARGET_OS_IPHONE
    if (self) {
        [self setupGestureRecognizers];
    }

#endif
    return self;
}

// Called by MTKView's display loop, which then invokes the render delegate.
// While the renderer blocks the main thread, queued-up draw calls find no free
// drawable and the delegate early-returns in well under a millisecond — those
// must not be counted as presented frames. So a draw only counts when the
// delegate actually spent time rendering, and FPS is frames / elapsed over a
// half-second window rather than an average of instantaneous rates.
- (void)draw {
    CFTimeInterval start = CACurrentMediaTime();
    [super draw];
    CFTimeInterval now = CACurrentMediaTime();

    if (now - start >= 0.002) {
        _fpsFrameCount++;
        if (self.onFramePresented) {
            if (_lastPresentedFrameTime > 0) {
                self.onFramePresented(now - _lastPresentedFrameTime);
            }
            _lastPresentedFrameTime = now;
        }
    }

    if (_fpsWindowStart <= 0) {
        _fpsWindowStart = now;
        _fpsFrameCount = 0;
        return;
    }

    CFTimeInterval elapsed = now - _fpsWindowStart;
    if (elapsed < 0.5) return;

    if (_fpsFrameCount == 0) {
        // nothing presented this window (e.g. view paused); keep waiting but
        // don't let the window grow unbounded
        if (elapsed > 2.0) _fpsWindowStart = now;
        return;
    }

    double fps = _fpsFrameCount / elapsed;
    _fpsWindowStart = now;
    _fpsFrameCount = 0;
    [self updateFpsOverlay:fps];
}

- (void)updateFpsOverlay:(double)fps {

    [CATransaction begin];
    [CATransaction setDisableActions:YES];

    if (!_fpsLayer) {
        _fpsLayer = [CATextLayer layer];
        _fpsLayer.font = (__bridge CFTypeRef)@"Menlo-Bold";
        _fpsLayer.fontSize = 13.0;
        _fpsLayer.alignmentMode = kCAAlignmentCenter;
        _fpsLayer.cornerRadius = 4.0;

        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGFloat white[] = {1.0, 1.0, 1.0, 1.0};
        CGFloat blackTranslucent[] = {0.0, 0.0, 0.0, 0.55};
        CGColorRef fg = CGColorCreate(srgb, white);
        CGColorRef bg = CGColorCreate(srgb, blackTranslucent);
        _fpsLayer.foregroundColor = fg;
        _fpsLayer.backgroundColor = bg;
        CGColorRelease(fg);
        CGColorRelease(bg);
        CGColorSpaceRelease(srgb);

        [self.layer addSublayer:_fpsLayer];
    }

    CGFloat scale = 2.0;
#if TARGET_OS_OSX
    if (self.window) scale = self.window.backingScaleFactor;
#elif TARGET_OS_IPHONE
    scale = self.contentScaleFactor;
#endif
    _fpsLayer.contentsScale = scale;

    // pin to the bottom-right corner
    const CGFloat w = 88.0, h = 20.0, margin = 10.0;
    CGRect bounds = self.bounds;
    CGFloat x = bounds.size.width - w - margin;
#if TARGET_OS_OSX
    // non-flipped layer geometry: y = 0 is the bottom edge
    CGFloat y = self.isFlipped ? bounds.size.height - h - margin : margin;
#else
    CGFloat y = bounds.size.height - h - margin;
#endif
    _fpsLayer.frame = CGRectMake(x, y, w, h);
    _fpsLayer.string = [NSString stringWithFormat:@"%.1f FPS", fps];

    [CATransaction commit];
}




- (BOOL)acceptsFirstResponder {
    return YES;
}

#if TARGET_OS_OSX

- (void)keyDown:(InputEvent *)event {
    if (self.onKeyDownCallback) {
        self.onKeyDownCallback(event);
    }
}

- (void)keyUp:(InputEvent *)event {
    if (self.onKeyUpCallback) {
        self.onKeyUpCallback(event);
    }
}

- (void)mouseDragged:(InputEvent *)event {
    if (self.onMouseDraggedCallback) {
        self.onMouseDraggedCallback(event);
    }
}

- (MetalView *)onKeyDown:(void (^)(InputEvent *))eventCallback {
    self.onKeyDownCallback = [eventCallback copy];
    return self;
}

- (MetalView *)onKeyUp:(void (^)(InputEvent *))eventCallback {
    self.onKeyUpCallback = [eventCallback copy];
    return self;
}

- (MetalView *)onMouseDragged:(void (^)(InputEvent *))eventCallback {
    self.onMouseDraggedCallback = [eventCallback copy];
    return self;
}
#elif TARGET_OS_IPHONE


- (void)setupGestureRecognizers {
    // Single finger drag for rotation
    UIPanGestureRecognizer *rotationRecognizer = [[UIPanGestureRecognizer alloc] initWithTarget:self action:@selector(handleRotation:)];
    rotationRecognizer.minimumNumberOfTouches = 1;
    rotationRecognizer.maximumNumberOfTouches = 1;
    [self addGestureRecognizer:rotationRecognizer];
    
    // Pinch for zoom
    UIPinchGestureRecognizer *pinchRecognizer = [[UIPinchGestureRecognizer alloc] initWithTarget:self action:@selector(handlePinch:)];
    [self addGestureRecognizer:pinchRecognizer];
}

- (void)handleRotation:(UIPanGestureRecognizer *)recognizer {
    if (recognizer.state == UIGestureRecognizerStateChanged) {
        CGPoint velocity = [recognizer velocityInView:self];
        if (self.onRotateCallback) {
            self.onRotateCallback(recognizer);
        }
    }
}

- (void)handlePinch:(UIPinchGestureRecognizer *)recognizer {
    if (recognizer.state == UIGestureRecognizerStateChanged || recognizer.state == UIGestureRecognizerStateBegan) {
        CGFloat scale = recognizer.scale;
        if (self.onZoomCallback) {
            self.onZoomCallback(recognizer);
            recognizer.scale = 1.0;  // Reset scale
        }
    }
}

- (MetalView *)onRotate:(void (^)(CGPoint))eventCallback {
    self.onRotateCallback = [eventCallback copy];
    return self;
}

- (MetalView *)onZoom:(void (^)(CGFloat))eventCallback {
    self.onZoomCallback = [eventCallback copy];
    return self;
}

#endif

@end

