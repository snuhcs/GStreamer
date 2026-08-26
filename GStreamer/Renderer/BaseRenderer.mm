//
//  BaseRenderer.m
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/27/24.
//

#import <simd/simd.h>
#import <MetalKit/MetalKit.h>
#import "BaseRenderer.h"
#import "GaussianScene.h"
#import "MetalView.h"

#include <string>
#include <vector>
#include <cmath>

// Main class performing the rendering
@implementation BaseRenderer
{
    // Insertion-ordered per-stage samples (one value per frame per stage)
    std::vector<std::pair<std::string, std::vector<double>>> _stats;
    double _frameGpuTime;
}

- (void) statAdd:(NSString*)name value:(double)value {
    std::string key = [name UTF8String];
    for (auto& entry : _stats) {
        if (entry.first == key) {
            entry.second.push_back(value);
            return;
        }
    }
    _stats.push_back({key, {value}});
}

- (void) frameGpuReset {
    _frameGpuTime = 0;
}

- (void) frameGpuAccum:(id<MTLCommandBuffer>)commandBuffer stat:(NSString*)name {
    [self frameGpuAdd:[commandBuffer GPUEndTime] - [commandBuffer GPUStartTime] stat:name];
}

- (void) frameGpuAdd:(double)seconds stat:(NSString*)name {
    _frameGpuTime += seconds;
    [self statAdd:name value:seconds];
}

- (double) frameGpuTotal {
    return _frameGpuTime;
}

- (void) statPrintSummaryAndReset {
    printf("===== PROFILE SUMMARY (%s) =====\n", [NSStringFromClass([self class]) UTF8String]);
    printf("%-28s %6s %12s %12s\n", "stage", "n", "avg(ms)", "std(ms)");
    for (auto& entry : _stats) {
        const std::vector<double>& v = entry.second;
        if (v.empty()) continue;
        double sum = 0;
        for (double x : v) sum += x;
        double avg = sum / v.size();
        double var = 0;
        for (double x : v) var += (x - avg) * (x - avg);
        double std_dev = std::sqrt(var / v.size());
        printf("%-28s %6zu %12.3f %12.3f\n", entry.first.c_str(), v.size(), avg * 1000.0, std_dev * 1000.0);
    }
    printf("================================\n");
    _stats.clear();
}

- (instancetype)init {
    if (self = [super init]) {
        // Define initial values for the camera

     
        /*simd_float3 initialPosition = {-4.5230455, 1.6837494, 3.0467465}; // Set initial position
        simd_float3 initialRot0 = {0.697320, 0.127797, 0.705275};     // Right vector
        simd_float3 initialRot1 = {-0.069376, 0.991391, -0.111048};     // Up vector
        simd_float3 initialRot2 = {-0.713394, 0.028507, 0.700183};     // Forward vector
        float initialFx = 1.487091;//730.199280;                       // Focal length x
        float initialFy = 1.209241;//727.992493;
       
     
   
        // orig 3dgs Test camera: 2011 2684 1.487091 1.209241
        Camera *camera = [[Camera alloc] initWithWidth:2684 height:2011 position:initialPosition rot0:initialRot0 rot1:initialRot1 rot2:initialRot2 fx:initialFx fy:initialFy];
        
        */

     
    
        simd_float3 initialPosition = {0.443965, -1.103503, -0.349928};// {-4.5230455, 1.6837494, 3.0467465}; // Set initial position
        simd_float3 initialRot0 = {0.994349, -0.021732, 0.103911}; //  {0.697320, 0.127797, 0.705275};     // Right vector
        simd_float3 initialRot1 = {0.021133, 0.999753, 0.006867};//{-0.069376, 0.991391, -0.111048};     // Up vector
        simd_float3 initialRot2 = {-0.104034, -0.004632, 0.994563};//{-0.713394, 0.028507, 0.700183};     // Forward vector
        float initialFx = 1.493505;//730.199280;                       // Focal length x
        float initialFy = 1.213594;//727.992493;
       
      
       // image height width tan fovx y: 2028 2704 1.493505 1.213594

   
        
        Camera *camera = [[Camera alloc] initWithWidth:2704 height:2028 position:initialPosition rot0:initialRot0 rot1:initialRot1 rot2:initialRot2 fx:initialFx fy:initialFy];
        
      
        self.camera = camera;
     
      
    
        
    }
    return self;
}



-(void) goForward{
    self.camera.position += 0.1 * [self.camera getDirection];
}

-(void) goBackward{
    self.camera.position -= 0.1 * [self.camera getDirection];
}

-(void) goRight{
    self.camera.position += 0.1 * [self.camera getRight];
}

-(void) goLeft{
    self.camera.position -= 0.1 * [self.camera getRight];
}

-(void) resetToHorizontal{
    [self.camera resetToHorizontal];
}

-(void) rotateCameraDeltaX:(float) deltaX deltaY:(float)deltaY{
    float xAngle = deltaX / 200.0 * M_PI;
    float yAngle = -deltaY / 400.0 * M_PI;
    
    [self.camera rotateHorizontallyWithAngle:xAngle pivot:self.camera.position + [self.camera getDirection] * 4.0];
    [self.camera rotateVerticallyWithAngle:yAngle pivot:self.camera.position + [self.camera getDirection] * 4.0];
    
   
}
- (void)drawInMTKView:(nonnull MTKView *)view {
}

- (void) setView:(nonnull MTKView*) view {
    // concrete renderers override
}


- (void)mtkView:(nonnull MTKView *)view drawableSizeWillChange:(CGSize)size {
    MetalView *mv = (MetalView *)view;
        if ([mv isKindOfClass:[MetalView class]]) {
            __weak typeof(self) weakSelf = self;
#if TARGET_OS_OSX
            [mv onKeyDown:^(InputEvent *event) {
                NSString *keyPressed = [event characters];
                if ([keyPressed isEqualToString:@"w"]) {
                    [weakSelf goForward];
                    [view draw];
                } else if ([keyPressed isEqualToString:@"s"]) {
                    [weakSelf goBackward];
                    [view draw];
                } else if ([keyPressed isEqualToString:@"d"]) {
                    [weakSelf goRight];
                    [view draw];
                } else if ([keyPressed isEqualToString:@"a"]) {
                    [weakSelf goLeft];
                    [view draw];
                } else if ([keyPressed isEqualToString:@"x"]) {
                    [weakSelf resetToHorizontal];
                    [view draw];
                }
            }];

            [mv onMouseDragged:^(InputEvent *event) {
                CGFloat deltaX = [event deltaX];
                CGFloat deltaY = [event deltaY];
                [weakSelf rotateCameraDeltaX:(float)deltaX deltaY:(float)deltaY];
                [view draw];
            }];
#elif TARGET_OS_IPHONE
            [mv onRotate:^(InputEvent *event) {
                
                UIPanGestureRecognizer* recognizer = (UIPanGestureRecognizer *)event;
                CGPoint velocity = [recognizer velocityInView:mv];
                CGFloat deltaX = velocity.x;
                CGFloat deltaY = velocity.y;
                [weakSelf rotateCameraDeltaX:(float)deltaX deltaY:(float)deltaY];
                [view draw];

                // Adjust camera or object rotation based on velocity
            }];
            [mv onZoom:^(InputEvent *event) {
                UIPinchGestureRecognizer* recognizer = (UIPinchGestureRecognizer *)event;
                CGFloat scale = recognizer.scale;
                CGFloat velocity = recognizer.velocity;
                if(velocity > 0) [weakSelf goForward];
                else [weakSelf goBackward];
                
                [view draw];
                // Adjust camera zoom based on scale
            }];
            
#endif
        }

    
}

@end
