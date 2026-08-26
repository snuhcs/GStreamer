//
//  Camera.h
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/22/24.
//

#ifndef Camera_h
#define Camera_h
#import <Foundation/Foundation.h>
#import <simd/simd.h>

@interface Camera : NSObject

@property (nonatomic, assign) int width;
@property (nonatomic, assign) int height;
@property (nonatomic, assign) simd_float3 position;
@property (nonatomic, assign) simd_float3 rot0;
@property (nonatomic, assign) simd_float3 rot1;
@property (nonatomic, assign) simd_float3 rot2;
@property (nonatomic, assign) float fx;
@property (nonatomic, assign) float fy;

- (instancetype)initWithWidth:(int)width height:(int)height position:(simd_float3)position rot0:(simd_float3)rot0 rot1:(simd_float3)rot1 rot2:(simd_float3)rot2 fx:(float)fx fy:(float)fy;
- (simd_float3)getRight;
- (simd_float3)getUp;
- (simd_float3)getDirection;
- (void)rotateHorizontallyWithAngle:(float)angle pivot:(simd_float3)pivot;
- (void)rotateVerticallyWithAngle:(float)angle pivot:(simd_float3)pivot;
- (void)resetToHorizontal;

@end



#endif /* Camera_h */
