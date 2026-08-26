//
//  Camera.m
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/22/24.
//

#import <Foundation/Foundation.h>
#import "Camera.h"

@implementation Camera

- (instancetype)initWithWidth:(int)width height:(int)height position:(simd_float3)position rot0:(simd_float3)rot0 rot1:(simd_float3)rot1 rot2:(simd_float3)rot2 fx:(float)fx fy:(float)fy {
    self = [super init];
    if (self) {
        _width = width;
        _height = height;
        _position = position;
        _rot0 = rot0;
        _rot1 = rot1;
        _rot2 = rot2;
        _fx = fx;
        _fy = fy;
    }
    return self;
}

- (simd_float3)getRight {
    return simd_normalize(simd_make_float3(_rot0[0], _rot1[0], _rot2[0]));
}

- (simd_float3)getUp {
    return simd_normalize(simd_make_float3(_rot0[1], _rot1[1], _rot2[1]));
}

- (simd_float3)getDirection {
    return simd_normalize(simd_make_float3(_rot0[2], _rot1[2], _rot2[2]));
}

- (void)rotateHorizontallyWithAngle:(float)angle pivot:(simd_float3)pivot {
    
    
    simd_float3 right = [self getRight];
    simd_float3 up = [self getUp];
    simd_float3 direction = [self getDirection];
    
    simd_float3x3 P = simd_matrix(right, up, direction);
    simd_float3x3 rotationMatrix = simd_matrix((simd_float3){cosf(angle), 0.0, -sinf(angle)},
                                               (simd_float3){0.0, 1.0, 0.0},
                                               (simd_float3){sinf(angle), 0.0, cosf(angle)});
    
    simd_float3 newRight = simd_normalize(simd_mul(P, simd_mul(rotationMatrix, simd_mul(simd_transpose(P), right))));
    newRight.y = 0.0;
    simd_float3 newDirection = simd_cross(newRight, up);
    simd_float3 newUp = simd_cross(newDirection, newRight);
    
    _rot0 = simd_make_float3(newRight.x, newUp.x, newDirection.x);
    _rot1 = simd_make_float3(newRight.y, newUp.y, newDirection.y);
    _rot2 = simd_make_float3(newRight.z, newUp.z, newDirection.z);
    simd_float3 toPivot = pivot - _position;
    simd_float3 newPosition = pivot - newDirection * simd_length(toPivot);
    _position = newPosition;
}

- (void)rotateVerticallyWithAngle:(float)angle pivot:(simd_float3)pivot {
    simd_float3 right = [self getRight];
    simd_float3 up = [self getUp];
    simd_float3 direction = [self getDirection];
    
    simd_float3x3 P = simd_matrix(right, up, direction);
    simd_float3x3 rotationMatrix = simd_matrix((simd_float3){1.0, 0.0, 0.0},
                                               (simd_float3){0.0, cosf(angle), sinf(angle)},
                                               (simd_float3){0.0, -sinf(angle), cosf(angle)});
    
    simd_float3 newDirection = simd_normalize(simd_mul(P, simd_mul(rotationMatrix, simd_mul(simd_transpose(P), direction))));
    simd_float3 newRight = simd_cross(up, newDirection);
    simd_float3 newUp = simd_cross(newDirection, newRight);
    
    _rot0 = simd_make_float3(newRight.x, newUp.x, newDirection.x);
    _rot1 = simd_make_float3(newRight.y, newUp.y, newDirection.y);
    _rot2 = simd_make_float3(newRight.z, newUp.z, newDirection.z);
    
    simd_float3 toPivot = pivot - _position;
    simd_float3 newPosition = pivot - newDirection * simd_length(toPivot);
    
    _position = newPosition;
}

- (void)resetToHorizontal {
    simd_float3 newUp = (simd_float3){0.0, 1.0, 0.0};
    simd_float3 direction = [self getDirection];
    simd_float3 newDirection = simd_normalize(simd_make_float3(direction.x, 0.0, direction.z));
    simd_float3 newRight = simd_cross(newUp, newDirection);
    
    _rot0 = simd_make_float3(newRight.x, newUp.x, newDirection.x);
    _rot1 = simd_make_float3(newRight.y, newUp.y, newDirection.y);
    _rot2 = simd_make_float3(newRight.z, newUp.z, newDirection.z);
}

@end
