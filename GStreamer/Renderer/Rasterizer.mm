//
//  Rasterizer.m
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/21/24.
//

#import <simd/simd.h>
#import <MetalKit/MetalKit.h>
#import "Rasterizer.h"
#import "MetalView.h"
#import "Camera.h"
#import "ShaderTypes.h"
#import "GaussianScene.h"
#import "GeomState.h"
#import "RenderState.h"
#import "config.h"
// The max number of command buffers in flight
static const NSUInteger MaxBuffersInFlight = 3;


// Main class performing the rendering
@implementation Rasterizer
{
   // Camera* _camera;
    GaussianScene* _scene;
    
    id <MTLDevice> _device;
    id <MTLCommandQueue> _commandQueue;
    dispatch_semaphore_t _inFlightSemaphore;
    // Current buffer to fill with dynamic uniform data and set for the current frame
    uint8_t _currentBufferIndex;
   
    // Buffers used to store dynamically changing per frame data
    id <MTLBuffer> _uniformBuffers[MaxBuffersInFlight];
    id <MTLBuffer> _screenVertexBuffer;
    // Vertex descriptor for gaussians
    MTLVertexDescriptor *_defaultVertexDescriptor;
    
    // Pipeline states
    id <MTLRenderPipelineState> _renderPipelineState;
    matrix_float4x4 _projectionMatrix;
    
    id<MTLFunction> f_preprocess_device;
    id<MTLComputePipelineState> p_preprocess_device;
    
    id<MTLFunction> f_bitonic_sort_device;
    id<MTLComputePipelineState> p_bitonic_sort_device;
    
    id<MTLFunction> f_bitonic_sort_threadgroup_device;
    id<MTLComputePipelineState> p_bitonic_sort_threadgroup_device;
    
   

}

- (instancetype)init {
    if (self = [super init]) {
        _currentBufferIndex = 0;
        NSString *model_path = [[NSBundle mainBundle] pathForResource:@"gsdata/orig/coffee_martini" ofType:@"ply"];
        if (!model_path) {
            @throw [NSException exceptionWithName:@"FileNotFoundError"
                                           reason:@"Could not find ply file"
                                         userInfo:nil];
        }
        
        _scene = new GaussianScene([model_path UTF8String]);
       
        _inFlightSemaphore = dispatch_semaphore_create(MaxBuffersInFlight);
        

        float zNear = 0.01f;
        float zFar = 100.f;
        float dz = zFar - zNear;
        
        float tanHalfFovX= std::tan((self.camera.fx / 2));
        float tanHalfFovY = std::tan((self.camera.fy / 2));

        float top = tanHalfFovY * zNear;
        float bottom = -top;
        float right = tanHalfFovX * zNear;
        float left = -right;

        float z_sign = 1.0;

       
        // Creating a projection matrix
        simd_float4x4 projectionMatrix = simd_matrix(
            (simd_float4){2.0f * zNear / (right - left), 0.0f, 0.0f, 0.0f},
            (simd_float4){0.0f, 2.0f * zNear / (top - bottom), 0.0f, 0.0f},
            (simd_float4){0.0f, 0.0f, z_sign * zFar / dz, 1.0f},
            (simd_float4){0.0f, 0.0f, -zFar * zNear / dz, 0.0f}
        );
      
        
        _projectionMatrix = projectionMatrix;
        
        NSError *errors;
        f_preprocess_device = [[[MetalContext instance]library]newFunctionWithName:@"preprocess_device"];
        p_preprocess_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_preprocess_device error:&errors];
        
       
        f_bitonic_sort_device = [[[MetalContext instance]library]newFunctionWithName:@"bitonic_sort_device"];
        p_bitonic_sort_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_bitonic_sort_device error:&errors];
        
        f_bitonic_sort_threadgroup_device = [[[MetalContext instance]library]newFunctionWithName:@"bitonic_sort_threadgroup_device"];
        p_bitonic_sort_threadgroup_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_bitonic_sort_threadgroup_device error:&errors];
        
        
        Vertex vertices[] = {
                {{-1.0, -1.0, 0.0}},
                {{1.0, -1.0, 0.0}},
                {{1.0, 1.0, 0.0}},
                {{1.0, 1.0, 0.0}},
                {{-1.0, 1.0, 0.0}},
                {{-1.0, -1.0, 0.0}}
            };
        NSUInteger numVertices = sizeof(vertices) / sizeof(Vertex);

        // Create a buffer with vertex data
        _screenVertexBuffer = [[[MetalContext instance]device]newBufferWithBytes:vertices
                                                         length:sizeof(vertices)
                                                        options:MTLResourceStorageModeShared];
        
      
        
    }
    return self;
}




- (void) setView:(nonnull MTKView*) view{
    _device = view.device;
    [self loadMetalWithMetalKitView:view];
}


/// Create Metal render state objects
- (void)loadMetalWithMetalKitView:(nonnull MTKView *)view
{
    // Create and load our basic Metal state objects

    // Load all the shader files with a metal file extension in the project
    id <MTLLibrary> defaultLibrary = [_device newDefaultLibrary];

    // Create and allocate our uniform buffer objects.
    for(NSUInteger i = 0; i < MaxBuffersInFlight; i++)
    {
        // Indicate shared storage so that both the  CPU can access the buffers
        const MTLResourceOptions storageMode = MTLResourceStorageModeShared;

        _uniformBuffers[i] = [_device newBufferWithLength:sizeof(Uniforms)
                                                  options:storageMode];

        _uniformBuffers[i].label = [NSString stringWithFormat:@"UniformBuffer%lu", i];

    }
    
    // Create a vertex descriptor for our Metal pipeline. Specifies the layout of vertices the
    //   pipeline should expect.  The layout below keeps attributes used to calculate vertex shader
    //   output position separate (world position, skinning, tweening weights) separate from other
    //   attributes (texture coordinates, normals).  This generally maximizes pipeline efficiency

    _defaultVertexDescriptor = [[MTLVertexDescriptor alloc] init];

    // Positions.
    //_defaultVertexDescriptor.attributes[AAPLVertexAttributePosition].format = MTLVertexFormatFloat3;
    //_defaultVertexDescriptor.attributes[AAPLVertexAttributePosition].offset = 0;
    //_defaultVertexDescriptor.attributes[AAPLVertexAttributePosition].bufferIndex = AAPLBufferIndexMeshPositions;

    id <MTLFunction> vertexFunction = [defaultLibrary newFunctionWithName:@"vertexShader"];
    id <MTLFunction> fragmentFunction = [defaultLibrary newFunctionWithName:@"fragmentShader"];
   
    
    // Creating render pipeline state descriptor
    MTLRenderPipelineDescriptor * renderPipelineStateDescriptor = [[MTLRenderPipelineDescriptor alloc] init];
    renderPipelineStateDescriptor.label = @"Render Pipeline";
    renderPipelineStateDescriptor.vertexDescriptor = _defaultVertexDescriptor;
    renderPipelineStateDescriptor.vertexFunction = vertexFunction;
    renderPipelineStateDescriptor.fragmentFunction = fragmentFunction;
    renderPipelineStateDescriptor.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    renderPipelineStateDescriptor.colorAttachments[0].blendingEnabled = true;
    renderPipelineStateDescriptor.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOneMinusDestinationAlpha;//    MTLBlendFactorSourceAlpha;
    renderPipelineStateDescriptor.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne; //MTLBlendFactorOneMinusSourceAlpha;
    renderPipelineStateDescriptor.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOneMinusDestinationAlpha; //MTLBlendFactorOne;
    renderPipelineStateDescriptor.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne; //MTLBlendFactorOneMinusSourceAlpha;
    renderPipelineStateDescriptor.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    renderPipelineStateDescriptor.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    
  
    
    {
        NSError* error;
        _renderPipelineState = [_device newRenderPipelineStateWithDescriptor:renderPipelineStateDescriptor
                                                                         error:&error];
        if (!_renderPipelineState) {
            NSLog(@"Failed to create render pipeline state, error %@", error);
        }
        
    }

 

    // Create the command queue
    //_commandQueue = [_device newCommandQueue];
}

/*-(nonnull instancetype)initWithMetalKitView:(nonnull MTKView *)view;
{
    self = [super init];
    _device = view.device;
    
    return self;
}*/

/// Update application state for the current frame
- (void)updateGameState
{
    _currentBufferIndex = (_currentBufferIndex + 1) % MaxBuffersInFlight;

    Uniforms * uniforms = (Uniforms*)_uniformBuffers[_currentBufferIndex].contents;

    uniforms->width = self.camera.width / 2 + 1;
    uniforms->height = self.camera.height / 2 + 1;
    uniforms->tan_fovx = tan(self.camera.fx / 2.0);
    uniforms->tan_fovy = tan(self.camera.fy / 2.0);
    uniforms->focal_x = uniforms->width / (2.0f * uniforms->tan_fovx);
    uniforms->focal_y = uniforms->height / (2.0f * uniforms->tan_fovy);
    uniforms->num_points = _scene->getNumPoints();
    uniforms->degree = 3;
    uniforms->scale_modifier = 1.0f;
    uniforms->max_sh_coeffs = 16;
    
    uniforms->viewmatrix.columns[0] = simd_make_float4(self.camera.rot0[0], self.camera.rot0[1], self.camera.rot0[2], 0);
    uniforms->viewmatrix.columns[1] = simd_make_float4(self.camera.rot1[0], self.camera.rot1[1], self.camera.rot1[2], 0);
    uniforms->viewmatrix.columns[2] = simd_make_float4(self.camera.rot2[0], self.camera.rot2[1], self.camera.rot2[2], 0);
    uniforms->viewmatrix.columns[3] = simd_make_float4( - self.camera.position.x * self.camera.rot0[0] - self.camera.position.y * self.camera.rot1[0] - self.camera.position.z * self.camera.rot2[0],
                                              -self.camera.position.x * self.camera.rot0[1] - self.camera.position.y * self.camera.rot1[1] - self.camera.position.z * self.camera.rot2[1],
                                              -self.camera.position.x * self.camera.rot0[2] - self.camera.position.y * self.camera.rot1[2] - self.camera.position.z * self.camera.rot2[2],
                                              1);
    
    
    uniforms->projmatrix = simd_transpose(simd_mul(simd_transpose(uniforms->viewmatrix), simd_transpose(_projectionMatrix)));
    uniforms->grid = simd_make_uint3((uint32_t)(uniforms->width + BLOCK_X - 1) / BLOCK_X, (uint32_t)(uniforms->height + BLOCK_Y - 1) / BLOCK_Y, 1 );
    
 
   
    uniforms->background_color = simd_make_float3(0.0f, 0.0f, 0.0f);
    
    matrix_float4x4 inv_viewmatrix = matrix_invert(uniforms->viewmatrix);
    uniforms->cam_pos = simd_make_float3(inv_viewmatrix.columns[3][0], inv_viewmatrix.columns[3][1], inv_viewmatrix.columns[3][2]);
    
    
    
}

- (void)computePreprocessing:(GaussianGeomState*) geom{
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];

    [commandEncoder setComputePipelineState:p_preprocess_device];
    [commandEncoder setLabel:@"p_preprocess_device"];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getMeans3D_MB()  offset:0 atIndex:0];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getScales_MB() offset:0 atIndex:1];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getRotations_MB() offset:0 atIndex:2];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getOpacities_MB() offset:0 atIndex:3];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getShs_MB() offset:0 atIndex:4];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetClampedData_MB() offset:0 atIndex:5];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRadiiData_MB() offset:0 atIndex:6];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetMeans2DData_MB() offset:0 atIndex:7];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetDepthsData_MB() offset:0 atIndex:8];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetCov3DData_MB() offset:0 atIndex:9];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRgbData_MB() offset:0 atIndex:10];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetConicOpacityData_MB() offset:0 atIndex:11];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetTilesTouchedData_MB() offset:0 atIndex:12];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRectMinData_MB() offset:0 atIndex:13];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRectMaxData_MB() offset:0 atIndex:14];
    [commandEncoder setBuffer:_uniformBuffers[_currentBufferIndex] offset:0 atIndex:15];
    
    MTLSize threadsPerGroup = {p_preprocess_device.maxTotalThreadsPerThreadgroup, 1, 1};
    MTLSize numThreadGroups = {static_cast<NSUInteger>((_scene->getNumPoints() + threadsPerGroup.width - 1) /threadsPerGroup.width), 1, 1};
    
   // MTLSize preprocessing_threadSize = {256, 1, 1};
   // MTLSize preprocessing_gridSize = {static_cast<NSUInteger>(_scene->getNumPoints()), 1, 1};
   
  //  [commandEncoder dispatchThreads:preprocessing_gridSize threadsPerThreadgroup:preprocessing_threadSize];
    
    [commandEncoder dispatchThreadgroups:numThreadGroups threadsPerThreadgroup:threadsPerGroup];

    [commandEncoder endEncoding];
    
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    
  
    
    CFTimeInterval endTime = [commandBuffer GPUEndTime];
    NSLog(@"preprocessing GPUEndTime = %f", endTime - [commandBuffer GPUStartTime]);
    
    
}



- (void)sortGaussiansBitonic:(GaussianRenderState*) renderState{
    uint32_t num_points = renderState->allocatedSize;
    int pow2size = 1 << (int)(ceil(log2f((float)num_points)));
    MTLSize threadsPerGroup = {p_bitonic_sort_device.maxTotalThreadsPerThreadgroup, 1, 1};
    MTLSize numThreadGroups = {pow2size / threadsPerGroup.width, 1, 1};
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) renderState->GetZItemData_MB() offset:0 atIndex:0];
    // Check if the calculated thread groups cover the entire adjusted dataset
   // NSLog(@"Total items: %d, pow2size: %d, Threads per group: %d, Number of thread groups: %d",
   //       num_points, pow2size, threadsPerGroup.width, numThreadGroups.width);
    NSUInteger k = 2;
    while (k <= pow2size) {
        UInt32 kk = (UInt32)k;
        [commandEncoder setBytes:&kk length:sizeof(kk) atIndex:1];
        
        NSUInteger j = k / 2;
        while (j > 0) {
            UInt32 jj = (UInt32)j;
            [commandEncoder setBytes:&jj length:sizeof(jj) atIndex:2];
            
            if (2 * j <= threadsPerGroup.width) {
                [commandEncoder setComputePipelineState:p_bitonic_sort_threadgroup_device];
                [commandEncoder setThreadgroupMemoryLength:sizeof(zItem) * threadsPerGroup.width atIndex:0];
                j = 0; // Exit inner loop when j condition is satisfied
            } else {
                [commandEncoder setComputePipelineState:p_bitonic_sort_device];
                UInt32 logJ = __builtin_ctz(jj); // Count trailing zeros
                [commandEncoder setBytes:&logJ length:sizeof(logJ) atIndex:3];
            }

            // Dispatch thread groups
            [commandEncoder dispatchThreadgroups:numThreadGroups threadsPerThreadgroup:threadsPerGroup];
            j /= 2;
        }
        k *= 2;
        
       
    }
    [commandEncoder endEncoding];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    CFTimeInterval endTime = [commandBuffer GPUEndTime];
    NSLog(@"sorting GPUEndTime = %f", endTime - [commandBuffer GPUStartTime]);
}



- (void)sortGaussiansCpu:(GaussianGeomState*) geom renderState:(GaussianRenderState*) renderState{
    int len = geom->allocatedSize;
    uint32_t* depths = geom->GetDepthsData();
    std::vector<std::pair<uint32_t, uint32_t>> data;
    data.resize(len);

    for (int i = 0 ; i < len ; i++) {
        // filling the original array
        data[i] = std::pair<uint32_t, uint32_t>(depths[i], i);
        
    }
    
    std::sort(data.begin(), data.end());

    
    zItem* depth_idx = renderState->GetZItemData();
    for(int i = 0 ; i < len ; i++){
        depth_idx[i].z = data[i].first;
        depth_idx[i].index = data[i].second;
    }

  //  uint32_t* sorted_index = geom->GetSortedIndexData();
//
  //  for (int i = 0; i < len; ++i)
  //  {
  //      sorted_index[i] = data[i].second;
  //  }
  //
}

- (void)drawGaussiansWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer renderPassDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor geomState: (GaussianGeomState*) geom renderState: (GaussianRenderState*) renderState{
    
    id<MTLRenderCommandEncoder> renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
    [renderEncoder pushDebugGroup:@"Gaussian Rendering"];
    [renderEncoder setRenderPipelineState:_renderPipelineState];
    [renderEncoder setVertexBuffer:_screenVertexBuffer offset:0 atIndex:0];
    [renderEncoder setVertexBuffer:(__bridge id<MTLBuffer>) geom->GetMeans2DData_MB() offset:0 atIndex:1];
    [renderEncoder setVertexBuffer:(__bridge id<MTLBuffer>) geom->GetConicOpacityData_MB() offset:0 atIndex:2];
    [renderEncoder setVertexBuffer:(__bridge id<MTLBuffer>) geom->GetRgbData_MB() offset:0 atIndex:3];
    [renderEncoder setVertexBuffer:(__bridge id<MTLBuffer>) renderState->GetZItemData_MB() offset:0 atIndex:4];
    [renderEncoder setVertexBuffer:(__bridge id<MTLBuffer>) geom->GetRectMinData_MB() offset:0 atIndex:5];
    [renderEncoder setVertexBuffer:(__bridge id<MTLBuffer>) geom->GetRectMaxData_MB() offset:0 atIndex:6];
  //  [renderEncoder setVertexBuffer:(__bridge id<MTLBuffer>) geom->GetSortedIndexData_MB() offset:0 atIndex:7];
    [renderEncoder setVertexBuffer:_uniformBuffers[_currentBufferIndex] offset:0 atIndex:7];
    [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:_scene->getNumPoints()];

    [renderEncoder popDebugGroup];
    [renderEncoder endEncoding];
}




- (void)drawInMTKView:(nonnull MTKView *)view {

    id<MTLDrawable> drawable = [view currentDrawable];
    if (!drawable) {
        // If drawable is nil, just return from the function
        return;
    }
    

    // Wait to ensure only AAPLMaxBuffersInFlight are getting proccessed by any stage in the Metal
    //   pipeline (App, Metal, Drivers, GPU, etc)
    dispatch_semaphore_wait(_inFlightSemaphore, DISPATCH_TIME_FOREVER);

    // Create a new command buffer for each renderpass to the current drawable
    id <MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue] commandBuffer];
    commandBuffer.label = @"MyCommand";

    // Add completion hander which signal _inFlightSemaphore when Metal and the GPU has fully
    //   finished proccssing the commands we're encoding this frame.  This indicates when the
    //   dynamic buffers, that we're writing to this frame, will no longer be needed by Metal
    //   and the GPU.
    __block dispatch_semaphore_t block_sema = _inFlightSemaphore;
    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> buffer)
    {
        dispatch_semaphore_signal(block_sema);
    }];

    
    
    [self updateGameState];
    
    uint32_t num_points = _scene->getNumPoints();
    int pow2size = 1 << (int)(ceil(log2f((float)num_points)));
    
    
    GaussianGeomState* geom = new GaussianGeomState(num_points);
    [self computePreprocessing:geom];
    

    
    GaussianRenderState* renderState = new GaussianRenderState(pow2size);
    zItem* depth_idx = renderState->GetZItemData();
    uint32_t* depth = geom->GetDepthsData();
    for(int i = 0 ; i < pow2size; i++){
        depth_idx[i].index = i;
        if(i < num_points){
            depth_idx[i].z = depth[i];
           
        }
        else{
            depth_idx[i].z = UINT32_MAX;
        }
    }
    
  
    
    
    [self sortGaussiansBitonic:renderState];


    
    MTLRenderPassDescriptor *renderPassDescriptor = view.currentRenderPassDescriptor;
    // Set clear color to black with alpha 0
    renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);

    // Set the load action to clear the existing contents of the framebuffer
    renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;

    // Set the store action to store the drawing results back to the framebuffer
    renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
    
    [self drawGaussiansWithCommandBuffer:commandBuffer renderPassDescriptor:renderPassDescriptor geomState:geom renderState:renderState];
    [commandBuffer presentDrawable:drawable];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    
    

    delete geom;
    delete renderState;
   
     
}



@end
