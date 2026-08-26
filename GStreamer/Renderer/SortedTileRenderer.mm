//
//  SortedTileRenderer.m
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/8/24.
//

#import <Foundation/Foundation.h>

#import <simd/simd.h>
#import <MetalKit/MetalKit.h>
#import "SortedTileRenderer.h"
#import "MetalView.h"
#import "Camera.h"
#import "ShaderTypes.h"
#import "GaussianScene.h"
#import "GeomState.h"
#import "RenderState.h"
#import "ReorderedBinningState.h"
#import "ReorderedTileState.h"
#import "ReorderedImageState.h"
#import "config.h"

#import "../RadixSort/OCLRadixSort_Metal.h"

// The max number of command buffers in flight
static const NSUInteger MaxBuffersInFlight = 3;





// Main class performing the rendering
@implementation SortedTileRenderer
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
    MTLTextureDescriptor *_defaultTextureDescriptor;
    id<MTLTexture> _renderTexture;
    
    // Pipeline states
    id <MTLRenderPipelineState> _renderPipelineState;
    matrix_float4x4 _projectionMatrix;
    
    id<MTLFunction> f_preprocess_device;
    id<MTLComputePipelineState> p_preprocess_device;
    
    id<MTLFunction> f_reordered_duplicate_keys_device;
    id<MTLComputePipelineState> p_reordered_duplicate_keys_device;
    
    id<MTLFunction> f_identify_tile_device;
    id<MTLComputePipelineState> p_identify_tile_device;
    
    id<MTLFunction> f_render_device;
    id<MTLComputePipelineState> p_render_device;
    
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
        
        f_reordered_duplicate_keys_device = [[[MetalContext instance]library]newFunctionWithName:@"reordered_duplicate_keys_device"];
        p_reordered_duplicate_keys_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_reordered_duplicate_keys_device error:&errors];
        
        f_identify_tile_device = [[[MetalContext instance]library]newFunctionWithName:@"identify_tile_device"];
        p_identify_tile_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_identify_tile_device error:&errors];
        
        f_render_device = [[[MetalContext instance]library]newFunctionWithName:@"reordered_render_device"];
        p_render_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_render_device error:&errors];
       
       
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

    
    _defaultTextureDescriptor = [[MTLTextureDescriptor alloc] init];
    _defaultTextureDescriptor.pixelFormat = MTLPixelFormatRGBA8Unorm;  // Set appropriate format
    _defaultTextureDescriptor.width = 1343;  // Set the width of the texture
    _defaultTextureDescriptor.height = 1006;  // Set the height of the texture
    _defaultTextureDescriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    
    _renderTexture = [_device newTextureWithDescriptor:_defaultTextureDescriptor];



    // Positions.
    //_defaultVertexDescriptor.attributes[AAPLVertexAttributePosition].format = MTLVertexFormatFloat3;
    //_defaultVertexDescriptor.attributes[AAPLVertexAttributePosition].offset = 0;
    //_defaultVertexDescriptor.attributes[AAPLVertexAttributePosition].bufferIndex = AAPLBufferIndexMeshPositions;

    id <MTLFunction> vertexFunction = [defaultLibrary newFunctionWithName:@"vertexTextureShader"];
    id <MTLFunction> fragmentFunction = [defaultLibrary newFunctionWithName:@"fragmentTextureShader"];
   
    
    // Creating render pipeline state descriptor
    MTLRenderPipelineDescriptor * renderPipelineStateDescriptor = [[MTLRenderPipelineDescriptor alloc] init];
    renderPipelineStateDescriptor.label = @"Render Pipeline";
 //   renderPipelineStateDescriptor.vertexDescriptor = _defaultVertexDescriptor;
    renderPipelineStateDescriptor.vertexFunction = vertexFunction;
    renderPipelineStateDescriptor.fragmentFunction = fragmentFunction;
    renderPipelineStateDescriptor.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    
  
    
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
   //       num_points, pow2size, threadsPerGroup.wi dth, numThreadGroups.width);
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


- (void) prefixInsclusiveSumCpuWithInput:(uint32_t*) input output:(uint32_t*)output N: (int) num_points{
    output[0] = input[0];
    for(int i = 1 ; i < num_points ; i++){
        
        output[i] = output[i-1] + input[i];
        
    }
}


- (void) prefixInsclusiveSumCpuWithReorderedInput:(uint32_t*) input reorder:(zItem*) depth_idx output:(uint32_t*)output N: (int) num_points{
    output[0] = input[depth_idx[0].index];
    for(int i = 1 ; i < num_points ; i++){
        
        output[i] = output[i-1] + input[depth_idx[i].index];
        
    }
}

/*- (void) duplicateKeysWithReorderedGeomState:(GaussianGeomState*) geom renderState:(GaussianRenderState*)renderState binningState:(GaussianReorderedBinningState*)binning{
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
   
    [commandEncoder setComputePipelineState:p_reordered_duplicate_keys_device];
    [commandEncoder setLabel:@"p_reordered_duplicate_keys_device"];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetMeans2DData_MB()  offset:0 atIndex:0];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) renderState->GetZItemData_MB() offset:0 atIndex:1];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetPointOffsetsData_MB() offset:0 atIndex:2];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) binning->GetPointListKeysUnsortedData_MB() offset:0 atIndex:3];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) binning->GetPointListValuesUnsortedData_MB() offset:0 atIndex:4];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRadiiData_MB() offset:0 atIndex:5];
    [commandEncoder setBuffer:_uniformBuffers[_currentBufferIndex] offset:0 atIndex:6];
    
    MTLSize duplicate_keys_threadSize = {256, 1, 1};
    MTLSize duplicate_keys_gridSize = {static_cast<NSUInteger>(_scene->getNumPoints()), 1, 1};
   
    
    [commandEncoder dispatchThreads:duplicate_keys_gridSize threadsPerThreadgroup:duplicate_keys_threadSize];
    [commandEncoder endEncoding];
    
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    
}*/



- (void) renderWithGeomState:(GaussianGeomState*) geom binningState:(GaussianReorderedBinningState*) binning tileState:(GaussianReorderedTileState*)tileState imgState:(GaussianReorderedImageState*) imgState{
    MTLSize blockSize = {BLOCK_X, BLOCK_Y, 1};
    Uniforms * uniforms = (Uniforms*)_uniformBuffers[_currentBufferIndex].contents;

    MTLSize tileGridSize = {static_cast<NSUInteger>((uniforms->width + BLOCK_X - 1) / BLOCK_X), static_cast<NSUInteger>((uniforms->height + BLOCK_Y - 1) / BLOCK_Y), 1};
    
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
   
    [commandEncoder setComputePipelineState:p_render_device];
    [commandEncoder setLabel:@"p_render_device"];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) tileState->GetRangesData_MB()  offset:0 atIndex:0];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) binning->GetPointListValuesData_MB() offset:0 atIndex:1];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetMeans2DData_MB() offset:0 atIndex:2];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRgbData_MB() offset:0 atIndex:3];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetConicOpacityData_MB() offset:0 atIndex:4];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) imgState->GetPixelData_MB() offset:0 atIndex:5];
    [commandEncoder setBuffer:_uniformBuffers[_currentBufferIndex] offset:0 atIndex:6];
    
    [commandEncoder dispatchThreadgroups:tileGridSize threadsPerThreadgroup:blockSize];
    
    [commandEncoder endEncoding];
    
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
}




- (void)drawWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer renderPassDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor imgState: (GaussianReorderedImageState*) imgState{
    Uniforms * uniforms = (Uniforms*)_uniformBuffers[_currentBufferIndex].contents;

    NSUInteger bytesPerRow = 4 * uniforms->width;  // 4 bytes for each pixel in RGBA format
    MTLRegion region = MTLRegionMake2D(0, 0, uniforms->width, uniforms->height);
    [_renderTexture replaceRegion:region
               mipmapLevel:0
                        withBytes:imgState->GetPixelData()
               bytesPerRow:bytesPerRow];
    
    id<MTLRenderCommandEncoder> renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
    [renderEncoder pushDebugGroup:@"Gaussian Rendering"];
    [renderEncoder setRenderPipelineState:_renderPipelineState];
    [renderEncoder setFragmentTexture:_renderTexture atIndex:0];
    [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [renderEncoder endEncoding];
  //  [renderEncoder setVertexBuffer:(__bridge id<MTLBuffer>) geom->GetSortedIndexData_MB() offset:0 atIndex:7];

}

- (void) countPerTileGaussiansWithGeomState:(GaussianGeomState*) geom tileState:(GaussianReorderedTileState*)tileState{
    Uniforms * uniforms = (Uniforms*)_uniformBuffers[_currentBufferIndex].contents;

    int num_tiles = uniforms->grid.x * uniforms->grid.y;
    int num_points = uniforms->num_points;
    uint32_t* tile_gaussians = tileState->GetTileGaussianCountData();
    memset(tile_gaussians, 0, sizeof(uint32_t) * num_tiles);
    for(int i = 0 ; i < num_points; i++){
        uint32_t rect_min_x = geom->GetRectMinData()[2*i+0];
        uint32_t rect_min_y = geom->GetRectMinData()[2*i+1];
        uint32_t rect_max_x = geom->GetRectMaxData()[2*i+0];
        uint32_t rect_max_y = geom->GetRectMaxData()[2*i+1];
        
        for(auto m = rect_min_x ; m < rect_max_x ; m++){
            for(auto n = rect_min_y ; n < rect_max_y ; n++){
                uint32_t tile_idx = n * uniforms->grid.x + m;
                tile_gaussians[tile_idx] += 1;
            }
        }
        
    }
    
}

- (void)getPerTileSortedGaussiansWithTileState:(GaussianReorderedTileState*) tileState geomState:(GaussianGeomState*) geom renderState:(GaussianRenderState*) renderState binningState:(GaussianReorderedBinningState*) binning{
    Uniforms * uniforms = (Uniforms*)_uniformBuffers[_currentBufferIndex].contents;
    int num_points = uniforms->num_points;
    int tile_width = uniforms->grid.x;
    zItem* reorder = renderState->GetZItemData();
    
    uint32_t* tile_offsets = tileState->GetTileOffsetData();
    uint32_t* point_list_values = binning->GetPointListValuesData();

    for(int i = 0 ; i < num_points; i++){
        int idx = reorder[i].index;
        uint32_t rect_min_x = geom->GetRectMinData()[2*idx+0];
        uint32_t rect_min_y = geom->GetRectMinData()[2*idx+1];
        uint32_t rect_max_x = geom->GetRectMaxData()[2*idx+0];
        uint32_t rect_max_y = geom->GetRectMaxData()[2*idx+1];
        
        for(auto m = rect_min_x ; m < rect_max_x ; m++){
            for(auto n = rect_min_y ; n < rect_max_y ; n++){
                uint32_t tile_idx = n * tile_width+ m;
                uint32_t curr_offset = tile_offsets[tile_idx];
                point_list_values[curr_offset] = idx;
                tile_offsets[tile_idx] += 1;
            }
        }
        
    }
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

    NSDate *methodStart = [NSDate date];

    [self updateGameState];
    
    uint32_t num_points = _scene->getNumPoints();
    int pow2size = 1 << (int)(ceil(log2f((float)num_points)));
    
    NSDate *methodStartPreprocessing = [NSDate date];

    GaussianGeomState* geom = new GaussianGeomState(num_points);
    [self computePreprocessing:geom];


    NSDate *methodFinishPreprocessing = [NSDate date];
    
    printf("TIME preprocessing: %f \n", [methodFinishPreprocessing timeIntervalSinceDate:methodStartPreprocessing]);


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
    
    NSDate *methodFinishSorting = [NSDate date];
    printf("TIME sorting: %f \n", [methodFinishSorting timeIntervalSinceDate:methodFinishPreprocessing]);

    
    Uniforms * uniforms = (Uniforms*)_uniformBuffers[_currentBufferIndex].contents;
    int num_tiles = uniforms->grid.x * uniforms->grid.y;
    
    GaussianReorderedTileState* tileState = new GaussianReorderedTileState(num_tiles);
    
    [self countPerTileGaussiansWithGeomState:geom tileState:tileState];
    
    NSDate *methodFinishCountPerTile = [NSDate date];
    printf("TIME count per tile gaussian: %f \n", [methodFinishCountPerTile timeIntervalSinceDate:methodFinishSorting]);

   
    uint32_t* tile_gaussians = tileState->GetTileGaussianCountData();
    uint32_t* tile_offsets = tileState->GetTileOffsetData();
    tile_offsets[0] = 0;
    [self prefixInsclusiveSumCpuWithInput:tile_gaussians output:tile_offsets + 1 N:num_tiles];
    
    NSDate *methodFinishPrefix = [NSDate date];
    printf("TIME prefix scan: %f \n", [methodFinishPrefix timeIntervalSinceDate:methodFinishCountPerTile]);

    int num_rendered = tile_offsets[num_tiles];
    uint32_t* ranges = tileState->GetRangesData();
    for(int i = 0 ; i < uniforms->grid.x * uniforms->grid.y ; i++){
        ranges[2*i+0] = tile_offsets[i];
        ranges[2*i+1] = tile_offsets[i+1];
    }
    
     
    size_t num_rendered_padded = (num_rendered / 512 + 1) * 512;
    GaussianReorderedBinningState* binning = new GaussianReorderedBinningState(num_rendered_padded);
    // get sorted list of per tile gaussians (already sorted in depth) -> process of copyting the sorted gaussians in order to per-tile allocated memory
    [self getPerTileSortedGaussiansWithTileState:tileState geomState:geom renderState:renderState binningState:binning];
    
    NSDate *methodFinishGetPerTile = [NSDate date];
    printf("TIME get per tile gaussian: %f \n", [methodFinishGetPerTile timeIntervalSinceDate:methodFinishPrefix]);

    GaussianReorderedImageState* imgState = new GaussianReorderedImageState(uniforms->width * uniforms->height);

    [self renderWithGeomState:geom binningState:binning tileState:tileState imgState:imgState];
    
    NSDate *methodFinishRender = [NSDate date];
    printf("TIME render: %f \n", [methodFinishRender timeIntervalSinceDate:methodFinishGetPerTile]);

    
    MTLRenderPassDescriptor *renderPassDescriptor = view.currentRenderPassDescriptor;
    // Set clear color to black with alpha 0
    renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);

    // Set the load action to clear the existing contents of the framebuffer
    renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;

    // Set the store action to store the drawing results back to the framebuffer
    renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
    
    [self drawWithCommandBuffer:commandBuffer renderPassDescriptor:renderPassDescriptor imgState:imgState];
    [commandBuffer presentDrawable:drawable];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    

    
    
    delete geom;
    delete renderState;
    delete binning;
    delete imgState;
    delete tileState;
    
    NSDate *methodFinish = [NSDate date];
    printf("TIME total frame: %f \n", [methodFinish timeIntervalSinceDate:methodStart]);

    
    
    

 
     
}

@end
