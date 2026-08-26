//
//  SpaceTimeGaussianTileRenderer.m
//  nerfstreamer-client
//
//  Created by Kyungjin Lee on 6/28/24.
//


#import <simd/simd.h>
#import <MetalKit/MetalKit.h>
#import "SpaceTimeTileRenderer.h"
#import "MetalView.h"
#import "Camera.h"
#import "SpaceTimeGaussianScene.h"
#import "ShaderTypes.h"
#import "config.h"
#import "SpaceTimeGeomState.h"
#import "BinningState.h"
#import "SpaceTimeImageState.h"
#import "../RadixSort/OCLRadixSort_Metal.h"

#import <CoreML/CoreML.h>
#import "coreml_mlmodel.h"
// The max number of command buffers in flight
static const NSUInteger MaxBuffersInFlight = 3;


// Main class performing the rendering
@implementation SpaceTimeTileRenderer
{
    // Camera* _camera;
    SpaceTimeGaussianScene* _scene;
    
    id <MTLDevice> _device;
    id <MTLCommandQueue> _commandQueue;
    dispatch_semaphore_t _inFlightSemaphore;
    // Current buffer to fill with dynamic uniform data and set for the current frame
    uint8_t _currentBufferIndex;
    
    // Buffers used to store dynamically changing per frame data
    id <MTLBuffer> _uniformBuffers[MaxBuffersInFlight];
    
    matrix_float4x4 _projectionMatrix;
    
    MTLTextureDescriptor *_defaultTextureDescriptor;
    id<MTLTexture> _renderTexture;
    id <MTLRenderPipelineState> _renderPipelineState;
    
    id<MTLFunction> f_temporal_preprocess_device;
    id<MTLComputePipelineState> p_temporal_preprocess_device;
    
    id<MTLFunction> f_preprocess_device;
    id<MTLComputePipelineState> p_preprocess_device;
    
    id<MTLFunction> f_duplicate_keys_device;
    id<MTLComputePipelineState> p_duplicate_keys_device;
    
    id<MTLFunction> f_identify_tile_device;
    id<MTLComputePipelineState> p_identify_tile_device;
    
    id<MTLFunction> f_render_device;
    id<MTLComputePipelineState> p_render_device;
    
    id<MTLFunction> f_calculate_rays_device;
    id<MTLComputePipelineState> p_calculate_rays_device;
    
    int current_frame_num;
    
    coreml_mlmodel* mlp;
    
    double* temporal_preprocessing_time;
    double* preprocessing_time;
    double* prefix_scan_time;
    double* duplicate_keys_time;
    double* sort_time;
    double* identify_tile_time;
    double* render_time;
    double* calculate_rays_time;
    double* mlp_time;
    double* total_time;
    double* frame_gpu_time;


 
  

    
}

- (instancetype)init {
    if (self = [super init]) {
        _currentBufferIndex = 0;
        NSString *model_path = [[NSBundle mainBundle] pathForResource:@"gsdata/stgs/coffee_martini/frame-0-50" ofType:@"ply"];
        if (!model_path) {
            @throw [NSException exceptionWithName:@"FileNotFoundError"
                                           reason:@"Could not find ply file"
                                         userInfo:nil];
        }
        
        _scene = new SpaceTimeGaussianScene([model_path UTF8String]);
        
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
    
        
        f_temporal_preprocess_device = [[[MetalContext instance]library]newFunctionWithName:@"temporal_preprocess_device"];
        p_temporal_preprocess_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_temporal_preprocess_device error:&errors];
        
        f_preprocess_device = [[[MetalContext instance]library]newFunctionWithName:@"spacetime_preprocess_device"];
        p_preprocess_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_preprocess_device error:&errors];
        
        f_duplicate_keys_device = [[[MetalContext instance]library]newFunctionWithName:@"spacetime_duplicate_keys_device"];
        p_duplicate_keys_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_duplicate_keys_device error:&errors];
        
        f_identify_tile_device = [[[MetalContext instance]library]newFunctionWithName:@"spacetime_identify_tile_device"];
        p_identify_tile_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_identify_tile_device error:&errors];
        
        f_render_device = [[[MetalContext instance]library]newFunctionWithName:@"spacetime_render_device"];
        p_render_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_render_device error:&errors];
        
        f_calculate_rays_device = [[[MetalContext instance]library]newFunctionWithName:@"spacetime_calculate_rays_device"];
        p_calculate_rays_device = [[[MetalContext instance]device]newComputePipelineStateWithFunction:f_calculate_rays_device error:&errors];
        
        mlp = [[coreml_mlmodel alloc] init];
        NSError* loadError = nil;
        if (!mlp) {
            NSLog(@"Failed to load the t model: %@", loadError.localizedDescription);
            return nullptr;
        }
     
        temporal_preprocessing_time = new double [50];
        preprocessing_time = new double[50];
        prefix_scan_time  = new double [50];
        duplicate_keys_time = new double [50];
        sort_time = new double[50];
        identify_tile_time = new double [50];
        render_time = new double[50];
        calculate_rays_time = new double [50];
        mlp_time = new double [50];
        total_time = new double[50];
        frame_gpu_time = new double[50];
      
        current_frame_num = 0;
        
        
        
      
        
    }
    return self;
}

- (void)dealloc {
    delete [] temporal_preprocessing_time;
    temporal_preprocessing_time = NULL;
    delete [] preprocessing_time; // Use C++ delete operator to deallocate array
    preprocessing_time = NULL; // Prevent dangling pointer
    delete [] prefix_scan_time;
    prefix_scan_time = NULL;
    delete [] duplicate_keys_time;
    duplicate_keys_time = NULL;
    delete [] sort_time;
    sort_time = NULL;
    delete [] identify_tile_time;
    identify_tile_time = NULL;
    delete[] render_time;
    render_time = NULL;
    delete[] calculate_rays_time;
    calculate_rays_time = NULL;
    delete[] mlp_time;
    mlp_time = NULL;
    delete [] total_time;
    total_time = NULL;
    delete [] frame_gpu_time;
    frame_gpu_time = NULL;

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
        
        _uniformBuffers[i] = [_device newBufferWithLength:sizeof(TemporalUniforms)
                                                  options:storageMode];
        
        _uniformBuffers[i].label = [NSString stringWithFormat:@"TemporalUniformBuffer%lu", i];
        
    }
    
    
    // Texture Descriptor for rendering fina lresult
        
    _defaultTextureDescriptor = [[MTLTextureDescriptor alloc] init];
    _defaultTextureDescriptor.pixelFormat = MTLPixelFormatRGBA8Unorm;  // Set appropriate format
    _defaultTextureDescriptor.width = self.camera.width / 2;  // Set the width of the texture
    _defaultTextureDescriptor.height = self.camera.height / 2;  // Set the height of the texture
    _defaultTextureDescriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    
    _renderTexture = [_device newTextureWithDescriptor:_defaultTextureDescriptor];
    
 
    id <MTLFunction> vertexFunction = [defaultLibrary newFunctionWithName:@"vertexTextureShader"];
    id <MTLFunction> fragmentFunction = [defaultLibrary newFunctionWithName:@"fragmentTextureShader"];
    
    
    // Creating render pipeline state descriptor
    MTLRenderPipelineDescriptor * renderPipelineStateDescriptor = [[MTLRenderPipelineDescriptor alloc] init];
    renderPipelineStateDescriptor.label = @"Render Pipeline";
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


// Update application state for the current frame
- (void)updateGameState
{
    _currentBufferIndex = (_currentBufferIndex + 1) % MaxBuffersInFlight;

    TemporalUniforms * uniforms = (TemporalUniforms*)_uniformBuffers[_currentBufferIndex].contents;

    uniforms->width = self.camera.width / 2 ;
    uniforms->height = self.camera.height / 2 ;
    uniforms->tan_fovx = tan(self.camera.fx / 2.0);
    uniforms->tan_fovy = tan(self.camera.fy / 2.0);
    uniforms->focal_x = uniforms->width / (2.0f * uniforms->tan_fovx);
    uniforms->focal_y = uniforms->height / (2.0f * uniforms->tan_fovy);
    uniforms->num_points = _scene->getNumPoints();
    uniforms->degree = 3;
    uniforms->scale_modifier = 1.0f;
    uniforms->max_sh_coeffs = 16;
    uniforms->timestamp = 0.02 * current_frame_num;// 0.8;
    
    
    uniforms->viewmatrix.columns[0] = simd_make_float4(self.camera.rot0[0], self.camera.rot0[1], self.camera.rot0[2], 0);
    uniforms->viewmatrix.columns[1] = simd_make_float4(self.camera.rot1[0], self.camera.rot1[1], self.camera.rot1[2], 0);
    uniforms->viewmatrix.columns[2] = simd_make_float4(self.camera.rot2[0], self.camera.rot2[1], self.camera.rot2[2], 0);
    uniforms->viewmatrix.columns[3] = simd_make_float4( - self.camera.position.x * self.camera.rot0[0] - self.camera.position.y * self.camera.rot1[0] - self.camera.position.z * self.camera.rot2[0],
                                              -self.camera.position.x * self.camera.rot0[1] - self.camera.position.y * self.camera.rot1[1] - self.camera.position.z * self.camera.rot2[1],
                                              -self.camera.position.x * self.camera.rot0[2] - self.camera.position.y * self.camera.rot1[2] - self.camera.position.z * self.camera.rot2[2],
                                              1);
    
    uniforms->projmatrix = simd_transpose(simd_mul(simd_transpose(uniforms->viewmatrix), simd_transpose(_projectionMatrix)));
    uniforms->grid = simd_make_uint3((uint32_t)(uniforms->width + BLOCK_X - 1) / BLOCK_X, (uint32_t)(uniforms->height + BLOCK_Y - 1) / BLOCK_Y, 1 );
    

   
    uniforms->cam_invprojmatrix = simd_inverse(_projectionMatrix);
     
    
    uniforms->background_color = simd_make_float3(0.0f, 0.0f, 0.0f);
    
    matrix_float4x4 inv_viewmatrix = simd_inverse(uniforms->viewmatrix);
    uniforms->cam_pos = simd_make_float3(inv_viewmatrix.columns[3][0], inv_viewmatrix.columns[3][1], inv_viewmatrix.columns[3][2]);
    
    uniforms->cam_invviewmatrix.columns[0] = simd_make_float3(inv_viewmatrix.columns[0][0], inv_viewmatrix.columns[0][1], inv_viewmatrix.columns[0][2]);
    uniforms->cam_invviewmatrix.columns[1] = simd_make_float3(inv_viewmatrix.columns[1][0], inv_viewmatrix.columns[1][1], inv_viewmatrix.columns[1][2]);
    uniforms->cam_invviewmatrix.columns[2] = simd_make_float3(inv_viewmatrix.columns[2][0], inv_viewmatrix.columns[2][1], inv_viewmatrix.columns[2][2]);

    

    
}

- (void)computeTemporalPreprocessing:(SpaceTimeGeomState*) geom{
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
    // trbf center trbf scale means3D rotations opacities omegas motions
    
    // output: opacities meand3D rotations
    

    [commandEncoder setComputePipelineState:p_temporal_preprocess_device];
    [commandEncoder setLabel:@"temporal_preprocess_device"];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getMeans3D_MB()  offset:0 atIndex:0];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getRotations_MB() offset:0 atIndex:1];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getOpacities_MB() offset:0 atIndex:2];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getFeatures_MB() offset:0 atIndex:3];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getTrbfCenter_MB() offset:0 atIndex:4];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getTrbfScale_MB() offset:0 atIndex:5];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getOmegas_MB() offset:0 atIndex:6];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getMotions_MB() offset:0 atIndex:7];
    
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetMeans3DData_MB() offset:0 atIndex:8];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRotationsData_MB() offset:0 atIndex:9];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetOpacityData_MB() offset:0 atIndex:10];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetFeatureData_MB() offset:0 atIndex:11];
    
    [commandEncoder setBuffer:_uniformBuffers[_currentBufferIndex] offset:0 atIndex:12];
    
    MTLSize threadsPerGroup = {p_temporal_preprocess_device.maxTotalThreadsPerThreadgroup, 1, 1};
    MTLSize numThreadGroups = {static_cast<NSUInteger>((_scene->getNumPoints() + threadsPerGroup.width - 1) /threadsPerGroup.width), 1, 1};
    
   // MTLSize preprocessing_threadSize = {256, 1, 1};
   // MTLSize preprocessing_gridSize = {static_cast<NSUInteger>(_scene->getNumPoints()), 1, 1};
   
  //  [commandEncoder dispatchThreads:preprocessing_gridSize threadsPerThreadgroup:preprocessing_threadSize];
    
    [commandEncoder dispatchThreadgroups:numThreadGroups threadsPerThreadgroup:threadsPerGroup];

    [commandEncoder endEncoding];
    
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    
  
    
    CFTimeInterval endTime = [commandBuffer GPUEndTime];
    [self frameGpuAdd:endTime - [commandBuffer GPUStartTime] stat:@"gpu temporal_preprocess"];
    
}

- (void)computePreprocessing:(SpaceTimeGeomState*) geom{
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
    
  
 
    [commandEncoder setComputePipelineState:p_preprocess_device];
    [commandEncoder setLabel:@"p_preprocess_device"];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) _scene->getScales_MB() offset:0 atIndex:0];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetMeans3DData_MB()  offset:0 atIndex:1];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRotationsData_MB() offset:0 atIndex:2];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetOpacityData_MB() offset:0 atIndex:3];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRadiiData_MB() offset:0 atIndex:4];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetMeans2DData_MB() offset:0 atIndex:5];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetDepthsData_MB() offset:0 atIndex:6];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetCov3DData_MB() offset:0 atIndex:7];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetConicData_MB() offset:0 atIndex:8];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetTilesTouchedData_MB() offset:0 atIndex:9];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRectMinData_MB() offset:0 atIndex:10];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetRectMaxData_MB() offset:0 atIndex:11];
    [commandEncoder setBuffer:_uniformBuffers[_currentBufferIndex] offset:0 atIndex:12];
    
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
    [self frameGpuAdd:endTime - [commandBuffer GPUStartTime] stat:@"gpu preprocess"];
    
    
}

- (void) prefixInsclusiveSumCpuWithInput:(uint32_t*) input output:(uint32_t*)output N: (int) num_points{
    output[0] = input[0];
    for(int i = 1 ; i < num_points ; i++){
        
        output[i] = output[i-1] + input[i];
        
    }
}

- (void) duplicateKeysWithGeomState:(SpaceTimeGeomState*) geom binningState:(GaussianBinningState*)binning{
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
   
    [commandEncoder setComputePipelineState:p_duplicate_keys_device];
    [commandEncoder setLabel:@"p_duplicate_keys_device"];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetMeans2DData_MB()  offset:0 atIndex:0];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetDepthsData_MB() offset:0 atIndex:1];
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
    [self frameGpuAccum:commandBuffer stat:@"gpu duplicate_keys"];
    
}


- (void) identifyTileDeviceWithBinningState:(GaussianBinningState*)binning imgState:(SpaceTimeImageState*) imgState{
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
    TemporalUniforms * uniforms = (TemporalUniforms*)_uniformBuffers[_currentBufferIndex].contents;

    [commandEncoder setComputePipelineState:p_identify_tile_device];
    [commandEncoder setLabel:@"p_identify_tile_device"];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) binning->GetPointListKeysData_MB()  offset:0 atIndex:0];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) imgState->GetRangesData_MB() offset:0 atIndex:1];
    [commandEncoder setBuffer:_uniformBuffers[_currentBufferIndex] offset:0 atIndex:2];
    
    MTLSize identify_tile_threadSize = {256, 1, 1};
    MTLSize identify_tile_gridSize = {static_cast<NSUInteger>(uniforms->num_rendered), 1, 1};
   
    
    [commandEncoder dispatchThreads:identify_tile_gridSize threadsPerThreadgroup:identify_tile_threadSize];
    [commandEncoder endEncoding];

    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    [self frameGpuAccum:commandBuffer stat:@"gpu identify_tile"];
}


- (void) renderWithGeomState:(SpaceTimeGeomState*) geom binningState:(GaussianBinningState*) binning imgState:(SpaceTimeImageState*) imgState{
    MTLSize blockSize = {BLOCK_X, BLOCK_Y, 1};
    TemporalUniforms * uniforms = (TemporalUniforms*)_uniformBuffers[_currentBufferIndex].contents;

    MTLSize tileGridSize = {static_cast<NSUInteger>((uniforms->width + BLOCK_X - 1) / BLOCK_X), static_cast<NSUInteger>((uniforms->height + BLOCK_Y - 1) / BLOCK_Y), 1};
    
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
   
    [commandEncoder setComputePipelineState:p_render_device];
    [commandEncoder setLabel:@"p_render_device"];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) imgState->GetRangesData_MB()  offset:0 atIndex:0];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) binning->GetPointListValuesData_MB() offset:0 atIndex:1];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetMeans2DData_MB() offset:0 atIndex:2];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetFeatureData_MB() offset:0 atIndex:3];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetConicData_MB() offset:0 atIndex:4];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) geom->GetOpacityData_MB() offset:0 atIndex:5];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) imgState->GetPixelFeatureData_MB() offset:0 atIndex:6];
    [commandEncoder setBuffer:_uniformBuffers[_currentBufferIndex] offset:0 atIndex:7];

    [commandEncoder dispatchThreadgroups:tileGridSize threadsPerThreadgroup:blockSize];

    [commandEncoder endEncoding];

    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    [self frameGpuAccum:commandBuffer stat:@"gpu render"];
}

- (void) calculateRaysWithImageState:(SpaceTimeImageState*) imgState{
    MTLSize blockSize = {BLOCK_X, BLOCK_Y, 1};
    TemporalUniforms * uniforms = (TemporalUniforms*)_uniformBuffers[_currentBufferIndex].contents;

    MTLSize tileGridSize = {static_cast<NSUInteger>((uniforms->width + BLOCK_X - 1) / BLOCK_X), static_cast<NSUInteger>((uniforms->height + BLOCK_Y - 1) / BLOCK_Y), 1};
    
    id<MTLCommandBuffer> commandBuffer = [[[MetalContext instance]commandQueue]commandBuffer];
    id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer computeCommandEncoder];
   
    [commandEncoder setComputePipelineState:p_calculate_rays_device];
    [commandEncoder setLabel:@"p_calculate_rays_device"];
    [commandEncoder setBuffer:(__bridge id<MTLBuffer>) imgState->GetRaysData_MB() offset:0 atIndex:0];
    [commandEncoder setBuffer:_uniformBuffers[_currentBufferIndex] offset:0 atIndex:1];

    [commandEncoder dispatchThreadgroups:tileGridSize threadsPerThreadgroup:blockSize];

    [commandEncoder endEncoding];

    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    [self frameGpuAccum:commandBuffer stat:@"gpu calc_rays"];
}

 
- (void)runMlpWithImgState:(SpaceTimeImageState*)imgState{
    
    TemporalUniforms * uniforms = (TemporalUniforms*)_uniformBuffers[_currentBufferIndex].contents;
    int image_height = uniforms->height;
    int image_width = uniforms->width;
    NSError *error = nil;
    MLMultiArray *inputArray = [[MLMultiArray alloc] initWithDataPointer:(void *)imgState->GetPixelFeatureData()
                                                                   shape:@[@1, @(SPACETIME_CHANNELS), @(image_height), @(image_width)]
                                                                 dataType:MLMultiArrayDataTypeFloat32
                                                                 strides:@[@(SPACETIME_CHANNELS * image_height * image_width), @(image_height * image_width), @(image_width), @1]
                                                               deallocator:nil
                                                                    error:&error];
    
    if (error) {
        NSLog(@"Error creating inputArray MLMultiArray: %@", error.localizedDescription);
    }
    
    
    
    MLMultiArray *raysArray = [[MLMultiArray alloc] initWithDataPointer:(void *)imgState->GetRaysData()
                                                                   shape:@[@1, @(SPACETIME_RAY_CHANNELS), @(image_height), @(image_width)]
                                                                dataType:MLMultiArrayDataTypeFloat32
                                                                 strides:@[@(SPACETIME_RAY_CHANNELS * image_height * image_width), @(image_height * image_width), @(image_width), @1]
                                                              deallocator:nil
                                                                   error:&error];

    if (error) {
        NSLog(@"Error creating raysArray MLMultiArray: %@", error.localizedDescription);
    }
    
    coreml_mlmodelInput* modelInput = [[coreml_mlmodelInput alloc] initWithInput:inputArray rays:raysArray];


    coreml_mlmodelOutput* output = [mlp predictionFromFeatures:modelInput error:&error];
    if (error) {
        NSLog(@"Prediction error: %@", error.localizedDescription);
        return;
    }

    // Handle the output
    MLMultiArray* resultMultiArray = output.var_36;  // Assuming 'var_36' is the output MLMultiArray
    
    if (!resultMultiArray) {
        NSLog(@"No output received.");
        return;
    }


    float* resultPointer = (float*)resultMultiArray.dataPointer;
    float* resultTranspose = (float*) malloc(sizeof(float) * image_height * image_width * 3);
    
    for (int ci = 0; ci < 3; ++ci) {
        for (int hi = 0; hi < image_height; ++hi) {
            for (int wi = 0; wi < image_width ; ++wi) {
                int src_index = ci * image_height * image_width + hi * image_width + wi;
                int dst_index = hi * image_width * 3 + wi * 3 + ci;
                resultTranspose[dst_index] = resultPointer[src_index];
            }
        }
    }
    
    
    
    uint8_t* output_pixel = imgState->GetPixelData();
    for(int i = 0 ; i < image_height * image_width ; i++){
        output_pixel[4*i+0] = (uint8_t)(fmax(0.0, fmin(resultTranspose[3*i+0], 1.0)) * 255.0);
        output_pixel[4*i+1] = (uint8_t)(fmax(0.0, fmin(resultTranspose[3*i+1], 1.0)) * 255.0);
        output_pixel[4*i+2] = (uint8_t)(fmax(0.0, fmin(resultTranspose[3*i+2], 1.0)) * 255.0);
        output_pixel[4*i+3] = 255;

    }
  
    
    free(resultTranspose);
}


- (void)drawWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer renderPassDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor imgState: (SpaceTimeImageState*) imgState{
    TemporalUniforms * uniforms = (TemporalUniforms*)_uniformBuffers[_currentBufferIndex].contents;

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

- (double) calculate_avg: (double*) input N:(int)N{
    double sum = 0;
    for(int i = 0 ; i < N ; i++) sum += input[i];
    return sum / N;
}

- (double) calculate_std: (double*) input N:(int)N{
    double mean = [self calculate_avg:input N:N];
    
    double sq_sum = 0;
    for(int i = 0 ; i < N ; i++){
        sq_sum += (input[i] - mean) * (input[i] - mean);
    }
    
    return sqrt(sq_sum / N);
    
}

- (void) printPerformance {
    printf("=====SUMMARY=====\n");
    printf("summary temporal preprocessing: %f %f\n", [self calculate_avg:temporal_preprocessing_time N:50], [self calculate_std:temporal_preprocessing_time N:50]);
    printf("summary preprocessing: %f %f\n", [self calculate_avg:preprocessing_time N:50], [self calculate_std:preprocessing_time N:50]);
    printf("summary prefix: %f %f\n", [self calculate_avg:prefix_scan_time N:50], [self calculate_std:prefix_scan_time N:50]);
    printf("summary duplicate: %f %f\n", [self calculate_avg:duplicate_keys_time N:50], [self calculate_std:duplicate_keys_time N:50]);
    printf("summary sorting: %f %f\n", [self calculate_avg:sort_time N:50], [self calculate_std:sort_time N:50]);
    printf("summary identify: %f %f\n", [self calculate_avg:identify_tile_time N:50], [self calculate_std:identify_tile_time N:50]);
    printf("summary render: %f %f\n", [self calculate_avg:render_time N:50], [self calculate_std:render_time N:50]);
    printf("summary calc: %f %f\n", [self calculate_avg:calculate_rays_time N:50], [self calculate_std:calculate_rays_time N:50]);
    printf("summary mlp: %f %f\n", [self calculate_avg:mlp_time N:50], [self calculate_std:mlp_time N:50]);
    printf("summary total: %f %f\n", [self calculate_avg:total_time N:50], [self calculate_std:total_time N:50]);
    printf("summary frame gpu: %f %f\n", [self calculate_avg:frame_gpu_time N:50], [self calculate_std:frame_gpu_time N:50]);


  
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
    [self frameGpuReset];

    [self updateGameState];
    
    uint32_t num_points = _scene->getNumPoints();
    int pow2size = 1 << (int)(ceil(log2f((float)num_points)));
    
    
    SpaceTimeGeomState* geom = new SpaceTimeGeomState(num_points);
    [self computeTemporalPreprocessing:geom];
   
    NSDate *methodFinishTemp = [NSDate date];
    temporal_preprocessing_time[current_frame_num] = [methodFinishTemp timeIntervalSinceDate:methodStart];
    [self statAdd:@"wall temporal_preprocess" value:temporal_preprocessing_time[current_frame_num]];
  
    [self computePreprocessing:geom];
    
    NSDate *methodFinishPre = [NSDate date];
    preprocessing_time[current_frame_num] = [methodFinishPre timeIntervalSinceDate:methodFinishTemp];
    [self statAdd:@"wall preprocess" value:preprocessing_time[current_frame_num]];
  
    uint32_t* points_offset = geom->GetPointOffsetsData();
    uint32_t* tiles_touched = geom->GetTilesTouchedData();
  
    [self prefixInsclusiveSumCpuWithInput:tiles_touched output:points_offset N:num_points];
    
    NSDate *methodFinishPrefix = [NSDate date];
    prefix_scan_time[current_frame_num] = [methodFinishPrefix timeIntervalSinceDate:methodFinishPre];
    [self statAdd:@"wall prefix_scan (cpu)" value:prefix_scan_time[current_frame_num]];
  
  
    TemporalUniforms * uniforms = (TemporalUniforms*)_uniformBuffers[_currentBufferIndex].contents;

    int num_rendered = points_offset[num_points-1];
    uniforms->num_rendered = num_rendered;
    size_t num_rendered_padded = (num_rendered / 512 + 1) * 512;
    GaussianBinningState* binning = new GaussianBinningState(num_rendered_padded);
    [self duplicateKeysWithGeomState:geom binningState:binning];

    NSDate *methodFinishDup = [NSDate date];
    duplicate_keys_time[current_frame_num] = [methodFinishDup timeIntervalSinceDate:methodFinishPrefix];
    [self statAdd:@"wall duplicate_keys" value:duplicate_keys_time[current_frame_num]];
  
    
    id<MTLBuffer> keysIn = (__bridge id<MTLBuffer>) binning->GetPointListKeysUnsortedData_MB();
    id<MTLBuffer> valuesIn = (__bridge id<MTLBuffer>) binning->GetPointListValuesUnsortedData_MB();
    SimpleRadixSort64bit_Metal rs;
    rs.sort(keysIn, valuesIn, num_rendered_padded);
    [self frameGpuAdd:rs.gpuTime stat:@"gpu sort"];
    
    NSDate *methodFinishSort = [NSDate date];
    sort_time[current_frame_num] = [methodFinishSort timeIntervalSinceDate:methodFinishDup];
    [self statAdd:@"wall sort" value:sort_time[current_frame_num]];
  
    
    
    uint64_t padding_offset = num_rendered_padded - num_rendered;
    // TODO: Add a setter to directly assign "sorted_padded + padding_offset" to point_list_keys of binning
    memcpy(binning->GetPointListKeysData(), ((uint64_t *)keysIn.contents) + padding_offset, num_rendered * sizeof(uint64_t));
    memcpy(binning->GetPointListValuesData(), ((uint32_t *)valuesIn.contents) + padding_offset, num_rendered * sizeof(uint32_t));
    
    
    
    SpaceTimeImageState* imgState = new SpaceTimeImageState(uniforms->width * uniforms->height);
    memset(imgState->GetRangesData(), 0, uniforms->grid.x * uniforms->grid.y * sizeof(uint32_t));
    
    
    
    
    [self identifyTileDeviceWithBinningState:binning imgState:imgState];
    NSDate *methodFinishId = [NSDate date];
    identify_tile_time[current_frame_num] = [methodFinishId timeIntervalSinceDate:methodFinishSort];
    [self statAdd:@"wall identify_tile" value:identify_tile_time[current_frame_num]];
  
    
    [self renderWithGeomState:geom binningState:binning imgState:imgState];
    
    NSDate *methodFinishRender = [NSDate date];
    render_time[current_frame_num] = [methodFinishRender timeIntervalSinceDate:methodFinishId];
    [self statAdd:@"wall render" value:render_time[current_frame_num]];
  
 
    [self calculateRaysWithImageState: imgState];
    
    NSDate *methodFinishCalc = [NSDate date];
    calculate_rays_time[current_frame_num] = [methodFinishCalc timeIntervalSinceDate:methodFinishRender];
    [self statAdd:@"wall calc_rays" value:calculate_rays_time[current_frame_num]];
  
 
    [self runMlpWithImgState:imgState];
    
    NSDate *methodFinishMlp = [NSDate date];
    mlp_time[current_frame_num] = [methodFinishMlp timeIntervalSinceDate:methodFinishCalc];
    [self statAdd:@"wall mlp (coreml)" value:mlp_time[current_frame_num]];
  
    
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
    [self frameGpuAccum:commandBuffer stat:@"gpu draw"];

    frame_gpu_time[current_frame_num] = [self frameGpuTotal];
    NSLog(@"frame GPU time = %f", [self frameGpuTotal]);

    NSDate *methodFinish  = [NSDate date];
    total_time[current_frame_num] = [methodFinish timeIntervalSinceDate:methodStart];
    [self statAdd:@"total wall" value:total_time[current_frame_num]];
    [self statAdd:@"total gpu" value:[self frameGpuTotal]];
    [self statAdd:@"cpu overhead (wall-gpu-mlp)" value:total_time[current_frame_num] - [self frameGpuTotal] - mlp_time[current_frame_num]];
  
   
    delete geom;
    delete binning;
    delete imgState;
    
    current_frame_num += 1;
    if(current_frame_num >= 50){
        current_frame_num = 0;
        [self printPerformance];
        [self statPrintSummaryAndReset];
    }
 
     
}


@end
