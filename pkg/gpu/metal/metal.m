#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum MetalStatus {
    MetalOk, MetalInvalidHandle, MetalInvalidDesc, MetalInvalidUsage,
    MetalOutOfBounds, MetalInvalidPipeline, MetalEncoderFailed, MetalSubmitFailed, MetalOutOfMemory,
};

enum { BindingsPerGroup = 8, VertexSlots = 8, ComputeGroups = 3, RenderGroups = 2 };
enum { CommandCapacity = 64 };

typedef struct {
    uint64_t resource;
    uint64_t offset;
    bool texture;
} MetalBinding;

@interface BloodMetalGroup : NSObject {
@public
    MetalBinding bindings[BindingsPerGroup];
}
@end
@implementation BloodMetalGroup
@end

@interface BloodMetalPipeline : NSObject
@property(nonatomic, strong) id<MTLRenderPipelineState> state;
@property(nonatomic) MTLPixelFormat format;
@property(nonatomic) NSUInteger samples;
@property(nonatomic) MTLCullMode cull;
@property(nonatomic) NSUInteger stride;
@end
@implementation BloodMetalPipeline
@end

@interface BloodMetalRecording : NSObject
@property(nonatomic, strong) id<MTLCommandBuffer> commands;
@property(nonatomic, strong) NSMutableSet<NSNumber *> *references;
@property(nonatomic, strong) id<MTLComputeCommandEncoder> compute;
@property(nonatomic, strong) id<MTLComputePipelineState> computePipeline;
@property(nonatomic, strong) id<MTLRenderCommandEncoder> render;
@property(nonatomic, strong) id<MTLTexture> renderTarget;
@property(nonatomic, strong) BloodMetalPipeline *renderPipeline;
@property(nonatomic) NSUInteger vertexBytes;
@property(nonatomic, strong) id<MTLBuffer> indexBuffer;
@property(nonatomic) NSUInteger indexOffset;
@property(nonatomic) NSUInteger indexBytes;
@property(nonatomic) NSUInteger indexWidth;
@end
@implementation BloodMetalRecording
@end

@interface BloodMetalDevice : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) NSMutableDictionary<NSNumber *, id> *objects;
@property(nonatomic, strong) NSMutableDictionary<NSNumber *, id<MTLCommandBuffer>> *pending;
@property(nonatomic, strong) NSMutableIndexSet *failed;
@property(nonatomic) uint64_t nextID;
@property(nonatomic) uint64_t submitted;
@property(nonatomic) uint64_t retired;
@property(nonatomic) NSUInteger recordings;
@end
@implementation BloodMetalDevice
@end

static BloodMetalDevice *device_from(void *context) {
    return (__bridge BloodMetalDevice *)context;
}

static uint64_t insert(BloodMetalDevice *device, id object) {
    if (!object || device.nextID == UINT64_MAX) { return 0; }
    uint64_t key = ++device.nextID;
    device.objects[@(key)] = object;
    return key;
}

// Retire only a prefix whose command buffers have each reached a terminal state.
// Record failures separately so old fences still report their exact result.
static void retire_completed(BloodMetalDevice *device) {
    while (device.retired < device.submitted) {
        uint64_t serial = device.retired + 1;
        NSNumber *key = @(serial);
        MTLCommandBufferStatus status = device.pending[key].status;
        if (status < MTLCommandBufferStatusCompleted) { break; }
        if (status == MTLCommandBufferStatusError) { [device.failed addIndex:serial]; }
        [device.pending removeObjectForKey:key];
        device.retired = serial;
    }
}

void *blood_gpu_metal_open(void) {
    @autoreleasepool {
        id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [metal newCommandQueueWithMaxCommandBufferCount:CommandCapacity];
        if (!queue) { return NULL; }
        BloodMetalDevice *device = [BloodMetalDevice new];
        device.device = metal;
        device.queue = queue;
        device.objects = [NSMutableDictionary new];
        device.pending = [NSMutableDictionary new];
        device.failed = [NSMutableIndexSet new];
        return (__bridge_retained void *)device;
    }
}

void blood_gpu_metal_close(void *context) {
    @autoreleasepool {
        BloodMetalDevice *device = (__bridge_transfer BloodMetalDevice *)context;
        for (id object in device.objects.objectEnumerator) {
            if ([object isKindOfClass:[BloodMetalRecording class]]) {
                BloodMetalRecording *record = object;
                [record.compute endEncoding];
                [record.render endEncoding];
            }
        }
        [device.pending[@(device.submitted)] waitUntilCompleted];
    }
}

void blood_gpu_metal_drop(void *context, uint64_t key) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        NSNumber *index = @(key);
        if ([device.objects[index] isKindOfClass:[BloodMetalRecording class]]) { --device.recordings; }
        [device.objects removeObjectForKey:index];
    }
}

uint64_t blood_gpu_metal_buffer(void *context, uint64_t size) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        if (size > device.device.maxBufferLength) { return 0; }
        return insert(device, [device.device newBufferWithLength:size options:MTLResourceStorageModeShared]);
    }
}

void *blood_gpu_metal_borrow_buffer(void *context, uint64_t key) {
    @autoreleasepool {
        return (__bridge void *)device_from(context).objects[@(key)];
    }
}

uint64_t blood_gpu_metal_fixture_untracked(void *context, uint64_t size) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        MTLResourceOptions options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        return insert(device, [device.device newBufferWithLength:size options:options]);
    }
}

int blood_gpu_metal_import_buffer(void *context, void *object, uint64_t size,
                                  uint8_t allow_untracked, uint64_t *raw) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)object;
        if (![buffer conformsToProtocol:@protocol(MTLBuffer)] || buffer.device != device.device) {
            return MetalInvalidHandle;
        }
        if (buffer.storageMode != MTLStorageModeShared || !buffer.contents ||
            (!allow_untracked && buffer.hazardTrackingMode == MTLHazardTrackingModeUntracked)) {
            return MetalInvalidUsage;
        }
        if (size > buffer.length) { return MetalOutOfBounds; }
        *raw = insert(device, buffer);
        return *raw ? MetalOk : MetalOutOfMemory;
    }
}

static bool fits(NSUInteger capacity, uint64_t offset, uint64_t length) {
    return offset <= capacity && length <= capacity - offset;
}

static int host_buffer(BloodMetalDevice *device, uint64_t key, uint64_t offset,
                       size_t count, id<MTLBuffer> __strong *buffer) {
    *buffer = device.objects[@(key)];
    if (!*buffer) { return MetalInvalidHandle; }
    if (!fits((*buffer).length, offset, count)) { return MetalOutOfBounds; }
    if (count != 0) {
        // Shared memory may still be in use by an earlier submission on this queue.
        [device.pending[@(device.submitted)] waitUntilCompleted];
        retire_completed(device);
    }
    return MetalOk;
}

int blood_gpu_metal_write(void *context, uint64_t key, uint64_t offset,
                          const uint8_t *data, size_t count) {
    @autoreleasepool {
        id<MTLBuffer> buffer;
        int status = host_buffer(device_from(context), key, offset, count, &buffer);
        if (status == MetalOk && count != 0) { memcpy((uint8_t *)buffer.contents + offset, data, count); }
        return status;
    }
}

int blood_gpu_metal_read(void *context, uint64_t key, uint64_t offset,
                         uint8_t *data, size_t count) {
    @autoreleasepool {
        id<MTLBuffer> buffer;
        int status = host_buffer(device_from(context), key, offset, count, &buffer);
        if (status == MetalOk && count != 0) { memcpy(data, (const uint8_t *)buffer.contents + offset, count); }
        return status;
    }
}

int blood_gpu_metal_texture(void *context, uint32_t width, uint32_t height,
                          uint32_t format, uint32_t usage, uint32_t levels, uint32_t samples,
                          uint64_t *raw) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        if (width > 16384 || height > 16384 || ![device.device supportsTextureSampleCount:samples]) {
            return MetalInvalidDesc;
        }
        MTLTextureDescriptor *desc = [MTLTextureDescriptor new];
        desc.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
        desc.width = width;
        desc.height = height;
        desc.pixelFormat = format;
        desc.usage = usage;
        desc.mipmapLevelCount = levels;
        desc.sampleCount = samples;
        desc.storageMode = MTLStorageModePrivate;
        *raw = insert(device, [device.device newTextureWithDescriptor:desc]);
        return *raw ? MetalOk : MetalOutOfMemory;
    }
}

static NSString *utf8(const uint8_t *bytes, size_t count) {
    return [[NSString alloc] initWithBytes:bytes length:count encoding:NSUTF8StringEncoding];
}

uint64_t blood_gpu_metal_shader(void *context, uint8_t binary, const uint8_t *data, size_t count) {
    @autoreleasepool {
        if (!count) { return 0; }
        BloodMetalDevice *device = device_from(context);
        if (binary) {
            // Dispatch owns a copy because Metal may retain the library bytes.
            void *copy = malloc(count);
            if (!copy) { return 0; }
            memcpy(copy, data, count);
            dispatch_data_t bytes = dispatch_data_create(copy, count, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
            return insert(device, [device.device newLibraryWithData:bytes error:NULL]);
        }
        NSString *source = utf8(data, count);
        return source ? insert(device, [device.device newLibraryWithSource:source options:nil error:NULL]) : 0;
    }
}

uint64_t blood_gpu_metal_compute_pipeline(void *context, uint64_t shader, const uint8_t *name, size_t count) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        id<MTLLibrary> library = device.objects[@(shader)];
        NSString *entry = utf8(name, count);
        id<MTLFunction> function = entry.length ? [library newFunctionWithName:entry] : nil;
        if (!function || function.functionType != MTLFunctionTypeKernel) { return 0; }
        return insert(device, [device.device newComputePipelineStateWithFunction:function error:NULL]);
    }
}

uint64_t blood_gpu_metal_render_pipeline(void *context, uint64_t shader,
        const uint8_t *vertex, size_t vertex_count, const uint8_t *fragment, size_t fragment_count,
        uint32_t color, uint32_t samples, uint32_t cull, uint32_t stride, uint8_t blend) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        id<MTLLibrary> library = device.objects[@(shader)];
        NSString *vs = utf8(vertex, vertex_count);
        NSString *fs = utf8(fragment, fragment_count);
        id<MTLFunction> v = vs.length ? [library newFunctionWithName:vs] : nil;
        id<MTLFunction> f = fs.length ? [library newFunctionWithName:fs] : nil;
        if (!v || v.functionType != MTLFunctionTypeVertex || !f || f.functionType != MTLFunctionTypeFragment ||
            ![device.device supportsTextureSampleCount:samples]) { return 0; }
        MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = v;
        desc.fragmentFunction = f;
        desc.rasterSampleCount = samples;
        MTLRenderPipelineColorAttachmentDescriptor *attachment = desc.colorAttachments[0];
        attachment.pixelFormat = color;
        if (blend) {
            attachment.blendingEnabled = YES;
            attachment.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            attachment.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
            attachment.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
        BloodMetalPipeline *pipe = [BloodMetalPipeline new];
        pipe.state = [device.device newRenderPipelineStateWithDescriptor:desc error:NULL];
        if (!pipe.state) { return 0; }
        pipe.format = color;
        pipe.samples = samples;
        pipe.cull = cull;
        pipe.stride = stride;
        return insert(device, pipe);
    }
}

uint64_t blood_gpu_metal_group(void *context) {
    @autoreleasepool { return insert(device_from(context), [BloodMetalGroup new]); }
}

int blood_gpu_metal_bind(void *context, uint64_t group, uint32_t slot, uint64_t resource,
                         uint64_t offset, uint8_t texture) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalGroup *bind = device.objects[@(group)];
        if (!bind || !device.objects[@(resource)]) { return MetalInvalidHandle; }
        if (slot >= BindingsPerGroup) { return MetalOutOfBounds; }
        if (bind->bindings[slot].resource) { return MetalInvalidUsage; }
        bind->bindings[slot] = (MetalBinding){resource, offset, texture != 0};
        return MetalOk;
    }
}

static bool group_live(BloodMetalDevice *device, BloodMetalGroup *group) {
    if (!group) { return false; }
    for (unsigned i = 0; i < BindingsPerGroup; ++i) {
        uint64_t key = group->bindings[i].resource;
        if (key && !device.objects[@(key)]) { return false; }
    }
    return true;
}

int blood_gpu_metal_finish_group(void *context, uint64_t group) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        if (group_live(device, device.objects[@(group)])) { return MetalOk; }
        [device.objects removeObjectForKey:@(group)];
        return MetalInvalidHandle;
    }
}

uint64_t blood_gpu_metal_encoder(void *context) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        retire_completed(device);
        // Metal blocks commandBuffer allocation at the queue's limit. Recordings
        // still held by the caller cannot make progress while that call blocks.
        if (device.recordings + device.pending.count >= CommandCapacity) { return 0; }
        BloodMetalRecording *record = [BloodMetalRecording new];
        record.commands = [device.queue commandBuffer];
        record.references = [NSMutableSet new];
        uint64_t key = record.commands ? insert(device, record) : 0;
        if (key) { ++device.recordings; }
        return key;
    }
}

int blood_gpu_metal_copy_buffer(void *context, uint64_t record, uint64_t source, uint64_t source_offset,
                                uint64_t dest, uint64_t dest_offset, uint64_t count) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        id<MTLBuffer> src = device.objects[@(source)];
        id<MTLBuffer> dst = device.objects[@(dest)];
        if (!r || !src || !dst) { return MetalInvalidHandle; }
        if (src == dst) { return MetalInvalidUsage; }
        if (!fits(src.length, source_offset, count) || !fits(dst.length, dest_offset, count)) { return MetalOutOfBounds; }
        if (!count) { return MetalOk; }
        id<MTLBlitCommandEncoder> blit = [r.commands blitCommandEncoder];
        if (!blit) { return MetalEncoderFailed; }
        [blit copyFromBuffer:src sourceOffset:source_offset toBuffer:dst destinationOffset:dest_offset size:count];
        [blit endEncoding];
        [r.references addObject:@(source)];
        [r.references addObject:@(dest)];
        return MetalOk;
    }
}

int blood_gpu_metal_copy_texture(void *context, uint64_t record, uint64_t buffer, uint64_t texture,
        uint64_t offset, uint64_t row_pitch, uint32_t width, uint32_t height, uint8_t upload) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        id<MTLBuffer> buf = device.objects[@(buffer)];
        id<MTLTexture> tex = device.objects[@(texture)];
        if (!r || !buf || !tex) { return MetalInvalidHandle; }
        if (!width || !height) { return MetalOk; }
        id<MTLBlitCommandEncoder> blit = [r.commands blitCommandEncoder];
        if (!blit) { return MetalEncoderFailed; }
        MTLSize size = MTLSizeMake(width, height, 1);
        MTLOrigin origin = MTLOriginMake(0, 0, 0);
        if (upload) {
            [blit copyFromBuffer:buf sourceOffset:offset sourceBytesPerRow:row_pitch sourceBytesPerImage:0
                      sourceSize:size toTexture:tex destinationSlice:0 destinationLevel:0 destinationOrigin:origin];
        } else {
            [blit copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:origin sourceSize:size
                         toBuffer:buf destinationOffset:offset destinationBytesPerRow:row_pitch destinationBytesPerImage:0];
        }
        [blit endEncoding];
        [r.references addObject:@(buffer)];
        [r.references addObject:@(texture)];
        return MetalOk;
    }
}

int blood_gpu_metal_begin_compute(void *context, uint64_t record) {
    @autoreleasepool {
        BloodMetalRecording *r = device_from(context).objects[@(record)];
        r.compute = [r.commands computeCommandEncoder];
        return r.compute ? MetalOk : MetalEncoderFailed;
    }
}

int blood_gpu_metal_set_compute(void *context, uint64_t record, uint64_t pipeline) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        id<MTLComputePipelineState> pipe = device.objects[@(pipeline)];
        if (!r.compute || !pipe) { return MetalInvalidHandle; }
        [r.compute setComputePipelineState:pipe];
        r.computePipeline = pipe;
        [r.references addObject:@(pipeline)];
        return MetalOk;
    }
}

int blood_gpu_metal_set_group(void *context, uint64_t record, uint32_t index, uint64_t group, uint8_t render) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        BloodMetalGroup *bind = device.objects[@(group)];
        if (!(render ? r.render != nil : r.compute != nil) || !group_live(device, bind)) { return MetalInvalidHandle; }
        if (index >= (render ? RenderGroups : ComputeGroups)) { return MetalOutOfBounds; }
        if (render) {
            for (unsigned i = 0; i < BindingsPerGroup; ++i) {
                MetalBinding entry = bind->bindings[i];
                if (entry.texture && device.objects[@(entry.resource)] == r.renderTarget) {
                    return MetalInvalidUsage;
                }
            }
        }
        NSUInteger start = index * BindingsPerGroup + (render ? VertexSlots : 0);
        for (unsigned i = 0; i < BindingsPerGroup; ++i) {
            MetalBinding entry = bind->bindings[i];
            id resource = entry.resource ? device.objects[@(entry.resource)] : nil;
            id<MTLBuffer> buffer = entry.texture ? nil : resource;
            id<MTLTexture> texture = entry.texture ? resource : nil;
            NSUInteger slot = start + i;
            if (render) {
                [r.render setVertexBuffer:buffer offset:entry.offset atIndex:slot];
                [r.render setFragmentBuffer:buffer offset:entry.offset atIndex:slot];
                [r.render setVertexTexture:texture atIndex:slot];
                [r.render setFragmentTexture:texture atIndex:slot];
            } else {
                [r.compute setBuffer:buffer offset:entry.offset atIndex:slot];
                [r.compute setTexture:texture atIndex:slot];
            }
            if (entry.resource) { [r.references addObject:@(entry.resource)]; }
        }
        [r.references addObject:@(group)];
        return MetalOk;
    }
}

int blood_gpu_metal_dispatch(void *context, uint64_t record, uint32_t x, uint32_t y, uint32_t z) {
    @autoreleasepool {
        BloodMetalRecording *r = device_from(context).objects[@(record)];
        if (!r.computePipeline) { return MetalInvalidPipeline; }
        NSUInteger width = MIN(x, MIN(r.computePipeline.threadExecutionWidth,
                                      r.computePipeline.maxTotalThreadsPerThreadgroup));
        // Metal validates the padded grid against ushort and uint position types.
        // Keep the usual SIMD width unless padding crosses a representable limit.
        uint64_t padded = ((uint64_t)x + width - 1) / width * width;
        if ((x <= UINT16_MAX && padded > UINT16_MAX) || padded > UINT32_MAX) {
            while (x % width != 0) { --width; }
        }
        [r.compute dispatchThreads:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        return MetalOk;
    }
}

int blood_gpu_metal_dispatch_threadgroups(void *context, uint64_t record,
        uint32_t x, uint32_t y, uint32_t z, uint32_t width, uint32_t height, uint32_t depth) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        if (!r.computePipeline) { return MetalInvalidPipeline; }
        MTLSize limit = device.device.maxThreadsPerThreadgroup;
        if (!x || !y || !z || !width || !height || !depth ||
            width > limit.width || height > limit.height || depth > limit.depth ||
            width > r.computePipeline.maxTotalThreadsPerThreadgroup / height / depth ||
            x > UINT32_MAX / width || y > UINT32_MAX / height || z > UINT32_MAX / depth) {
            return MetalInvalidDesc;
        }
        [r.compute dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(width, height, depth)];
        return MetalOk;
    }
}

int blood_gpu_metal_begin_render(void *context, uint64_t record, uint64_t target,
        uint8_t load, uint8_t store, float red, float green, float blue, float alpha) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        id<MTLTexture> texture = device.objects[@(target)];
        if (!r || !texture) { return MetalInvalidHandle; }
        MTLRenderPassDescriptor *desc = [MTLRenderPassDescriptor renderPassDescriptor];
        MTLRenderPassColorAttachmentDescriptor *color = desc.colorAttachments[0];
        color.texture = texture;
        color.loadAction = load ? MTLLoadActionLoad : MTLLoadActionClear;
        color.storeAction = store ? MTLStoreActionStore : MTLStoreActionDontCare;
        color.clearColor = MTLClearColorMake(red, green, blue, alpha);
        r.render = [r.commands renderCommandEncoderWithDescriptor:desc];
        if (!r.render) { return MetalEncoderFailed; }
        r.renderTarget = texture;
        [r.references addObject:@(target)];
        return MetalOk;
    }
}

int blood_gpu_metal_set_render(void *context, uint64_t record, uint64_t pipeline) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        BloodMetalPipeline *pipe = device.objects[@(pipeline)];
        if (!r.render || !pipe) { return MetalInvalidHandle; }
        if (r.renderTarget.pixelFormat != pipe.format || r.renderTarget.sampleCount != pipe.samples) { return MetalInvalidPipeline; }
        [r.render setRenderPipelineState:pipe.state];
        [r.render setCullMode:pipe.cull];
        r.renderPipeline = pipe;
        [r.references addObject:@(pipeline)];
        return MetalOk;
    }
}

int blood_gpu_metal_vertex(void *context, uint64_t record, uint32_t slot, uint64_t buffer,
                           uint64_t offset, uint64_t size) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        id<MTLBuffer> b = device.objects[@(buffer)];
        if (!r.render || !b) { return MetalInvalidHandle; }
        if (slot >= VertexSlots) { return MetalOutOfBounds; }
        [r.render setVertexBuffer:b offset:offset atIndex:slot];
        if (slot == 0) { r.vertexBytes = size; }
        [r.references addObject:@(buffer)];
        return MetalOk;
    }
}

int blood_gpu_metal_index(void *context, uint64_t record, uint64_t buffer,
                          uint64_t offset, uint64_t size, uint32_t width) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        id<MTLBuffer> b = device.objects[@(buffer)];
        if (!r.render || !b) { return MetalInvalidHandle; }
        r.indexBuffer = b;
        r.indexOffset = offset;
        r.indexBytes = size;
        r.indexWidth = width;
        [r.references addObject:@(buffer)];
        return MetalOk;
    }
}

int blood_gpu_metal_scissor(void *context, uint64_t record, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    @autoreleasepool {
        BloodMetalRecording *r = device_from(context).objects[@(record)];
        if (!r.render) { return MetalInvalidHandle; }
        if (!fits(r.renderTarget.width, x, w) || !fits(r.renderTarget.height, y, h)) { return MetalOutOfBounds; }
        [r.render setScissorRect:(MTLScissorRect){x, y, w, h}];
        return MetalOk;
    }
}

int blood_gpu_metal_draw(void *context, uint64_t record, uint32_t vertices, uint32_t instances,
                         uint32_t first_vertex, uint32_t first_instance) {
    @autoreleasepool {
        BloodMetalRecording *r = device_from(context).objects[@(record)];
        if (!r.renderPipeline) { return MetalInvalidPipeline; }
        NSUInteger stride = r.renderPipeline.stride;
        if (stride && !fits(r.vertexBytes / stride, first_vertex, vertices)) { return MetalOutOfBounds; }
        [r.render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:first_vertex vertexCount:vertices
                   instanceCount:instances baseInstance:first_instance];
        return MetalOk;
    }
}

int blood_gpu_metal_draw_indexed(void *context, uint64_t record, uint32_t indices, uint32_t instances,
                                 uint32_t first_index, int32_t base_vertex, uint32_t first_instance) {
    @autoreleasepool {
        BloodMetalRecording *r = device_from(context).objects[@(record)];
        if (!r.renderPipeline) { return MetalInvalidPipeline; }
        if (!r.indexBuffer || (r.renderPipeline.stride && r.vertexBytes < r.renderPipeline.stride)) { return MetalInvalidUsage; }
        if (!fits(r.indexBytes / r.indexWidth, first_index, indices)) { return MetalOutOfBounds; }
        MTLIndexType type = r.indexWidth == 2 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
        [r.render drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:indices indexType:type
            indexBuffer:r.indexBuffer indexBufferOffset:r.indexOffset + first_index * r.indexWidth
            instanceCount:instances baseVertex:base_vertex baseInstance:first_instance];
        return MetalOk;
    }
}

void blood_gpu_metal_end_pass(void *context, uint64_t record) {
    @autoreleasepool {
        BloodMetalRecording *r = device_from(context).objects[@(record)];
        [r.compute endEncoding];
        r.compute = nil;
        r.computePipeline = nil;
        [r.render endEncoding];
        r.render = nil;
        r.renderPipeline = nil;
        r.renderTarget = nil;
        r.vertexBytes = 0;
        r.indexBuffer = nil;
    }
}

int blood_gpu_metal_submit(void *context, uint64_t record, uint64_t *serial) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        BloodMetalRecording *r = device.objects[@(record)];
        [device.objects removeObjectForKey:@(record)];
        if (!r) { return MetalInvalidHandle; }
        --device.recordings;
        for (NSNumber *key in r.references) {
            if (!device.objects[key]) { return MetalInvalidHandle; }
        }
        // NSIndexSet uses NSNotFound as the invalid index sentinel.
        if (device.submitted >= NSNotFound - 1) { return MetalSubmitFailed; }
        retire_completed(device);
        *serial = ++device.submitted;
        device.pending[@(*serial)] = r.commands;
        [r.commands commit];
        return MetalOk;
    }
}

uint8_t blood_gpu_metal_poll(void *context, uint64_t serial) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        retire_completed(device);
        if (!serial || serial > device.submitted) { return 0; }
        if (serial <= device.retired) { return ![device.failed containsIndex:serial]; }
        return device.pending[@(serial)].status == MTLCommandBufferStatusCompleted;
    }
}

int blood_gpu_metal_wait(void *context, uint64_t serial) {
    @autoreleasepool {
        BloodMetalDevice *device = device_from(context);
        if (!serial || serial > device.submitted) { return MetalInvalidHandle; }
        id<MTLCommandBuffer> command = device.pending[@(serial)];
        [command waitUntilCompleted];
        retire_completed(device);
        if (serial <= device.retired) {
            return [device.failed containsIndex:serial] ? MetalSubmitFailed : MetalOk;
        }
        return command.status == MTLCommandBufferStatusCompleted ? MetalOk : MetalSubmitFailed;
    }
}
