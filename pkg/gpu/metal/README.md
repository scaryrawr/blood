# gpu.metal

Direct Metal implementation of `gpu.Gpu` for Apple silicon macOS. It links the system Metal and Foundation frameworks. Use it for compute shaders and offscreen rendering.

Add `Dep { name: "gpu.metal", allow_ffi: true }` to a workspace member (and `Dep { name: "gpu" }` to use the service directly). Wire the provider at an entry point or test:

```blood
provide { gpu.metal.Runtime, gpu.metal.Live } {
    let b = gpu.Gpu.create_buffer(gpu.BufferDesc {
        size: 4,
        usage: gpu.BufferUsage.from_bits(gpu.BUF_COPY_DST | gpu.BUF_COPY_SRC),
    })?
    defer gpu.Gpu.destroy_buffer(move b)
    gpu.Gpu.write_buffer(mut b, 0, [1, 2, 3, 4])?
}
```

Each provider scope owns one device queue. `Live` fails with `.NoDevice` if Metal cannot open it. Buffers use shared storage, and CPU transfers wait for earlier submissions on the queue. Textures use private storage and transfer through blits. Command recording borrows resources; keep their handles live through `submit`. Submitted work retains those resources through completion. `poll_fence` reports successful completion; `wait_fence` reports a failed command as `.SubmitFailed`.

Each queue has 64 command slots shared by recordings, finished commands, and in-flight submissions. `begin_encoder` returns `.EncoderFailed` when the queue is full. Discard unused commands or wait for submitted work before retrying.

- Shaders accept MSL source or compiled `.metallib` bytes. `dispatch` takes a logical thread grid; the backend picks its threadgroup shape.
- Bindings map directly to MSL buffer and texture indices. For compute, group `g` and binding `b` use `8*g + b` (three groups). For render, they use `8 + 8*g + b` in both shader stages (two groups). Render vertex slots `0..7` are reserved for `set_vertex_buffer`. Buffer binding sizes are host-side range checks; shaders must honor the range they receive.
- The render pass supports one color attachment and triangle draws, including indexed draws, with vertices read explicitly in MSL. The service has no depth attachment, multisample resolve, sampler bindings, or presentation surface. Texture copies cover all of mip level zero and do not support depth or multisample textures. The maximum row pitch is 16,384 times the texture's bytes per pixel.
- A provider scope does not recreate a lost device; open a new scope to get a new queue and handles.

## Shared buffers and explicit compute groups

`Live` also provides `gpu.metal.Metal`. A helper using both services declares `needs { gpu.Gpu, gpu.metal.Metal }`. Inside that scope:

```blood
let b = gpu.metal.Metal.import_buffer(object, gpu.BufferDesc {
    size: byte_count,
    usage: gpu.BufferUsage.from_bits(gpu.BUF_STORAGE),
})?
defer gpu.Gpu.destroy_buffer(move b)
```

Pass a borrowed `std.ffi.Ptr<u8>` from trusted native code (`(__bridge void *)buffer` for a live Objective-C `id<MTLBuffer>`). A CPU contents pointer, a stale address or a pointer to another runtime's wrapper can crash the process. Null, a non-buffer object or a different device returns `.InvalidHandle`. The buffer must have CPU-accessible shared storage and hazard tracking (`.InvalidUsage` otherwise). The usual descriptor rules apply. `size` exposes a prefix starting at byte zero; exceeding the allocation returns `.OutOfBounds`. Use binding offsets for aligned views. Shaders must respect the logical range. Copies between two imports of the same object are rejected.

Import retains the object without copying bytes or consuming the caller's reference. Keep the handle through `submit`; normal Metal command buffers retain encoded resources until completion. For pooled or no-copy storage, keep the backing allocation reserved separately until completion. Finish external producer work before using the buffer here. Wait for `gpu.Gpu.wait_fence(fence)?` before any conflicting CPU access, other queue use or allocator reuse. Import does no cross-queue synchronization.

### Externally synchronized untracked storage

`gpu.metal.Metal.import_synchronized_buffer(object, desc)?` additionally accepts `MTLHazardTrackingModeUntracked`. All other import checks still apply. **The caller supplies synchronization.** This call inserts no waits or barriers and leaves hazard tracking unchanged. Use it only when you control every access to the allocation:

1. Keep the allocation owner alive and prevent pool reuse. Retaining the Metal object alone gives Blood no ownership of the pool allocation.
2. Finish prior CPU and GPU work on every alias before dispatch. Allow no concurrent external accesses, including via views or other queues.
3. Use one dispatch per submission touching the untracked allocation. Wait for its fence before another use, even on this queue. Only after completion may the external owner reuse or release the backing allocation.

### One synchronous dispatch

Use `gpu.metal.compute_sync` with a pipeline from the same `Live` scope. It needs `{ gpu.Gpu, gpu.metal.Metal }` and fails with `gpu.Error`. For a kernel with two MSL buffers and 256 threads:

```blood
let desc = gpu.BufferDesc { size: 1024, usage: gpu.BufferUsage.from_bits(gpu.BUF_STORAGE) }
let src = gpu.metal.ExternalBinding { index: 0, object: input, desc, size: 1024 }
let dst = gpu.metal.ExternalBinding { index: 1, object: output, desc, size: 1024 }
gpu.metal.compute_sync(pipe, [src, dst], 8, 1, 1, 32, 1, 1)?
```

Supply one to eight distinct group-zero indices (`0..7`) in any order. `desc.size` is the accessible prefix of the allocation. `offset` defaults to zero and must be a multiple of 256 bytes; binding `size` must be positive, divisible by four and fit inside that prefix at `offset`. Supply every buffer the shader uses and ensure the kernel stays within each range. The last six arguments are group counts followed by threads per group.

The helper borrows the pipeline and uses synchronized imports. Finish prior work and keep the backing owners alive and exclusively available for the entire call, including all aliases. It submits once on the provider queue, waits for successful fence completion and releases temporary handles on success or failure. On error, discard the output. The caller controls external command encoders and pool ownership.

### Explicit compute groups

After setting the compute pipeline and bindings, `gpu.metal.Metal.dispatch_threadgroups(mut pass, 2, 3, 1, 8, 4, 1)?` launches 2 × 3 × 1 whole groups of 8 × 4 × 1 threads (16 × 12 × 1 threads total). All six dimensions are `u32`. Zero dimensions, device or pipeline group-limit violations and grid axes exceeding `u32` return `.InvalidDesc`. Choose a grid that fits the shader's index types and guard any extra lanes in the shader. `gpu.Gpu.dispatch` still takes a logical grid and chooses the group shape automatically.

## Tests

The **GPU package** workflow checks the portable code on Linux. Use **Run workflow** for the macOS build. Select **Require a Metal device** to fail when hardware validation is unavailable. For a local hardware run, check that the default device is present first:

```sh
swift -e 'import Metal; print(MTLCreateSystemDefaultDevice()!.name)'
```

On Blood 0.0.19, declare nullable C pointer returns as `Option<std.ffi.Ptr<u8>>` in the extern service. A plain `Ptr` traps on a null return before `.is_null()` can run. This applies to external buffer suppliers too: unwrap the option before calling either import method. The lifetime test exercises a null lookup after the external owner drops its buffer.

To reproduce the no-device case locally, temporarily return `NULL` at the start of `blood_gpu_metal_open` and run a native test under `provide { Runtime }`. Check that `device_available()` is false and `try { provide { Live } { gpu.Gpu.device_gen() } }` returns `.Err(.NoDevice)`. Restore the native function before running the hardware suite.

Run the hardware tests from the Blood workspace on a Mac with Metal available. They bypass GPU work on hosts without a Metal device:

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 blood test pkg/gpu/metal/metal_tests.blood --engine native
```
