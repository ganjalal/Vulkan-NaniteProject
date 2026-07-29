#pragma once

// ---------------------------------------------------------------
// renderer.h
//
// Per-frame state and the draw loop.
//
// The per-frame buffers are the thing to notice. visibleCommands and
// drawCount are WRITTEN BY THE GPU every frame, and with 2 frames in flight
// the GPU may still be reading frame N's copy while frame N+1's compute pass
// writes. So each frame slot gets its own. This is the same rule that forced
// per-frame uniform buffers, applied to GPU-written data.
// ---------------------------------------------------------------

#include "camera.h"
#include "culling.h"
#include "depth_pyramid.h"
#include "model.h"
#include "vk_pipeline.h"
#include "vk_resources.h"
#include "vk_swapchain.h"

// ---------------------------------------------------------------
// GPU timing
//
// One timestamp is written after each pass finishes. The interval between
// two consecutive slots is that pass's GPU time.
//
// Why this and not fps: at 2800 fps a frame is 0.36 ms, and a large share of
// that is presentation, driver overhead and the CPU loop. An fps number
// cannot tell you whether the meshlet culling dispatch costs more than the
// meshlets it removes. These can.
// ---------------------------------------------------------------
enum TimestampSlot : uint32_t {
    TS_FRAME_BEGIN = 0,
    TS_EARLY_INSTANCE_CULL,
    TS_EARLY_MESHLET_CULL,
    TS_EARLY_DRAW,
    TS_HZB_BUILD,
    TS_LATE_INSTANCE_CULL,
    TS_LATE_MESHLET_CULL,
    TS_LATE_DRAW,
    TS_COUNT
};

struct GpuTimings {
    double instanceCullMs = 0.0;   // both passes summed
    double meshletCullMs = 0.0;    // both passes summed
    double earlyDrawMs = 0.0;
    double hzbBuildMs = 0.0;
    double lateDrawMs = 0.0;
    double totalMs = 0.0;
    bool   valid = false;
};

// Everything that has to exist once per frame in flight.
//
// Every GPU-written buffer here is doubled: the early pass uses the first
// half, the late pass the second. One allocation each instead of two keeps
// the barrier count down and makes the offsets obvious at the call site.
struct FrameResources {
    Buffer uniformBuffer;      // view + proj, CPU-written
    Buffer cullUniforms;       // matrices, planes, toggles. CPU-written

    // GPU-written: which instances survived. 2 * instanceCount uints.
    Buffer visibleInstances;

    // GPU-written: two VkDispatchIndirectCommand records. The instance pass
    // increments .x as it compacts; the meshlet pass is launched with
    // vkCmdDispatchIndirect reading exactly that field. The counter IS the
    // launch size — no readback, no second pass to compute it.
    Buffer instanceDispatch;

    // GPU-written: which (instance, meshlet) pairs survived.
    // 2 * maxEntries MeshletEntry records.
    Buffer meshletEntries;

    // GPU-written: two VkDrawMeshTasksIndirectCommandEXT records. Same trick
    // one level down — the meshlet pass's atomic counter is the number of
    // mesh shader workgroups the draw launches.
    Buffer meshDraw;

    Buffer countReadback;      // host-visible copy of both command buffers

    VkDescriptorSet graphicsSet = VK_NULL_HANDLE;
    VkDescriptorSet instanceCullSet = VK_NULL_HANDLE;
    VkDescriptorSet meshletCullSet = VK_NULL_HANDLE;

    // Per frame, for the same reason every GPU-written buffer is per frame:
    // frame N+1 records into its pool while frame N's results are still
    // being read.
    VkQueryPool timestampPool = VK_NULL_HANDLE;

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkSemaphore     imageAvailable = VK_NULL_HANDLE;
    VkFence         inFlight = VK_NULL_HANDLE;
};

struct Renderer {
    Texture texture;

    // One uint per instance: was it visible last frame? Persistent across
    // frames and deliberately NOT per-frame-in-flight — it is a single
    // running state that the late pass writes and the next frame's early
    // pass reads. Ordering between those two comes from a barrier, not from
    // duplicating the buffer.
    Buffer visibility;

    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;

    std::vector<FrameResources> frames;
    uint32_t currentFrame = 0;

    // Toggled with C at runtime. Culling off means every instance is written
    // through unculled — same picture, same draw count, so it isolates the
    // cost of the culling pass itself.
    bool cullingEnabled = true;

    // Toggled with O. Independent of cullingEnabled, so the interesting
    // comparison — frustum only versus frustum plus occlusion — is one
    // keypress with everything else held constant.
    bool occlusionEnabled = true;

    // Toggled with K. Backface cone culling is meaningless at the instance
    // level and only exists once geometry is clustered, so this is the
    // switch that isolates what Layer 3 actually bought.
    bool coneCullEnabled = true;

    // Toggled with M. Flat per-meshlet colours instead of shading — the
    // fastest way to confirm clustering happened at all.
    bool showMeshlets = false;

    // Read back from the GPU, so they lag by MAX_FRAMES_IN_FLIGHT frames.
    // Fine for a debug counter, useless for anything the CPU must act on.
    uint32_t lastEarlyInstances = 0;
    uint32_t lastLateInstances = 0;
    uint32_t lastEarlyMeshlets = 0;
    uint32_t lastLateMeshlets = 0;

    uint32_t totalInstances = 0;
    uint32_t totalMeshlets = 0;      // worst case: every instance, every cluster
    uint32_t maxEntries = 0;         // capacity of ONE half of the entry list

    // Exponentially smoothed, because raw GPU timings jitter by tens of
    // percent frame to frame — clocks boost, other work interleaves. The raw
    // numbers are correct and unreadable; the smoothed ones are what you can
    // actually compare across a toggle.
    GpuTimings gpuTimings;

    // Depth-pyramid debug view. Toggled with H, level cycled with [ and ].
    // Now drawn in the LATE pass, which sits after the pyramid build, so it
    // shows the pyramid this frame's occlusion test actually used.
    bool     showDepthPyramid = false;
    uint32_t depthPyramidDebugMip = 0;
};

void createRenderer(const VulkanContext& ctx, const RenderPipeline& rp,
    const CullPipeline& cull, const Model& model, Renderer& r);

// The culling descriptor sets point at the depth pyramid, which is window-
// sized and therefore destroyed on every resize. This rewrites that one
// binding. Must be called once after createRenderer, and again after every
// pyramid rebuild — a descriptor still pointing at a destroyed image view is
// a use-after-free that nothing will warn you about until it crashes.
void updateCullPyramidDescriptors(const VulkanContext& ctx, Renderer& r,
    const DepthPyramid& pyramid);

void destroyRenderer(const VulkanContext& ctx, Renderer& r);

void drawFrame(const VulkanContext& ctx,
    Swapchain& sc,
    const RenderPipeline& rp,
    const CullPipeline& cull,
    const DepthPyramidPipelines& hzbPipes,
    DepthPyramid& pyramid,
    Renderer& r,
    const Model& model,
    const Camera& camera,
    bool& framebufferResized);
