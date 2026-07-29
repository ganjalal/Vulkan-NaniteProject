#pragma once

// ---------------------------------------------------------------
// depth_pyramid.h
//
// The hierarchical depth buffer (HZB), and the compute pass that builds it.
//
// WHAT IT IS
// ----------
// A mip chain built from the scene's depth buffer, where each level takes the
// MAXIMUM of the 2x2 block below it rather than the average. A texel at
// level 5 therefore means: "across this 32x32 region of the screen, the
// farthest thing drawn was at depth D."
//
// That single property is what makes occlusion culling cheap. To test an
// object you project its bounding sphere to a screen-space rectangle, pick
// the level where that rectangle is about 2x2 texels, sample once, and
// compare. One texture read per object, regardless of how much geometry is
// actually in front of it.
//
// Because it stores the FARTHEST value, the test can only ever answer
// "definitely hidden" or "don't know". It never wrongly hides something.
//
// WHY IT IS A SEPARATE IMAGE FROM THE DEPTH BUFFER
// ------------------------------------------------
// Three reasons, all of them Vulkan being explicit about things Unity hides:
//   1. Depth formats generally do not advertise STORAGE usage, so a compute
//      shader cannot write into a D32_SFLOAT image. R32_SFLOAT can.
//   2. The depth attachment has one mip level by definition — the rasterizer
//      writes exactly one. A pyramid is nothing but mip levels.
//   3. The pyramid's base is the previous power of two BELOW the swapchain
//      size (1280x720 -> 1024x512). That matters: if a level has an odd
//      dimension, halving it drops a row, and the dropped row may hold the
//      farthest value — producing a max that is too near, which is the one
//      direction that causes false culling. Starting power-of-two makes
//      every subsequent halving exact.
//
// LIFETIME
// --------
// Split in two, following the same rule as the rest of the project:
//   DepthPyramidPipelines - format-dependent, NOT extent-dependent. Survives
//                           a resize untouched.
//   DepthPyramid          - window-sized. Dies and is rebuilt with the
//                           swapchain, exactly like the depth buffer.
// ---------------------------------------------------------------

#include "vk_pipeline.h"
#include "vk_swapchain.h"

// 16x16 = 256 threads. Unlike the culling dispatch this one is 2D, and the
// work is a plain texture read per thread, so matching warp width matters
// less than keeping the 2D footprint square for cache locality.
constexpr uint32_t HZB_WORKGROUP_SIZE = 16;

// Mirrors HzbPush in hzb.comp.hlsl. 16 bytes.
struct HzbPushConstants {
    uint32_t dstWidth;
    uint32_t dstHeight;
    uint32_t srcWidth;
    uint32_t srcHeight;
};

// Mirrors DebugPush in hzb_debug.frag.hlsl. 24 bytes, padding explicit.
struct HzbDebugPushConstants {
    uint32_t mipLevel;
    uint32_t pad0;
    uint32_t mipWidth;
    uint32_t mipHeight;
    float    nearPlane;
    float    farPlane;
};

struct DepthPyramidPipelines {
    // Compute: builds one level per dispatch.
    VkDescriptorSetLayout buildSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout      buildPipelineLayout = VK_NULL_HANDLE;
    VkPipeline            buildPipeline = VK_NULL_HANDLE;

    // Graphics: draws one level as a picture-in-picture overlay. Built
    // against the MAIN render pass — two pipelines can share a render pass
    // freely, and this one only differs in its shaders and in having depth
    // testing switched off.
    VkDescriptorSetLayout debugSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout      debugPipelineLayout = VK_NULL_HANDLE;
    VkPipeline            debugPipeline = VK_NULL_HANDLE;
};

struct DepthPyramid {
    VkImage       image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;

    // The whole chain in one view — used by the debug overlay, which picks a
    // level with the .z of a Load coordinate.
    VkImageView fullView = VK_NULL_HANDLE;

    // ONE VIEW PER LEVEL. A storage-image binding addresses exactly one mip
    // level; there is no "write to level N" parameter. This is the single
    // most surprising part of building a pyramid in Vulkan versus calling
    // GenerateMips in an engine.
    std::vector<VkImageView> mipViews;

    uint32_t width = 0;      // level 0 dimensions: previous power of two
    uint32_t height = 0;     // below the swapchain extent
    uint32_t mipCount = 0;

    // Owned here rather than by the renderer, because these sets point at
    // image views that die on resize. Keeping the pool with the images means
    // recreation is destroy-everything / create-everything, with no
    // half-stale descriptor left behind.
    VkDescriptorPool             descriptorPool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> buildSets;   // one per level
    VkDescriptorSet              debugSet = VK_NULL_HANDLE;
};

// Needs the main render pass, because the debug overlay pipeline is built
// against it.
void createDepthPyramidPipelines(const VulkanContext& ctx, VkRenderPass renderPass,
    DepthPyramidPipelines& pipes);

void destroyDepthPyramidPipelines(const VulkanContext& ctx, DepthPyramidPipelines& pipes);

// Sizes itself from the swapchain extent and points its level-0 descriptor at
// the swapchain's depth image view.
void createDepthPyramid(const VulkanContext& ctx, const Swapchain& sc,
    const DepthPyramidPipelines& pipes, DepthPyramid& pyramid);

void destroyDepthPyramid(const VulkanContext& ctx, DepthPyramid& pyramid);

// Records the whole chain: one dispatch per level, with a barrier between
// each because level N+1 reads what level N just wrote.
//
// Must be called OUTSIDE a render pass, and after the draw pass that
// produced the depth it reads.
void recordDepthPyramidBuild(const Swapchain& sc,
    const DepthPyramidPipelines& pipes,
    const DepthPyramid& pyramid,
    VkCommandBuffer cmd);

// Records the picture-in-picture overlay. Must be called INSIDE the main
// render pass. Leaves viewport and scissor restored to full screen.
void recordDepthPyramidOverlay(const Swapchain& sc,
    const DepthPyramidPipelines& pipes,
    const DepthPyramid& pyramid,
    uint32_t mipLevel,
    float nearPlane, float farPlane,
    VkCommandBuffer cmd);

// Makes the freshly built pyramid visible to its two readers: the late
// culling dispatch (compute) and the debug overlay (fragment). Recorded
// immediately after recordDepthPyramidBuild.
void recordDepthPyramidReadBarrier(const DepthPyramid& pyramid, VkCommandBuffer cmd);
