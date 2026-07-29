#pragma once

// ---------------------------------------------------------------
// culling.h
//
// The compute pipeline that decides what gets drawn.
//
// The shape of GPU-driven rendering, in seven bindings:
//
//   0 instances       (read)   every object's transform + bounding sphere
//   1 sourceCommands  (read)   every object's draw command, built once
//   2 visibleCommands (write)  survivors, packed tight. TWICE instance count:
//                              the early pass fills the first half, the late
//                              pass the second
//   3 drawCounts      (write)  two uints: early count, late count
//   4 visibility      (r/w)    one uint per instance, PERSISTENT ACROSS
//                              FRAMES. Written by the late pass, read by the
//                              next frame's early pass
//   5 cullUniforms    (read)   matrices, planes, toggles
//   6 depthPyramid    (read)   the HZB, for the occlusion test
//
// The compute shader runs TWICE per frame with a different push-constant
// pass index. See cull.comp.hlsl for why.
//
// The CPU never learns the answer. It doesn't need to.
// ---------------------------------------------------------------

#include "vk_context.h"

// Two compute pipelines, one per level of the hierarchy.
//
//   instance level  one thread per instance. Frustum + occlusion. Emits a
//                   compacted list of visible instance indices, and sets the
//                   NEXT pass's dispatch size by the same atomic that does
//                   the compaction.
//
//   meshlet level   one WORKGROUP per visible instance, launched indirectly
//                   with that count. Frustum + backface cone + occlusion per
//                   cluster. Emits (instance, meshlet) pairs and sets the
//                   DRAW's workgroup count the same way.
//
// Each level narrows the work the next one sees. Without the instance level,
// the meshlet level would test every cluster of every object every frame;
// without the meshlet level, a sphere facing away from you still draws all
// of its back half.
struct CullPipeline {
    VkDescriptorSetLayout instanceSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout      instanceLayout = VK_NULL_HANDLE;
    VkPipeline            instancePipeline = VK_NULL_HANDLE;

    VkDescriptorSetLayout meshletSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout      meshletLayout = VK_NULL_HANDLE;
    VkPipeline            meshletPipeline = VK_NULL_HANDLE;
};

void createCullPipeline(const VulkanContext& ctx, CullPipeline& cull);
void destroyCullPipeline(const VulkanContext& ctx, CullPipeline& cull);

// Pulls the six frustum planes out of a combined view-projection matrix
// (the Gribb-Hartmann method). Each plane comes back normalised, with
// xyz = inward-facing normal and w = distance, so a point is inside when
// dot(normal, p) + w >= 0.
void extractFrustumPlanes(const glm::mat4& viewProj, glm::vec4 outPlanes[6]);
