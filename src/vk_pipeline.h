#pragma once

// ---------------------------------------------------------------
// vk_pipeline.h
//
// The render pass and the graphics pipeline built against it. None of this
// depends on the window's extent, so a resize leaves it all intact — but
// only because viewport and scissor are declared DYNAMIC.
//
// The three pieces are exposed separately because the creation order is
// forced: the render pass needs the swapchain's image format, the
// framebuffers need the render pass, and the pipeline needs both the render
// pass and the descriptor set layout.
// ---------------------------------------------------------------

#include "vk_context.h"
#include "vk_swapchain.h"

struct RenderPipeline {
    // The EARLY pass: clears colour and depth, draws last frame's visible
    // set.
    VkRenderPass renderPass = VK_NULL_HANDLE;

    // The LATE pass: loads both attachments instead of clearing, draws
    // whatever the occlusion test newly admitted, and hands the image to the
    // presentation engine.
    //
    // Two render passes, ONE pipeline and ONE set of framebuffers. Render
    // pass COMPATIBILITY is defined by attachment formats and sample counts;
    // load and store ops are explicitly excluded from it. So a pipeline
    // built against the early pass is valid in the late pass, and a
    // framebuffer created for one works with the other. This is the payoff
    // for render passes being verbose up front.
    VkRenderPass lateRenderPass = VK_NULL_HANDLE;

    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout      pipelineLayout = VK_NULL_HANDLE;
    VkPipeline            pipeline = VK_NULL_HANDLE;
};

// Creates BOTH render passes.
void createRenderPass(const VulkanContext& ctx, const Swapchain& sc, RenderPipeline& rp);
void createDescriptorSetLayout(const VulkanContext& ctx, RenderPipeline& rp);
void createGraphicsPipeline(const VulkanContext& ctx, RenderPipeline& rp);

void destroyRenderPipeline(const VulkanContext& ctx, RenderPipeline& rp);
