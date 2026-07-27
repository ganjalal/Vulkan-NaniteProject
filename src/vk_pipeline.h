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
    VkRenderPass          renderPass = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout      pipelineLayout = VK_NULL_HANDLE;
    VkPipeline            pipeline = VK_NULL_HANDLE;
};

void createRenderPass(const VulkanContext& ctx, const Swapchain& sc, RenderPipeline& rp);
void createDescriptorSetLayout(const VulkanContext& ctx, RenderPipeline& rp);
void createGraphicsPipeline(const VulkanContext& ctx, RenderPipeline& rp);

void destroyRenderPipeline(const VulkanContext& ctx, RenderPipeline& rp);
