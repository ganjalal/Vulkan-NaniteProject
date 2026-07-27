#pragma once

// ---------------------------------------------------------------
// renderer.h
//
// Per-frame state and the draw loop: the texture, uniform buffers,
// descriptor sets, command buffers, and the frame-indexed sync objects.
//
// Geometry now lives in a Model, and the view matrix comes from a Camera.
// Both are owned by main and passed in — the renderer draws what it's given
// rather than owning the scene.
//
// Note the sync split. Everything here is indexed by FRAME and sized by
// MAX_FRAMES_IN_FLIGHT, so a resize leaves it alone. The per-IMAGE
// renderFinished semaphores live on the Swapchain instead, because their
// count is dictated by the swapchain.
// ---------------------------------------------------------------

#include "camera.h"
#include "model.h"
#include "vk_pipeline.h"
#include "vk_resources.h"
#include "vk_swapchain.h"

struct Renderer {
    Texture texture;

    // One per frame in flight — the CPU writes these while the GPU reads the
    // other. VMA keeps them mapped, so there's no separate pointer array.
    std::vector<Buffer> uniformBuffers;

    VkDescriptorPool             descriptorPool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> descriptorSets;   // freed with the pool
    std::vector<VkCommandBuffer> commandBuffers;   // freed with the pool

    // Per frame-in-flight.
    std::vector<VkSemaphore> imageAvailableSemaphores;
    std::vector<VkFence>     inFlightFences;

    uint32_t currentFrame = 0;

    // Draws issued last frame. Currently always drawItems.size(); once GPU
    // culling exists this is what proves it's doing something.
    uint32_t lastDrawCount = 0;
};

void createRenderer(const VulkanContext& ctx, const RenderPipeline& rp, Renderer& r);
void destroyRenderer(const VulkanContext& ctx, Renderer& r);

// Records and submits one frame. Handles swapchain staleness internally, so
// it needs a mutable Swapchain and the render pass to rebuild framebuffers.
void drawFrame(const VulkanContext& ctx,
    Swapchain& sc,
    const RenderPipeline& rp,
    Renderer& r,
    const Model& model,
    const Camera& camera,
    bool& framebufferResized);
