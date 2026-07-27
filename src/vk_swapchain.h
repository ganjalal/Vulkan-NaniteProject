#pragma once

// ---------------------------------------------------------------
// vk_swapchain.h
//
// Everything whose size is dictated by the window. When the surface changes
// shape, all of this is stale and gets rebuilt together.
//
// What SURVIVES a resize, and why:
//   instance, device, queues     - nothing to do with window size
//   render pass                  - depends on FORMATS, not extent
//   graphics pipeline            - only because viewport and scissor are
//                                  DYNAMIC. Bake them into the pipeline and
//                                  it would need rebuilding too.
//   descriptor sets, buffers     - not window-sized
//   command pool, per-frame sync - not window-sized
//
// The depth buffer does NOT survive: it must match the swapchain extent
// exactly. It's the piece most often left behind, and the symptom is a
// framebuffer-attachment size mismatch on the first resize.
// ---------------------------------------------------------------

#include "vk_context.h"

struct Swapchain {
    VkSwapchainKHR handle = VK_NULL_HANDLE;

    std::vector<VkImage>       images;         // owned by the swapchain
    std::vector<VkImageView>   imageViews;
    std::vector<VkFramebuffer> framebuffers;

    VkFormat   imageFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};

    // Depth attachment — ours to create, unlike the swapchain images.
    // Allocated through VMA with a dedicated block, since render targets are
    // large, long-lived, and worth keeping in the fastest heap.
    VkImage       depthImage = VK_NULL_HANDLE;
    VmaAllocation depthAllocation = VK_NULL_HANDLE;
    VkImageView   depthImageView = VK_NULL_HANDLE;

    // Per image, not per frame: present waits on these, and acquire order is
    // not guaranteed to follow the frame counter. Because the count is tied
    // to the swapchain image count, they belong to the swapchain's lifetime.
    std::vector<VkSemaphore> renderFinishedSemaphores;
};

// Builds the swapchain, its image views, the depth attachment, and the
// per-image semaphores. Framebuffers come after, because they need a render
// pass, which in turn needs the image format chosen here.
void createSwapchain(const VulkanContext& ctx, Swapchain& sc);

void createSwapchainFramebuffers(const VulkanContext& ctx, Swapchain& sc,
    VkRenderPass renderPass);

void destroySwapchain(const VulkanContext& ctx, Swapchain& sc);

// Blocks while the window is minimized, waits for the device to go idle,
// then tears down and rebuilds everything above.
void recreateSwapchain(const VulkanContext& ctx, Swapchain& sc,
    VkRenderPass renderPass);
