#include "vk_swapchain.h"
#include "vk_resources.h"

#include <algorithm>
#include <iostream>
#include <limits>

// ---------------------------------------------------------------
// Selection helpers
// ---------------------------------------------------------------

static const char* presentModeName(VkPresentModeKHR mode) {
    switch (mode) {
    case VK_PRESENT_MODE_IMMEDIATE_KHR:    return "IMMEDIATE (tears, lowest latency)";
    case VK_PRESENT_MODE_MAILBOX_KHR:      return "MAILBOX (triple buffered)";
    case VK_PRESENT_MODE_FIFO_KHR:         return "FIFO (v-sync)";
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO_RELAXED";
    default:                               return "other";
    }
}

static VkSurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& available) {
    for (const auto& f : available) {
        if (f.format == VK_FORMAT_B8G8R8A8_SRGB &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            return f;
        }
    }
    // Fallback: anything beats failing. May not be sRGB, which would mean
    // handling gamma yourself.
    return available[0];
}

static VkPresentModeKHR chooseSwapPresentMode(const std::vector<VkPresentModeKHR>& available) {
    for (const auto& m : available) {
        if (m == VK_PRESENT_MODE_MAILBOX_KHR) return m;
    }
    return VK_PRESENT_MODE_FIFO_KHR;   // always supported
}

static VkExtent2D chooseSwapExtent(GLFWwindow* window, const VkSurfaceCapabilitiesKHR& caps) {
    // A real size means the surface dictates it; UINT32_MAX means we choose.
    if (caps.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
        return caps.currentExtent;
    }

    // Framebuffer size, not window size — these differ on high-DPI displays.
    int w = 0, h = 0;
    glfwGetFramebufferSize(window, &w, &h);

    VkExtent2D actual{ (uint32_t)w, (uint32_t)h };
    actual.width = std::clamp(actual.width,
        caps.minImageExtent.width,
        caps.maxImageExtent.width);
    actual.height = std::clamp(actual.height,
        caps.minImageExtent.height,
        caps.maxImageExtent.height);
    return actual;
}

// ---------------------------------------------------------------
// Creation
// ---------------------------------------------------------------

static void createDepthResources(const VulkanContext& ctx, Swapchain& sc) {
    VkFormat depthFormat = findDepthFormat(ctx);

    // mipLevels = 1: a depth attachment is written by the rasterizer, never
    // sampled with derivatives, so a chain would be meaningless. The depth
    // pyramid IS a mip chain built from this buffer, but it lives in a
    // separate image — see depth_pyramid.h for why it has to.
    //
    // SAMPLED_BIT is new, and it is the whole reason occlusion culling is
    // possible: without it, the compute shader that builds the pyramid cannot
    // read this image at all. Usage flags are a promise made at CREATION
    // time, and there is no way to add one later — which is why forgetting a
    // usage flag in Vulkan shows up as a validation error at descriptor-write
    // time, a long way from the line that caused it.
    createImage(ctx, sc.extent.width, sc.extent.height,
        1,
        depthFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT,
        sc.depthImage, sc.depthAllocation);

    // DEPTH aspect, not COLOR — this is what makes it a depth view.
    sc.depthImageView = createImageView(ctx, sc.depthImage, depthFormat,
        VK_IMAGE_ASPECT_DEPTH_BIT, 1);

    // The render pass transitions UNDEFINED -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    // for us, so no manual barrier is needed here.
    std::cout << "Depth buffer: " << formatName(depthFormat) << " "
        << sc.extent.width << "x" << sc.extent.height << "\n";
}

static void createRenderFinishedSemaphores(const VulkanContext& ctx, Swapchain& sc) {
    sc.renderFinishedSemaphores.resize(sc.images.size());

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    for (size_t i = 0; i < sc.renderFinishedSemaphores.size(); i++) {
        VK_CHECK(vkCreateSemaphore(ctx.device, &semaphoreInfo, nullptr,
            &sc.renderFinishedSemaphores[i]));
    }
}

void createSwapchain(const VulkanContext& ctx, Swapchain& sc) {
    SwapChainSupportDetails support = querySwapChainSupport(ctx.physicalDevice, ctx.surface);

    VkSurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(support.formats);
    VkPresentModeKHR   presentMode = chooseSwapPresentMode(support.presentModes);
    VkExtent2D         extent = chooseSwapExtent(ctx.window, support.capabilities);

    // One more than the minimum, so we're not waiting on the driver.
    uint32_t imageCount = support.capabilities.minImageCount + 1;

    // maxImageCount == 0 means "no limit" — don't clamp against it.
    if (support.capabilities.maxImageCount > 0 &&
        imageCount > support.capabilities.maxImageCount) {
        imageCount = support.capabilities.maxImageCount;
    }

    VkSwapchainCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    createInfo.surface = ctx.surface;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = surfaceFormat.format;
    createInfo.imageColorSpace = surfaceFormat.colorSpace;
    createInfo.imageExtent = extent;
    createInfo.imageArrayLayers = 1;   // >1 only for stereoscopic 3D
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

    uint32_t families[] = {
        ctx.queueIndices.graphicsFamily.value(),
        ctx.queueIndices.presentFamily.value()
    };

    if (ctx.queueIndices.graphicsFamily != ctx.queueIndices.presentFamily) {
        // Shared between two families — simpler, slightly slower.
        createInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        createInfo.queueFamilyIndexCount = 2;
        createInfo.pQueueFamilyIndices = families;
    }
    else {
        // Single owner — best performance.
        createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        createInfo.queueFamilyIndexCount = 0;
        createInfo.pQueueFamilyIndices = nullptr;
    }

    createInfo.preTransform = support.capabilities.currentTransform;
    createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    createInfo.presentMode = presentMode;
    createInfo.clipped = VK_TRUE;

    // Passing the retiring swapchain here would let the driver build the new
    // one before tearing down the old, avoiding the vkDeviceWaitIdle stall in
    // recreateSwapchain. Worth doing once resizing is proven to work.
    createInfo.oldSwapchain = VK_NULL_HANDLE;

    VK_CHECK(vkCreateSwapchainKHR(ctx.device, &createInfo, nullptr, &sc.handle));

    // The driver may give more images than requested — always query back.
    uint32_t actualCount = 0;
    vkGetSwapchainImagesKHR(ctx.device, sc.handle, &actualCount, nullptr);
    sc.images.resize(actualCount);
    vkGetSwapchainImagesKHR(ctx.device, sc.handle, &actualCount, sc.images.data());

    sc.imageFormat = surfaceFormat.format;
    sc.extent = extent;

    std::cout << "\nSwapchain created.\n";
    std::cout << "  present mode: " << presentModeName(presentMode) << "\n";
    std::cout << "  extent: " << extent.width << " x " << extent.height << "\n";
    std::cout << "  images: " << actualCount << "\n";

    sc.imageViews.resize(sc.images.size());
    for (size_t i = 0; i < sc.images.size(); i++) {
        sc.imageViews[i] = createImageView(ctx, sc.images[i], sc.imageFormat,
            VK_IMAGE_ASPECT_COLOR_BIT, 1);
    }

    createDepthResources(ctx, sc);
    createRenderFinishedSemaphores(ctx, sc);
}

void createSwapchainFramebuffers(const VulkanContext& ctx, Swapchain& sc,
    VkRenderPass renderPass)
{
    sc.framebuffers.resize(sc.imageViews.size());

    for (size_t i = 0; i < sc.imageViews.size(); i++) {
        // Order must match the render pass attachment array.
        // One depth view shared by all framebuffers — only one frame writes
        // depth at a time, enforced by the subpass dependency.
        std::array<VkImageView, 2> attachments = {
            sc.imageViews[i],
            sc.depthImageView
        };

        VkFramebufferCreateInfo framebufferInfo{};
        framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        framebufferInfo.renderPass = renderPass;   // must be compatible
        framebufferInfo.attachmentCount = (uint32_t)attachments.size();
        framebufferInfo.pAttachments = attachments.data();
        framebufferInfo.width = sc.extent.width;
        framebufferInfo.height = sc.extent.height;
        framebufferInfo.layers = 1;

        VK_CHECK(vkCreateFramebuffer(ctx.device, &framebufferInfo, nullptr,
            &sc.framebuffers[i]));
    }

    std::cout << "Framebuffers created: " << sc.framebuffers.size() << "\n";
}

// ---------------------------------------------------------------
// Teardown and recreation
// ---------------------------------------------------------------

void destroySwapchain(const VulkanContext& ctx, Swapchain& sc) {
    for (auto fb : sc.framebuffers) {
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
    }

    // Depth must match the swapchain extent, so it lives and dies with it.
    if (sc.depthImageView) vkDestroyImageView(ctx.device, sc.depthImageView, nullptr);
    if (sc.depthImage)     vmaDestroyImage(ctx.allocator, sc.depthImage, sc.depthAllocation);

    for (auto view : sc.imageViews) {
        vkDestroyImageView(ctx.device, view, nullptr);
    }

    // The new swapchain may hand back a different number of images, so the
    // old semaphore array is the wrong length.
    for (auto sem : sc.renderFinishedSemaphores) {
        vkDestroySemaphore(ctx.device, sem, nullptr);
    }

    // Swapchain images themselves are owned by the swapchain — not destroyed.
    if (sc.handle) vkDestroySwapchainKHR(ctx.device, sc.handle, nullptr);

    sc = {};
}

void recreateSwapchain(const VulkanContext& ctx, Swapchain& sc, VkRenderPass renderPass) {
    // A minimized window has a 0x0 framebuffer, and a swapchain cannot be
    // created with a zero extent. Park here until it comes back.
    // glfwWaitEvents blocks instead of spinning — glfwPollEvents here would
    // burn a core.
    int width = 0, height = 0;
    glfwGetFramebufferSize(ctx.window, &width, &height);
    while (width == 0 || height == 0) {
        glfwGetFramebufferSize(ctx.window, &width, &height);
        glfwWaitEvents();
    }

    // Blunt but correct: nothing below may be destroyed while the GPU could
    // still be reading it. See the oldSwapchain note in createSwapchain for
    // the refined version.
    vkDeviceWaitIdle(ctx.device);

    destroySwapchain(ctx, sc);

    createSwapchain(ctx, sc);
    createSwapchainFramebuffers(ctx, sc, renderPass);
}
