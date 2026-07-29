#pragma once

// ---------------------------------------------------------------
// vk_context.h
//
// The objects that live for the whole run: instance, debug messenger,
// surface, device, queues, command pool, and now the VMA allocator.
//
// The dividing line against vk_swapchain is LIFETIME, not category. Nothing
// in here depends on the window's size, so nothing in here is touched by a
// resize.
// ---------------------------------------------------------------

#include "vk_common.h"

struct VulkanContext {
    GLFWwindow* window = nullptr;                       // not owned

    VkInstance               instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
    VkSurfaceKHR             surface = VK_NULL_HANDLE;

    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;   // freed with the instance
    VkDevice         device = VK_NULL_HANDLE;

    VkQueue graphicsQueue = VK_NULL_HANDLE;             // owned by the device
    VkQueue presentQueue = VK_NULL_HANDLE;

    QueueFamilyIndices queueIndices;

    VkCommandPool commandPool = VK_NULL_HANDLE;

    // Every buffer and image allocation goes through this. It sub-allocates
    // from a small number of large VkDeviceMemory blocks, which is what keeps
    // you clear of the ~4096 allocation limit once objects are per-mesh
    // rather than per-scene.
    VmaAllocator allocator = VK_NULL_HANDLE;

    // GPU timestamp calibration, queried once from the device.
    //
    // timestampPeriod is NANOSECONDS PER TICK. A raw timestamp difference is
    // in device-specific ticks and means nothing on its own; multiplying by
    // this is what turns it into time. It differs between vendors and even
    // between GPUs from one vendor, which is why it cannot be a constant.
    float timestampPeriod = 0.0f;

    // How many bits of a timestamp are meaningful. The spec allows as few as
    // 36, and the unused high bits are UNDEFINED — not zero. Reading them as
    // part of the value gives garbage differences that look like enormous
    // random pass times.
    uint32_t timestampValidBits = 0;
};

void createContext(VulkanContext& ctx, GLFWwindow* window);
void destroyContext(VulkanContext& ctx);

// Swapchain support is queried both when picking a device and when building
// the swapchain, so the query lives here with the device code.
struct SwapChainSupportDetails {
    VkSurfaceCapabilitiesKHR        capabilities{};
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR>   presentModes;
};

SwapChainSupportDetails querySwapChainSupport(VkPhysicalDevice dev, VkSurfaceKHR surface);

// One-shot command buffers: allocate, record, submit, wait, free.
// Used by every transfer, layout transition, and mip blit.
VkCommandBuffer beginSingleTimeCommands(const VulkanContext& ctx);
void            endSingleTimeCommands(const VulkanContext& ctx, VkCommandBuffer cmd);
