#pragma once

// ---------------------------------------------------------------
// vk_resources.h
//
// Stateless helpers that create and destroy GPU memory objects. Every
// function takes the context rather than owning one, so nothing here has a
// lifetime of its own — the caller decides what lives where.
//
// All allocation goes through VMA. findMemoryType is gone: choosing a memory
// type from the heap list was the most error-prone code in the project, and
// it's exactly what VMA exists to do.
// ---------------------------------------------------------------

#include "vk_context.h"

// How the CPU intends to touch a buffer. VMA works out the actual heap.
enum class MemoryUsage {
    GpuOnly,     // device-local, unreachable from the CPU. Geometry, SSBOs.
    CpuToGpu,    // host-visible, write-only, persistently mapped. Uniforms.
    GpuToCpu     // host-visible, readable. Readback of GPU-written counters.
};

// VkBuffer + its allocation, always created and destroyed together.
// `mapped` is non-null for host-visible allocations — VMA maps them once at
// creation and hands back the pointer, so there is no vkMapMemory call.
struct Buffer {
    VkBuffer      buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    void*         mapped = nullptr;
    VkDeviceSize  size = 0;
};

struct Texture {
    VkImage       image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView   view = VK_NULL_HANDLE;
    VkSampler     sampler = VK_NULL_HANDLE;
    uint32_t      mipLevels = 1;
};

// ---- format queries ----

VkFormat findSupportedFormat(const VulkanContext& ctx,
    const std::vector<VkFormat>& candidates,
    VkImageTiling tiling,
    VkFormatFeatureFlags features);

VkFormat    findDepthFormat(const VulkanContext& ctx);
const char* formatName(VkFormat f);

// ---- buffers ----

void createBuffer(const VulkanContext& ctx,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    MemoryUsage memUsage,
    Buffer& out);

void copyBuffer(const VulkanContext& ctx, VkBuffer src, VkBuffer dst, VkDeviceSize size);

// Staging upload for anything the GPU reads but the CPU writes once.
void createDeviceLocalBuffer(const VulkanContext& ctx,
    const void* srcData,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    Buffer& out);

void destroyBuffer(const VulkanContext& ctx, Buffer& buf);

// ---- images ----

void createImage(const VulkanContext& ctx,
    uint32_t width, uint32_t height,
    uint32_t mipLevels,
    VkFormat format,
    VkImageTiling tiling,
    VkImageUsageFlags usage,
    VkImage& image,
    VmaAllocation& allocation);

VkImageView createImageView(const VulkanContext& ctx,
    VkImage image,
    VkFormat format,
    VkImageAspectFlags aspectFlags,
    uint32_t mipLevels);

void transitionImageLayout(const VulkanContext& ctx,
    VkImage image,
    VkFormat format,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    uint32_t mipLevels);

void copyBufferToImage(const VulkanContext& ctx,
    VkBuffer buffer, VkImage image,
    uint32_t width, uint32_t height);

void generateMipmaps(const VulkanContext& ctx,
    VkImage image, VkFormat imageFormat,
    int32_t texWidth, int32_t texHeight, uint32_t mipLevels);

// ---- textures ----

void createTexture(const VulkanContext& ctx, const std::string& path, Texture& out);
void destroyTexture(const VulkanContext& ctx, Texture& tex);
