#include "vk_resources.h"

// Header-only. Exactly one translation unit must define the implementation
// macro before including it; everywhere else you'd include it plain.
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <cmath>        // std::floor, std::log2 for the mip count
#include <iostream>

// ---------------------------------------------------------------
// Format queries
// ---------------------------------------------------------------

VkFormat findSupportedFormat(const VulkanContext& ctx,
    const std::vector<VkFormat>& candidates,
    VkImageTiling tiling,
    VkFormatFeatureFlags features)
{
    for (VkFormat format : candidates) {
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(ctx.physicalDevice, format, &props);

        VkFormatFeatureFlags available =
            (tiling == VK_IMAGE_TILING_LINEAR) ? props.linearTilingFeatures
            : props.optimalTilingFeatures;

        if ((available & features) == features) return format;
    }

    throw std::runtime_error("no supported format among candidates");
}

VkFormat findDepthFormat(const VulkanContext& ctx) {
    // Most precise first. D32_SFLOAT is also what reversed-Z needs later.
    return findSupportedFormat(ctx,
        { VK_FORMAT_D32_SFLOAT,
          VK_FORMAT_D32_SFLOAT_S8_UINT,
          VK_FORMAT_D24_UNORM_S8_UINT },
        VK_IMAGE_TILING_OPTIMAL,
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT);
}

const char* formatName(VkFormat f) {
    switch (f) {
    case VK_FORMAT_D32_SFLOAT:         return "D32_SFLOAT";
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return "D32_SFLOAT_S8_UINT";
    case VK_FORMAT_D24_UNORM_S8_UINT:  return "D24_UNORM_S8_UINT";
    default:                           return "other";
    }
}

// ---------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------

void createBuffer(const VulkanContext& ctx,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    MemoryUsage memUsage,
    Buffer& out)
{
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;   // one queue family

    // VMA_MEMORY_USAGE_AUTO is the modern API: instead of naming a heap, you
    // describe the ACCESS PATTERN and VMA picks. On a discrete GPU CpuToGpu
    // lands in host-visible system memory; on integrated it may land in
    // shared memory that is also device-local. One code path, both cases.
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;

    if (memUsage == MemoryUsage::CpuToGpu) {
        // SEQUENTIAL_WRITE promises write-only, front-to-back access. That
        // permits write-combined memory, which is fast to write and
        // catastrophically slow to read — so never read back from these.
        allocInfo.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT;
    }

    VmaAllocationInfo allocationInfo{};
    VK_CHECK(vmaCreateBuffer(ctx.allocator, &bufferInfo, &allocInfo,
        &out.buffer, &out.allocation, &allocationInfo));

    // MAPPED_BIT means VMA mapped it once at creation and will keep it mapped
    // for the allocation's lifetime. No vkMapMemory, no vkUnmapMemory, and no
    // risk of mapping the same VkDeviceMemory block twice — which is illegal
    // and which sub-allocation would otherwise make easy to do by accident.
    out.mapped = allocationInfo.pMappedData;
    out.size = size;
}

void copyBuffer(const VulkanContext& ctx, VkBuffer src, VkBuffer dst, VkDeviceSize size) {
    VkCommandBuffer cmd = beginSingleTimeCommands(ctx);

    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = 0;
    copyRegion.size = size;
    vkCmdCopyBuffer(cmd, src, dst, 1, &copyRegion);

    endSingleTimeCommands(ctx, cmd);
}

void createDeviceLocalBuffer(const VulkanContext& ctx,
    const void* srcData,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    Buffer& out)
{
    // 1. Staging buffer: CPU-writable, slow for the GPU.
    Buffer staging;
    createBuffer(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        MemoryUsage::CpuToGpu, staging);

    // 2. Copy the data in. Already mapped — no map/unmap dance.
    memcpy(staging.mapped, srcData, (size_t)size);

    // 3. Real buffer: VRAM, fast for the GPU, unreachable from the CPU.
    createBuffer(ctx, size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage,
        MemoryUsage::GpuOnly, out);

    // 4. GPU-side transfer, then drop the staging buffer.
    copyBuffer(ctx, staging.buffer, out.buffer, size);

    destroyBuffer(ctx, staging);
}

void destroyBuffer(const VulkanContext& ctx, Buffer& buf) {
    // One call for what used to be two. VMA returns the sub-allocation to its
    // block; the underlying VkDeviceMemory usually stays alive for reuse.
    if (buf.buffer) vmaDestroyBuffer(ctx.allocator, buf.buffer, buf.allocation);
    buf = {};
}

// ---------------------------------------------------------------
// Images
// ---------------------------------------------------------------

void createImage(const VulkanContext& ctx,
    uint32_t width, uint32_t height,
    uint32_t mipLevels,
    VkFormat format,
    VkImageTiling tiling,
    VkImageUsageFlags usage,
    VkImage& image,
    VmaAllocation& allocation)
{
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent.width = width;
    imageInfo.extent.height = height;
    imageInfo.extent.depth = 1;     // 1 for a 2D image, not 0

    // The image owns mipLevels subresources per array layer, and each one
    // has its OWN layout, tracked independently by the driver.
    imageInfo.mipLevels = mipLevels;

    imageInfo.arrayLayers = 1;
    imageInfo.format = format;

    // OPTIMAL = driver-defined swizzled layout. Faster, CPU-opaque.
    imageInfo.tiling = tiling;

    // Nothing to preserve — depth is cleared every frame, and the texture
    // gets its contents from a copy, not from whatever was here before.
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    imageInfo.usage = usage;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    // Images are always device-local here — nothing in this renderer reads
    // image memory from the CPU.
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;

    // A render target is worth keeping in the fastest heap even under memory
    // pressure. This is a hint, not a guarantee.
    if (usage & (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
        allocInfo.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        allocInfo.priority = 1.0f;
    }

    VK_CHECK(vmaCreateImage(ctx.allocator, &imageInfo, &allocInfo,
        &image, &allocation, nullptr));
}

VkImageView createImageView(const VulkanContext& ctx,
    VkImage image,
    VkFormat format,
    VkImageAspectFlags aspectFlags,
    uint32_t mipLevels)
{
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;

    viewInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    viewInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    viewInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    viewInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;

    // aspectMask is what makes a view a COLOR view or a DEPTH view.
    viewInfo.subresourceRange.aspectMask = aspectFlags;
    viewInfo.subresourceRange.baseMipLevel = 0;

    // The VIEW decides which levels the shader can reach. Pass 1 here for a
    // mipped image and the sampler only ever sees level 0 — no error, no
    // warning, just no mipmapping.
    viewInfo.subresourceRange.levelCount = mipLevels;

    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    VkImageView view;
    VK_CHECK(vkCreateImageView(ctx.device, &viewInfo, nullptr, &view));
    return view;
}

// A VkImage is not one thing with one layout. It's a grid of SUBRESOURCES,
// one per (mip level x array layer), and each has its own layout.
//
// vkCmdPipelineBarrier does three things at once:
//   1. execution dependency — srcStage finishes before dstStage begins
//   2. memory dependency    — srcAccessMask writes become VISIBLE to
//                             dstAccessMask reads (cache flush / invalidate)
//   3. layout transition    — oldLayout -> newLayout, on the selected
//                             subresources only
//
// src* describes the PAST (what already happened, that we wait on).
// dst* describes the FUTURE (what's coming, that must see it).
void transitionImageLayout(const VulkanContext& ctx,
    VkImage image,
    VkFormat format,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    uint32_t mipLevels)
{
    VkCommandBuffer cmd = beginSingleTimeCommands(ctx);

    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;

    // Not transferring ownership between queue families. IGNORED, not 0 —
    // 0 is a real family index and would mean an actual ownership transfer.
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;

    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = mipLevels;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;

    VkPipelineStageFlags srcStage;
    VkPipelineStageFlags dstStage;

    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
        newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
    {
        // Nothing has ever touched this image, so there is nothing to wait
        // on and nothing to make visible. srcAccessMask = 0 is correct here,
        // not lazy.
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;   // earliest possible point
        dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
    else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
        newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
    {
        // The copy wrote through the transfer stage; the fragment shader is
        // about to read it. Finishing the write is not enough — it may sit in
        // a cache the sampler doesn't read from, hence the memory dependency.
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dstStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    }
    else {
        throw std::invalid_argument("unsupported layout transition");
    }

    vkCmdPipelineBarrier(cmd,
        srcStage, dstStage,
        0,             // dependency flags (BY_REGION becomes useful later)
        0, nullptr,    // global memory barriers
        0, nullptr,    // buffer memory barriers
        1, &barrier);  // image memory barriers

    endSingleTimeCommands(ctx, cmd);
}

// You cannot memcpy into a VkImage. OPTIMAL tiling means the driver stores
// texels in a vendor-specific swizzled order so that a 2D neighbourhood sits
// close together in memory — which is what makes sampling fast. Only the GPU
// knows that order, so the CPU writes a flat buffer and the GPU does the
// swizzling as part of this copy.
//
// This writes mip level 0 only. Levels 1+ come from generateMipmaps.
void copyBufferToImage(const VulkanContext& ctx,
    VkBuffer buffer, VkImage image,
    uint32_t width, uint32_t height)
{
    VkCommandBuffer cmd = beginSingleTimeCommands(ctx);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;

    // 0 means "tightly packed": rows are exactly `width` texels with no
    // padding. Non-zero would describe a source that has row padding.
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;

    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;

    region.imageOffset = { 0, 0, 0 };
    region.imageExtent = { width, height, 1 };

    // The layout argument is a promise about the image's CURRENT layout.
    // Lie here and validation catches it immediately.
    vkCmdCopyBufferToImage(cmd, buffer, image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1, &region);

    endSingleTimeCommands(ctx, cmd);
}

// Build the mip chain on the GPU by repeatedly half-scaling with a blit.
// Level 0 already holds the uploaded pixels; every other level is produced
// from the one above it.
//
// The state machine per level:
//     TRANSFER_DST (written)  ->  TRANSFER_SRC (read to make the next)
//                             ->  SHADER_READ_ONLY (retired)
// except the last level, which is never a source, so it goes straight from
// TRANSFER_DST to SHADER_READ_ONLY after the loop.
void generateMipmaps(const VulkanContext& ctx,
    VkImage image, VkFormat imageFormat,
    int32_t texWidth, int32_t texHeight, uint32_t mipLevels)
{
    // vkCmdBlitImage needs the format to support linear filtering, and this
    // is a DEVICE CAPABILITY, not a usage error — validation will not catch
    // it for you.
    VkFormatProperties formatProperties;
    vkGetPhysicalDeviceFormatProperties(ctx.physicalDevice, imageFormat, &formatProperties);

    if (!(formatProperties.optimalTilingFeatures &
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
        throw std::runtime_error("texture format does not support linear blitting");
    }

    VkCommandBuffer cmd = beginSingleTimeCommands(ctx);

    // One barrier struct, reused. Only the fields that change get rewritten
    // each iteration — everything set here stays fixed.
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.image = image;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    barrier.subresourceRange.levelCount = 1;   // ONE level at a time

    int32_t mipWidth = texWidth;
    int32_t mipHeight = texHeight;

    for (uint32_t i = 1; i < mipLevels; i++) {
        // ---- level i-1: TRANSFER_DST -> TRANSFER_SRC ----
        barrier.subresourceRange.baseMipLevel = i - 1;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &barrier);

        // ---- blit level i-1 down into level i ----
        VkImageBlit blit{};

        blit.srcOffsets[0] = { 0, 0, 0 };
        blit.srcOffsets[1] = { mipWidth, mipHeight, 1 };
        blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        blit.srcSubresource.mipLevel = i - 1;
        blit.srcSubresource.baseArrayLayer = 0;
        blit.srcSubresource.layerCount = 1;

        // Half size, but clamped at 1 — a 256x64 texture must not produce a
        // zero-height mip.
        blit.dstOffsets[0] = { 0, 0, 0 };
        blit.dstOffsets[1] = { mipWidth  > 1 ? mipWidth / 2 : 1,
                               mipHeight > 1 ? mipHeight / 2 : 1,
                               1 };
        blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        blit.dstSubresource.mipLevel = i;
        blit.dstSubresource.baseArrayLayer = 0;
        blit.dstSubresource.layerCount = 1;

        // Same image as both source and destination. Legal because the two
        // subresources don't overlap, and the barrier above ordered the
        // write to i-1 before this read of it.
        vkCmdBlitImage(cmd,
            image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1, &blit,
            VK_FILTER_LINEAR);

        // ---- level i-1: TRANSFER_SRC -> SHADER_READ_ONLY ----
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &barrier);

        if (mipWidth  > 1) mipWidth /= 2;
        if (mipHeight > 1) mipHeight /= 2;
    }

    // ---- last level: TRANSFER_DST -> SHADER_READ_ONLY ----
    // The loop retires level i-1 on each pass, so the final level was never
    // touched by it — it's still sitting in TRANSFER_DST from its blit.
    barrier.subresourceRange.baseMipLevel = mipLevels - 1;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &barrier);

    endSingleTimeCommands(ctx, cmd);
}

// ---------------------------------------------------------------
// Textures
// ---------------------------------------------------------------

// Fallback so a missing PNG doesn't block the build.
static std::vector<uint8_t> generateCheckerboard(int size, int cell) {
    std::vector<uint8_t> pixels((size_t)size * size * 4);

    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            bool light = ((x / cell) + (y / cell)) % 2 == 0;
            size_t i = ((size_t)y * size + x) * 4;

            uint8_t v = light ? 220 : 60;

            pixels[i + 0] = v;
            pixels[i + 1] = v;
            pixels[i + 2] = (uint8_t)(v * 0.9f);
            pixels[i + 3] = 255;
        }
    }
    return pixels;
}

static void createTextureSampler(const VulkanContext& ctx, Texture& tex) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physicalDevice, &props);

    // Note what is NOT in here: any reference to an image. A sampler is pure
    // filtering rules, and one sampler can serve thousands of textures. That
    // separation is what makes bindless rendering possible later.
    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;

    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;

    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;

    // Only does anything because a mip chain exists — anisotropic filtering
    // works by sampling at a finer level along the compressed axis.
    samplerInfo.anisotropyEnable = VK_TRUE;
    samplerInfo.maxAnisotropy = props.limits.maxSamplerAnisotropy;

    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;
    samplerInfo.compareEnable = VK_FALSE;
    samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;

    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;   // trilinear
    samplerInfo.mipLodBias = 0.0f;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = VK_LOD_CLAMP_NONE;   // no upper limit

    VK_CHECK(vkCreateSampler(ctx.device, &samplerInfo, nullptr, &tex.sampler));
}

void createTexture(const VulkanContext& ctx, const std::string& path, Texture& out) {
    int texWidth = 0, texHeight = 0, texChannels = 0;

    // STBI_rgb_alpha forces 4 channels out regardless of what's in the file,
    // so the Vulkan format stays fixed at R8G8B8A8.
    stbi_uc* pixels = stbi_load(path.c_str(), &texWidth, &texHeight,
        &texChannels, STBI_rgb_alpha);

    std::vector<uint8_t> fallback;
    const uint8_t* srcPixels = nullptr;

    if (pixels) {
        std::cout << "\nTexture: " << path << " ("
            << texWidth << "x" << texHeight << ")\n";
        srcPixels = pixels;
    }
    else {
        std::cout << "\nTexture: no file at " << path
            << " - using generated checkerboard\n";
        texWidth = 256;
        texHeight = 256;
        fallback = generateCheckerboard(256, 32);
        srcPixels = fallback.data();
    }

    // How many times can the LARGER dimension be halved before hitting 1?
    out.mipLevels = (uint32_t)std::floor(
        std::log2(std::max(texWidth, texHeight))) + 1;

    VkDeviceSize imageSize = (VkDeviceSize)texWidth * texHeight * 4;

    Buffer staging;
    createBuffer(ctx, imageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        MemoryUsage::CpuToGpu, staging);
    memcpy(staging.mapped, srcPixels, (size_t)imageSize);

    if (pixels) stbi_image_free(pixels);

    // R8G8B8A8_SRGB rather than _UNORM: the sampler hardware converts
    // sRGB -> linear on every read, for free, and the sRGB swapchain converts
    // back on write. TRANSFER_SRC is required because generateMipmaps reads
    // each level to produce the next.
    createImage(ctx, (uint32_t)texWidth, (uint32_t)texHeight,
        out.mipLevels,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT,
        out.image, out.allocation);

    // Move ALL levels to TRANSFER_DST. Level 0 receives the buffer copy;
    // levels 1+ receive blits.
    transitionImageLayout(ctx, out.image, VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        out.mipLevels);

    copyBufferToImage(ctx, staging.buffer, out.image,
        (uint32_t)texWidth, (uint32_t)texHeight);

    // generateMipmaps ends with every level in SHADER_READ_ONLY_OPTIMAL.
    generateMipmaps(ctx, out.image, VK_FORMAT_R8G8B8A8_SRGB,
        texWidth, texHeight, out.mipLevels);

    destroyBuffer(ctx, staging);

    out.view = createImageView(ctx, out.image, VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_ASPECT_COLOR_BIT, out.mipLevels);

    createTextureSampler(ctx, out);

    std::cout << "  " << out.mipLevels << " mip levels, "
        << imageSize << " bytes uploaded\n";
}

void destroyTexture(const VulkanContext& ctx, Texture& tex) {
    // Sampler and view are plain Vulkan objects; the image and its memory go
    // together through VMA.
    if (tex.sampler) vkDestroySampler(ctx.device, tex.sampler, nullptr);
    if (tex.view)    vkDestroyImageView(ctx.device, tex.view, nullptr);
    if (tex.image)   vmaDestroyImage(ctx.allocator, tex.image, tex.allocation);
    tex = {};
}
