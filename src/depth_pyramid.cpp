#include "depth_pyramid.h"
#include "vk_resources.h"

#include <algorithm>
#include <fstream>
#include <iostream>

#ifndef SHADER_DIR
#define SHADER_DIR "shaders"
#endif

// The pyramid is written as a storage image and read as a sampled image, and
// it never changes layout after creation. GENERAL is the only layout that
// permits both, and the alternative — flipping every level between
// SHADER_READ_ONLY_OPTIMAL and GENERAL twice per frame — buys nothing on
// desktop hardware and costs a pile of barriers.
static constexpr VkImageLayout HZB_LAYOUT = VK_IMAGE_LAYOUT_GENERAL;

static constexpr VkFormat HZB_FORMAT = VK_FORMAT_R32_SFLOAT;

// ---------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------

static std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("failed to open file: " + filename);
    }

    size_t fileSize = (size_t)file.tellg();
    std::vector<char> buffer(fileSize);

    file.seekg(0);
    file.read(buffer.data(), fileSize);
    file.close();

    return buffer;
}

static VkShaderModule loadShaderModule(const VulkanContext& ctx, const std::string& name) {
    auto code = readFile(std::string(SHADER_DIR) + "/" + name);

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule module;
    VK_CHECK(vkCreateShaderModule(ctx.device, &info, nullptr, &module));
    return module;
}

// 1280 -> 1024, 720 -> 512. See the header for why this matters.
static uint32_t previousPowerOfTwo(uint32_t v) {
    uint32_t r = 1;
    while (r * 2 <= v) r *= 2;
    return r;
}

static uint32_t mipLevelCount(uint32_t width, uint32_t height) {
    uint32_t levels = 1;
    uint32_t size = std::max(width, height);
    while (size > 1) {
        size /= 2;
        levels++;
    }
    return levels;
}

static uint32_t levelSize(uint32_t base, uint32_t level) {
    uint32_t s = base >> level;
    return s > 0 ? s : 1;
}

// ---------------------------------------------------------------
// Pipelines (survive a resize)
// ---------------------------------------------------------------

static void createBuildPipeline(const VulkanContext& ctx, DepthPyramidPipelines& pipes) {
    // Binding 0: SAMPLED_IMAGE, not COMBINED_IMAGE_SAMPLER.
    //
    // The shader uses Load() with integer coordinates, which is a raw texel
    // fetch — no filtering, no LOD selection, therefore no sampler. Declaring
    // a sampler we never use would just be a lie in the descriptor set, and
    // a sampler is exactly the thing that would silently average when we need
    // a maximum.
    VkDescriptorSetLayoutBinding srcBinding{};
    srcBinding.binding = 0;
    srcBinding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    srcBinding.descriptorCount = 1;
    srcBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutBinding dstBinding{};
    dstBinding.binding = 1;
    dstBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    dstBinding.descriptorCount = 1;
    dstBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    std::array<VkDescriptorSetLayoutBinding, 2> bindings = { srcBinding, dstBinding };

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = (uint32_t)bindings.size();
    layoutInfo.pBindings = bindings.data();

    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr,
        &pipes.buildSetLayout));

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(HzbPushConstants);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &pipes.buildSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;

    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pipelineLayoutInfo, nullptr,
        &pipes.buildPipelineLayout));

    VkShaderModule module = loadShaderModule(ctx, "hzb.comp.spv");

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage = stage;
    pipelineInfo.layout = pipes.buildPipelineLayout;

    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
        &pipelineInfo, nullptr, &pipes.buildPipeline));

    vkDestroyShaderModule(ctx.device, module, nullptr);
}

static void createDebugPipeline(const VulkanContext& ctx, VkRenderPass renderPass,
    DepthPyramidPipelines& pipes)
{
    VkDescriptorSetLayoutBinding hzbBinding{};
    hzbBinding.binding = 0;
    hzbBinding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    hzbBinding.descriptorCount = 1;
    hzbBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &hzbBinding;

    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr,
        &pipes.debugSetLayout));

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(HzbDebugPushConstants);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &pipes.debugSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;

    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pipelineLayoutInfo, nullptr,
        &pipes.debugPipelineLayout));

    VkShaderModule vertModule = loadShaderModule(ctx, "hzb_debug.vert.spv");
    VkShaderModule fragModule = loadShaderModule(ctx, "hzb_debug.frag.spv");

    VkPipelineShaderStageCreateInfo vertStage{};
    vertStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vertStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vertStage.module = vertModule;
    vertStage.pName = "main";

    VkPipelineShaderStageCreateInfo fragStage{};
    fragStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fragStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    fragStage.module = fragModule;
    fragStage.pName = "main";

    VkPipelineShaderStageCreateInfo stages[] = { vertStage, fragStage };

    // NO VERTEX INPUT AT ALL. The vertex shader builds its own positions from
    // SV_VertexID, so there is nothing to bind and nothing to describe.
    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 0;
    vertexInput.vertexAttributeDescriptionCount = 0;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    inputAssembly.primitiveRestartEnable = VK_FALSE;

    std::vector<VkDynamicState> dynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = (uint32_t)dynamicStates.size();
    dynamicState.pDynamicStates = dynamicStates.data();

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;

    // NONE, not BACK. The fullscreen triangle's winding is whatever the bit
    // tricks produced; culling it would be an invisible way to draw nothing.
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // The overlay sits on top of everything. Testing it against the scene's
    // depth would let the scene punch holes in the debug view — and writing
    // depth would corrupt the very buffer we are about to build the pyramid
    // from, which would be a genuinely confusing bug.
    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_FALSE;
    depthStencil.depthWriteEnable = VK_FALSE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = stages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipes.debugPipelineLayout;

    // Same render pass as the scene. Two pipelines sharing one render pass is
    // ordinary — the render pass describes ATTACHMENTS, not what draws into
    // them.
    pipelineInfo.renderPass = renderPass;
    pipelineInfo.subpass = 0;

    VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
        &pipelineInfo, nullptr, &pipes.debugPipeline));

    vkDestroyShaderModule(ctx.device, fragModule, nullptr);
    vkDestroyShaderModule(ctx.device, vertModule, nullptr);
}

void createDepthPyramidPipelines(const VulkanContext& ctx, VkRenderPass renderPass,
    DepthPyramidPipelines& pipes)
{
    createBuildPipeline(ctx, pipes);
    createDebugPipeline(ctx, renderPass, pipes);

    std::cout << "Depth pyramid pipelines created (build compute + debug overlay).\n";
}

void destroyDepthPyramidPipelines(const VulkanContext& ctx, DepthPyramidPipelines& pipes) {
    if (pipes.debugPipeline)       vkDestroyPipeline(ctx.device, pipes.debugPipeline, nullptr);
    if (pipes.debugPipelineLayout) vkDestroyPipelineLayout(ctx.device, pipes.debugPipelineLayout, nullptr);
    if (pipes.debugSetLayout)      vkDestroyDescriptorSetLayout(ctx.device, pipes.debugSetLayout, nullptr);

    if (pipes.buildPipeline)       vkDestroyPipeline(ctx.device, pipes.buildPipeline, nullptr);
    if (pipes.buildPipelineLayout) vkDestroyPipelineLayout(ctx.device, pipes.buildPipelineLayout, nullptr);
    if (pipes.buildSetLayout)      vkDestroyDescriptorSetLayout(ctx.device, pipes.buildSetLayout, nullptr);

    pipes = {};
}

// ---------------------------------------------------------------
// The pyramid itself (dies with the swapchain)
// ---------------------------------------------------------------

// One-shot: UNDEFINED -> GENERAL, plus a clear so the first frame's overlay
// reads defined values instead of whatever was in that memory.
static void initialiseImage(const VulkanContext& ctx, DepthPyramid& pyramid) {
    VkCommandBuffer cmd = beginSingleTimeCommands(ctx);

    VkImageSubresourceRange allLevels{};
    allLevels.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    allLevels.baseMipLevel = 0;
    allLevels.levelCount = pyramid.mipCount;
    allLevels.baseArrayLayer = 0;
    allLevels.layerCount = 1;

    VkImageMemoryBarrier toGeneral{};
    toGeneral.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toGeneral.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toGeneral.newLayout = HZB_LAYOUT;
    toGeneral.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toGeneral.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toGeneral.image = pyramid.image;
    toGeneral.subresourceRange = allLevels;
    toGeneral.srcAccessMask = 0;
    toGeneral.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toGeneral);

    // 1.0 = the far plane, i.e. "nothing here occludes anything". The safe
    // value to start from: a pyramid full of far depths hides nothing.
    VkClearColorValue clearValue{};
    clearValue.float32[0] = 1.0f;

    vkCmdClearColorImage(cmd, pyramid.image, HZB_LAYOUT, &clearValue, 1, &allLevels);

    endSingleTimeCommands(ctx, cmd);
}

static void createDescriptorSets(const VulkanContext& ctx, const Swapchain& sc,
    const DepthPyramidPipelines& pipes, DepthPyramid& pyramid)
{
    std::array<VkDescriptorPoolSize, 2> poolSizes{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    poolSizes[0].descriptorCount = pyramid.mipCount + 1;   // build sources + debug
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    poolSizes[1].descriptorCount = pyramid.mipCount;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = (uint32_t)poolSizes.size();
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = pyramid.mipCount + 1;

    VK_CHECK(vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr, &pyramid.descriptorPool));

    // ---- one build set per level ----
    std::vector<VkDescriptorSetLayout> layouts(pyramid.mipCount, pipes.buildSetLayout);

    VkDescriptorSetAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc.descriptorPool = pyramid.descriptorPool;
    alloc.descriptorSetCount = pyramid.mipCount;
    alloc.pSetLayouts = layouts.data();

    pyramid.buildSets.resize(pyramid.mipCount);
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &alloc, pyramid.buildSets.data()));

    // ---- debug set ----
    VkDescriptorSetAllocateInfo debugAlloc{};
    debugAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    debugAlloc.descriptorPool = pyramid.descriptorPool;
    debugAlloc.descriptorSetCount = 1;
    debugAlloc.pSetLayouts = &pipes.debugSetLayout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &debugAlloc, &pyramid.debugSet));

    // The image infos must stay alive until vkUpdateDescriptorSets returns —
    // the writes hold POINTERS to them, not copies. Building the whole array
    // first and updating once is both faster and safer than updating in a
    // loop with a stack temporary.
    std::vector<VkDescriptorImageInfo> srcInfos(pyramid.mipCount);
    std::vector<VkDescriptorImageInfo> dstInfos(pyramid.mipCount);
    std::vector<VkWriteDescriptorSet>  writes;
    writes.reserve(pyramid.mipCount * 2 + 1);

    for (uint32_t i = 0; i < pyramid.mipCount; i++) {
        // Level 0 reads the scene depth buffer. Every other level reads the
        // level above it in the same image.
        srcInfos[i].imageView = (i == 0) ? sc.depthImageView : pyramid.mipViews[i - 1];
        srcInfos[i].imageLayout = (i == 0)
            ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            : HZB_LAYOUT;
        srcInfos[i].sampler = VK_NULL_HANDLE;

        dstInfos[i].imageView = pyramid.mipViews[i];
        dstInfos[i].imageLayout = HZB_LAYOUT;
        dstInfos[i].sampler = VK_NULL_HANDLE;

        VkWriteDescriptorSet srcWrite{};
        srcWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        srcWrite.dstSet = pyramid.buildSets[i];
        srcWrite.dstBinding = 0;
        srcWrite.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        srcWrite.descriptorCount = 1;
        srcWrite.pImageInfo = &srcInfos[i];
        writes.push_back(srcWrite);

        VkWriteDescriptorSet dstWrite{};
        dstWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        dstWrite.dstSet = pyramid.buildSets[i];
        dstWrite.dstBinding = 1;
        dstWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        dstWrite.descriptorCount = 1;
        dstWrite.pImageInfo = &dstInfos[i];
        writes.push_back(dstWrite);
    }

    VkDescriptorImageInfo debugInfo{};
    debugInfo.imageView = pyramid.fullView;
    debugInfo.imageLayout = HZB_LAYOUT;
    debugInfo.sampler = VK_NULL_HANDLE;

    VkWriteDescriptorSet debugWrite{};
    debugWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    debugWrite.dstSet = pyramid.debugSet;
    debugWrite.dstBinding = 0;
    debugWrite.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    debugWrite.descriptorCount = 1;
    debugWrite.pImageInfo = &debugInfo;
    writes.push_back(debugWrite);

    vkUpdateDescriptorSets(ctx.device, (uint32_t)writes.size(), writes.data(), 0, nullptr);
}

void createDepthPyramid(const VulkanContext& ctx, const Swapchain& sc,
    const DepthPyramidPipelines& pipes, DepthPyramid& pyramid)
{
    pyramid.width = previousPowerOfTwo(sc.extent.width);
    pyramid.height = previousPowerOfTwo(sc.extent.height);
    pyramid.mipCount = mipLevelCount(pyramid.width, pyramid.height);

    createImage(ctx,
        pyramid.width, pyramid.height,
        pyramid.mipCount,
        HZB_FORMAT,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_STORAGE_BIT |          // compute writes each level
        VK_IMAGE_USAGE_SAMPLED_BIT |          // compute + fragment read levels
        VK_IMAGE_USAGE_TRANSFER_DST_BIT,      // the one-time clear at creation
        pyramid.image, pyramid.allocation);

    pyramid.fullView = createImageView(ctx, pyramid.image, HZB_FORMAT,
        VK_IMAGE_ASPECT_COLOR_BIT, pyramid.mipCount);

    // One view per level. createImageView always starts at level 0, so these
    // are built by hand.
    pyramid.mipViews.resize(pyramid.mipCount);

    for (uint32_t i = 0; i < pyramid.mipCount; i++) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = pyramid.image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = HZB_FORMAT;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.baseMipLevel = i;
        viewInfo.subresourceRange.levelCount = 1;   // exactly one level
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount = 1;

        VK_CHECK(vkCreateImageView(ctx.device, &viewInfo, nullptr, &pyramid.mipViews[i]));
    }

    initialiseImage(ctx, pyramid);
    createDescriptorSets(ctx, sc, pipes, pyramid);

    std::cout << "Depth pyramid: " << pyramid.width << "x" << pyramid.height
        << ", " << pyramid.mipCount << " levels"
        << " (swapchain is " << sc.extent.width << "x" << sc.extent.height << ")\n";
}

void destroyDepthPyramid(const VulkanContext& ctx, DepthPyramid& pyramid) {
    // The pool owns its sets; freeing it frees them.
    if (pyramid.descriptorPool) {
        vkDestroyDescriptorPool(ctx.device, pyramid.descriptorPool, nullptr);
    }

    for (VkImageView view : pyramid.mipViews) {
        vkDestroyImageView(ctx.device, view, nullptr);
    }
    if (pyramid.fullView) vkDestroyImageView(ctx.device, pyramid.fullView, nullptr);
    if (pyramid.image)    vmaDestroyImage(ctx.allocator, pyramid.image, pyramid.allocation);

    pyramid = {};
}

// ---------------------------------------------------------------
// Per-frame recording
// ---------------------------------------------------------------

void recordDepthPyramidReadBarrier(const DepthPyramid& pyramid, VkCommandBuffer cmd) {
    // Called immediately after the build, before anything reads the pyramid:
    // the late culling dispatch (compute) and the debug overlay (fragment).
    //
    // Two consumers in two different stages, so both are named in the
    // destination scope. Naming only compute here would leave the overlay
    // free to read a half-written pyramid — which would look like the
    // overlay being buggy, rather than the barrier being wrong.
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = HZB_LAYOUT;
    barrier.newLayout = HZB_LAYOUT;   // no transition, purely a memory dependency
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = pyramid.image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = pyramid.mipCount;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void recordDepthPyramidBuild(const Swapchain& sc,
    const DepthPyramidPipelines& pipes,
    const DepthPyramid& pyramid,
    VkCommandBuffer cmd)
{
    // ---- 1. The depth buffer stops being an attachment and becomes a
    //         texture. ----
    //
    // This is the barrier that made storeOp = STORE necessary. With
    // DONT_CARE the contents are undefined the moment the render pass ends,
    // so there would be nothing here to transition.
    VkImageMemoryBarrier depthBarrier{};
    depthBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    depthBarrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depthBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    depthBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    depthBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    depthBarrier.image = sc.depthImage;

    // DEPTH only. If findDepthFormat ever falls back to a packed
    // depth-stencil format, this needs the stencil aspect too — and the
    // matching image view would need splitting, since a view cannot carry
    // both aspects and still be sampled.
    depthBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    depthBarrier.subresourceRange.baseMipLevel = 0;
    depthBarrier.subresourceRange.levelCount = 1;
    depthBarrier.subresourceRange.baseArrayLayer = 0;
    depthBarrier.subresourceRange.layerCount = 1;
    depthBarrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    depthBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &depthBarrier);

    // ---- 2. Wait for the PREVIOUS frame's readers to finish before
    //         overwriting the pyramid. ----
    //
    // A write-after-read hazard, easy to forget because nothing is written
    // twice. Last frame's late culling dispatch read it in compute, and last
    // frame's overlay read it in fragment; both must be done before this
    // frame's build starts replacing levels.
    VkImageMemoryBarrier hzbBarrier{};
    hzbBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    hzbBarrier.oldLayout = HZB_LAYOUT;
    hzbBarrier.newLayout = HZB_LAYOUT;
    hzbBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    hzbBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    hzbBarrier.image = pyramid.image;
    hzbBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    hzbBarrier.subresourceRange.baseMipLevel = 0;
    hzbBarrier.subresourceRange.levelCount = pyramid.mipCount;
    hzbBarrier.subresourceRange.baseArrayLayer = 0;
    hzbBarrier.subresourceRange.layerCount = 1;
    hzbBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    hzbBarrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;

    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &hzbBarrier);

    // ---- 3. One dispatch per level, bottom of the chain upward. ----
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.buildPipeline);

    for (uint32_t i = 0; i < pyramid.mipCount; i++) {
        uint32_t dstW = levelSize(pyramid.width, i);
        uint32_t dstH = levelSize(pyramid.height, i);

        uint32_t srcW = (i == 0) ? sc.extent.width  : levelSize(pyramid.width, i - 1);
        uint32_t srcH = (i == 0) ? sc.extent.height : levelSize(pyramid.height, i - 1);

        HzbPushConstants pc{};
        pc.dstWidth = dstW;
        pc.dstHeight = dstH;
        pc.srcWidth = srcW;
        pc.srcHeight = srcH;

        vkCmdPushConstants(cmd, pipes.buildPipelineLayout,
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            pipes.buildPipelineLayout, 0, 1, &pyramid.buildSets[i], 0, nullptr);

        // Round up, same rule as the cull dispatch. Rounding down here would
        // leave the right and bottom edges of each level unwritten — and
        // since every level feeds the next, the error compounds upward.
        uint32_t groupsX = (dstW + HZB_WORKGROUP_SIZE - 1) / HZB_WORKGROUP_SIZE;
        uint32_t groupsY = (dstH + HZB_WORKGROUP_SIZE - 1) / HZB_WORKGROUP_SIZE;

        vkCmdDispatch(cmd, groupsX, groupsY, 1);

        // ---- 4. Level i+1 reads what level i just wrote. ----
        //
        // Without this the levels are one big race. Nothing in Vulkan orders
        // two dispatches against each other automatically, even back to back
        // in the same command buffer with the same pipeline bound — they are
        // free to overlap, and on a GPU with spare occupancy they will.
        //
        // The visible symptom is a pyramid whose upper levels are built from
        // a half-written lower level, which looks like noise at the top of
        // the chain and works fine at the bottom.
        if (i + 1 < pyramid.mipCount) {
            VkImageMemoryBarrier levelBarrier = hzbBarrier;
            levelBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            levelBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            levelBarrier.subresourceRange.baseMipLevel = i;
            levelBarrier.subresourceRange.levelCount = 1;

            vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &levelBarrier);
        }
    }
}

void recordDepthPyramidOverlay(const Swapchain& sc,
    const DepthPyramidPipelines& pipes,
    const DepthPyramid& pyramid,
    uint32_t mipLevel,
    float nearPlane, float farPlane,
    VkCommandBuffer cmd)
{
    if (mipLevel >= pyramid.mipCount) mipLevel = pyramid.mipCount - 1;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes.debugPipeline);

    // A quarter-size panel in the top-left. Only possible without rebuilding
    // the pipeline because viewport and scissor are dynamic — the same
    // decision that already lets the pipeline survive a window resize now
    // pays for a second, unrelated feature.
    float panelW = sc.extent.width * 0.35f;
    float panelH = sc.extent.height * 0.35f;

    VkViewport viewport{ 8.0f, 8.0f, panelW, panelH, 0.0f, 1.0f };
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.offset = { 8, 8 };
    scissor.extent = { (uint32_t)panelW, (uint32_t)panelH };
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    HzbDebugPushConstants pc{};
    pc.mipLevel = mipLevel;
    pc.pad0 = 0;
    pc.mipWidth = levelSize(pyramid.width, mipLevel);
    pc.mipHeight = levelSize(pyramid.height, mipLevel);
    pc.nearPlane = nearPlane;
    pc.farPlane = farPlane;

    vkCmdPushConstants(cmd, pipes.debugPipelineLayout,
        VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
        pipes.debugPipelineLayout, 0, 1, &pyramid.debugSet, 0, nullptr);

    // Three vertices, no buffers bound. The vertex shader invents them.
    vkCmdDraw(cmd, 3, 1, 0, 0);

    // Put the viewport and scissor back. Dynamic state persists inside a
    // command buffer, so leaving them clipped would silently break whatever
    // is recorded next — today nothing, tomorrow the second pass of two-pass
    // occlusion culling.
    VkViewport full{ 0.0f, 0.0f,
        (float)sc.extent.width, (float)sc.extent.height, 0.0f, 1.0f };
    vkCmdSetViewport(cmd, 0, 1, &full);

    VkRect2D fullScissor{ {0, 0}, sc.extent };
    vkCmdSetScissor(cmd, 0, 1, &fullScissor);
}
