#include "vk_pipeline.h"
#include "vk_resources.h"

#include <fstream>
#include <iostream>

#ifndef SHADER_DIR
#define SHADER_DIR "shaders"
#endif

// ---------------------------------------------------------------
// Shader modules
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

static VkShaderModule createShaderModule(const VulkanContext& ctx, const std::vector<char>& code) {
    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size();

    // SPIR-V is a stream of uint32_t. std::vector<char> gets max_align_t
    // alignment from the default allocator, so this cast is safe.
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule module;
    VK_CHECK(vkCreateShaderModule(ctx.device, &createInfo, nullptr, &module));
    return module;
}

// ---------------------------------------------------------------
// Render pass
// ---------------------------------------------------------------

void createRenderPass(const VulkanContext& ctx, const Swapchain& sc, RenderPipeline& rp) {
    VkAttachmentDescription colorAttachment{};
    colorAttachment.format = sc.imageFormat;
    colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    // NOT present-ready any more. The late pass draws into this image after
    // the pyramid is built, so the early pass hands it over as a colour
    // attachment and the LATE pass is the one that finishes it for present.
    colorAttachment.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkAttachmentDescription depthAttachment{};
    depthAttachment.format = findDepthFormat(ctx);
    depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;

    // CHANGED for occlusion culling. This used to be DONT_CARE, which let
    // the driver throw depth away the instant the render pass ended — free
    // on desktop, and on a tile-based GPU it means depth never reaches main
    // memory at all.
    //
    // The depth pyramid is built FROM this buffer after the pass ends, so it
    // now has to survive. This is a real cost, not a formality: it's a
    // full-resolution write to memory that previously never happened. It is
    // also the exact trade every engine makes to get occlusion culling.
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depthAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference colorAttachmentRef{};
    colorAttachmentRef.attachment = 0;
    colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkAttachmentReference depthAttachmentRef{};
    depthAttachmentRef.attachment = 1;
    depthAttachmentRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorAttachmentRef;
    subpass.pDepthStencilAttachment = &depthAttachmentRef;

    // One depth image is shared by every frame in flight, so this dependency
    // is what stops frame N+1 writing depth while frame N still needs it.
    //
    // COMPUTE_SHADER + SHADER_READ are new in the source scope. The depth
    // pyramid build reads this image from a compute shader AFTER the render
    // pass ends; without naming that stage here, the next frame's depth
    // writes are free to start while the previous frame's pyramid build is
    // still reading. A write-after-read hazard across two submissions —
    // invisible on an idle GPU, and the first thing to break under load.
    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    dependency.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_SHADER_READ_BIT;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    std::array<VkAttachmentDescription, 2> attachments = {
        colorAttachment, depthAttachment
    };

    VkRenderPassCreateInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    renderPassInfo.attachmentCount = (uint32_t)attachments.size();
    renderPassInfo.pAttachments = attachments.data();
    renderPassInfo.subpassCount = 1;
    renderPassInfo.pSubpasses = &subpass;
    renderPassInfo.dependencyCount = 1;
    renderPassInfo.pDependencies = &dependency;

    VK_CHECK(vkCreateRenderPass(ctx.device, &renderPassInfo, nullptr, &rp.renderPass));

    // ---------------------------------------------------------------
    // The LATE render pass
    //
    // Same attachments, same subpass, four differences — all of them in the
    // load/store ops and layouts, none of them affecting compatibility:
    //
    //   colour  LOAD instead of CLEAR (the early pass's pixels must survive)
    //           starts as COLOR_ATTACHMENT_OPTIMAL, ends PRESENT_SRC_KHR
    //   depth   LOAD instead of CLEAR (the early pass's depth is what makes
    //           the late draws sort correctly against it)
    //           starts as SHADER_READ_ONLY_OPTIMAL, because the pyramid
    //           build left it there
    //
    // That last one is worth pausing on: the render pass performs the
    // layout transition back to a depth attachment for us, as part of
    // beginning the pass. Declaring initialLayout wrong here is a
    // particularly annoying bug, because UNDEFINED would be *accepted* and
    // would silently discard the depth we spent the early pass producing.
    // ---------------------------------------------------------------
    VkAttachmentDescription lateColor = colorAttachment;
    lateColor.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    lateColor.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    lateColor.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentDescription lateDepth = depthAttachment;
    lateDepth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    lateDepth.initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    lateDepth.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    // The work this pass has to wait for is more varied than the early
    // pass's: the early draw's colour and depth writes, AND the pyramid
    // build's compute reads of depth. All three named here, or the layout
    // transition above can begin while compute is still reading.
    VkSubpassDependency lateDependency{};
    lateDependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    lateDependency.dstSubpass = 0;
    lateDependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    lateDependency.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_SHADER_READ_BIT;
    lateDependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    lateDependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;

    std::array<VkAttachmentDescription, 2> lateAttachments = { lateColor, lateDepth };

    VkRenderPassCreateInfo lateInfo = renderPassInfo;
    lateInfo.pAttachments = lateAttachments.data();
    lateInfo.pDependencies = &lateDependency;

    VK_CHECK(vkCreateRenderPass(ctx.device, &lateInfo, nullptr, &rp.lateRenderPass));

    std::cout << "\nRender passes created: early (clear) + late (load).\n";
}

// ---------------------------------------------------------------
// Descriptor set layout
// ---------------------------------------------------------------

void createDescriptorSetLayout(const VulkanContext& ctx, RenderPipeline& rp) {
    // EIGHT bindings now, and every one of the geometry buffers is a plain
    // storage buffer read by the MESH stage.
    //
    // The vertex buffer used to be described by a
    // VkVertexInputBindingDescription and three
    // VkVertexInputAttributeDescriptions, baked into the pipeline. All of
    // that is gone. A mesh shader fetches vertices itself, so the "format"
    // of a vertex is now just a struct declaration in HLSL that happens to
    // match one in C++ — enforced by nothing but a static_assert.
    //
    // That is a genuine loss of safety in exchange for a large gain in
    // freedom: nothing about the layout has to be expressible to the input
    // assembler any more.
    std::array<VkDescriptorSetLayoutBinding, 8> bindings{};

    auto set = [](VkDescriptorSetLayoutBinding& b, uint32_t binding,
        VkDescriptorType type, VkShaderStageFlags stages)
    {
        b.binding = binding;
        b.descriptorType = type;
        b.descriptorCount = 1;
        b.stageFlags = stages;
        b.pImmutableSamplers = nullptr;
    };

    set(bindings[0], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_SHADER_STAGE_MESH_BIT_EXT);
    set(bindings[1], 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_SHADER_STAGE_FRAGMENT_BIT);
    set(bindings[2], 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_SHADER_STAGE_MESH_BIT_EXT);   // instances
    set(bindings[3], 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_SHADER_STAGE_MESH_BIT_EXT);   // vertices
    set(bindings[4], 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_SHADER_STAGE_MESH_BIT_EXT);   // meshlets
    set(bindings[5], 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_SHADER_STAGE_MESH_BIT_EXT);   // meshlet vertex remap
    set(bindings[6], 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_SHADER_STAGE_MESH_BIT_EXT);   // meshlet triangle indices
    set(bindings[7], 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_SHADER_STAGE_MESH_BIT_EXT);   // surviving meshlet entries

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = (uint32_t)bindings.size();
    layoutInfo.pBindings = bindings.data();

    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr,
        &rp.descriptorSetLayout));

    std::cout << "Descriptor set layout created (mesh pipeline, 8 bindings).\n";
}

// ---------------------------------------------------------------
// Graphics pipeline
// ---------------------------------------------------------------

void createGraphicsPipeline(const VulkanContext& ctx, RenderPipeline& rp) {
    auto meshCode = readFile(std::string(SHADER_DIR) + "/mesh.mesh.spv");
    auto fragCode = readFile(std::string(SHADER_DIR) + "/mesh.frag.spv");

    VkShaderModule meshModule = createShaderModule(ctx, meshCode);
    VkShaderModule fragModule = createShaderModule(ctx, fragCode);

    // VK_SHADER_STAGE_MESH_BIT_EXT where VERTEX used to be. There is no
    // vertex stage in this pipeline at all — not an empty one, not a
    // pass-through. The stage simply does not exist.
    VkPipelineShaderStageCreateInfo meshStage{};
    meshStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    meshStage.stage = VK_SHADER_STAGE_MESH_BIT_EXT;
    meshStage.module = meshModule;
    meshStage.pName = "main";

    VkPipelineShaderStageCreateInfo fragStage{};
    fragStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fragStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    fragStage.module = fragModule;
    fragStage.pName = "main";

    VkPipelineShaderStageCreateInfo stages[] = { meshStage, fragStage };

    // pVertexInputState and pInputAssemblyState are IGNORED by a mesh
    // pipeline and must be left null. Passing valid-looking structs here is
    // not an error, which makes it a good way to leave dead code lying
    // around that looks load-bearing. The topology is declared in the shader
    // instead, by [outputtopology("triangle")].

    // Dynamic: set per-frame in the command buffer. This is why the pipeline
    // survives a window resize untouched.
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
    rasterizer.depthClampEnable = VK_FALSE;
    rasterizer.rasterizerDiscardEnable = VK_FALSE;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;

    // Back-face culling: free throughput on closed solids. glTF's winding
    // convention is counter-clockwise, matching what we already had.
    rasterizer.cullMode = VK_CULL_MODE_BACK_BIT;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = VK_FALSE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.sampleShadingEnable = VK_FALSE;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;   // 0 near, 1 far
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.logicOpEnable = VK_FALSE;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    // Eight bytes, shared by both stages: which half of the meshlet entry
    // list this draw reads, and whether to tint by meshlet.
    //
    // ONE range covering both stages, not one per stage — two ranges
    // overlapping the same bytes is invalid, and the error message for it is
    // not obvious.
    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(MeshPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &rp.descriptorSetLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;

    VK_CHECK(vkCreatePipelineLayout(ctx.device, &layoutInfo, nullptr, &rp.pipelineLayout));

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = stages;
    pipelineInfo.pVertexInputState = nullptr;      // mesh pipeline: no input
    pipelineInfo.pInputAssemblyState = nullptr;    // assembler to configure
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = rp.pipelineLayout;
    pipelineInfo.renderPass = rp.renderPass;
    pipelineInfo.subpass = 0;
    pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

    VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
        &pipelineInfo, nullptr, &rp.pipeline));

    vkDestroyShaderModule(ctx.device, fragModule, nullptr);
    vkDestroyShaderModule(ctx.device, meshModule, nullptr);

    std::cout << "Mesh shader pipeline created (depth test, back-face culling, "
        << "geometry fetched in the mesh stage).\n";
}

void destroyRenderPipeline(const VulkanContext& ctx, RenderPipeline& rp) {
    if (rp.pipeline)            vkDestroyPipeline(ctx.device, rp.pipeline, nullptr);
    if (rp.pipelineLayout)      vkDestroyPipelineLayout(ctx.device, rp.pipelineLayout, nullptr);
    if (rp.descriptorSetLayout) vkDestroyDescriptorSetLayout(ctx.device, rp.descriptorSetLayout, nullptr);
    if (rp.lateRenderPass)      vkDestroyRenderPass(ctx.device, rp.lateRenderPass, nullptr);
    if (rp.renderPass)          vkDestroyRenderPass(ctx.device, rp.renderPass, nullptr);
    rp = {};
}
