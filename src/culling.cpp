#include "culling.h"

#include <fstream>
#include <iostream>

#ifndef SHADER_DIR
#define SHADER_DIR "shaders"
#endif

// ---------------------------------------------------------------
// Frustum plane extraction
// ---------------------------------------------------------------

// Gribb-Hartmann: the rows of a view-projection matrix already ARE the
// frustum planes, in a slightly disguised form.
//
// The intuition: clip space is defined by -w <= x <= w, -w <= y <= w and
// (in Vulkan) 0 <= z <= w. Each of those inequalities is a plane. Writing
// x_clip = dot(row0, p) and w_clip = dot(row3, p) and rearranging
// "x_clip >= -w_clip" gives "dot(row3 + row0, p) >= 0" — which is exactly
// the plane equation for the left side.
//
// glm matrices are column-major, so m[col][row]; "row 0" is therefore
// (m[0][0], m[1][0], m[2][0], m[3][0]).
void extractFrustumPlanes(const glm::mat4& m, glm::vec4 outPlanes[6]) {
    glm::vec4 row0(m[0][0], m[1][0], m[2][0], m[3][0]);
    glm::vec4 row1(m[0][1], m[1][1], m[2][1], m[3][1]);
    glm::vec4 row2(m[0][2], m[1][2], m[2][2], m[3][2]);
    glm::vec4 row3(m[0][3], m[1][3], m[2][3], m[3][3]);

    outPlanes[0] = row3 + row0;   // left
    outPlanes[1] = row3 - row0;   // right
    outPlanes[2] = row3 + row1;   // bottom
    outPlanes[3] = row3 - row1;   // top

    // Near is row2 alone, not row3 + row2, because Vulkan's depth range is
    // 0..1 rather than OpenGL's -1..1. Using the OpenGL form here is a
    // classic bug: the near plane ends up in the wrong place and geometry
    // vanishes just in front of the camera.
    outPlanes[4] = row2;          // near
    outPlanes[5] = row3 - row2;   // far

    // Normalise so that plane.w is a real distance in world units. Without
    // this the sphere-radius comparison in the shader is meaningless, since
    // the plane's scale would be arbitrary.
    for (int i = 0; i < 6; i++) {
        float len = glm::length(glm::vec3(outPlanes[i]));
        if (len > 0.0f) outPlanes[i] /= len;
    }
}

// ---------------------------------------------------------------
// Compute pipelines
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

// Both passes have the same shape: a run of storage buffers, then the shared
// uniform buffer, then the depth pyramid. Only the count of storage buffers
// differs, so one builder covers both.
static void createCullStage(const VulkanContext& ctx,
    const char* spvName,
    uint32_t storageBufferCount,
    VkDescriptorSetLayout& outSetLayout,
    VkPipelineLayout& outPipelineLayout,
    VkPipeline& outPipeline)
{
    std::vector<VkDescriptorSetLayoutBinding> bindings(storageBufferCount + 2);

    for (uint32_t i = 0; i < storageBufferCount; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].pImmutableSamplers = nullptr;
    }

    bindings[storageBufferCount].binding = storageBufferCount;
    bindings[storageBufferCount].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[storageBufferCount].descriptorCount = 1;
    bindings[storageBufferCount].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    // SAMPLED_IMAGE, not COMBINED_IMAGE_SAMPLER — the occlusion test uses
    // Load() with integer texel coordinates, so there is no sampler and
    // nothing to filter. A filtered read would blend neighbouring maxima
    // into something smaller than either, and quietly reintroduce false
    // culling at exactly the cluster sizes where it is hardest to notice.
    bindings[storageBufferCount + 1].binding = storageBufferCount + 1;
    bindings[storageBufferCount + 1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[storageBufferCount + 1].descriptorCount = 1;
    bindings[storageBufferCount + 1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = (uint32_t)bindings.size();
    layoutInfo.pBindings = bindings.data();

    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr, &outSetLayout));

    // Four bytes: which of the frame's two passes this dispatch is.
    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(CullPassPushConstants);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &outSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;

    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pipelineLayoutInfo, nullptr,
        &outPipelineLayout));

    auto code = readFile(std::string(SHADER_DIR) + "/" + spvName);

    VkShaderModuleCreateInfo moduleInfo{};
    moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    moduleInfo.codeSize = code.size();
    moduleInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule module;
    VK_CHECK(vkCreateShaderModule(ctx.device, &moduleInfo, nullptr, &module));

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage = stage;
    pipelineInfo.layout = outPipelineLayout;

    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
        &pipelineInfo, nullptr, &outPipeline));

    vkDestroyShaderModule(ctx.device, module, nullptr);
}

void createCullPipeline(const VulkanContext& ctx, CullPipeline& cull) {
    // instance pass: instances, visibleInstances, instanceDispatch, visibility
    createCullStage(ctx, "cull.comp.spv", 4,
        cull.instanceSetLayout, cull.instanceLayout, cull.instancePipeline);

    // meshlet pass: instances, visibleInstances, meshlets, entries, meshDraw
    createCullStage(ctx, "meshlet_cull.comp.spv", 5,
        cull.meshletSetLayout, cull.meshletLayout, cull.meshletPipeline);

    std::cout << "Cull pipelines created: instance (workgroup "
        << CULL_WORKGROUP_SIZE << ") + meshlet (workgroup "
        << MESHLET_CULL_WORKGROUP_SIZE << ").\n";
}

void destroyCullPipeline(const VulkanContext& ctx, CullPipeline& cull) {
    if (cull.meshletPipeline)   vkDestroyPipeline(ctx.device, cull.meshletPipeline, nullptr);
    if (cull.meshletLayout)     vkDestroyPipelineLayout(ctx.device, cull.meshletLayout, nullptr);
    if (cull.meshletSetLayout)  vkDestroyDescriptorSetLayout(ctx.device, cull.meshletSetLayout, nullptr);

    if (cull.instancePipeline)  vkDestroyPipeline(ctx.device, cull.instancePipeline, nullptr);
    if (cull.instanceLayout)    vkDestroyPipelineLayout(ctx.device, cull.instanceLayout, nullptr);
    if (cull.instanceSetLayout) vkDestroyDescriptorSetLayout(ctx.device, cull.instanceSetLayout, nullptr);

    cull = {};
}
