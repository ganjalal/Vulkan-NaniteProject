#include "renderer.h"

#include <iostream>

#ifndef ASSET_DIR
#define ASSET_DIR "assets"
#endif

// ---------------------------------------------------------------
// Per-frame resources
// ---------------------------------------------------------------

static void createFrameBuffers(const VulkanContext& ctx, const Model& model, Renderer& r) {
    r.frames.resize(MAX_FRAMES_IN_FLIGHT);

    // Worst case: every instance survives and every one of its clusters
    // survives. The culling passes cannot grow a buffer mid-frame, so the
    // allocation has to cover the case where nothing is culled at all.
    r.maxEntries = model.instanceCount * model.maxMeshletsPerInstance;
    r.totalMeshlets = r.maxEntries;

    const VkDeviceSize instanceListBytes = sizeof(uint32_t) * model.instanceCount * 2;
    const VkDeviceSize entryBytes = sizeof(MeshletEntry) * (VkDeviceSize)r.maxEntries * 2;

    for (auto& f : r.frames) {
        createBuffer(ctx, sizeof(UniformBufferObject),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            MemoryUsage::CpuToGpu, f.uniformBuffer);

        createBuffer(ctx, sizeof(CullUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            MemoryUsage::CpuToGpu, f.cullUniforms);

        createBuffer(ctx, instanceListBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            MemoryUsage::GpuOnly, f.visibleInstances);

        // INDIRECT_BUFFER because vkCmdDispatchIndirect reads it,
        // STORAGE_BUFFER because the compute shader increments it, and
        // TRANSFER_DST/SRC so it can be initialised and read back.
        // Four usages on a 24-byte allocation, and every one is load-bearing.
        createBuffer(ctx, sizeof(DispatchCommand) * 2,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            MemoryUsage::GpuOnly, f.instanceDispatch);

        createBuffer(ctx, entryBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            MemoryUsage::GpuOnly, f.meshletEntries);

        createBuffer(ctx, sizeof(MeshTasksCommand) * 2,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            MemoryUsage::GpuOnly, f.meshDraw);

        // Both tiny command buffers copied into one host-visible block:
        // instanceDispatch at offset 0, meshDraw at offset 24.
        createBuffer(ctx, sizeof(DispatchCommand) * 2 + sizeof(MeshTasksCommand) * 2,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            MemoryUsage::GpuToCpu, f.countReadback);
    }

    // Seeded to 1 — "everything was visible last frame". The first frame's
    // early pass then draws the whole scene, which builds a complete depth
    // pyramid, which lets the first late pass compute a correct visibility
    // set. Converges in one frame, from the safe end.
    std::vector<uint32_t> initialVisibility(model.instanceCount, 1u);

    createDeviceLocalBuffer(ctx, initialVisibility.data(),
        sizeof(uint32_t) * initialVisibility.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, r.visibility);

    std::cout << "Per-frame cull buffers: " << MAX_FRAMES_IN_FLIGHT
        << " x " << entryBytes / 1024 << " KB meshlet entry lists"
        << " (capacity " << r.maxEntries << " per pass)\n";
}

static void createDescriptorPool(const VulkanContext& ctx, Renderer& r) {
    // Three sets per frame now: graphics, instance cull, meshlet cull.
    //
    //   UBO     1 graphics + 1 instance cull + 1 meshlet cull = 3
    //   sampler 1 graphics
    //   SSBO    6 graphics + 4 instance cull + 5 meshlet cull = 15
    //   image   1 instance cull + 1 meshlet cull = 2   (the depth pyramid)
    std::array<VkDescriptorPoolSize, 4> poolSizes{};

    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = MAX_FRAMES_IN_FLIGHT * 3;

    poolSizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSizes[1].descriptorCount = MAX_FRAMES_IN_FLIGHT;

    poolSizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[2].descriptorCount = MAX_FRAMES_IN_FLIGHT * 15;

    poolSizes[3].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    poolSizes[3].descriptorCount = MAX_FRAMES_IN_FLIGHT * 2;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = (uint32_t)poolSizes.size();
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = MAX_FRAMES_IN_FLIGHT * 3;

    VK_CHECK(vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr, &r.descriptorPool));
}

static void writeBuffer(VkWriteDescriptorSet& w, VkDescriptorSet set, uint32_t binding,
    VkDescriptorType type, const VkDescriptorBufferInfo* info)
{
    w = {};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.dstArrayElement = 0;
    w.descriptorType = type;
    w.descriptorCount = 1;
    w.pBufferInfo = info;
}

static void createDescriptorSets(const VulkanContext& ctx, const RenderPipeline& rp,
    const CullPipeline& cull, const Model& model, Renderer& r)
{
    for (auto& f : r.frames) {
        VkDescriptorSetLayout layouts[3] = {
            rp.descriptorSetLayout,
            cull.instanceSetLayout,
            cull.meshletSetLayout
        };

        VkDescriptorSet sets[3]{};

        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = r.descriptorPool;
        alloc.descriptorSetCount = 3;
        alloc.pSetLayouts = layouts;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &alloc, sets));

        f.graphicsSet = sets[0];
        f.instanceCullSet = sets[1];
        f.meshletCullSet = sets[2];

        // All the buffer infos must outlive the vkUpdateDescriptorSets call
        // below — the writes hold POINTERS to them, not copies.
        VkDescriptorBufferInfo uboInfo{ f.uniformBuffer.buffer, 0, sizeof(UniformBufferObject) };
        VkDescriptorBufferInfo cullUboInfo{ f.cullUniforms.buffer, 0, sizeof(CullUniforms) };

        VkDescriptorBufferInfo instInfo{ model.instanceBuffer.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo vertInfo{ model.vertexBuffer.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo meshletInfo{ model.meshletBuffer.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo mlVertInfo{ model.meshletVertexBuffer.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo mlTriInfo{ model.meshletTriangleBuffer.buffer, 0, VK_WHOLE_SIZE };

        VkDescriptorBufferInfo visInstInfo{ f.visibleInstances.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo dispatchInfo{ f.instanceDispatch.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo entryInfo{ f.meshletEntries.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo meshDrawInfo{ f.meshDraw.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo visibilityInfo{ r.visibility.buffer, 0, VK_WHOLE_SIZE };

        VkDescriptorImageInfo textureInfo{};
        textureInfo.sampler = r.texture.sampler;
        textureInfo.imageView = r.texture.view;
        textureInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        std::array<VkWriteDescriptorSet, 17> writes{};

        // ---- graphics set: everything the mesh shader fetches ----
        writeBuffer(writes[0], f.graphicsSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &uboInfo);

        writes[1] = {};
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = f.graphicsSet;
        writes[1].dstBinding = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[1].descriptorCount = 1;
        writes[1].pImageInfo = &textureInfo;

        writeBuffer(writes[2], f.graphicsSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &instInfo);
        writeBuffer(writes[3], f.graphicsSet, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &vertInfo);
        writeBuffer(writes[4], f.graphicsSet, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &meshletInfo);
        writeBuffer(writes[5], f.graphicsSet, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mlVertInfo);
        writeBuffer(writes[6], f.graphicsSet, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mlTriInfo);
        writeBuffer(writes[7], f.graphicsSet, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &entryInfo);

        // ---- instance cull set ----
        writeBuffer(writes[8],  f.instanceCullSet, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &instInfo);
        writeBuffer(writes[9],  f.instanceCullSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &visInstInfo);
        writeBuffer(writes[10], f.instanceCullSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &dispatchInfo);
        writeBuffer(writes[11], f.instanceCullSet, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &visibilityInfo);
        writeBuffer(writes[12], f.instanceCullSet, 4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &cullUboInfo);
        // binding 5 (the depth pyramid) is filled by updateCullPyramidDescriptors

        // ---- meshlet cull set ----
        writeBuffer(writes[13], f.meshletCullSet, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &instInfo);
        writeBuffer(writes[14], f.meshletCullSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &visInstInfo);
        writeBuffer(writes[15], f.meshletCullSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &meshletInfo);
        writeBuffer(writes[16], f.meshletCullSet, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &entryInfo);
        // bindings 4, 5, 6 written below — the array above is full

        vkUpdateDescriptorSets(ctx.device, (uint32_t)writes.size(), writes.data(), 0, nullptr);

        std::array<VkWriteDescriptorSet, 2> more{};
        writeBuffer(more[0], f.meshletCullSet, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &meshDrawInfo);
        writeBuffer(more[1], f.meshletCullSet, 5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &cullUboInfo);
        vkUpdateDescriptorSets(ctx.device, (uint32_t)more.size(), more.data(), 0, nullptr);
    }

    std::cout << "Descriptor sets: " << MAX_FRAMES_IN_FLIGHT
        << " x (graphics + instance cull + meshlet cull)\n";
}

static void createCommandBuffersAndSync(const VulkanContext& ctx, Renderer& r) {
    std::vector<VkCommandBuffer> cmds(MAX_FRAMES_IN_FLIGHT);

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = ctx.commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = (uint32_t)cmds.size();
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &allocInfo, cmds.data()));

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;   // or frame 0 blocks forever

    VkQueryPoolCreateInfo queryInfo{};
    queryInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryInfo.queryCount = TS_COUNT;

    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        r.frames[i].commandBuffer = cmds[i];
        VK_CHECK(vkCreateSemaphore(ctx.device, &semaphoreInfo, nullptr, &r.frames[i].imageAvailable));
        VK_CHECK(vkCreateFence(ctx.device, &fenceInfo, nullptr, &r.frames[i].inFlight));
        VK_CHECK(vkCreateQueryPool(ctx.device, &queryInfo, nullptr, &r.frames[i].timestampPool));
    }

    std::cout << "Sync objects and timestamp query pools created.\n";
}

// ---------------------------------------------------------------
// Lifetime
// ---------------------------------------------------------------

void createRenderer(const VulkanContext& ctx, const RenderPipeline& rp,
    const CullPipeline& cull, const Model& model, Renderer& r)
{
    r.totalInstances = model.instanceCount;

    createTexture(ctx, std::string(ASSET_DIR) + "/texture.png", r.texture);
    createFrameBuffers(ctx, model, r);
    createDescriptorPool(ctx, r);
    createDescriptorSets(ctx, rp, cull, model, r);
    createCommandBuffersAndSync(ctx, r);
}

void updateCullPyramidDescriptors(const VulkanContext& ctx, Renderer& r,
    const DepthPyramid& pyramid)
{
    // GENERAL, because that is the layout the pyramid permanently lives in —
    // it is written as a storage image and read as a sampled image, and
    // GENERAL is the only layout that allows both.
    VkDescriptorImageInfo pyramidInfo{};
    pyramidInfo.sampler = VK_NULL_HANDLE;
    pyramidInfo.imageView = pyramid.fullView;
    pyramidInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(r.frames.size() * 2);

    for (auto& f : r.frames) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstArrayElement = 0;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        w.descriptorCount = 1;
        w.pImageInfo = &pyramidInfo;

        // Both culling passes test against the pyramid, at their own scale.
        w.dstSet = f.instanceCullSet;
        w.dstBinding = 5;
        writes.push_back(w);

        w.dstSet = f.meshletCullSet;
        w.dstBinding = 6;
        writes.push_back(w);
    }

    // Safe to rewrite a descriptor set only because the caller has already
    // waited for the device to go idle. Updating a set that a command buffer
    // in flight is still using is undefined behaviour, and one of the very
    // few Vulkan mistakes that can look completely fine for months.
    vkUpdateDescriptorSets(ctx.device, (uint32_t)writes.size(), writes.data(), 0, nullptr);
}

void destroyRenderer(const VulkanContext& ctx, Renderer& r) {
    for (auto& f : r.frames) {
        vkDestroySemaphore(ctx.device, f.imageAvailable, nullptr);
        vkDestroyFence(ctx.device, f.inFlight, nullptr);
        vkDestroyQueryPool(ctx.device, f.timestampPool, nullptr);

        destroyBuffer(ctx, f.countReadback);
        destroyBuffer(ctx, f.meshDraw);
        destroyBuffer(ctx, f.meshletEntries);
        destroyBuffer(ctx, f.instanceDispatch);
        destroyBuffer(ctx, f.visibleInstances);
        destroyBuffer(ctx, f.cullUniforms);
        destroyBuffer(ctx, f.uniformBuffer);
    }

    destroyBuffer(ctx, r.visibility);

    // Destroying the pool frees its descriptor sets. Command buffers are
    // freed with the command pool, which the context owns.
    vkDestroyDescriptorPool(ctx.device, r.descriptorPool, nullptr);

    destroyTexture(ctx, r.texture);

    r = {};
}

// ---------------------------------------------------------------
// Per-frame work
// ---------------------------------------------------------------

static void updateUniformBuffer(const Swapchain& sc, const Camera& cam, FrameResources& f) {
    UniformBufferObject ubo{};
    ubo.view = cam.viewMatrix();

    // Aspect from the swapchain, not the window constants — that's what keeps
    // the image undistorted through a resize.
    ubo.proj = cam.projMatrix(sc.extent.width / (float)sc.extent.height);

    // Permanently mapped by VMA and HOST_COHERENT, so a plain memcpy is the
    // whole update — no map, no unmap, no flush.
    memcpy(f.uniformBuffer.mapped, &ubo, sizeof(ubo));
}

// Uploads everything both culling passes need that is constant across the
// frame's four dispatches.
static void updateCullUniforms(const Swapchain& sc, const Camera& cam,
    const DepthPyramid& pyramid, const Renderer& r, const Model& model,
    FrameResources& f)
{
    CullUniforms cu{};

    cu.viewProj = cam.projMatrix(sc.extent.width / (float)sc.extent.height)
        * cam.viewMatrix();

    extractFrustumPlanes(cu.viewProj, cu.frustumPlanes);

    // New for meshlets: the cone test needs to know where the viewer is, not
    // just where the frustum is. A cluster is backfacing relative to a POINT,
    // and no amount of plane maths substitutes for it.
    cu.cameraPos = glm::vec4(cam.position, 1.0f);

    cu.pyramidSize = glm::vec2((float)pyramid.width, (float)pyramid.height);
    cu.pyramidMips = pyramid.mipCount;
    cu.instanceCount = model.instanceCount;
    cu.cullingEnabled = r.cullingEnabled ? 1u : 0u;
    cu.occlusionEnabled = r.occlusionEnabled ? 1u : 0u;
    cu.coneCullEnabled = r.coneCullEnabled ? 1u : 0u;
    cu.maxEntries = r.maxEntries;

    memcpy(f.cullUniforms.mapped, &cu, sizeof(cu));
}

// Writes a timestamp once everything recorded so far has finished.
//
// BOTTOM_OF_PIPE is the stage that matters here: it means "after all
// previously submitted commands have completed", which is exactly a pass
// boundary. TOP_OF_PIPE would instead mean "as soon as the GPU reaches this
// command", which on a pipelined device can be long before the work in front
// of it is done — and produces timings that look impossibly fast.
static void writeTimestamp(FrameResources& f, VkCommandBuffer cmd, TimestampSlot slot) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.timestampPool, slot);
}

static void bufferBarrier(VkCommandBuffer cmd, VkBuffer buffer,
    VkAccessFlags srcAccess, VkAccessFlags dstAccess,
    VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage)
{
    VkBufferMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buffer;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;

    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 1, &b, 0, nullptr);
}

// Both indirect command buffers start each frame as {0, 1, 1} twice over.
//
// vkCmdFillBuffer cannot do this — it writes ONE value to every dword, and
// we need zeros and ones interleaved. vkCmdUpdateBuffer can: it inlines the
// data into the command buffer itself, which is only allowed for small
// payloads (65536 bytes) and is exactly right for 24.
static void resetIndirectCommands(FrameResources& f, VkCommandBuffer cmd) {
    const DispatchCommand dispatchInit[2] = { {0, 1, 1}, {0, 1, 1} };
    const MeshTasksCommand drawInit[2] = { {0, 1, 1}, {0, 1, 1} };

    vkCmdUpdateBuffer(cmd, f.instanceDispatch.buffer, 0, sizeof(dispatchInit), dispatchInit);
    vkCmdUpdateBuffer(cmd, f.meshDraw.buffer, 0, sizeof(drawInit), drawInit);

    bufferBarrier(cmd, f.instanceDispatch.buffer,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    bufferBarrier(cmd, f.meshDraw.buffer,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

static void pushPass(VkCommandBuffer cmd, VkPipelineLayout layout, uint32_t passIndex) {
    CullPassPushConstants pc{};
    pc.passIndex = passIndex;
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
}

// LEVEL ONE: one thread per instance, dispatched directly. The CPU knows how
// many instances there are, so this launch size is not a mystery.
static void recordInstanceCull(const CullPipeline& cull, const Model& model,
    FrameResources& f, uint32_t passIndex, VkCommandBuffer cmd)
{
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull.instancePipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        cull.instanceLayout, 0, 1, &f.instanceCullSet, 0, nullptr);
    pushPass(cmd, cull.instanceLayout, passIndex);

    uint32_t groups = (model.instanceCount + CULL_WORKGROUP_SIZE - 1) / CULL_WORKGROUP_SIZE;
    vkCmdDispatch(cmd, groups, 1, 1);
}

// LEVEL TWO: one workgroup per VISIBLE instance, dispatched INDIRECTLY.
//
// This is the first launch in the whole renderer whose size the CPU does not
// know and could not compute without a readback. The instance pass wrote it
// into the buffer this call reads. Everything after this point in the frame
// is sized by decisions the GPU made earlier in the same frame.
static void recordMeshletCull(const CullPipeline& cull, FrameResources& f,
    uint32_t passIndex, VkCommandBuffer cmd)
{
    // The instance pass wrote the dispatch size as a shader write; this
    // reads it as an indirect command, in the DRAW_INDIRECT stage. Different
    // stage, different access type, therefore a barrier — the fact that both
    // are "the compute pipeline doing things" is irrelevant.
    bufferBarrier(cmd, f.instanceDispatch.buffer,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);

    bufferBarrier(cmd, f.visibleInstances.buffer,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull.meshletPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        cull.meshletLayout, 0, 1, &f.meshletCullSet, 0, nullptr);
    pushPass(cmd, cull.meshletLayout, passIndex);

    vkCmdDispatchIndirect(cmd, f.instanceDispatch.buffer,
        sizeof(DispatchCommand) * passIndex);

    // And now the meshlet pass's own output has to become an indirect draw.
    bufferBarrier(cmd, f.meshletEntries.buffer,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT);

    bufferBarrier(cmd, f.meshDraw.buffer,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
}

static void recordEarlyCullPass(const CullPipeline& cull, Renderer& r,
    FrameResources& f, const Model& model, VkCommandBuffer cmd)
{
    resetIndirectCommands(f, cmd);

    // The visibility buffer was written by the PREVIOUS frame's late pass, in
    // a different command buffer. Barriers scope over everything submitted
    // earlier on the queue, so recording it here is enough — but it does have
    // to be recorded, and it is invisible in the sense that the buffer is
    // never written and read within one frame.
    bufferBarrier(cmd, r.visibility.buffer,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    recordInstanceCull(cull, model, f, 0, cmd);
    writeTimestamp(f, cmd, TS_EARLY_INSTANCE_CULL);

    recordMeshletCull(cull, f, 0, cmd);
    writeTimestamp(f, cmd, TS_EARLY_MESHLET_CULL);
}

static void recordLateCullPass(const CullPipeline& cull, Renderer& r,
    FrameResources& f, const Model& model, VkCommandBuffer cmd)
{
    // The early DRAW read these as indirect commands and mesh shader input;
    // the late passes write the other halves. Write-after-read across
    // different halves of the same allocation — Vulkan tracks hazards per
    // buffer, not per byte range, so the barriers are required even though
    // the regions do not overlap.
    bufferBarrier(cmd, f.meshletEntries.buffer,
        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    bufferBarrier(cmd, f.meshDraw.buffer,
        VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    bufferBarrier(cmd, f.instanceDispatch.buffer,
        VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    recordInstanceCull(cull, model, f, 1, cmd);
    writeTimestamp(f, cmd, TS_LATE_INSTANCE_CULL);

    recordMeshletCull(cull, f, 1, cmd);
    writeTimestamp(f, cmd, TS_LATE_MESHLET_CULL);

    // Copy both command buffers somewhere the CPU can read them, purely for
    // the on-screen counters. Asynchronous: read on this frame slot's NEXT
    // turn, by which point the fence has guaranteed the copy completed.
    bufferBarrier(cmd, f.instanceDispatch.buffer,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    bufferBarrier(cmd, f.meshDraw.buffer,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

    VkBufferCopy dispatchCopy{ 0, 0, sizeof(DispatchCommand) * 2 };
    vkCmdCopyBuffer(cmd, f.instanceDispatch.buffer, f.countReadback.buffer, 1, &dispatchCopy);

    VkBufferCopy drawCopy{ 0, sizeof(DispatchCommand) * 2, sizeof(MeshTasksCommand) * 2 };
    vkCmdCopyBuffer(cmd, f.meshDraw.buffer, f.countReadback.buffer, 1, &drawCopy);
}

// Binds everything the scene pipeline needs. No vertex buffer, no index
// buffer — there is nothing to bind them to.
static void bindSceneState(const Swapchain& sc, const RenderPipeline& rp,
    const Renderer& r, FrameResources& f, uint32_t entryBase, VkCommandBuffer cmd)
{
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rp.pipeline);

    VkViewport viewport{ 0.0f, 0.0f,
        (float)sc.extent.width, (float)sc.extent.height, 0.0f, 1.0f };
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor{ {0, 0}, sc.extent };
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
        rp.pipelineLayout, 0, 1, &f.graphicsSet, 0, nullptr);

    MeshPushConstants pc{};
    pc.entryBase = entryBase;
    pc.showMeshlets = r.showMeshlets ? 1u : 0u;

    vkCmdPushConstants(cmd, rp.pipelineLayout,
        VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
        0, sizeof(pc), &pc);
}

static void recordEarlyDrawPass(const Swapchain& sc, const RenderPipeline& rp,
    const Renderer& r, FrameResources& f, VkCommandBuffer cmd, uint32_t imageIndex)
{
    std::array<VkClearValue, 2> clearValues{};
    clearValues[0].color = { { 0.02f, 0.03f, 0.05f, 1.0f } };
    clearValues[1].depthStencil = { 1.0f, 0 };

    VkRenderPassBeginInfo rpInfo{};
    rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpInfo.renderPass = rp.renderPass;
    rpInfo.framebuffer = sc.framebuffers[imageIndex];
    rpInfo.renderArea.offset = { 0, 0 };
    rpInfo.renderArea.extent = sc.extent;
    rpInfo.clearValueCount = (uint32_t)clearValues.size();
    rpInfo.pClearValues = clearValues.data();

    vkCmdBeginRenderPass(cmd, &rpInfo, VK_SUBPASS_CONTENTS_INLINE);

    bindSceneState(sc, rp, r, f, 0, cmd);

    // ONE call, for the entire visible scene, at meshlet granularity.
    //
    // drawCount is 1: there is a single command record, whose groupCountX the
    // meshlet pass filled in. Contrast with the indexed path this replaced,
    // which needed one record per instance and a separate count buffer.
    vkCmdDrawMeshTasksIndirectEXT(cmd, f.meshDraw.buffer, 0, 1, sizeof(MeshTasksCommand));

    vkCmdEndRenderPass(cmd);
}

static void recordLateDrawPass(const Swapchain& sc, const RenderPipeline& rp,
    const DepthPyramidPipelines& hzbPipes, const DepthPyramid& pyramid,
    const Renderer& r, const Camera& camera,
    FrameResources& f, VkCommandBuffer cmd, uint32_t imageIndex)
{
    VkRenderPassBeginInfo rpInfo{};
    rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpInfo.renderPass = rp.lateRenderPass;
    rpInfo.framebuffer = sc.framebuffers[imageIndex];
    rpInfo.renderArea.offset = { 0, 0 };
    rpInfo.renderArea.extent = sc.extent;
    rpInfo.clearValueCount = 0;
    rpInfo.pClearValues = nullptr;

    vkCmdBeginRenderPass(cmd, &rpInfo, VK_SUBPASS_CONTENTS_INLINE);

    bindSceneState(sc, rp, r, f, r.maxEntries, cmd);

    vkCmdDrawMeshTasksIndirectEXT(cmd, f.meshDraw.buffer,
        sizeof(MeshTasksCommand), 1, sizeof(MeshTasksCommand));

    if (r.showDepthPyramid) {
        recordDepthPyramidOverlay(sc, hzbPipes, pyramid,
            r.depthPyramidDebugMip,
            camera.nearPlane, camera.farPlane,
            cmd);
    }

    vkCmdEndRenderPass(cmd);
}

// Pulls the previous frame's timestamps out of the query pool and folds them
// into a smoothed running average.
static void readGpuTimings(const VulkanContext& ctx, Renderer& r, FrameResources& f) {
    if (ctx.timestampValidBits == 0) return;   // queue has no timestamp support

    uint64_t stamps[TS_COUNT] = {};

    // No WAIT bit: the fence already guarantees completion. On the first two
    // frames the pool has never been written, so this returns VK_NOT_READY —
    // not an error, just nothing to report yet.
    VkResult res = vkGetQueryPoolResults(ctx.device, f.timestampPool,
        0, TS_COUNT,
        sizeof(stamps), stamps, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT);

    if (res != VK_SUCCESS) return;

    // Mask off the undefined high bits. On NVIDIA this is a no-op (64 valid
    // bits), but on hardware reporting fewer, skipping it produces pass times
    // in the thousands of milliseconds.
    uint64_t mask = (ctx.timestampValidBits >= 64)
        ? ~0ull
        : ((1ull << ctx.timestampValidBits) - 1ull);

    for (uint32_t i = 0; i < TS_COUNT; i++) stamps[i] &= mask;

    auto ms = [&](TimestampSlot from, TimestampSlot to) -> double {
        // Ticks, then nanoseconds, then milliseconds. Timestamps are
        // monotonic within a frame, but a wrap on a narrow counter would
        // give a negative interval — clamp rather than print nonsense.
        if (stamps[to] < stamps[from]) return 0.0;
        return double(stamps[to] - stamps[from]) * double(ctx.timestampPeriod) / 1.0e6;
    };

    GpuTimings t{};
    t.instanceCullMs = ms(TS_FRAME_BEGIN, TS_EARLY_INSTANCE_CULL)
        + ms(TS_HZB_BUILD, TS_LATE_INSTANCE_CULL);
    t.meshletCullMs = ms(TS_EARLY_INSTANCE_CULL, TS_EARLY_MESHLET_CULL)
        + ms(TS_LATE_INSTANCE_CULL, TS_LATE_MESHLET_CULL);
    t.earlyDrawMs = ms(TS_EARLY_MESHLET_CULL, TS_EARLY_DRAW);
    t.hzbBuildMs = ms(TS_EARLY_DRAW, TS_HZB_BUILD);
    t.lateDrawMs = ms(TS_LATE_MESHLET_CULL, TS_LATE_DRAW);
    t.totalMs = ms(TS_FRAME_BEGIN, TS_LATE_DRAW);
    t.valid = true;

    // Exponential moving average. Raw GPU timings swing by tens of percent
    // frame to frame as clocks boost and other work interleaves; smoothing
    // is what makes two configurations comparable by eye.
    const double a = 0.05;
    GpuTimings& acc = r.gpuTimings;

    if (!acc.valid) {
        acc = t;
    }
    else {
        acc.instanceCullMs += a * (t.instanceCullMs - acc.instanceCullMs);
        acc.meshletCullMs += a * (t.meshletCullMs - acc.meshletCullMs);
        acc.earlyDrawMs += a * (t.earlyDrawMs - acc.earlyDrawMs);
        acc.hzbBuildMs += a * (t.hzbBuildMs - acc.hzbBuildMs);
        acc.lateDrawMs += a * (t.lateDrawMs - acc.lateDrawMs);
        acc.totalMs += a * (t.totalMs - acc.totalMs);
    }
}

// Everything that is sized by the window has to be rebuilt together. The
// pyramid is not part of Swapchain — it belongs to a different module — but
// it has the same lifetime, so it is rebuilt at every point the swapchain is.
static void recreateWindowSizedResources(const VulkanContext& ctx, Swapchain& sc,
    const RenderPipeline& rp, const DepthPyramidPipelines& hzbPipes,
    DepthPyramid& pyramid, Renderer& r)
{
    recreateSwapchain(ctx, sc, rp.renderPass);

    // recreateSwapchain already did a vkDeviceWaitIdle, so nothing can still
    // be reading the old pyramid — or the descriptor sets that point at it.
    destroyDepthPyramid(ctx, pyramid);
    createDepthPyramid(ctx, sc, hzbPipes, pyramid);

    // The new pyramid is a new VkImage with new views, so every cull set's
    // binding 6 is now dangling. Rewriting it is the last step of the
    // rebuild, and forgetting it is a crash that only happens when someone
    // drags the window edge.
    updateCullPyramidDescriptors(ctx, r, pyramid);
}

void drawFrame(const VulkanContext& ctx, Swapchain& sc, const RenderPipeline& rp,
    const CullPipeline& cull, const DepthPyramidPipelines& hzbPipes,
    DepthPyramid& pyramid, Renderer& r, const Model& model,
    const Camera& camera, bool& framebufferResized)
{
    FrameResources& f = r.frames[r.currentFrame];

    // 1. Wait until this frame slot's previous work is done.
    vkWaitForFences(ctx.device, 1, &f.inFlight, VK_TRUE, UINT64_MAX);

    // The fence just proved the copy from two frames ago landed, so this
    // read is safe and free. The number is stale by MAX_FRAMES_IN_FLIGHT
    // frames — irrelevant for a counter, fatal if the CPU had to act on it.
    // GPU timings from this frame slot's PREVIOUS turn. Same asynchronous
    // pattern as the draw counters, and for the same reason: the fence has
    // just proved that work finished, so reading costs nothing. Asking for
    // results with VK_QUERY_RESULT_WAIT_BIT instead would stall the CPU on
    // the GPU and change the very thing being measured.
    readGpuTimings(ctx, r, f);

    if (f.countReadback.mapped) {
        DispatchCommand  dispatches[2]{};
        MeshTasksCommand draws[2]{};

        const char* base = (const char*)f.countReadback.mapped;
        memcpy(dispatches, base, sizeof(dispatches));
        memcpy(draws, base + sizeof(dispatches), sizeof(draws));

        // groupCountX doubles as the count, at both levels. One workgroup per
        // visible instance, one mesh workgroup per surviving meshlet.
        r.lastEarlyInstances = dispatches[0].groupCountX;
        r.lastLateInstances = dispatches[1].groupCountX;
        r.lastEarlyMeshlets = draws[0].groupCountX;
        r.lastLateMeshlets = draws[1].groupCountX;
    }

    // 2. Get an image. Returns immediately; the semaphore signals when ready.
    uint32_t imageIndex = 0;
    VkResult acquire = vkAcquireNextImageKHR(
        ctx.device, sc.handle, UINT64_MAX, f.imageAvailable, VK_NULL_HANDLE, &imageIndex);

    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        // A FAILED acquire does not signal the semaphore, so bailing out here
        // strands nothing. The fence is still signalled too — we haven't
        // reset it — so the next frame's wait passes immediately.
        recreateWindowSizedResources(ctx, sc, rp, hzbPipes, pyramid, r);
        return;
    }
    if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR) {
        throw std::runtime_error("failed to acquire swap chain image");
    }

    // NOTE: SUBOPTIMAL is deliberately not handled here — the acquire
    // SUCCEEDED and the semaphore IS signalled, so returning would strand it.
    // Push through and let present trigger the rebuild.

    updateUniformBuffer(sc, camera, f);
    updateCullUniforms(sc, camera, pyramid, r, model, f);

    // 3. Reset AFTER the early-return above, or we deadlock next frame.
    vkResetFences(ctx.device, 1, &f.inFlight);

    // 4. Record the whole frame into one command buffer, ordered entirely
    //    by barriers rather than by submission.
    vkResetCommandBuffer(f.commandBuffer, 0);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(f.commandBuffer, &beginInfo));

    // ---- THE FRAME ----
    //
    //   early cull    instances (direct dispatch)
    //                 -> meshlets (INDIRECT dispatch, sized by the above)
    //   early draw    one mesh-task draw, sized by the meshlet pass
    //   build HZB     from the depth that draw produced
    //   late cull     instances, then meshlets, against the HZB
    //   late draw     the newcomers, loaded on top
    //
    // Four compute dispatches and two draws, and after the very first
    // dispatch NOTHING in this frame has a size the CPU knows. Each stage
    // writes the launch size of the next into an indirect command buffer.
    //
    // Every arrow between those steps is a barrier, and every one is a
    // hazard Vulkan will not insert for you.
    // MUST come before any write, and must be outside a render pass. A query
    // that is written twice without a reset in between has undefined
    // contents — and since we reuse the pool every frame, "in between" means
    // right here, every frame.
    vkCmdResetQueryPool(f.commandBuffer, f.timestampPool, 0, TS_COUNT);
    writeTimestamp(f, f.commandBuffer, TS_FRAME_BEGIN);

    recordEarlyCullPass(cull, r, f, model, f.commandBuffer);

    recordEarlyDrawPass(sc, rp, r, f, f.commandBuffer, imageIndex);
    writeTimestamp(f, f.commandBuffer, TS_EARLY_DRAW);

    // Compute is not allowed inside a render pass, and the depth attachment
    // is not readable as a texture until the pass has ended and the layout
    // transition inside this call has happened.
    recordDepthPyramidBuild(sc, hzbPipes, pyramid, f.commandBuffer);
    recordDepthPyramidReadBarrier(pyramid, f.commandBuffer);
    writeTimestamp(f, f.commandBuffer, TS_HZB_BUILD);

    recordLateCullPass(cull, r, f, model, f.commandBuffer);

    recordLateDrawPass(sc, rp, hzbPipes, pyramid, r, camera,
        f, f.commandBuffer, imageIndex);
    writeTimestamp(f, f.commandBuffer, TS_LATE_DRAW);

    VK_CHECK(vkEndCommandBuffer(f.commandBuffer));

    // 5. Submit.
    VkSemaphore          waitSemaphores[] = { f.imageAvailable };
    VkPipelineStageFlags waitStages[] = { VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT };
    VkSemaphore          signalSemaphores[] = { sc.renderFinishedSemaphores[imageIndex] };

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;

    // Only the colour-output stage waits. The compute pass doesn't touch the
    // swapchain image, so it can start before the image is even available.
    submitInfo.waitSemaphoreCount = 1;
    submitInfo.pWaitSemaphores = waitSemaphores;
    submitInfo.pWaitDstStageMask = waitStages;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &f.commandBuffer;
    submitInfo.signalSemaphoreCount = 1;
    submitInfo.pSignalSemaphores = signalSemaphores;

    VK_CHECK(vkQueueSubmit(ctx.graphicsQueue, 1, &submitInfo, f.inFlight));

    // 6. Present.
    VkPresentInfoKHR presentInfo{};
    presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores = signalSemaphores;
    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &sc.handle;
    presentInfo.pImageIndices = &imageIndex;

    VkResult present = vkQueuePresentKHR(ctx.presentQueue, &presentInfo);

    // Safe to rebuild here: the frame is submitted and both semaphores have
    // been consumed by the submit/present pair.
    if (present == VK_ERROR_OUT_OF_DATE_KHR ||
        present == VK_SUBOPTIMAL_KHR ||
        framebufferResized) {
        framebufferResized = false;
        recreateWindowSizedResources(ctx, sc, rp, hzbPipes, pyramid, r);
    }
    else if (present != VK_SUCCESS) {
        throw std::runtime_error("failed to present swap chain image");
    }

    r.currentFrame = (r.currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
}
