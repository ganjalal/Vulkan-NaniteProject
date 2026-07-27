#include "renderer.h"

#include <iostream>

#ifndef ASSET_DIR
#define ASSET_DIR "assets"
#endif

// ---------------------------------------------------------------
// Uniform buffers and descriptors
// ---------------------------------------------------------------

static void createUniformBuffers(const VulkanContext& ctx, Renderer& r) {
    VkDeviceSize bufferSize = sizeof(UniformBufferObject);

    r.uniformBuffers.resize(MAX_FRAMES_IN_FLIGHT);

    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        // CpuToGpu, not staged: this changes every frame, so a staging copy
        // would cost far more than the slower GPU reads save. VMA returns it
        // already mapped.
        createBuffer(ctx, bufferSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            MemoryUsage::CpuToGpu, r.uniformBuffers[i]);
    }

    std::cout << "Uniform buffers: " << MAX_FRAMES_IN_FLIGHT
        << " x " << bufferSize << " bytes (VMA-mapped)\n";
}

static void createDescriptorPool(const VulkanContext& ctx, Renderer& r) {
    // Declare up front how many descriptors of each type will be handed out.
    std::array<VkDescriptorPoolSize, 2> poolSizes{};

    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = MAX_FRAMES_IN_FLIGHT;

    poolSizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSizes[1].descriptorCount = MAX_FRAMES_IN_FLIGHT;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = (uint32_t)poolSizes.size();
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = MAX_FRAMES_IN_FLIGHT;

    VK_CHECK(vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr, &r.descriptorPool));
}

static void createDescriptorSets(const VulkanContext& ctx, const RenderPipeline& rp, Renderer& r) {
    std::vector<VkDescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT, rp.descriptorSetLayout);

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = r.descriptorPool;
    allocInfo.descriptorSetCount = MAX_FRAMES_IN_FLIGHT;
    allocInfo.pSetLayouts = layouts.data();

    r.descriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &allocInfo, r.descriptorSets.data()));

    // The sets exist but point at nothing yet — writing is a separate step.
    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        VkDescriptorBufferInfo bufferInfo{};
        bufferInfo.buffer = r.uniformBuffers[i].buffer;
        bufferInfo.offset = 0;
        bufferInfo.range = sizeof(UniformBufferObject);

        // imageLayout is a PROMISE about what layout the image will be in
        // when a shader reads through this descriptor. generateMipmaps leaves
        // EVERY level in SHADER_READ_ONLY_OPTIMAL, so the promise holds for
        // the whole chain.
        VkDescriptorImageInfo imageInfo{};
        imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imageInfo.imageView = r.texture.view;
        imageInfo.sampler = r.texture.sampler;

        std::array<VkWriteDescriptorSet, 2> writes{};

        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = r.descriptorSets[i];
        writes[0].dstBinding = 0;
        writes[0].dstArrayElement = 0;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].descriptorCount = 1;
        writes[0].pBufferInfo = &bufferInfo;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = r.descriptorSets[i];
        writes[1].dstBinding = 1;
        writes[1].dstArrayElement = 0;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[1].descriptorCount = 1;
        writes[1].pImageInfo = &imageInfo;   // pImageInfo, not pBufferInfo

        vkUpdateDescriptorSets(ctx.device, (uint32_t)writes.size(), writes.data(), 0, nullptr);
    }

    std::cout << "Descriptor sets: " << MAX_FRAMES_IN_FLIGHT << " (UBO + texture)\n";
}

// ---------------------------------------------------------------
// Command buffers and sync
// ---------------------------------------------------------------

static void createCommandBuffers(const VulkanContext& ctx, Renderer& r) {
    r.commandBuffers.resize(MAX_FRAMES_IN_FLIGHT);

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = ctx.commandPool;

    // PRIMARY can be submitted to a queue; SECONDARY can only be called from
    // a primary buffer.
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = (uint32_t)r.commandBuffers.size();

    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &allocInfo, r.commandBuffers.data()));
}

static void createSyncObjects(const VulkanContext& ctx, Renderer& r) {
    r.imageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
    r.inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    // Start signalled, or the first vkWaitForFences blocks forever.
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        VK_CHECK(vkCreateSemaphore(ctx.device, &semaphoreInfo, nullptr,
            &r.imageAvailableSemaphores[i]));
        VK_CHECK(vkCreateFence(ctx.device, &fenceInfo, nullptr, &r.inFlightFences[i]));
    }

    std::cout << "Sync objects created.\n";
}

// ---------------------------------------------------------------
// Lifetime
// ---------------------------------------------------------------

void createRenderer(const VulkanContext& ctx, const RenderPipeline& rp, Renderer& r) {
    createTexture(ctx, std::string(ASSET_DIR) + "/texture.png", r.texture);
    createUniformBuffers(ctx, r);
    createDescriptorPool(ctx, r);
    createDescriptorSets(ctx, rp, r);
    createCommandBuffers(ctx, r);
    createSyncObjects(ctx, r);
}

void destroyRenderer(const VulkanContext& ctx, Renderer& r) {
    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        vkDestroySemaphore(ctx.device, r.imageAvailableSemaphores[i], nullptr);
        vkDestroyFence(ctx.device, r.inFlightFences[i], nullptr);
    }

    // Destroying the pool frees its descriptor sets too. Command buffers are
    // freed with the command pool, which the context owns.
    vkDestroyDescriptorPool(ctx.device, r.descriptorPool, nullptr);

    for (auto& ub : r.uniformBuffers) destroyBuffer(ctx, ub);

    destroyTexture(ctx, r.texture);

    r = {};
}

// ---------------------------------------------------------------
// Per-frame work
// ---------------------------------------------------------------

static void updateUniformBuffer(const Swapchain& sc, const Camera& cam,
    Renderer& r, uint32_t frameIndex)
{
    UniformBufferObject ubo{};
    ubo.view = cam.viewMatrix();

    // Aspect from the swapchain, not the window constants. This is what keeps
    // the image undistorted through a resize.
    ubo.proj = cam.projMatrix(sc.extent.width / (float)sc.extent.height);

    // The buffer is permanently mapped by VMA and HOST_COHERENT, so a plain
    // memcpy is the whole update — no map, no unmap, no flush.
    memcpy(r.uniformBuffers[frameIndex].mapped, &ubo, sizeof(ubo));
}

static void recordCommandBuffer(const Swapchain& sc, const RenderPipeline& rp,
    Renderer& r, const Model& model, VkCommandBuffer cmd, uint32_t imageIndex)
{
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

    // One clear value per attachment, same order as the render pass.
    // Colour is given in linear space; the sRGB format converts on write.
    std::array<VkClearValue, 2> clearValues{};
    clearValues[0].color = { { 0.02f, 0.03f, 0.05f, 1.0f } };
    clearValues[1].depthStencil = { 1.0f, 0 };   // 1.0 = far plane

    VkRenderPassBeginInfo rpInfo{};
    rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpInfo.renderPass = rp.renderPass;
    rpInfo.framebuffer = sc.framebuffers[imageIndex];
    rpInfo.renderArea.offset = { 0, 0 };
    rpInfo.renderArea.extent = sc.extent;
    rpInfo.clearValueCount = (uint32_t)clearValues.size();
    rpInfo.pClearValues = clearValues.data();

    vkCmdBeginRenderPass(cmd, &rpInfo, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rp.pipeline);

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = (float)sc.extent.width;
    viewport.height = (float)sc.extent.height;
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.offset = { 0, 0 };
    scissor.extent = sc.extent;
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    // ONE bind for the entire scene. Every primitive lives in these two
    // buffers, which is why the loop below never rebinds geometry.
    VkBuffer     vertexBuffers[] = { model.vertexBuffer.buffer };
    VkDeviceSize offsets[] = { 0 };
    vkCmdBindVertexBuffers(cmd, 0, 1, vertexBuffers, offsets);

    // UINT32 now, not UINT16 — a real scene passes 65535 vertices immediately.
    vkCmdBindIndexBuffer(cmd, model.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
        rp.pipelineLayout, 0, 1,
        &r.descriptorSets[r.currentFrame], 0, nullptr);

    // ---- the draw loop ----
    //
    // Every iteration is: write 64 bytes, issue a draw. No descriptor rebind,
    // no buffer rebind, no pipeline change. This is about as cheap as a
    // CPU-driven draw call gets.
    //
    // It is also exactly the thing that does not scale. At ~900 items this is
    // fine; at 100,000 the CPU cannot keep up no matter how cheap each call
    // is, because the cost is per-call, not per-triangle. That ceiling is the
    // entire reason the next layer moves this loop onto the GPU as a single
    // vkCmdDrawIndexedIndirectCount. Watch the fps counter with the scene
    // fully on screen — that number is the baseline you'll be beating.
    for (const DrawItem& item : model.drawItems) {
        const Primitive& prim = model.primitives[item.primitive];

        PushConstants pc{};
        pc.model = item.transform;

        vkCmdPushConstants(cmd, rp.pipelineLayout,
            VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);

        // vertexOffset is added to every index, which is what lets each
        // primitive keep its own local indices inside the shared buffer.
        vkCmdDrawIndexed(cmd, prim.indexCount, 1, prim.firstIndex, prim.vertexOffset, 0);
    }

    r.lastDrawCount = (uint32_t)model.drawItems.size();

    vkCmdEndRenderPass(cmd);

    VK_CHECK(vkEndCommandBuffer(cmd));
}

void drawFrame(const VulkanContext& ctx, Swapchain& sc, const RenderPipeline& rp,
    Renderer& r, const Model& model, const Camera& camera, bool& framebufferResized)
{
    // 1. Wait until this frame slot's previous work is done.
    vkWaitForFences(ctx.device, 1, &r.inFlightFences[r.currentFrame], VK_TRUE, UINT64_MAX);

    // 2. Get an image. Returns immediately; the semaphore signals when ready.
    uint32_t imageIndex = 0;
    VkResult acquire = vkAcquireNextImageKHR(
        ctx.device, sc.handle, UINT64_MAX,
        r.imageAvailableSemaphores[r.currentFrame],
        VK_NULL_HANDLE, &imageIndex);

    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        // A FAILED acquire does not signal the semaphore, so bailing out here
        // strands nothing. The fence is also still signalled — we haven't
        // reset it yet — so the next frame's wait passes immediately.
        recreateSwapchain(ctx, sc, rp.renderPass);
        return;
    }
    if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR) {
        throw std::runtime_error("failed to acquire swap chain image");
    }

    // NOTE: VK_SUBOPTIMAL_KHR is deliberately NOT handled here. It means the
    // acquire SUCCEEDED and the semaphore HAS been signalled. Returning early
    // would leave it signalled with nothing waiting on it, and the next frame
    // would wait on an already-signalled semaphore. Push through and let the
    // present call below trigger the rebuild.

    // 3. Safe to write this slot's uniforms — the fence proved the GPU is
    //    done reading them.
    updateUniformBuffer(sc, camera, r, r.currentFrame);

    // 4. Reset AFTER the early-return above, or we deadlock next frame.
    vkResetFences(ctx.device, 1, &r.inFlightFences[r.currentFrame]);

    // 5. Record.
    vkResetCommandBuffer(r.commandBuffers[r.currentFrame], 0);
    recordCommandBuffer(sc, rp, r, model, r.commandBuffers[r.currentFrame], imageIndex);

    // 6. Submit.
    VkSemaphore          waitSemaphores[] = { r.imageAvailableSemaphores[r.currentFrame] };
    VkPipelineStageFlags waitStages[] = { VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT };
    VkSemaphore          signalSemaphores[] = { sc.renderFinishedSemaphores[imageIndex] };

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;

    // Only the colour-output stage waits. Vertex work can start immediately.
    submitInfo.waitSemaphoreCount = 1;
    submitInfo.pWaitSemaphores = waitSemaphores;
    submitInfo.pWaitDstStageMask = waitStages;

    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &r.commandBuffers[r.currentFrame];

    submitInfo.signalSemaphoreCount = 1;
    submitInfo.pSignalSemaphores = signalSemaphores;

    VK_CHECK(vkQueueSubmit(ctx.graphicsQueue, 1, &submitInfo, r.inFlightFences[r.currentFrame]));

    // 7. Present.
    VkPresentInfoKHR presentInfo{};
    presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores = signalSemaphores;
    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &sc.handle;
    presentInfo.pImageIndices = &imageIndex;

    VkResult present = vkQueuePresentKHR(ctx.presentQueue, &presentInfo);

    // Safe to rebuild here: the frame has been submitted and both semaphores
    // have been consumed by the submit/present pair. This is also where
    // SUBOPTIMAL finally gets acted on, and where the resize flag is honoured.
    if (present == VK_ERROR_OUT_OF_DATE_KHR ||
        present == VK_SUBOPTIMAL_KHR ||
        framebufferResized) {
        framebufferResized = false;
        recreateSwapchain(ctx, sc, rp.renderPass);
    }
    else if (present != VK_SUCCESS) {
        throw std::runtime_error("failed to present swap chain image");
    }

    // 8. Next frame slot.
    r.currentFrame = (r.currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
}
