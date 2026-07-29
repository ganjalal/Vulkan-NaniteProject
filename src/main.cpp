// ---------------------------------------------------------------
// main.cpp
//
// Window, orchestration, main loop. Nothing else.
//
// Controls:
//   right mouse (hold) - look
//   W / A / S / D      - move
//   E / Q              - up / down
//   left shift         - boost
//   C                  - toggle GPU culling entirely
//   O                  - toggle occlusion culling (frustum stays on)
//   K                  - toggle backface cone culling (per meshlet)
//   M                  - show flat per-meshlet colours
//   H                  - toggle the depth pyramid debug overlay
//   [ / ]              - step the displayed pyramid level down / up
// ---------------------------------------------------------------

#include "camera.h"
#include "culling.h"
#include "depth_pyramid.h"
#include "model.h"
#include "renderer.h"
#include "vk_context.h"
#include "vk_pipeline.h"
#include "vk_swapchain.h"

#include <iomanip>
#include <iostream>

#ifndef ASSET_DIR
#define ASSET_DIR "assets"
#endif

static bool g_framebufferResized = false;

static void framebufferResizeCallback(GLFWwindow* /*win*/, int /*width*/, int /*height*/) {
    g_framebufferResized = true;
}

// Edge-triggered key helper. At 3000 fps a held key fires hundreds of times,
// so every toggle needs its own "was it down last frame" state. Wrapping it
// keeps that bookkeeping from multiplying across the main loop.
struct KeyEdge {
    int  key;
    bool wasDown = false;

    explicit KeyEdge(int k) : key(k) {}

    bool pressed(GLFWwindow* window) {
        bool down = glfwGetKey(window, key) == GLFW_PRESS;
        bool fired = down && !wasDown;
        wasDown = down;
        return fired;
    }
};

// Put the camera outside the scene bounds, looking at the middle of it, so
// whatever gets loaded is on screen without hunting for it.
static void frameScene(Camera& cam, const Model& model) {
    glm::vec3 center = (model.boundsMin + model.boundsMax) * 0.5f;
    glm::vec3 size = model.boundsMax - model.boundsMin;
    float radius = glm::length(size) * 0.5f;
    if (radius < 0.001f) radius = 1.0f;

    cam.position = center + glm::vec3(0.0f, radius * 0.25f, radius * 1.4f);
    cam.yaw = -90.0f;   // looking down -Z, toward the scene
    cam.pitch = -8.0f;

    // Scale the controls to the scene, so a huge model isn't glacial to fly
    // through and a tiny one isn't uncontrollable.
    cam.moveSpeed = radius * 0.5f;
    cam.farPlane = radius * 8.0f;
    cam.nearPlane = radius * 0.002f;

    std::cout << "\nScene radius " << radius
        << ", camera speed " << cam.moveSpeed << " units/s\n";
}

int main() {
    glfwInit();
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);   // no OpenGL context
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

    GLFWwindow* window = glfwCreateWindow(WIDTH, HEIGHT,
        "Vulkan Nanite Project", nullptr, nullptr);
    if (!window) {
        std::cerr << "failed to create window\n";
        glfwTerminate();
        return 1;
    }

    glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);

    VulkanContext         ctx;
    Swapchain             swapchain;
    RenderPipeline        pipeline;
    CullPipeline          cullPipeline;
    DepthPyramidPipelines hzbPipelines;
    DepthPyramid          depthPyramid;
    Model                 model;
    Renderer              renderer;
    Camera                camera;

    try {
        createContext(ctx, window);

        createSwapchain(ctx, swapchain);
        createRenderPass(ctx, swapchain, pipeline);
        createSwapchainFramebuffers(ctx, swapchain, pipeline.renderPass);

        createDescriptorSetLayout(ctx, pipeline);
        createGraphicsPipeline(ctx, pipeline);
        createCullPipeline(ctx, cullPipeline);

        // The pipelines need the render pass (the debug overlay is built
        // against it); the pyramid needs the swapchain (it is sized from the
        // extent and reads the depth view). Two objects, two different
        // lifetimes, so two creation calls.
        createDepthPyramidPipelines(ctx, pipeline.renderPass, hzbPipelines);
        createDepthPyramid(ctx, swapchain, hzbPipelines, depthPyramid);

        // The model must exist before the renderer: the descriptor sets bind
        // its instance and source-command buffers.
        loadModel(ctx, std::string(ASSET_DIR) + "/scene.gltf", model);
        createRenderer(ctx, pipeline, cullPipeline, model, renderer);

        // The cull sets point at the pyramid, which did not exist when the
        // renderer built them. This fills in that one binding — and gets
        // called again after every resize.
        updateCullPyramidDescriptors(ctx, renderer, depthPyramid);

        frameScene(camera, model);
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    // Three decimals: these are tenths of a millisecond and the differences
    // that matter are smaller than that.
    std::cout << std::fixed << std::setprecision(3);

    std::cout << "\nRendering. Right mouse to look, WASD/QE to move, "
        << "shift to boost.\n"
        << "C culling, O occlusion, K cone culling, M meshlet colours,\n"
        << "H depth pyramid overlay, [ and ] change its level.\n\n";

    double lastFrameTime = glfwGetTime();
    double lastReport = lastFrameTime;
    int frames = 0;

    KeyEdge cullKey(GLFW_KEY_C);
    KeyEdge occlusionKey(GLFW_KEY_O);
    KeyEdge coneKey(GLFW_KEY_K);
    KeyEdge meshletViewKey(GLFW_KEY_M);
    KeyEdge pyramidKey(GLFW_KEY_H);
    KeyEdge mipDownKey(GLFW_KEY_LEFT_BRACKET);
    KeyEdge mipUpKey(GLFW_KEY_RIGHT_BRACKET);

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        double now = glfwGetTime();
        float dt = float(now - lastFrameTime);
        lastFrameTime = now;

        // Clamp: after a resize, a minimise, or a breakpoint, dt can be
        // seconds. Without this the camera teleports on the first frame back.
        if (dt > 0.1f) dt = 0.1f;

        if (cullKey.pressed(window)) {
            renderer.cullingEnabled = !renderer.cullingEnabled;
            std::cout << "  culling " << (renderer.cullingEnabled ? "ON" : "OFF") << "\n";
        }

        if (occlusionKey.pressed(window)) {
            renderer.occlusionEnabled = !renderer.occlusionEnabled;
            std::cout << "  occlusion culling "
                << (renderer.occlusionEnabled ? "ON" : "OFF") << "\n";
        }

        if (coneKey.pressed(window)) {
            renderer.coneCullEnabled = !renderer.coneCullEnabled;
            std::cout << "  cone culling "
                << (renderer.coneCullEnabled ? "ON" : "OFF") << "\n";
        }

        if (meshletViewKey.pressed(window)) {
            renderer.showMeshlets = !renderer.showMeshlets;
            std::cout << "  meshlet colours "
                << (renderer.showMeshlets ? "ON" : "OFF") << "\n";
        }

        if (pyramidKey.pressed(window)) {
            renderer.showDepthPyramid = !renderer.showDepthPyramid;
            std::cout << "  depth pyramid overlay "
                << (renderer.showDepthPyramid ? "ON" : "OFF") << "\n";
        }

        if (mipDownKey.pressed(window) && renderer.depthPyramidDebugMip > 0) {
            renderer.depthPyramidDebugMip--;
            std::cout << "  pyramid level " << renderer.depthPyramidDebugMip << "\n";
        }

        if (mipUpKey.pressed(window) &&
            renderer.depthPyramidDebugMip + 1 < depthPyramid.mipCount) {
            renderer.depthPyramidDebugMip++;
            std::cout << "  pyramid level " << renderer.depthPyramidDebugMip << "\n";
        }

        updateCamera(camera, window, dt);

        try {
            drawFrame(ctx, swapchain, pipeline, cullPipeline,
                hzbPipelines, depthPyramid, renderer,
                model, camera, g_framebufferResized);
        }
        catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            break;
        }

        frames++;
        if (now - lastReport >= 1.0) {
            uint32_t instances = renderer.lastEarlyInstances + renderer.lastLateInstances;
            uint32_t meshlets = renderer.lastEarlyMeshlets + renderer.lastLateMeshlets;

            float instPct = renderer.totalInstances
                ? 100.0f * instances / renderer.totalInstances : 0.0f;
            float mlPct = renderer.totalMeshlets
                ? 100.0f * meshlets / renderer.totalMeshlets : 0.0f;

            // Two numbers instead of one, and the gap between them is the
            // whole point of Layer 3. Instances at 60% with meshlets at 25%
            // means cluster culling threw away more than half the geometry
            // inside objects that instance culling had to keep.
            std::cout << "  " << frames << " fps"
                << " | inst " << instances << "/" << renderer.totalInstances
                << " (" << (int)instPct << "%)"
                << " | meshlets " << meshlets << "/" << renderer.totalMeshlets
                << " (" << (int)mlPct << "%)"
                << " | late " << renderer.lastLateInstances << " inst"
                << " | cull " << (renderer.cullingEnabled ? "on" : "off")
                << ", occ " << (renderer.occlusionEnabled ? "on" : "off")
                << ", cone " << (renderer.coneCullEnabled ? "on" : "off")
                << "\n";

            const GpuTimings& t = renderer.gpuTimings;
            if (t.valid) {
                // Milliseconds of GPU time, smoothed. These add up to the
                // frame's GPU cost; whatever is left over versus wall-clock
                // is presentation and CPU.
                std::cout << "      gpu " << t.totalMs << " ms"
                    << "  | inst cull " << t.instanceCullMs
                    << " | meshlet cull " << t.meshletCullMs
                    << " | early draw " << t.earlyDrawMs
                    << " | hzb " << t.hzbBuildMs
                    << " | late draw " << t.lateDrawMs << "\n";
            }

            frames = 0;
            lastReport = now;
        }
    }

    // The GPU is probably still working. This must happen before ANY destroy
    // below — the one ordering constraint C++ destructors could never express
    // on their own, and the main reason these are explicit functions.
    vkDeviceWaitIdle(ctx.device);

    // Reverse creation order.
    destroyRenderer(ctx, renderer);
    destroyModel(ctx, model);
    destroyDepthPyramid(ctx, depthPyramid);
    destroyDepthPyramidPipelines(ctx, hzbPipelines);
    destroyCullPipeline(ctx, cullPipeline);
    destroyRenderPipeline(ctx, pipeline);
    destroySwapchain(ctx, swapchain);
    destroyContext(ctx);

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
