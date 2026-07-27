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
// ---------------------------------------------------------------

#include "camera.h"
#include "model.h"
#include "renderer.h"
#include "vk_context.h"
#include "vk_pipeline.h"
#include "vk_swapchain.h"

#include <iostream>

#ifndef ASSET_DIR
#define ASSET_DIR "assets"
#endif

// Set by the GLFW resize callback. Some platforms and drivers do NOT reliably
// report VK_ERROR_OUT_OF_DATE_KHR when the window changes size, so we watch
// for it explicitly as well.
static bool g_framebufferResized = false;

static void framebufferResizeCallback(GLFWwindow* /*win*/, int /*width*/, int /*height*/) {
    g_framebufferResized = true;
}

// Put the camera outside the scene bounds, looking at the middle of it, so
// whatever gets loaded is on screen without hunting for it.
static void frameScene(Camera& cam, const Model& model) {
    glm::vec3 center = (model.boundsMin + model.boundsMax) * 0.5f;
    glm::vec3 size = model.boundsMax - model.boundsMin;
    float radius = glm::length(size) * 0.5f;
    if (radius < 0.001f) radius = 1.0f;

    cam.position = center + glm::vec3(0.0f, radius * 0.35f, radius * 1.8f);
    cam.yaw = -90.0f;   // looking down -Z, toward the scene
    cam.pitch = -10.0f;

    // Scale the controls to the scene, so a huge model isn't glacial to fly
    // through and a tiny one isn't uncontrollable.
    cam.moveSpeed = radius * 0.6f;
    cam.farPlane = radius * 12.0f;
    cam.nearPlane = radius * 0.002f;

    std::cout << "\nScene bounds radius " << radius
        << ", camera speed " << cam.moveSpeed << " units/s\n";
}

int main() {
    glfwInit();
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);   // no OpenGL context
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);      // swapchain recreation handles it

    GLFWwindow* window = glfwCreateWindow(WIDTH, HEIGHT, "Vulkan Nanite Project", nullptr, nullptr);
    if (!window) {
        std::cerr << "failed to create window\n";
        glfwTerminate();
        return 1;
    }

    glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);

    VulkanContext  ctx;
    Swapchain      swapchain;
    RenderPipeline pipeline;
    Renderer       renderer;
    Model          model;
    Camera         camera;

    try {
        createContext(ctx, window);

        createSwapchain(ctx, swapchain);
        createRenderPass(ctx, swapchain, pipeline);
        createSwapchainFramebuffers(ctx, swapchain, pipeline.renderPass);

        createDescriptorSetLayout(ctx, pipeline);
        createGraphicsPipeline(ctx, pipeline);

        createRenderer(ctx, pipeline, renderer);

        loadModel(ctx, std::string(ASSET_DIR) + "/scene.gltf", model);
        frameScene(camera, model);
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    std::cout << "\nRendering. Hold right mouse to look, WASD/QE to move, shift to boost.\n";

    double lastFrameTime = glfwGetTime();
    double lastReport = lastFrameTime;
    int frames = 0;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        // Delta time. Every per-frame rate — camera speed now, animation and
        // LOD hysteresis later — must be scaled by this, or behaviour changes
        // with frame rate.
        double now = glfwGetTime();
        float dt = float(now - lastFrameTime);
        lastFrameTime = now;

        // Clamp: after a resize, a minimise, or a breakpoint, dt can be
        // seconds. Without this the camera teleports across the scene on the
        // first frame back.
        if (dt > 0.1f) dt = 0.1f;

        updateCamera(camera, window, dt);

        try {
            drawFrame(ctx, swapchain, pipeline, renderer, model, camera, g_framebufferResized);
        }
        catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            break;
        }

        frames++;
        if (now - lastReport >= 1.0) {
            std::cout << "  " << frames << " fps, "
                << renderer.lastDrawCount << " draws\n";
            frames = 0;
            lastReport = now;
        }
    }

    // The GPU is probably still working. Never destroy in-use objects. This
    // must happen before ANY destroy call below — it's the one ordering
    // constraint C++ destructors could never express on their own, and the
    // main reason these are explicit functions rather than RAII.
    vkDeviceWaitIdle(ctx.device);

    // Reverse creation order.
    destroyModel(ctx, model);
    destroyRenderer(ctx, renderer);
    destroyRenderPipeline(ctx, pipeline);
    destroySwapchain(ctx, swapchain);
    destroyContext(ctx);

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
