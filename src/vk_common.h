#pragma once

// ---------------------------------------------------------------
// vk_common.h
//
// Shared includes, config, VK_CHECK, and the small POD types.
//
// INCLUDE ORDER IS LOAD-BEARING NOW.
//
// volk is a meta-loader: it replaces the static vulkan-1 import library with
// function pointers fetched at runtime. That means vulkan.h must be included
// with VK_NO_PROTOTYPES so the static declarations never appear — volk.h
// defines that macro itself and then includes vulkan.h, so volk.h must come
// FIRST, before anything else that might pull vulkan.h in.
//
// GLFW_INCLUDE_NONE stops glfw3.h including vulkan.h a second time. Its
// Vulkan entry points (glfwCreateWindowSurface) are guarded on VK_VERSION_1_0
// being defined, which volk has already done, so they still appear.
// ---------------------------------------------------------------

#include <volk.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

// VMA needs to know how to reach Vulkan. With volk there are no static
// symbols to link against, so both of these are mandatory: turn the static
// path off, the dynamic path on, and hand VMA the two proc-address functions
// at allocator creation time.
//
// These macros must be identical in EVERY translation unit that includes
// vk_mem_alloc.h — including vma_impl.cpp — or you get silent ODR breakage.
// Defining them here, once, is how that stays true.
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE   // Vulkan depth is 0..1, not -1..1
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>      
#include <glm/gtc/matrix_transform.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------
// Config
// ---------------------------------------------------------------

#ifdef NDEBUG
constexpr bool enableValidation = false;
#else
constexpr bool enableValidation = true;
#endif

constexpr uint32_t WIDTH = 1280;
constexpr uint32_t HEIGHT = 720;

// How many frames the CPU may run ahead of the GPU.
// Anything the CPU writes per frame must be duplicated this many times.
constexpr int MAX_FRAMES_IN_FLIGHT = 2;

// ---------------------------------------------------------------
// VK_CHECK
// ---------------------------------------------------------------

#define VK_CHECK(call)                                                       \
    do {                                                                     \
        VkResult vkCheckResult_ = (call);                                    \
        if (vkCheckResult_ != VK_SUCCESS) {                                  \
            throw std::runtime_error(                                        \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +     \
                " -> " #call " returned VkResult " +                         \
                std::to_string((int)vkCheckResult_));                        \
        }                                                                    \
    } while (0)

// ---------------------------------------------------------------
// Shared types
// ---------------------------------------------------------------

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;

    bool isComplete() const {
        return graphicsFamily.has_value() && presentFamily.has_value();
    }
};

// WORLD CONVENTION: Y-up, right-handed. Changed from the old Z-up setup.
// glTF mandates Y-up and so does essentially every asset you'll load, so the
// renderer now matches the content rather than the other way round.
//
// `color` is gone and `normal` replaces it. Vertex colour was a debug tint;
// a normal buys actual shading, which is what makes loaded geometry readable.
struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 texCoord;

    static VkVertexInputBindingDescription getBindingDescription() {
        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = sizeof(Vertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;  // INSTANCE for instancing
        return binding;
    }

    // location must match [[vk::location(N)]] in the HLSL.
    static std::array<VkVertexInputAttributeDescription, 3> getAttributeDescriptions() {
        std::array<VkVertexInputAttributeDescription, 3> attrs{};

        attrs[0].binding = 0;
        attrs[0].location = 0;
        attrs[0].format = VK_FORMAT_R32G32B32_SFLOAT;  // float3
        attrs[0].offset = offsetof(Vertex, pos);

        attrs[1].binding = 0;
        attrs[1].location = 1;
        attrs[1].format = VK_FORMAT_R32G32B32_SFLOAT;  // float3
        attrs[1].offset = offsetof(Vertex, normal);

        attrs[2].binding = 0;
        attrs[2].location = 2;
        attrs[2].format = VK_FORMAT_R32G32_SFLOAT;     // float2
        attrs[2].offset = offsetof(Vertex, texCoord);

        return attrs;
    }
};

// PER-FRAME data only. The model matrix used to live here; it moved to push
// constants because it varies PER DRAW, and rewriting a uniform buffer
// between draws would mean either one buffer per object or a pipeline stall.
struct UniformBufferObject {
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
};

// PER-DRAW data, delivered inline in the command buffer rather than through
// any buffer or descriptor. The spec guarantees at least 128 bytes; NVIDIA
// offers 256. One mat4 is 64, leaving room for the usual next tenants (a
// material index, a normal matrix).
struct PushConstants {
    glm::mat4 model;
};
