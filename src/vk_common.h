#pragma once

// ---------------------------------------------------------------
// vk_common.h
//
// Shared includes, config, VK_CHECK, and the small POD types.
//
// INCLUDE ORDER IS LOAD-BEARING. volk.h must come first — it defines
// VK_NO_PROTOTYPES and then includes vulkan.h, so nothing may pull vulkan.h
// in ahead of it. GLFW_INCLUDE_NONE stops glfw3.h including it a second
// time; GLFW's Vulkan entry points are guarded on VK_VERSION_1_0, which volk
// has already defined, so they still appear.
// ---------------------------------------------------------------

#include <volk.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

// VMA has no static symbols to call with volk, so it gets the two
// proc-address functions at allocator creation instead. These macros must be
// identical in EVERY translation unit that sees vk_mem_alloc.h — including
// vma_impl.cpp — which is why they live here.
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE   // Vulkan depth is 0..1, not -1..1
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>     // glTF node rotations are quaternions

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

constexpr int MAX_FRAMES_IN_FLIGHT = 2;

// Threads per compute workgroup for the culling dispatch. 64 matches the
// wavefront/warp size on most hardware (32 on NVIDIA, 64 on AMD), so no
// lane is wasted on either.
constexpr uint32_t CULL_WORKGROUP_SIZE = 64;

// ---------------------------------------------------------------
// Meshlets
//
// 64 vertices / 124 triangles is the near-universal choice, and neither
// number is arbitrary:
//
//   64 vertices  - matches a warp/wavefront, so one thread handles one
//                  vertex with no lane idle and no second iteration.
//   124 triangles- 124 * 3 = 372 indices, and 124 is the largest count that
//                  keeps the whole meshlet's index data inside 128 bytes
//                  after packing on the hardware that cares. NVIDIA's own
//                  guidance is 64/124; going to 128 triangles pushes past a
//                  boundary and measurably slows down.
//
// A meshlet is drawn by ONE mesh shader workgroup, so these are also the
// output limits that workgroup declares.
// ---------------------------------------------------------------
constexpr uint32_t MESHLET_MAX_VERTICES = 64;
constexpr uint32_t MESHLET_MAX_TRIANGLES = 124;

// Threads per mesh shader workgroup. 64 threads, 64 vertices: one each.
// Triangles need two iterations (124 / 64), which the shader loops over.
constexpr uint32_t MESH_WORKGROUP_SIZE = 64;

// Threads per meshlet-culling workgroup. One workgroup handles one visible
// instance and strides through its meshlets.
constexpr uint32_t MESHLET_CULL_WORKGROUP_SIZE = 64;

// How much meshopt weights "group triangles that face the same way" against
// "group triangles that share vertices". 0 optimises purely for vertex
// reuse; higher values produce tighter normal cones and therefore more
// backface cone culling, at the cost of slightly more vertex duplication.
// Cone culling is worthless at 0 — the cones come out too wide to ever
// reject anything.
constexpr float MESHLET_CONE_WEIGHT = 0.5f;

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

// WORLD CONVENTION: Y-up, right-handed, matching glTF.
struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 texCoord;

    static VkVertexInputBindingDescription getBindingDescription() {
        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = sizeof(Vertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        return binding;
    }

    static std::array<VkVertexInputAttributeDescription, 3> getAttributeDescriptions() {
        std::array<VkVertexInputAttributeDescription, 3> attrs{};

        attrs[0].binding = 0;
        attrs[0].location = 0;
        attrs[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        attrs[0].offset = offsetof(Vertex, pos);

        attrs[1].binding = 0;
        attrs[1].location = 1;
        attrs[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        attrs[1].offset = offsetof(Vertex, normal);

        attrs[2].binding = 0;
        attrs[2].location = 2;
        attrs[2].format = VK_FORMAT_R32G32_SFLOAT;
        attrs[2].offset = offsetof(Vertex, texCoord);

        return attrs;
    }
};

// PER-FRAME data. Model matrices are gone from here — they now live in a
// storage buffer indexed per instance, because the CPU no longer knows
// which objects will be drawn.
struct UniformBufferObject {
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
};

// One entry per scene instance, uploaded once and never touched again by
// the CPU. The vertex shader indexes this by SV_InstanceID; the culling
// compute shader reads the bounding sphere from the same array.
//
// 96 bytes. Grew from 80 when meshlets arrived: an instance now has to say
// WHICH meshlets belong to it, because the meshlet culling pass walks
// instances and needs a range to walk.
//
// maxScale is precomputed on the CPU rather than extracted from the matrix
// in the shader. HLSL indexes matrices by row while glm stores by column, so
// pulling a scale out of transform[0] in a shader is a coin flip that
// happens to land correctly for uniform scales — exactly the kind of bug
// that survives testing.
struct InstanceData {
    glm::mat4 transform;        //  0 .. 63
    glm::vec4 boundingSphere;   // 64 .. 79   xyz world centre, w radius
    uint32_t  meshletOffset;    // 80         first meshlet, global index
    uint32_t  meshletCount;     // 84
    float     maxScale;         // 88         largest axis scale factor
    uint32_t  pad0;             // 92
};
static_assert(sizeof(InstanceData) == 96, "InstanceData must stay 96 bytes");

// One cluster of triangles. Built by meshopt_buildMeshlets, culled by
// meshlet_cull.comp.hlsl, drawn by one mesh shader workgroup.
//
// The bounds are in OBJECT space and are transformed per instance at cull
// time. Storing them in world space would mean rebuilding this whole buffer
// whenever anything moved.
struct Meshlet {
    uint32_t  vertexOffset;     //  0  index into meshletVertices
    uint32_t  triangleOffset;   //  4  index into meshletTriangles
    uint32_t  vertexCount;      //  8  <= MESHLET_MAX_VERTICES
    uint32_t  triangleCount;    // 12  <= MESHLET_MAX_TRIANGLES

    glm::vec4 boundingSphere;   // 16  xyz centre, w radius
    glm::vec4 coneApex;         // 32  xyz apex, w unused
    glm::vec4 coneAxisCutoff;   // 48  xyz axis, w cos(half angle)
};
static_assert(sizeof(Meshlet) == 64, "Meshlet must stay 64 bytes");

// VkDrawIndexedIndirectCommand is GONE. With mesh shaders there is no index
// buffer and no vertex input stage, so there is nothing for it to describe.
//
// What replaced it is smaller and stranger: a workgroup count. The two
// records below are both just {x, y, z}, both pre-initialised to {0, 1, 1}
// each frame, and both have their x incremented by a compute shader with
// InterlockedAdd. The counter IS the launch size.
//
// That is the whole trick that lets the GPU decide how much work to do
// without ever telling the CPU.
struct DispatchCommand {          // mirrors VkDispatchIndirectCommand
    uint32_t groupCountX;
    uint32_t groupCountY;
    uint32_t groupCountZ;
};
static_assert(sizeof(DispatchCommand) == sizeof(VkDispatchIndirectCommand),
    "DispatchCommand must match VkDispatchIndirectCommand exactly");

struct MeshTasksCommand {         // mirrors VkDrawMeshTasksIndirectCommandEXT
    uint32_t groupCountX;
    uint32_t groupCountY;
    uint32_t groupCountZ;
};

// One surviving meshlet: which instance it belongs to, and which meshlet it
// is. Eight bytes, and the only thing the mesh shader needs to find
// everything else.
struct MeshletEntry {
    uint32_t instanceIndex;
    uint32_t meshletIndex;
};

// Per-frame data for the culling compute shader.
//
// THIS USED TO BE PUSH CONSTANTS. Occlusion culling added a 64-byte
// view-projection matrix, and 96 bytes of frustum planes plus a matrix plus
// the counters is 184 — well past the 128 bytes Vulkan GUARANTEES. Plenty of
// desktop GPUs offer 256, and relying on that is exactly the kind of thing
// that works on the machine you wrote it on. So it became a uniform buffer.
//
// The layout is chosen to match HLSL's cbuffer packing without any guessing:
// nothing straddles a 16-byte boundary, and the static_assert below is the
// tripwire for the day someone adds a float3 in the middle.
struct CullUniforms {
    alignas(16) glm::mat4 viewProj;          //   0 .. 63
    alignas(16) glm::vec4 frustumPlanes[6];  //  64 .. 159
    alignas(16) glm::vec4 cameraPos;         // 160 .. 175  xyz, w unused
    alignas(8)  glm::vec2 pyramidSize;       // 176 .. 183  level 0 dimensions
    uint32_t    pyramidMips;                 // 184
    uint32_t    instanceCount;               // 188
    uint32_t    cullingEnabled;              // 192  0 = draw everything
    uint32_t    occlusionEnabled;            // 196  0 = frustum only
    uint32_t    coneCullEnabled;             // 200  0 = no backface cones
    uint32_t    maxEntries;                  // 204  capacity of one half of
};                                           //      the meshlet entry list
static_assert(sizeof(CullUniforms) == 208,
    "CullUniforms layout must match the CullData cbuffer in the cull shaders");

// The only thing that differs between the two culling dispatches in a frame.
// Push constants are exactly right for this: four bytes, changed between two
// commands in one command buffer, no descriptor and no allocation involved.
struct CullPassPushConstants {
    uint32_t passIndex;   // 0 = early, 1 = late
};

// Shared by the mesh and fragment stages of the scene pipeline. ONE push
// constant range covering both, because a range is declared per stage-mask,
// not per stage — and two overlapping ranges for the same bytes is invalid.
struct MeshPushConstants {
    uint32_t entryBase;      // 0 for the early draw, maxEntries for the late
    uint32_t showMeshlets;   // 1 = flat per-meshlet colours
};
