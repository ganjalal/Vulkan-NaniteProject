#pragma once

// ---------------------------------------------------------------
// model.h
//
// glTF loading, via cgltf. Falls back to a procedurally generated grid of
// cubes when no file is present, so the project runs with no assets.
//
// THE LAYOUT IS THE POINT. Every primitive from every mesh is flattened into
// ONE vertex buffer and ONE index buffer, with each primitive recorded as a
// (firstIndex, indexCount, vertexOffset) range. That means:
//
//   - one vkCmdBindVertexBuffers and one vkCmdBindIndexBuffer for the whole
//     scene, then N draws that only change a push constant
//   - the draw ranges are already in the exact form
//     VkDrawIndexedIndirectCommand wants
//
// which is the layout GPU-driven rendering requires. Doing it now costs
// nothing; retrofitting it later means touching every draw path.
// ---------------------------------------------------------------

#include "vk_resources.h"

// One drawable range inside the shared buffers. Deliberately mirrors the
// first four fields of VkDrawIndexedIndirectCommand.
struct Primitive {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    int32_t  vertexOffset = 0;   // added to every index by vkCmdDrawIndexed
};

// A primitive plus where to put it. Node transforms are flattened to world
// space at load time — a hierarchy is a CPU concern, and the GPU only ever
// wants final matrices.
struct DrawItem {
    uint32_t  primitive = 0;
    glm::mat4 transform{ 1.0f };
};

struct Model {
    Buffer vertexBuffer;
    Buffer indexBuffer;

    std::vector<Primitive> primitives;
    std::vector<DrawItem>  drawItems;

    uint32_t totalVertices = 0;
    uint32_t totalIndices = 0;

    // Axis-aligned bounds of the whole scene, in world space. Used to place
    // the camera sensibly, and later as the root of the culling hierarchy.
    glm::vec3 boundsMin{ 0.0f };
    glm::vec3 boundsMax{ 0.0f };
};

// Loads `path` if it exists. Otherwise builds a grid of cubes — enough
// instances that draw-call cost becomes visible, which is the motivation for
// everything in the GPU-driven layer.
void loadModel(const VulkanContext& ctx, const std::string& path, Model& out);
void destroyModel(const VulkanContext& ctx, Model& model);
