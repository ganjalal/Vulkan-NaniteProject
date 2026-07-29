#pragma once

// ---------------------------------------------------------------
// model.h
//
// glTF loading via cgltf, a procedurally generated sphere grid as a fallback,
// and the meshlet build that Layer 3 runs over both.
//
// THE LAYOUT IS THE POINT. Every primitive from every mesh is flattened into
// ONE vertex buffer, and every placement becomes one entry in a flat
// instance array. There is no hierarchy left at runtime and nothing is
// per-object on the CPU.
//
// WHAT CHANGED FOR MESHLETS
// -------------------------
// The index buffer is gone from the GPU. Indices are still built at load
// time — meshopt needs them to work out which triangles share vertices — but
// nothing reads them at runtime. A mesh shader pipeline has no input
// assembler to feed, so an index buffer has nothing to bind to.
//
// In its place: three arrays that together describe every cluster.
//
//   meshlets          one record per cluster: ranges + bounds + normal cone
//   meshletVertices   meshlet-local vertex index -> global vertex index
//   meshletTriangles  three indices per triangle, meshlet-LOCAL (0..63)
//
// That indirection is what makes the format compact. A cluster's triangles
// address at most 64 vertices, so each index fits in a byte; the remap table
// turns those bytes back into global indices. The whole thing is roughly one
// byte per index regardless of how many vertices the mesh has.
// ---------------------------------------------------------------

#include "vk_resources.h"

// One drawable range inside the shared buffers.
struct Primitive {
    uint32_t  firstIndex = 0;
    uint32_t  indexCount = 0;
    int32_t   vertexOffset = 0;
    uint32_t  vertexCount = 0;       // needed by meshopt, which works on a
                                     // primitive's vertex range in isolation
    uint32_t  meshletOffset = 0;     // into Model::meshlets
    uint32_t  meshletCount = 0;

    glm::vec3 localCenter{ 0.0f };   // object-space bounding sphere,
    float     localRadius = 0.0f;    // transformed per instance at load
};

struct Model {
    // Read by the MESH shader as a StructuredBuffer, not by a vertex input
    // binding. That is why it now needs STORAGE_BUFFER usage.
    Buffer vertexBuffer;

    Buffer instanceBuffer;

    // The meshlet description, uploaded once and never touched again.
    Buffer meshletBuffer;
    Buffer meshletVertexBuffer;
    Buffer meshletTriangleBuffer;

    std::vector<Primitive>    primitives;
    std::vector<InstanceData> instances;

    // CPU copies, kept for uploading and for the load-time report.
    std::vector<Meshlet>  meshlets;
    std::vector<uint32_t> meshletVertices;
    std::vector<uint32_t> meshletTriangles;

    uint32_t totalVertices = 0;
    uint32_t totalIndices = 0;
    uint32_t instanceCount = 0;

    // The largest meshlet count any single instance has. Used to size the
    // meshlet entry list for the worst case, since the culling pass cannot
    // grow a buffer.
    uint32_t maxMeshletsPerInstance = 0;

    // World-space bounds of the whole scene.
    glm::vec3 boundsMin{ 0.0f };
    glm::vec3 boundsMax{ 0.0f };
};

// Loads `path` if it exists; otherwise builds a grid of procedural spheres.
void loadModel(const VulkanContext& ctx, const std::string& path, Model& out);
void destroyModel(const VulkanContext& ctx, Model& model);
