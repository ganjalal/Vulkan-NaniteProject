#include "model.h"

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#include <meshoptimizer.h>

#include <algorithm>
#include <iostream>

// ---------------------------------------------------------------
// Scene size
//
// THE SCENE CHANGED FOR LAYER 3, and it had to.
//
// A cube is twelve triangles. meshopt_buildMeshlets puts all twelve in one
// meshlet, so meshlet culling on a cube grid is a no-op with extra steps —
// every test either keeps the whole object or discards it, exactly as
// instance culling already did. Clustering only means something once a
// single object has hundreds of clusters.
//
// So: spheres. 48 x 24 segments is 2,304 triangles each, which meshopt
// splits into roughly forty clusters. 12 x 6 x 12 = 864 instances gives
// about 2 million triangles and up to ~35,000 clusters — enough that
// per-cluster culling changes the numbers, and comfortably under the 65,535
// workgroup count that the Vulkan spec GUARANTEES for a mesh shader draw
// (NVIDIA offers far more, but writing to the guarantee is the difference
// between a portfolio piece and a thing that runs on your laptop).
//
// The Layer 1 and 2 numbers were measured on 32,000 cubes. Those are not
// comparable to these, and pretending otherwise would be the easiest way to
// produce a misleading benchmark.
// ---------------------------------------------------------------
static constexpr int GRID_X = 12;
static constexpr int GRID_Y = 6;
static constexpr int GRID_Z = 12;
// 2.6 left the grid about 85% empty air, and you could see the back rows
// straight through the gaps — which made occlusion culling look useless when
// it was simply being handed a scene with nothing to occlude. Sphere
// diameters run from 0.35 to 1.05, so 1.15 packs them nearly touching
// without letting any two intersect.
static constexpr float GRID_SPACING = 1.15f;

static constexpr int SPHERE_SEGMENTS_U = 48;
static constexpr int SPHERE_SEGMENTS_V = 24;

// ---------------------------------------------------------------
// Procedural fallback
// ---------------------------------------------------------------

// A UV sphere of radius 0.5, with smooth per-vertex normals.
//
// Unlike the cube this replaced, vertices ARE shared between faces — a
// sphere's normal at a point is the same for every triangle touching it. That
// sharing is what gives meshopt something to optimise: a cluster of 124
// triangles here touches far fewer than 372 distinct vertices, which is
// exactly the property the 64-vertex meshlet limit is built around.
static void appendSphere(std::vector<Vertex>& verts, std::vector<uint32_t>& inds,
    int segU, int segV)
{
    const uint32_t base = (uint32_t)verts.size();
    const float PI = 3.14159265359f;

    for (int v = 0; v <= segV; v++) {
        float phi = PI * float(v) / float(segV);          // 0 at +Y, PI at -Y

        for (int u = 0; u <= segU; u++) {
            float theta = 2.0f * PI * float(u) / float(segU);

            glm::vec3 n(
                std::sin(phi) * std::cos(theta),
                std::cos(phi),
                std::sin(phi) * std::sin(theta));

            Vertex vert{};
            vert.pos = n * 0.5f;
            vert.normal = n;
            vert.texCoord = glm::vec2(float(u) / float(segU), float(v) / float(segV));

            verts.push_back(vert);
        }
    }

    // Winding is counter-clockwise seen from OUTSIDE, matching the
    // pipeline's frontFace = COUNTER_CLOCKWISE. Get this backwards and the
    // sphere renders inside-out: you see the far surface through the near
    // one, which reads as a depth bug rather than a winding one.
    for (int v = 0; v < segV; v++) {
        for (int u = 0; u < segU; u++) {
            uint32_t a = base + uint32_t(v * (segU + 1) + u);
            uint32_t b = a + 1;
            uint32_t c = a + uint32_t(segU + 1);
            uint32_t d = c + 1;

            inds.push_back(a); inds.push_back(b); inds.push_back(c);
            inds.push_back(b); inds.push_back(d); inds.push_back(c);
        }
    }
}

// The largest scale factor any axis is stretched by. A bounding sphere has
// to grow by the WORST axis, or a non-uniformly scaled object gets culled
// while part of it is still on screen — a bug that only shows at the frame
// edges and is miserable to track down.
static float maxScaleOf(const glm::mat4& m) {
    float sx = glm::length(glm::vec3(m[0]));
    float sy = glm::length(glm::vec3(m[1]));
    float sz = glm::length(glm::vec3(m[2]));
    return std::max(sx, std::max(sy, sz));
}

static void buildFallbackScene(Model& out,
    std::vector<Vertex>& verts, std::vector<uint32_t>& inds)
{
    appendSphere(verts, inds, SPHERE_SEGMENTS_U, SPHERE_SEGMENTS_V);

    Primitive prim{};
    prim.firstIndex = 0;
    prim.indexCount = (uint32_t)inds.size();
    prim.vertexOffset = 0;
    prim.vertexCount = (uint32_t)verts.size();
    prim.localCenter = glm::vec3(0.0f);
    prim.localRadius = 0.5f;
    out.primitives.push_back(prim);

    for (int x = 0; x < GRID_X; x++) {
        for (int y = 0; y < GRID_Y; y++) {
            for (int z = 0; z < GRID_Z; z++) {
                glm::vec3 pos(
                    (x - GRID_X * 0.5f) * GRID_SPACING,
                    (y - GRID_Y * 0.5f) * GRID_SPACING,
                    (z - GRID_Z * 0.5f) * GRID_SPACING);

                float t = float(x * 7 + y * 13 + z * 23);
                float scale = 0.7f + 0.35f * std::sin(t * 0.37f);

                glm::mat4 m(1.0f);
                m = glm::translate(m, pos);
                m = glm::rotate(m, t * 0.21f, glm::vec3(0.3f, 1.0f, 0.15f));
                m = glm::scale(m, glm::vec3(scale));

                InstanceData inst{};
                inst.transform = m;
                inst.boundingSphere = glm::vec4(pos, prim.localRadius * scale);
                inst.maxScale = scale;
                // meshletOffset / meshletCount are filled in after the
                // meshlet build, which has not run yet.
                out.instances.push_back(inst);
            }
        }
    }

    float halfX = GRID_X * 0.5f * GRID_SPACING;
    float halfY = GRID_Y * 0.5f * GRID_SPACING;
    float halfZ = GRID_Z * 0.5f * GRID_SPACING;
    out.boundsMin = { -halfX, -halfY, -halfZ };
    out.boundsMax = { halfX,  halfY,  halfZ };

    std::cout << "  procedural grid: " << GRID_X << " x " << GRID_Y
        << " x " << GRID_Z << " = " << out.instances.size() << " spheres\n";
}

// ---------------------------------------------------------------
// glTF
// ---------------------------------------------------------------

static glm::mat4 localTransform(const cgltf_node* node) {
    if (node->has_matrix) {
        glm::mat4 m;
        memcpy(&m[0][0], node->matrix, sizeof(float) * 16);
        return m;
    }

    glm::mat4 t(1.0f);

    if (node->has_translation) {
        t = glm::translate(t, glm::vec3(node->translation[0],
            node->translation[1], node->translation[2]));
    }
    if (node->has_rotation) {
        // glTF quaternions are (x, y, z, w); glm::quat is (w, x, y, z).
        // Get this backwards and models load tumbled, which looks like a
        // coordinate-system bug rather than an argument-order one.
        glm::quat q(node->rotation[3], node->rotation[0],
            node->rotation[1], node->rotation[2]);
        t = t * glm::mat4_cast(q);
    }
    if (node->has_scale) {
        t = glm::scale(t, glm::vec3(node->scale[0], node->scale[1], node->scale[2]));
    }

    return t;
}

// Walks the node tree, accumulating world transforms. The hierarchy is a
// CPU-side authoring convenience; the GPU only wants final matrices, so it
// gets flattened here and never referenced again.
static void collectNodes(const cgltf_node* node, const glm::mat4& parent,
    const std::vector<std::vector<uint32_t>>& meshPrimitives,
    const cgltf_data* data, Model& out)
{
    glm::mat4 world = parent * localTransform(node);

    if (node->mesh) {
        size_t meshIndex = (size_t)(node->mesh - data->meshes);
        for (uint32_t primIndex : meshPrimitives[meshIndex]) {
            const Primitive& prim = out.primitives[primIndex];

            InstanceData inst{};
            inst.transform = world;

            glm::vec3 worldCenter = glm::vec3(world * glm::vec4(prim.localCenter, 1.0f));
            float scale = maxScaleOf(world);

            inst.boundingSphere = glm::vec4(worldCenter, prim.localRadius * scale);
            inst.maxScale = scale;

            // Which primitive this instance draws. Recorded as an index for
            // now; the meshlet ranges are copied in after the meshlet build.
            inst.meshletOffset = primIndex;
            inst.meshletCount = 0;

            out.instances.push_back(inst);
        }
    }

    for (cgltf_size i = 0; i < node->children_count; i++) {
        collectNodes(node->children[i], world, meshPrimitives, data, out);
    }
}

static bool loadGltf(const std::string& path, Model& out,
    std::vector<Vertex>& verts, std::vector<uint32_t>& inds)
{
    cgltf_options options{};
    cgltf_data* data = nullptr;

    if (cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success) {
        return false;
    }

    // Parsing reads the JSON only. This pulls in the .bin payloads and any
    // base64 data URIs — forget it and every accessor reads garbage.
    if (cgltf_load_buffers(&options, data, path.c_str()) != cgltf_result_success) {
        cgltf_free(data);
        return false;
    }

    cgltf_validate(data);

    std::vector<std::vector<uint32_t>> meshPrimitives(data->meshes_count);

    for (cgltf_size m = 0; m < data->meshes_count; m++) {
        const cgltf_mesh& mesh = data->meshes[m];

        for (cgltf_size p = 0; p < mesh.primitives_count; p++) {
            const cgltf_primitive& prim = mesh.primitives[p];

            if (prim.type != cgltf_primitive_type_triangles) continue;
            if (!prim.indices) continue;

            const cgltf_accessor* posAcc = nullptr;
            const cgltf_accessor* nrmAcc = nullptr;
            const cgltf_accessor* uvAcc = nullptr;

            for (cgltf_size a = 0; a < prim.attributes_count; a++) {
                const cgltf_attribute& attr = prim.attributes[a];
                if (attr.type == cgltf_attribute_type_position) posAcc = attr.data;
                else if (attr.type == cgltf_attribute_type_normal)   nrmAcc = attr.data;
                else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 0) uvAcc = attr.data;
            }

            if (!posAcc) continue;

            Primitive out_prim{};
            out_prim.firstIndex = (uint32_t)inds.size();
            out_prim.indexCount = (uint32_t)prim.indices->count;

            // vertexOffset is added to every index by vkCmdDrawIndexed, so
            // indices stay primitive-local and never need rewriting. This is
            // the trick that makes one shared buffer workable.
            out_prim.vertexOffset = (int32_t)verts.size();
            out_prim.vertexCount = (uint32_t)posAcc->count;

            glm::vec3 pmin(1e30f), pmax(-1e30f);

            for (cgltf_size v = 0; v < posAcc->count; v++) {
                Vertex vert{};

                // cgltf_accessor_read_float handles strides, component types
                // and normalisation. Walking buffer views by hand is where
                // most glTF loaders quietly go wrong.
                cgltf_accessor_read_float(posAcc, v, &vert.pos.x, 3);

                if (nrmAcc) cgltf_accessor_read_float(nrmAcc, v, &vert.normal.x, 3);
                else        vert.normal = glm::vec3(0.0f, 1.0f, 0.0f);

                if (uvAcc)  cgltf_accessor_read_float(uvAcc, v, &vert.texCoord.x, 2);

                pmin = glm::min(pmin, vert.pos);
                pmax = glm::max(pmax, vert.pos);

                verts.push_back(vert);
            }

            // Bounding sphere from the AABB. Not the tightest possible fit —
            // Ritter's or Welzl's algorithm would do better — but it is
            // conservative, which is the only property culling actually
            // requires. A too-large sphere costs a few false positives; a
            // too-small one makes geometry pop out of existence.
            out_prim.localCenter = (pmin + pmax) * 0.5f;
            out_prim.localRadius = glm::length(pmax - out_prim.localCenter);

            for (cgltf_size i = 0; i < prim.indices->count; i++) {
                inds.push_back((uint32_t)cgltf_accessor_read_index(prim.indices, i));
            }

            meshPrimitives[m].push_back((uint32_t)out.primitives.size());
            out.primitives.push_back(out_prim);
        }
    }

    const cgltf_scene* scene = data->scene ? data->scene
        : (data->scenes_count ? &data->scenes[0] : nullptr);

    if (scene) {
        for (cgltf_size i = 0; i < scene->nodes_count; i++) {
            collectNodes(scene->nodes[i], glm::mat4(1.0f), meshPrimitives, data, out);
        }
    }

    cgltf_free(data);

    if (out.primitives.empty() || out.instances.empty()) return false;

    // Scene bounds straight from the instance spheres — far cheaper than
    // re-transforming every vertex, and conservative in the same way.
    out.boundsMin = glm::vec3(1e30f);
    out.boundsMax = glm::vec3(-1e30f);

    for (const InstanceData& inst : out.instances) {
        glm::vec3 c(inst.boundingSphere);
        float r = inst.boundingSphere.w;
        out.boundsMin = glm::min(out.boundsMin, c - r);
        out.boundsMax = glm::max(out.boundsMax, c + r);
    }

    std::cout << "  " << out.primitives.size() << " primitives, "
        << out.instances.size() << " instances\n";
    return true;
}

// ---------------------------------------------------------------
// Meshlets
// ---------------------------------------------------------------

// Splits every primitive into clusters of at most 64 vertices and 124
// triangles, and computes each cluster's bounding sphere and normal cone.
//
// This runs on the CPU, once, at load. In a shipping engine it would be an
// offline bake — the clusters never change, so recomputing them every launch
// is pure startup cost. Layer 4's LOD DAG makes that cost large enough that
// baking stops being optional.
static void buildMeshlets(Model& out,
    const std::vector<Vertex>& verts, const std::vector<uint32_t>& inds)
{
    for (Primitive& prim : out.primitives) {
        // meshopt cannot know how many clusters it will produce, so it asks
        // you to allocate for the worst case up front. The bound is exact
        // enough that this is not wasteful.
        size_t maxMeshlets = meshopt_buildMeshletsBound(
            prim.indexCount, MESHLET_MAX_VERTICES, MESHLET_MAX_TRIANGLES);

        std::vector<meshopt_Meshlet> local(maxMeshlets);
        std::vector<unsigned int>    localVertices(maxMeshlets * MESHLET_MAX_VERTICES);
        std::vector<unsigned char>   localTriangles(maxMeshlets * MESHLET_MAX_TRIANGLES * 3);

        // The vertex pointer is the START OF THIS PRIMITIVE, and the indices
        // are primitive-local, so everything meshopt returns is local too.
        // Adding prim.vertexOffset back happens below, once.
        const float* positions = &verts[prim.vertexOffset].pos.x;

        size_t count = meshopt_buildMeshlets(
            local.data(), localVertices.data(), localTriangles.data(),
            &inds[prim.firstIndex], prim.indexCount,
            positions, prim.vertexCount, sizeof(Vertex),
            MESHLET_MAX_VERTICES, MESHLET_MAX_TRIANGLES, MESHLET_CONE_WEIGHT);

        prim.meshletOffset = (uint32_t)out.meshlets.size();
        prim.meshletCount = (uint32_t)count;

        for (size_t i = 0; i < count; i++) {
            const meshopt_Meshlet& m = local[i];

            // Reorders the cluster's triangles and vertices for locality
            // within the mesh shader workgroup. Cheap, and it is the
            // difference between a meshlet that fits the hardware's vertex
            // reuse window and one that does not.
            meshopt_optimizeMeshlet(
                &localVertices[m.vertex_offset],
                &localTriangles[m.triangle_offset],
                m.triangle_count, m.vertex_count);

            meshopt_Bounds b = meshopt_computeMeshletBounds(
                &localVertices[m.vertex_offset],
                &localTriangles[m.triangle_offset],
                m.triangle_count,
                positions, prim.vertexCount, sizeof(Vertex));

            Meshlet ml{};
            ml.vertexOffset = (uint32_t)out.meshletVertices.size();
            ml.triangleOffset = (uint32_t)out.meshletTriangles.size();
            ml.vertexCount = m.vertex_count;
            ml.triangleCount = m.triangle_count;
            ml.boundingSphere = glm::vec4(b.center[0], b.center[1], b.center[2], b.radius);
            ml.coneApex = glm::vec4(b.cone_apex[0], b.cone_apex[1], b.cone_apex[2], 0.0f);
            ml.coneAxisCutoff = glm::vec4(b.cone_axis[0], b.cone_axis[1], b.cone_axis[2],
                b.cone_cutoff);

            // Local vertex index -> global vertex index, resolved once here
            // so the mesh shader never has to know about primitives.
            for (uint32_t j = 0; j < m.vertex_count; j++) {
                out.meshletVertices.push_back(
                    (uint32_t)prim.vertexOffset + localVertices[m.vertex_offset + j]);
            }

            // meshopt hands these back as BYTES, one per index, because they
            // only ever address the cluster's own 64 vertices. They are
            // widened to uint32 here purely so the shader can index them
            // without 8-bit storage extensions — three bytes of padding per
            // index, in exchange for not having to enable a feature and
            // unpack by hand. Worth revisiting if memory ever matters.
            for (uint32_t j = 0; j < m.triangle_count * 3; j++) {
                out.meshletTriangles.push_back(localTriangles[m.triangle_offset + j]);
            }

            out.meshlets.push_back(ml);
        }

        out.maxMeshletsPerInstance = std::max(out.maxMeshletsPerInstance, prim.meshletCount);
    }

    // Instances carried their primitive index in meshletOffset as a
    // placeholder. Now that the ranges exist, swap it for the real thing.
    for (InstanceData& inst : out.instances) {
        const Primitive& prim = out.primitives[inst.meshletOffset];
        inst.meshletOffset = prim.meshletOffset;
        inst.meshletCount = prim.meshletCount;
    }
}

// ---------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------

void loadModel(const VulkanContext& ctx, const std::string& path, Model& out) {
    std::vector<Vertex>   verts;
    std::vector<uint32_t> inds;

    std::cout << "\nModel: ";

    if (loadGltf(path, out, verts, inds)) {
        std::cout << "  loaded " << path << "\n";
    }
    else {
        std::cout << "no usable glTF at " << path << "\n";
        out = {};
        verts.clear();
        inds.clear();
        buildFallbackScene(out, verts, inds);
    }

    out.totalVertices = (uint32_t)verts.size();
    out.totalIndices = (uint32_t)inds.size();
    out.instanceCount = (uint32_t)out.instances.size();

    buildMeshlets(out, verts, inds);

    // STORAGE_BUFFER, not VERTEX_BUFFER. Nothing binds this as vertex input
    // any more — the mesh shader reads it as a StructuredBuffer, indexed by
    // whatever the meshlet remap table says.
    createDeviceLocalBuffer(ctx, verts.data(), sizeof(Vertex) * verts.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, out.vertexBuffer);

    // NOTE: no index buffer is uploaded. `inds` existed only so meshopt
    // could work out which triangles share vertices; the clusters carry
    // their own indices now.

    createDeviceLocalBuffer(ctx, out.instances.data(),
        sizeof(InstanceData) * out.instances.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, out.instanceBuffer);

    createDeviceLocalBuffer(ctx, out.meshlets.data(),
        sizeof(Meshlet) * out.meshlets.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, out.meshletBuffer);

    createDeviceLocalBuffer(ctx, out.meshletVertices.data(),
        sizeof(uint32_t) * out.meshletVertices.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, out.meshletVertexBuffer);

    createDeviceLocalBuffer(ctx, out.meshletTriangles.data(),
        sizeof(uint32_t) * out.meshletTriangles.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, out.meshletTriangleBuffer);

    size_t geometryBytes = sizeof(Vertex) * verts.size();
    size_t meshletBytes = sizeof(Meshlet) * out.meshlets.size()
        + sizeof(uint32_t) * out.meshletVertices.size()
        + sizeof(uint32_t) * out.meshletTriangles.size();
    size_t instanceBytes = sizeof(InstanceData) * out.instances.size();

    float avgTris = out.meshlets.empty() ? 0.0f
        : float(out.totalIndices / 3) / float(out.meshlets.size());

    std::cout << "  " << out.totalVertices << " vertices, "
        << out.totalIndices / 3 << " triangles, "
        << out.instanceCount << " instances\n";
    std::cout << "  meshlets: " << out.meshlets.size() << " total, "
        << out.maxMeshletsPerInstance << " per instance, "
        << avgTris << " triangles each on average\n";
    std::cout << "  VRAM: " << geometryBytes / 1024 << " KB vertices, "
        << meshletBytes / 1024 << " KB meshlet data, "
        << instanceBytes / 1024 << " KB instance data\n";
    std::cout << "  triangles if all drawn: "
        << (uint64_t)(out.totalIndices / 3) * out.instanceCount / 1000 << "k\n";
    std::cout << "  meshlets if all drawn: "
        << (uint64_t)out.maxMeshletsPerInstance * out.instanceCount << "\n";
}

void destroyModel(const VulkanContext& ctx, Model& model) {
    destroyBuffer(ctx, model.meshletTriangleBuffer);
    destroyBuffer(ctx, model.meshletVertexBuffer);
    destroyBuffer(ctx, model.meshletBuffer);
    destroyBuffer(ctx, model.instanceBuffer);
    destroyBuffer(ctx, model.vertexBuffer);
    model = {};
}
