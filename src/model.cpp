#include "model.h"

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#include <iostream>

// ---------------------------------------------------------------
// Procedural fallback
// ---------------------------------------------------------------

// A unit cube with per-face normals. Faces can't share vertices: a corner
// belongs to three faces with three different normals, so it needs three
// vertices. 24 vertices, not 8 — the same reason a hard-edged mesh always
// costs more than its silhouette suggests.
static void appendCube(std::vector<Vertex>& verts, std::vector<uint32_t>& inds) {
    const uint32_t base = (uint32_t)verts.size();

    struct Face { glm::vec3 normal, a, b, c, d; };
    const Face faces[6] = {
        // +X
        {{ 1, 0, 0}, { .5f,-.5f, .5f}, { .5f,-.5f,-.5f}, { .5f, .5f,-.5f}, { .5f, .5f, .5f}},
        // -X
        {{-1, 0, 0}, {-.5f,-.5f,-.5f}, {-.5f,-.5f, .5f}, {-.5f, .5f, .5f}, {-.5f, .5f,-.5f}},
        // +Y
        {{ 0, 1, 0}, {-.5f, .5f, .5f}, { .5f, .5f, .5f}, { .5f, .5f,-.5f}, {-.5f, .5f,-.5f}},
        // -Y
        {{ 0,-1, 0}, {-.5f,-.5f,-.5f}, { .5f,-.5f,-.5f}, { .5f,-.5f, .5f}, {-.5f,-.5f, .5f}},
        // +Z
        {{ 0, 0, 1}, {-.5f,-.5f, .5f}, { .5f,-.5f, .5f}, { .5f, .5f, .5f}, {-.5f, .5f, .5f}},
        // -Z
        {{ 0, 0,-1}, { .5f,-.5f,-.5f}, {-.5f,-.5f,-.5f}, {-.5f, .5f,-.5f}, { .5f, .5f,-.5f}},
    };

    for (const Face& f : faces) {
        uint32_t v = (uint32_t)verts.size() - base;
        verts.push_back({ f.a, f.normal, {0.0f, 0.0f} });
        verts.push_back({ f.b, f.normal, {1.0f, 0.0f} });
        verts.push_back({ f.c, f.normal, {1.0f, 1.0f} });
        verts.push_back({ f.d, f.normal, {0.0f, 1.0f} });

        inds.push_back(v + 0); inds.push_back(v + 1); inds.push_back(v + 2);
        inds.push_back(v + 2); inds.push_back(v + 3); inds.push_back(v + 0);
    }
}

static void buildFallbackScene(Model& out,
    std::vector<Vertex>& verts, std::vector<uint32_t>& inds)
{
    appendCube(verts, inds);

    Primitive prim{};
    prim.firstIndex = 0;
    prim.indexCount = (uint32_t)inds.size();
    prim.vertexOffset = 0;
    out.primitives.push_back(prim);

    // 12 x 12 x 6 = 864 instances of one cube. One primitive, many draws —
    // exactly the shape instancing and GPU culling are built to collapse.
    const int nx = 12, ny = 6, nz = 12;
    const float spacing = 2.2f;

    for (int x = 0; x < nx; x++) {
        for (int y = 0; y < ny; y++) {
            for (int z = 0; z < nz; z++) {
                glm::vec3 pos(
                    (x - nx * 0.5f) * spacing,
                    (y - ny * 0.5f) * spacing,
                    (z - nz * 0.5f) * spacing);

                // Vary rotation and scale so the grid reads as depth rather
                // than as a flat pattern.
                float t = float(x * 7 + y * 13 + z * 23);
                float scale = 0.6f + 0.35f * std::sin(t * 0.37f);

                glm::mat4 m(1.0f);
                m = glm::translate(m, pos);
                m = glm::rotate(m, t * 0.21f, glm::vec3(0.3f, 1.0f, 0.15f));
                m = glm::scale(m, glm::vec3(scale));

                out.drawItems.push_back({ 0, m });
            }
        }
    }

    float halfX = nx * 0.5f * spacing;
    float halfY = ny * 0.5f * spacing;
    float halfZ = nz * 0.5f * spacing;
    out.boundsMin = { -halfX, -halfY, -halfZ };
    out.boundsMax = { halfX,  halfY,  halfZ };

    std::cout << "  procedural scene: " << out.drawItems.size()
        << " cube instances\n";
}

// ---------------------------------------------------------------
// glTF
// ---------------------------------------------------------------

// cgltf hands back a node's local transform either as a matrix or as
// TRS components; this collapses both to a matrix.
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
// CPU-side authoring convenience; the GPU only ever wants final matrices,
// so it gets flattened here and never referenced again.
static void collectNodes(const cgltf_node* node, const glm::mat4& parent,
    const std::vector<std::vector<uint32_t>>& meshPrimitives,
    const cgltf_data* data, Model& out)
{
    glm::mat4 world = parent * localTransform(node);

    if (node->mesh) {
        size_t meshIndex = (size_t)(node->mesh - data->meshes);
        for (uint32_t primIndex : meshPrimitives[meshIndex]) {
            out.drawItems.push_back({ primIndex, world });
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

    // meshPrimitives[meshIndex] -> indices into out.primitives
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
            // the whole trick that makes one shared buffer workable.
            out_prim.vertexOffset = (int32_t)verts.size();

            for (cgltf_size v = 0; v < posAcc->count; v++) {
                Vertex vert{};

                // cgltf_accessor_read_float handles strides, component types,
                // and normalisation. Walking the buffer views by hand is
                // where most glTF loaders quietly go wrong.
                cgltf_accessor_read_float(posAcc, v, &vert.pos.x, 3);

                if (nrmAcc) cgltf_accessor_read_float(nrmAcc, v, &vert.normal.x, 3);
                else        vert.normal = glm::vec3(0.0f, 1.0f, 0.0f);

                if (uvAcc)  cgltf_accessor_read_float(uvAcc, v, &vert.texCoord.x, 2);

                verts.push_back(vert);
            }

            for (cgltf_size i = 0; i < prim.indices->count; i++) {
                inds.push_back((uint32_t)cgltf_accessor_read_index(prim.indices, i));
            }

            meshPrimitives[m].push_back((uint32_t)out.primitives.size());
            out.primitives.push_back(out_prim);
        }
    }

    // Prefer the default scene; fall back to every root node.
    const cgltf_scene* scene = data->scene ? data->scene
        : (data->scenes_count ? &data->scenes[0] : nullptr);

    if (scene) {
        for (cgltf_size i = 0; i < scene->nodes_count; i++) {
            collectNodes(scene->nodes[i], glm::mat4(1.0f), meshPrimitives, data, out);
        }
    }

    cgltf_free(data);

    if (out.primitives.empty() || out.drawItems.empty()) return false;

    // World-space bounds, for camera placement.
    out.boundsMin = glm::vec3(1e30f);
    out.boundsMax = glm::vec3(-1e30f);

    for (const DrawItem& item : out.drawItems) {
        const Primitive& pr = out.primitives[item.primitive];
        for (uint32_t i = 0; i < pr.indexCount; i++) {
            uint32_t vi = inds[pr.firstIndex + i] + (uint32_t)pr.vertexOffset;
            glm::vec3 wp = glm::vec3(item.transform * glm::vec4(verts[vi].pos, 1.0f));
            out.boundsMin = glm::min(out.boundsMin, wp);
            out.boundsMax = glm::max(out.boundsMax, wp);
        }
    }

    std::cout << "  " << out.primitives.size() << " primitives, "
        << out.drawItems.size() << " draw items\n";
    return true;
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

    // UINT32 indices, not UINT16. A real scene passes 65535 vertices almost
    // immediately, and the memory saved is not worth the cliff.
    createDeviceLocalBuffer(ctx, verts.data(), sizeof(Vertex) * verts.size(),
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, out.vertexBuffer);

    createDeviceLocalBuffer(ctx, inds.data(), sizeof(uint32_t) * inds.size(),
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT, out.indexBuffer);

    std::cout << "  " << out.totalVertices << " vertices, "
        << out.totalIndices << " indices ("
        << (sizeof(Vertex) * verts.size() + sizeof(uint32_t) * inds.size()) / 1024
        << " KB in VRAM)\n";
}

void destroyModel(const VulkanContext& ctx, Model& model) {
    destroyBuffer(ctx, model.indexBuffer);
    destroyBuffer(ctx, model.vertexBuffer);
    model = {};
}
