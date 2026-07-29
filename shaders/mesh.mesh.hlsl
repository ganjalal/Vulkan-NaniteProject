// ---------------------------------------------------------------
// mesh.mesh.hlsl
//
// This replaces the vertex shader. Not augments — replaces. A mesh shader
// pipeline has no vertex input stage, no index buffer, and no input
// assembler at all.
//
// WHAT CHANGED, CONCEPTUALLY
// --------------------------
// A vertex shader is a function the hardware calls once per vertex, on
// vertices the input assembler fetched for it. You do not choose which
// vertices, or how many, or how they connect.
//
// A mesh shader is a compute shader that HAPPENS TO OUTPUT GEOMETRY. One
// workgroup runs, reads whatever it likes from whatever buffers it likes,
// and writes a small vertex array and a small index array. The hardware
// rasterises what it wrote.
//
// So the fixed-function fetch path is gone, and with it the reason the CPU
// had to describe vertex formats, strides and index types up front. What
// replaces it is a buffer read you write yourself — which is why the
// meshlet's vertex indices can live in a completely different layout from
// anything a VkVertexInputAttributeDescription could have described.
//
// ONE WORKGROUP = ONE MESHLET. That is the whole mapping.
// ---------------------------------------------------------------

#define MESHLET_MAX_VERTICES  64
#define MESHLET_MAX_TRIANGLES 124
#define MESH_WORKGROUP_SIZE   64

// SCALARS ONLY, AND THAT IS NOT A STYLE CHOICE.
//
// The C++ Vertex is 32 bytes, tightly packed: pos at 0, normal at 12,
// texCoord at 24. Declared here with float3 members it would be FORTY-EIGHT,
// because a float3 may not straddle a 16-byte boundary, so HLSL pads after
// pos and again after normal. The shader would then read vertex i from byte
// 48*i while the data sits at 32*i, and every vertex after the first would
// be a blend of its neighbours.
//
// The failure looks like geometry, not like a layout bug: every vertex of a
// unit sphere is within half a unit of the origin, so a scrambled read still
// lands on the sphere. You get sphere-shaped clouds of wrongly connected
// triangles.
//
// Scalars pack identically under std140, std430, DirectX packing and scalar
// layout, so this declaration cannot disagree with the C++ one whatever rules
// the compiler picks.
//
// This is the exact safety the vertex input stage used to provide. A
// VkVertexInputBindingDescription states the stride outright; a mesh shader
// infers it, and nothing cross-checks the two.
struct Vertex
{
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
};

float3 vertexPosition(Vertex v) { return float3(v.px, v.py, v.pz); }
float3 vertexNormal(Vertex v)   { return float3(v.nx, v.ny, v.nz); }
float2 vertexUV(Vertex v)       { return float2(v.u, v.v); }

struct InstanceData
{
    float4x4 transform;
    float4   boundingSphere;
    uint     meshletOffset;
    uint     meshletCount;
    float    maxScale;
    uint     pad0;
};

struct Meshlet
{
    uint   vertexOffset;
    uint   triangleOffset;
    uint   vertexCount;
    uint   triangleCount;
    float4 boundingSphere;
    float4 coneApex;
    float4 coneAxisCutoff;
};

struct MeshletEntry
{
    uint instanceIndex;
    uint meshletIndex;
};

struct UBO
{
    float4x4 view;
    float4x4 proj;
};

[[vk::binding(0, 0)]] ConstantBuffer<UBO>                 ubo              : register(b0);
[[vk::binding(2, 0)]] StructuredBuffer<InstanceData>      instances        : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<Vertex>            vertices         : register(t3);
[[vk::binding(4, 0)]] StructuredBuffer<Meshlet>           meshlets         : register(t4);
[[vk::binding(5, 0)]] StructuredBuffer<uint>              meshletVertices  : register(t5);
[[vk::binding(6, 0)]] StructuredBuffer<uint>              meshletTriangles : register(t6);
[[vk::binding(7, 0)]] StructuredBuffer<MeshletEntry>      meshletEntries   : register(t7);

// Declared identically in mesh.frag.hlsl. Both stages share one push
// constant range, so both must agree on the layout even though the mesh
// stage only reads the first field.
struct MeshPush
{
    uint entryBase;
    uint showMeshlets;
};
[[vk::push_constant]] MeshPush pc;

struct VertexOut
{
    float4 position     : SV_Position;
    float3 normal       : NORMAL0;
    float2 texCoord     : TEXCOORD0;
    float3 meshletColor : COLOR0;
};

// A cheap hash to give each meshlet its own colour. Purely a debug aid, and
// the fastest way to confirm that clustering actually happened — a correct
// build looks like a mosaic of small patches, a broken one like one flat
// colour per object.
float3 meshletTint(uint index)
{
    uint h = index;
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;

    return float3(
        ((h >>  0) & 255) / 255.0,
        ((h >>  8) & 255) / 255.0,
        ((h >> 16) & 255) / 255.0) * 0.6 + 0.4;
}

[outputtopology("triangle")]
[numthreads(MESH_WORKGROUP_SIZE, 1, 1)]
void main(
    uint groupId    : SV_GroupID,
    uint groupIndex : SV_GroupThreadID,
    out vertices VertexOut verts[MESHLET_MAX_VERTICES],
    out indices  uint3     tris[MESHLET_MAX_TRIANGLES])
{
    // The culling pass produced a flat list of surviving meshlets and set
    // this draw's workgroup count to its length. So the workgroup id IS the
    // index into that list — no draw id, no instance id, no fixed function
    // anywhere in the chain.
    MeshletEntry entry = meshletEntries[pc.entryBase + groupId];

    InstanceData inst = instances[entry.instanceIndex];
    Meshlet      ml   = meshlets[entry.meshletIndex];

    // MUST come before any write to verts[] or tris[], and must be called by
    // the whole workgroup with the same values. Everything written past
    // these counts is discarded; everything below them and left unwritten is
    // undefined. This single call is the most common source of "my mesh
    // shader outputs garbage".
    SetMeshOutputCounts(ml.vertexCount, ml.triangleCount);

    // ---- vertices: one per thread ----
    if (groupIndex < ml.vertexCount)
    {
        // Two indirections, and this is the point of the whole format:
        // meshletVertices remaps a meshlet-local index (0..63) to a global
        // vertex index. That remap is what lets 372 bytes of triangle data
        // address a mesh with millions of vertices using one byte per index.
        uint globalVertex = meshletVertices[ml.vertexOffset + groupIndex];
        Vertex v = vertices[globalVertex];

        float4 world = mul(inst.transform, float4(vertexPosition(v), 1.0));

        VertexOut o;
        o.position = mul(ubo.proj, mul(ubo.view, world));
        o.normal = normalize(mul((float3x3)inst.transform, vertexNormal(v)));
        o.texCoord = vertexUV(v);
        o.meshletColor = meshletTint(entry.meshletIndex);

        verts[groupIndex] = o;
    }

    // ---- triangles: up to two per thread ----
    //
    // 124 triangles across 64 threads means the second iteration only has 60
    // threads doing useful work. Declaring 124 threads instead would waste
    // more than it saves, because the vertex half would then idle 60 lanes.
    for (uint t = groupIndex; t < ml.triangleCount; t += MESH_WORKGROUP_SIZE)
    {
        uint base = ml.triangleOffset + t * 3;

        // These indices are meshlet-LOCAL: they index verts[], not the
        // global vertex buffer. That is why they fit in a byte on the CPU
        // side, and why the remap above exists.
        tris[t] = uint3(
            meshletTriangles[base + 0],
            meshletTriangles[base + 1],
            meshletTriangles[base + 2]);
    }
}
