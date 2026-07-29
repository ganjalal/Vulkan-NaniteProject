// ---------------------------------------------------------------
// meshlet_cull.comp.hlsl  —  MESHLET culling, level two of the hierarchy
//
// ONE WORKGROUP PER VISIBLE INSTANCE. Launched by vkCmdDispatchIndirect
// with a group count the instance pass computed, so instances that failed
// the frustum or occlusion test cost exactly nothing here. That is what
// makes a two-level hierarchy worth having: without it this pass would run
// instanceCount * meshletCount threads every frame regardless of what is on
// screen.
//
// Each workgroup strides through its instance's meshlets 64 at a time, so
// meshes with wildly different meshlet counts all work with no padding and
// no wasted lanes beyond the last partial stride.
//
// THREE TESTS, CHEAPEST FIRST
// ---------------------------
//   frustum   - is the cluster on screen at all
//   cone      - is every triangle in it facing away from the camera
//   occlusion - is something already drawn in front of all of it
//
// The cone test is the one that is new at this level and impossible at the
// instance level: a whole object is almost never entirely backfacing, but
// roughly half the clusters of any closed object always are.
// ---------------------------------------------------------------

#include "cull_common.hlsli"

[[vk::binding(0, 0)]] StructuredBuffer<InstanceData>    instances        : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint>            visibleInstances : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<Meshlet>         meshlets         : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<MeshletEntry>  meshletEntries   : register(u3);

// Two VkDrawMeshTasksIndirectCommandEXT records: [0] early, [1] late.
// Same trick as the instance pass — the atomic counter IS the draw size.
[[vk::binding(4, 0)]] RWStructuredBuffer<uint3>         meshDraw         : register(u4);

[[vk::binding(5, 0)]] ConstantBuffer<CullData>          cull             : register(b5);
[[vk::binding(6, 0)]] Texture2D<float>                  depthPyramid     : register(t6);

struct PassPush { uint passIndex; };
[[vk::push_constant]] PassPush pc;

// meshopt's cone test, transformed to world space.
//
// The cone is stored in object space as an apex and an axis: every triangle
// normal in the cluster lies within cone_cutoff = cos(half angle) of that
// axis. If the direction from the apex to the camera is OUTSIDE that cone,
// every triangle in the cluster faces away and none of them will survive
// backface culling in the rasteriser.
//
// The axis is rotated by transforming two points rather than by extracting
// a rotation matrix — one extra multiply, and it cannot get the row/column
// convention wrong the way a hand-built float3x3 can.
bool isBackfacing(CullData cull, InstanceData inst, Meshlet ml)
{
    float3 apexWorld = mul(inst.transform, float4(ml.coneApex.xyz, 1.0)).xyz;
    float3 tipWorld  = mul(inst.transform,
        float4(ml.coneApex.xyz + ml.coneAxisCutoff.xyz, 1.0)).xyz;

    float3 axisWorld = normalize(tipWorld - apexWorld);
    float3 toCamera  = normalize(apexWorld - cull.cameraPos.xyz);

    // meshopt sets cone_cutoff to 1 when the cluster's normals are too
    // spread out for a cone to mean anything, which makes this test almost
    // never fire. Degenerate cases fail safe by construction.
    return dot(toCamera, axisWorld) >= ml.coneAxisCutoff.w;
}

[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThread : SV_GroupThreadID)
{
    // Which visible instance this workgroup is responsible for. The early
    // pass's list starts at 0, the late pass's at instanceCount.
    uint listBase = pc.passIndex * cull.instanceCount;
    uint instanceIndex = visibleInstances[listBase + groupId.x];

    InstanceData inst = instances[instanceIndex];

    uint entryBase = pc.passIndex * cull.maxEntries;

    for (uint m = groupThread.x; m < inst.meshletCount; m += 64)
    {
        uint meshletIndex = inst.meshletOffset + m;
        Meshlet ml = meshlets[meshletIndex];

        // Object space to world space. maxScale comes precomputed from the
        // CPU because pulling a scale out of a matrix in HLSL depends on a
        // row/column convention that is easy to get silently wrong.
        float3 centerWorld = mul(inst.transform, float4(ml.boundingSphere.xyz, 1.0)).xyz;
        float  radiusWorld = ml.boundingSphere.w * inst.maxScale;

        if (cull.cullingEnabled != 0)
        {
            if (!insideFrustum(cull, centerWorld, radiusWorld))
                continue;

            if (cull.coneCullEnabled != 0 && isBackfacing(cull, inst, ml))
                continue;

            if (cull.occlusionEnabled != 0 &&
                isOccluded(cull, depthPyramid, centerWorld, radiusWorld))
                continue;
        }

        uint slot;
        InterlockedAdd(meshDraw[pc.passIndex].x, 1, slot);

        // Overflow guard. The entry list is sized for every meshlet of every
        // instance, so this cannot trip with correct sizing — but an indirect
        // draw whose group count exceeds the buffer would read garbage
        // geometry rather than fail cleanly, and that is a bad way to find
        // out about an off-by-one.
        if (slot < cull.maxEntries)
        {
            MeshletEntry e;
            e.instanceIndex = instanceIndex;
            e.meshletIndex = meshletIndex;
            meshletEntries[entryBase + slot] = e;
        }
    }
}
