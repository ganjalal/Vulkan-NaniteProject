// ---------------------------------------------------------------
// cull.comp.hlsl  —  INSTANCE culling, level one of the hierarchy
//
// Unchanged in logic from Layer 2: frustum test, occlusion test against the
// depth pyramid, two-pass with a persistent visibility buffer.
//
// What changed is the OUTPUT. It used to emit VkDrawIndexedIndirectCommand
// records, one per visible instance, and the draw read them directly. With
// mesh shaders there is no such command, and instances are no longer the
// unit of drawing anyway — meshlets are. So this pass now emits a compacted
// list of visible INSTANCE INDICES, and the meshlet pass walks it.
//
// THE COUNTER IS THE DISPATCH SIZE
// --------------------------------
// The atomic counter that compacts the list is stored directly in a
// VkDispatchIndirectCommand. Every instance that survives bumps groupCountX
// by one, and the meshlet pass is launched with vkCmdDispatchIndirect
// reading that exact field.
//
// So "how many workgroups should the next pass run" is answered by the same
// InterlockedAdd that does the compaction. No readback, no second pass to
// compute a size, and the CPU never learns the number.
// ---------------------------------------------------------------

#include "cull_common.hlsli"

[[vk::binding(0, 0)]] StructuredBuffer<InstanceData>    instances        : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint>          visibleInstances : register(u1);

// Two VkDispatchIndirectCommand records: [0] early, [1] late. Each is
// {groupCountX, 1, 1} at the start of the frame; x is what we increment.
[[vk::binding(2, 0)]] RWStructuredBuffer<uint3>         instanceDispatch : register(u2);

[[vk::binding(3, 0)]] RWStructuredBuffer<uint>          visibility       : register(u3);
[[vk::binding(4, 0)]] ConstantBuffer<CullData>          cull             : register(b4);
[[vk::binding(5, 0)]] Texture2D<float>                  depthPyramid     : register(t5);

struct PassPush { uint passIndex; };   // 0 = early, 1 = late
[[vk::push_constant]] PassPush pc;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= cull.instanceCount)
        return;

    float4 sphere = instances[i].boundingSphere;
    float3 center = sphere.xyz;
    float  radius = sphere.w;

    bool inFrustum = (cull.cullingEnabled == 0)
        ? true
        : insideFrustum(cull, center, radius);

    bool wasVisible = (cull.cullingEnabled == 0) ? true : (visibility[i] != 0);

    // ---- EARLY PASS ----
    if (pc.passIndex == 0)
    {
        if (inFrustum && wasVisible)
        {
            uint slot;
            InterlockedAdd(instanceDispatch[0].x, 1, slot);
            visibleInstances[slot] = i;
        }
        return;
    }

    // ---- LATE PASS ----
    bool occluded = false;
    if (cull.cullingEnabled != 0 && cull.occlusionEnabled != 0 && inFrustum)
    {
        occluded = isOccluded(cull, depthPyramid, center, radius);
    }

    bool nowVisible = inFrustum && !occluded;

    if (nowVisible && !wasVisible)
    {
        uint slot;
        InterlockedAdd(instanceDispatch[1].x, 1, slot);
        visibleInstances[cull.instanceCount + slot] = i;
    }

    visibility[i] = nowVisible ? 1u : 0u;
}
