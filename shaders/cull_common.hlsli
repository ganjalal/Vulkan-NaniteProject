// ---------------------------------------------------------------
// cull_common.hlsli
//
// The frustum and occlusion tests, shared by the instance culling pass and
// the meshlet culling pass.
//
// They are the SAME tests at two different scales. An instance's bounding
// sphere and a meshlet's bounding sphere are both just a sphere; neither
// test knows or cares what it is bounding. That is the whole reason the
// hierarchy works: cull coarsely with one, then finely with the other,
// reusing the code.
// ---------------------------------------------------------------

#ifndef CULL_COMMON_HLSLI
#define CULL_COMMON_HLSLI

struct CullData
{
    float4x4 viewProj;
    float4   frustumPlanes[6];
    float4   cameraPos;
    float2   pyramidSize;
    uint     pyramidMips;
    uint     instanceCount;
    uint     cullingEnabled;
    uint     occlusionEnabled;
    uint     coneCullEnabled;
    uint     maxEntries;
};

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

// Planes arrive normalised with inward-facing normals, so a point is inside
// when dot(n, p) + d >= 0, and a sphere is fully outside when that drops
// below -radius.
bool insideFrustum(CullData cull, float3 center, float radius)
{
    [unroll]
    for (int i = 0; i < 6; i++)
    {
        if (dot(cull.frustumPlanes[i].xyz, center) + cull.frustumPlanes[i].w < -radius)
            return false;
    }
    return true;
}

// Projects a world-space sphere's AABB to a screen UV rectangle and reports
// the nearest depth any corner reaches. Returns false when the box crosses
// the near plane, where a negative w flips the perspective divide.
bool projectBounds(CullData cull, float3 center, float radius,
    out float4 uvRect, out float minDepth)
{
    uvRect = float4(0, 0, 0, 0);
    minDepth = 0.0;

    float3 mn = center - radius;
    float3 mx = center + radius;

    float2 uvMin = float2( 1e30,  1e30);
    float2 uvMax = float2(-1e30, -1e30);
    float  nearest = 1e30;

    [unroll]
    for (int i = 0; i < 8; i++)
    {
        float3 corner = float3(
            (i & 1) ? mx.x : mn.x,
            (i & 2) ? mx.y : mn.y,
            (i & 4) ? mx.z : mn.z);

        float4 clip = mul(cull.viewProj, float4(corner, 1.0));
        if (clip.w <= 1e-4)
            return false;

        float3 ndc = clip.xyz / clip.w;

        // NDC xy is -1..1 with Y pointing DOWN in Vulkan, so this maps
        // straight onto texture coordinates with row 0 at the top — the same
        // orientation the depth buffer and the pyramid already have. No flip.
        float2 uv = ndc.xy * 0.5 + 0.5;

        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
        nearest = min(nearest, ndc.z);
    }

    uvRect = float4(uvMin, uvMax);
    minDepth = nearest;
    return true;
}

bool isOccluded(CullData cull, Texture2D<float> depthPyramid,
    float3 center, float radius)
{
    float4 rect;
    float  minDepth;

    if (!projectBounds(cull, center, radius, rect, minDepth))
        return false;

    rect = clamp(rect, 0.0, 1.0);

    float2 sizeInTexels = (rect.zw - rect.xy) * cull.pyramidSize;

    // Pick the level where the rectangle spans at most 2x2 texels, so four
    // taps cover it whatever the object's size. ceil() rounds toward the
    // COARSER level, which is the conservative direction — a coarser level
    // holds a farther maximum, so it culls less.
    float level = ceil(log2(max(sizeInTexels.x, sizeInTexels.y)));
    level = clamp(level, 0.0, float(cull.pyramidMips - 1));
    int lvl = int(level);

    int2 mipSize = int2(
        max(1u, uint(cull.pyramidSize.x) >> uint(lvl)),
        max(1u, uint(cull.pyramidSize.y) >> uint(lvl)));

    int2 t0 = clamp(int2(rect.xy * float2(mipSize)), int2(0, 0), mipSize - 1);
    int2 t1 = clamp(int2(rect.zw * float2(mipSize)), int2(0, 0), mipSize - 1);

    float farthest = depthPyramid.Load(int3(t0.x, t0.y, lvl));
    farthest = max(farthest, depthPyramid.Load(int3(t1.x, t0.y, lvl)));
    farthest = max(farthest, depthPyramid.Load(int3(t0.x, t1.y, lvl)));
    farthest = max(farthest, depthPyramid.Load(int3(t1.x, t1.y, lvl)));

    // Larger depth = farther, for standard (non-reversed) Z. If the object's
    // NEAREST point is behind the FARTHEST thing already drawn in that
    // region, every pixel it could touch is already covered.
    return minDepth > farthest;
}

#endif
