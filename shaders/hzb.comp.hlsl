// ---------------------------------------------------------------
// hzb.comp.hlsl
//
// Builds ONE level of the hierarchical depth pyramid (HZB).
//
// Dispatched once per output level. The descriptor set decides what the
// source is:
//   level 0      -> srcImage is the scene depth buffer
//   level 1..N   -> srcImage is HZB level (i - 1)
//
// The shader itself doesn't know or care which — both are Texture2D<float>,
// and the push constants carry the two sizes it needs.
//
// WHY MAX, NOT AVERAGE
// --------------------
// Each output texel answers one question: "across this block of the screen,
// what is the FARTHEST thing that was drawn?" Taking the maximum makes the
// answer conservative. An occlusion test compares an object's NEAREST depth
// against this stored farthest depth, and only culls when the object is
// behind it — i.e. behind everything in the block. Overestimating the max
// can only ever cause us to draw something we could have skipped. Averaging
// (a plain bilinear downsample) would UNDERestimate, and would cull objects
// that are actually visible. That's the difference between a wasted draw and
// a hole in the image.
//
// WHY A LOOP INSTEAD OF ONE BILINEAR TAP
// --------------------------------------
// The usual trick is a single bilinear tap with a max-reduction sampler
// (VkSamplerReductionModeCreateInfo). That's one instruction instead of
// four, but it only reads a 2x2 footprint. Level 0 is a resample from the
// swapchain size (say 1280x720) down to the pyramid's power-of-two base
// (1024x512), a ratio of 1.25 x 1.40 — and at that ratio a destination texel
// can span three source texels, so a 2x2 footprint misses one. Missing a
// texel means the max is too near, which is the unsafe direction.
//
// So: compute the exact source footprint and loop over it. The cap of 4
// iterations per axis is a hard safety rail; the real span is never more
// than 3, and reading a few extra texels is safe because it can only make
// the max farther.
// ---------------------------------------------------------------

[[vk::binding(0, 0)]] Texture2D<float>   srcImage : register(t0);
[[vk::binding(1, 0)]] RWTexture2D<float> dstImage : register(u0);

struct HzbPush
{
    uint2 dstSize;   // dimensions of the level being written
    uint2 srcSize;   // dimensions of the level (or depth buffer) being read
};
[[vk::push_constant]] HzbPush pc;

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    // The dispatch rounds UP to whole 16x16 groups, so the last group along
    // each axis runs threads past the edge of the image. Writing from those
    // threads is out-of-bounds. Same class of bug as the cull dispatch's
    // round-up, from the opposite direction.
    if (id.x >= pc.dstSize.x || id.y >= pc.dstSize.y)
        return;

    float2 ratio = float2(pc.srcSize) / float2(pc.dstSize);

    // The half-open source box [begin, end) that this destination texel
    // covers. floor on the start and ceil on the end means the box is
    // inclusive of every partially-covered source texel.
    int2 begin = int2(floor(float2(id.xy) * ratio));
    int2 end   = int2(ceil(float2(id.xy + 1) * ratio));

    end = min(end, int2(pc.srcSize));   // never read past the image
    end = min(end, begin + 4);          // hard cap, see header
    end = max(end, begin + 1);          // and never degenerate to empty

    float farthest = 0.0;

    for (int y = begin.y; y < end.y; ++y)
    {
        for (int x = begin.x; x < end.x; ++x)
        {
            // Load, not Sample: integer texel coordinates, no sampler, no
            // filtering, no LOD selection. Exactly the texel we asked for.
            farthest = max(farthest, srcImage.Load(int3(x, y, 0)));
        }
    }

    dstImage[id.xy] = farthest;
}
