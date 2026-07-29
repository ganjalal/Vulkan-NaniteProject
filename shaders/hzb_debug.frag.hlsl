// ---------------------------------------------------------------
// hzb_debug.frag.hlsl
//
// Displays one level of the depth pyramid as greyscale.
//
// The whole point of this shader is that you can LOOK at the pyramid. A
// depth pyramid that is subtly wrong — off by one level, sampling the
// average instead of the max, reading a stale frame — produces an occlusion
// test that culls slightly too much, which shows up as rare flickering that
// is nearly impossible to debug by staring at the final image. Seeing the
// pyramid itself turns that into an obvious picture.
//
// TWO REMAPS ARE NEEDED TO SEE ANYTHING
// -------------------------------------
// 1. Linearize. A perspective projection spends most of its 0..1 depth range
//    on the first few percent of the view distance. Displayed raw, a normal
//    scene is a solid white rectangle with a faint smudge near the camera.
// 2. Gamma. Even linearized, distant geometry clusters near 1. The pow()
//    below stretches the far end so the structure is visible.
//
// Neither remap exists in the real occlusion test — that reads the raw
// value. This is display only.
// ---------------------------------------------------------------

[[vk::binding(0, 0)]] Texture2D<float> hzb : register(t0);

struct DebugPush
{
    uint  mipLevel;
    uint  pad0;        // explicit: uint2 must sit on an 8-byte boundary, and
    uint2 mipSize;     // guessing at HLSL packing rules is how push constants
    float nearPlane;   // silently desync from their C++ mirror
    float farPlane;
};
[[vk::push_constant]] DebugPush pc;

struct VSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(VSOut input) : SV_Target
{
    int2 texel = int2(input.uv * float2(pc.mipSize));
    texel = clamp(texel, int2(0, 0), int2(pc.mipSize) - 1);

    // The .z of a Load coordinate is the MIP LEVEL, not an array slice. This
    // is how one view of the whole chain can display any level.
    float d = hzb.Load(int3(texel, pc.mipLevel));

    // Undo the perspective divide. For Vulkan's 0..1 depth range:
    //   linear = (near * far) / (far - d * (far - near))
    // d = 1 (nothing drawn / far plane) gives linear = far, i.e. white.
    float n = pc.nearPlane;
    float f = pc.farPlane;
    float linearDepth = (n * f) / (f - d * (f - n));

    float g = saturate(linearDepth / f);
    g = pow(g, 0.35);

    return float4(g, g, g, 1.0);
}
