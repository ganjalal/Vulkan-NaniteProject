// triangle.frag.hlsl
// dxc -spirv -T ps_6_0 -E main -fspv-target-env=vulkan1.3 triangle.frag.hlsl -Fo triangle.frag.spv

// The PS input struct mirrors the VS output MINUS SV_Position. The rasterizer
// consumes that one; it does not arrive as a normal varying.
// (You *can* take `float4 fragCoord : SV_Position` as an input if you ever want
// the screen-space pixel coordinate — but never as an output.)
struct PSInput
{
    [[vk::location(0)]] float3 color : COLOR0;
    [[vk::location(1)]] float2 uv    : TEXCOORD0;
};

// HLSL keeps textures and samplers as separate objects (the D3D10+ model).
// Vulkan's VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER bundles them into one
// descriptor. [[vk::combinedImageSampler]] tells dxc to emit exactly that:
// both declarations must carry the SAME [[vk::binding]], and dxc fuses them
// into a single OpTypeSampledImage at that binding.
[[vk::combinedImageSampler]] [[vk::binding(1, 0)]]
Texture2D<float4> albedoTexture;

[[vk::combinedImageSampler]] [[vk::binding(1, 0)]]
SamplerState albedoSampler;

float4 main(PSInput input) : SV_Target0
{
    float4 texel = albedoTexture.Sample(albedoSampler, input.uv);

    // Multiply by the per-vertex colour so you can see both inputs arriving.
    return float4(texel.rgb * input.color, texel.a);
}