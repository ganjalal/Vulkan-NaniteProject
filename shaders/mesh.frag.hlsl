// mesh.frag.hlsl
// dxc -spirv -T ps_6_0 -E main -fspv-target-env=vulkan1.3 mesh.frag.hlsl -Fo mesh.frag.spv

struct PSInput
{
    [[vk::location(0)]] float3 worldNormal : NORMAL;
    [[vk::location(1)]] float2 uv          : TEXCOORD0;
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
    // Interpolation across the triangle shortens the normal, so it has to be
    // renormalised per pixel. Skip this and flat faces still look fine while
    // curved surfaces darken toward their middles.
    float3 N = normalize(input.worldNormal);

    // Two hardcoded directional lights: a warm key from above-right and a
    // cool fill from below-left. Enough to read shape and depth without a
    // lighting system. Y is up.
    const float3 keyDir   = normalize(float3( 0.5,  0.9,  0.35));
    const float3 fillDir  = normalize(float3(-0.4, -0.3, -0.6));
    const float3 keyColor  = float3(1.00, 0.96, 0.88);
    const float3 fillColor = float3(0.28, 0.34, 0.48);

    float key  = saturate(dot(N, keyDir));
    float fill = saturate(dot(N, fillDir));

    // Ambient stops back faces reading as pure black.
    float3 lighting = keyColor * key + fillColor * fill + float3(0.10, 0.11, 0.14);

    // The texture is R8G8B8A8_SRGB, so the sampler has ALREADY converted it
    // to linear on read. Lighting maths is therefore done in linear space,
    // and the sRGB swapchain converts back on write. Getting this chain right
    // is why the format choice matters more than it looks.
    float4 texel = albedoTexture.Sample(albedoSampler, input.uv);

    return float4(texel.rgb * lighting, texel.a);
}
