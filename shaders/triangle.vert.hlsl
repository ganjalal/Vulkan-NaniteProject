// triangle.vert.hlsl
// dxc -spirv -T vs_6_0 -E main -fspv-target-env=vulkan1.3 triangle.vert.hlsl -Fo triangle.vert.spv

struct VSInput
{
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 color    : COLOR0;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
};

struct VSOutput
{
    float4 position                  : SV_Position;   // vertex OUT only
    [[vk::location(0)]] float3 color : COLOR0;
    [[vk::location(1)]] float2 uv    : TEXCOORD0;
};

struct UniformBufferObject
{
    float4x4 model;
    float4x4 view;
    float4x4 proj;
};

[[vk::binding(0, 0)]] ConstantBuffer<UniformBufferObject> ubo;

VSOutput main(VSInput input)
{
    VSOutput output;

    float4 worldPos = mul(ubo.model, float4(input.position, 1.0));
    output.position = mul(ubo.proj, mul(ubo.view, worldPos));

    output.color = input.color;
    output.uv    = input.uv;

    return output;
}